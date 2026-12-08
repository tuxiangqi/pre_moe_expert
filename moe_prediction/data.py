"""Request-stratified, memory-mapped routing datasets."""
import bisect
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .predictions import load_prediction

CAPTURE = [3, 4, 11, 12, 19, 20, 27, 28]


def make_splits(root, seed, ratios=(0.8, 0.1, 0.1)):
    if len(ratios) != 3 or any(x < 0 for x in ratios) or not math.isclose(sum(ratios), 1):
        raise ValueError('split ratios must be three nonnegative values summing to 1')
    buckets = {}
    for meta in sorted(Path(root).glob('*/*/meta.json')):
        buckets.setdefault(meta.parent.parent.name, []).append(meta.parent)
    if not buckets:
        raise ValueError(f'No request directories found under {root}')
    rng = random.Random(seed)
    result = {'train': [], 'val': [], 'test': []}
    for bucket, paths in sorted(buckets.items()):
        rng.shuffle(paths)
        n, m = int(len(paths) * ratios[0]), int(len(paths) * ratios[1])
        for name, part in zip(result, (paths[:n], paths[n:n+m], paths[n+m:])):
            result[name].extend(part)
    return result


@dataclass
class Request:
    path: Path
    tokens: int
    start: int
    end: int
    captures: list[int]
    slot: int | None
    aux_slot: int | None = None
    has_topk_weights: bool = False


class RoutingDataset(Dataset):
    def __init__(self, paths, module, scheme='A', phase='both', sequence_length=1,
                 max_tokens_per_request=None, cache_root=None, prediction=None,
                 return_teacher_logits=False):
        if phase not in ('both', 'prefill', 'decode') or sequence_length < 1:
            raise ValueError('Invalid phase or sequence length')
        if prediction is None and str(module).upper() in ('P0_1', 'P0_2'):
            prediction = load_prediction(module)
        target_start = prediction.target_start if prediction else int(str(module).upper().removeprefix('P')) * 8
        num_target_layers = prediction.num_target_layers if prediction else 8
        if num_target_layers < 1 or target_start < 0 or scheme not in ('A', 'B'):
            raise ValueError('Invalid module or scheme')
        self.routing_history = prediction is None and target_start == 0
        self.previous_hidden = prediction is not None and prediction.previous_token
        self.aux_prev_hidden_layer = prediction.aux_prev_hidden_layer if prediction is not None else None
        self.curr_router_layers = list(prediction.curr_router_layers) if prediction is not None else []
        self.weighted_router_features = bool(prediction is not None and prediction.weighted_router_features)
        self.read_tokens = self.routing_history or (prediction is not None and prediction.token_embedding)
        self.return_teacher_logits = return_teacher_logits
        hidden_layer = None
        if prediction is not None:
            hidden_layer = prediction.hidden_layer
        elif not self.routing_history:
            hidden_layer = target_start - (5 if scheme == 'A' else 4)
        self.target_layers = slice(target_start, target_start + num_target_layers)
        self.sequence_length = sequence_length
        self.requests, self.ends = [], []
        self.cache_root = Path(cache_root) if cache_root else None
        self._active_index, self._arrays = None, None
        self.num_layers = None
        self.num_experts = None
        self.top_k = None
        self.hidden_size = None
        self.hidden_dtype = 'bfloat16'
        count = 0
        for path in paths:
            path = Path(path)
            meta = json.loads((path / 'meta.json').read_text())
            layers = json.loads((path / 'layers.json').read_text())
            captures = layers.pop('capture_layers')
            hidden_dtype = layers.pop('hidden_dtype', 'bfloat16')
            required_keys = {'num_layers', 'num_experts', 'top_k', 'hidden_size'}
            if set(layers) != required_keys or hidden_dtype not in ('bfloat16', 'float16'):
                raise ValueError(f'Unexpected layer metadata: {path}')
            if self.num_layers is None:
                self.num_layers = int(layers['num_layers'])
                self.num_experts = int(layers['num_experts'])
                self.top_k = int(layers['top_k'])
                self.hidden_size = int(layers['hidden_size'])
                self.hidden_dtype = hidden_dtype
                if target_start + num_target_layers > self.num_layers:
                    raise ValueError(
                        f'Target layers [{target_start}, {target_start + num_target_layers}) '
                        f'exceed num_layers={self.num_layers}'
                    )
            elif (
                int(layers['num_layers']) != self.num_layers
                or int(layers['num_experts']) != self.num_experts
                or int(layers['top_k']) != self.top_k
                or int(layers['hidden_size']) != self.hidden_size
                or hidden_dtype != self.hidden_dtype
            ):
                raise ValueError(f'Inconsistent layer metadata across requests: {path}')
            if hidden_layer is not None and hidden_layer not in captures:
                raise ValueError(f'{module} requires hidden layer {hidden_layer}, but {path} captured {captures}')
            if self.aux_prev_hidden_layer is not None and self.aux_prev_hidden_layer not in captures:
                raise ValueError(
                    f'{module} requires aux_prev_hidden_layer {self.aux_prev_hidden_layer}, but {path} captured {captures}'
                )
            slot = captures.index(hidden_layer) if hidden_layer is not None else None
            aux_slot = captures.index(self.aux_prev_hidden_layer) if self.aux_prev_hidden_layer is not None else None
            prompt = meta['prompt_len']
            tokens = prompt + meta['generated_len']
            sizes = {'expert_ids.bin': self.num_layers * self.top_k * 4}
            has_topk_weights = self.weighted_router_features and (path / 'router_weights_topk.bin').is_file()
            if has_topk_weights:
                sizes['router_weights_topk.bin'] = self.num_layers * self.top_k * 4
            if slot is not None:
                sizes['hidden_states.bin'] = len(captures) * self.hidden_size * 2
            if self.routing_history or return_teacher_logits:
                sizes['expert_scores.bin'] = self.num_layers * self.num_experts * 4
            for name, width in sizes.items():
                if (path / name).stat().st_size != tokens * width:
                    raise ValueError(f'Invalid size: {path / name}')
            files = ('phase.npy', 'token_ids.npy') if self.read_tokens else ('phase.npy',)
            for name in files:
                if np.load(path / name, mmap_mode='r').shape != (tokens,):
                    raise ValueError(f'Invalid shape: {path / name}')
            ranges = {'prefill': [(0, prompt)], 'decode': [(prompt, tokens)]}
            ranges['both'] = [(0, tokens)] if max_tokens_per_request is None else ranges['prefill'] + ranges['decode']
            for start, end in ranges[phase]:
                if max_tokens_per_request is not None:
                    end = min(end, start + max_tokens_per_request)
                if end > start:
                    count += (end - start + sequence_length - 1) // sequence_length
                    self.requests.append(Request(path, tokens, start, end, captures, slot, aux_slot, has_topk_weights))
                    self.ends.append(count)

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def _open(self, index):
        # Hold one active request per worker to bound open file descriptors.
        if index == self._active_index:
            return self._arrays
        request = self.requests[index]
        path, tokens = request.path, request.tokens
        arrays = {
            'ids': np.memmap(path / 'expert_ids.bin', dtype=np.int32, mode='r',
                             shape=(tokens, self.num_layers, self.top_k)),
            'phase': np.load(path / 'phase.npy', mmap_mode='r'),
        }
        if self.read_tokens:
            arrays['tokens'] = np.load(path / 'token_ids.npy', mmap_mode='r')
        if request.has_topk_weights:
            arrays['topk_weights'] = np.memmap(path / 'router_weights_topk.bin', dtype=np.float32, mode='r',
                                               shape=(tokens, self.num_layers, self.top_k))
        if self.routing_history or self.return_teacher_logits:
            arrays['scores'] = np.memmap(path / 'expert_scores.bin', dtype=np.float32, mode='r',
                                         shape=(tokens, self.num_layers, self.num_experts))
        if request.slot is not None:
            arrays['hidden'] = np.memmap(path / 'hidden_states.bin', dtype=np.uint16, mode='r',
                                         shape=(tokens, len(request.captures), self.hidden_size))
        if self.cache_root and (self.routing_history or request.captures == CAPTURE):
            filename = f'scores_l{self.num_layers - 1}.npy' if self.routing_history else f'hidden_s{request.slot}.npy'
            cached = self.cache_root / path.parent.name / path.name / filename
            if cached.exists():
                compact = np.load(cached, mmap_mode='r')
                shape = (tokens, self.num_experts if self.routing_history else self.hidden_size)
                dtype = np.float32 if self.routing_history else np.uint16
                if compact.shape != shape or compact.dtype != dtype:
                    raise ValueError(f'Invalid compact cache: {cached}')
                arrays['compact'] = compact
        self._active_index, self._arrays = index, arrays
        return arrays

    @staticmethod
    def _previous(rows, start, stop):
        if start:
            return np.array(rows[start - 1:stop - 1])
        previous = np.zeros((stop, rows.shape[1]), dtype=rows.dtype)
        previous[1:] = rows[:stop - 1]
        return previous

    def _read(self, index, start, stop):
        arrays = self._open(index)
        batch = {
            'target_ids': torch.from_numpy(np.array(arrays['ids'][start:stop, self.target_layers], dtype=np.int64)),
            'phase': torch.from_numpy(np.array(arrays['phase'][start:stop], dtype=np.int64)),
            'mask': torch.ones(stop - start, dtype=torch.bool),
        }
        if self.curr_router_layers:
            batch['curr_router_ids'] = torch.from_numpy(
                np.array(arrays['ids'][start:stop, self.curr_router_layers], dtype=np.int64)
            )
            if 'topk_weights' in arrays:
                batch['curr_router_weights'] = torch.from_numpy(
                    np.array(arrays['topk_weights'][start:stop, self.curr_router_layers], dtype=np.float32)
                )
        if 'topk_weights' in arrays:
            batch['target_weights'] = torch.from_numpy(
                np.array(arrays['topk_weights'][start:stop, self.target_layers], dtype=np.float32)
            )
        if self.read_tokens:
            batch['token_ids'] = torch.from_numpy(np.array(arrays['tokens'][start:stop], dtype=np.int64))
        if self.return_teacher_logits:
            batch['teacher_logits'] = torch.from_numpy(np.array(arrays['scores'][start:stop, self.target_layers]))
        compact = arrays.get('compact')
        if self.routing_history:
            scores = compact if compact is not None else arrays['scores'][:, self.num_layers - 1]
            batch['previous_logits'] = torch.from_numpy(self._previous(scores, start, stop))
        else:
            req = self.requests[index]
            hidden = compact if (compact is not None and req.aux_slot is None) else arrays['hidden'][:, req.slot]
            bits = self._previous(hidden, start, stop) if self.previous_hidden else np.array(hidden[start:stop])
            torch_dtype = torch.float16 if self.hidden_dtype == 'float16' else torch.bfloat16
            main_hidden = torch.from_numpy(bits).view(torch_dtype).float()
            if req.aux_slot is not None:
                aux_bits = self._previous(arrays['hidden'][:, req.aux_slot], start, stop)
                aux_hidden = torch.from_numpy(aux_bits).view(torch_dtype).float()
                main_hidden = torch.cat((main_hidden, aux_hidden), dim=-1)
            batch['hidden'] = main_hidden
        return batch

    def _location(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        request_index = bisect.bisect_right(self.ends, index)
        offset = index - (self.ends[request_index - 1] if request_index else 0)
        request = self.requests[request_index]
        start = request.start + offset * self.sequence_length
        return request_index, start, min(start + self.sequence_length, request.end)

    def __getitem__(self, index):
        return self._read(*self._location(index))

    def __getitems__(self, indices):
        """Read each contiguous run of sequences with one mmap slice per field."""
        chunks = []
        position = 0
        while position < len(indices):
            first = indices[position]
            request, start, stop = self._location(first)
            count = 1
            end = self.requests[request].end
            while (position + count < len(indices) and indices[position + count] == first + count
                   and stop + self.sequence_length <= end):
                stop += self.sequence_length
                count += 1
            data = self._read(request, start, stop)
            chunks.append({key: value.reshape(count, (stop - start) // count, *value.shape[1:])
                           for key, value in data.items()})
            position += count
        if len(chunks) == 1:
            return chunks[0]
        return collate([{key: value[index] for key, value in chunk.items()}
                        for chunk in chunks for index in range(len(chunk['mask']))])


def collate(batch):
    if isinstance(batch, dict): return batch
    from torch.nn.utils.rnn import pad_sequence
    return {key: pad_sequence([item[key] for item in batch], batch_first=True) for key in batch[0]}


class BlockShuffleSampler(Sampler):
    """Shuffle contiguous blocks while preserving locality within each block."""
    def __init__(self, dataset, seed, block_size=4096):
        self.dataset, self.seed, self.block_size, self.epoch = dataset, seed, block_size, 0
        self.start_index = 0
    def __len__(self): return max(0, len(self.dataset) - self.start_index)
    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        total = len(self.dataset)
        blocks = list(range((total+self.block_size-1)//self.block_size))
        rng.shuffle(blocks)
        skip = self.start_index
        for block in blocks:
            first = block * self.block_size
            last = min((block+1)*self.block_size, total)
            if skip >= last-first:
                skip -= last-first
                continue
            yield from range(first+skip, last)
            skip = 0
