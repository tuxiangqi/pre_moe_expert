"""Request-stratified, memory-mapped routing datasets."""
import bisect
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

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


class RoutingDataset(Dataset):
    def __init__(self, paths, module, scheme='A', phase='both', sequence_length=1,
                 max_tokens_per_request=None, cache_root=None, return_teacher_logits=False):
        self.return_teacher_logits = return_teacher_logits
        self.module = int(str(module).upper().removeprefix('P'))
        if self.module not in range(5) or scheme not in ('A', 'B') or phase not in ('both', 'prefill', 'decode') or sequence_length < 1:
            raise ValueError('Invalid module, scheme, phase or sequence length')
        self.slot = None if self.module == 0 else CAPTURE.index(8 * self.module - (5 if scheme == 'A' else 4))
        self.sequence_length = sequence_length
        self.requests, self.ends = [], []
        count = 0
        for path in paths:
            path = Path(path)
            meta = json.loads((path/'meta.json').read_text())
            layers = json.loads((path/'layers.json').read_text())
            if layers != {'capture_layers': CAPTURE, 'num_layers': 40, 'num_experts': 256, 'top_k': 8, 'hidden_size': 2048}:
                raise ValueError(f'Unexpected layer metadata: {path}')
            n = meta['prompt_len'] + meta['generated_len']
            for name, width in [('expert_ids.bin', 40*8*4), ('expert_scores.bin', 40*256*4), ('hidden_states.bin', 8*2048*2)]:
                if (path/name).stat().st_size != n*width:
                    raise ValueError(f'Invalid size: {path/name}')
            for name in ('token_ids.npy', 'position_ids.npy', 'phase.npy'):
                if np.load(path/name, mmap_mode='r').shape != (n,):
                    raise ValueError(f'Invalid shape: {path/name}')
            prompt = meta['prompt_len']
            ranges = ([(0, n)] if max_tokens_per_request is None else [(0, prompt), (prompt, n)]) if phase == 'both' else ([(0, prompt)] if phase == 'prefill' else [(prompt, n)])
            for start, end in ranges:
                if max_tokens_per_request is not None:
                    end = min(end, start + max_tokens_per_request)
                if end <= start:
                    continue
                count += (end-start + sequence_length-1)//sequence_length
                self.requests.append((path, n, start, end))
                self.ends.append(count)
        self.cache_root = Path(cache_root) if cache_root else None
        self._maps = {}

    def __len__(self): return self.ends[-1] if self.ends else 0

    def _open(self, index):
        # One active request per worker prevents thousands of open file descriptors.
        if index not in self._maps:
            path, n, _, _ = self.requests[index]
            self._maps.clear()
            arrays = {'ids': np.memmap(path/'expert_ids.bin', dtype=np.int32, mode='r', shape=(n,40,8)),
                      'phase': np.load(path/'phase.npy', mmap_mode='r'),
                      'tokens': np.load(path/'token_ids.npy', mmap_mode='r')}
            if self.module == 0:
                arrays['scores'] = np.memmap(path/'expert_scores.bin', dtype=np.float32, mode='r', shape=(n,40,256))
            else:
                arrays['hidden'] = np.memmap(path/'hidden_states.bin', dtype=np.uint16, mode='r', shape=(n,8,2048))
            if self.return_teacher_logits and 'scores' not in arrays:
                arrays['scores'] = np.memmap(path/'expert_scores.bin', dtype=np.float32, mode='r', shape=(n,40,256))
            # Compact caches are optional, immutable derivatives of the raw files.
            if self.cache_root:
                directory = self.cache_root / path.parent.name / path.name
                filename = 'scores_l39.npy' if self.module == 0 else f'hidden_s{self.slot}.npy'
                cached = directory / filename
                if cached.exists():
                    compact = np.load(cached, mmap_mode='r')
                    expected = (n, 256 if self.module == 0 else 2048)
                    dtype = np.dtype(np.float32 if self.module == 0 else np.uint16)
                    if compact.shape != expected or compact.dtype != dtype:
                        raise ValueError(f'Invalid compact cache: {cached}')
                    arrays['compact'] = compact
            self._maps[index] = arrays
        return self._maps[index]

    def __getitems__(self, indices):
        """Read contiguous complete sequences in one mmap operation per field."""
        if not indices:
            return []
        first, last = indices[0], indices[-1]
        r = bisect.bisect_right(self.ends, first)
        if (last - first + 1 != len(indices) or any(v != first+i for i,v in enumerate(indices))
                or bisect.bisect_right(self.ends, last) != r):
            return [self[i] for i in indices]
        path, n, request_start, end = self.requests[r]
        local = first - (self.ends[r-1] if r else 0)
        start = request_start + local * self.sequence_length
        stop = start + len(indices) * self.sequence_length
        if stop > end:
            return [self[i] for i in indices]
        a = self._open(r)
        b, t = len(indices), self.sequence_length
        result = {
            'target_ids': torch.from_numpy(np.array(a['ids'][start:stop, self.module*8:self.module*8+8], dtype=np.int64)).reshape(b,t,8,8),
            'phase': torch.from_numpy(np.array(a['phase'][start:stop], dtype=np.int64)).reshape(b,t),
            'mask': torch.ones((b,t), dtype=torch.bool),
        }
        if self.module == 0:
            previous = np.zeros((stop-start, 256), dtype=np.float32)
            valid = max(start, 1)
            if valid < stop:
                previous[valid-start:] = (a['compact'][valid-1:stop-1] if 'compact' in a else a['scores'][valid-1:stop-1,39,:])
            result.update(token_ids=torch.from_numpy(np.array(a['tokens'][start:stop], dtype=np.int64)).reshape(b,t),
                          previous_logits=torch.from_numpy(previous).reshape(b,t,256))
        else:
            bits = torch.from_numpy(np.array((a['compact'][start:stop] if 'compact' in a else a['hidden'][start:stop, self.slot, :]), dtype=np.uint16))
            result['hidden'] = bits.view(torch.bfloat16).float().reshape(b,t,2048)
        if self.return_teacher_logits:
            result['teacher_logits'] = torch.from_numpy(np.array(a['scores'][start:stop, self.module*8:self.module*8+8], dtype=np.float32)).reshape(b,t,8,256)
        return result

    def __getitem__(self, index):
        if index < 0 or index >= len(self): raise IndexError(index)
        r = bisect.bisect_right(self.ends, index)
        local = index - (self.ends[r-1] if r else 0)
        path, n, start, end = self.requests[r]
        start += local*self.sequence_length
        stop = min(start+self.sequence_length, end)
        a = self._open(r)
        ids = torch.from_numpy(np.array(a['ids'][start:stop, self.module*8:self.module*8+8], dtype=np.int64))
        phases = torch.from_numpy(np.array(a['phase'][start:stop], dtype=np.int64))
        result = {'target_ids': ids, 'phase': phases, 'mask': torch.ones(stop-start, dtype=torch.bool)}
        if self.module == 0:
            previous = np.zeros((stop-start, 256), dtype=np.float32)
            first = max(start, 1)
            if first < stop: previous[first-start:] = (a['compact'][first-1:stop-1] if 'compact' in a else a['scores'][first-1:stop-1,39,:])
            result.update(token_ids=torch.from_numpy(np.array(a['tokens'][start:stop], dtype=np.int64)), previous_logits=torch.from_numpy(previous))
        else:
            bits = torch.from_numpy(np.array((a['compact'][start:stop] if 'compact' in a else a['hidden'][start:stop, self.slot, :]), dtype=np.uint16))
            result['hidden'] = bits.view(torch.bfloat16).float()
        if self.return_teacher_logits:
            result['teacher_logits'] = torch.from_numpy(np.array(a['scores'][start:stop, self.module*8:self.module*8+8], dtype=np.float32))
        return result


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
