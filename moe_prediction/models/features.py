"""Build model inputs shared by every member of a training run."""
import torch
from torch import nn
from torch.nn import functional as F

from ..spec_verify import build_shared_hidden_mask, resolve_spec_verify_config
from .common import load_embedding


class InputFeatures(nn.Module):
    def __init__(self, prediction, model_path, router_history=False, spec_verify=None):
        super().__init__()
        expected_dim = getattr(prediction, 'hidden_size', None) if prediction else None
        self.embedding = (
            load_embedding(model_path, expected_dim=expected_dim)
            if prediction and prediction.token_embedding
            else None
        )
        self.num_experts = getattr(prediction, 'num_experts', 256) if prediction else 256
        self.previous_token = bool(getattr(prediction, 'previous_token', False)) if prediction else False
        self.router_history = router_history
        self.spec_verify = resolve_spec_verify_config(spec_verify)
        if self.spec_verify is not None:
            hc_count = int(getattr(prediction, 'hc_count', 1)) if prediction else 1
            hidden_size = int(getattr(prediction, 'hidden_size', 2048)) if prediction else 2048
            num_hidden_streams = (
                hc_count
                * (
                    1
                    + int(getattr(prediction, 'aux_prev_hidden_layer', None) is not None)
                    + len(getattr(prediction, 'aux_curr_hidden_layers', ()))
                )
                if prediction
                else hidden_size // 2048
            )
            base_hidden_width = num_hidden_streams * hidden_size
            self.register_buffer(
                'hidden_mask',
                build_shared_hidden_mask(base_hidden_width, seed=self.spec_verify.hidden_mask_seed),
            )
            self.register_buffer(
                'length_probs',
                torch.tensor(self.spec_verify.length_probs, dtype=torch.float32),
            )
        else:
            self.hidden_mask = None
            self.length_probs = None

    @staticmethod
    def _build_router_history(batch, num_experts):
        ids, mask = batch['target_ids'], batch['mask']
        history = batch['hidden'].new_zeros((*ids.shape[:-1], num_experts))
        has_history = torch.zeros_like(mask)
        has_history[:, 1:] = mask[:, 1:] & mask[:, :-1]
        if 'target_weights' in batch:
            src = (batch['target_weights'][:, :-1] * ids.shape[-1]).to(history.dtype)
            history[:, 1:].scatter_(-1, ids[:, :-1], src)
        else:
            history[:, 1:].scatter_(-1, ids[:, :-1], 1.0)
        history.masked_fill_(~has_history[..., None, None], 0)
        return history, has_history

    @staticmethod
    def _build_curr_router(batch, num_experts):
        c_ids, mask = batch['curr_router_ids'], batch['mask']
        curr_router = batch['hidden'].new_zeros((*c_ids.shape[:-1], num_experts))
        if 'curr_router_weights' in batch:
            src = (batch['curr_router_weights'] * c_ids.shape[-1]).to(curr_router.dtype)
            curr_router.scatter_(-1, c_ids, src)
        else:
            curr_router.scatter_(-1, c_ids, 1.0)
        curr_router.masked_fill_(~mask[..., None, None], 0)
        return curr_router

    def _forward_spec_verify(self, batch, eval_draft_len=None):
        cfg = self.spec_verify
        k = cfg.max_draft_len
        device = batch['hidden'].device

        # Compute router_history on the contiguous sequence BEFORE windowing so slot 0 of
        # each K-token window receives token (t-1)'s completed target-layer routing.
        working = dict(batch)
        if self.router_history:
            history, has_history = self._build_router_history(working, self.num_experts)
            working['router_history'] = history
            working['has_router_history'] = has_history
        if 'curr_router_ids' in working:
            working['curr_router'] = self._build_curr_router(working, self.num_experts)

        bsz, seq_len = working['mask'].shape
        pad = (-seq_len) % k
        num_windows = (seq_len + pad) // k

        windowed = {}
        for key, value in working.items():
            if not torch.is_tensor(value) or value.ndim < 2 or value.shape[0] != bsz or value.shape[1] != seq_len:
                windowed[key] = value
                continue
            if pad:
                pad_dims = (0, 0) * (value.ndim - 2) + (0, pad)
                value = F.pad(value, pad_dims, value=False if value.dtype == torch.bool else 0)
            windowed[key] = value.reshape(bsz * num_windows, k, *value.shape[2:])

        orig_mask = windowed['mask']
        keep = orig_mask.any(dim=1)
        if not bool(keep.all()):
            windowed = {
                key: (val[keep] if torch.is_tensor(val) and val.ndim >= 2 and val.shape[0] == orig_mask.shape[0] else val)
                for key, val in windowed.items()
            }
            orig_mask = windowed['mask']

        num_w = orig_mask.shape[0]
        if eval_draft_len is not None:
            if not 1 <= int(eval_draft_len) <= k:
                raise ValueError(f'eval_draft_len must be in [1, {k}], got {eval_draft_len}')
            active_len = torch.full((num_w,), int(eval_draft_len), device=device, dtype=torch.long)
        else:
            active_len = torch.multinomial(self.length_probs, num_w, replacement=True) + 1

        slot_idx = torch.arange(k, device=device).unsqueeze(0)
        win_mask = orig_mask & (slot_idx < active_len.unsqueeze(1))
        is_masked = ~win_mask

        # Water-bucket principle (zero future leakage):
        # 1) For P0 (previous_token=True), only token (t-1)'s hidden state is available before layer 0;
        #    broadcast slot 0's prev_hidden across all slots before applying the shared hidden mask.
        hidden = windowed['hidden']
        if self.previous_token and k > 1:
            hidden = hidden[:, :1, :].expand_as(hidden).contiguous()
        hidden_mask = self.hidden_mask.to(device=hidden.device, dtype=hidden.dtype)
        hidden = torch.where(is_masked.unsqueeze(-1), hidden_mask, hidden)

        # 2) Token embeddings (P0): fill masked slots with the shared rare token_mask_id before lookup.
        if self.embedding is not None:
            token_ids = windowed['token_ids'].masked_fill(is_masked, cfg.token_mask_id)
            windowed['token_ids'] = token_ids
            embedding = self.embedding(token_ids).float()
            hidden = torch.cat((hidden, embedding), dim=-1)
        windowed['hidden'] = hidden

        # 3) Router/expert features: broadcast t-1's target-layer router_history across slots (zero leakage),
        #    and fill masked slots with the shared router_mask_value (-1.0).
        if self.router_history:
            rh = windowed['router_history']
            hrh = windowed['has_router_history']
            if k > 1:
                rh = rh[:, :1].expand_as(rh).contiguous()
                hrh = hrh[:, :1].expand_as(hrh).contiguous()
            rh = rh.masked_fill(is_masked[..., None, None], cfg.router_mask_value)
            windowed['router_history'] = rh
            windowed['has_router_history'] = hrh & win_mask

        if 'curr_router' in windowed:
            windowed['curr_router'] = windowed['curr_router'].masked_fill(
                is_masked[..., None, None], cfg.router_mask_value
            )

        windowed['mask'] = win_mask
        windowed['spec_verify_masked'] = is_masked
        return windowed

    def forward(self, batch, *, eval_draft_len=None):
        if self.spec_verify is not None:
            return self._forward_spec_verify(batch, eval_draft_len=eval_draft_len)
        if self.embedding is not None:
            embedding = self.embedding(batch['token_ids']).float()
            batch = {**batch, 'hidden': torch.cat((batch['hidden'], embedding), dim=-1)}
        if 'curr_router_ids' in batch:
            batch = {**batch, 'curr_router': self._build_curr_router(batch, self.num_experts)}
        if self.router_history:
            history, has_history = self._build_router_history(batch, self.num_experts)
            batch = {**batch, 'router_history': history, 'has_router_history': has_history}
        return batch
