"""Build model inputs shared by every member of a training run."""
import torch
from torch import nn

from .common import load_embedding


class InputFeatures(nn.Module):
    def __init__(self, prediction, model_path, router_history=False):
        super().__init__()
        expected_dim = getattr(prediction, 'hidden_size', None) if prediction else None
        self.embedding = (
            load_embedding(model_path, expected_dim=expected_dim)
            if prediction and prediction.token_embedding
            else None
        )
        self.num_experts = getattr(prediction, 'num_experts', 256) if prediction else 256
        self.router_history = router_history

    def forward(self, batch):
        if self.embedding is not None:
            embedding = self.embedding(batch['token_ids']).float()
            batch = {**batch, 'hidden': torch.cat((batch['hidden'], embedding), dim=-1)}
        if 'curr_router_ids' in batch:
            c_ids, mask = batch['curr_router_ids'], batch['mask']
            curr_router = batch['hidden'].new_zeros((*c_ids.shape[:-1], self.num_experts))
            if 'curr_router_weights' in batch:
                src = (batch['curr_router_weights'] * c_ids.shape[-1]).to(curr_router.dtype)
                curr_router.scatter_(-1, c_ids, src)
            else:
                curr_router.scatter_(-1, c_ids, 1.0)
            curr_router.masked_fill_(~mask[..., None, None], 0)
            batch = {**batch, 'curr_router': curr_router}
        if self.router_history:
            ids, mask = batch['target_ids'], batch['mask']
            history = batch['hidden'].new_zeros((*ids.shape[:-1], self.num_experts))
            has_history = torch.zeros_like(mask)
            has_history[:, 1:] = mask[:, 1:] & mask[:, :-1]
            if 'target_weights' in batch:
                src = (batch['target_weights'][:, :-1] * ids.shape[-1]).to(history.dtype)
                history[:, 1:].scatter_(-1, ids[:, :-1], src)
            else:
                history[:, 1:].scatter_(-1, ids[:, :-1], 1.0)
            history.masked_fill_(~has_history[..., None, None], 0)
            batch = {**batch, 'router_history': history, 'has_router_history': has_history}
        return batch
