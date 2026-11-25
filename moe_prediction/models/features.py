"""Build model inputs shared by every member of a training run."""
import torch
from torch import nn

from .common import load_embedding


class InputFeatures(nn.Module):
    def __init__(self, prediction, model_path, router_history=False):
        super().__init__()
        self.embedding = load_embedding(model_path) if prediction and prediction.token_embedding else None
        self.router_history = router_history

    def forward(self, batch):
        if self.embedding is not None:
            embedding = self.embedding(batch['token_ids']).float()
            batch = {**batch, 'hidden': torch.cat((batch['hidden'], embedding), dim=-1)}
        if self.router_history:
            ids, mask = batch['target_ids'], batch['mask']
            history = batch['hidden'].new_zeros((*ids.shape[:-1], 256))
            has_history = torch.zeros_like(mask)
            has_history[:, 1:] = mask[:, 1:] & mask[:, :-1]
            history[:, 1:].scatter_(-1, ids[:, :-1], 1.0)
            history.masked_fill_(~has_history[..., None, None], 0)
            batch = {**batch, 'router_history': history, 'has_router_history': has_history}
        return batch
