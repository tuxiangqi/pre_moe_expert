"""Build model inputs shared by every member of a training run."""
import torch
from torch import nn

from .common import load_embedding


class InputFeatures(nn.Module):
    def __init__(self, prediction, model_path):
        super().__init__()
        self.embedding = load_embedding(model_path) if prediction and prediction.token_embedding else None

    def forward(self, batch):
        if self.embedding is None:
            return batch
        embedding = self.embedding(batch['token_ids']).float()
        return {**batch, 'hidden': torch.cat((batch['hidden'], embedding), dim=-1)}
