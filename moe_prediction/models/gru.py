"""Causal, stateless-across-batches GRU for P0."""
import torch
from torch import nn
from .common import load_embedding


class GRUPredictor(nn.Module):
    def __init__(self, config, model_path):
        super().__init__()
        self.embedding = load_embedding(model_path)
        self.gru = nn.GRU(input_size=2048 + 256, hidden_size=config['width'],
                          num_layers=config['layers'], batch_first=True,
                          dropout=config['dropout'] if config['layers'] > 1 else 0.0)
        self.output = nn.Linear(config['width'], 8 * 256)

    def forward(self, batch):
        x = torch.cat((self.embedding(batch['token_ids']).float(), batch['previous_logits']), dim=-1)
        # No hidden state is passed in or saved: each request-local chunk starts at zero.
        x, _ = self.gru(x)
        return self.output(x).reshape(*x.shape[:-1], 8, 256)


def build(config, module, model_path):
    if module.upper() != 'P0':
        raise ValueError('GRU predictor is supported only for P0')
    return GRUPredictor(config, model_path)
