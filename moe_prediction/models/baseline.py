import torch
from torch import nn
from .common import load_embedding

class Baseline(nn.Module):
    def __init__(self, config, module, model_path):
        super().__init__()
        self.p0 = module.upper() == 'P0'
        input_size = 2048
        if self.p0:
            self.embedding = load_embedding(model_path)
            input_size += 256
        width, depth, dropout = config['width'], config['layers'], config['dropout']
        if depth < 0: raise ValueError('model.layers must be nonnegative')
        layers = []
        for _ in range(depth):
            layers.extend([nn.Linear(input_size, width), nn.GELU(), nn.Dropout(dropout)])
            input_size = width
        layers.append(nn.Linear(input_size, 8*256))
        self.net = nn.Sequential(*layers)

    def forward(self, batch):
        if self.p0:
            x = torch.cat((self.embedding(batch['token_ids']).float(), batch['previous_logits']), dim=-1)
        else:
            x = batch['hidden']
        return self.net(x).reshape(*x.shape[:-1], 8, 256)


def build(config, module, model_path): return Baseline(config, module, model_path)
