"""Residual MLP blocks shared with the historical experiments."""
from torch import nn


class Block(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(width, width), nn.Dropout(dropout))
    def forward(self, x):
        return x + self.net(x)


class ResMLP(nn.Module):
    def __init__(self, input_width, width, layers, dropout):
        super().__init__()
        self.input_projection = nn.Linear(input_width, width)
        self.blocks = nn.Sequential(*(Block(width, dropout) for _ in range(layers)))
        self.output = nn.Linear(width, 8 * 256)

    def forward(self, batch):
        x = batch['hidden']
        x = self.blocks(self.input_projection(x))
        return self.output(x).reshape(*x.shape[:-1], 8, 256)


def build(config, module, model_path):
    if module.upper() not in ('P1', 'P2', 'P3', 'P4'):
        raise ValueError('ResMLP is supported only for P1–P4')
    return ResMLP(2048, width=config['width'], layers=config['layers'], dropout=config['dropout'])
