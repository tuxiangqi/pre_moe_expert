"""Frozen original target-layer routers with a trainable logit residual."""
import json
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
from torch.nn import functional as F


def load_routers(model_path, target_start, num_layers=8):
    root = Path(model_path)
    index = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
    weights = []
    for layer in range(target_start, target_start + num_layers):
        key = f'model.language_model.layers.{layer}.mlp.gate.weight'
        with safe_open(root / index[key], framework='pt', device='cpu') as shard:
            weights.append(shard.get_tensor(key).float())
    return torch.stack(weights)


class RouterResidual(nn.Module):
    def __init__(self, prediction, model_path, width):
        super().__init__()
        self.num_layers = getattr(prediction, 'num_target_layers', 8)
        self.register_buffer(
            'routers',
            load_routers(model_path, prediction.target_start, self.num_layers),
        )
        self.branch = nn.Sequential(
            nn.Linear(prediction.input_width, width),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(width, self.num_layers * 256),
        )
        # Match the original frozen routers at initialization.
        nn.init.zeros_(self.branch[-1].weight)
        nn.init.zeros_(self.branch[-1].bias)

    def forward(self, batch):
        hidden = batch['hidden']
        # P0_1 uses the current embedding for the original routers.
        logits = F.linear(hidden[..., -2048:], self.routers.flatten(0, 1)) + self.branch(hidden)
        return logits.reshape(*hidden.shape[:-1], self.num_layers, 256)
