"""Frozen original target-layer routers with a trainable logit residual."""
import json
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
from torch.nn import functional as F


def load_routers(model_path, target_start):
    root = Path(model_path)
    index = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
    weights = []
    for layer in range(target_start, target_start + 8):
        key = f'model.language_model.layers.{layer}.mlp.gate.weight'
        with safe_open(root / index[key], framework='pt', device='cpu') as shard:
            weights.append(shard.get_tensor(key).float())
    return torch.stack(weights)


class RouterResidual(nn.Module):
    def __init__(self, prediction, model_path, width):
        super().__init__()
        self.register_buffer('routers', load_routers(model_path, prediction.target_start))
        self.branch = nn.Sequential(
            nn.Linear(prediction.input_width, width),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(width, 8 * 256),
        )
        # Match the original frozen routers at initialization.
        nn.init.zeros_(self.branch[-1].weight)
        nn.init.zeros_(self.branch[-1].bias)

    def forward(self, batch):
        hidden = batch['hidden']
        # P0_1 uses the current embedding for the original routers.
        logits = F.linear(hidden[..., -2048:], self.routers.flatten(0, 1)) + self.branch(hidden)
        return logits.reshape(*hidden.shape[:-1], 8, 256)
