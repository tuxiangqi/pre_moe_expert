"""Residual branch on top of the frozen original MoE router weights."""
import json
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
from torch.nn import functional as F


def load_routers(model_path, target_start, num_layers=8):
    root = Path(model_path)
    index = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
    templates = (
        'model.language_model.layers.{layer}.mlp.gate.weight',
        'model.layers.{layer}.mlp.gate.weight',
        'model.layers.{layer}.block_sparse_moe.gate.weight',
    )
    weights = []
    for layer in range(target_start, target_start + num_layers):
        key = next((t.format(layer=layer) for t in templates if t.format(layer=layer) in index), None)
        if key is None:
            raise KeyError(f'No router gate weight found for layer {layer} in {root}')
        with safe_open(root / index[key], framework='pt', device='cpu') as shard:
            weights.append(shard.get_tensor(key).float())
    return torch.stack(weights)


class FrozenRouterPrior(nn.Module):
    """Scaled first-order router logits from RMS-normalized hidden state and frozen gate weights."""

    def __init__(self, model_path, target_start, num_layers, num_experts=256, hidden_size=2048, num_ref_streams=1):
        super().__init__()
        self.num_layers = num_layers
        self.num_ref_streams = int(num_ref_streams)
        if model_path and (Path(model_path) / 'model.safetensors.index.json').is_file():
            routers = load_routers(model_path, target_start, num_layers)
        else:
            routers = torch.zeros(num_layers, num_experts, hidden_size)
        self.num_experts = routers.shape[1]
        self.register_buffer('routers', routers)
        self.scale = nn.Parameter(torch.full((num_layers, 1), 0.25))
        if self.num_ref_streams > 1:
            self.stream_weights = nn.Parameter(
                torch.full((num_layers, self.num_ref_streams), 1.0 / self.num_ref_streams)
            )
        else:
            self.stream_weights = None

    def forward(self, ref_hidden):
        if self.stream_weights is not None:
            # ref_hidden: [..., num_ref_streams * hidden_size]
            lead_shape = ref_hidden.shape[:-1]
            x = ref_hidden.float().reshape(*lead_shape, self.num_ref_streams, self.routers.shape[-1])
            x_rms = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            # Mix streams per target layer: [..., num_layers, hidden_size]
            mixed = torch.einsum('...sd,ls->...ld', x_rms, self.stream_weights.float())
            rms = mixed * torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            logits = torch.einsum('...ld,led->...le', rms.to(self.routers.dtype), self.routers)
            return (logits * self.scale).to(ref_hidden.dtype)
        x = ref_hidden.float()
        rms = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        logits = F.linear(rms.to(self.routers.dtype), self.routers.flatten(0, 1))
        logits = logits.reshape(*ref_hidden.shape[:-1], self.num_layers, self.num_experts)
        return (logits * self.scale).to(ref_hidden.dtype)


class RouterResidual(nn.Module):
    def __init__(self, prediction, model_path, width):
        super().__init__()
        self.num_layers = getattr(prediction, 'num_target_layers', 8)
        self.num_experts = getattr(prediction, 'num_experts', 256)
        self.hidden_size = getattr(prediction, 'hidden_size', 2048)
        if model_path and (Path(model_path) / 'model.safetensors.index.json').is_file():
            routers = load_routers(model_path, prediction.target_start, self.num_layers)
        else:
            routers = torch.zeros(self.num_layers, self.num_experts, self.hidden_size)
        self.register_buffer('routers', routers)
        self.branch = nn.Sequential(
            nn.Linear(prediction.input_width, width),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(width, self.num_layers * self.num_experts),
        )
        # Match the original frozen routers at initialization.
        nn.init.zeros_(self.branch[-1].weight)
        nn.init.zeros_(self.branch[-1].bias)

    def forward(self, batch):
        hidden = batch['hidden']
        # P0_1 uses the current embedding for the original routers.
        logits = F.linear(hidden[..., -self.hidden_size:], self.routers.flatten(0, 1)) + self.branch(hidden)
        return logits.reshape(*hidden.shape[:-1], self.num_layers, self.num_experts)
