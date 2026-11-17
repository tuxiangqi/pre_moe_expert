"""Original router projections and the existing P0/intermediate input contracts."""
import json
from pathlib import Path
import torch
from torch import nn
from safetensors import safe_open
from .common import load_embedding


def load_routers(model_path, module):
    root = Path(model_path)
    index = json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    start = int(str(module).upper().removeprefix('P')) * 8
    weights = []
    for layer in range(start, start+8):
        key = f'model.language_model.layers.{layer}.mlp.gate.weight'
        with safe_open(root/index[key], framework='pt', device='cpu') as f:
            weight = f.get_tensor(key).float()
        if weight.shape != (256,2048):
            raise ValueError(f'Unexpected router shape for {key}: {weight.shape}')
        weights.append(weight)
    return torch.stack(weights)


class InputFeatures(nn.Module):
    def __init__(self, module, model_path):
        super().__init__()
        self.p0 = str(module).upper() == 'P0'
        self.width = 2304 if self.p0 else 2048
        if self.p0: self.embedding = load_embedding(model_path).requires_grad_(False)

    def forward(self, batch):
        if self.p0:
            hidden = self.embedding(batch['token_ids']).float()
            return hidden, torch.cat((hidden, batch['previous_logits']), dim=-1)
        return batch['hidden'], batch['hidden']


class RouterPredictor(nn.Module):
    def __init__(self, config, module, model_path, mode):
        super().__init__()
        self.features = InputFeatures(module, model_path)
        self.register_buffer('routers', load_routers(model_path,module))
        self.mode = mode
        if mode != 'frozen':
            width = config.get('residual_width',64) if mode=='residual' else config.get('adapter_rank',64)
            if width < 1: raise ValueError('Residual width / adapter rank must be positive')
            self.branch = nn.Sequential(nn.Linear(self.features.width,width), nn.GELU(),
                                        nn.Dropout(config.get('dropout',0.0)),
                                        nn.Linear(width,2048 if mode=='adapter' else 8*256))
            # Start from the exact frozen-router baseline.
            nn.init.zeros_(self.branch[-1].weight); nn.init.zeros_(self.branch[-1].bias)

    def project(self, hidden):
        # Equivalent to applying each of the eight original target-layer gates.
        return torch.nn.functional.linear(hidden,self.routers.flatten(0,1)).reshape(*hidden.shape[:-1],8,256)

    def forward(self,batch):
        hidden, x = self.features(batch)
        if self.mode=='adapter': return self.project(hidden+self.branch(x))
        logits = self.project(hidden)
        if self.mode=='residual': logits = logits+self.branch(x).reshape_as(logits)
        return logits
