"""Shared features followed by eight separately parameterized MLP heads."""
import torch
from torch import nn
from .router_common import InputFeatures
from .resmlp import Block


class LayerHeads(nn.Module):
    def __init__(self,config,module,model_path):
        super().__init__()
        self.features = InputFeatures(module,model_path)
        width = config.get('width',192)
        head_width = config.get('head_width',64)
        depth = config.get('layers',1)
        dropout = config.get('dropout',0.1)
        if min(width,head_width)<1 or depth<0: raise ValueError('Invalid head dimensions/depth')
        shared=[]; size=self.features.width
        for _ in range(depth):
            shared.extend([nn.Linear(size,width),nn.GELU(),nn.Dropout(dropout)]); size=width
        self.shared=nn.Sequential(*shared)
        self.heads=nn.ModuleList()
        for _ in range(8):
            blocks=[nn.Linear(size,head_width),nn.GELU()]
            if config.get('head_residual',False): blocks.append(Block(head_width,dropout))
            blocks.extend([nn.Dropout(dropout),nn.Linear(head_width,256)])
            self.heads.append(nn.Sequential(*blocks))

    def forward(self,batch):
        _,x=self.features(batch)
        x=self.shared(x)
        return torch.stack([head(x) for head in self.heads],dim=-2)


def build(config,module,model_path): return LayerHeads(config,module,model_path)
