"""Add the previous token's router outputs to an existing predictor."""
from dataclasses import replace

import torch
from torch import nn

from . import build_model


class RouterHistoryPredictor(nn.Module):
    def __init__(self, model_config, prediction, model_path):
        super().__init__()
        self.project = nn.Linear(256, 32)
        num_layers = getattr(prediction, 'num_target_layers', 8)
        extended = replace(prediction, extra_input_width=num_layers * self.project.out_features)
        self.backbone = build_model(model_config, extended, model_path)

    def forward(self, batch):
        history = self.project(batch['router_history']).flatten(-2)
        history = history.masked_fill(~batch['has_router_history'].unsqueeze(-1), 0)
        hidden = torch.cat((batch['hidden'], history.to(batch['hidden'].dtype)), dim=-1)
        return self.backbone({**batch, 'hidden': hidden})
