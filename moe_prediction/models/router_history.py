"""Add previous-token and executed current-token router outputs to an existing predictor."""
from dataclasses import replace

import torch
from torch import nn

from . import build_model


class RouterHistoryPredictor(nn.Module):
    def __init__(self, model_config, prediction, model_path):
        super().__init__()
        num_experts = getattr(prediction, 'num_experts', 256)
        self.project = nn.Linear(num_experts, 32)
        num_layers = getattr(prediction, 'num_target_layers', 8)
        curr_layers = len(getattr(prediction, 'curr_router_layers', ()))
        self.curr_project = nn.Linear(num_experts, 32) if curr_layers > 0 else None
        extra_width = (num_layers + curr_layers) * self.project.out_features
        extended = replace(prediction, extra_input_width=extra_width)
        self.backbone = build_model(model_config, extended, model_path)

    def forward(self, batch):
        spec_masked = batch.get('spec_verify_masked')
        history = self.project(batch['router_history']).flatten(-2)
        if spec_masked is not None:
            # Preserve the projected shared router mask on masked draft slots;
            # only zero out unmasked slots that genuinely have no previous-step history.
            zero_hist = (~batch['has_router_history']) & (~spec_masked)
            history = history.masked_fill(zero_hist.unsqueeze(-1), 0)
        else:
            history = history.masked_fill(~batch['has_router_history'].unsqueeze(-1), 0)
        parts = [batch['hidden'], history.to(batch['hidden'].dtype)]
        if self.curr_project is not None:
            curr = self.curr_project(batch['curr_router']).flatten(-2)
            if spec_masked is None:
                curr = curr.masked_fill(~batch['mask'].unsqueeze(-1), 0)
            parts.append(curr.to(batch['hidden'].dtype))
        hidden = torch.cat(parts, dim=-1)
        return self.backbone({**batch, 'hidden': hidden})
