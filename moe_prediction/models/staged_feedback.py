"""Two-stage expert predictors for P1–P4."""
import torch
from torch import nn
from torch.nn import functional as F


STAGE1_LAYERS = {8: 4, 16: 4, 24: 2, 32: 3}


def residual_transform(width, hidden_width):
    return nn.Sequential(
        nn.LayerNorm(width), nn.Linear(width, hidden_width), nn.GELU(), nn.Linear(hidden_width, width)
    )


class RouterFeedback(nn.Module):
    def __init__(self, stage1_layers, width, num_experts=256):
        super().__init__()
        embedding_width = 64
        self.expert_embeddings = nn.Parameter(torch.empty(stage1_layers, num_experts, embedding_width))
        nn.init.normal_(self.expert_embeddings, std=embedding_width ** -0.5)
        self.project = nn.Sequential(
            nn.LayerNorm(stage1_layers * embedding_width), nn.Linear(stage1_layers * embedding_width, width)
        )

    def forward(self, logits):
        logits = logits.detach()
        # Softmax of log-sigmoid is normalized sigmoid, even for very negative logits.
        weights = F.logsigmoid(logits.float()).softmax(dim=-1)
        weights = weights.to(self.expert_embeddings.dtype).transpose(0, 1)
        pooled = torch.bmm(weights, self.expert_embeddings).transpose(0, 1)
        return self.project(pooled.flatten(1))


class StagedFeedback(nn.Module):
    def __init__(self, prediction, *, width=256, backbone_blocks=1, hidden_feedback=False, router_feedback=False):
        super().__init__()
        stage1_layers = STAGE1_LAYERS.get(prediction.target_start)
        if stage1_layers is None:
            raise ValueError('Staged feedback is supported for P1–P4')
        num_experts = getattr(prediction, 'num_experts', 256)
        self.num_experts = num_experts
        hidden_width = 2 * width
        input_width = prediction.input_width
        self.original_input_width = input_width - prediction.extra_input_width
        self.stage1_layers = stage1_layers
        self.encoder = nn.Sequential(nn.LayerNorm(self.original_input_width), nn.Linear(input_width, width), nn.GELU())
        self.backbone_residual = residual_transform(width, hidden_width)
        self.extra_backbone_blocks = nn.ModuleList(
            residual_transform(width, hidden_width) for _ in range(backbone_blocks - 1)
        )
        self.head1 = nn.Linear(width, stage1_layers * num_experts)
        self.head2 = nn.Linear(width, (8 - stage1_layers) * num_experts)
        self.hidden_feedback = None
        self.router_feedback = None
        if hidden_feedback:
            self.hidden_feedback = residual_transform(width, hidden_width)
            self.g_h = nn.Parameter(torch.tensor(-3.0))
        if router_feedback:
            self.router_feedback = RouterFeedback(stage1_layers, width, num_experts=num_experts)
            self.g_r = nn.Parameter(torch.tensor(-3.0))

    def forward(self, batch):
        hidden = batch['hidden']
        flat = hidden.flatten(0, -2)
        x = self.encoder[0](flat[..., :self.original_input_width])
        if flat.shape[-1] > self.original_input_width:
            x = torch.cat((x, flat[..., self.original_input_width:]), dim=-1)
        x = self.encoder[2](self.encoder[1](x))
        z = x + self.backbone_residual(x)
        for block in self.extra_backbone_blocks:
            z = z + block(z)
        stage1 = self.head1(z).reshape(-1, self.stage1_layers, self.num_experts)

        z2 = z
        if self.hidden_feedback is not None:
            z2 = z2 + self.g_h.sigmoid() * self.hidden_feedback(z)
        if self.router_feedback is not None:
            z2 = z2 + self.g_r.sigmoid() * self.router_feedback(stage1)
        stage2 = self.head2(z2).reshape(-1, 8 - self.stage1_layers, self.num_experts)
        return torch.cat((stage1, stage2), dim=1).reshape(*hidden.shape[:-1], 8, self.num_experts)
