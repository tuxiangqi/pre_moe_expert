"""Causal GRU + Causal Self-Attention + Dual-Norm Gated Fusion predictors for P1-P4."""
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .p0_progressive import CausalSelfAttentionResidual
from .staged_feedback import RouterFeedback, STAGE1_LAYERS, residual_transform


class DualNormGatedEncoder(nn.Module):
    """Normalize current hidden and router history separately, then fuse via gated interaction."""

    def __init__(self, hidden_width, extra_width, width):
        super().__init__()
        self.hidden_width = hidden_width
        self.extra_width = extra_width
        self.hidden_norm = nn.LayerNorm(hidden_width)
        self.hidden_proj = nn.Linear(hidden_width, width)
        if extra_width > 0:
            self.extra_norm = nn.LayerNorm(extra_width)
            self.extra_proj = nn.Linear(extra_width, width)
            self.fusion = nn.Sequential(nn.Linear(3 * width, width), nn.GELU())
        else:
            self.extra_norm = None
            self.extra_proj = None
            self.fusion = None

    def forward(self, hidden):
        h = self.hidden_proj(self.hidden_norm(hidden[..., :self.hidden_width]))
        if self.extra_proj is not None:
            e = self.extra_proj(self.extra_norm(hidden[..., self.hidden_width:]))
            return self.fusion(torch.cat((h, e, h * e), dim=-1))
        return F.gelu(h)


class CausalGRUResidual(nn.Module):
    """Unidirectional (strictly causal) GRU residual block for multi-step token context."""

    def __init__(self, width, num_layers=1, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.gru = nn.GRU(
            width,
            width,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, z):
        normed = self.norm(z)
        if normed.ndim == 2:
            out, _ = self.gru(normed.unsqueeze(1))
            out = out.squeeze(1)
        else:
            out, _ = self.gru(normed)
        return z + self.gate.sigmoid() * out


class PreLNResBlock(nn.Module):
    def __init__(self, width, hidden_width, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.net = nn.Sequential(
            nn.Linear(width, hidden_width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_width, width),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(self.norm(x))


class StagedGRUHybrid(nn.Module):
    """Dual-norm gated fusion + causal GRU (+ optional causal attention) + two-stage hybrid feedback for P1-P4."""

    def __init__(
        self,
        prediction,
        *,
        width=304,
        backbone_blocks=2,
        gru_layers=1,
        use_attn=False,
        attn_heads=8,
        dropout=0.1,
    ):
        super().__init__()
        num_layers = getattr(prediction, 'num_target_layers', 8)
        if num_layers == 8 and prediction.target_start in STAGE1_LAYERS:
            stage1_layers = STAGE1_LAYERS[prediction.target_start]
        elif num_layers >= 2:
            stage1_layers = num_layers // 2
        else:
            raise ValueError('StagedGRUHybrid requires at least 2 target layers')
        self.num_layers = num_layers
        self.stage1_layers = stage1_layers
        hidden_width = 2 * width
        base_width = prediction.input_width - prediction.extra_input_width

        self.encoder = DualNormGatedEncoder(base_width, prediction.extra_input_width, width)
        self.temporal = CausalGRUResidual(width, num_layers=gru_layers, dropout=dropout)
        self.attn = CausalSelfAttentionResidual(width, num_heads=attn_heads, dropout=dropout) if use_attn else None
        self.blocks = nn.ModuleList(
            residual_transform(width, hidden_width) for _ in range(backbone_blocks)
        )
        self.head1 = nn.Linear(width, stage1_layers * 256)
        self.head2 = nn.Linear(width, (num_layers - stage1_layers) * 256)
        self.hidden_feedback = residual_transform(width, hidden_width)
        self.g_h = nn.Parameter(torch.tensor(-3.0))
        self.router_feedback = RouterFeedback(stage1_layers, width)
        self.g_r = nn.Parameter(torch.tensor(-3.0))

    def forward(self, batch):
        hidden = batch['hidden']
        z = self.temporal(self.encoder(hidden))
        if self.attn is not None:
            z = self.attn(z)
        flat = z.flatten(0, -2)
        for block in self.blocks:
            flat = flat + block(flat)
        stage1 = self.head1(flat).reshape(-1, self.stage1_layers, 256)
        z2 = flat + self.g_h.sigmoid() * self.hidden_feedback(flat)
        z2 = z2 + self.g_r.sigmoid() * self.router_feedback(stage1)
        stage2 = self.head2(z2).reshape(-1, self.num_layers - self.stage1_layers, 256)
        return torch.cat((stage1, stage2), dim=1).reshape(*hidden.shape[:-1], self.num_layers, 256)


class PreLNDepthGRU(nn.Module):
    """Dual-norm gated fusion + causal GRU + deep Pre-LN ResMLP for P1-P4."""

    def __init__(self, prediction, *, width=304, depth=6, gru_layers=1, dropout=0.1):
        super().__init__()
        self.num_layers = getattr(prediction, 'num_target_layers', 8)
        base_width = prediction.input_width - prediction.extra_input_width
        self.encoder = DualNormGatedEncoder(base_width, prediction.extra_input_width, width)
        self.temporal = CausalGRUResidual(width, num_layers=gru_layers, dropout=dropout)
        self.blocks = nn.ModuleList(
            PreLNResBlock(width, width, dropout=dropout) for _ in range(depth)
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, self.num_layers * 256))

    def forward(self, batch):
        hidden = batch['hidden']
        z = self.temporal(self.encoder(hidden))
        for block in self.blocks:
            z = block(z)
        return self.head(z).reshape(*hidden.shape[:-1], self.num_layers, 256)


def build_staged_gru(
    prediction,
    model_path,
    *,
    width=304,
    backbone_blocks=2,
    gru_layers=1,
    use_attn=False,
    attn_heads=8,
    dropout=0.1,
):
    return StagedGRUHybrid(
        prediction,
        width=width,
        backbone_blocks=backbone_blocks,
        gru_layers=gru_layers,
        use_attn=use_attn,
        attn_heads=attn_heads,
        dropout=dropout,
    )


def build_preln_depth_gru(prediction, model_path, *, width=304, depth=6, gru_layers=1, dropout=0.1):
    return PreLNDepthGRU(
        prediction,
        width=width,
        depth=depth,
        gru_layers=gru_layers,
        dropout=dropout,
    )


staged_gru_hybrid = partial(build_staged_gru, width=304, backbone_blocks=2, gru_layers=1)
staged_gru2_hybrid = partial(build_staged_gru, width=304, backbone_blocks=2, gru_layers=2)
staged_gru_w448 = partial(build_staged_gru, width=448, backbone_blocks=2, gru_layers=1)
staged_gru_attn = partial(build_staged_gru, width=304, backbone_blocks=2, gru_layers=1, use_attn=True, attn_heads=8)
staged_gru_attn_w448 = partial(build_staged_gru, width=448, backbone_blocks=2, gru_layers=1, use_attn=True, attn_heads=8)
preln_depth_gru = partial(build_preln_depth_gru, width=304, depth=6, gru_layers=1)
