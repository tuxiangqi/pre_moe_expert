"""Causal GRU + Causal Self-Attention + Multi-Stream Dual-Norm Gated Fusion predictors."""
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .p0_progressive import CausalSelfAttentionResidual
from .router_residual import FrozenRouterPrior
from .staged_feedback import RouterFeedback, STAGE1_LAYERS, residual_transform


class DualNormGatedEncoder(nn.Module):
    """Normalize current hidden, optional auxiliary hidden streams (e.g. prev L39), and router features separately, then fuse."""

    def __init__(self, hidden_width, extra_width, width, stream_width=2048):
        super().__init__()
        if hidden_width < stream_width or hidden_width % stream_width != 0:
            raise ValueError(f'hidden_width ({hidden_width}) must be a positive multiple of {stream_width}')
        self.hidden_width = hidden_width
        self.extra_width = extra_width
        self.stream_width = stream_width
        self.num_streams = hidden_width // stream_width

        if self.num_streams == 1:
            self.hidden_norm = nn.LayerNorm(hidden_width)
            self.hidden_proj = nn.Linear(hidden_width, width)
            self.aux_norms = None
            self.aux_projs = None
            if extra_width > 0:
                self.extra_norm = nn.LayerNorm(extra_width)
                self.extra_proj = nn.Linear(extra_width, width)
                self.fusion = nn.Sequential(nn.Linear(3 * width, width), nn.GELU())
            else:
                self.extra_norm = None
                self.extra_proj = None
                self.fusion = None
        else:
            self.hidden_norm = nn.LayerNorm(self.stream_width)
            self.hidden_proj = nn.Linear(self.stream_width, width)
            self.aux_norms = nn.ModuleList(nn.LayerNorm(self.stream_width) for _ in range(self.num_streams - 1))
            self.aux_projs = nn.ModuleList(nn.Linear(self.stream_width, width) for _ in range(self.num_streams - 1))
            if extra_width > 0:
                self.extra_norm = nn.LayerNorm(extra_width)
                self.extra_proj = nn.Linear(extra_width, width)
                in_features = (1 + 2 * (self.num_streams - 1) + 2) * width
            else:
                self.extra_norm = None
                self.extra_proj = None
                in_features = (1 + 2 * (self.num_streams - 1)) * width
            self.fusion = nn.Sequential(
                nn.Linear(in_features, width),
                nn.LayerNorm(width),
                nn.GELU(),
            )

    def forward(self, hidden):
        if self.num_streams == 1:
            h = self.hidden_proj(self.hidden_norm(hidden[..., :self.hidden_width]))
            if self.extra_proj is not None:
                e = self.extra_proj(self.extra_norm(hidden[..., self.hidden_width:]))
                return self.fusion(torch.cat((h, e, h * e), dim=-1))
            return F.gelu(h)

        h0 = self.hidden_proj(self.hidden_norm(hidden[..., :self.stream_width]))
        parts = [h0]
        interactions = []
        for idx, (norm, proj) in enumerate(zip(self.aux_norms, self.aux_projs), start=1):
            chunk = hidden[..., idx * self.stream_width:(idx + 1) * self.stream_width]
            hi = proj(norm(chunk))
            parts.append(hi)
            interactions.append(h0 * hi)
        parts.extend(interactions)
        if self.extra_proj is not None:
            e = self.extra_proj(self.extra_norm(hidden[..., self.hidden_width:]))
            parts.extend((e, h0 * e))
        return self.fusion(torch.cat(parts, dim=-1))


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
    """Multi-stream gated fusion + causal GRU (+ causal attention) + two-stage hybrid feedback (+ optional router prior)."""

    def __init__(
        self,
        prediction,
        model_path=None,
        *,
        width=304,
        backbone_blocks=2,
        gru_layers=1,
        use_attn=False,
        attn_heads=8,
        use_router_prior=False,
        dropout=0.1,
        compact_stream_proj_dim=None,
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
        self.num_experts = getattr(prediction, 'num_experts', 256)
        self.hidden_size = getattr(prediction, 'hidden_size', 2048)
        self.hc_count = getattr(prediction, 'hc_count', 1)
        self.is_p0_token_emb = bool(prediction.previous_token and prediction.token_embedding)
        self.num_curr_ref_streams = self.hc_count * (1 + len(getattr(prediction, 'aux_curr_hidden_layers', ())))
        hidden_width = 2 * width
        base_width = prediction.input_width - prediction.extra_input_width

        if compact_stream_proj_dim is not None:
            from .chained_gru import HC4StreamGatedEncoder
            self.encoder = HC4StreamGatedEncoder(
                base_width,
                prediction.extra_input_width,
                width,
                stream_width=self.hidden_size,
                stream_proj_dim=compact_stream_proj_dim,
            )
        else:
            self.encoder = DualNormGatedEncoder(base_width, prediction.extra_input_width, width, stream_width=self.hidden_size)
        self.temporal = CausalGRUResidual(width, num_layers=gru_layers, dropout=dropout)
        self.attn = CausalSelfAttentionResidual(width, num_heads=attn_heads, dropout=dropout) if use_attn else None
        self.blocks = nn.ModuleList(
            residual_transform(width, hidden_width) for _ in range(backbone_blocks)
        )
        self.head1 = nn.Linear(width, stage1_layers * self.num_experts)
        self.head2 = nn.Linear(width, (num_layers - stage1_layers) * self.num_experts)
        self.hidden_feedback = residual_transform(width, hidden_width)
        self.g_h = nn.Parameter(torch.tensor(-3.0))
        self.router_feedback = RouterFeedback(stage1_layers, width, num_experts=self.num_experts)
        self.g_r = nn.Parameter(torch.tensor(-3.0))
        self.router_prior = (
            FrozenRouterPrior(
                model_path,
                prediction.target_start,
                num_layers,
                num_experts=self.num_experts,
                hidden_size=self.hidden_size,
                num_ref_streams=1 if self.is_p0_token_emb else self.num_curr_ref_streams,
            )
            if use_router_prior
            else None
        )

    def forward(self, batch):
        hidden = batch['hidden']
        z = self.temporal(self.encoder(hidden))
        if self.attn is not None:
            z = self.attn(z)
        flat = z.flatten(0, -2)
        for block in self.blocks:
            flat = flat + block(flat)
        stage1 = self.head1(flat).reshape(-1, self.stage1_layers, self.num_experts)
        z2 = flat + self.g_h.sigmoid() * self.hidden_feedback(flat)
        z2 = z2 + self.g_r.sigmoid() * self.router_feedback(stage1)
        stage2 = self.head2(z2).reshape(-1, self.num_layers - self.stage1_layers, self.num_experts)
        out = torch.cat((stage1, stage2), dim=1).reshape(*hidden.shape[:-1], self.num_layers, self.num_experts)
        if self.router_prior is not None:
            if self.is_p0_token_emb:
                emb_offset = self.hc_count * self.hidden_size
                out = out + self.router_prior(hidden[..., emb_offset:emb_offset + self.hidden_size])
            else:
                out = out + self.router_prior(hidden[..., :self.num_curr_ref_streams * self.hidden_size])
        return out


class PreLNDepthGRU(nn.Module):
    """Dual-norm gated fusion + causal GRU + deep Pre-LN ResMLP for P1-P4."""

    def __init__(self, prediction, *, width=304, depth=6, gru_layers=1, dropout=0.1):
        super().__init__()
        self.num_layers = getattr(prediction, 'num_target_layers', 8)
        self.num_experts = getattr(prediction, 'num_experts', 256)
        self.hidden_size = getattr(prediction, 'hidden_size', 2048)
        base_width = prediction.input_width - prediction.extra_input_width
        self.encoder = DualNormGatedEncoder(base_width, prediction.extra_input_width, width, stream_width=self.hidden_size)
        self.temporal = CausalGRUResidual(width, num_layers=gru_layers, dropout=dropout)
        self.blocks = nn.ModuleList(
            PreLNResBlock(width, width, dropout=dropout) for _ in range(depth)
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, self.num_layers * self.num_experts))

    def forward(self, batch):
        hidden = batch['hidden']
        z = self.temporal(self.encoder(hidden))
        for block in self.blocks:
            z = block(z)
        return self.head(z).reshape(*hidden.shape[:-1], self.num_layers, self.num_experts)


def build_staged_gru(
    prediction,
    model_path,
    *,
    width=304,
    backbone_blocks=2,
    gru_layers=1,
    use_attn=False,
    attn_heads=8,
    use_router_prior=False,
    dropout=0.1,
    compact_stream_proj_dim=None,
):
    return StagedGRUHybrid(
        prediction,
        model_path,
        width=width,
        backbone_blocks=backbone_blocks,
        gru_layers=gru_layers,
        use_attn=use_attn,
        attn_heads=attn_heads,
        use_router_prior=use_router_prior,
        dropout=dropout,
        compact_stream_proj_dim=compact_stream_proj_dim,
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
# Strictly <= 6.6M parameter variants for dual-stream (P1) and single-stream (P2..P9), including router prior buffers.
staged_gru_attn_w384 = partial(build_staged_gru, width=384, backbone_blocks=2, gru_layers=1, use_attn=True, attn_heads=8)
staged_gru2_attn_w360 = partial(build_staged_gru, width=360, backbone_blocks=2, gru_layers=2, use_attn=True, attn_heads=8)
staged_gru_attn_w312_prior = partial(
    build_staged_gru,
    width=312,
    backbone_blocks=2,
    gru_layers=1,
    use_attn=True,
    attn_heads=8,
    use_router_prior=True,
)
staged_gru_attn_w440 = partial(build_staged_gru, width=440, backbone_blocks=2, gru_layers=1, use_attn=True, attn_heads=8)
staged_gru2_attn_w400 = partial(build_staged_gru, width=400, backbone_blocks=2, gru_layers=2, use_attn=True, attn_heads=8)
staged_gru2_attn_w320_prior = partial(
    build_staged_gru,
    width=320,
    backbone_blocks=2,
    gru_layers=2,
    use_attn=True,
    attn_heads=8,
    use_router_prior=True,
)
staged_gru2_attn_w640 = partial(build_staged_gru, width=640, backbone_blocks=3, gru_layers=2, use_attn=True, attn_heads=10)
staged_gru2_attn_w640_prior = partial(
    build_staged_gru,
    width=640,
    backbone_blocks=3,
    gru_layers=2,
    use_attn=True,
    attn_heads=10,
    use_router_prior=True,
)
preln_depth_gru = partial(build_preln_depth_gru, width=304, depth=6, gru_layers=1)

# 4-stream Hyper-Connection staged GRU + Attention variants (<= 6.60M total parameters).
hc4_staged_gru_attn_w288_prior = partial(
    build_staged_gru,
    width=288,
    backbone_blocks=2,
    gru_layers=1,
    use_attn=True,
    attn_heads=8,
    use_router_prior=True,
    compact_stream_proj_dim=128,
)
hc4_staged_gru_attn_w336 = partial(
    build_staged_gru,
    width=336,
    backbone_blocks=2,
    gru_layers=1,
    use_attn=True,
    attn_heads=8,
    use_router_prior=False,
    compact_stream_proj_dim=128,
)
