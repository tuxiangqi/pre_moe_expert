"""Chained layer-by-layer predictors with differentiable sparse Top-K feedback and hidden-space router prior."""
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .p0_progressive import CausalSelfAttentionResidual
from .p_gru import CausalGRUResidual, DualNormGatedEncoder, PreLNResBlock
from .router_residual import load_routers


class SparseTopKFeedback(nn.Module):
    """Embed only the Top-K predicted experts (eliminating 240-expert background noise) with differentiable weights."""

    def __init__(self, width, top_k=16, emb_dim=64, num_experts=256):
        super().__init__()
        self.top_k = top_k
        self.expert_embeddings = nn.Parameter(torch.empty(num_experts, emb_dim))
        nn.init.normal_(self.expert_embeddings, std=emb_dim ** -0.5)
        self.proj = nn.Sequential(
            nn.LayerNorm(emb_dim),
            nn.Linear(emb_dim, width),
        )

    def forward(self, logits):
        k = min(self.top_k, logits.size(-1))
        top_vals, top_idx = logits.float().topk(k, dim=-1)
        probs = F.softmax(top_vals, dim=-1).to(self.expert_embeddings.dtype)
        emb = F.embedding(top_idx, self.expert_embeddings)
        pooled = (probs.unsqueeze(-1) * emb).sum(dim=-2)
        return self.proj(pooled)


class HC4StreamGatedEncoder(nn.Module):
    """Compact multi-stream encoder for 4-stream Hyper-Connection states (e.g., [4, 2048]) + router features."""

    def __init__(self, hidden_width, extra_width, width, stream_width=2048, stream_proj_dim=128,
                 stream_interaction=False):
        super().__init__()
        if hidden_width < stream_width or hidden_width % stream_width != 0:
            raise ValueError(f'hidden_width ({hidden_width}) must be a positive multiple of {stream_width}')
        self.hidden_width = hidden_width
        self.extra_width = extra_width
        self.stream_width = stream_width
        self.num_streams = hidden_width // stream_width
        self.stream_interaction = bool(stream_interaction and self.num_streams > 1)
        self.norms = nn.ModuleList(nn.LayerNorm(stream_width) for _ in range(self.num_streams))
        self.projs = nn.ModuleList(nn.Linear(stream_width, stream_proj_dim) for _ in range(self.num_streams))
        concat_dim = self.num_streams * stream_proj_dim * (2 if self.stream_interaction else 1)
        self.stream_mix = nn.Sequential(
            nn.Linear(concat_dim, width),
            nn.LayerNorm(width),
            nn.GELU(),
        )
        if extra_width > 0:
            self.extra_norm = nn.LayerNorm(extra_width)
            self.extra_proj = nn.Linear(extra_width, width)
            self.fusion = nn.Sequential(
                nn.Linear(3 * width, width),
                nn.LayerNorm(width),
                nn.GELU(),
            )
        else:
            self.extra_norm = None
            self.extra_proj = None
            self.fusion = None

    def forward(self, hidden):
        parts = []
        for idx, (norm, proj) in enumerate(zip(self.norms, self.projs)):
            chunk = hidden[..., idx * self.stream_width:(idx + 1) * self.stream_width]
            parts.append(proj(norm(chunk)))
        if self.stream_interaction:
            stacked = torch.stack(parts, dim=-2)
            mean_stream = stacked.mean(dim=-2, keepdim=True)
            inter = (stacked * mean_stream).flatten(-2)
            h = self.stream_mix(torch.cat((*parts, inter), dim=-1))
        else:
            h = self.stream_mix(torch.cat(parts, dim=-1))
        if self.extra_proj is not None:
            e = self.extra_proj(self.extra_norm(hidden[..., self.hidden_width:]))
            return self.fusion(torch.cat((h, e, h * e), dim=-1))
        return h


class DeltaHRouterPrior(nn.Module):
    """Predict low-rank hidden-state evolution delta_h per target layer and project via frozen LLM router weights."""

    def __init__(self, model_path, target_start, num_layers, width, rank=80, init_scale=2.5,
                 num_experts=256, hidden_size=2048, num_ref_streams=1, dynamic_stream_gate=False):
        super().__init__()
        self.num_layers = num_layers
        self.num_ref_streams = int(num_ref_streams)
        self.dynamic_stream_gate = bool(dynamic_stream_gate and self.num_ref_streams > 1)
        if model_path and (Path(model_path) / 'model.safetensors.index.json').is_file():
            routers = load_routers(model_path, target_start, num_layers)
        else:
            routers = torch.zeros(num_layers, num_experts, hidden_size)
        self.register_buffer('routers', routers)
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(num_layers))
        self.downs = nn.ModuleList(nn.Linear(width, rank) for _ in range(num_layers))
        self.up = nn.Linear(rank, routers.shape[-1], bias=False)
        # Start from exact zero-shot router projection at step 0, then learn cross-layer hidden drift.
        nn.init.zeros_(self.up.weight)
        self.scale = nn.Parameter(torch.full((num_layers,), float(init_scale)))
        if self.dynamic_stream_gate:
            self.stream_weights = None
            self.stream_gates = nn.ModuleList(nn.Linear(width, self.num_ref_streams) for _ in range(num_layers))
            for gate in self.stream_gates:
                nn.init.zeros_(gate.weight)
                nn.init.constant_(gate.bias, 1.0 / self.num_ref_streams)
        elif self.num_ref_streams > 1:
            self.stream_gates = None
            self.stream_weights = nn.Parameter(
                torch.full((num_layers, self.num_ref_streams), 1.0 / self.num_ref_streams)
            )
        else:
            self.stream_gates = None
            self.stream_weights = None

    def layer_logits(self, layer_idx, state, ref_hidden):
        normed_state = self.norms[layer_idx](state)
        u = F.gelu(self.downs[layer_idx](normed_state))
        delta_h = self.up(u).float()
        if self.stream_gates is not None:
            # Token-conditioned 4-stream HC demixing (mirrors Qwen4's block_inject_weight).
            x = ref_hidden.float()
            x_rms = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            w_mix = self.stream_gates[layer_idx](normed_state).float().unsqueeze(-1)
            mixed = (x_rms * w_mix).sum(dim=1)
            ref_rms = mixed * torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        elif self.stream_weights is not None:
            # ref_hidden: [N, num_ref_streams, hidden_size]
            x = ref_hidden.float()
            x_rms = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            w_mix = self.stream_weights[layer_idx].float().view(1, self.num_ref_streams, 1)
            mixed = (x_rms * w_mix).sum(dim=1)
            ref_rms = mixed * torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        else:
            ref_rms = ref_hidden.float() * torch.rsqrt(ref_hidden.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        h_hat = ref_rms + delta_h
        rms = h_hat * torch.rsqrt(h_hat.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        w = self.routers[layer_idx]
        logits = F.linear(rms.to(w.dtype), w)
        return (logits * self.scale[layer_idx]).to(state.dtype)


class ChainedGRUPredictor(nn.Module):
    """Multi-stream gated encoder + Causal GRU + Causal Attention + sequential layer-by-layer Top-K chain."""

    def __init__(
        self,
        prediction,
        model_path=None,
        *,
        width=384,
        backbone_blocks=2,
        gru_layers=2,
        attn_heads=8,
        use_router_prior=False,
        delta_rank=80,
        prior_init_scale=2.5,
        top_k_feedback=16,
        dropout=0.1,
        compact_stream_proj_dim=None,
        dynamic_stream_gate=False,
        stream_interaction=False,
    ):
        super().__init__()
        num_layers = getattr(prediction, 'num_target_layers', 8)
        if num_layers < 1:
            raise ValueError('num_target_layers must be at least 1')
        self.num_layers = num_layers
        self.num_experts = getattr(prediction, 'num_experts', 256)
        self.hidden_size = getattr(prediction, 'hidden_size', 2048)
        self.hc_count = getattr(prediction, 'hc_count', 1)
        self.is_p0_token_emb = bool(prediction.previous_token and prediction.token_embedding)
        self.num_curr_ref_streams = self.hc_count * (1 + len(getattr(prediction, 'aux_curr_hidden_layers', ())))
        base_width = prediction.input_width - prediction.extra_input_width

        if compact_stream_proj_dim is not None:
            self.encoder = HC4StreamGatedEncoder(
                base_width,
                prediction.extra_input_width,
                width,
                stream_width=self.hidden_size,
                stream_proj_dim=compact_stream_proj_dim,
                stream_interaction=stream_interaction,
            )
        else:
            self.encoder = DualNormGatedEncoder(
                base_width, prediction.extra_input_width, width, stream_width=self.hidden_size
            )
        max_draft_len = int(getattr(prediction, 'max_draft_len', 0))
        self.slot_pos_emb = nn.Parameter(torch.zeros(1, max_draft_len, width)) if max_draft_len > 0 else None
        self.temporal = CausalGRUResidual(width, num_layers=gru_layers, dropout=dropout)
        self.attn = CausalSelfAttentionResidual(width, num_heads=attn_heads, dropout=dropout)
        self.blocks = nn.ModuleList(
            PreLNResBlock(width, 2 * width, dropout=dropout) for _ in range(backbone_blocks)
        )

        self.heads = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, self.num_experts))
            for _ in range(num_layers)
        )
        transitions = max(0, num_layers - 1)
        self.step_blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(width, width),
            )
            for _ in range(transitions)
        )
        self.router_feedbacks = nn.ModuleList(
            SparseTopKFeedback(width, top_k=top_k_feedback, emb_dim=64, num_experts=self.num_experts)
            for _ in range(transitions)
        )
        self.g_h = nn.Parameter(torch.zeros(transitions))
        self.g_r = nn.Parameter(torch.zeros(transitions))

        self.router_prior = (
            DeltaHRouterPrior(
                model_path,
                prediction.target_start,
                num_layers,
                width=width,
                rank=delta_rank,
                init_scale=prior_init_scale,
                num_experts=self.num_experts,
                hidden_size=self.hidden_size,
                num_ref_streams=1 if self.is_p0_token_emb else self.num_curr_ref_streams,
                dynamic_stream_gate=dynamic_stream_gate,
            )
            if use_router_prior
            else None
        )

    def forward(self, batch):
        hidden = batch['hidden']
        x = self.encoder(hidden)
        if self.slot_pos_emb is not None:
            x = x + self.slot_pos_emb[:, :x.size(1), :]
        z = self.attn(self.temporal(x))
        for block in self.blocks:
            z = block(z)

        state = z.flatten(0, -2)
        if self.router_prior is not None:
            if self.is_p0_token_emb:
                emb_offset = self.hc_count * self.hidden_size
                ref_flat = hidden[..., emb_offset:emb_offset + self.hidden_size].flatten(0, -2)
            elif self.num_curr_ref_streams > 1:
                ref_flat = hidden[..., :self.num_curr_ref_streams * self.hidden_size].reshape(
                    -1, self.num_curr_ref_streams, self.hidden_size
                )
            else:
                ref_flat = hidden[..., :self.hidden_size].flatten(0, -2)
        else:
            ref_flat = None

        layer_outputs = []
        for idx in range(self.num_layers):
            logits = self.heads[idx](state)
            if self.router_prior is not None:
                logits = logits + self.router_prior.layer_logits(idx, state, ref_flat)
            layer_outputs.append(logits)
            if idx < self.num_layers - 1:
                gh = self.g_h[idx].sigmoid()
                gr = self.g_r[idx].sigmoid()
                state = (
                    state
                    + gh * self.step_blocks[idx](state)
                    + gr * self.router_feedbacks[idx](logits)
                )

        return torch.stack(layer_outputs, dim=1).reshape(*hidden.shape[:-1], self.num_layers, self.num_experts)


def build_chained_gru(
    prediction,
    model_path,
    *,
    width=384,
    backbone_blocks=2,
    gru_layers=2,
    attn_heads=8,
    use_router_prior=False,
    delta_rank=80,
    prior_init_scale=2.5,
    top_k_feedback=16,
    dropout=0.1,
    compact_stream_proj_dim=None,
    dynamic_stream_gate=False,
    stream_interaction=False,
):
    return ChainedGRUPredictor(
        prediction,
        model_path,
        width=width,
        backbone_blocks=backbone_blocks,
        gru_layers=gru_layers,
        attn_heads=attn_heads,
        use_router_prior=use_router_prior,
        delta_rank=delta_rank,
        prior_init_scale=prior_init_scale,
        top_k_feedback=top_k_feedback,
        dropout=dropout,
        compact_stream_proj_dim=compact_stream_proj_dim,
        dynamic_stream_gate=dynamic_stream_gate,
        stream_interaction=stream_interaction,
    )


# Dual-stream variants (P0, P1, P2, P3 where base_width=4096) — strictly <= 6.60M total (trainable + buffers).
p0_chain_w352 = partial(build_chained_gru, width=352, backbone_blocks=2, gru_layers=2, attn_heads=8)
p0_chain_w280_prior = partial(
    build_chained_gru,
    width=280,
    backbone_blocks=1,
    gru_layers=2,
    attn_heads=8,
    use_router_prior=True,
    delta_rank=64,
    prior_init_scale=1.2,
)

dual_chain_w352 = partial(build_chained_gru, width=352, backbone_blocks=2, gru_layers=2, attn_heads=8)
dual_chain_w280_prior = partial(
    build_chained_gru,
    width=280,
    backbone_blocks=1,
    gru_layers=2,
    attn_heads=8,
    use_router_prior=True,
    delta_rank=64,
    prior_init_scale=2.5,
)

# Single-stream variants (P4..P9 where base_width=2048) — strictly <= 6.60M total (trainable + buffers).
single_chain_w384 = partial(build_chained_gru, width=384, backbone_blocks=2, gru_layers=2, attn_heads=8)
single_chain_w296_prior = partial(
    build_chained_gru,
    width=296,
    backbone_blocks=2,
    gru_layers=2,
    attn_heads=8,
    use_router_prior=True,
    delta_rank=64,
    prior_init_scale=3.0,
)

# 4-stream Hyper-Connection variants (base_width=8192) — strictly <= 6.60M total (trainable + buffers).
hc4_chain_w280_prior = partial(
    build_chained_gru,
    width=280,
    backbone_blocks=1,
    gru_layers=2,
    attn_heads=8,
    use_router_prior=True,
    delta_rank=64,
    prior_init_scale=2.5,
    compact_stream_proj_dim=128,
    dynamic_stream_gate=True,
)
hc4_chain_w336 = partial(
    build_chained_gru,
    width=336,
    backbone_blocks=2,
    gru_layers=2,
    attn_heads=8,
    use_router_prior=False,
    compact_stream_proj_dim=128,
)
hc4_chain_w256_prior_deep = partial(
    build_chained_gru,
    width=256,
    backbone_blocks=2,
    gru_layers=2,
    attn_heads=8,
    use_router_prior=True,
    delta_rank=64,
    prior_init_scale=2.5,
    compact_stream_proj_dim=128,
    dynamic_stream_gate=True,
)
hc4_p0_chain_w256_prior = partial(
    build_chained_gru,
    width=256,
    backbone_blocks=1,
    gru_layers=2,
    attn_heads=8,
    use_router_prior=True,
    delta_rank=64,
    prior_init_scale=1.2,
    compact_stream_proj_dim=112,
    dynamic_stream_gate=False,
)
hc4_chain_w280_v2_prior = partial(
    build_chained_gru,
    width=280,
    backbone_blocks=1,
    gru_layers=2,
    attn_heads=8,
    use_router_prior=True,
    delta_rank=96,
    prior_init_scale=2.5,
    compact_stream_proj_dim=128,
    dynamic_stream_gate=True,
    stream_interaction=True,
)
hc4_p0_chain_w352_v2 = partial(
    build_chained_gru,
    width=352,
    backbone_blocks=2,
    gru_layers=2,
    attn_heads=8,
    use_router_prior=False,
    compact_stream_proj_dim=112,
    stream_interaction=True,
)

# High-capacity 5-module long-window variants (~12M-18M trainable params, ~12-18MB in Q8_0).
hc4_chain_w448_prior_xl = partial(
    build_chained_gru,
    width=448,
    backbone_blocks=2,
    gru_layers=2,
    attn_heads=8,
    use_router_prior=True,
    delta_rank=128,
    prior_init_scale=2.5,
    compact_stream_proj_dim=192,
    dynamic_stream_gate=True,
    stream_interaction=True,
)
hc4_chain_w512_prior_xxl = partial(
    build_chained_gru,
    width=512,
    backbone_blocks=3,
    gru_layers=2,
    attn_heads=8,
    use_router_prior=True,
    delta_rank=160,
    prior_init_scale=2.5,
    compact_stream_proj_dim=256,
    dynamic_stream_gate=True,
    stream_interaction=True,
)
hc4_p0_chain_w512_v2_xl = partial(
    build_chained_gru,
    width=512,
    backbone_blocks=3,
    gru_layers=2,
    attn_heads=8,
    use_router_prior=False,
    compact_stream_proj_dim=192,
    stream_interaction=True,
)
hc4_p0_chain_w448_prior_xl = partial(
    build_chained_gru,
    width=448,
    backbone_blocks=2,
    gru_layers=2,
    attn_heads=8,
    use_router_prior=True,
    delta_rank=128,
    prior_init_scale=1.2,
    compact_stream_proj_dim=192,
    dynamic_stream_gate=False,
    stream_interaction=True,
)
