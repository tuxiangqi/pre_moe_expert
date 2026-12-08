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


class DeltaHRouterPrior(nn.Module):
    """Predict low-rank hidden-state evolution delta_h per target layer and project via frozen LLM router weights."""

    def __init__(self, model_path, target_start, num_layers, width, rank=80, init_scale=2.5,
                 num_experts=256, hidden_size=2048):
        super().__init__()
        self.num_layers = num_layers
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

    def layer_logits(self, layer_idx, state, ref_hidden):
        u = F.gelu(self.downs[layer_idx](self.norms[layer_idx](state)))
        delta_h = self.up(u).float()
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
    ):
        super().__init__()
        num_layers = getattr(prediction, 'num_target_layers', 8)
        if num_layers < 1:
            raise ValueError('num_target_layers must be at least 1')
        self.num_layers = num_layers
        self.num_experts = getattr(prediction, 'num_experts', 256)
        self.hidden_size = getattr(prediction, 'hidden_size', 2048)
        self.is_p0_token_emb = bool(prediction.previous_token and prediction.token_embedding)
        base_width = prediction.input_width - prediction.extra_input_width

        self.encoder = DualNormGatedEncoder(base_width, prediction.extra_input_width, width, stream_width=self.hidden_size)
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
            )
            if use_router_prior
            else None
        )

    def forward(self, batch):
        hidden = batch['hidden']
        z = self.attn(self.temporal(self.encoder(hidden)))
        for block in self.blocks:
            z = block(z)

        state = z.flatten(0, -2)
        if self.router_prior is not None:
            ref = (
                hidden[..., self.hidden_size:2 * self.hidden_size]
                if self.is_p0_token_emb
                else hidden[..., :self.hidden_size]
            )
            ref_flat = ref.flatten(0, -2)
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
