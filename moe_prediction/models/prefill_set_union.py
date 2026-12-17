"""Lightweight Prefill-only Set-Union Predictors ([B, U, ...] -> [B, L, 256]).

Designed to run completely decoupled from K=4 speculative verification predictors:
- Takes arbitrary prefill chunk length U (e.g. 16, 32, 64, 128, 256, 512).
- Compresses U tokens via lightweight projection + Max/Mean pooling + zero-param
  router chunk histogram (max_weight + active_frac) + log(U) FiLM conditioning.
- Runs the chained GRU backbone ONCE per chunk (O(1) w.r.t. U) and directly outputs
  calibrated chunk-level expert union logits [B, L, 256].
- Each module is ~2.5M-3.5M params (~3 MB in Q8_0; ~15 MB total for all 5 modules).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_EXPERTS = 256


class SwiGLUResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.05):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(self.norm(x))
        a, b = h.chunk(2, dim=-1)
        return x + self.drop(self.fc2(a * F.silu(b)))


def build_router_chunk_hist(r_ids: torch.Tensor, r_wts: torch.Tensor, num_experts: int = NUM_EXPERTS) -> torch.Tensor:
    """Zero-param chunk router aggregation: [B, U, RL, K] -> [B, RL * num_experts * 2]."""
    B, U, RL, K = r_ids.shape
    device = r_ids.device
    idx = r_ids.permute(0, 2, 1, 3).reshape(B, RL, U * K)
    wts = r_wts.permute(0, 2, 1, 3).reshape(B, RL, U * K)

    max_w = torch.zeros((B, RL, num_experts), dtype=torch.float32, device=device)
    max_w.scatter_reduce_(2, idx, wts, reduce="amax", include_self=True)

    cnt = torch.zeros((B, RL, num_experts), dtype=torch.float32, device=device)
    cnt.scatter_add_(2, idx, torch.ones_like(wts))
    frac = (cnt / float(U)).clamp(max=1.0)
    return torch.cat([max_w, frac], dim=-1).reshape(B, RL * num_experts * 2)


class PrefillSetUnionPredictor(nn.Module):
    """Lightweight Prefill Set-Union Predictor for M1..M4 / E1_M1..E1_M3."""

    def __init__(
        self,
        hidden_dim: int,
        aux_dim: int,
        num_curr_router: int,
        num_target_layers: int,
        width: int = 256,
        d_main: int = 192,
        d_aux: int = 96,
        router_dim: int = 256,
        num_experts: int = NUM_EXPERTS,
    ):
        super().__init__()
        self.num_target_layers = num_target_layers
        self.width = width
        self.num_experts = num_experts

        self.main_proj = nn.Sequential(nn.Linear(hidden_dim, d_main), nn.LayerNorm(d_main), nn.SiLU())
        self.aux_proj = nn.Sequential(nn.Linear(aux_dim, d_aux), nn.LayerNorm(d_aux), nn.SiLU())
        self.router_proj = nn.Sequential(
            nn.Linear(num_curr_router * num_experts * 2, router_dim),
            nn.LayerNorm(router_dim),
            nn.SiLU(),
        )

        self.u_mlp = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, width * 2))
        self.u_head_bias = nn.Sequential(
            nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, num_target_layers * num_experts)
        )

        in_dim = d_main * 2 + d_aux * 2 + router_dim
        self.fuse = nn.Sequential(
            nn.Linear(in_dim, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            SwiGLUResBlock(width),
        )
        self.layer_emb = nn.Embedding(num_target_layers, width)
        self.gru = nn.GRU(width, width, num_layers=1, batch_first=True)
        self.res = SwiGLUResBlock(width)
        self.head = nn.Linear(width, num_experts)

    def forward(self, h_main: torch.Tensor, h_aux: torch.Tensor, r_ids: torch.Tensor, r_wts: torch.Tensor) -> torch.Tensor:
        # h_main, h_aux: [B, U, D]; r_ids, r_wts: [B, U, RL, K]
        B, U, _ = h_main.shape
        hm = self.main_proj(h_main.float())
        ha = self.aux_proj(h_aux.float())
        hm_pool = torch.cat([hm.max(dim=1).values, hm.mean(dim=1)], dim=-1)
        ha_pool = torch.cat([ha.max(dim=1).values, ha.mean(dim=1)], dim=-1)
        hr = self.router_proj(build_router_chunk_hist(r_ids, r_wts, self.num_experts))

        x = self.fuse(torch.cat([hm_pool, ha_pool, hr], dim=-1))
        u_feat = torch.tensor(
            [math.log(float(U)), 1.0 / float(U)], dtype=x.dtype, device=x.device
        ).unsqueeze(0).expand(B, -1)
        gamma, beta = self.u_mlp(u_feat).chunk(2, dim=-1)
        x = x * (1.0 + 0.2 * torch.tanh(gamma)) + beta

        l_emb = self.layer_emb(torch.arange(self.num_target_layers, device=x.device))
        gru_in = l_emb[None, :, :].expand(B, -1, -1)
        gru_out, _ = self.gru(gru_in, x.unsqueeze(0))
        gru_out = self.res(gru_out + x.unsqueeze(1))
        logits = self.head(gru_out) + self.u_head_bias(u_feat).reshape(B, self.num_target_layers, self.num_experts)
        return logits


class PrefillSetUnionM0Predictor(nn.Module):
    """Causal Prefill Set-Union Predictor for M0 (L0..5).

    Uses ONLY boundary prev_hidden L39[t_0 - 1] + all U token_ids via frozen Qwen4 embed_tokens.
    """

    def __init__(
        self,
        hidden_dim: int,
        embed_weight: nn.Embedding,
        num_target_layers: int = 6,
        width: int = 256,
        d_tok: int = 192,
        num_experts: int = NUM_EXPERTS,
    ):
        super().__init__()
        self.num_target_layers = num_target_layers
        self.width = width
        self.num_experts = num_experts
        self.embed = embed_weight  # frozen, excluded from saved checkpoint
        emb_dim = embed_weight.weight.shape[1]

        self.prev_proj = nn.Sequential(nn.Linear(hidden_dim, width), nn.LayerNorm(width), nn.SiLU())
        self.tok_proj = nn.Sequential(nn.Linear(emb_dim, d_tok), nn.LayerNorm(d_tok), nn.SiLU())

        self.u_mlp = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, width * 2))
        self.u_head_bias = nn.Sequential(
            nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, num_target_layers * num_experts)
        )

        self.fuse = nn.Sequential(
            nn.Linear(width + d_tok * 2, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            SwiGLUResBlock(width),
        )
        self.layer_emb = nn.Embedding(num_target_layers, width)
        self.gru = nn.GRU(width, width, num_layers=1, batch_first=True)
        self.res = SwiGLUResBlock(width)
        self.head = nn.Linear(width, num_experts)

    def forward(self, h_prev: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        # h_prev: [B, D] (boundary token s-1), token_ids: [B, U]
        B, U = token_ids.shape
        with torch.no_grad():
            tok_emb = self.embed(token_ids).float()
        ht = self.tok_proj(tok_emb)
        ht_pool = torch.cat([ht.max(dim=1).values, ht.mean(dim=1)], dim=-1)
        hp = self.prev_proj(h_prev.float())

        x = self.fuse(torch.cat([hp, ht_pool], dim=-1))
        u_feat = torch.tensor(
            [math.log(float(U)), 1.0 / float(U)], dtype=x.dtype, device=x.device
        ).unsqueeze(0).expand(B, -1)
        gamma, beta = self.u_mlp(u_feat).chunk(2, dim=-1)
        x = x * (1.0 + 0.2 * torch.tanh(gamma)) + beta

        l_emb = self.layer_emb(torch.arange(self.num_target_layers, device=x.device))
        gru_in = l_emb[None, :, :].expand(B, -1, -1)
        gru_out, _ = self.gru(gru_in, x.unsqueeze(0))
        gru_out = self.res(gru_out + x.unsqueeze(1))
        logits = self.head(gru_out) + self.u_head_bias(u_feat).reshape(B, self.num_target_layers, self.num_experts)
        return logits
