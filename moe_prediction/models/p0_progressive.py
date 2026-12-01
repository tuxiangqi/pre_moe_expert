"""P0-specialized predictors with dual-stream normalization, gated fusion, causal GRU/Attention, and progressive Pre-LN depth."""
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .router_residual import FrozenRouterPrior


class PreLNBlock(nn.Module):
    def __init__(self, width, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.net = nn.Sequential(
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(self.norm(x))


class CausalSelfAttentionResidual(nn.Module):
    """Strictly causal multi-head self-attention residual block using PyTorch SDPA."""

    def __init__(self, width, num_heads=8, dropout=0.1):
        super().__init__()
        if width % num_heads != 0:
            raise ValueError(f'width ({width}) must be divisible by num_heads ({num_heads})')
        self.num_heads = num_heads
        self.head_dim = width // num_heads
        self.dropout = dropout
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.proj_drop = nn.Dropout(dropout)
        self.gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, z):
        squeezed = z.ndim == 2
        x = self.norm(z.unsqueeze(1) if squeezed else z)
        B, T, W = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn_drop = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=attn_drop, is_causal=True)
        out = out.transpose(1, 2).reshape(B, T, W)
        out = self.proj_drop(self.proj(out))
        if squeezed:
            out = out.squeeze(1)
        return z + self.gate.sigmoid() * out


def _resolve_exits(exits, num_layers):
    exits = tuple(exits)
    if sum(count for _, count in exits) == num_layers:
        return exits
    if num_layers < 1:
        raise ValueError('num_target_layers must be at least 1')
    if len(exits) == 1:
        return ((exits[0][0], num_layers),)
    if num_layers < len(exits):
        return tuple((block_idx, 1) for block_idx, _ in exits[-num_layers:])
    total = sum(count for _, count in exits)
    counts = [max(1, (num_layers * count) // total) for _, count in exits]
    diff = num_layers - sum(counts)
    for i in range(abs(diff)):
        idx = -(i % len(counts)) - 1
        counts[idx] += 1 if diff > 0 else -1
    return tuple((block_idx, count) for (block_idx, _), count in zip(exits, counts))


class P0ProgressiveResMLP(nn.Module):
    """Dual-norm gated-fusion Pre-LN ResMLP with optional causal GRU/Attention, router prior, and progressive layer exits."""

    def __init__(
        self,
        prediction,
        model_path=None,
        *,
        width=256,
        depth=10,
        exits=((2, 2), (6, 3), (10, 3)),
        dropout=0.1,
        use_gru=False,
        gru_layers=1,
        use_attn=False,
        attn_heads=8,
        use_router_prior=False,
    ):
        super().__init__()
        num_layers = getattr(prediction, 'num_target_layers', 8)
        exits = _resolve_exits(exits, num_layers)
        if sum(count for _, count in exits) != num_layers:
            raise ValueError(f'Progressive exits must cover exactly {num_layers} target layers')
        if any(not 1 <= block_idx <= depth for block_idx, _ in exits):
            raise ValueError('Exit block indices must lie within [1, depth]')

        self.token_embedding = bool(prediction.token_embedding)
        self.extra_input_width = int(prediction.extra_input_width)
        self.hidden_width = 2048
        expected_width = (4096 if self.token_embedding else 2048) + self.extra_input_width
        if prediction.input_width != expected_width:
            raise ValueError(f'Unexpected input width {prediction.input_width}, expected {expected_width}')

        self.hidden_norm = nn.LayerNorm(self.hidden_width)
        self.hidden_proj = nn.Linear(self.hidden_width, width)

        if self.extra_input_width > 0:
            self.extra_norm = nn.LayerNorm(self.extra_input_width)
            self.extra_proj = nn.Linear(self.extra_input_width, width)
        else:
            self.extra_norm = None
            self.extra_proj = None

        if self.token_embedding:
            self.emb_norm = nn.LayerNorm(self.hidden_width)
            self.emb_proj = nn.Linear(self.hidden_width, width)
            self.fusion = nn.Sequential(nn.Linear(3 * width, width), nn.GELU())
        else:
            self.emb_norm = None
            self.emb_proj = None
            self.fusion = None

        self.use_gru = use_gru
        if use_gru:
            self.gru_norm = nn.LayerNorm(width)
            self.gru = nn.GRU(
                width,
                width,
                num_layers=gru_layers,
                batch_first=True,
                dropout=dropout if gru_layers > 1 else 0.0,
            )
            self.gru_gate = nn.Parameter(torch.tensor(-2.0))
        else:
            self.gru_norm = None
            self.gru = None
            self.gru_gate = None

        self.attn = CausalSelfAttentionResidual(width, num_heads=attn_heads, dropout=dropout) if use_attn else None

        self.blocks = nn.ModuleList(PreLNBlock(width, dropout=dropout) for _ in range(depth))
        self.exits = tuple(exits)
        self.heads = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, count * 256))
            for _, count in self.exits
        )
        self.router_prior = (
            FrozenRouterPrior(model_path, prediction.target_start, num_layers)
            if use_router_prior
            else None
        )

    def _encode(self, hidden):
        h_prev = hidden[..., :self.hidden_width]
        ctx = self.hidden_proj(self.hidden_norm(h_prev))
        offset = self.hidden_width

        if self.token_embedding:
            e_curr = hidden[..., offset:offset + self.hidden_width]
            offset += self.hidden_width
        else:
            e_curr = None

        if self.extra_proj is not None:
            extra = hidden[..., offset:]
            ctx = ctx + self.extra_proj(self.extra_norm(extra))

        if e_curr is not None:
            tok = self.emb_proj(self.emb_norm(e_curr))
            return self.fusion(torch.cat((ctx, tok, ctx * tok), dim=-1))
        return F.gelu(ctx)

    def forward(self, batch):
        hidden = batch['hidden']
        z = self._encode(hidden)

        if self.use_gru:
            normed = self.gru_norm(z)
            if normed.ndim == 2:
                gru_out, _ = self.gru(normed.unsqueeze(1))
                gru_out = gru_out.squeeze(1)
            else:
                gru_out, _ = self.gru(normed)
            z = z + self.gru_gate.sigmoid() * gru_out

        if self.attn is not None:
            z = self.attn(z)

        exit_map = {}
        for head_idx, (block_idx, count) in enumerate(self.exits):
            exit_map.setdefault(block_idx, []).append((head_idx, count))

        outputs = [None] * len(self.exits)
        for idx, block in enumerate(self.blocks, start=1):
            z = block(z)
            if idx in exit_map:
                for head_idx, count in exit_map[idx]:
                    logits = self.heads[head_idx](z)
                    outputs[head_idx] = logits.reshape(*z.shape[:-1], count, 256)

        out = torch.cat(outputs, dim=-2)
        if self.router_prior is not None:
            ref = hidden[..., self.hidden_width:2 * self.hidden_width] if self.token_embedding else hidden[..., :self.hidden_width]
            out = out + self.router_prior(ref)
        return out


def build_p0(
    prediction,
    model_path,
    *,
    width=256,
    depth=10,
    exits=((2, 2), (6, 3), (10, 3)),
    dropout=0.1,
    use_gru=False,
    gru_layers=1,
    use_attn=False,
    attn_heads=8,
    use_router_prior=False,
):
    return P0ProgressiveResMLP(
        prediction,
        model_path,
        width=width,
        depth=depth,
        exits=exits,
        dropout=dropout,
        use_gru=use_gru,
        gru_layers=gru_layers,
        use_attn=use_attn,
        attn_heads=attn_heads,
        use_router_prior=use_router_prior,
    )


p0_preln_depth = partial(build_p0, width=256, depth=10, exits=((10, 8),), use_gru=False)
p0_prog_depth = partial(build_p0, width=256, depth=10, exits=((2, 2), (6, 3), (10, 3)), use_gru=False)
p0_prog_gru = partial(build_p0, width=256, depth=10, exits=((2, 2), (6, 3), (10, 3)), use_gru=True)

p0_preln_depth_gru = partial(build_p0, width=256, depth=10, exits=((10, 8),), use_gru=True, gru_layers=1)
p0_prog_4_7_10_gru = partial(build_p0, width=256, depth=10, exits=((4, 2), (7, 3), (10, 3)), use_gru=True, gru_layers=1)
p0_preln_w384_gru2 = partial(build_p0, width=384, depth=10, exits=((10, 8),), use_gru=True, gru_layers=2)
p0_preln_gru_attn = partial(build_p0, width=256, depth=10, exits=((10, 8),), use_gru=True, gru_layers=1, use_attn=True, attn_heads=8)
# Strictly <= 6.6M parameter P0 variants (even including frozen router prior buffers).
p0_gru_attn_w384 = partial(build_p0, width=384, depth=8, exits=((8, 8),), use_gru=True, gru_layers=1, use_attn=True, attn_heads=8)
p0_gru2_attn_w384_d5 = partial(build_p0, width=384, depth=5, exits=((5, 8),), use_gru=True, gru_layers=2, use_attn=True, attn_heads=8)
p0_gru2_attn_w312_prior = partial(
    build_p0,
    width=312,
    depth=5,
    exits=((5, 8),),
    use_gru=True,
    gru_layers=2,
    use_attn=True,
    attn_heads=8,
    use_router_prior=True,
)
p0_preln_gru2_attn_w512 = partial(build_p0, width=512, depth=10, exits=((10, 8),), use_gru=True, gru_layers=2, use_attn=True, attn_heads=8)
p0_preln_gru2_attn_w640_prior = partial(
    build_p0,
    width=640,
    depth=12,
    exits=((12, 8),),
    use_gru=True,
    gru_layers=2,
    use_attn=True,
    attn_heads=10,
    use_router_prior=True,
)
