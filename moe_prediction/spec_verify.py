"""Speculative-decoding verification (incremental prefill, fixed K-token window) helpers and shared masks."""
from dataclasses import dataclass

import torch

# Globally shared, collision-free masks reused identically across all 10 modules (P0..P9).
# 1) Token embedding mask (for P0): Qwen4 official rare FIM pad token `<|fim_pad|>`.
DEFAULT_TOKEN_MASK_ID = 248063
# 2) Hidden-state mask: fixed-seed Rademacher {-1.0, +1.0} vector (exact in BF16/FP16/FP32,
#    zero-mean unit-variance per 2048-dim HC stream so LayerNorm/RMSNorm stay well-conditioned,
#    and virtually orthogonal to any real LLM hidden state or all-zero first-token padding).
DEFAULT_HIDDEN_MASK_SEED = 20261211
# 3) Expert/router feature mask: strictly negative sentinel (real router weights are always >= 0).
DEFAULT_ROUTER_MASK_VALUE = -1.0


@dataclass(frozen=True)
class SpecVerifyConfig:
    max_draft_len: int = 3
    length_probs: tuple[float, ...] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    token_mask_id: int = DEFAULT_TOKEN_MASK_ID
    hidden_mask_seed: int = DEFAULT_HIDDEN_MASK_SEED
    router_mask_value: float = DEFAULT_ROUTER_MASK_VALUE

    def to_metadata(self):
        return {
            'max_draft_len': self.max_draft_len,
            'length_probs': list(self.length_probs),
            'token_mask_id': self.token_mask_id,
            'hidden_mask_seed': self.hidden_mask_seed,
            'router_mask_value': self.router_mask_value,
        }


def resolve_spec_verify_config(raw):
    """Parse optional `spec_verify` config block; returns None when disabled."""
    if not raw:
        return None
    if isinstance(raw, SpecVerifyConfig):
        return raw
    if isinstance(raw, bool):
        return SpecVerifyConfig() if raw else None
    if not raw.get('enabled', True):
        return None
    max_draft_len = int(raw.get('max_draft_len', 3))
    if max_draft_len < 1:
        raise ValueError(f'spec_verify.max_draft_len must be >= 1, got {max_draft_len}')
    raw_probs = raw.get('length_probs')
    if raw_probs is None:
        probs = tuple(1.0 / max_draft_len for _ in range(max_draft_len))
    else:
        probs = tuple(float(p) for p in raw_probs)
        if len(probs) != max_draft_len or any(p < 0 for p in probs) or sum(probs) <= 0:
            raise ValueError(f'Invalid spec_verify.length_probs: {raw_probs!r}')
        total = sum(probs)
        probs = tuple(p / total for p in probs)
    return SpecVerifyConfig(
        max_draft_len=max_draft_len,
        length_probs=probs,
        token_mask_id=int(raw.get('token_mask_id', DEFAULT_TOKEN_MASK_ID)),
        hidden_mask_seed=int(raw.get('hidden_mask_seed', DEFAULT_HIDDEN_MASK_SEED)),
        router_mask_value=float(raw.get('router_mask_value', DEFAULT_ROUTER_MASK_VALUE)),
    )


def build_shared_hidden_mask(width, *, seed=DEFAULT_HIDDEN_MASK_SEED, dtype=torch.float32):
    """Build the deterministic, module-shared Rademacher {-1, +1} hidden-state mask."""
    gen = torch.Generator(device='cpu')
    gen.manual_seed(int(seed))
    bits = torch.randint(0, 2, (int(width),), generator=gen, dtype=torch.int64)
    return (bits.to(dtype) * 2.0 - 1.0)
