"""Vulkan/GGUF-aligned post-training weight quantization for MoE expert predictors.

Supported formats (all aligned with ggml-vulkan kernels for Intel Arc / Core Ultra iGPUs):
  - fp16:       IEEE FP16 (baseline, zero quantization loss)
  - q8_0:       Block-32 symmetric INT8 + FP16 scale (8.5 bpw, native ggml-vulkan Q8_0)
  - q8_channel: Per-output-channel symmetric INT8 + FP16 scale (8.0 bpw)
  - q4_0:       Block-32 symmetric 4-bit (packed uint8) + FP16 scale (4.5 bpw, native Q4_0)
  - q4_1:       Block-32 asymmetric 4-bit (packed uint8) + FP16 scale & min (5.0 bpw, native Q4_1)
  - q4_1_mixed: Mixed precision: Q8_0 for sensitive layers (heads, GRU, router prior, attention,
                feedback) and Q4_1 for large encoder/MLP projections; FP16 for 1D norms/biases.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

PRIMARY_METHOD = 'q8_0'
FALLBACK_METHODS = ('fp16', 'q8_channel', 'q4_1_mixed', 'q4_1', 'q4_0')
SUPPORTED_METHODS = (PRIMARY_METHOD, *FALLBACK_METHODS)

# Layer name substrings kept at higher precision (Q8_0) in mixed-precision mode.
SENSITIVE_PATTERNS = (
    'head',
    'prior',
    'gru',
    'attn',
    'feedback',
    'expert_embeddings',
    'stream_gates',
    'router_embed',
)

# Frozen LLM router weight buffer name (can be reused directly from the LLM engine).
PRIOR_BUFFER_SUFFIX = '.routers'


@dataclass(frozen=True)
class QuantConfig:
    method: str = 'q8_0'
    block_size: int = 32
    min_numel: int = 1024
    strip_prior: bool = False

    def __post_init__(self):
        if self.method not in SUPPORTED_METHODS:
            raise ValueError(f'Unsupported quantization method {self.method!r}; choose from {SUPPORTED_METHODS}')
        if self.block_size < 1 or self.block_size % 2 != 0:
            raise ValueError(f'block_size must be a positive even integer, got {self.block_size}')


def _pad_last_dim(tensor: torch.Tensor, block_size: int):
    orig_cols = tensor.shape[-1]
    rem = orig_cols % block_size
    if rem == 0:
        return tensor, 0
    pad = block_size - rem
    padded = torch.nn.functional.pad(tensor, (0, pad), value=0.0)
    return padded, pad


def _pack_nibbles(q_uint8: torch.Tensor) -> torch.Tensor:
    """Pack pairs of 4-bit values [..., 2*N] into uint8 [..., N] (low nibble first)."""
    lo = q_uint8[..., 0::2] & 0x0F
    hi = (q_uint8[..., 1::2] & 0x0F) << 4
    return (lo | hi).contiguous()


def _unpack_nibbles(packed: torch.Tensor) -> torch.Tensor:
    """Unpack uint8 [..., N] into 4-bit values [..., 2*N] (low nibble first)."""
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    return torch.stack((lo, hi), dim=-1).flatten(-2)


def quantize_tensor(tensor: torch.Tensor, fmt: str, block_size: int = 32) -> dict:
    """Quantize a single floating-point tensor into a packed representation."""
    orig_shape = tuple(tensor.shape)
    if fmt == 'fp16':
        data = tensor.detach().to(device='cpu', dtype=torch.float16).contiguous()
        return {'format': 'fp16', 'shape': orig_shape, 'data': data, 'bytes': data.numel() * 2}

    t = tensor.detach().to(device='cpu', dtype=torch.float32)
    if t.ndim < 2:
        data = t.to(torch.float16).contiguous()
        return {'format': 'fp16', 'shape': orig_shape, 'data': data, 'bytes': data.numel() * 2}

    mat = t.reshape(-1, t.shape[-1])
    if fmt == 'q8_channel':
        max_abs = mat.abs().amax(dim=-1, keepdim=True)
        scales = (max_abs / 127.0).clamp(min=1e-8).to(torch.float16)
        q = torch.round(mat / scales.float()).clamp(-127, 127).to(torch.int8).contiguous()
        nbytes = q.numel() + scales.numel() * 2
        return {'format': 'q8_channel', 'shape': orig_shape, 'qdata': q, 'scales': scales.squeeze(-1).contiguous(), 'bytes': nbytes}

    padded, pad = _pad_last_dim(mat, block_size)
    blocks = padded.reshape(padded.shape[0], -1, block_size)

    if fmt == 'q8_0':
        max_abs = blocks.abs().amax(dim=-1, keepdim=True)
        scales = (max_abs / 127.0).clamp(min=1e-8).to(torch.float16)
        q = torch.round(blocks / scales.float()).clamp(-127, 127).to(torch.int8).contiguous()
        nbytes = q.numel() + scales.numel() * 2
        return {
            'format': 'q8_0', 'shape': orig_shape, 'block_size': block_size, 'pad': pad,
            'qdata': q, 'scales': scales.squeeze(-1).contiguous(), 'bytes': nbytes,
        }

    if fmt == 'q4_0':
        max_abs = blocks.abs().amax(dim=-1, keepdim=True)
        scales = (max_abs / 7.0).clamp(min=1e-8).to(torch.float16)
        q_signed = torch.round(blocks / scales.float()).clamp(-8, 7).to(torch.int16)
        packed = _pack_nibbles((q_signed + 8).to(torch.uint8))
        nbytes = packed.numel() + scales.numel() * 2
        return {
            'format': 'q4_0', 'shape': orig_shape, 'block_size': block_size, 'pad': pad,
            'qdata': packed, 'scales': scales.squeeze(-1).contiguous(), 'bytes': nbytes,
        }

    if fmt == 'q4_1':
        mins = blocks.amin(dim=-1, keepdim=True)
        maxs = blocks.amax(dim=-1, keepdim=True)
        scales = ((maxs - mins) / 15.0).clamp(min=1e-8).to(torch.float16)
        mins_f16 = mins.to(torch.float16)
        q_unsigned = torch.round((blocks - mins_f16.float()) / scales.float()).clamp(0, 15).to(torch.uint8)
        packed = _pack_nibbles(q_unsigned)
        nbytes = packed.numel() + scales.numel() * 2 + mins_f16.numel() * 2
        return {
            'format': 'q4_1', 'shape': orig_shape, 'block_size': block_size, 'pad': pad,
            'qdata': packed, 'scales': scales.squeeze(-1).contiguous(),
            'mins': mins_f16.squeeze(-1).contiguous(), 'bytes': nbytes,
        }

    raise ValueError(f'Unsupported tensor format: {fmt!r}')


def dequantize_tensor(entry: dict, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Reconstruct a floating-point tensor from a packed quantized entry."""
    fmt = entry['format']
    shape = tuple(entry['shape'])
    if fmt == 'fp16':
        return entry['data'].to(dtype)
    if fmt == 'q8_channel':
        out = entry['qdata'].float() * entry['scales'].float().unsqueeze(-1)
        return out.reshape(shape).to(dtype)
    pad = int(entry.get('pad', 0))
    if fmt == 'q8_0':
        blocks = entry['qdata'].float() * entry['scales'].float().unsqueeze(-1)
    elif fmt == 'q4_0':
        q_signed = _unpack_nibbles(entry['qdata']).to(torch.int16) - 8
        blocks = q_signed.float() * entry['scales'].float().unsqueeze(-1)
    elif fmt == 'q4_1':
        q_unsigned = _unpack_nibbles(entry['qdata']).float()
        blocks = q_unsigned * entry['scales'].float().unsqueeze(-1) + entry['mins'].float().unsqueeze(-1)
    else:
        raise ValueError(f'Unsupported quantized tensor format: {fmt!r}')
    mat = blocks.reshape(blocks.shape[0], -1)
    if pad > 0:
        mat = mat[:, :-pad]
    return mat.reshape(shape).to(dtype)


def choose_tensor_format(name: str, tensor: torch.Tensor, config: QuantConfig) -> str:
    """Determine the target format for a given state_dict parameter/buffer."""
    if not tensor.is_floating_point():
        return 'raw'
    if config.method == 'fp16':
        return 'fp16'
    if tensor.ndim < 2 or tensor.numel() < config.min_numel:
        return 'fp16'
    if config.method == 'q4_1_mixed':
        lname = name.lower()
        if any(pat in lname for pat in SENSITIVE_PATTERNS):
            return 'q8_0'
        return 'q4_1'
    return config.method


def quantize_state_dict(state_dict: dict[str, torch.Tensor], config: QuantConfig):
    """Quantize a PyTorch model state_dict and return (packed_state, summary)."""
    packed = {}
    tensor_stats = {}
    fp16_bytes = 0
    quant_bytes = 0
    stripped_prior_bytes = 0
    format_counts: dict[str, int] = {}

    for name, tensor in state_dict.items():
        if config.strip_prior and name.endswith(PRIOR_BUFFER_SUFFIX):
            stripped_prior_bytes += tensor.numel() * 2
            continue
        if not tensor.is_floating_point():
            raw = tensor.detach().cpu()
            nbytes = raw.numel() * raw.element_size()
            packed[name] = {'format': 'raw', 'shape': tuple(raw.shape), 'data': raw, 'bytes': nbytes}
            fp16_bytes += nbytes
            quant_bytes += nbytes
            format_counts['raw'] = format_counts.get('raw', 0) + 1
            continue

        fp16_bytes += tensor.numel() * 2
        fmt = choose_tensor_format(name, tensor, config)
        entry = quantize_tensor(tensor, fmt, block_size=config.block_size)
        packed[name] = entry
        quant_bytes += entry['bytes']
        format_counts[fmt] = format_counts.get(fmt, 0) + 1
        tensor_stats[name] = {
            'shape': list(entry['shape']),
            'format': fmt,
            'fp16_kb': round(tensor.numel() * 2 / 1024, 2),
            'quant_kb': round(entry['bytes'] / 1024, 2),
        }

    summary = {
        'method': config.method,
        'block_size': config.block_size,
        'min_numel': config.min_numel,
        'strip_prior': config.strip_prior,
        'fp16_mb': round(fp16_bytes / (1024 * 1024), 3),
        'quant_mb': round(quant_bytes / (1024 * 1024), 3),
        'stripped_prior_mb': round(stripped_prior_bytes / (1024 * 1024), 3),
        'compression_vs_fp16': round(fp16_bytes / max(quant_bytes, 1), 3),
        'format_counts': format_counts,
        'tensors': tensor_stats,
    }
    return packed, summary


def dequantize_state_dict(packed_state: dict[str, dict], dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    """Dequantize a packed state back to a standard PyTorch state_dict."""
    out = {}
    for name, entry in packed_state.items():
        if entry['format'] == 'raw':
            out[name] = entry['data']
        else:
            out[name] = dequantize_tensor(entry, dtype=dtype)
    return out


def quantize_checkpoint(source_path: str | Path, output_dir: str | Path, config: QuantConfig,
                        eval_metrics: dict | None = None) -> dict:
    """Quantize a single best.pt checkpoint and save quantized.pt + quant_meta.json."""
    src = Path(source_path).resolve()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(src, map_location='cpu', weights_only=False)
    packed, summary = quantize_state_dict(ckpt['model'], config)

    meta = {
        'source_checkpoint': str(src),
        'source_epoch': ckpt.get('epoch'),
        'source_best': ckpt.get('best'),
        'quantization': {k: v for k, v in summary.items() if k != 'tensors'},
        'tensors': summary['tensors'],
    }
    if eval_metrics is not None:
        meta['eval_comparison'] = eval_metrics

    payload = {
        'quantized_model': packed,
        'config': ckpt.get('config'),
        'epoch': ckpt.get('epoch'),
        'source_checkpoint': str(src),
        'quantization': {k: v for k, v in summary.items() if k != 'tensors'},
    }
    torch.save(payload, out / 'quantized.pt')
    (out / 'quant_meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta
