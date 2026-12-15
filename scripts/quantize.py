#!/usr/bin/env python3
"""Post-training Vulkan/GGUF quantization & accuracy-verification CLI for MoE expert predictors.

Examples:
  # Quantize an entire training run (auto-picks best model per module) into <run_dir>/quantized/q8_0/
  .venv/bin/python scripts/quantize.py --run-dir runs/moe_train_118271_... --method q8_0 --strip-prior

  # Benchmark multiple Vulkan quantization methods on a checkpoint against real test data
  .venv/bin/python scripts/quantize.py --checkpoint runs/.../P1/v1_burst_union/best.pt \
      --benchmark fp16 q8_0 q4_1_mixed q4_1 q4_0 --max-eval-requests 20

  # Quantize a single checkpoint with verification and auto-save under <run_dir>/quantized/<method>/<module>/
  .venv/bin/python scripts/quantize.py --checkpoint runs/.../P1/v1_burst_union/best.pt \
      --method q8_0 --eval --max-eval-requests 30
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from moe_prediction.data import RoutingDataset, collate, make_splits
from moe_prediction.evaluator import evaluate_many
from moe_prediction.models import build_model
from moe_prediction.models.features import InputFeatures
from moe_prediction.models.router_history import RouterHistoryPredictor
from moe_prediction.predictions import resolve_prediction, with_model_metadata
from moe_prediction.quantization import (
    FALLBACK_METHODS,
    PRIMARY_METHOD,
    SUPPORTED_METHODS,
    QuantConfig,
    dequantize_state_dict,
    quantize_checkpoint,
    quantize_state_dict,
)
from moe_prediction.spec_verify import resolve_spec_verify_config


def _select_best_in_module(module_dir: Path, metric: str, model_filter: str | None = None):
    best_row = None
    for mfile in sorted(module_dir.glob('*/metrics.jsonl')):
        mname = mfile.parent.name
        if model_filter and model_filter not in mname:
            continue
        ckpt = mfile.parent / 'best.pt'
        if not ckpt.is_file():
            continue
        lines = [json.loads(line) for line in mfile.read_text().splitlines() if line.strip()]
        if not lines:
            continue
        best = max(lines, key=lambda x: ((x.get('validation') or {}).get('decode') or {}).get(metric, -1.0))
        score = ((best.get('validation') or {}).get('decode') or {}).get(metric, -1.0)
        if best_row is None or score > best_row[0]:
            best_row = (score, mname, ckpt)
    return best_row


def _build_eval_context(ckpt: dict, device: torch.device, max_eval_requests: int | None, batch_size: int):
    cfg = ckpt['config']
    prediction = resolve_prediction(cfg['prediction'])
    spec_verify = resolve_spec_verify_config(cfg.get('spec_verify'))
    data = cfg['data']
    splits = make_splits(data['root'], cfg['seed'], data['split'])
    test_paths = splits['test'][:max_eval_requests] if max_eval_requests else splits['test']
    ds = RoutingDataset(
        test_paths,
        cfg['prediction']['module'],
        scheme=cfg['prediction'].get('scheme', 'B'),
        phase='both',
        sequence_length=data['sequence_length'],
        prediction=prediction,
        return_teacher_logits=False,
    )
    prediction = with_model_metadata(
        prediction,
        hidden_size=ds.hidden_size,
        num_experts=ds.num_experts,
        top_k=ds.top_k,
        num_model_layers=ds.num_layers,
        hc_count=ds.hc_count,
        max_draft_len=(spec_verify.max_draft_len if spec_verify is not None else 0),
    )
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False, collate_fn=collate,
        num_workers=min(4, int(data.get('num_workers', 4))),
        pin_memory=(device.type == 'cuda'),
    )
    model_path = cfg.get('model_path', data.get('model_path'))
    features = InputFeatures(
        prediction, model_path, router_history=cfg.get('router_history', False), spec_verify=spec_verify
    ).to(device)
    return cfg, prediction, model_path, loader, features


def _instantiate_model(cfg: dict, prediction, model_path, state_dict: dict, device: torch.device):
    if cfg.get('router_history'):
        model = RouterHistoryPredictor(cfg['model'], prediction, model_path)
    else:
        model = build_model(cfg['model'], prediction, model_path)
    model.load_state_dict(state_dict, strict=False)
    return model.to(device).eval()


def _extract_summary_metrics(decode_metrics: dict) -> dict:
    keys = (
        'recall_at_8', 'recall_at_10', 'recall_at_16',
        'union_recall_at_8', 'union_recall_at_10', 'union_recall_at_16',
        'ndcg_at_8',
        'precision_at_p50', 'precision_at_p60',
        'cold_miss_rate',
        'cold_union_precision_at_p50', 'cold_union_recall_at_p50',
        'cold_union_precision_at_p60', 'cold_union_recall_at_p60',
    )
    return {k: round(float(decode_metrics[k]), 5) for k in keys if decode_metrics.get(k) is not None}


def evaluate_quantization(ckpt_path: Path, methods: list[str], block_size: int, strip_prior: bool,
                          device: torch.device, max_eval_requests: int | None, batch_size: int) -> dict:
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg, prediction, model_path, loader, features = _build_eval_context(ckpt, device, max_eval_requests, batch_size)
    training = cfg['training']
    eval_ks = tuple(training.get('eval_ks', (8, 10, 16)))
    eval_thresholds = tuple(training.get('eval_thresholds', (0.4, 0.5, 0.6)))
    loss_cfg = {'terms': {'bce': {'weight': 1.0}}}

    models_to_eval = {'baseline_bf16': (_instantiate_model(cfg, prediction, model_path, ckpt['model'], device), loss_cfg)}
    summaries = {}
    for method in methods:
        qcfg = QuantConfig(method=method, block_size=block_size, strip_prior=False)
        packed, summary = quantize_state_dict(ckpt['model'], qcfg)
        # Also compute stripped size if requested for reporting
        if strip_prior:
            _, stripped_summary = quantize_state_dict(
                ckpt['model'], QuantConfig(method=method, block_size=block_size, strip_prior=True)
            )
            summary['stripped_quant_mb'] = stripped_summary['quant_mb']
            summary['stripped_prior_mb'] = stripped_summary['stripped_prior_mb']
        deq_sd = dequantize_state_dict(packed, dtype=torch.float32)
        models_to_eval[method] = (_instantiate_model(cfg, prediction, model_path, deq_sd, device), loss_cfg)
        summaries[method] = {k: v for k, v in summary.items() if k != 'tensors'}

    raw_results = evaluate_many(
        models_to_eval, loader, device, amp=(device.type == 'cuda'),
        features=features, eval_ks=eval_ks, eval_thresholds=eval_thresholds,
    )
    base_dec = _extract_summary_metrics(raw_results['baseline_bf16']['decode'])
    report = {'baseline_bf16': base_dec, 'methods': {}}
    for method in methods:
        m_dec = _extract_summary_metrics(raw_results[method]['decode'])
        deltas = {
            f'delta_{k}': round(m_dec[k] - base_dec[k], 5)
            for k in m_dec if k in base_dec
        }
        report['methods'][method] = {
            'quantization': summaries[method],
            'decode': m_dec,
            'deltas_vs_bf16': deltas,
        }
    return report


def _default_output_dir(ckpt_path: Path | None, run_dir: Path | None, method: str) -> Path:
    if run_dir is not None:
        return run_dir / 'quantized' / method
    assert ckpt_path is not None
    # Expected layout: <run_dir>/<module>/<model>/best.pt
    module_name = ckpt_path.parent.parent.name
    base_run = ckpt_path.parent.parent.parent
    return base_run / 'quantized' / method / module_name


def main():
    parser = argparse.ArgumentParser(description='Quantize and verify MoE expert predictor checkpoints for Vulkan.')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--checkpoint', type=Path, help='Path to a single best.pt checkpoint')
    group.add_argument('--run-dir', type=Path, help='Path to a Slurm run directory containing module subdirs (P0..P8)')
    parser.add_argument('--method', default=PRIMARY_METHOD, choices=SUPPORTED_METHODS,
                        help=f'Quantization format (default primary: {PRIMARY_METHOD}; fallbacks require --enable-fallback)')
    parser.add_argument('--enable-fallback', action='store_true',
                        help=f'Allow non-primary fallback formats: {", ".join(FALLBACK_METHODS)}')
    parser.add_argument('--benchmark', nargs='+', choices=SUPPORTED_METHODS,
                        help='Compare multiple quantization methods on real test data and print accuracy deltas')
    parser.add_argument('--block-size', type=int, default=32, help='GGUF block size (default: 32)')
    parser.add_argument('--strip-prior', action='store_true',
                        help='Omit frozen Qwen4 mlp.gate.weight (*.routers) buffers from saved quantized.pt')
    parser.add_argument('--output', type=Path, help='Override output directory (default: <run_dir>/quantized/<method>/)')
    parser.add_argument('--select-metric', default='union_recall_at_8', help='Metric used to pick best model per module')
    parser.add_argument('--model-filter', help='Optional substring filter on model directory names (e.g. burst)')
    parser.add_argument('--eval', action='store_true', help='Verify quantized accuracy against BF16 baseline on test set')
    parser.add_argument('--max-eval-requests', type=int, default=20, help='Max test requests for verification (default: 20)')
    parser.add_argument('--batch-size', type=int, default=128, help='Eval batch size')
    parser.add_argument('--device', default='auto', help='Device: auto, cpu, or cuda[:idx]')
    args = parser.parse_args()

    if not args.benchmark and args.method != PRIMARY_METHOD and not args.enable_fallback:
        parser.error(
            f'Method {args.method!r} is a fallback format (primary is {PRIMARY_METHOD!r}); '
            'pass --enable-fallback to opt in explicitly.'
        )

    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)

    if args.benchmark:
        if args.checkpoint is None:
            parser.error('--benchmark requires --checkpoint')
        report = evaluate_quantization(
            args.checkpoint.resolve(), args.benchmark, args.block_size, args.strip_prior,
            device, args.max_eval_requests, args.batch_size,
        )
        print(json.dumps(report, indent=2))
        return

    qcfg = QuantConfig(method=args.method, block_size=args.block_size, strip_prior=args.strip_prior)

    if args.checkpoint is not None:
        out_dir = args.output or _default_output_dir(args.checkpoint.resolve(), None, args.method)
        eval_report = None
        if args.eval:
            eval_report = evaluate_quantization(
                args.checkpoint.resolve(), [args.method], args.block_size, args.strip_prior,
                device, args.max_eval_requests, args.batch_size,
            )
        meta = quantize_checkpoint(args.checkpoint, out_dir, qcfg, eval_metrics=eval_report)
        print(json.dumps({'output_dir': str(out_dir.resolve()), 'quantization': meta['quantization'],
                          'eval_comparison': eval_report}, indent=2))
        return

    run_dir = args.run_dir.resolve()
    out_root = args.output or _default_output_dir(None, run_dir, args.method)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        'source_run_dir': str(run_dir),
        'method': args.method,
        'block_size': args.block_size,
        'strip_prior': args.strip_prior,
        'select_metric': args.select_metric,
        'modules': {},
    }
    for sub in sorted(run_dir.iterdir()):
        if not sub.is_dir() or sub.name in ('slurm', 'quantized'):
            continue
        picked = _select_best_in_module(sub, args.select_metric, model_filter=args.model_filter)
        if picked is None:
            continue
        score, mname, ckpt_path = picked
        eval_report = None
        if args.eval:
            eval_report = evaluate_quantization(
                ckpt_path, [args.method], args.block_size, args.strip_prior,
                device, args.max_eval_requests, args.batch_size,
            )
        meta = quantize_checkpoint(ckpt_path, out_root / sub.name, qcfg, eval_metrics=eval_report)
        manifest['modules'][sub.name] = {
            'model_name': mname,
            'source_checkpoint': str(ckpt_path.resolve()),
            'quantized_checkpoint': f'{sub.name}/quantized.pt',
            'quant_meta': f'{sub.name}/quant_meta.json',
            'quantization': meta['quantization'],
            'eval_comparison': eval_report,
        }
        print(f"Quantized {sub.name:8s} ({mname}) -> {out_root / sub.name} "
              f"({meta['quantization']['fp16_mb']:.2f}MB -> {meta['quantization']['quant_mb']:.2f}MB, "
              f"{meta['quantization']['compression_vs_fp16']:.2f}x)")
    (out_root / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"Saved quantized bundle manifest to {out_root / 'manifest.json'}")


if __name__ == '__main__':
    main()
