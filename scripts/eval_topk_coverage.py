#!/usr/bin/env python3
"""Evaluate Top-K expert prefetch coverage (e.g. K=8, 10, 12, 16 covering true Top-8) across run directories.

Examples:
  uv run python scripts/eval_topk_coverage.py runs/moe_train_115907_* runs/moe_train_115908_* runs/moe_train_115909_*
  uv run python scripts/eval_topk_coverage.py runs/moe_train_115907_*/P0 --ks 8,10,12,16 --split test
  sbatch scripts/eval_topk_coverage.sbatch runs/moe_train_115907_* runs/moe_train_115908_* runs/moe_train_115909_*
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import sys

import torch
from torch.utils.data import DataLoader
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from moe_prediction.data import RoutingDataset, collate, make_splits
from moe_prediction.evaluator import to_device
from moe_prediction.models import build_model
from moe_prediction.models.features import InputFeatures
from moe_prediction.models.router_history import RouterHistoryPredictor
from moe_prediction.predictions import resolve_prediction, with_model_metadata


def _natural_key(text: str):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r'(\d+)', text)]


def _best_val_score(model_dir: Path) -> float:
    res_file = model_dir / 'results.json'
    if res_file.is_file():
        try:
            data = json.loads(res_file.read_text())
            score = data['validation']['decode']['recall_at_8']
            if score is not None:
                return float(score)
        except Exception:
            pass
    metrics_file = model_dir / 'metrics.jsonl'
    if metrics_file.is_file():
        scores = []
        for line in metrics_file.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                s = rec.get('validation', {}).get('decode', {}).get('recall_at_8')
                if s is not None:
                    scores.append(float(s))
        if scores:
            return max(scores)
    return float('-inf')


def _find_model_dirs(module_dir: Path):
    if (module_dir / 'best.pt').is_file() and (module_dir / 'config.yaml').is_file():
        return [module_dir]
    candidates = []
    for sub in sorted(module_dir.iterdir()):
        if sub.is_dir() and (sub / 'best.pt').is_file() and (sub / 'config.yaml').is_file():
            candidates.append(sub)
    return candidates


def discover_targets(paths, select_model='best'):
    """Return ordered list of dicts: {module, module_dir, model_name, model_dir}."""
    targets = []
    for raw in paths:
        p = Path(raw).resolve()
        if not p.exists():
            raise FileNotFoundError(f'Path does not exist: {p}')
        # Direct model directory
        if (p / 'best.pt').is_file() and (p / 'config.yaml').is_file():
            cfg = yaml.safe_load((p / 'config.yaml').read_text())
            mod_name = cfg.get('prediction', {}).get('module', p.parent.name)
            mod_dir = p if (p / 'splits.json').is_file() else p.parent
            targets.append({
                'module': str(mod_name),
                'module_dir': str(mod_dir),
                'model_name': p.name,
                'model_dir': str(p),
            })
            continue

        # Module directory vs multi-module run directory
        if (p / 'splits.json').is_file():
            module_dirs = [p]
        else:
            module_dirs = [
                sub for sub in sorted(p.iterdir(), key=lambda d: _natural_key(d.name))
                if sub.is_dir() and sub.name not in ('slurm', 'logs') and (sub / 'splits.json').is_file()
            ]

        for mdir in module_dirs:
            models = _find_model_dirs(mdir)
            if not models:
                continue
            if select_model == 'all':
                chosen = models
            elif select_model == 'best':
                chosen = [max(models, key=_best_val_score)]
            else:
                chosen = [m for m in models if m.name == select_model]
                if not chosen:
                    raise ValueError(f'Model {select_model!r} not found under {mdir}')
            for cdir in chosen:
                cfg = yaml.safe_load((cdir / 'config.yaml').read_text())
                mod_name = cfg.get('prediction', {}).get('module', mdir.name)
                targets.append({
                    'module': str(mod_name),
                    'module_dir': str(mdir),
                    'model_name': cdir.name,
                    'model_dir': str(cdir),
                })

    targets.sort(key=lambda item: (_natural_key(item['module']), item['model_name']))
    return targets


@torch.no_grad()
def evaluate_target_topk(target: dict, ks: list[int], split: str = 'test',
                         phase: str = 'both', batch_size_override: int | None = None,
                         num_workers_override: int | None = None, device_str: str = 'auto'):
    model_dir = Path(target['model_dir'])
    module_dir = Path(target['module_dir'])
    cfg = yaml.safe_load((model_dir / 'config.yaml').read_text())

    if device_str == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_str)

    splits_file = module_dir / 'splits.json'
    if splits_file.is_file():
        splits = json.loads(splits_file.read_text())
    else:
        splits = make_splits(cfg['data']['root'], cfg['seed'], cfg['data']['split'])

    if split not in splits:
        raise ValueError(f'Unknown split {split!r}; choices: {list(splits)}')

    limit = cfg['data'].get('max_requests_per_split')
    split_paths = splits[split][:limit]

    pred_spec = cfg['prediction']
    module = pred_spec['module']
    prediction = None if 'scheme' in pred_spec else resolve_prediction(pred_spec)

    # For dataset loading: always read router_weights_topk.bin if present on disk so we can compute weighted coverage,
    # while only passing weighted router inputs into InputFeatures if the model itself was trained with them.
    trained_weighted_inputs = bool(prediction is not None and prediction.weighted_router_features)
    ds_prediction = replace(prediction, weighted_router_features=True) if prediction is not None else None

    dataset = RoutingDataset(
        split_paths,
        module=module,
        scheme=pred_spec.get('scheme', 'B'),
        phase=phase,
        sequence_length=cfg['data']['sequence_length'],
        max_tokens_per_request=cfg['data'].get('max_tokens_per_request'),
        cache_root=cfg['data'].get('cache_root'),
        prediction=ds_prediction,
        return_teacher_logits=False,
    )
    if prediction is not None:
        prediction = with_model_metadata(
            prediction,
            hidden_size=dataset.hidden_size,
            num_experts=dataset.num_experts,
            top_k=dataset.top_k,
            num_model_layers=dataset.num_layers,
            hc_count=dataset.hc_count,
        )

    # Load model with exact training-time prediction config.
    model_path = cfg.get('model_path', cfg['data'].get('model_path'))
    if cfg.get('router_history'):
        model = RouterHistoryPredictor(cfg['model'], prediction, model_path)
    else:
        model = build_model(cfg['model'], prediction or module, model_path)

    ckpt = torch.load(model_dir / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'])
    model = model.to(device).eval()

    bs = batch_size_override or cfg['training']['batch_size']
    workers = cfg['data']['num_workers'] if num_workers_override is None else num_workers_override
    worker_opts = {'prefetch_factor': cfg['data'].get('prefetch_factor', 2)} if workers > 0 else {}
    loader = DataLoader(
        dataset,
        batch_size=bs,
        shuffle=False,
        collate_fn=collate,
        num_workers=workers,
        pin_memory=device.type == 'cuda',
        **worker_opts,
    )

    features = InputFeatures(prediction, model_path, router_history=cfg.get('router_history', False)).to(device)
    amp = bool(cfg['training'].get('bf16', False) and device.type == 'cuda')

    ks = sorted(set(int(k) for k in ks))
    max_k = max(ks)
    if not 1 <= max_k <= dataset.num_experts:
        raise ValueError(f'Top-K values must lie within [1, {dataset.num_experts}], got {ks}')

    num_layers = prediction.num_target_layers if prediction is not None else 8
    hit_counts = {k: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for k in ks}
    all8_counts = {k: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for k in ks}
    weight_sums = {k: torch.zeros((2, num_layers), dtype=torch.float64, device=device) for k in ks}
    has_weights = False
    tokens = [0, 0]

    for raw_batch in loader:
        valid = raw_batch['mask']
        decode = valid & (raw_batch['phase'] == 1)
        n_all = int(valid.sum())
        n_dec = int(decode.sum())
        tokens[0] += n_all
        tokens[1] += n_dec

        batch = to_device(raw_batch, device)
        eval_weights = batch.get('target_weights')
        if eval_weights is not None:
            has_weights = True

        # Strip weights from feature builder if checkpoint was trained with binary multi-hot router features.
        feat_input = batch
        if not trained_weighted_inputs:
            feat_input = {k: v for k, v in batch.items() if k not in ('target_weights', 'curr_router_weights')}
        feat_batch = features(feat_input)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(feat_batch)

        top_idx = logits.topk(max_k, dim=-1).indices  # [B, T, L, max_k]
        target_ids = batch['target_ids']              # [B, T, L, 8]
        # match[b, t, l, r, j] is True iff rank-r predicted expert equals j-th true expert.
        match = top_idx.unsqueeze(-1) == target_ids.unsqueeze(-2)
        masks = torch.stack((valid, decode)).to(device, non_blocking=True).unsqueeze(-1)  # [2, B, T, 1]

        for k in ks:
            hit_each = match[..., :k, :].any(dim=-2)  # [B, T, L, 8]
            hits = hit_each.sum(dim=-1)               # [B, T, L]
            all8 = hit_each.all(dim=-1).to(torch.int64)
            hit_counts[k] += (hits.unsqueeze(0) * masks).sum(dim=(1, 2))
            all8_counts[k] += (all8.unsqueeze(0) * masks).sum(dim=(1, 2))
            if eval_weights is not None:
                w_hit = (hit_each.to(torch.float64) * eval_weights.to(torch.float64)).sum(dim=-1)
                weight_sums[k] += (w_hit.unsqueeze(0) * masks.to(torch.float64)).sum(dim=(1, 2))

    target_start = prediction.target_start if prediction is not None else int(str(module).upper().removeprefix('P')) * 8
    result = {
        'module': module,
        'target_layers': [target_start + i for i in range(num_layers)],
        'hidden_layer': prediction.hidden_layer if prediction is not None else None,
        'model_name': target['model_name'],
        'model_dir': str(model_dir),
        'best_epoch': ckpt.get('epoch'),
        'split': split,
        'ks': ks,
    }

    for subset_idx, subset in enumerate(('all', 'decode')):
        count = tokens[subset_idx]
        sub_res = {'tokens': count, 'by_k': {}}
        for k in ks:
            if count > 0:
                per_layer_cov = (hit_counts[k][subset_idx].double() / (dataset.top_k * count)).tolist()
                per_layer_all8 = (all8_counts[k][subset_idx].double() / count).tolist()
                per_layer_wcov = (
                    (weight_sums[k][subset_idx] / count).tolist() if has_weights else None
                )
                sub_res['by_k'][str(k)] = {
                    'coverage': sum(per_layer_cov) / num_layers,
                    'weighted_coverage': sum(per_layer_wcov) / num_layers if per_layer_wcov is not None else None,
                    'all8_hit_rate': sum(per_layer_all8) / num_layers,
                    'per_layer_coverage': per_layer_cov,
                    'per_layer_weighted_coverage': per_layer_wcov,
                    'per_layer_all8_hit_rate': per_layer_all8,
                }
            else:
                sub_res['by_k'][str(k)] = None
        result[subset] = sub_res
    return result


def _worker_run(args_tuple):
    gpu_id, chunk_targets, ks, split, phase, batch_size, num_workers = args_tuple
    if gpu_id is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        dev = 'cuda:0'
    else:
        dev = 'auto'
    out = []
    for t in chunk_targets:
        res = evaluate_target_topk(
            t,
            ks=ks,
            split=split,
            phase=phase,
            batch_size_override=batch_size,
            num_workers_override=num_workers,
            device_str=dev,
        )
        out.append(res)
    return out


def format_markdown_summary(results: list[dict], ks: list[int], subset: str = 'decode') -> str:
    ks = sorted(set(int(k) for k in ks))
    cov_cols = ' | '.join(f'Top-{k} R@8' for k in ks)
    w_cols = ' | '.join(f'Top-{k} WtR' for k in ks)
    header = f'| Module (Layers) | Model | {cov_cols} | {w_cols} |'
    sep = '|' + '|'.join(['---', '---'] + ['---:'] * (2 * len(ks))) + '|'
    lines = [header, sep]

    agg_cov = {k: [] for k in ks}
    agg_wcov = {k: [] for k in ks}
    agg_all8 = {k: [] for k in ks}

    for r in results:
        tl = r['target_layers']
        l_str = f'L{tl[0]}–{tl[-1]}' if len(tl) > 1 else f'L{tl[0]}'
        by_k = r[subset]['by_k']
        c_vals, w_vals = [], []
        for k in ks:
            entry = by_k.get(str(k)) if by_k else None
            if entry is None:
                c_vals.append('N/A')
                w_vals.append('N/A')
            else:
                c = entry['coverage']
                wc = entry['weighted_coverage']
                a8 = entry['all8_hit_rate']
                agg_cov[k].append(c)
                agg_all8[k].append(a8)
                c_vals.append(f'{c:.4f}')
                if wc is not None:
                    agg_wcov[k].append(wc)
                    w_vals.append(f'{wc:.4f}')
                else:
                    w_vals.append('N/A')
        lines.append(f"| `{r['module']}` ({l_str}) | `{r['model_name']}` | {' | '.join(c_vals)} | {' | '.join(w_vals)} |")

    if len(results) > 1 and all(agg_cov[k] for k in ks):
        mean_c = ' | '.join(f"**{sum(agg_cov[k]) / len(agg_cov[k]):.4f}**" for k in ks)
        mean_w = ' | '.join(
            f"**{sum(agg_wcov[k]) / len(agg_wcov[k]):.4f}**" if agg_wcov[k] else 'N/A'
            for k in ks
        )
        lines.append(f'| **Mean ({len(results)} modules)** | — | {mean_c} | {mean_w} |')
        mean_a8 = ', '.join(f'Top-{k}: {sum(agg_all8[k]) / len(agg_all8[k]):.4f}' for k in ks)
        lines.append(f'\nZero-Miss (All 8/8 Experts Hit) {subset.capitalize()} Mean: {mean_a8}')

    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description='Evaluate Top-K expert prefetch coverage across run directories.')
    parser.add_argument('paths', nargs='+', help='Run directories, module directories (e.g. .../P0), or model directories')
    parser.add_argument('--ks', default='8,10,12,16', help='Comma-separated K values (default: 8,10,12,16)')
    parser.add_argument('--split', default='test', choices=('val', 'test', 'train'), help='Dataset split (default: test)')
    parser.add_argument('--phase', default='both', choices=('both', 'decode', 'prefill'),
                        help="Dataset read phase; 'both' preserves exact prefill->decode causal boundary (default: both)")
    parser.add_argument('--model', default='best',
                        help="Which model per module: 'best' (by val decode R@8), 'all', or exact model name (default: best)")
    parser.add_argument('--gpus', default='', help='Comma-separated GPU IDs for parallel evaluation (default: auto)')
    parser.add_argument('--device', default='auto', help='Torch device when running single-process (default: auto)')
    parser.add_argument('--batch-size', type=int, default=None, help='Override evaluation batch size')
    parser.add_argument('--num-workers', type=int, default=None, help='Override DataLoader num_workers')
    parser.add_argument('--output-json', default='', help='Optional path to save full JSON report')
    args = parser.parse_args()

    ks = [int(x.strip()) for x in args.ks.split(',') if x.strip()]
    targets = discover_targets(args.paths, select_model=args.model)
    if not targets:
        parser.error('No trained model directories (with best.pt and config.yaml) found in given paths.')

    gpu_ids = [x.strip() for x in args.gpus.split(',') if x.strip()]
    if not gpu_ids and args.device == 'auto' and torch.cuda.is_available() and torch.cuda.device_count() > 1 and len(targets) > 1:
        vis = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
        if vis:
            gpu_ids = [x.strip() for x in vis.split(',') if x.strip()]
        else:
            gpu_ids = [str(i) for i in range(torch.cuda.device_count())]

    if len(gpu_ids) > 1 and len(targets) > 1:
        import multiprocessing as mp
        n_workers = min(len(gpu_ids), len(targets))
        shards = [targets[i::n_workers] for i in range(n_workers)]
        tasks = [
            (gpu_ids[i], shards[i], ks, args.split, args.phase, args.batch_size, args.num_workers)
            for i in range(n_workers)
        ]
        results = []
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context('spawn')) as pool:
            for part in pool.map(_worker_run, tasks):
                results.extend(part)
        results.sort(key=lambda item: (_natural_key(item['module']), item['model_name']))
    else:
        dev = f'cuda:{gpu_ids[0]}' if len(gpu_ids) == 1 else args.device
        results = [
            evaluate_target_topk(
                t,
                ks=ks,
                split=args.split,
                phase=args.phase,
                batch_size_override=args.batch_size,
                num_workers_override=args.num_workers,
                device_str=dev,
            )
            for t in targets
        ]

    print(f'=== Split: {args.split} | Subset: Decode ===')
    print(format_markdown_summary(results, ks, subset='decode'))
    if args.phase == 'both':
        print(f'\n=== Split: {args.split} | Subset: All (Prefill + Decode) ===')
        print(format_markdown_summary(results, ks, subset='all'))

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({'split': args.split, 'ks': ks, 'results': results}, indent=2) + '\n')
        print(f'\nSaved detailed JSON report to {out_path}')


if __name__ == '__main__':
    main()
