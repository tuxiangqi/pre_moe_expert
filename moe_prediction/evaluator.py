"""Loss and Recall@K for all tokens and for the decode subset."""
import torch

from .loss import compute_loss


def recall_at_k_hits(logits, target_ids, k):
    k = min(int(k), logits.size(-1))
    selected = logits.topk(k, dim=-1).indices
    return (selected.unsqueeze(-1) == target_ids.unsqueeze(-2)).any(-1).sum(-1)


def recall_at_8_hits(logits, target_ids):
    return recall_at_k_hits(logits, target_ids, 8)


def to_device(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _threshold_tag(tau):
    return f'p{int(round(float(tau) * 100)):02d}'


def evaluate(model, loader, device, loss_config, amp, eval_ks=(8,), eval_thresholds=(), amp_dtype=torch.bfloat16):
    return evaluate_many(
        {'model': (model, loss_config)}, loader, device, amp,
        eval_ks=eval_ks, eval_thresholds=eval_thresholds, amp_dtype=amp_dtype,
    )['model']


def _make_accumulators(models, ks, thresholds, num_layers, device):
    return (
        {name: {k: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for k in ks} for name in models},
        {name: {k: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for k in ks} for name in models},
        {name: torch.zeros((2, num_layers), dtype=torch.float64, device=device) for name in models},
        {name: {tau: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for tau in thresholds} for name in models},
        {name: {tau: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for tau in thresholds} for name in models},
        {name: torch.zeros((), dtype=torch.float64, device=device) for name in models},
        [0, 0],
    )


def _format_metrics(counts, all_hit_counts, ndcg_sums, thr_tp, thr_sel, losses, tokens, models, ks, thresholds, num_layers, top_k):
    results = {}
    for name in models:
        result = {'loss': (losses[name] / tokens[0]).item() if tokens[0] else None}
        for subset_idx, (subset, count) in enumerate(zip(('all', 'decode'), tokens)):
            sub = {'tokens': count}
            for k in ks:
                layers = (counts[name][k][subset_idx].double() / (top_k * count)).tolist() if count else None
                all_layers = (all_hit_counts[name][k][subset_idx].double() / count).tolist() if count else None
                sub[f'recall_at_{k}'] = sum(layers) / num_layers if layers is not None else None
                sub[f'per_layer_recall_at_{k}'] = layers
                sub[f'all_hit_at_{k}'] = sum(all_layers) / num_layers if all_layers is not None else None
                sub[f'per_layer_all_hit_at_{k}'] = all_layers
            ndcg_layers = (ndcg_sums[name][subset_idx] / count).tolist() if count else None
            sub[f'ndcg_at_{top_k}'] = sum(ndcg_layers) / num_layers if ndcg_layers is not None else None
            sub[f'per_layer_ndcg_at_{top_k}'] = ndcg_layers
            for tau in thresholds:
                tag = _threshold_tag(tau)
                if count:
                    tp_l = thr_tp[name][tau][subset_idx].double()
                    sel_l = thr_sel[name][tau][subset_idx].double()
                    prec_layers = torch.where(sel_l > 0, tp_l / sel_l.clamp(min=1.0), torch.zeros_like(tp_l)).tolist()
                    rec_layers = (tp_l / (top_k * count)).tolist()
                    avg_sel_layers = (sel_l / count).tolist()
                    total_sel = sel_l.sum().item()
                    sub[f'precision_at_{tag}'] = (tp_l.sum().item() / total_sel) if total_sel > 0 else 0.0
                    sub[f'per_layer_precision_at_{tag}'] = prec_layers
                    sub[f'recall_at_{tag}'] = sum(rec_layers) / num_layers
                    sub[f'per_layer_recall_at_{tag}'] = rec_layers
                    sub[f'avg_selected_at_{tag}'] = sum(avg_sel_layers) / num_layers
                    sub[f'per_layer_avg_selected_at_{tag}'] = avg_sel_layers
                else:
                    sub[f'precision_at_{tag}'] = None
                    sub[f'per_layer_precision_at_{tag}'] = None
                    sub[f'recall_at_{tag}'] = None
                    sub[f'per_layer_recall_at_{tag}'] = None
                    sub[f'avg_selected_at_{tag}'] = None
                    sub[f'per_layer_avg_selected_at_{tag}'] = None
            result[subset] = sub
        results[name] = result
    return results


@torch.no_grad()
def evaluate_many(models, loader, device, amp, features=None, eval_ks=(8,), eval_thresholds=(), amp_dtype=torch.bfloat16):
    for model, _ in models.values():
        model.eval()
    ks = sorted({int(k) for k in eval_ks})
    if not ks or ks[0] < 1:
        raise ValueError(f'eval_ks must contain positive integers, got {eval_ks}')
    thresholds = tuple(sorted({round(float(t), 4) for t in (eval_thresholds or ())}))
    if any(not 0.0 < t < 1.0 for t in thresholds):
        raise ValueError(f'eval_thresholds must be in (0, 1), got {eval_thresholds}')
    max_k = max(ks)
    spec_cfg = getattr(features, 'spec_verify', None) if features is not None else None
    draft_lens = tuple(range(1, spec_cfg.max_draft_len + 1)) if spec_cfg is not None else (None,)

    counts = None
    all_hit_counts = None
    ndcg_sums = None
    thr_tp = None
    thr_sel = None
    losses = None
    tokens = None
    per_len_acc = {}
    num_layers = 8
    top_k = 8
    discounts = None

    for raw_batch in loader:
        if counts is None:
            num_layers = raw_batch['target_ids'].shape[-2]
            top_k = raw_batch['target_ids'].shape[-1]
            discounts = 1.0 / torch.log2(torch.arange(2, top_k + 2, device=device, dtype=torch.float32))
            counts, all_hit_counts, ndcg_sums, thr_tp, thr_sel, losses, tokens = _make_accumulators(
                models, ks, thresholds, num_layers, device
            )
            if spec_cfg is not None:
                for dl in draft_lens:
                    per_len_acc[dl] = _make_accumulators(models, ks, thresholds, num_layers, device)

        gpu_raw = to_device(raw_batch, device)
        for dl in draft_lens:
            if features is not None:
                batch = features(gpu_raw, eval_draft_len=dl) if spec_cfg is not None else features(gpu_raw)
            else:
                batch = gpu_raw
            valid = batch['mask']
            count = int(valid.sum())
            if count == 0:
                continue
            decode = valid & (batch['phase'] == 1)
            dec_count = int(decode.sum())
            masks = torch.stack((valid, decode)).unsqueeze(-1)
            tokens[0] += count
            tokens[1] += dec_count
            if spec_cfg is not None:
                dl_counts, dl_all_hits, dl_ndcg, dl_thr_tp, dl_thr_sel, dl_losses, dl_tokens = per_len_acc[dl]
                dl_tokens[0] += count
                dl_tokens[1] += dec_count

            target_ids = batch['target_ids']
            target_weights = batch.get('target_weights')
            gains = (
                target_weights.float().clamp(min=0.0)
                if target_weights is not None
                else torch.ones_like(target_ids, dtype=torch.float32)
            )
            idcg = (gains.sort(dim=-1, descending=True).values * discounts).sum(dim=-1).clamp(min=1e-7)
            need_k = max(max_k, top_k)
            pos_mask = None

            for name, (model, loss_config) in models.items():
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                    logits = model(batch)
                    loss = compute_loss(logits, batch, loss_config)
                top_idx = logits.topk(min(need_k, logits.size(-1)), dim=-1).indices
                match = top_idx.unsqueeze(-1) == target_ids.unsqueeze(-2)
                for k in ks:
                    hit_each = match[..., :min(k, top_idx.size(-1)), :].any(dim=-2)
                    hits = hit_each.sum(dim=-1)
                    all_hit = hit_each.all(dim=-1).to(torch.int64)
                    c_add = (hits.unsqueeze(0) * masks).sum(dim=(1, 2))
                    a_add = (all_hit.unsqueeze(0) * masks).sum(dim=(1, 2))
                    counts[name][k] += c_add
                    all_hit_counts[name][k] += a_add
                    if spec_cfg is not None:
                        dl_counts[name][k] += c_add
                        dl_all_hits[name][k] += a_add
                pred_rel = (match[..., :top_k, :].to(gains.dtype) * gains.unsqueeze(-2)).sum(dim=-1)
                ndcg = (pred_rel * discounts[:pred_rel.size(-1)]).sum(dim=-1) / idcg
                n_add = (ndcg.double().unsqueeze(0) * masks).sum(dim=(1, 2))
                ndcg_sums[name] += n_add
                if spec_cfg is not None:
                    dl_ndcg[name] += n_add
                if thresholds:
                    if pos_mask is None:
                        pos_mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, target_ids, True)
                    probs = torch.sigmoid(logits.float())
                    for tau in thresholds:
                        sel = probs >= tau
                        tp = (sel & pos_mask).sum(dim=-1)
                        sc = sel.sum(dim=-1)
                        tp_add = (tp.unsqueeze(0) * masks).sum(dim=(1, 2))
                        sc_add = (sc.unsqueeze(0) * masks).sum(dim=(1, 2))
                        thr_tp[name][tau] += tp_add
                        thr_sel[name][tau] += sc_add
                        if spec_cfg is not None:
                            dl_thr_tp[name][tau] += tp_add
                            dl_thr_sel[name][tau] += sc_add
                losses[name] += loss * count
                if spec_cfg is not None:
                    dl_losses[name] += loss * count

    if counts is None:
        counts, all_hit_counts, ndcg_sums, thr_tp, thr_sel, losses, tokens = _make_accumulators(
            models, ks, thresholds, num_layers, device
        )
        if spec_cfg is not None:
            for dl in draft_lens:
                per_len_acc[dl] = _make_accumulators(models, ks, thresholds, num_layers, device)

    results = _format_metrics(
        counts, all_hit_counts, ndcg_sums, thr_tp, thr_sel, losses, tokens, models, ks, thresholds, num_layers, top_k
    )
    if spec_cfg is not None:
        per_len_formatted = {
            str(dl): _format_metrics(*per_len_acc[dl], models, ks, thresholds, num_layers, top_k)
            for dl in draft_lens
        }
        for name in models:
            results[name]['by_draft_len'] = {dl_str: per_len_formatted[dl_str][name] for dl_str in per_len_formatted}
    return results
