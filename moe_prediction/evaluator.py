"""Loss, per-token Recall@K / NDCG / threshold metrics, and speculative-verification union Recall@K."""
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


def _make_accumulators(models, ks, thresholds, num_layers, device, with_union=False):
    acc = {
        'counts': {name: {k: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for k in ks} for name in models},
        'all_hits': {name: {k: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for k in ks} for name in models},
        'ndcg_sums': {name: torch.zeros((2, num_layers), dtype=torch.float64, device=device) for name in models},
        'thr_tp': {name: {tau: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for tau in thresholds} for name in models},
        'thr_sel': {name: {tau: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for tau in thresholds} for name in models},
        'losses': {name: torch.zeros((), dtype=torch.float64, device=device) for name in models},
        'tokens': [0, 0],
    }
    if with_union:
        acc['windows'] = [0, 0]
        acc['true_union_total'] = torch.zeros((2, num_layers), dtype=torch.int64, device=device)
        acc['cold_true_total'] = torch.zeros((2, num_layers), dtype=torch.int64, device=device)
        acc['union_hits'] = {name: {k: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for k in ks} for name in models}
        acc['union_all_hits'] = {name: {k: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for k in ks} for name in models}
        acc['pred_union_total'] = {name: {k: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for k in ks} for name in models}
        acc['cold_union_hits'] = {name: {k: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for k in ks} for name in models}
        acc['cold_pred_total'] = {name: {k: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for k in ks} for name in models}
        acc['cold_thr_tp'] = {name: {tau: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for tau in thresholds} for name in models}
        acc['cold_thr_sel'] = {name: {tau: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for tau in thresholds} for name in models}
    return acc


def _scatter_union_mask(indices, slot_mask, num_experts):
    """Build [W, L, E] boolean union mask across active slots in each window.

    indices: [W, S, L, K] int64 expert indices
    slot_mask: [W, S] bool active slot mask
    """
    bsz, slots, num_layers, width = indices.shape
    counts = torch.zeros((bsz, num_layers, num_experts), dtype=torch.int32, device=indices.device)
    flat_idx = indices.permute(0, 2, 1, 3).reshape(bsz, num_layers, slots * width)
    flat_src = (
        slot_mask[:, None, :, None]
        .expand(bsz, num_layers, slots, width)
        .reshape(bsz, num_layers, slots * width)
        .to(torch.int32)
    )
    counts.scatter_add_(2, flat_idx, flat_src)
    return counts > 0


def _format_metrics(acc, models, ks, thresholds, num_layers, top_k):
    counts, all_hit_counts, losses, tokens = acc['counts'], acc['all_hits'], acc['losses'], acc['tokens']
    ndcg_sums, thr_tp, thr_sel = acc['ndcg_sums'], acc['thr_tp'], acc['thr_sel']
    has_union = 'windows' in acc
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
            if has_union:
                win_count = acc['windows'][subset_idx]
                true_u = acc['true_union_total'][subset_idx].double()
                cold_u = acc['cold_true_total'][subset_idx].double()
                sub['windows'] = win_count
                if win_count:
                    avg_true_layers = (true_u / win_count).tolist()
                    sub['avg_true_union_size'] = sum(avg_true_layers) / num_layers
                    sub['per_layer_avg_true_union_size'] = avg_true_layers
                    total_true_u = true_u.sum().item()
                    sub['cold_miss_rate'] = (cold_u.sum().item() / total_true_u) if total_true_u > 0 else 0.0
                    sub['avg_cold_true_size'] = (cold_u.sum().item() / (win_count * num_layers))
                else:
                    sub['avg_true_union_size'] = None
                    sub['per_layer_avg_true_union_size'] = None
                    sub['cold_miss_rate'] = None
                    sub['avg_cold_true_size'] = None
                for k in ks:
                    if win_count:
                        u_rec_layers = (acc['union_hits'][name][k][subset_idx].double() / true_u.clamp_min(1.0)).tolist()
                        u_all_layers = (acc['union_all_hits'][name][k][subset_idx].double() / win_count).tolist()
                        avg_pred_layers = (acc['pred_union_total'][name][k][subset_idx].double() / win_count).tolist()
                        sub[f'union_recall_at_{k}'] = sum(u_rec_layers) / num_layers
                        sub[f'per_layer_union_recall_at_{k}'] = u_rec_layers
                        sub[f'union_all_hit_at_{k}'] = sum(u_all_layers) / num_layers
                        sub[f'per_layer_union_all_hit_at_{k}'] = u_all_layers
                        sub[f'avg_pred_union_size_at_{k}'] = sum(avg_pred_layers) / num_layers
                        sub[f'per_layer_avg_pred_union_size_at_{k}'] = avg_pred_layers
                        c_hits = acc['cold_union_hits'][name][k][subset_idx].double()
                        c_pred = acc['cold_pred_total'][name][k][subset_idx].double()
                        c_rec_layers = torch.where(cold_u > 0, c_hits / cold_u.clamp_min(1.0), torch.zeros_like(c_hits)).tolist()
                        c_prec_layers = torch.where(c_pred > 0, c_hits / c_pred.clamp_min(1.0), torch.zeros_like(c_hits)).tolist()
                        tot_cold_u = cold_u.sum().item()
                        tot_cold_p = c_pred.sum().item()
                        sub[f'cold_union_recall_at_{k}'] = (c_hits.sum().item() / tot_cold_u) if tot_cold_u > 0 else 0.0
                        sub[f'per_layer_cold_union_recall_at_{k}'] = c_rec_layers
                        sub[f'cold_union_precision_at_{k}'] = (c_hits.sum().item() / tot_cold_p) if tot_cold_p > 0 else 0.0
                        sub[f'per_layer_cold_union_precision_at_{k}'] = c_prec_layers
                    else:
                        sub[f'union_recall_at_{k}'] = None
                        sub[f'per_layer_union_recall_at_{k}'] = None
                        sub[f'union_all_hit_at_{k}'] = None
                        sub[f'per_layer_union_all_hit_at_{k}'] = None
                        sub[f'avg_pred_union_size_at_{k}'] = None
                        sub[f'per_layer_avg_pred_union_size_at_{k}'] = None
                        sub[f'cold_union_recall_at_{k}'] = None
                        sub[f'per_layer_cold_union_recall_at_{k}'] = None
                        sub[f'cold_union_precision_at_{k}'] = None
                        sub[f'per_layer_cold_union_precision_at_{k}'] = None
                for tau in thresholds:
                    tag = _threshold_tag(tau)
                    if win_count:
                        ctp = acc['cold_thr_tp'][name][tau][subset_idx].double()
                        csel = acc['cold_thr_sel'][name][tau][subset_idx].double()
                        tot_cold_u = cold_u.sum().item()
                        tot_csel = csel.sum().item()
                        sub[f'cold_union_precision_at_{tag}'] = (ctp.sum().item() / tot_csel) if tot_csel > 0 else 0.0
                        sub[f'cold_union_recall_at_{tag}'] = (ctp.sum().item() / tot_cold_u) if tot_cold_u > 0 else 0.0
                        sub[f'cold_avg_selected_at_{tag}'] = tot_csel / (win_count * num_layers)
                    else:
                        sub[f'cold_union_precision_at_{tag}'] = None
                        sub[f'cold_union_recall_at_{tag}'] = None
                        sub[f'cold_avg_selected_at_{tag}'] = None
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
    with_union = spec_cfg is not None
    draft_lens = tuple(range(1, spec_cfg.max_draft_len + 1)) if with_union else (None,)

    agg = None
    per_len_acc = {}
    prev_chunks = {}
    num_layers = 8
    top_k = 8
    discounts = None

    for raw_batch in loader:
        if agg is None:
            num_layers = raw_batch['target_ids'].shape[-2]
            top_k = raw_batch['target_ids'].shape[-1]
            discounts = 1.0 / torch.log2(torch.arange(2, top_k + 2, device=device, dtype=torch.float32))
            agg = _make_accumulators(models, ks, thresholds, num_layers, device, with_union=with_union)
            if with_union:
                for dl in draft_lens:
                    per_len_acc[dl] = _make_accumulators(models, ks, thresholds, num_layers, device, with_union=True)

        gpu_raw = to_device(raw_batch, device)
        for dl in draft_lens:
            if features is not None:
                batch = features(gpu_raw, eval_draft_len=dl) if with_union else features(gpu_raw)
            else:
                batch = gpu_raw
            valid = batch['mask']
            count = int(valid.sum())
            if count == 0:
                continue
            decode = valid & (batch['phase'] == 1)
            dec_count = int(decode.sum())
            masks = torch.stack((valid, decode)).unsqueeze(-1)
            agg['tokens'][0] += count
            agg['tokens'][1] += dec_count
            if with_union:
                dl_acc = per_len_acc[dl]
                dl_acc['tokens'][0] += count
                dl_acc['tokens'][1] += dec_count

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

            if with_union:
                win_all = valid.any(dim=1)
                win_dec = win_all & (decode == valid).all(dim=1)
                win_masks = torch.stack((win_all, win_dec)).unsqueeze(-1)  # [2, W, 1]
                win_counts = [int(win_all.sum()), int(win_dec.sum())]
                agg['windows'][0] += win_counts[0]
                agg['windows'][1] += win_counts[1]
                dl_acc['windows'][0] += win_counts[0]
                dl_acc['windows'][1] += win_counts[1]
                true_union = None
                true_size = None
                cold_mask = None
                cold_true = None
                raw_bsz = int(raw_batch['target_ids'].shape[0])

            for name, (model, loss_config) in models.items():
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                    logits = model(batch)
                    loss = compute_loss(logits, batch, loss_config)
                num_experts = logits.size(-1)
                top_idx = logits.topk(min(need_k, num_experts), dim=-1).indices
                match = top_idx.unsqueeze(-1) == target_ids.unsqueeze(-2)
                if with_union and true_union is None:
                    true_union = _scatter_union_mask(target_ids, valid, num_experts)
                    true_size = true_union.sum(dim=-1)  # [W, L]
                    true_u_add = (true_size.unsqueeze(0) * win_masks).sum(dim=1)  # [2, L]
                    agg['true_union_total'] += true_u_add
                    dl_acc['true_union_total'] += true_u_add
                    # Strictly causal ~120-token sliding-window / ~55%-65% LRU cold mask
                    w_tot = true_union.shape[0]
                    if raw_bsz > 0 and w_tot % raw_bsz == 0:
                        b_cnt, w_per = raw_bsz, w_tot // raw_bsz
                    else:
                        b_cnt, w_per = 1, w_tot
                    u4 = true_union.view(b_cnt, w_per, num_layers, num_experts)
                    chunk_u = u4.any(dim=1)  # [b_cnt, L, E]
                    prev2 = prev_chunks.get(dl)
                    if prev2 is None or prev2.shape[1:] != (num_layers, num_experts):
                        prev2 = torch.zeros((2, num_layers, num_experts), dtype=torch.bool, device=device)
                    hist = torch.cat([prev2, chunk_u], dim=0)  # [b_cnt + 2, L, E]
                    prior_warm = hist[0:b_cnt] | hist[1:b_cnt + 1]  # [b_cnt, L, E]
                    prev_chunks[dl] = hist[-2:].detach()
                    u4_int = u4.to(torch.int32)
                    prefix_warm = (u4_int.cumsum(dim=1) - u4_int) > 0
                    warm_mask = (prior_warm.unsqueeze(1) | prefix_warm).reshape(w_tot, num_layers, num_experts)
                    cold_mask = ~warm_mask
                    cold_true = true_union & cold_mask
                    cold_u_add = (cold_true.sum(dim=-1).unsqueeze(0) * win_masks).sum(dim=1)
                    agg['cold_true_total'] += cold_u_add
                    dl_acc['cold_true_total'] += cold_u_add

                for k in ks:
                    k_eff = min(k, top_idx.size(-1))
                    hit_each = match[..., :k_eff, :].any(dim=-2)
                    hits = hit_each.sum(dim=-1)
                    all_hit = hit_each.all(dim=-1).to(torch.int64)
                    c_add = (hits.unsqueeze(0) * masks).sum(dim=(1, 2))
                    a_add = (all_hit.unsqueeze(0) * masks).sum(dim=(1, 2))
                    agg['counts'][name][k] += c_add
                    agg['all_hits'][name][k] += a_add
                    if with_union:
                        dl_acc['counts'][name][k] += c_add
                        dl_acc['all_hits'][name][k] += a_add
                        pred_union = _scatter_union_mask(top_idx[..., :k_eff], valid, num_experts)
                        u_hits = (pred_union & true_union).sum(dim=-1)  # [W, L]
                        u_all = (u_hits == true_size).to(torch.int64)   # [W, L]
                        p_size = pred_union.sum(dim=-1)                 # [W, L]
                        uh_add = (u_hits.unsqueeze(0) * win_masks).sum(dim=1)
                        ua_add = (u_all.unsqueeze(0) * win_masks).sum(dim=1)
                        ps_add = (p_size.unsqueeze(0) * win_masks).sum(dim=1)
                        agg['union_hits'][name][k] += uh_add
                        agg['union_all_hits'][name][k] += ua_add
                        agg['pred_union_total'][name][k] += ps_add
                        dl_acc['union_hits'][name][k] += uh_add
                        dl_acc['union_all_hits'][name][k] += ua_add
                        dl_acc['pred_union_total'][name][k] += ps_add
                        c_pred = pred_union & cold_mask
                        ch_add = ((c_pred & cold_true).sum(dim=-1).unsqueeze(0) * win_masks).sum(dim=1)
                        cp_add = (c_pred.sum(dim=-1).unsqueeze(0) * win_masks).sum(dim=1)
                        agg['cold_union_hits'][name][k] += ch_add
                        agg['cold_pred_total'][name][k] += cp_add
                        dl_acc['cold_union_hits'][name][k] += ch_add
                        dl_acc['cold_pred_total'][name][k] += cp_add

                pred_rel = (match[..., :top_k, :].to(gains.dtype) * gains.unsqueeze(-2)).sum(dim=-1)
                ndcg = (pred_rel * discounts[:pred_rel.size(-1)]).sum(dim=-1) / idcg
                n_add = (ndcg.double().unsqueeze(0) * masks).sum(dim=(1, 2))
                agg['ndcg_sums'][name] += n_add
                if with_union:
                    dl_acc['ndcg_sums'][name] += n_add

                if thresholds:
                    if pos_mask is None:
                        pos_mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, target_ids, True)
                    probs = torch.sigmoid(logits.float())
                    win_probs = probs.masked_fill(~valid.unsqueeze(-1).unsqueeze(-1), 0.0).amax(dim=1) if with_union else None
                    for tau in thresholds:
                        sel = probs >= tau
                        tp = (sel & pos_mask).sum(dim=-1)
                        sc = sel.sum(dim=-1)
                        tp_add = (tp.unsqueeze(0) * masks).sum(dim=(1, 2))
                        sc_add = (sc.unsqueeze(0) * masks).sum(dim=(1, 2))
                        agg['thr_tp'][name][tau] += tp_add
                        agg['thr_sel'][name][tau] += sc_add
                        if with_union:
                            dl_acc['thr_tp'][name][tau] += tp_add
                            dl_acc['thr_sel'][name][tau] += sc_add
                            c_sel_w = (win_probs >= tau) & cold_mask
                            ctp_add = ((c_sel_w & cold_true).sum(dim=-1).unsqueeze(0) * win_masks).sum(dim=1)
                            csc_add = (c_sel_w.sum(dim=-1).unsqueeze(0) * win_masks).sum(dim=1)
                            agg['cold_thr_tp'][name][tau] += ctp_add
                            agg['cold_thr_sel'][name][tau] += csc_add
                            dl_acc['cold_thr_tp'][name][tau] += ctp_add
                            dl_acc['cold_thr_sel'][name][tau] += csc_add

                agg['losses'][name] += loss * count
                if with_union:
                    dl_acc['losses'][name] += loss * count

    if agg is None:
        agg = _make_accumulators(models, ks, thresholds, num_layers, device, with_union=with_union)
        if with_union:
            for dl in draft_lens:
                per_len_acc[dl] = _make_accumulators(models, ks, thresholds, num_layers, device, with_union=True)

    results = _format_metrics(agg, models, ks, thresholds, num_layers, top_k)
    if with_union:
        per_len_formatted = {
            str(dl): _format_metrics(per_len_acc[dl], models, ks, thresholds, num_layers, top_k)
            for dl in draft_lens
        }
        for name in models:
            results[name]['by_draft_len'] = {dl_str: per_len_formatted[dl_str][name] for dl_str in per_len_formatted}
    return results
