"""Loss, per-token Recall@K, and speculative-verification union Recall@K."""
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


def evaluate(model, loader, device, loss_config, amp, eval_ks=(8,), amp_dtype=torch.bfloat16):
    return evaluate_many({'model': (model, loss_config)}, loader, device, amp, eval_ks=eval_ks, amp_dtype=amp_dtype)['model']


def _make_accumulators(models, ks, num_layers, device, with_union=False):
    acc = {
        'counts': {name: {k: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for k in ks} for name in models},
        'all_hits': {name: {k: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for k in ks} for name in models},
        'losses': {name: torch.zeros((), dtype=torch.float64, device=device) for name in models},
        'tokens': [0, 0],
    }
    if with_union:
        acc['windows'] = [0, 0]
        acc['true_union_total'] = torch.zeros((2, num_layers), dtype=torch.int64, device=device)
        acc['union_hits'] = {name: {k: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for k in ks} for name in models}
        acc['union_all_hits'] = {name: {k: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for k in ks} for name in models}
        acc['pred_union_total'] = {name: {k: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for k in ks} for name in models}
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


def _format_metrics(acc, models, ks, num_layers, top_k):
    counts, all_hit_counts, losses, tokens = acc['counts'], acc['all_hits'], acc['losses'], acc['tokens']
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
            if has_union:
                win_count = acc['windows'][subset_idx]
                true_u = acc['true_union_total'][subset_idx].double()
                sub['windows'] = win_count
                if win_count:
                    avg_true_layers = (true_u / win_count).tolist()
                    sub['avg_true_union_size'] = sum(avg_true_layers) / num_layers
                    sub['per_layer_avg_true_union_size'] = avg_true_layers
                else:
                    sub['avg_true_union_size'] = None
                    sub['per_layer_avg_true_union_size'] = None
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
                    else:
                        sub[f'union_recall_at_{k}'] = None
                        sub[f'per_layer_union_recall_at_{k}'] = None
                        sub[f'union_all_hit_at_{k}'] = None
                        sub[f'per_layer_union_all_hit_at_{k}'] = None
                        sub[f'avg_pred_union_size_at_{k}'] = None
            result[subset] = sub
        results[name] = result
    return results


@torch.no_grad()
def evaluate_many(models, loader, device, amp, features=None, eval_ks=(8,), amp_dtype=torch.bfloat16):
    for model, _ in models.values():
        model.eval()
    ks = sorted({int(k) for k in eval_ks})
    if not ks or ks[0] < 1:
        raise ValueError(f'eval_ks must contain positive integers, got {eval_ks}')
    max_k = max(ks)
    spec_cfg = getattr(features, 'spec_verify', None) if features is not None else None
    with_union = spec_cfg is not None
    draft_lens = tuple(range(1, spec_cfg.max_draft_len + 1)) if with_union else (None,)

    agg = None
    per_len_acc = {}
    num_layers = 8
    top_k = 8

    for raw_batch in loader:
        if agg is None:
            num_layers = raw_batch['target_ids'].shape[-2]
            top_k = raw_batch['target_ids'].shape[-1]
            agg = _make_accumulators(models, ks, num_layers, device, with_union=with_union)
            if with_union:
                for dl in draft_lens:
                    per_len_acc[dl] = _make_accumulators(models, ks, num_layers, device, with_union=True)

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

            for name, (model, loss_config) in models.items():
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                    logits = model(batch)
                    loss = compute_loss(logits, batch, loss_config)
                num_experts = logits.size(-1)
                top_idx = logits.topk(min(max_k, num_experts), dim=-1).indices
                match = top_idx.unsqueeze(-1) == target_ids.unsqueeze(-2)
                if with_union and true_union is None:
                    true_union = _scatter_union_mask(target_ids, valid, num_experts)
                    true_size = true_union.sum(dim=-1)  # [W, L]
                    true_u_add = (true_size.unsqueeze(0) * win_masks).sum(dim=1)  # [2, L]
                    agg['true_union_total'] += true_u_add
                    dl_acc['true_union_total'] += true_u_add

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

                agg['losses'][name] += loss * count
                if with_union:
                    dl_acc['losses'][name] += loss * count

    if agg is None:
        agg = _make_accumulators(models, ks, num_layers, device, with_union=with_union)
        if with_union:
            for dl in draft_lens:
                per_len_acc[dl] = _make_accumulators(models, ks, num_layers, device, with_union=True)

    results = _format_metrics(agg, models, ks, num_layers, top_k)
    if with_union:
        per_len_formatted = {
            str(dl): _format_metrics(per_len_acc[dl], models, ks, num_layers, top_k)
            for dl in draft_lens
        }
        for name in models:
            results[name]['by_draft_len'] = {dl_str: per_len_formatted[dl_str][name] for dl_str in per_len_formatted}
    return results
