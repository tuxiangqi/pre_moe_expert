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


def evaluate(model, loader, device, loss_config, amp, eval_ks=(8,), amp_dtype=torch.bfloat16):
    return evaluate_many({'model': (model, loss_config)}, loader, device, amp, eval_ks=eval_ks, amp_dtype=amp_dtype)['model']


@torch.no_grad()
def evaluate_many(models, loader, device, amp, features=None, eval_ks=(8,), amp_dtype=torch.bfloat16):
    for model, _ in models.values():
        model.eval()
    ks = sorted({int(k) for k in eval_ks})
    if not ks or ks[0] < 1:
        raise ValueError(f'eval_ks must contain positive integers, got {eval_ks}')
    max_k = max(ks)
    counts = None
    all_hit_counts = None
    num_layers = 8
    top_k = 8
    losses = {name: torch.zeros((), dtype=torch.float64, device=device) for name in models}
    tokens = [0, 0]
    for batch in loader:
        if counts is None:
            num_layers = batch['target_ids'].shape[-2]
            top_k = batch['target_ids'].shape[-1]
            counts = {
                name: {k: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for k in ks}
                for name in models
            }
            all_hit_counts = {
                name: {k: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for k in ks}
                for name in models
            }
        valid = batch['mask']
        decode = valid & (batch['phase'] == 1)
        count = int(valid.sum())
        tokens[0] += count
        tokens[1] += int(decode.sum())
        masks = torch.stack((valid, decode)).to(device, non_blocking=True).unsqueeze(-1)
        batch = to_device(batch, device)
        if features is not None:
            batch = features(batch)
        target_ids = batch['target_ids']
        for name, (model, loss_config) in models.items():
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                logits = model(batch)
                loss = compute_loss(logits, batch, loss_config)
            top_idx = logits.topk(min(max_k, logits.size(-1)), dim=-1).indices
            match = top_idx.unsqueeze(-1) == target_ids.unsqueeze(-2)
            for k in ks:
                hit_each = match[..., :min(k, top_idx.size(-1)), :].any(dim=-2)
                hits = hit_each.sum(dim=-1)
                all_hit = hit_each.all(dim=-1).to(torch.int64)
                counts[name][k] += (hits.unsqueeze(0) * masks).sum(dim=(1, 2))
                all_hit_counts[name][k] += (all_hit.unsqueeze(0) * masks).sum(dim=(1, 2))
            losses[name] += loss * count
    if counts is None:
        counts = {
            name: {k: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for k in ks}
            for name in models
        }
        all_hit_counts = {
            name: {k: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for k in ks}
            for name in models
        }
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
            result[subset] = sub
        results[name] = result
    return results
