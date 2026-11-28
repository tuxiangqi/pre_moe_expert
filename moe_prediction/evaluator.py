"""Loss and Recall@8 for all tokens and for the decode subset."""
import torch

from .loss import compute_loss


def recall_at_8_hits(logits, target_ids):
    selected = logits.topk(8, dim=-1).indices
    return (selected.unsqueeze(-1) == target_ids.unsqueeze(-2)).any(-1).sum(-1)


def to_device(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def evaluate(model, loader, device, loss_config, amp):
    return evaluate_many({'model': (model, loss_config)}, loader, device, amp)['model']


@torch.no_grad()
def evaluate_many(models, loader, device, amp, features=None):
    for model, _ in models.values():
        model.eval()
    counts = None
    num_layers = 8
    losses = {name: torch.zeros((), dtype=torch.float64, device=device) for name in models}
    tokens = [0, 0]
    for batch in loader:
        if counts is None:
            num_layers = batch['target_ids'].shape[-2]
            counts = {name: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for name in models}
        valid = batch['mask']
        decode = valid & (batch['phase'] == 1)
        count = int(valid.sum())
        tokens[0] += count
        tokens[1] += int(decode.sum())
        masks = torch.stack((valid, decode)).to(device, non_blocking=True).unsqueeze(-1)
        batch = to_device(batch, device)
        if features is not None:
            batch = features(batch)
        for name, (model, loss_config) in models.items():
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(batch)
                loss = compute_loss(logits, batch, loss_config)
            hits = recall_at_8_hits(logits, batch['target_ids'])
            counts[name] += (hits.unsqueeze(0) * masks).sum(dim=(1, 2))
            losses[name] += loss * count
    if counts is None:
        counts = {name: torch.zeros((2, num_layers), dtype=torch.int64, device=device) for name in models}
    results = {}
    for name in models:
        result = {'loss': (losses[name] / tokens[0]).item() if tokens[0] else None}
        for subset, hits, count in zip(('all', 'decode'), counts[name], tokens):
            layers = (hits.double() / (8 * count)).tolist() if count else None
            result[subset] = {
                'tokens': count,
                'recall_at_8': sum(layers) / num_layers if layers is not None else None,
                'per_layer_recall_at_8': layers,
            }
        results[name] = result
    return results
