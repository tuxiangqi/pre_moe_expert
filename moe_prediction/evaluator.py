import torch
from .loss import compute_loss


@torch.no_grad()
def evaluate(model, loader, device, loss_config, amp):
    model.eval()
    counts = {'all': torch.zeros(8, dtype=torch.float64, device=device),
              'decode': torch.zeros(8, dtype=torch.float64, device=device)}
    tokens = {'all': 0, 'decode': 0}
    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    for batch in loader:
        mask = batch['mask']
        count_all = int(mask.sum())
        count_decode = int((mask & (batch['phase'] == 1)).sum())
        batch = {k:v.to(device, non_blocking=True) for k,v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(batch)
            loss = compute_loss(logits, batch, loss_config)
        hits = (logits.topk(8, dim=-1).indices.unsqueeze(-1) == batch['target_ids'].unsqueeze(-2)).any(-1).sum(-1)
        for name, valid in [('all', batch['mask']), ('decode', batch['mask'] & (batch['phase'] == 1))]:
            counts[name] += (hits * valid.unsqueeze(-1)).sum(dim=(0,1))
        tokens['all'] += count_all
        tokens['decode'] += count_decode
        total_loss += loss.detach() * count_all
    result = {'loss': (total_loss/tokens['all']).item() if tokens['all'] else None}
    for name in counts:
        per_layer = (counts[name] / (8*tokens[name])).cpu().tolist() if tokens[name] else None
        result[name] = {'tokens': tokens[name], 'per_layer_recall_at_8': per_layer,
                        'recall_at_8': sum(per_layer)/8 if per_layer is not None else None}
    return result
