import torch
from .loss import compute_loss


@torch.no_grad()
def evaluate(model, loader, device, loss_config, amp):
    return evaluate_many({'model': (model, loss_config)}, loader, device, amp)['model']


@torch.no_grad()
def evaluate_many(models, loader, device, amp):
    """Evaluate independent models while fetching/transferring each batch once."""
    for model, _ in models.values(): model.eval()
    accumulators = {}
    for name in models:
        accumulators[name] = {'counts': {key: torch.zeros(3, 8, dtype=torch.float64, device=device) for key in ('all', 'decode')},
                              'total_loss': torch.zeros((), dtype=torch.float64, device=device)}
    tokens = {'all': 0, 'decode': 0}
    for batch in loader:
        mask = batch['mask']
        count_all = int(mask.sum())
        count_decode = int((mask & (batch['phase'] == 1)).sum())
        batch = {k:v.to(device, non_blocking=True) for k,v in batch.items()}
        for model_name, (model, loss_config) in models.items():
            state = accumulators[model_name]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(batch)
                loss = compute_loss(logits, batch, loss_config)
            predicted = logits.topk(16, dim=-1).indices
            hits = torch.stack([(predicted[..., :k].unsqueeze(-1) == batch['target_ids'].unsqueeze(-2)).any(-1).sum(-1) for k in (8,12,16)])
            for name, valid in [('all', batch['mask']), ('decode', batch['mask'] & (batch['phase'] == 1))]:
                state['counts'][name] += (hits * valid.unsqueeze(0).unsqueeze(-1)).sum(dim=(1,2))
            state['total_loss'] += loss.detach() * count_all
        tokens['all'] += count_all
        tokens['decode'] += count_decode
    results = {}
    for model_name, state in accumulators.items():
        result = {'loss': (state['total_loss']/tokens['all']).item() if tokens['all'] else None}
        for name, counts in state['counts'].items():
            result[name] = {'tokens': tokens[name]}
            values = (counts / (8*tokens[name])).cpu().tolist() if tokens[name] else [None]*3
            for k, per_layer in zip((8,12,16),values):
                result[name][f'per_layer_recall_at_{k}'] = per_layer
                result[name][f'recall_at_{k}'] = sum(per_layer)/8 if per_layer is not None else None
        results[model_name] = result
    return results
