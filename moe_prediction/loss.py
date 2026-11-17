import torch
import torch.nn.functional as F


def compute_loss(logits, batch, config):
    if config['type'] != 'bce': raise ValueError('Unsupported loss type')
    labels = torch.zeros_like(logits, dtype=torch.float32).scatter_(-1, batch['target_ids'], 1.0)
    weight = torch.as_tensor(config.get('positive_weight', 1.0), device=logits.device)
    loss = F.binary_cross_entropy_with_logits(logits.float(), labels, pos_weight=weight, reduction='none').mean(dim=(-1,-2))
    return (loss * batch['mask']).sum() / batch['mask'].sum().clamp_min(1) * config.get('weight', 1.0)
