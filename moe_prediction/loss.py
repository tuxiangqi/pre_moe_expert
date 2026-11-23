"""Masked token-level supervision, averaged over eight target layers."""
import torch
import torch.nn.functional as F


def requires_teacher(config):
    return config['type'] in ('bce_kl', 'ranking_kl', 'bce_ranking_kl')


def compute_loss(logits, batch, config):
    kind = config['type']
    if kind not in ('bce', 'weighted_bce', 'bce_ranking', 'bce_ranking_ce', 'bce_kl', 'ranking_kl', 'bce_ranking_kl'):
        raise ValueError(f'Unsupported loss type: {kind}')
    logits = logits.float()
    targets = batch['target_ids']
    labels = torch.zeros_like(logits).scatter_(-1, targets, 1.0)
    per_token = torch.zeros_like(batch['mask'], dtype=logits.dtype)

    if kind != 'ranking_kl':
        positive = float(config.get('positive_weight', 1.0))
        negative = float(config.get('negative_weight', 1.0))
        if positive <= 0 or negative <= 0:
            raise ValueError('BCE weights must be positive')
        bce = -(positive * labels * F.logsigmoid(logits)
                + negative * (1 - labels) * F.logsigmoid(-logits)).mean(dim=(-1, -2))
        per_token = per_token + float(config.get('bce_weight', 1.0)) * bce

    if kind in ('bce_ranking', 'bce_ranking_ce', 'ranking_kl', 'bce_ranking_kl'):
        negatives = int(config.get('ranking_negatives', 16))
        if not 1 <= negatives <= 248:
            raise ValueError('ranking_negatives must be in [1,248]')
        positive_logits = logits.gather(-1, targets)
        negative_logits = logits.masked_fill(labels.bool(), float('-inf')).topk(negatives, dim=-1).values
        margin = float(config.get('ranking_margin', 1.0))
        ranking = F.softplus(margin + negative_logits.unsqueeze(-2) - positive_logits.unsqueeze(-1))
        per_token = per_token + float(config.get('ranking_weight', 1.0)) * ranking.mean(dim=(-1, -2, -3))

    if kind == 'bce_ranking_ce':
        # Each selected expert receives an equal share of the target mass.
        cross_entropy = -F.log_softmax(logits, dim=-1).gather(-1, targets).mean(dim=(-1, -2))
        per_token = per_token + float(config.get('ce_weight', 0.1)) * cross_entropy

    if requires_teacher(config):
        teacher = batch['teacher_logits'].detach().float()
        temperature = float(config.get('temperature', 1.0))
        if teacher.shape != logits.shape or temperature <= 0:
            raise ValueError('KL requires matching teacher logits and a positive temperature')
        kl = F.kl_div(
            F.log_softmax(logits / temperature, dim=-1),
            F.softmax(teacher / temperature, dim=-1),
            reduction='none',
        ).sum(-1).mean(-1) * temperature ** 2
        per_token = per_token + float(config.get('kl_weight', 1.0)) * kl

    mask = batch['mask']
    return (per_token * mask).sum() / mask.sum().clamp_min(1) * float(config.get('weight', 1.0))
