"""Masked token-level supervision, averaged over eight target layers."""
import torch
import torch.nn.functional as F


def requires_teacher(config):
    return config['type'] in ('bce_kl','ranking_kl')


def compute_loss(logits, batch, config):
    kind = config['type']
    if kind not in ('bce','weighted_bce','bce_ranking','bce_kl','ranking_kl'):
        raise ValueError(f'Unsupported loss type: {kind}')
    x = logits.float()
    labels = torch.zeros_like(x).scatter_(-1,batch['target_ids'],1.)
    per_token = x.sum(dim=(-1,-2))*0.
    if kind != 'ranking_kl':
        positive = float(config.get('positive_weight',1.0))
        negative = float(config.get('negative_weight',1.0))
        if positive<=0 or negative<=0: raise ValueError('BCE weights must be positive')
        # Positive and negative contributions have independent multipliers.
        bce = -(positive*labels*F.logsigmoid(x)+negative*(1-labels)*F.logsigmoid(-x)).mean(dim=(-1,-2))
        per_token = per_token+float(config.get('bce_weight',1.0))*bce
    if kind in ('bce_ranking','ranking_kl'):
        negatives = int(config.get('ranking_negatives',16))
        if not 1<=negatives<=248: raise ValueError('ranking_negatives must be in [1,248]')
        pos = x.gather(-1,batch['target_ids'])
        neg = x.masked_fill(labels.bool(),float('-inf')).topk(negatives,dim=-1).values
        ranking = F.softplus(float(config.get('ranking_margin',1.0))+neg.unsqueeze(-2)-pos.unsqueeze(-1)).mean(dim=(-1,-2,-3))
        per_token = per_token+float(config.get('ranking_weight',1.0))*ranking
    if requires_teacher(config):
        if 'teacher_logits' not in batch: raise ValueError('KL loss requires teacher_logits from Dataset')
        teacher=batch['teacher_logits'].detach().float()
        if teacher.shape!=x.shape: raise ValueError('teacher_logits shape must match predictions')
        temperature=float(config.get('temperature',1.0))
        if temperature<=0: raise ValueError('temperature must be positive')
        kl=F.kl_div(F.log_softmax(x/temperature,dim=-1),F.softmax(teacher/temperature,dim=-1),reduction='none').sum(-1).mean(-1)*temperature**2
        per_token=per_token+float(config.get('kl_weight',1.0))*kl
    mask=batch['mask']
    return (per_token*mask).sum()/mask.sum().clamp_min(1)*float(config.get('weight',1.0))
