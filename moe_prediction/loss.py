"""Expert losses reduced over the layers and valid tokens of a batch."""
import torch
import torch.nn.functional as F


LEGACY_TERMS = {
    'bce': ('bce',),
    'weighted_bce': ('bce',),
    'bce_ranking': ('bce', 'ranking'),
    'bce_ranking_ce': ('bce', 'ranking', 'ce'),
    'bce_kl': ('bce', 'kl'),
    'ranking_kl': ('ranking', 'kl'),
    'bce_ranking_kl': ('bce', 'ranking', 'kl'),
    'hard_weighted_bce': ('hard_weighted_bce',),
    'boundary_ranking': ('boundary_ranking',),
}


def loss_terms(config):
    if 'terms' in config:
        return config['terms']
    kind = config['type']
    if kind not in LEGACY_TERMS:
        raise ValueError(f'Unsupported loss type: {kind}')
    terms = {
        name: {'weight': config.get(f'{name}_weight', 0.1 if name == 'ce' else 1.0)}
        for name in LEGACY_TERMS[kind]
    }
    if 'bce' in terms:
        terms['bce'].update(positive_weight=config.get('positive_weight', 1.0),
                            negative_weight=config.get('negative_weight', 1.0))
    if 'ranking' in terms:
        terms['ranking'].update(negatives=config.get('ranking_negatives', 16),
                                margin=config.get('ranking_margin', 1.0))
    if 'boundary_ranking' in terms:
        terms['boundary_ranking']['margin'] = config.get('margin', 0.1)
    if 'kl' in terms:
        terms['kl']['temperature'] = config.get('temperature', 1.0)
    return terms


def requires_teacher(config):
    kl = loss_terms(config).get('kl')
    return kl is not None and float(kl.get('weight', 1.0)) != 0


def hard_weighted_bce(logits, labels):
    """Return per-layer BCE with weight 3 on the Top-8 symmetric difference."""
    predicted_indices = logits.detach().topk(8, dim=-1).indices
    predicted = torch.zeros_like(labels, dtype=torch.bool).scatter_(-1, predicted_indices, True)
    weights = torch.where(predicted ^ labels.bool(), 3.0, 1.0)
    bce = F.binary_cross_entropy_with_logits(logits, labels.to(logits.dtype), reduction='none')
    return (weights * bce).mean(dim=-1)


def top8_boundary_ranking(logits, labels, margin=0.1):
    """Return per-layer ranking loss for the 4-by-4 pairs at the Top-8 boundary."""
    if logits.size(-1) < 12:
        raise ValueError('Boundary ranking requires at least eight positives and four negatives')
    positive = labels.bool()
    detached = logits.detach()
    low_positive = detached.masked_fill(~positive, float('inf')).topk(4, dim=-1, largest=False).indices
    high_negative = detached.masked_fill(positive, float('-inf')).topk(4, dim=-1).indices
    positive_logits = logits.gather(-1, low_positive).unsqueeze(-1)
    negative_logits = logits.gather(-1, high_negative).unsqueeze(-2)
    return F.softplus(negative_logits - positive_logits + margin).mean(dim=(-1, -2))


def compute_loss(logits, batch, config):
    logits = logits.float()
    terms = loss_terms(config)
    targets = batch.get('target_ids')
    labels = batch.get('labels')
    if labels is None:
        labels = torch.zeros_like(logits).scatter_(-1, targets, 1.0)
    else:
        labels = labels.to(logits.dtype)
        if targets is None and ('ranking' in terms or 'ce' in terms):
            targets = labels.topk(8, dim=-1).indices

    per_layer = logits[..., 0] * 0.0
    for name, options in terms.items():
        weight = float(options.get('weight', 1.0))
        if weight == 0:
            continue
        if name == 'bce':
            positive = float(options.get('positive_weight', 1.0))
            negative = float(options.get('negative_weight', 1.0))
            if positive <= 0 or negative <= 0:
                raise ValueError('BCE weights must be positive')
            value = -(positive * labels * F.logsigmoid(logits)
                      + negative * (1 - labels) * F.logsigmoid(-logits)).mean(dim=-1)
        elif name == 'ranking':
            negatives = int(options.get('negatives', 16))
            max_negatives = logits.size(-1) - targets.size(-1)
            if not 1 <= negatives <= max_negatives:
                raise ValueError(f'Ranking negatives must be in [1,{max_negatives}]')
            positive_logits = logits.gather(-1, targets)
            negative_logits = logits.masked_fill(labels.bool(), float('-inf')).topk(negatives, dim=-1).values
            margin = float(options.get('margin', 1.0))
            value = F.softplus(margin + negative_logits.unsqueeze(-2) - positive_logits.unsqueeze(-1)).mean(dim=(-1, -2))
        elif name == 'hard_weighted_bce':
            value = hard_weighted_bce(logits, labels)
        elif name == 'boundary_ranking':
            value = top8_boundary_ranking(logits, labels, margin=float(options.get('margin', 0.1)))
        elif name == 'ce':
            value = -F.log_softmax(logits, dim=-1).gather(-1, targets).mean(dim=-1)
        elif name == 'kl':
            teacher = batch['teacher_logits'].detach().float()
            temperature = float(options.get('temperature', 1.0))
            if teacher.shape != logits.shape or temperature <= 0:
                raise ValueError('KL requires matching teacher logits and a positive temperature')
            value = F.kl_div(
                F.log_softmax(logits / temperature, dim=-1),
                F.softmax(teacher / temperature, dim=-1),
                reduction='none',
            ).sum(-1) * temperature ** 2
        else:
            raise ValueError(f'Unsupported loss term: {name}')
        per_layer = per_layer + weight * value

    mask = batch['mask']
    per_token = per_layer if per_layer.shape == mask.shape else per_layer.mean(dim=-1)
    decode_weight = float(config.get('decode_weight', 1.0))
    if decode_weight != 1.0 and 'phase' in batch:
        token_weights = torch.where(batch['phase'] == 1, decode_weight, 1.0).to(per_token.dtype) * mask
    else:
        token_weights = mask.to(per_token.dtype)
    return (per_token * token_weights).sum() / token_weights.sum().clamp_min(1.0) * float(config.get('weight', 1.0))
