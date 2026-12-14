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


TEACHER_TERMS = ('kl', 'topk_kl', 'top_cosine')


def requires_teacher(config):
    terms = loss_terms(config)
    for name in TEACHER_TERMS:
        term = terms.get(name)
        if term is not None and float(term.get('weight', 1.0)) != 0:
            return True
    return False


def hard_weighted_bce(logits, labels, k=8, fn_weight=3.0, fp_weight=3.0):
    """Return per-layer BCE with extra weight on missed positives (FN) and wrong Top-K predictions (FP)."""
    k = min(int(k), logits.size(-1))
    predicted_indices = logits.detach().topk(k, dim=-1).indices
    predicted = torch.zeros_like(labels, dtype=torch.bool).scatter_(-1, predicted_indices, True)
    positive = labels.bool()
    weights = torch.ones_like(logits)
    weights = torch.where(positive & ~predicted, float(fn_weight), weights)
    weights = torch.where(predicted & ~positive, float(fp_weight), weights)
    bce = F.binary_cross_entropy_with_logits(logits, labels.to(logits.dtype), reduction='none')
    return (weights * bce).mean(dim=-1)


def boundary_ranking(logits, labels, margin=0.1, pos_count=4, neg_count=4):
    """Return per-layer ranking loss for the lowest-scoring positives vs highest-scoring negatives."""
    pos_count = int(pos_count)
    neg_count = int(neg_count)
    if logits.size(-1) < pos_count + neg_count:
        raise ValueError(f'Boundary ranking requires at least {pos_count + neg_count} experts')
    positive = labels.bool()
    detached = logits.detach()
    low_positive = detached.masked_fill(~positive, float('inf')).topk(pos_count, dim=-1, largest=False).indices
    high_negative = detached.masked_fill(positive, float('-inf')).topk(neg_count, dim=-1).indices
    positive_logits = logits.gather(-1, low_positive).unsqueeze(-1)
    negative_logits = logits.gather(-1, high_negative).unsqueeze(-2)
    return F.softplus(negative_logits - positive_logits + margin).mean(dim=(-1, -2))


top8_boundary_ranking = boundary_ranking


def asymmetric_focal_bce(logits, labels, gamma_pos=0.0, gamma_neg=2.0, clip=0.05,
                         positive_weight=1.0, negative_weight=1.0):
    """Asymmetric focal BCE: never down-weights positives, down-weights easy/shifted negatives."""
    probs = torch.sigmoid(logits.detach())
    pos_focus = (1.0 - probs).clamp(min=0.0) ** float(gamma_pos) if gamma_pos else 1.0
    neg_shifted = (probs - float(clip)).clamp(min=0.0)
    neg_focus = neg_shifted ** float(gamma_neg) if gamma_neg else 1.0
    pos_loss = -float(positive_weight) * labels * pos_focus * F.logsigmoid(logits)
    neg_loss = -float(negative_weight) * (1.0 - labels) * neg_focus * F.logsigmoid(-logits)
    return (pos_loss + neg_loss).mean(dim=-1)


def topk_recall_ranking(logits, labels, targets, k=10, negatives=16, margin=0.5):
    """Rank all true experts above negatives ranked beyond the Top-K false-positive slack."""
    num_pos = targets.size(-1)
    max_neg = logits.size(-1) - num_pos
    allow_fp = max(0, min(int(k) - num_pos, max_neg - 1))
    total_neg = min(allow_fp + int(negatives), max_neg)
    if total_neg <= allow_fp:
        raise ValueError(f'Not enough negatives ({max_neg}) for topk_recall_ranking with k={k}')
    positive_logits = logits.gather(-1, targets)
    top_neg = logits.masked_fill(labels.bool(), float('-inf')).topk(total_neg, dim=-1).values
    cutoff_neg = top_neg[..., allow_fp:]
    return F.softplus(float(margin) + cutoff_neg.unsqueeze(-2) - positive_logits.unsqueeze(-1)).mean(dim=(-1, -2))


def precision_focal_bce(logits, labels, fp_weight=4.0, gamma_fp=2.0, fp_threshold=0.0,
                        positive_weight=1.0, negative_weight=1.0):
    """Calibrated BCE with extra focal penalty on high-confidence false positives."""
    probs = torch.sigmoid(logits.detach())
    fp_excess = (probs - float(fp_threshold)).clamp(min=0.0)
    fp_factor = 1.0 + float(fp_weight) * (fp_excess ** float(gamma_fp))
    pos_loss = -float(positive_weight) * labels * F.logsigmoid(logits)
    neg_loss = -float(negative_weight) * (1.0 - labels) * fp_factor * F.logsigmoid(-logits)
    return (pos_loss + neg_loss).mean(dim=-1)


def topk_kl(logits, teacher, top_m=16, temperature=1.5):
    """Truncated Softmax KL over the teacher's top-M experts plus a single rest bucket."""
    if teacher.shape != logits.shape or temperature <= 0:
        raise ValueError('topk_kl requires matching teacher logits and a positive temperature')
    num_experts = logits.size(-1)
    m = min(int(top_m), num_experts - 1)
    if m < 1:
        raise ValueError(f'topk_kl requires top_m >= 1 and num_experts >= 2, got top_m={top_m}, E={num_experts}')
    t = float(temperature)
    scaled_t = teacher / t
    scaled_s = logits / t
    top_idx = teacher.topk(m, dim=-1).indices

    # Exact teacher top-M + rest probabilities
    p_full = F.softmax(scaled_t, dim=-1)
    p_top = p_full.gather(-1, top_idx)
    p_rest = (1.0 - p_top.sum(dim=-1, keepdim=True)).clamp(min=1e-7)
    p_trunc = torch.cat([p_top, p_rest], dim=-1)

    # Numerically stable student log-probabilities for top-M + rest bucket
    log_z_s = torch.logsumexp(scaled_s, dim=-1, keepdim=True)
    log_q_top = scaled_s.gather(-1, top_idx) - log_z_s
    top_mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, top_idx, True)
    rest_logits = scaled_s.masked_fill(top_mask, float('-inf'))
    log_q_rest = torch.logsumexp(rest_logits, dim=-1, keepdim=True) - log_z_s
    log_q_trunc = torch.cat([log_q_top, log_q_rest], dim=-1)

    kl = (p_trunc * (p_trunc.clamp(min=1e-7).log() - log_q_trunc)).sum(dim=-1)
    return kl.clamp(min=0.0) * (t ** 2)


def weighted_ranking(logits, labels, targets, target_weights=None, negatives=16, margin=0.5,
                     intra_pos_weight=0.5, intra_margin=0.15):
    """Router-weight weighted positive-vs-negative ranking plus intra-Top-K order preservation."""
    num_pos = targets.size(-1)
    max_negatives = logits.size(-1) - num_pos
    neg_count = min(int(negatives), max_negatives)
    if neg_count < 1:
        raise ValueError(f'weighted_ranking requires at least 1 negative, got max_negatives={max_negatives}')
    pos_logits = logits.gather(-1, targets)
    neg_logits = logits.masked_fill(labels.bool(), float('-inf')).topk(neg_count, dim=-1).values
    if target_weights is not None:
        w = target_weights.detach().float().clamp(min=0.0)
        w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    else:
        w = torch.full_like(pos_logits, 1.0 / num_pos)

    # Part 1: weighted positive vs hard negative margin loss
    pair_pn = F.softplus(float(margin) + neg_logits.unsqueeze(-2) - pos_logits.unsqueeze(-1)).mean(dim=-1)
    loss = (pair_pn * w).sum(dim=-1)

    # Part 2: intra-Top-K ranking so higher-weight true experts score above lower-weight ones
    if float(intra_pos_weight) > 0 and target_weights is not None and num_pos > 1:
        diff_w = (w.unsqueeze(-1) - w.unsqueeze(-2)).clamp(min=0.0)
        pair_pp = F.softplus(float(intra_margin) + pos_logits.unsqueeze(-2) - pos_logits.unsqueeze(-1))
        denom = diff_w.sum(dim=(-1, -2)).clamp(min=1e-6)
        intra_loss = (pair_pp * diff_w).sum(dim=(-1, -2)) / denom
        loss = loss + float(intra_pos_weight) * intra_loss
    return loss


def top_cosine(logits, teacher, top_m=16, center=True):
    """Cosine / Pearson correlation loss on the teacher's top-M experts."""
    if teacher.shape != logits.shape:
        raise ValueError('top_cosine requires matching teacher logits')
    m = min(int(top_m), logits.size(-1))
    top_idx = teacher.topk(m, dim=-1).indices
    z_s = logits.gather(-1, top_idx)
    z_t = teacher.gather(-1, top_idx)
    if center:
        z_s = z_s - z_s.mean(dim=-1, keepdim=True)
        z_t = z_t - z_t.mean(dim=-1, keepdim=True)
    return 1.0 - F.cosine_similarity(z_s, z_t, dim=-1, eps=1e-6)


def burst_focal_bce(logits, labels, mask=None, burst_pos_weight=3.0, burst_fp_weight=5.0,
                    fp_weight=3.0, gamma_fp=2.0, positive_weight=1.0, negative_weight=1.0):
    """Sequence-local dynamic novelty/burst-weighted focal BCE (no static global frequencies).

    Within each batch sequence/window, experts not yet seen in earlier positions of the same
    sequence/window are treated as local burst/novel experts and given higher positive and
    false-positive weights so the predictor focuses on context-driven cold experts.
    """
    probs = torch.sigmoid(logits.detach())
    active_labels = labels
    if mask is not None and mask.ndim == 2:
        active_labels = labels * mask.unsqueeze(-1).unsqueeze(-1).to(labels.dtype)
    # Causal sequence-local history along dim=1 (within sequence or K-token window)
    seen_before = (active_labels.cumsum(dim=1) - active_labels) > 0
    is_burst = ~seen_before

    pos_w = torch.where(is_burst, float(positive_weight) * float(burst_pos_weight), float(positive_weight))
    fp_base = torch.where(is_burst, float(burst_fp_weight), float(fp_weight))
    neg_w = float(negative_weight) * (1.0 + fp_base * (probs ** float(gamma_fp)))

    pos_loss = -pos_w * labels * F.logsigmoid(logits)
    neg_loss = -neg_w * (1.0 - labels) * F.logsigmoid(-logits)
    return (pos_loss + neg_loss).mean(dim=-1)


def window_union_bce(logits, labels, mask=None, fp_weight=4.0, gamma_fp=2.0,
                     positive_weight=1.0, negative_weight=1.0):
    """Window-level union precision-focal BCE across the K slots of each verification window."""
    if logits.ndim != 4:
        return precision_focal_bce(
            logits, labels, fp_weight=fp_weight, gamma_fp=gamma_fp,
            positive_weight=positive_weight, negative_weight=negative_weight,
        )
    if mask is not None:
        m = mask.unsqueeze(-1).unsqueeze(-1)
        win_logits = logits.masked_fill(~m, -1e4).amax(dim=1)
        win_labels = (labels * m.to(labels.dtype)).amax(dim=1)
    else:
        win_logits = logits.amax(dim=1)
        win_labels = labels.amax(dim=1)
    per_win_layer = precision_focal_bce(
        win_logits, win_labels, fp_weight=fp_weight, gamma_fp=gamma_fp,
        positive_weight=positive_weight, negative_weight=negative_weight,
    )  # [W, L]
    return per_win_layer.unsqueeze(1).expand(-1, logits.size(1), -1)


def compute_loss(logits, batch, config):
    logits = logits.float()
    terms = loss_terms(config)
    targets = batch.get('target_ids')
    labels = batch.get('labels')
    if labels is None:
        labels = torch.zeros_like(logits).scatter_(-1, targets, 1.0)
    else:
        labels = labels.to(logits.dtype)
        if targets is None and ('ranking' in terms or 'ce' in terms or 'topk_recall_ranking' in terms or 'weighted_ranking' in terms):
            inferred_k = max(1, min(logits.size(-1), int(round(labels.sum(dim=-1).float().mean().item())) or 8))
            targets = labels.topk(inferred_k, dim=-1).indices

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
            default_k = targets.size(-1) if targets is not None else 8
            value = hard_weighted_bce(
                logits,
                labels,
                k=int(options.get('k', default_k)),
                fn_weight=float(options.get('fn_weight', 3.0)),
                fp_weight=float(options.get('fp_weight', 3.0)),
            )
        elif name == 'boundary_ranking':
            value = boundary_ranking(
                logits,
                labels,
                margin=float(options.get('margin', 0.1)),
                pos_count=int(options.get('pos_count', 4)),
                neg_count=int(options.get('neg_count', 4)),
            )
        elif name == 'asymmetric_focal':
            value = asymmetric_focal_bce(
                logits,
                labels,
                gamma_pos=float(options.get('gamma_pos', 0.0)),
                gamma_neg=float(options.get('gamma_neg', 2.0)),
                clip=float(options.get('clip', 0.05)),
                positive_weight=float(options.get('positive_weight', 1.0)),
                negative_weight=float(options.get('negative_weight', 1.0)),
            )
        elif name == 'topk_recall_ranking':
            value = topk_recall_ranking(
                logits,
                labels,
                targets,
                k=int(options.get('k', 10)),
                negatives=int(options.get('negatives', 16)),
                margin=float(options.get('margin', 0.5)),
            )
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
        elif name == 'precision_focal_bce':
            value = precision_focal_bce(
                logits,
                labels,
                fp_weight=float(options.get('fp_weight', 4.0)),
                gamma_fp=float(options.get('gamma_fp', 2.0)),
                fp_threshold=float(options.get('fp_threshold', 0.0)),
                positive_weight=float(options.get('positive_weight', 1.0)),
                negative_weight=float(options.get('negative_weight', 1.0)),
            )
        elif name == 'topk_kl':
            teacher = batch['teacher_logits'].detach().float()
            value = topk_kl(
                logits,
                teacher,
                top_m=int(options.get('top_m', 16)),
                temperature=float(options.get('temperature', 1.5)),
            )
        elif name == 'weighted_ranking':
            value = weighted_ranking(
                logits,
                labels,
                targets,
                target_weights=batch.get('target_weights'),
                negatives=int(options.get('negatives', 16)),
                margin=float(options.get('margin', 0.5)),
                intra_pos_weight=float(options.get('intra_pos_weight', 0.5)),
                intra_margin=float(options.get('intra_margin', 0.15)),
            )
        elif name == 'top_cosine':
            teacher = batch['teacher_logits'].detach().float()
            value = top_cosine(
                logits,
                teacher,
                top_m=int(options.get('top_m', 16)),
                center=bool(options.get('center', True)),
            )
        elif name == 'burst_focal_bce':
            value = burst_focal_bce(
                logits,
                labels,
                mask=batch.get('mask'),
                burst_pos_weight=float(options.get('burst_pos_weight', 3.0)),
                burst_fp_weight=float(options.get('burst_fp_weight', 5.0)),
                fp_weight=float(options.get('fp_weight', 3.0)),
                gamma_fp=float(options.get('gamma_fp', 2.0)),
                positive_weight=float(options.get('positive_weight', 1.0)),
                negative_weight=float(options.get('negative_weight', 1.0)),
            )
        elif name == 'window_union_bce':
            value = window_union_bce(
                logits,
                labels,
                mask=batch.get('mask'),
                fp_weight=float(options.get('fp_weight', 4.0)),
                gamma_fp=float(options.get('gamma_fp', 2.0)),
                positive_weight=float(options.get('positive_weight', 1.0)),
                negative_weight=float(options.get('negative_weight', 1.0)),
            )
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
