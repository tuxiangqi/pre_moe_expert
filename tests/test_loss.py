import unittest

import torch
from torch.nn import functional as F

from moe_prediction.loss import compute_loss, hard_weighted_bce, requires_teacher, top8_boundary_ranking


class ExpertLossTest(unittest.TestCase):
    def test_hard_bce_weights_and_gradients(self):
        logits = torch.linspace(-3, 3, 12, requires_grad=True)
        labels = torch.tensor([1.0] * 8 + [0.0] * 4)
        weights = torch.tensor([3.0] * 4 + [1.0] * 4 + [3.0] * 4)

        loss = hard_weighted_bce(logits, labels)
        expected = (weights * F.binary_cross_entropy_with_logits(logits, labels, reduction='none')).mean()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        torch.testing.assert_close(logits.grad, weights * (logits.detach().sigmoid() - labels) / 12)
        matching_labels = torch.tensor([0.0] * 4 + [1.0] * 8)
        matching = hard_weighted_bce(logits, matching_labels)
        torch.testing.assert_close(matching, F.binary_cross_entropy_with_logits(logits, matching_labels))

    def test_boundary_selects_four_on_each_side(self):
        logits = torch.linspace(-4, 4, 16, requires_grad=True)
        labels = torch.tensor([1.0] * 8 + [0.0] * 8)
        loss = top8_boundary_ranking(logits, labels, margin=0.35)
        reference = F.softplus(logits[12:16].unsqueeze(0) - logits[:4].unsqueeze(1) + 0.35).mean()
        torch.testing.assert_close(loss, reference)
        loss_grad = torch.autograd.grad(loss, logits)[0]
        reference_grad = torch.autograd.grad(reference, logits)[0]
        torch.testing.assert_close(loss_grad, reference_grad)
        torch.testing.assert_close(loss_grad[4:12], torch.zeros(8))

    def test_composition_weights_layers_and_masks_padding(self):
        logits = torch.linspace(-3, 3, 64).reshape(2, 2, 16).requires_grad_()
        targets = torch.tensor([
            [list(range(8)), list(range(8, 16))],
            [[0] * 8, [0] * 8],
        ])
        labels = torch.zeros_like(logits).scatter_(-1, targets, 1.0)
        mask = torch.tensor([True, False])
        config = {'terms': {'hard_weighted_bce': {'weight': 0.7},
                            'boundary_ranking': {'weight': 0.2}}}
        loss = compute_loss(logits, {'target_ids': targets, 'mask': mask}, config)
        expected = (0.7 * hard_weighted_bce(logits[0], labels[0])
                    + 0.2 * top8_boundary_ranking(logits[0], labels[0])).mean()
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(loss, compute_loss(logits, {'labels': labels, 'mask': mask}, config))
        single_layer = compute_loss(logits[:, 0], {'labels': labels[:, 0], 'mask': mask}, config)
        torch.testing.assert_close(single_layer, 0.7 * hard_weighted_bce(logits[0, 0], labels[0, 0])
                                   + 0.2 * top8_boundary_ranking(logits[0, 0], labels[0, 0]))
        loss.backward()
        torch.testing.assert_close(logits.grad[1], torch.zeros_like(logits[1]))

    def test_legacy_bce_ranking_matches_explicit_terms(self):
        logits = torch.linspace(-2, 2, 32).reshape(1, 2, 16)
        targets = torch.tensor([[list(range(8)), list(range(8, 16))]])
        batch = {'target_ids': targets, 'mask': torch.tensor([True])}
        legacy = {'type': 'bce_ranking', 'bce_weight': 0.4, 'positive_weight': 2.0,
                  'ranking_weight': 0.3, 'ranking_negatives': 4, 'ranking_margin': 0.8, 'weight': 0.5}
        composed = {'terms': {'bce': {'weight': 0.4, 'positive_weight': 2.0},
                              'ranking': {'weight': 0.3, 'negatives': 4, 'margin': 0.8}}, 'weight': 0.5}
        torch.testing.assert_close(compute_loss(logits, batch, legacy), compute_loss(logits, batch, composed))
        self.assertTrue(requires_teacher({'terms': {'kl': {'weight': 0.5}}}))
        self.assertFalse(requires_teacher({'terms': {'kl': {'weight': 0.0}}}))

    def test_asymmetric_hard_bce_for_recall_k(self):
        logits = torch.linspace(-3, 3, 16, requires_grad=True)
        labels = torch.tensor([1.0] * 4 + [0.0] * 12)
        # Top-6 predicted are indices 10..15 (all negatives), so all 4 positives are FN, 6 negatives are FP.
        loss = hard_weighted_bce(logits, labels, k=6, fn_weight=4.0, fp_weight=1.5)
        weights = torch.tensor([4.0] * 4 + [1.0] * 6 + [1.5] * 6)
        expected = (weights * F.binary_cross_entropy_with_logits(logits, labels, reduction='none')).mean()
        torch.testing.assert_close(loss, expected)

    def test_asymmetric_focal_and_topk_recall_ranking(self):
        logits = torch.linspace(-3, 3, 16, requires_grad=True)
        targets = torch.arange(4)
        batch = {'target_ids': targets, 'mask': torch.tensor(True)}
        cfg = {
            'terms': {
                'asymmetric_focal': {'weight': 1.0, 'gamma_pos': 0.0, 'gamma_neg': 2.0, 'clip': 0.05},
                'topk_recall_ranking': {'weight': 0.5, 'k': 6, 'negatives': 4, 'margin': 0.5},
            }
        }
        loss = compute_loss(logits, batch, cfg)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        # Top-2 negatives (indices 14, 15) are slack for k=6 with 4 positives, so ranking skips them
        # and only penalizes negatives at ranks 2..5 (indices 10..13) against positives (indices 0..3).
        self.assertTrue(torch.all(logits.grad[:4] < 0))
