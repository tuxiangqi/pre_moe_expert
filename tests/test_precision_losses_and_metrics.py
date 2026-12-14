"""Unit tests for precision/ranking/Top-M KL losses, NDCG/threshold metrics, and graceful stop."""
import signal
import tempfile
import unittest
from pathlib import Path

import torch

from moe_prediction.evaluator import evaluate_many
from moe_prediction.loss import (
    burst_focal_bce,
    compute_loss,
    precision_focal_bce,
    requires_teacher,
    top_cosine,
    topk_kl,
    weighted_ranking,
    window_union_bce,
)
from moe_prediction.trainer import GracefulStop, _shutdown_loaders


class PrecisionLossAndMetricsTest(unittest.TestCase):
    def _dummy_batch(self, batch_size=2, seq_len=3, num_layers=4, num_experts=32, top_k=8):
        torch.manual_seed(42)
        teacher = torch.randn(batch_size, seq_len, num_layers, num_experts)
        top_vals, target_ids = teacher.topk(top_k, dim=-1)
        target_weights = torch.softmax(top_vals, dim=-1)
        return {
            'target_ids': target_ids,
            'target_weights': target_weights,
            'teacher_logits': teacher,
            'mask': torch.ones(batch_size, seq_len, dtype=torch.bool),
            'phase': torch.tensor([[0, 1, 1], [1, 1, 1]], dtype=torch.long),
        }

    def test_requires_teacher_detects_new_terms(self):
        self.assertTrue(requires_teacher({'terms': {'topk_kl': {'weight': 0.4}}}))
        self.assertTrue(requires_teacher({'terms': {'top_cosine': {'weight': 0.2}}}))
        self.assertFalse(requires_teacher({'terms': {'topk_kl': {'weight': 0.0}}}))
        self.assertFalse(requires_teacher({'terms': {'precision_focal_bce': {'weight': 1.0}}}))

    def test_precision_focal_bce_penalizes_confident_false_positives(self):
        labels = torch.zeros(1, 1, 1, 8)
        labels[0, 0, 0, :2] = 1.0
        # Case A: confident false positive on index 2 (logit = +4.0)
        logits_fp = torch.full((1, 1, 1, 8), -4.0)
        logits_fp[0, 0, 0, :2] = 4.0
        logits_fp[0, 0, 0, 2] = 4.0
        # Case B: clean predictions
        logits_clean = torch.full((1, 1, 1, 8), -4.0)
        logits_clean[0, 0, 0, :2] = 4.0
        loss_fp = precision_focal_bce(logits_fp, labels, fp_weight=6.0, gamma_fp=2.0)
        loss_clean = precision_focal_bce(logits_clean, labels, fp_weight=6.0, gamma_fp=2.0)
        self.assertGreater(loss_fp.item(), loss_clean.item() * 10.0)

    def test_topk_kl_zero_when_matching_teacher_and_differentiable(self):
        batch = self._dummy_batch()
        teacher = batch['teacher_logits']
        logits = teacher.clone().requires_grad_(True)
        loss_exact = topk_kl(logits, teacher, top_m=16, temperature=1.5)
        self.assertTrue(torch.allclose(loss_exact, torch.zeros_like(loss_exact), atol=1e-5))

        noisy = (teacher + 0.5 * torch.randn_like(teacher)).requires_grad_(True)
        loss_noisy = topk_kl(noisy, teacher, top_m=16, temperature=1.5).mean()
        self.assertGreater(loss_noisy.item(), 0.0)
        loss_noisy.backward()
        self.assertTrue(torch.isfinite(noisy.grad).all())

    def test_weighted_ranking_prefers_true_weight_order(self):
        batch = self._dummy_batch()
        targets = batch['target_ids']
        weights = batch['target_weights']
        labels = torch.zeros(2, 3, 4, 32).scatter_(-1, targets, 1.0)

        # Aligned logits: higher logit for higher-weight true experts
        aligned = torch.full((2, 3, 4, 32), -2.0)
        aligned.scatter_(-1, targets, weights * 10.0)
        # Reversed logits: lower logit for higher-weight true experts
        reversed_l = torch.full((2, 3, 4, 32), -2.0)
        reversed_l.scatter_(-1, targets, (1.0 - weights) * 10.0)

        loss_aligned = weighted_ranking(aligned, labels, targets, target_weights=weights).mean()
        loss_reversed = weighted_ranking(reversed_l, labels, targets, target_weights=weights).mean()
        self.assertLess(loss_aligned.item(), loss_reversed.item())

    def test_top_cosine_zero_when_affine_match(self):
        batch = self._dummy_batch()
        teacher = batch['teacher_logits']
        shifted_scaled = (teacher * 2.5 - 3.0).requires_grad_(True)
        loss = top_cosine(shifted_scaled, teacher, top_m=16, center=True)
        self.assertTrue(torch.allclose(loss, torch.zeros_like(loss), atol=1e-5))

    def test_combined_compute_loss_backward(self):
        batch = self._dummy_batch()
        logits = torch.randn_like(batch['teacher_logits'], requires_grad=True)
        cfg = {
            'decode_weight': 8.0,
            'terms': {
                'precision_focal_bce': {'weight': 1.0, 'fp_weight': 4.0, 'gamma_fp': 2.0},
                'topk_kl': {'weight': 0.4, 'top_m': 16, 'temperature': 1.5},
                'weighted_ranking': {'weight': 0.25, 'negatives': 16, 'margin': 0.5, 'intra_pos_weight': 0.5},
                'top_cosine': {'weight': 0.15, 'top_m': 16, 'center': True},
            },
        }
        loss = compute_loss(logits, batch, cfg)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_evaluator_ndcg_and_thresholds(self):
        batch = self._dummy_batch()
        teacher = batch['teacher_logits']

        class PerfectModel(torch.nn.Module):
            def forward(self, b):
                # Make exact top-8 positive with high logits, rest very negative
                out = torch.full_like(b['teacher_logits'], -6.0)
                out.scatter_(-1, b['target_ids'], 4.0 + b['target_weights'] * 4.0)
                return out

        loss_cfg = {'terms': {'bce': {'weight': 1.0}}}
        res = evaluate_many(
            {'perfect': (PerfectModel(), loss_cfg)},
            [batch],
            torch.device('cpu'),
            amp=False,
            eval_ks=(4, 8, 10),
            eval_thresholds=(0.5, 0.7),
        )['perfect']
        dec = res['decode']
        self.assertAlmostEqual(dec['recall_at_8'], 1.0, places=5)
        self.assertAlmostEqual(dec['ndcg_at_8'], 1.0, places=5)
        self.assertAlmostEqual(dec['precision_at_p50'], 1.0, places=5)
        self.assertAlmostEqual(dec['recall_at_p70'], 1.0, places=5)
        self.assertAlmostEqual(dec['avg_selected_at_p70'], 8.0, places=5)

    def test_graceful_stop_file_and_signal_and_loader_shutdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            stop_file = Path(tmp) / 'STOP'
            stop = GracefulStop(stop_paths=(stop_file,), check_interval_seconds=0.0, install_signals=True)
            try:
                self.assertFalse(stop.should_stop())
                stop_file.write_text('stop\n')
                self.assertTrue(stop.should_stop())
                self.assertIn('file:', stop.reason)
            finally:
                stop.restore()

            stop2 = GracefulStop(stop_paths=(), install_signals=True)
            try:
                stop2._handle_signal(signal.SIGUSR1, None)
                self.assertTrue(stop2.should_stop())
                self.assertEqual(stop2.reason, 'signal:SIGUSR1')
            finally:
                stop2.restore()

        class DummyIterator:
            def __init__(self):
                self.closed = False

            def _shutdown_workers(self):
                self.closed = True

        class DummyLoader:
            def __init__(self):
                self._iterator = DummyIterator()

        loader = DummyLoader()
        it = loader._iterator
        _shutdown_loaders({'train': loader})
        self.assertTrue(it.closed)
        self.assertIsNone(loader._iterator)

    def test_burst_focal_bce_and_window_union_bce(self):
        batch = self._dummy_batch(batch_size=2, seq_len=3, num_layers=4, num_experts=32, top_k=8)
        logits = torch.randn_like(batch['teacher_logits'], requires_grad=True)
        cfg = {
            'decode_weight': 8.0,
            'terms': {
                'burst_focal_bce': {'weight': 1.0, 'burst_pos_weight': 3.0, 'burst_fp_weight': 5.0},
                'window_union_bce': {'weight': 0.5, 'fp_weight': 4.0},
                'weighted_ranking': {'weight': 0.25, 'negatives': 16, 'margin': 0.5},
            },
        }
        loss = compute_loss(logits, batch, cfg)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_evaluator_cold_union_metrics(self):
        batch = self._dummy_batch(batch_size=2, seq_len=6, num_layers=2, num_experts=32, top_k=4)

        class DummySpecFeatures:
            class _Cfg:
                max_draft_len = 3
            spec_verify = _Cfg()

            def __call__(self, raw, eval_draft_len=3):
                # Reshape [B=2, S=6, ...] -> [W=4, K=3, ...]
                b, s, l, k = raw['target_ids'].shape
                w = b * (s // 3)
                mask = torch.ones((w, 3), dtype=torch.bool)
                if eval_draft_len < 3:
                    mask[:, eval_draft_len:] = False
                return {
                    'target_ids': raw['target_ids'].reshape(w, 3, l, k),
                    'target_weights': raw['target_weights'].reshape(w, 3, l, k),
                    'teacher_logits': raw['teacher_logits'].reshape(w, 3, l, -1),
                    'mask': mask,
                    'phase': torch.ones((w, 3), dtype=torch.long),
                }

        class PerfectModel(torch.nn.Module):
            def forward(self, b):
                out = torch.full_like(b['teacher_logits'], -6.0)
                out.scatter_(-1, b['target_ids'], 4.0)
                return out

        res = evaluate_many(
            {'perfect': (PerfectModel(), {'terms': {'bce': {'weight': 1.0}}})},
            [batch],
            torch.device('cpu'),
            amp=False,
            features=DummySpecFeatures(),
            eval_ks=(4, 8),
            eval_thresholds=(0.5, 0.6),
        )['perfect']['decode']
        self.assertGreater(res['cold_miss_rate'], 0.0)
        self.assertAlmostEqual(res['cold_union_recall_at_4'], 1.0, places=5)
        self.assertAlmostEqual(res['cold_union_precision_at_p60'], 1.0, places=5)
        self.assertAlmostEqual(res['cold_union_recall_at_p60'], 1.0, places=5)


if __name__ == '__main__':
    unittest.main()
