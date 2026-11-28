import unittest

import torch

from moe_prediction.models import build_model
from moe_prediction.models.features import InputFeatures
from moe_prediction.models.router_history import RouterHistoryPredictor
from moe_prediction.predictions import load_prediction


class P0ProgressiveTest(unittest.TestCase):
    def test_p0_1_variants_forward_and_backward(self):
        pred = load_prediction('P0_1')
        batch = {'hidden': torch.randn(2, 6, 4096)}
        for spec in (
            'moe_prediction.models.p0_progressive:p0_preln_depth',
            'moe_prediction.models.p0_progressive:p0_prog_depth',
            'moe_prediction.models.p0_progressive:p0_prog_gru',
        ):
            model = build_model(spec, pred, None)
            out = model(batch)
            self.assertEqual(out.shape, (2, 6, 8, 256))
            out.sum().backward()
            grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
            self.assertGreater(grad_norm, 0.0)

    def test_p0_1_with_router_history_and_causality(self):
        pred = load_prediction('P0_1')
        ids = torch.arange(8).expand(2, 5, 8, 8)
        mask = torch.ones(2, 5, dtype=torch.bool)
        features = InputFeatures(None, None, router_history=True)
        # Attach a dummy embedding module for unit testing without loading model weights.
        features.embedding = torch.nn.Embedding(32, 2048)

        batch_a = {
            'hidden': torch.randn(2, 5, 2048),
            'token_ids': torch.randint(0, 32, (2, 5)),
            'target_ids': ids,
            'mask': mask,
        }
        batch_b = {
            'hidden': batch_a['hidden'].clone(),
            'token_ids': batch_a['token_ids'].clone(),
            'target_ids': ids.clone(),
            'mask': mask.clone(),
        }
        # Perturb future positions (t >= 3); outputs at t <= 2 must remain strictly identical.
        batch_b['hidden'][:, 3:] = torch.randn_like(batch_b['hidden'][:, 3:])
        batch_b['token_ids'][:, 3:] = (batch_b['token_ids'][:, 3:] + 1) % 32

        for spec in (
            'moe_prediction.models.p0_progressive:p0_prog_depth',
            'moe_prediction.models.p0_progressive:p0_prog_gru',
            'moe_prediction.models.p0_progressive:p0_preln_depth_gru',
            'moe_prediction.models.p0_progressive:p0_prog_4_7_10_gru',
            'moe_prediction.models.p0_progressive:p0_preln_w384_gru2',
            'moe_prediction.models.p0_progressive:p0_preln_gru_attn',
        ):
            model = RouterHistoryPredictor(spec, pred, None).eval()
            with torch.no_grad():
                out_a = model(features(batch_a))
                out_b = model(features(batch_b))
            self.assertEqual(out_a.shape, (2, 5, 8, 256))
            torch.testing.assert_close(out_a[:, :3], out_b[:, :3], atol=1e-5, rtol=1e-5)

    def test_p0_2_compatibility(self):
        pred = load_prediction('P0_2')
        model = build_model('moe_prediction.models.p0_progressive:p0_prog_depth', pred, None)
        out = model({'hidden': torch.randn(2, 4, 2048)})
        self.assertEqual(out.shape, (2, 4, 8, 256))


if __name__ == '__main__':
    unittest.main()
