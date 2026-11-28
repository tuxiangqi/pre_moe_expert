import unittest

import torch

from moe_prediction.models.features import InputFeatures
from moe_prediction.models.router_history import RouterHistoryPredictor
from moe_prediction.predictions import load_prediction


class P14GRUTest(unittest.TestCase):
    def test_p1_to_p4_forward_backward_and_causality(self):
        specs = (
            'moe_prediction.models.p_gru:staged_gru_hybrid',
            'moe_prediction.models.p_gru:staged_gru2_hybrid',
            'moe_prediction.models.p_gru:staged_gru_w448',
            'moe_prediction.models.p_gru:staged_gru_attn',
            'moe_prediction.models.p_gru:preln_depth_gru',
        )
        ids = torch.arange(8).expand(2, 5, 8, 8)
        mask = torch.ones(2, 5, dtype=torch.bool)
        for module in ('P1', 'P2', 'P3', 'P4'):
            pred = load_prediction(module)
            features = InputFeatures(pred, None, router_history=True)
            batch_a = {'hidden': torch.randn(2, 5, 2048), 'target_ids': ids, 'mask': mask}
            batch_b = {
                'hidden': batch_a['hidden'].clone(),
                'target_ids': ids.clone(),
                'mask': mask.clone(),
            }
            batch_b['hidden'][:, 3:] = torch.randn_like(batch_b['hidden'][:, 3:])
            for spec in specs:
                model = RouterHistoryPredictor(spec, pred, None)
                out = model(features(batch_a))
                self.assertEqual(out.shape, (2, 5, 8, 256))
                out.sum().backward()
                grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
                self.assertGreater(grad_norm, 0.0)

                model.eval()
                with torch.no_grad():
                    out_a = model(features(batch_a))
                    out_b = model(features(batch_b))
                torch.testing.assert_close(out_a[:, :3], out_b[:, :3], atol=1e-5, rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
