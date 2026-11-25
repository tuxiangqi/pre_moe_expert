import unittest

import torch

from moe_prediction.models import build_model
from moe_prediction.models.features import InputFeatures
from moe_prediction.models.router_history import RouterHistoryPredictor
from moe_prediction.predictions import load_prediction


class RouterHistoryTest(unittest.TestCase):
    def test_shift_stays_inside_each_sequence_and_masks_padding(self):
        mask = torch.tensor([[True, True, True], [True, True, False]])
        ids = torch.arange(8).expand(2, 3, 8, 8) + torch.arange(6).reshape(2, 3, 1, 1) * 8
        batch = {'hidden': torch.zeros(2, 3, 2048), 'target_ids': ids, 'mask': mask}
        prepared = InputFeatures(load_prediction('P1'), None, router_history=True)(batch)
        self.assertEqual(prepared['router_history'].shape, (2, 3, 8, 256))
        self.assertEqual(prepared['has_router_history'].tolist(), [[False, True, True], [False, True, False]])
        history = prepared['router_history']
        self.assertFalse(history[:, 0].any())
        self.assertFalse(history[1, 2].any())
        for seq, pos in ((0, 1), (0, 2), (1, 1)):
            self.assertTrue((history[seq, pos].gather(-1, ids[seq, pos-1]) == 1).all())
            self.assertTrue((history[seq, pos].sum(-1) == 8).all())

    def test_projection_and_first_token_output(self):
        pred = load_prediction('P1')
        name = 'moe_prediction.models.feedback_hybrid'
        baseline = build_model(name, pred, None).eval()
        model = RouterHistoryPredictor(name, pred, None).eval()
        state = baseline.state_dict()
        wide = model.backbone.encoder[1].weight.detach().clone()
        wide[:, :2048] = state['encoder.1.weight']
        state['encoder.1.weight'] = wide
        model.backbone.load_state_dict(state)
        with torch.no_grad():
            model.project.bias.fill_(1.0)
        batch = {'hidden': torch.randn(1, 3, 2048), 'target_ids': torch.arange(8).expand(1, 3, 8, 8),
                 'mask': torch.ones(1, 3, dtype=torch.bool)}
        features = InputFeatures(pred, None, router_history=True)
        out = model(features(batch))
        self.assertEqual(out.shape, (1, 3, 8, 256))
        self.assertEqual(model.backbone.encoder[0].normalized_shape, (2048,))
        self.assertEqual(model.backbone.encoder[1].in_features, 2304)
        torch.testing.assert_close(out[:, 0], baseline(batch)[:, 0], atol=1e-6, rtol=1e-5)
        out[:, 1:].sum().backward()
        self.assertGreater(model.project.weight.grad.abs().sum().item(), 0)
