import unittest
from unittest.mock import patch
import torch
from moe_prediction.models import gru, resmlp, mlp


class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.embedding = torch.nn.Embedding(32, 2048)
        self.batch = {'hidden': torch.randn(2, 4, 2048), 'token_ids': torch.randint(0,32,(2,4)),
                      'previous_logits': torch.randn(2,4,256)}
    def test_forward_backward(self):
        for kind, module, width, layers in [(mlp,'P0',192,1), (mlp,'P1',192,1), (resmlp,'P1',256,2), (gru,'P0',128,1)]:
            cfg = {'width':width, 'layers':layers, 'dropout':0.1}
            with patch('moe_prediction.models.baseline.load_embedding', return_value=self.embedding), patch('moe_prediction.models.gru.load_embedding', return_value=self.embedding):
                model = kind.build(cfg, module, 'unused')
            out = model(self.batch)
            self.assertEqual(out.shape, (2,4,8,256))
            out.square().mean().backward()
            self.assertTrue(any(p.grad is not None for p in model.parameters()))
    def test_gru_causal_and_independent(self):
        with patch('moe_prediction.models.gru.load_embedding', return_value=self.embedding):
            model = gru.build({'width':128, 'layers':1, 'dropout':0.0}, 'P0', 'unused').eval()
        with torch.no_grad():
            before = model(self.batch)
            modified = {k:v.clone() for k,v in self.batch.items()}
            modified['token_ids'][:,2:] = 0
            modified['previous_logits'][:,2:] += 100
            torch.testing.assert_close(before[:,:2], model(modified)[:,:2], atol=0, rtol=0)
            torch.testing.assert_close(before[:1], model({k:v[:1] for k,v in self.batch.items()}), atol=1e-6, rtol=1e-6)

if __name__ == '__main__': unittest.main()
