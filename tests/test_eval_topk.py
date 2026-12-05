import json
from pathlib import Path
import tempfile
import unittest

import torch
import yaml

from scripts.eval_topk_coverage import discover_targets, evaluate_target_topk, format_markdown_summary
from tests.test_cross_layer import _make_dummy_request


class EvalTopKCoverageTest(unittest.TestCase):
    def test_discover_and_evaluate_topk_monotonic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            req = _make_dummy_request(root / 'data', 'req_0', tokens=12)
            run_dir = root / 'run_group'
            mod_dir = run_dir / 'P4'
            m_dir = mod_dir / 'single_chain_w384_dw8'
            m_dir.mkdir(parents=True)

            (mod_dir / 'splits.json').write_text(json.dumps({
                'train': [str(req)], 'val': [str(req)], 'test': [str(req)],
            }))
            cfg = {
                'seed': 42,
                'device': 'cpu',
                'model_path': '',
                'router_history': True,
                'data': {
                    'root': str(root / 'data'),
                    'split': [0.8, 0.1, 0.1],
                    'train_phase': 'both',
                    'sequence_length': 4,
                    'num_workers': 0,
                },
                'training': {'batch_size': 2, 'bf16': False},
                'prediction': {
                    'module': 'P4',
                    'target_start': 16,
                    'num_target_layers': 4,
                    'hidden_layer': 14,
                    'curr_router_layers': [11, 12, 13, 14],
                    'weighted_router_features': True,
                },
                'model': 'moe_prediction.models.chained_gru:single_chain_w384',
            }
            (m_dir / 'config.yaml').write_text(yaml.safe_dump(cfg))
            from moe_prediction.models.router_history import RouterHistoryPredictor
            from moe_prediction.predictions import resolve_prediction
            model = RouterHistoryPredictor(cfg['model'], resolve_prediction(cfg['prediction']), '')
            torch.save({'model': model.state_dict(), 'epoch': 5}, m_dir / 'best.pt')
            (m_dir / 'results.json').write_text(json.dumps({
                'validation': {'decode': {'recall_at_8': 0.75}},
                'test': {'decode': {'recall_at_8': 0.74}},
            }))

            targets = discover_targets([run_dir], select_model='best')
            self.assertEqual(len(targets), 1)
            self.assertEqual(targets[0]['module'], 'P4')

            res = evaluate_target_topk(targets[0], ks=[8, 10, 12, 16, 256], split='test', device_str='cpu')
            by_k = res['decode']['by_k']
            covs = [by_k[str(k)]['coverage'] for k in (8, 10, 12, 16, 256)]
            wcovs = [by_k[str(k)]['weighted_coverage'] for k in (8, 10, 12, 16, 256)]
            # Coverage must be monotonically non-decreasing in K and equal 1.0 at K=256.
            for a, b in zip(covs, covs[1:]):
                self.assertLessEqual(a, b + 1e-9)
            for a, b in zip(wcovs, wcovs[1:]):
                self.assertLessEqual(a, b + 1e-9)
            self.assertAlmostEqual(covs[-1], 1.0, places=6)
            self.assertAlmostEqual(wcovs[-1], 1.0, places=6)
            self.assertAlmostEqual(by_k['256']['all8_hit_rate'], 1.0, places=6)

            md = format_markdown_summary([res], [8, 10, 12, 16], subset='decode')
            self.assertIn('Top-10 R@8', md)
            self.assertIn('Top-12 R@8', md)


if __name__ == '__main__':
    unittest.main()
