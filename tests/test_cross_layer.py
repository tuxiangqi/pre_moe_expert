import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from moe_prediction.config import training_configs
from moe_prediction.data import RoutingDataset, collate
from moe_prediction.evaluator import evaluate_many
from moe_prediction.models import build_model
from moe_prediction.models.features import InputFeatures
from moe_prediction.models.router_history import RouterHistoryPredictor
from moe_prediction.predictions import Prediction, resolve_prediction


def _make_dummy_request(root: Path, req_name: str = 'req_0', tokens: int = 12):
    req = root / '1-8k' / req_name
    req.mkdir(parents=True)
    (req / 'meta.json').write_text(json.dumps({'prompt_len': 6, 'generated_len': tokens - 6}))
    (req / 'layers.json').write_text(
        json.dumps({
            'capture_layers': list(range(40)),
            'num_layers': 40,
            'num_experts': 256,
            'top_k': 8,
            'hidden_size': 2048,
        })
    )
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 256, size=(tokens, 40, 8), dtype=np.int32)
    ids.tofile(req / 'expert_ids.bin')
    hidden = np.ones((tokens, 40, 2048), dtype=np.float32).astype(np.uint16)
    hidden.tofile(req / 'hidden_states.bin')
    np.save(req / 'phase.npy', np.array([0] * 6 + [1] * (tokens - 6), dtype=np.int64))
    np.save(req / 'token_ids.npy', np.arange(tokens, dtype=np.int64))
    return req


class CrossLayerPredictionTest(unittest.TestCase):
    def test_resolve_inline_prediction_and_dataset_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            req = _make_dummy_request(Path(tmp))
            pred4 = resolve_prediction({'module': 'S4_L8', 'target_start': 8, 'num_target_layers': 4, 'hidden_layer': 4})
            ds4 = RoutingDataset([req], 'S4_L8', sequence_length=4, prediction=pred4)
            self.assertEqual(ds4[0]['target_ids'].shape, (4, 4, 8))

            pred2 = resolve_prediction({'module': 'S2_L38', 'target_start': 38, 'num_target_layers': 2, 'hidden_layer': 36})
            ds2 = RoutingDataset([req], 'S2_L38', sequence_length=4, prediction=pred2)
            self.assertEqual(ds2[0]['target_ids'].shape, (4, 2, 8))

    def test_models_and_evaluator_support_2_and_4_layers(self):
        with tempfile.TemporaryDirectory() as tmp:
            req = _make_dummy_request(Path(tmp))
            for num_layers, target_start, hidden_layer, prev, emb in (
                (4, 0, 39, True, True),
                (4, 8, 4, False, False),
                (2, 16, 14, False, False),
            ):
                pred = Prediction(
                    target_start=target_start,
                    hidden_layer=hidden_layer,
                    previous_token=prev,
                    token_embedding=emb,
                    num_target_layers=num_layers,
                )
                ds = RoutingDataset([req], 'test', sequence_length=4, prediction=pred)
                loader = DataLoader(ds, batch_size=2, collate_fn=collate)
                specs = [
                    'moe_prediction.models.p0_progressive:p0_preln_depth_gru',
                    'moe_prediction.models.p0_progressive:p0_prog_4_7_10_gru',
                ]
                if not emb:
                    specs.extend([
                        'moe_prediction.models.p_gru:staged_gru_hybrid',
                        'moe_prediction.models.p_gru:preln_depth_gru',
                    ])
                models = {}
                for spec in specs:
                    model = build_model(spec, pred, '')
                    batch = next(iter(loader))
                    if emb:
                        batch['hidden'] = torch.cat((batch['hidden'], batch['hidden']), dim=-1)
                    out = model(batch)
                    self.assertEqual(out.shape[-2:], (num_layers, 256))
                    out.sum().backward()
                    models[spec] = (model, {'type': 'bce_ranking', 'positive_weight': 1.0,
                                            'negative_weight': 1.0, 'bce_weight': 1.0,
                                            'ranking_weight': 0.1, 'ranking_negatives': 4, 'ranking_margin': 1.0})
                if not emb:
                    metrics = evaluate_many(models, loader, torch.device('cpu'), amp=False)
                    for m in metrics.values():
                        self.assertEqual(len(m['all']['per_layer_recall_at_8']), num_layers)
                        self.assertEqual(len(m['decode']['per_layer_recall_at_8']), num_layers)

    def test_stride_configs_resolve(self):
        root = Path(__file__).resolve().parents[1]
        for cfg_name, key in (('train_stride4.yaml', 'S4_L8'), ('train_stride2.yaml', 'S2_L8')):
            cfgs = training_configs(root / 'configs' / cfg_name, prediction=key)
            first = next(iter(cfgs.values()))
            pred = resolve_prediction(first['prediction'])
            self.assertEqual(pred.num_target_layers, 4 if 'stride4' in cfg_name else 2)

    def test_stride_configs_with_router_history_all_models(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            req = _make_dummy_request(Path(tmp))
            for cfg_name, p0_key, mid_key, num_layers in (
                ('train_stride4.yaml', 'P0_s4', 'S4_L4', 4),
                ('train_stride2.yaml', 'P0_s2', 'S2_L4', 2),
            ):
                for key in (p0_key, mid_key):
                    cfgs = training_configs(root / 'configs' / cfg_name, prediction=key)
                    first = next(iter(cfgs.values()))
                    pred = resolve_prediction(first['prediction'])
                    ds = RoutingDataset([req], key, sequence_length=4, prediction=pred)
                    loader = DataLoader(ds, batch_size=2, collate_fn=collate)
                    features = InputFeatures(None, None, router_history=True)
                    for name, cfg in cfgs.items():
                        model = RouterHistoryPredictor(cfg['model'], pred, '')
                        raw = next(iter(loader))
                        if pred.token_embedding:
                            raw = {**raw, 'hidden': torch.cat((raw['hidden'], raw['hidden']), dim=-1)}
                        batch = features(raw)
                        out = model(batch)
                        self.assertEqual(out.shape, (raw['hidden'].shape[0], raw['hidden'].shape[1], num_layers, 256))
                        out.sum().backward()
                        self.assertGreater(model.project.weight.grad.abs().sum().item(), 0)


if __name__ == '__main__':
    unittest.main()
