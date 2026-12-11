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
from moe_prediction.loss import compute_loss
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
    for t in range(tokens):
        for l in range(40):
            ids[t, l] = np.arange(8, dtype=np.int32) + (t + l) % 200
    ids.tofile(req / 'expert_ids.bin')
    weights = np.full((tokens, 40, 8), 0.125, dtype=np.float32)
    weights.tofile(req / 'router_weights_topk.bin')
    hidden = np.ones((tokens, 40, 2048), dtype=np.float32).astype(np.uint16)
    hidden.tofile(req / 'hidden_states.bin')
    np.save(req / 'phase.npy', np.array([0] * 6 + [1] * (tokens - 6), dtype=np.int64))
    np.save(req / 'token_ids.npy', np.arange(tokens, dtype=np.int64))
    return req


class CrossLayerPredictionTest(unittest.TestCase):
    def test_resolve_inline_prediction_and_dataset_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            req = _make_dummy_request(Path(tmp))
            pred4 = resolve_prediction({
                'module': 'P1',
                'target_start': 4,
                'num_target_layers': 4,
                'hidden_layer': 0,
                'aux_prev_hidden_layer': 39,
                'curr_router_layers': [0],
            })
            ds4 = RoutingDataset([req], 'P1', sequence_length=4, prediction=pred4)
            sample4 = ds4[0]
            self.assertEqual(sample4['target_ids'].shape, (4, 4, 8))
            self.assertEqual(sample4['hidden'].shape, (4, 4096))
            self.assertEqual(sample4['curr_router_ids'].shape, (4, 1, 8))
            # First token in request must have zeroed aux_prev_hidden_layer.
            self.assertTrue((sample4['hidden'][0, 2048:] == 0).all())

            pred2 = resolve_prediction({
                'module': 'P19',
                'target_start': 38,
                'num_target_layers': 2,
                'hidden_layer': 36,
                'curr_router_layers': [33, 34, 35, 36],
            })
            ds2 = RoutingDataset([req], 'P19', sequence_length=4, prediction=pred2)
            self.assertEqual(ds2[0]['target_ids'].shape, (4, 2, 8))
            self.assertEqual(ds2[0]['curr_router_ids'].shape, (4, 4, 8))

        with self.assertRaises(ValueError):
            resolve_prediction({'target_start': 8, 'num_target_layers': 4, 'hidden_layer': 4, 'curr_router_layers': [5]})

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
                    'moe_prediction.models.p0_progressive:p0_preln_gru2_attn_w512',
                ]
                if not emb:
                    specs.extend([
                        'moe_prediction.models.p_gru:staged_gru_hybrid',
                        'moe_prediction.models.p_gru:staged_gru2_attn_w640_prior',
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

    def test_stride_configs_resolve_sequential_names(self):
        root = Path(__file__).resolve().parents[1]
        for cfg_name, count, num_layers in (
            ('train_stride4.yaml', 10, 4),
            ('train_stride2.yaml', 20, 2),
        ):
            for idx in range(count):
                key = f'P{idx}'
                cfgs = training_configs(root / 'configs' / cfg_name, prediction=key)
                first = next(iter(cfgs.values()))
                pred = resolve_prediction(first['prediction'])
                self.assertEqual(pred.target_start, idx * num_layers)
                self.assertEqual(pred.num_target_layers, num_layers)

    def test_stride_configs_with_router_history_all_models(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            req = _make_dummy_request(Path(tmp))
            for cfg_name, keys, num_layers in (
                ('train_stride4.yaml', ('P0', 'P1', 'P2', 'P4'), 4),
                ('train_stride2.yaml', ('P0', 'P1', 'P5'), 2),
            ):
                for key in keys:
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
                            raw = {**raw, 'hidden': torch.cat((raw['hidden'], raw['hidden'][..., :2048]), dim=-1)}
                        batch = features(raw)
                        out = model(batch)
                        self.assertEqual(out.shape, (raw['hidden'].shape[0], raw['hidden'].shape[1], num_layers, 256))
                        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                        buffers = sum(b.numel() for b in model.buffers())
                        self.assertLessEqual(
                            trainable + buffers,
                            6_600_000,
                            f'{cfg_name}:{key}:{name} exceeded 6.6M cap ({trainable + buffers:,})',
                        )
                        loss = compute_loss(out, batch, cfg['loss'])
                        loss.backward()
                        self.assertGreater(model.project.weight.grad.abs().sum().item(), 0)
                        if model.curr_project is not None:
                            self.assertGreater(model.curr_project.weight.grad.abs().sum().item(), 0)

    def test_aux_curr_hidden_layer_and_dual_hc_config(self):
        root = Path(__file__).resolve().parents[1]
        with self.assertRaises(ValueError):
            resolve_prediction({'target_start': 16, 'num_target_layers': 4, 'hidden_layer': 14, 'aux_curr_hidden_layer': 15})
        with tempfile.TemporaryDirectory() as tmp:
            req = _make_dummy_request(Path(tmp))
            cfgs = training_configs(root / 'configs' / 'train_qwen4_stride4_dual_hc.yaml', prediction='P6')
            first = next(iter(cfgs.values()))
            pred = resolve_prediction(first['prediction'])
            self.assertEqual(pred.aux_curr_hidden_layers, (21,))
            self.assertEqual(pred.base_hidden_streams, 2)
            ds = RoutingDataset([req], 'P6', sequence_length=4, prediction=pred)
            sample = ds[0]
            self.assertEqual(sample['hidden'].shape, (4, 4096))
            # Current-token aux hidden must NOT be zeroed at token 0 (unlike aux_prev_hidden_layer).
            self.assertTrue((sample['hidden'][0, 2048:] != 0).any())
            loader = DataLoader(ds, batch_size=2, collate_fn=collate)
            features = InputFeatures(None, None, router_history=True)
            for name, cfg in cfgs.items():
                model = RouterHistoryPredictor(cfg['model'], pred, '')
                raw = next(iter(loader))
                batch = features(raw)
                out = model(batch)
                self.assertEqual(out.shape, (raw['hidden'].shape[0], raw['hidden'].shape[1], 4, 256))
                trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                buffers = sum(b.numel() for b in model.buffers())
                self.assertLessEqual(
                    trainable + buffers,
                    6_600_000,
                    f'P6:{name} exceeded 6.6M cap ({trainable + buffers:,})',
                )
                loss = compute_loss(out, batch, cfg['loss'])
                loss.backward()
                if getattr(model.backbone, 'router_prior', None) is not None:
                    self.assertIsNotNone(model.backbone.router_prior.stream_weights.grad)

    def test_layer_first_layout_matches_token_first_bit_for_bit(self):
        with tempfile.TemporaryDirectory() as tmp:
            req_tf = _make_dummy_request(Path(tmp) / 'tf')
            req_lf = _make_dummy_request(Path(tmp) / 'lf')
            # Populate distinct finite bf16 values per (t, l, d) and transpose req_lf to layer_first.
            orig = torch.randn((12, 40, 2048), generator=torch.Generator().manual_seed(123)).bfloat16().view(torch.uint16).numpy()
            orig.tofile(req_tf / 'hidden_states.bin')
            np.ascontiguousarray(orig.transpose(1, 0, 2)).tofile(req_lf / 'hidden_states.bin')
            layers = json.loads((req_lf / 'layers.json').read_text())
            layers['hidden_layout'] = 'layer_first'
            (req_lf / 'layers.json').write_text(json.dumps(layers))

            for spec in (
                {'target_start': 0, 'num_target_layers': 4, 'hidden_layer': 39, 'previous_token': True},
                {'target_start': 4, 'num_target_layers': 4, 'hidden_layer': 2, 'aux_prev_hidden_layer': 39},
                {'target_start': 24, 'num_target_layers': 4, 'hidden_layer': 22, 'aux_curr_hidden_layer': 21},
            ):
                pred = resolve_prediction(spec)
                ds_tf = RoutingDataset([req_tf], 'test', sequence_length=4, prediction=pred)
                ds_lf = RoutingDataset([req_lf], 'test', sequence_length=4, prediction=pred)
                for idx in range(len(ds_tf)):
                    self.assertTrue(torch.equal(ds_tf[idx]['hidden'], ds_lf[idx]['hidden']))


if __name__ == '__main__':
    unittest.main()
