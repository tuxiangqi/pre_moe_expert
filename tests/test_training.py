import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

from moe_prediction.checkpoints import save_progress
from moe_prediction.config import DEFAULT_TRAINING_CONFIG, merge, training_configs
from moe_prediction.data import RoutingDataset, collate
from moe_prediction.models.features import InputFeatures
from moe_prediction.predictions import load_prediction
from moe_prediction.trainer import run_models


CAPTURES = [39, 4, 28, 12, 36, 20]


def write_request(path, offset):
    path.mkdir(parents=True)
    (path / 'meta.json').write_text(json.dumps({'prompt_len': 2, 'generated_len': 2}))
    (path / 'layers.json').write_text(json.dumps({
        'capture_layers': CAPTURES, 'num_layers': 40, 'num_experts': 256, 'top_k': 8, 'hidden_size': 2048,
    }))
    np.save(path / 'token_ids.npy', np.arange(4, dtype=np.int32))
    np.save(path / 'phase.npy', np.array([0, 0, 1, 1], dtype=np.uint8))
    ids = np.arange(40, dtype=np.int32)[:, None] + np.arange(8, dtype=np.int32)
    np.broadcast_to(ids, (4, 40, 8)).tofile(path / 'expert_ids.bin')
    values = torch.tensor(CAPTURES).unsqueeze(0) + torch.arange(4).unsqueeze(1) + offset
    hidden = values.unsqueeze(-1).expand(4, 6, 2048).to(torch.bfloat16)
    hidden.view(torch.uint16).numpy().tofile(path / 'hidden_states.bin')
    return path


class TrainingTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_capture_lookup_and_request_local_history(self):
        paths = [write_request(self.root / str(i), 100 * i) for i in range(2)]
        for name, first, layer in [('P1', 8, 4), ('P2', 16, 12), ('P3', 24, 20), ('P4', 32, 28)]:
            data = RoutingDataset(paths, name, prediction=load_prediction(name), sequence_length=4)
            self.assertEqual(data[0]['target_ids'][0, :, 0].tolist(), list(range(first, first + 8)))
            self.assertEqual(data[0]['hidden'][:, 0].tolist(), list(range(layer, layer + 4)))

        for name, layer in [('P0_1', 39), ('P0_2', 36)]:
            data = RoutingDataset(paths, name, sequence_length=3)
            batch = collate(data.__getitems__([0, 1, 2]))
            self.assertEqual(batch['hidden'][:, :, 0].tolist(), [
                [0, layer, layer + 1], [layer + 2, 0, 0], [0, 100 + layer, 101 + layer],
            ])
            decode = RoutingDataset(paths, name, phase='decode', sequence_length=2)
            self.assertEqual(decode[0]['hidden'][:, 0].tolist(), [layer + 1, layer + 2])
            self.assertEqual('token_ids' in batch, name == 'P0_1')

        embedding = torch.nn.Embedding.from_pretrained(torch.arange(4.).unsqueeze(1).expand(4, 2048))
        data = RoutingDataset(paths, 'P0_1', sequence_length=4)
        with patch('moe_prediction.models.features.load_embedding', return_value=embedding):
            features = InputFeatures(load_prediction('P0_1'), 'unused')
        hidden = features(collate(data.__getitems__([0])))['hidden']
        self.assertEqual(hidden[0, :, 0].tolist(), [0, 39, 40, 41])
        self.assertEqual(hidden[0, :, 2048].tolist(), [0, 1, 2, 3])

    def test_shared_training_logs_both_splits_and_resumes(self):
        data = self.root / 'data'
        for i in range(5):
            write_request(data / 'bucket' / str(i), i)
        (self.root / 'dataset.yaml').write_text(yaml.safe_dump({
            'root': str(data), 'split': [0.6, 0.2, 0.2], 'num_workers': 0,
        }))
        config_path = self.root / 'train.yaml'
        config_path.write_text(yaml.safe_dump({
            'base': str(DEFAULT_TRAINING_CONFIG),
            'includes': {'data': 'dataset.yaml'},
            'device': 'cpu',
            'training': {'bf16': False, 'epochs': 2, 'batch_size': 2, 'checkpoint_interval_seconds': 1e-12},
            'predictions': {'P0_2': {'models': {'resmlp256': {
                'loss': 'hard_bce_boundary',
                'training': {'scheduler': 'multistep', 'lr_milestones': [1], 'lr_gamma': 0.25},
            }}}},
        }))
        configs = training_configs(config_path, prediction='P0_2')
        self.assertEqual(configs['hidden_mlp512']['loss']['type'], 'bce_ranking')
        self.assertEqual(set(configs['resmlp256']['loss']['terms']), {'hard_weighted_bce', 'boundary_ranking'})
        resumed, uninterrupted = self.root / 'resumed', self.root / 'uninterrupted'
        previous_configs = {
            name: merge({key: value for key, value in cfg.items() if key != 'model_path'}, {
                'data': {'model_path': cfg['model_path'], 'max_requests_per_split': None,
                         'max_tokens_per_request': None},
            })
            for name, cfg in configs.items()
        }

        def interrupt_after_save(path, members, splits, progress, device):
            save_progress(path, members, splits, progress, device)
            if progress.samples:
                raise InterruptedError('simulated interruption')

        with redirect_stdout(StringIO()):
            with patch('moe_prediction.trainer.save_progress', side_effect=interrupt_after_save):
                with self.assertRaises(InterruptedError):
                    run_models(previous_configs, resumed)
            run_models(configs, resumed, resume=True)
            run_models(configs, uninterrupted)
        for name in configs:
            metrics = (resumed / name / 'metrics.jsonl').read_text()
            self.assertEqual(metrics, (uninterrupted / name / 'metrics.jsonl').read_text())
            records = [json.loads(line) for line in metrics.splitlines()]
            self.assertEqual([row['epoch'] for row in records], [1, 2])
            expected_lr = 0.00005 if name == 'hidden_mlp512' else 0.000025
            self.assertAlmostEqual(records[1]['lr'], expected_lr)
            for row in records:
                for subset in ('validation', 'test'):
                    self.assertEqual(row[subset]['all']['tokens'], 4)
                    self.assertEqual(len(row[subset]['decode']['per_layer_recall_at_8']), 8)
            self.assertNotIn('recall_at_12', metrics)
            self.assertNotIn('recall_at_16', metrics)

    def test_multi_stream_and_compile_helpers_and_unwrap(self):
        from types import SimpleNamespace
        from moe_prediction.trainer import resolve_compile_mode, unwrap_model, weights_for_save

        cpu = torch.device('cpu')
        cuda = torch.device('cuda')
        self.assertIsNone(resolve_compile_mode({'compile': True}, cpu))
        self.assertIsNone(resolve_compile_mode({'compile': False}, cuda))
        self.assertEqual(resolve_compile_mode({'compile': True}, cuda), 'default')
        self.assertEqual(resolve_compile_mode({'compile': 'reduce-overhead'}, cuda, multi_stream=False), 'reduce-overhead')
        self.assertEqual(resolve_compile_mode({'compile': 'reduce-overhead'}, cuda, multi_stream=True), 'default')

        base = torch.nn.Linear(8, 4)
        wrapped = SimpleNamespace(_orig_mod=base)
        self.assertIs(unwrap_model(wrapped), base)
        saved = weights_for_save(wrapped, 'bfloat16')
        self.assertEqual(set(saved.keys()), {'weight', 'bias'})
        self.assertEqual(saved['weight'].dtype, torch.bfloat16)
