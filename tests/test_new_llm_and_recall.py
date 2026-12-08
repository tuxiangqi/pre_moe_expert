import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import torch
import yaml

from moe_prediction.config import DEFAULT_TRAINING_CONFIG, training_configs
from moe_prediction.trainer import run_models


def write_custom_llm_request(path, *, num_layers=32, num_experts=128, top_k=6, hidden_size=1536, captures=(2, 10, 31)):
    path.mkdir(parents=True)
    (path / 'meta.json').write_text(json.dumps({'prompt_len': 2, 'generated_len': 2}))
    (path / 'layers.json').write_text(json.dumps({
        'capture_layers': list(captures),
        'num_layers': num_layers,
        'num_experts': num_experts,
        'top_k': top_k,
        'hidden_size': hidden_size,
    }))
    np.save(path / 'token_ids.npy', np.arange(4, dtype=np.int32))
    np.save(path / 'phase.npy', np.array([0, 0, 1, 1], dtype=np.uint8))
    ids = (np.arange(num_layers, dtype=np.int32)[:, None] + np.arange(top_k, dtype=np.int32)) % num_experts
    np.broadcast_to(ids, (4, num_layers, top_k)).tofile(path / 'expert_ids.bin')
    values = torch.tensor(list(captures)).unsqueeze(0) + torch.arange(4).unsqueeze(1)
    hidden = values.unsqueeze(-1).expand(4, len(captures), hidden_size).to(torch.bfloat16)
    hidden.view(torch.uint16).numpy().tofile(path / 'hidden_states.bin')
    return path


class NewLLMAndRecallTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_custom_llm_metadata_recall10_selection_and_bf16_save(self):
        data = self.root / 'data'
        for i in range(5):
            write_custom_llm_request(data / 'bucket' / str(i))
        (self.root / 'dataset.yaml').write_text(yaml.safe_dump({
            'root': str(data), 'split': [0.6, 0.2, 0.2], 'train_phase': 'both',
            'num_workers': 0, 'sequence_length': 4,
        }))
        config_path = self.root / 'train.yaml'
        config_path.write_text(yaml.safe_dump({
            'base': str(DEFAULT_TRAINING_CONFIG.parent / 'training.yaml'),
            'includes': {
                'data': 'dataset.yaml',
                'losses': str(DEFAULT_TRAINING_CONFIG.parent / 'losses.yaml'),
            },
            'device': 'cpu',
            'router_history': True,
            'training': {
                'bf16': False,
                'save_best_dtype': 'bfloat16',
                'epochs': 1,
                'batch_size': 2,
                'eval_ks': [6, 10, 12],
                'selection_metric': 'recall_at_10',
                'max_params': 6000000,
            },
            'predictions': {
                'P1': {
                    'prediction': {
                        'target_start': 4,
                        'num_target_layers': 4,
                        'hidden_layer': 2,
                        'aux_prev_hidden_layer': 31,
                        'curr_router_layers': [0, 1, 2],
                    },
                    'models': {
                        'chain_small': {
                            'path': 'moe_prediction.models.chained_gru:single_chain_w296_prior',
                            'loss': 'recall10_asymmetric',
                        },
                    },
                },
            },
        }))
        configs = training_configs(config_path, prediction='P1')
        out_dir = self.root / 'run_out'
        buf = StringIO()
        with redirect_stdout(buf):
            results = run_models(configs, out_dir)

        decode_res = results['chain_small']['validation']['decode']
        for k in (6, 10, 12):
            self.assertIn(f'recall_at_{k}', decode_res)
            self.assertIn(f'all_hit_at_{k}', decode_res)

        best_ckpt = torch.load(out_dir / 'best.pt', map_location='cpu', weights_only=False)
        self.assertNotIn('optimizer', best_ckpt)
        float_tensors = [v for v in best_ckpt['model'].values() if v.is_floating_point()]
        self.assertTrue(all(v.dtype == torch.bfloat16 for v in float_tensors))

        metrics = (out_dir / 'metrics.jsonl').read_text()
        self.assertIn('best_validation_decode_recall_at_10', metrics)
