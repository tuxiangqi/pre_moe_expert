import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from moe_prediction.data import RoutingDataset, collate, make_splits, CAPTURE
from moe_prediction.evaluator import evaluate
from moe_prediction.loss import compute_loss


class DataTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        self.paths = []
        for name in ('first', 'second'):
            p = self.root/name; p.mkdir(); self.paths.append(p)
            (p/'meta.json').write_text(json.dumps({'prompt_len': 2, 'generated_len': 2}))
            (p/'layers.json').write_text(json.dumps({'capture_layers':CAPTURE,'num_layers':40,'num_experts':256,'top_k':8,'hidden_size':2048}))
            np.save(p/'token_ids.npy', np.arange(4, dtype=np.int32)); np.save(p/'phase.npy', np.array([0,0,1,1], dtype=np.uint8))
            np.save(p/'position_ids.npy', np.arange(4, dtype=np.int32))
            ids = np.broadcast_to(np.arange(8, dtype=np.int32), (4,40,8)).copy(); ids.tofile(p/'expert_ids.bin')
            scores = np.zeros((4,40,256), dtype=np.float32)
            for i in range(4): scores[i,39] = i+1
            scores.tofile(p/'expert_scores.bin')
            bits = torch.stack([torch.full((2048,), float(i+1), dtype=torch.bfloat16) for i in range(8)]).view(torch.uint16).numpy()
            np.broadcast_to(bits, (4,8,2048)).copy().tofile(p/'hidden_states.bin')
    def tearDown(self): self.tmp.cleanup()
    def test_p0_previous_and_boundaries(self):
        d = RoutingDataset(self.paths, 'P0', sequence_length=3)
        self.assertEqual(d[0]['previous_logits'][:,0].tolist(), [0,1,2])
        self.assertEqual(d[1]['previous_logits'][:,0].tolist(), [3])
        self.assertEqual(d[2]['previous_logits'][:,0].tolist(), [0,1,2])
        dec = RoutingDataset(self.paths[:1], 'P0', phase='decode', sequence_length=2)
        self.assertEqual(dec[0]['previous_logits'][:,0].tolist(), [2,3])
        self.assertEqual(collate([d[0],d[1]])['mask'].tolist(), [[True,True,True],[True,False,False]])
    def test_hidden_scheme(self):
        for module in range(1,5):
            for scheme, slot in [('A', 2*module-1), ('B', 2*module)]:
                d = RoutingDataset(self.paths[:1], f'P{module}', scheme=scheme)
                self.assertEqual(d[0]['hidden'][0,0].item(), slot)
                self.assertEqual(d[0]['target_ids'].shape, (1,8,8))

    def test_layer_first_hc4_with_bfloat16_scores(self):
        path = self.paths[0]
        layers_file = path / 'layers.json'
        metadata = json.loads(layers_file.read_text())
        metadata.update(hidden_layout='layer_first', hc_count=4, expert_scores_dtype='bfloat16')
        layers_file.write_text(json.dumps(metadata))
        hidden = torch.arange(1, 5).reshape(1, 1, 4, 1).expand(len(CAPTURE), 4, 4, 2048)
        hidden.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tofile(path / 'hidden_states.bin')
        scores_file = path / 'expert_scores.bin'
        scores = torch.from_numpy(np.fromfile(scores_file, dtype=np.float32))
        scores.to(torch.bfloat16).view(torch.uint16).numpy().tofile(scores_file)

        history = RoutingDataset([path], 'P0', sequence_length=4)[0]
        self.assertEqual(history['previous_logits'][:, 0].tolist(), [0, 1, 2, 3])
        data = RoutingDataset([path], 'P1', sequence_length=4, return_teacher_logits=True)
        batch = data[0]
        self.assertEqual(data.hc_count, 4)
        self.assertEqual(batch['hidden'].shape, (4, 8192))
        self.assertEqual(batch['hidden'][0, ::2048].tolist(), [1, 2, 3, 4])
        self.assertEqual(batch['teacher_logits'].dtype, torch.float32)
        torch.testing.assert_close(batch['teacher_logits'], scores.reshape(4, 40, 256)[:, 8:16])

    def test_vectorized_batch_matches_individual(self):
        for module in ('P0', 'P1'):
            for seq in (1, 2, 3):
                d = RoutingDataset(self.paths, module, sequence_length=seq)
                for indices in ([0], list(range(min(len(d), 2))), list(range(len(d)))):
                    fast = collate(d.__getitems__(indices))
                    expected = collate([d[i] for i in indices])
                    for key in expected:
                        torch.testing.assert_close(fast[key], expected[key], rtol=0, atol=0)

    def test_compact_cache_matches_raw(self):
        from scripts.prepare_cache import prepare
        cache = self.root / 'cache'
        for path in self.paths:
            prepare(path, cache, ['scores_l39', 'hidden_s0', 'hidden_s1'])
        for module, scheme in [('P0', 'A'), ('P1', 'A'), ('P1', 'B')]:
            raw = RoutingDataset(self.paths, module, scheme=scheme, sequence_length=3)
            cached = RoutingDataset(self.paths, module, scheme=scheme, sequence_length=3, cache_root=cache)
            for indices in ([0], [0, 1], [1, 2]):
                expected = collate(raw.__getitems__(indices))
                actual = collate(cached.__getitems__(indices))
                for key in expected:
                    torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def test_loss_and_metrics(self):
        batch = collate([RoutingDataset(self.paths[:1], 'P1', sequence_length=4)[0]])
        logits = torch.zeros(1,4,8,256); logits[..., :8] = 10
        self.assertTrue(torch.isfinite(compute_loss(logits,batch,{'type':'bce'})))
        class Model(torch.nn.Module):
            def forward(self, batch): return logits
        metrics = evaluate(Model(), [batch], torch.device('cpu'), {'type':'bce'}, False)
        self.assertEqual(metrics['decode']['tokens'], 2)
        self.assertEqual(metrics['decode']['recall_at_8'], 1.)

if __name__ == '__main__': unittest.main()
