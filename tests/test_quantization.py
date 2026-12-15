"""Unit tests for Vulkan/GGUF block-32 weight quantization."""
import tempfile
import unittest
from pathlib import Path

import torch

from moe_prediction.quantization import (
    SUPPORTED_METHODS,
    QuantConfig,
    dequantize_state_dict,
    dequantize_tensor,
    quantize_checkpoint,
    quantize_state_dict,
    quantize_tensor,
)


class QuantizationTest(unittest.TestCase):
    def test_roundtrip_accuracy_and_padding_for_all_formats(self):
        torch.manual_seed(0)
        # Non-multiple of 32 columns (e.g. 280) to verify padding/unpadding exactness
        w = torch.randn(64, 280) * 0.1
        for fmt, max_err in [('fp16', 1e-3), ('q8_0', 3e-3), ('q8_channel', 5e-3), ('q4_1', 3.5e-2), ('q4_0', 5e-2)]:
            entry = quantize_tensor(w, fmt, block_size=32)
            rec = dequantize_tensor(entry, dtype=torch.float32)
            self.assertEqual(tuple(rec.shape), tuple(w.shape))
            rmse = torch.sqrt(torch.mean((w - rec) ** 2)).item()
            self.assertLess(rmse, max_err, f'{fmt} RMSE too high: {rmse}')

    def test_mixed_precision_protects_sensitive_layers_and_strips_prior(self):
        torch.manual_seed(1)
        sd = {
            'encoder.projs.0.weight': torch.randn(128, 2048) * 0.05,
            'heads.0.weight': torch.randn(256, 280) * 0.05,
            'prior.up.weight': torch.randn(2048, 80) * 0.05,
            'prior.routers': torch.randn(4, 256, 2048) * 0.05,
            'norms.0.weight': torch.ones(280),
            'step_index': torch.arange(4, dtype=torch.int64),
        }
        cfg = QuantConfig(method='q4_1_mixed', block_size=32, strip_prior=True)
        packed, summary = quantize_state_dict(sd, cfg)
        self.assertNotIn('prior.routers', packed)
        self.assertGreater(summary['stripped_prior_mb'], 3.0)
        self.assertEqual(packed['encoder.projs.0.weight']['format'], 'q4_1')
        self.assertEqual(packed['heads.0.weight']['format'], 'q8_0')
        self.assertEqual(packed['prior.up.weight']['format'], 'q8_0')
        self.assertEqual(packed['norms.0.weight']['format'], 'fp16')
        self.assertEqual(packed['step_index']['format'], 'raw')
        self.assertGreater(summary['compression_vs_fp16'], 2.0)

        deq = dequantize_state_dict(packed, dtype=torch.float32)
        self.assertEqual(set(deq.keys()), set(sd.keys()) - {'prior.routers'})
        for k, v in deq.items():
            self.assertEqual(tuple(v.shape), tuple(sd[k].shape))

    def test_quantize_checkpoint_saves_source_pointer_and_meta(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / 'best.pt'
            torch.save({
                'model': {
                    'encoder.projs.0.weight': torch.randn(64, 256) * 0.05,
                    'heads.0.weight': torch.randn(32, 64) * 0.05,
                    'norms.0.weight': torch.ones(64),
                },
                'epoch': 5,
                'best': 0.72,
                'config': {'prediction': {'module': 'P1'}},
            }, src)
            out_dir = tmp_path / 'quantized' / 'q8_0' / 'P1'
            meta = quantize_checkpoint(src, out_dir, QuantConfig(method='q8_0'))
            self.assertEqual(meta['source_checkpoint'], str(src.resolve()))
            self.assertTrue((out_dir / 'quantized.pt').is_file())
            self.assertTrue((out_dir / 'quant_meta.json').is_file())
            loaded = torch.load(out_dir / 'quantized.pt', map_location='cpu', weights_only=False)
            self.assertEqual(loaded['source_checkpoint'], str(src.resolve()))
            self.assertEqual(loaded['quantization']['method'], 'q8_0')


if __name__ == '__main__':
    unittest.main()
