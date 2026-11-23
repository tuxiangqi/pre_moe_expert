"""One real-data optimization step and decode evaluation for each E1–E6 task."""
import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from moe_prediction.config import load
from moe_prediction.data import RoutingDataset, collate, make_splits
from moe_prediction.evaluator import evaluate
from moe_prediction.loss import compute_loss
from moe_prediction.models import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--config', help='Validate one experiment instead of all 18')
    args = parser.parse_args()
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('An allocated BF16-capable CUDA GPU is required')
    device = torch.device('cuda')
    configs = [Path('experiments/legacy/configs/e18/E1_P0.yaml'), Path('experiments/legacy/configs/e18/E2_P0.yaml')]
    configs += [Path(f'experiments/legacy/configs/e18/E{e}_P{p}.yaml') for e in range(3,7) for p in range(1,5)]
    if args.config: configs = [Path(args.config)]
    records = []
    for path in configs:
        cfg = load(path); data = cfg['data']; pred = cfg['prediction']; train = cfg['training']
        split = make_splits(data['root'], cfg['seed'], data['split'])
        kwargs = dict(module=pred['module'], scheme=pred['scheme'], sequence_length=data['sequence_length'], max_tokens_per_request=4)
        tr = RoutingDataset(split['train'][:1], phase='both', **kwargs)
        val = RoutingDataset(split['val'][:1], phase='both', **kwargs)
        loader = DataLoader(tr, batch_size=2, collate_fn=collate)
        batch = {k:v.to(device) for k,v in next(iter(loader)).items()}
        model = build_model(cfg['model'], pred['module'], data['model_path']).to(device)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=train['learning_rate'], weight_decay=train['weight_decay'])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(batch)
            assert logits.shape == (*batch['mask'].shape, 8, 256)
            loss = compute_loss(logits, batch, cfg['loss'])
        if not torch.isfinite(loss): raise RuntimeError(f'{path}: non-finite loss')
        loss.backward()
        if not any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad):
            raise RuntimeError(f'{path}: missing or invalid gradient')
        optimizer.step()
        result = evaluate(model, DataLoader(val, batch_size=2, collate_fn=collate), device, cfg['loss'], True)
        if not result['decode']['tokens']: raise RuntimeError(f'{path}: no decode validation')
        if cfg['model']['type'] == 'gru':
            model.eval()
            with torch.no_grad():
                original = model(batch)
                changed = {k:v.clone() for k,v in batch.items()}
                changed['previous_logits'][:, 2:] += 5
                changed['token_ids'][:, 2:] = 0
                altered = model(changed)
                torch.testing.assert_close(original[:, :2], altered[:, :2], rtol=0, atol=0)
                alone = model({k:v[:1] for k,v in batch.items()})
                torch.testing.assert_close(original[:1], alone, rtol=1e-5, atol=1e-5)
        record = {'task': path.stem, 'loss': loss.item(), 'decode_tokens': result['decode']['tokens'],
                  'decode_recall_at_8': result['decode']['recall_at_8']}
        records.append(record); print(json.dumps(record), flush=True)
        (output/'preflight.json').write_text(json.dumps(records, indent=2))
        del model, optimizer, logits, loss, batch
        torch.cuda.empty_cache()

if __name__ == '__main__': main()
