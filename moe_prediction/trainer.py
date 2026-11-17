import json
import random
import time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml
from .data import RoutingDataset, make_splits, collate, BlockShuffleSampler
from .early_stopping import EarlyStopping
from .evaluator import evaluate
from .loss import compute_loss, requires_teacher
from .models import build_model


def run(cfg, output, resume=None):
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    seed = cfg['seed']; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if cfg['device'] == 'auto' else cfg['device'])
    amp = cfg['training']['bf16']
    if amp and device.type == 'cuda' and not torch.cuda.is_bf16_supported(): raise RuntimeError('GPU does not support BF16')
    split = make_splits(cfg['data']['root'], seed, cfg['data']['split'])
    limit = cfg['data'].get('max_requests_per_split')
    if limit is not None: split = {k:v[:limit] for k,v in split.items()}
    (out/'splits.json').write_text(json.dumps({k:[str(x) for x in v] for k,v in split.items()}, indent=2))
    data = cfg['data']; train = cfg['training']; module = cfg['prediction']['module']; scheme = cfg['prediction']['scheme']
    kwargs = dict(module=module, scheme=scheme, sequence_length=data['sequence_length'], max_tokens_per_request=data.get('max_tokens_per_request'), cache_root=data.get('cache_root'), return_teacher_logits=requires_teacher(cfg['loss']))
    ds = {name:RoutingDataset(paths, phase=(data['train_phase'] if name == 'train' else 'both'), **kwargs) for name,paths in split.items()}
    if not all(len(x) for x in ds.values()): raise ValueError('Empty train, validation, or test split')
    sampler = BlockShuffleSampler(ds['train'], seed)
    loader_generator = torch.Generator().manual_seed(seed)
    loaders = {name:DataLoader(d, batch_size=train['batch_size'], sampler=sampler if name=='train' else None,
                    collate_fn=collate, num_workers=data['num_workers'], pin_memory=device.type=='cuda',
                    persistent_workers=data['num_workers'] > 0, generator=loader_generator,
                    **({'prefetch_factor': data.get('prefetch_factor', 2)} if data['num_workers'] > 0 else {})) for name,d in ds.items()}
    model = build_model(cfg['model'], module, data['model_path']).to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        if resume: raise ValueError('Frozen baseline is evaluation-only and needs no training resume')
        (out/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
        result = {'validation':evaluate(model,loaders['val'],device,cfg['loss'],amp),
                  'test':evaluate(model,loaders['test'],device,cfg['loss'],amp)}
        torch.save({'model':model.state_dict(),'config':cfg,'epoch':0},out/'best.pt')
        (out/'results.json').write_text(json.dumps(result,indent=2))
        return result
    if train['optimizer'].lower() != 'adamw': raise ValueError('Only AdamW is supported')
    optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=train['learning_rate'], weight_decay=train['weight_decay'])
    if train['scheduler'] == 'cosine': sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=train['epochs'])
    elif train['scheduler'] == 'none': sched = None
    else: raise ValueError('scheduler must be cosine or none')
    early = EarlyStopping(train)
    start = 0; best = float('-inf'); resume_batch = 0; resume_tokens = 0; resume_total = 0.0
    if resume:
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        if ckpt['config'] != cfg: raise ValueError('Resume config differs from checkpoint')
        if ckpt['splits'] != {k:[str(x) for x in v] for k,v in split.items()}: raise ValueError('Request splits changed')
        model.load_state_dict(ckpt['model']); optim.load_state_dict(ckpt['optimizer'])
        if sched: sched.load_state_dict(ckpt['scheduler'])
        if 'early_stopping' in ckpt: early.load_state_dict(ckpt['early_stopping'])
        start, best = ckpt['epoch'] + (0 if ckpt.get('in_epoch', False) else 1), ckpt['best']
        resume_batch = ckpt.get('next_batch', 0)
        resume_tokens = ckpt.get('epoch_tokens', 0)
        resume_total = ckpt.get('epoch_total_loss', 0.0)
        random.setstate(ckpt['rng_python']); np.random.set_state(ckpt['rng_numpy']); torch.set_rng_state(ckpt['rng_torch'].cpu())
        if device.type == 'cuda' and ckpt['rng_cuda'] is not None: torch.cuda.set_rng_state_all([state.cpu() for state in ckpt['rng_cuda']])
    (out/'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    split_paths = {k:[str(x) for x in v] for k,v in split.items()}
    def save_checkpoint(epoch, in_epoch, next_batch=0, epoch_tokens=0, epoch_total_loss=0.0, filename="last.pt"):
        state = {'epoch': epoch, 'best': best, 'early_stopping': early.state_dict(), 'model': model.state_dict(), 'optimizer': optim.state_dict(),
                 'scheduler': sched.state_dict() if sched else None, 'config': cfg, 'splits': split_paths,
                 'rng_python': random.getstate(), 'rng_numpy': np.random.get_state(),
                 'rng_torch': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state_all() if device.type=='cuda' else None,
                 'in_epoch': in_epoch, 'next_batch': next_batch, 'epoch_tokens': epoch_tokens,
                 'epoch_total_loss': epoch_total_loss}
        temporary = (out/filename).with_suffix('.tmp')
        torch.save(state, temporary)
        temporary.replace(out/filename)
        return state
    for epoch in range(start, train['epochs']):
        if early.stopped: break
        sampler.epoch = epoch; sampler.start_index = resume_batch * train['batch_size']
        model.train(); total = torch.tensor(resume_total, device=device); tokens = resume_tokens
        started = time.monotonic(); last_log = started; last_checkpoint = started; starting_tokens = tokens
        total_steps = (len(ds['train']) + train['batch_size'] - 1) // train['batch_size']
        loader_wait = 0.0; last_batch_end = time.monotonic()
        for step, batch in enumerate(loaders['train'], resume_batch + 1):
            loader_wait += time.monotonic() - last_batch_end
            count = int(batch['mask'].sum())
            batch = {k:v.to(device, non_blocking=True) for k,v in batch.items()}
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(batch); loss = compute_loss(logits, batch, cfg['loss'])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train['gradient_clip'])
            optim.step(); tokens += count; total += loss.detach()*count
            now = time.monotonic()
            if now - last_log >= train.get('log_interval_seconds', 60):
                print(json.dumps({'event':'train_progress', 'epoch':epoch+1, 'step':step,
                                  'steps_per_epoch':total_steps, 'tokens':tokens,
                                  'tokens_per_second':round((tokens-starting_tokens)/(now-started), 2),
                                  'loader_wait_seconds':round(loader_wait, 3),
                                  'loader_wait_fraction':round(loader_wait/(now-started), 4),
                                  'train_loss':(total/tokens).item()}), flush=True)
                last_log = now
            interval = train.get('checkpoint_interval_seconds', 0)
            if interval and now - last_checkpoint >= interval:
                save_checkpoint(epoch, True, step, tokens, total.item())
                print(json.dumps({'event':'checkpoint', 'epoch':epoch+1, 'next_batch':step}), flush=True)
                last_checkpoint = time.monotonic()
            last_batch_end = time.monotonic()
        sampler.start_index = 0; resume_batch = 0; resume_tokens = 0; resume_total = 0.0
        val = evaluate(model, loaders['val'], device, cfg['loss'], amp)
        if val['decode']['recall_at_8'] is None: raise ValueError('Validation has no decode tokens')
        score = val['decode']['recall_at_8']; improved = score > best; best = max(best, score)
        stopped = early.update(score)
        if sched: sched.step()
        record = {'epoch': epoch+1, 'train_loss': (total/tokens).item(), 'validation': val, 'lr': optim.param_groups[0]['lr'], 'early_stopping': early.state_dict()}
        print(json.dumps(record), flush=True)
        with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
        if improved: save_checkpoint(epoch, False, filename='best.pt')
        save_checkpoint(epoch, False)
        if stopped:
            print(json.dumps({'event':'early_stop', 'epoch':epoch+1, 'best':best, 'bad_epochs':early.bad_epochs}), flush=True)
            break
    best_path = out/'best.pt'
    if not best_path.exists(): raise RuntimeError('Best checkpoint missing; resume must use the original output directory')
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)['model'])
    result = {'validation': evaluate(model, loaders['val'], device, cfg['loss'], amp),
              'test': evaluate(model, loaders['test'], device, cfg['loss'], amp)}
    (out/'results.json').write_text(json.dumps(result, indent=2))
    return result
