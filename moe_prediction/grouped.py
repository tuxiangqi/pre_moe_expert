"""One input stream, independent trainable models, optimizers and metrics."""
import json
from copy import deepcopy
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .data import RoutingDataset, BlockShuffleSampler, collate, make_splits
from .early_stopping import EarlyStopping
from .evaluator import evaluate_many
from .loss import compute_loss, requires_teacher
from .models import build_model

PROJECT = Path(__file__).resolve().parents[1]


def validate_group(configs):
    """Only combine runs with identical sampling, input and epoch boundaries."""
    if not configs:
        raise ValueError('A group must contain at least one model')
    first = next(iter(configs.values()))
    for config in configs.values(): EarlyStopping(config['training'])
    for name, cfg in configs.items():
        for key in ('seed', 'device', 'data', 'prediction'):
            if cfg[key] != first[key]:
                raise ValueError(f'{name}: incompatible {key}; use a separate group')
        for key in ('batch_size', 'epochs', 'bf16'):
            if cfg['training'][key] != first['training'][key]:
                raise ValueError(f'{name}: incompatible training.{key}')
        if cfg['training']['optimizer'].lower() != 'adamw':
            raise ValueError('Only AdamW is supported')
        if cfg['training']['scheduler'] not in ('none', 'cosine'):
            raise ValueError('scheduler must be cosine or none')
    return first


def atomic_save(state, path):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def project_output(output):
    path = Path(output)
    path = (PROJECT / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(PROJECT):
        raise ValueError(f'Output must be inside this project: {PROJECT}')
    return path


def run_group(configs, output, resume=False, allow_batch_size_change=False):
    cfg = validate_group(configs)
    print(json.dumps(dict(event='data_runtime', numpy_madvise_hugepage=bool(np._core._multiarray_umath._get_madvise_hugepage()), batch_size=cfg['training']['batch_size'], num_workers=cfg['data']['num_workers'])),flush=True)
    out = project_output(output)
    if out.exists() and any(out.iterdir()) and not resume:
        raise ValueError('Nonempty output; choose a new directory or use --resume')
    if resume and not (out/'last.pt').exists():
        raise ValueError('--resume requires group last.pt')
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg['seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if cfg['device']=='auto' else cfg['device'])
    if device.type == 'cuda': torch.cuda.manual_seed_all(seed)
    amp = cfg['training']['bf16']
    if amp and device.type == 'cuda' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('GPU does not support BF16')
    data, train, pred = cfg['data'], cfg['training'], cfg['prediction']
    splits = make_splits(data['root'], seed, data['split'])
    limit = data.get('max_requests_per_split')
    if limit is not None: splits = {k: v[:limit] for k,v in splits.items()}
    paths = {k: [str(p) for p in v] for k,v in splits.items()}
    datasets = {name: RoutingDataset(v, pred['module'], scheme=pred['scheme'],
                    phase=data['train_phase'] if name=='train' else 'both',
                    sequence_length=data['sequence_length'], max_tokens_per_request=data.get('max_tokens_per_request'),
                    cache_root=data.get('cache_root'),
                    return_teacher_logits=any(requires_teacher(c['loss']) for c in configs.values())) for name,v in splits.items()}
    if not all(len(d) for d in datasets.values()): raise ValueError('Empty split')
    sampler = BlockShuffleSampler(datasets['train'], seed)
    loaders = {name: DataLoader(ds, batch_size=train['batch_size'], sampler=sampler if name=='train' else None,
                    collate_fn=collate, num_workers=data['num_workers'], pin_memory=device.type=='cuda',
                    persistent_workers=data['num_workers']>0,
                    generator=torch.Generator().manual_seed(seed),
                    **({'prefetch_factor':data.get('prefetch_factor',2)} if data['num_workers'] else {}))
               for name, ds in datasets.items()}
    members = {}
    for name, config in configs.items():
        # Equal initial seeds avoid dependence on which model was constructed first.
        torch.manual_seed(seed)
        if device.type=='cuda': torch.cuda.manual_seed_all(seed)
        model = build_model(config['model'], pred['module'], data['model_path']).to(device)
        t = config['training']
        parameters = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(parameters, lr=t['learning_rate'], weight_decay=t['weight_decay']) if parameters else None
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t['epochs']) if t['scheduler']=='cosine' and opt is not None else None
        members[name] = dict(model=model, optimizer=opt, scheduler=sched, best=float('-inf'), early=EarlyStopping(t))
        directory = out/name; directory.mkdir(exist_ok=True)
        (directory/'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
        (directory/'splits.json').write_text(json.dumps(paths, indent=2))
    start = next_batch = resume_samples = 0
    prior_tokens = 0; prior_totals = {n:0.0 for n in members}
    if resume:
        ckpt = torch.load(out/'last.pt', map_location=device, weights_only=False)
        saved_configs = deepcopy(ckpt['configs'])
        if allow_batch_size_change and saved_configs.keys() == configs.keys():
            for name in configs:
                saved_configs[name]['training']['batch_size'] = configs[name]['training']['batch_size']
                # Worker/prefetch counts only affect loading, not samples or labels.
                for key in ('num_workers', 'prefetch_factor'):
                    if key in configs[name]['data']:
                        saved_configs[name]['data'][key] = configs[name]['data'][key]
                    else:
                        saved_configs[name]['data'].pop(key, None)
        if saved_configs != configs or ckpt['splits'] != paths:
            raise ValueError('Resume configs or splits changed')
        old_batch = next(iter(ckpt['configs'].values()))['training']['batch_size']
        resume_samples = ckpt.get('next_sample', ckpt['next_batch'] * old_batch)
        if old_batch != train['batch_size']:
            print(json.dumps(dict(event='resume_batch_size_change', old_batch_size=old_batch,
                                  new_batch_size=train['batch_size'], next_sample=resume_samples)),flush=True)
        for name, member in members.items():
            saved = ckpt['members'][name]
            for key in ('model','optimizer'):
                if member[key] is not None: member[key].load_state_dict(saved[key])
            if member['scheduler']: member['scheduler'].load_state_dict(saved['scheduler'])
            member['best'] = saved['best']
            if 'early_stopping' in saved: member['early'].load_state_dict(saved['early_stopping'])
        start, next_batch = ckpt['epoch'], ckpt['next_batch']
        prior_tokens, prior_totals = ckpt['tokens'], ckpt['totals']
        random.setstate(ckpt['rng_python']); np.random.set_state(ckpt['rng_numpy'])
        torch.set_rng_state(ckpt['rng_torch'].cpu())
        if device.type=='cuda': torch.cuda.set_rng_state_all([state.cpu() for state in ckpt['rng_cuda']])
    (out/'group.yaml').write_text(yaml.safe_dump(configs, sort_keys=False))

    def checkpoint(epoch, batch, tokens, totals, next_sample=0):
        atomic_save(dict(epoch=epoch, next_batch=batch, next_sample=next_sample, tokens=tokens,
            totals={n:float(v) for n,v in totals.items()}, configs=configs, splits=paths,
            members={n:dict(model=m['model'].state_dict(), optimizer=m['optimizer'].state_dict() if m['optimizer'] else None,
                           scheduler=m['scheduler'].state_dict() if m['scheduler'] else None, best=m['best'], early_stopping=m['early'].state_dict()) for n,m in members.items()},
            rng_python=random.getstate(), rng_numpy=np.random.get_state(), rng_torch=torch.get_rng_state(),
            rng_cuda=torch.cuda.get_rng_state_all() if device.type=='cuda' else None), out/'last.pt')

    # Frozen-only groups have no training pass and are evaluated exactly once.
    if not any(m['optimizer'] for m in members.values()):
        initial = evaluate_many({n:(m['model'],configs[n]['loss']) for n,m in members.items()},loaders['val'],device,amp)
        for name,m in members.items():
            atomic_save(dict(model=m['model'].state_dict(),config=configs[name],epoch=0,best=initial[name]['decode']['recall_at_8']),out/name/'best.pt')
        start = train['epochs']
    for epoch in range(start, train['epochs']):
        if not any(m['optimizer'] is not None and not m['early'].stopped for m in members.values()): break
        sampler.epoch = epoch; sampler.start_index = resume_samples
        samples_processed = resume_samples
        for m in members.values(): m['model'].train()
        totals = {n:torch.tensor(prior_totals[n], device=device) for n in members}
        tokens = prior_tokens
        started = last_log = last_checkpoint = last_end = time.monotonic()
        starting_tokens = tokens; wait = 0.0
        for step, batch in enumerate(loaders['train'], next_batch+1):
            wait += time.monotonic()-last_end
            samples_processed += batch['mask'].shape[0]
            count = int(batch['mask'].sum())
            batch = {k:v.to(device, non_blocking=True) for k,v in batch.items()}
            for name, member in members.items():
                model, opt = member['model'], member['optimizer']
                if opt is None or member['early'].stopped: continue
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    logits = model(batch)
                    if logits.shape != (*batch['mask'].shape, 8, 256):
                        raise ValueError(f'{name}: forward must return [B,T,8,256]')
                    loss = compute_loss(logits, batch, configs[name]['loss'])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), configs[name]['training']['gradient_clip'])
                opt.step(); totals[name] += loss.detach()*count
                del logits, loss
            tokens += count; now = time.monotonic()
            if now-last_log >= train.get('log_interval_seconds',60):
                print(json.dumps(dict(event='group_progress', epoch=epoch+1, step=step, tokens=tokens,
                    input_tokens_per_second=(tokens-starting_tokens)/(now-started),
                    loader_wait_fraction=wait/(now-started),
                    models={n:dict(train_loss=(v/tokens).item() if members[n]['optimizer'] and not members[n]['early'].stopped else None) for n,v in totals.items()})), flush=True)
                last_log = now
            interval = train.get('checkpoint_interval_seconds',0)
            if interval and now-last_checkpoint>=interval:
                checkpoint(epoch, step, tokens, totals, samples_processed); last_checkpoint=time.monotonic()
            last_end = time.monotonic()
        results = evaluate_many({n:(m['model'],configs[n]['loss']) for n,m in members.items()
                                 if not m['early'].stopped and (m['optimizer'] is not None or m['best']==float('-inf'))}, loaders['val'], device, amp)
        for name, member in members.items():
            if name not in results: continue
            score = results[name]['decode']['recall_at_8']
            if score is None: raise ValueError('Validation has no decode tokens')
            if score>member['best']:
                member['best']=score
                atomic_save(dict(model=member['model'].state_dict(), config=configs[name], epoch=epoch+1, best=score),out/name/'best.pt')
            if member['optimizer'] is not None and member['early'].update(score):
                print(json.dumps(dict(event='early_stop',model=name,epoch=epoch+1,best=member['best'],bad_epochs=member['early'].bad_epochs)),flush=True)
            if member['scheduler']: member['scheduler'].step()
            record=dict(epoch=epoch+1, train_loss=(totals[name]/tokens).item() if member['optimizer'] else None, validation=results[name], lr=member['optimizer'].param_groups[0]['lr'] if member['optimizer'] else None, early_stopping=member['early'].state_dict())
            # Keep epoch records idempotent if interrupted before the group checkpoint.
            metrics = out/name/'metrics.jsonl'
            previous = [json.loads(line) for line in metrics.read_text().splitlines()] if metrics.exists() else []
            previous = [r for r in previous if r['epoch']<epoch+1]+[record]
            temp = metrics.with_suffix('.tmp'); temp.write_text(''.join(json.dumps(r)+'\n' for r in previous)); temp.replace(metrics)
            print(json.dumps(dict(model=name, **record)), flush=True)
        checkpoint(epoch+1,0,0,{n:0.0 for n in members})
        next_batch=prior_tokens=resume_samples=0; prior_totals={n:0.0 for n in members}
    for name, member in members.items():
        member['model'].load_state_dict(torch.load(out/name/'best.pt',map_location=device,weights_only=False)['model'])
    final = {split:evaluate_many({n:(m['model'],configs[n]['loss']) for n,m in members.items()},loaders[key],device,amp)
             for split,key in [('validation','val'),('test','test')]}
    summary = {}
    for name in members:
        result = {split:values[name] for split,values in final.items()}
        (out/name/'results.json').write_text(json.dumps(result,indent=2)); summary[name]=result
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    return summary
