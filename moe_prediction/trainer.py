"""Train independent predictors against one shared input stream."""
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .checkpoints import Progress, restore_progress, save_checkpoint, save_progress
from .data import BlockShuffleSampler, RoutingDataset, collate, make_splits
from .early_stopping import EarlyStopping
from .evaluator import evaluate_many, to_device
from .loss import compute_loss, requires_teacher
from .models import build_model
from .models.features import InputFeatures
from .models.router_history import RouterHistoryPredictor
from .predictions import resolve_prediction
from .run_info import write_run_meta


@dataclass
class Member:
    config: dict
    directory: Path
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: object
    early: EarlyStopping
    best: float = float('-inf')

    @property
    def loss(self):
        return self.config['loss']

    @property
    def schedule_by_step(self):
        return self.config['training']['scheduler'] in ('cosine_steps', 'step_lr')

    def state_dict(self):
        return {
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict() if self.scheduler else None,
            'best': self.best,
            'early_stopping': self.early.state_dict(),
        }

    def restore(self, state):
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        if self.scheduler:
            self.scheduler.load_state_dict(state['scheduler'])
        self.best = state['best']
        if 'early_stopping' in state:
            self.early.load_state_dict(state['early_stopping'])


def seed_all(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)


def build_loaders(cfg, prediction, device, teacher_logits):
    seed, data, training = cfg['seed'], cfg['data'], cfg['training']
    splits = make_splits(data['root'], seed, data['split'])
    limit = data.get('max_requests_per_split')
    options = {
        'module': cfg['prediction']['module'],
        'scheme': cfg['prediction'].get('scheme', 'B'),
        'prediction': prediction,
        'sequence_length': data['sequence_length'],
        'max_tokens_per_request': data.get('max_tokens_per_request'),
        'cache_root': data.get('cache_root'),
        'return_teacher_logits': teacher_logits,
    }
    paths = {name: paths[:limit] for name, paths in splits.items()}
    datasets = {name: RoutingDataset(split, phase=data['train_phase'] if name == 'train' else 'both', **options)
                for name, split in paths.items()}
    if not all(map(len, datasets.values())):
        raise ValueError('Empty train, validation, or test split')
    sampler = BlockShuffleSampler(datasets['train'], seed, training.get('shuffle_block_size', 4096))
    workers = data['num_workers']
    worker_options = {'prefetch_factor': data.get('prefetch_factor', 2)} if workers else {}
    loaders = {
        name: DataLoader(dataset, batch_size=training['batch_size'], sampler=sampler if name == 'train' else None,
                         collate_fn=collate, num_workers=workers, pin_memory=device.type == 'cuda',
                         persistent_workers=workers > 0, generator=torch.Generator().manual_seed(seed),
                         **worker_options)
        for name, dataset in datasets.items()
    }
    return loaders, sampler, {name: [str(path) for path in split] for name, split in paths.items()}


def build_member(cfg, directory, prediction, model_path, device):
    training = cfg['training']
    seed_all(cfg['seed'], device)
    if cfg.get('router_history'):
        model = RouterHistoryPredictor(cfg['model'], prediction, model_path)
    else:
        model = build_model(cfg['model'], prediction or cfg['prediction']['module'], model_path)
    model = model.to(device)
    if training['optimizer'].lower() != 'adamw':
        raise ValueError('Only AdamW is supported')
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=training['learning_rate'], weight_decay=training['weight_decay'],
    )
    schedule = training['scheduler']
    if schedule == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=training['epochs'])
    elif schedule == 'cosine_steps':
        decay_steps = training['decay_steps']
        min_factor = training['min_lr'] / training['learning_rate']
        if decay_steps < 1 or not 0 <= min_factor <= 1:
            raise ValueError('cosine_steps requires positive decay_steps and min_lr within [0, learning_rate]')

        def lr_factor(step):
            fraction = min(step / decay_steps, 1.0)
            return min_factor + (1 - min_factor) * (1 + math.cos(math.pi * fraction)) / 2

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)
    elif schedule == 'step_lr':
        step_size = training['step_size']
        gamma = training['lr_gamma']
        min_factor = training['min_lr'] / training['learning_rate']
        if step_size < 1 or not 0 < gamma < 1 or not 0 <= min_factor <= 1:
            raise ValueError('step_lr requires a positive step_size, 0 < lr_gamma < 1, and a valid min_lr')

        def lr_factor(step):
            return max(min_factor, gamma ** (step // step_size))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)
    elif schedule == 'multistep':
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, training['lr_milestones'], gamma=training['lr_gamma'])
    elif schedule == 'none':
        scheduler = None
    else:
        raise ValueError(f'Unknown scheduler: {schedule}')
    return Member(cfg, directory, model, optimizer, scheduler, EarlyStopping(training))


def train_epoch(active, loader, sampler, progress, features, device, amp, checkpoint):
    training = next(iter(active.values())).config['training']
    sampler.epoch, sampler.start_index = progress.epoch, progress.samples
    totals = {name: torch.tensor((progress.totals or {}).get(name, 0.0), device=device, dtype=torch.float64)
              for name in active}
    for member in active.values():
        member.model.train()
    last_log = last_checkpoint = started = time.monotonic()
    starting_tokens = tokens = progress.tokens
    samples = progress.samples
    loader_wait = 0.0
    last_batch_end = started

    for batch in loader:
        loader_wait += time.monotonic() - last_batch_end
        count = int(batch['mask'].sum())
        samples += batch['mask'].shape[0]
        tokens += count
        batch = features(to_device(batch, device))
        for name, member in active.items():
            member.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                loss = compute_loss(member.model(batch), batch, member.loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(member.model.parameters(), member.config['training']['gradient_clip'])
            member.optimizer.step()
            if member.schedule_by_step:
                member.scheduler.step()
            totals[name] += loss.detach() * count

        now = time.monotonic()
        if now - last_log >= training.get('log_interval_seconds', 60):
            print(json.dumps({
                'event': 'train_progress', 'epoch': progress.epoch + 1, 'samples': samples,
                'tokens_per_second': round((tokens - starting_tokens) / (now - started), 2),
                'loader_wait_seconds': round(loader_wait, 3),
                'loader_wait_fraction': round(loader_wait / (now - started), 4),
                'train_loss': {name: (total / tokens).item() for name, total in totals.items()},
            }), flush=True)
            last_log = now
        interval = training.get('checkpoint_interval_seconds', 0)
        if interval and now - last_checkpoint >= interval:
            checkpoint(Progress(progress.epoch, samples, tokens, {name: total.item() for name, total in totals.items()}))
            last_checkpoint = time.monotonic()
        last_batch_end = time.monotonic()

    return {name: (total / tokens).item() for name, total in totals.items()}


def record_epoch(member, record):
    path = member.directory / 'metrics.jsonl'
    previous = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    records = [item for item in previous if item['epoch'] < record['epoch']] + [record]
    temporary = path.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(item) + '\n' for item in records))
    temporary.replace(path)


def evaluate_split(members, loader, device, amp, features):
    return evaluate_many({name: (member.model, member.loss) for name, member in members.items()},
                         loader, device, amp, features)


def run_models(configs, output, resume=None):
    cfg = next(iter(configs.values()))
    training = cfg['training']
    for name, config in configs.items():
        inputs = ('seed', 'device', 'data', 'prediction', 'model_path', 'router_history')
        if any(config.get(key) != cfg.get(key) for key in inputs):
            raise ValueError(f'{name}: grouped models must share the same input and data settings')
        shared = ('batch_size', 'bf16', 'epochs', 'shuffle_block_size',
                  'log_interval_seconds', 'checkpoint_interval_seconds')
        if any(config['training'].get(key) != training.get(key) for key in shared):
            raise ValueError(f'{name}: grouped models must share the same batching and epoch settings')
    module = cfg['prediction']['module']
    prediction = None if 'scheme' in cfg['prediction'] else resolve_prediction(cfg['prediction'])
    device_name = cfg['device']
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device_name == 'auto' else device_name)
    amp = training['bf16']
    if amp and device.type == 'cuda' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('GPU does not support BF16')

    out = Path(output)
    last_path = out / 'last.pt'
    if not resume and last_path.exists():
        raise ValueError(f'{last_path} already exists; use --resume or a new output directory')
    out.mkdir(parents=True, exist_ok=True)
    loaders, sampler, splits = build_loaders(cfg, prediction, device,
                                             any(requires_teacher(config['loss']) for config in configs.values()))
    model_path = cfg.get('model_path', cfg['data'].get('model_path'))
    features = InputFeatures(prediction, model_path, router_history=cfg.get('router_history', False)).to(device)
    grouped = len(configs) > 1
    members = {name: build_member(config, out / name if grouped else out, prediction, model_path, device)
               for name, config in configs.items()}
    progress = restore_progress(last_path if resume is True else resume, members, splits, device) if resume else Progress()
    for member in members.values():
        member.directory.mkdir(exist_ok=True)
        (member.directory / 'config.yaml').write_text(yaml.safe_dump(member.config, sort_keys=False))
    (out / 'splits.json').write_text(json.dumps(splits, indent=2))
    write_run_meta(out, extra={'prediction': module, 'models': list(members)})

    def checkpoint(state):
        save_progress(last_path, members, splits, state, device)

    while progress.epoch < training['epochs']:
        active = {name: member for name, member in members.items() if not member.early.stopped}
        if not active:
            break
        epoch = progress.epoch + 1
        train_loss = train_epoch(active, loaders['train'], sampler, progress, features, device, amp, checkpoint)
        validation = evaluate_split(active, loaders['val'], device, amp, features)
        test = evaluate_split(active, loaders['test'], device, amp, features)
        for name, member in active.items():
            score = validation[name]['decode']['recall_at_8']
            if score is None:
                raise ValueError('Validation has no decode tokens')
            improved = score > member.best
            if improved:
                member.best = score
            member.early.update(score)
            record = {
                'epoch': epoch, 'train_loss': train_loss[name],
                'lr': member.optimizer.param_groups[0]['lr'],
                'batch_size': training['batch_size'],
                'validation': validation[name], 'test': test[name],
                'best_validation_decode_recall_at_8': member.best,
                'early_stopping': member.early.state_dict(),
            }
            if member.scheduler and not member.schedule_by_step:
                member.scheduler.step()
            if improved:
                save_checkpoint(member.directory / 'best.pt', {
                    **member.state_dict(), 'config': member.config, 'epoch': epoch,
                })
            record_epoch(member, record)
            # Full per-layer results live in metrics.jsonl.
            print(json.dumps({
                'event': 'epoch_end', 'model': name, 'epoch': epoch, 'train_loss': record['train_loss'],
                'val_decode_recall_at_8': score, 'test_decode_recall_at_8': test[name]['decode']['recall_at_8'],
                'early_stopped': member.early.stopped,
            }), flush=True)
        progress = Progress(epoch=epoch)
        checkpoint(progress)

    for member in members.values():
        best = torch.load(member.directory / 'best.pt', map_location='cpu', weights_only=False)
        member.model.load_state_dict(best['model'])
    validation = evaluate_split(members, loaders['val'], device, amp, features)
    test = evaluate_split(members, loaders['test'], device, amp, features)
    results = {}
    for name, member in members.items():
        result = {'validation': validation[name], 'test': test[name]}
        (member.directory / 'results.json').write_text(json.dumps(result, indent=2))
        results[name] = result
    if grouped:
        (out / 'summary.json').write_text(json.dumps(results, indent=2))
    return results


def run(cfg, output, resume=None):
    """Keep the original single-model Python entry point."""
    name = cfg['model_name'] if 'model_name' in cfg else cfg['model']['type']
    return run_models({name: cfg}, output, resume)[name]
