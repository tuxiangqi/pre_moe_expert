"""Train independent predictors against one shared input stream."""
import gc
import json
import math
import random
import signal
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
from .predictions import resolve_prediction, with_model_metadata
from .run_info import write_run_meta
from .spec_verify import resolve_spec_verify_config


def unwrap_model(model):
    """Return the underlying nn.Module when wrapped by torch.compile."""
    return getattr(model, '_orig_mod', model)


class _GracefulStopRequested(Exception):
    """Internal control-flow signal raised when graceful shutdown is triggered."""


class GracefulStop:
    """Coordinate clean shutdown on SIGTERM/SIGUSR1 or a STOP sentinel file."""

    def __init__(self, stop_paths=(), check_interval_seconds=5.0, install_signals=True):
        self.stop_paths = tuple(Path(p) for p in stop_paths)
        self.check_interval_seconds = float(check_interval_seconds)
        self.requested = False
        self.reason = None
        self._last_file_check = 0.0
        self._prev_handlers = {}
        if install_signals:
            for sig in (signal.SIGTERM, signal.SIGUSR1):
                try:
                    self._prev_handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, self._handle_signal)
                except (ValueError, OSError):
                    pass

    def _handle_signal(self, signum, _frame):
        if not self.requested:
            self.requested = True
            try:
                name = signal.Signals(signum).name
            except ValueError:
                name = str(signum)
            self.reason = f'signal:{name}'

    def should_stop(self, force_file_check=False):
        if self.requested:
            return True
        if not self.stop_paths:
            return False
        now = time.monotonic()
        if not force_file_check and (now - self._last_file_check) < self.check_interval_seconds:
            return False
        self._last_file_check = now
        for path in self.stop_paths:
            if path.exists():
                self.requested = True
                self.reason = f'file:{path}'
                return True
        return False

    def restore(self):
        for sig, prev in self._prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass
        self._prev_handlers.clear()


def _shutdown_loaders(loaders):
    """Explicitly shut down persistent DataLoader worker pools to avoid Lustre D-state hangs."""
    for loader in (loaders or {}).values():
        iterator = getattr(loader, '_iterator', None)
        if iterator is not None and hasattr(iterator, '_shutdown_workers'):
            try:
                iterator._shutdown_workers()
            except Exception:
                pass
            try:
                loader._iterator = None
            except Exception:
                pass
    gc.collect()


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
            'model': unwrap_model(self.model).state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict() if self.scheduler else None,
            'best': self.best,
            'early_stopping': self.early.state_dict(),
        }

    def restore(self, state):
        unwrap_model(self.model).load_state_dict(state['model'])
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


DTYPE_MAP = {
    'bfloat16': torch.bfloat16,
    'bf16': torch.bfloat16,
    'float16': torch.float16,
    'fp16': torch.float16,
    'float32': torch.float32,
    'fp32': torch.float32,
}


def resolve_amp_dtype(training):
    name = str(training.get('amp_dtype', 'bfloat16')).lower()
    if name not in ('bfloat16', 'bf16', 'float16', 'fp16'):
        raise ValueError(f'Unsupported amp_dtype: {name!r} (use bfloat16 or float16)')
    return DTYPE_MAP[name]


def weights_for_save(model, save_dtype):
    state = unwrap_model(model).state_dict()
    if save_dtype is None:
        return state
    name = str(save_dtype).lower()
    if name not in DTYPE_MAP:
        raise ValueError(f'Unsupported save_best_dtype: {save_dtype!r}')
    target_dtype = DTYPE_MAP[name]
    return {
        k: (v.detach().to('cpu', dtype=target_dtype) if v.is_floating_point() else v.detach().cpu())
        for k, v in state.items()
    }


def model_size_summary(model):
    raw = unwrap_model(model)
    total_params = sum(p.numel() for p in raw.parameters())
    trainable_params = sum(p.numel() for p in raw.parameters() if p.requires_grad)
    buffer_params = sum(b.numel() for b in raw.buffers())
    all_params = total_params + buffer_params
    return {
        'trainable_params': trainable_params,
        'buffer_params': buffer_params,
        'total_params': all_params,
        'fp32_mb': round(all_params * 4 / (1024 * 1024), 3),
        'half_mb': round(all_params * 2 / (1024 * 1024), 3),
    }


def resolve_eval_ks(training, top_k):
    raw_ks = training.get('eval_ks')
    ks = [int(k) for k in raw_ks] if raw_ks is not None else [int(top_k)]
    metric = str(training.get('selection_metric', f'recall_at_{top_k}'))
    if '_at_' in metric:
        try:
            ks.append(int(metric.rsplit('_at_', 1)[1]))
        except ValueError:
            pass
    return sorted(set(ks)), metric


def resolve_compile_mode(training, device, multi_stream=False):
    raw = training.get('compile', False)
    if not raw or device.type != 'cuda' or not hasattr(torch, 'compile'):
        return None
    mode = str(training.get('compile_mode', 'default')) if isinstance(raw, bool) else str(raw)
    if multi_stream and mode in ('reduce-overhead', 'max-autotune'):
        # CUDA Graphs in reduce-overhead/max-autotune conflict with dynamic multi-stream overlap.
        return 'default'
    return mode


def _step_member(member, batch, device, amp, amp_dtype, use_scaler, scaler):
    member.optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
        loss = compute_loss(member.model(batch), batch, member.loss)
    if use_scaler:
        scaler.scale(loss).backward()
        scaler.unscale_(member.optimizer)
        torch.nn.utils.clip_grad_norm_(member.model.parameters(), member.config['training']['gradient_clip'])
        scaler.step(member.optimizer)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(member.model.parameters(), member.config['training']['gradient_clip'])
        member.optimizer.step()
    if member.schedule_by_step:
        member.scheduler.step()
    return loss.detach()


def train_epoch(active, loader, sampler, progress, features, device, amp, checkpoint,
                amp_dtype=torch.bfloat16, scaler=None, multi_stream=False, stop=None):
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
    use_scaler = scaler is not None and scaler.is_enabled()
    use_multi_stream = bool(multi_stream and device.type == 'cuda' and len(active) > 1 and not use_scaler)
    streams = {name: torch.cuda.Stream(device=device) for name in active} if use_multi_stream else None

    for batch in loader:
        if stop is not None and stop.should_stop():
            checkpoint(Progress(progress.epoch, samples, tokens, {name: total.item() for name, total in totals.items()}))
            print(json.dumps({
                'event': 'graceful_stop', 'reason': stop.reason,
                'epoch': progress.epoch + 1, 'samples': samples, 'tokens': tokens,
            }), flush=True)
            raise _GracefulStopRequested(stop.reason)
        loader_wait += time.monotonic() - last_batch_end
        samples += batch['mask'].shape[0]
        batch = features(to_device(batch, device))
        count = int(batch['mask'].sum())
        if count == 0:
            last_batch_end = time.monotonic()
            continue
        tokens += count
        if use_multi_stream:
            main_stream = torch.cuda.current_stream(device)
            ready = torch.cuda.Event()
            ready.record(main_stream)
            for name, member in active.items():
                stream = streams[name]
                stream.wait_event(ready)
                for value in batch.values():
                    if torch.is_tensor(value):
                        value.record_stream(stream)
                with torch.cuda.stream(stream):
                    loss = _step_member(member, batch, device, amp, amp_dtype, False, None)
                    totals[name] += loss * count
            for stream in streams.values():
                main_stream.wait_stream(stream)
        else:
            for name, member in active.items():
                loss = _step_member(member, batch, device, amp, amp_dtype, use_scaler, scaler)
                totals[name] += loss * count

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
        if stop is not None and stop.should_stop():
            checkpoint(Progress(progress.epoch, samples, tokens, {name: total.item() for name, total in totals.items()}))
            print(json.dumps({
                'event': 'graceful_stop', 'reason': stop.reason,
                'epoch': progress.epoch + 1, 'samples': samples, 'tokens': tokens,
            }), flush=True)
            raise _GracefulStopRequested(stop.reason)
        last_batch_end = time.monotonic()

    return {name: (total / tokens).item() for name, total in totals.items()}


def record_epoch(member, record):
    path = member.directory / 'metrics.jsonl'
    previous = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    records = [item for item in previous if item['epoch'] < record['epoch']] + [record]
    temporary = path.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(item) + '\n' for item in records))
    temporary.replace(path)


def evaluate_split(members, loader, device, amp, features, eval_ks=(8,), eval_thresholds=(), amp_dtype=torch.bfloat16):
    return evaluate_many({name: (member.model, member.loss) for name, member in members.items()},
                         loader, device, amp, features, eval_ks=eval_ks, eval_thresholds=eval_thresholds, amp_dtype=amp_dtype)


def run_models(configs, output, resume=None):
    cfg = next(iter(configs.values()))
    training = cfg['training']
    for name, config in configs.items():
        inputs = ('seed', 'device', 'data', 'prediction', 'model_path', 'router_history', 'spec_verify')
        if any(config.get(key) != cfg.get(key) for key in inputs):
            raise ValueError(f'{name}: grouped models must share the same input and data settings')
        shared = ('batch_size', 'bf16', 'amp_dtype', 'epochs', 'shuffle_block_size',
                  'log_interval_seconds', 'checkpoint_interval_seconds', 'eval_ks', 'eval_thresholds', 'selection_metric')
        if any(config['training'].get(key) != training.get(key) for key in shared):
            raise ValueError(f'{name}: grouped models must share the same batching and epoch settings')
    module = cfg['prediction']['module']
    prediction = None if 'scheme' in cfg['prediction'] else resolve_prediction(cfg['prediction'])
    device_name = cfg['device']
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device_name == 'auto' else device_name)
    amp = bool(training['bf16'])
    amp_dtype = resolve_amp_dtype(training)
    if amp and device.type == 'cuda' and amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError('GPU does not support BF16')
    scaler = torch.amp.GradScaler('cuda', enabled=(amp and amp_dtype == torch.float16 and device.type == 'cuda'))

    out = Path(output)
    last_path = out / 'last.pt'
    if not resume and last_path.exists():
        raise ValueError(f'{last_path} already exists; use --resume or a new output directory')
    out.mkdir(parents=True, exist_ok=True)
    loaders, sampler, splits = build_loaders(cfg, prediction, device,
                                             any(requires_teacher(config['loss']) for config in configs.values()))
    spec_verify = resolve_spec_verify_config(cfg.get('spec_verify'))
    train_ds = loaders['train'].dataset
    if prediction is not None:
        prediction = with_model_metadata(
            prediction,
            hidden_size=train_ds.hidden_size,
            num_experts=train_ds.num_experts,
            top_k=train_ds.top_k,
            num_model_layers=train_ds.num_layers,
            hc_count=train_ds.hc_count,
            max_draft_len=(spec_verify.max_draft_len if spec_verify is not None else 0),
        )
    eval_ks, selection_metric = resolve_eval_ks(training, train_ds.top_k)
    eval_thresholds = tuple(float(t) for t in (training.get('eval_thresholds') or ()))
    save_best_dtype = training.get('save_best_dtype')
    save_optimizer_in_best = bool(training.get('save_optimizer_in_best', False))
    max_params = training.get('max_params')
    multi_stream = bool(training.get('multi_stream', False))
    compile_mode = resolve_compile_mode(training, device, multi_stream=multi_stream)

    model_path = cfg.get('model_path', cfg['data'].get('model_path'))
    features = InputFeatures(prediction, model_path, router_history=cfg.get('router_history', False), spec_verify=spec_verify).to(device)
    grouped = len(configs) > 1
    members = {name: build_member(config, out / name if grouped else out, prediction, model_path, device)
               for name, config in configs.items()}
    summaries = {name: model_size_summary(member.model) for name, member in members.items()}
    if max_params is not None:
        oversized = {name: s['total_params'] for name, s in summaries.items() if s['total_params'] > int(max_params)}
        if oversized:
            raise ValueError(f'Models exceed max_params={int(max_params)}: {oversized}')
    print(json.dumps({
        'event': 'model_summary',
        'dataset': {
            'num_layers': train_ds.num_layers,
            'num_experts': train_ds.num_experts,
            'top_k': train_ds.top_k,
            'hidden_size': train_ds.hidden_size,
            'hc_count': train_ds.hc_count,
        },
        'eval_ks': eval_ks,
        'selection_metric': selection_metric,
        'save_best_dtype': save_best_dtype or 'float32',
        'multi_stream': bool(multi_stream and device.type == 'cuda' and len(members) > 1 and not scaler.is_enabled()),
        'compile_mode': compile_mode,
        'models': summaries,
    }), flush=True)
    progress = restore_progress(last_path if resume is True else resume, members, splits, device) if resume else Progress()
    if compile_mode is not None:
        for member in members.values():
            member.model = torch.compile(member.model, mode=compile_mode)
    for member in members.values():
        member.directory.mkdir(exist_ok=True)
        (member.directory / 'config.yaml').write_text(yaml.safe_dump(member.config, sort_keys=False))
    (out / 'splits.json').write_text(json.dumps(splits, indent=2))
    run_meta_extra = {'prediction': module, 'models': list(members)}
    if spec_verify is not None:
        run_meta_extra['spec_verify'] = spec_verify.to_metadata()
        torch.save(
            {
                **spec_verify.to_metadata(),
                'hidden_mask': features.hidden_mask.detach().cpu(),
            },
            out / 'shared_spec_masks.pt',
        )
    write_run_meta(out, extra=run_meta_extra)

    def checkpoint(state):
        save_progress(last_path, members, splits, state, device)

    stop = GracefulStop(stop_paths=(out / 'STOP', out.parent / 'STOP'))
    stopped_early = False
    try:
        while progress.epoch < training['epochs']:
            if stop.should_stop(force_file_check=True):
                print(json.dumps({
                    'event': 'graceful_stop', 'reason': stop.reason,
                    'epoch': progress.epoch, 'samples': progress.samples, 'tokens': progress.tokens,
                }), flush=True)
                stopped_early = True
                break
            active = {name: member for name, member in members.items() if not member.early.stopped}
            if not active:
                break
            epoch = progress.epoch + 1
            train_loss = train_epoch(
                active, loaders['train'], sampler, progress, features, device, amp, checkpoint,
                amp_dtype=amp_dtype, scaler=scaler, multi_stream=multi_stream, stop=stop,
            )
            validation = evaluate_split(active, loaders['val'], device, amp, features, eval_ks=eval_ks, eval_thresholds=eval_thresholds, amp_dtype=amp_dtype)
            test = evaluate_split(active, loaders['test'], device, amp, features, eval_ks=eval_ks, eval_thresholds=eval_thresholds, amp_dtype=amp_dtype)
            for name, member in active.items():
                if selection_metric not in validation[name]['decode']:
                    raise ValueError(f'Selection metric {selection_metric!r} missing from validation decode metrics')
                score = validation[name]['decode'][selection_metric]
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
                    f'best_validation_decode_{selection_metric}': member.best,
                    'early_stopping': member.early.state_dict(),
                }
                if selection_metric != 'recall_at_8':
                    record['best_validation_decode_metric'] = member.best
                if member.scheduler and not member.schedule_by_step:
                    member.scheduler.step()
                if improved:
                    best_payload = (
                        {**member.state_dict(), 'model': weights_for_save(member.model, save_best_dtype)}
                        if save_optimizer_in_best
                        else {'model': weights_for_save(member.model, save_best_dtype), 'best': member.best}
                    )
                    best_payload.update({'config': member.config, 'epoch': epoch})
                    save_checkpoint(member.directory / 'best.pt', best_payload)
                record_epoch(member, record)
                # Full per-layer results live in metrics.jsonl.
                epoch_log = {
                    'event': 'epoch_end', 'model': name, 'epoch': epoch, 'train_loss': record['train_loss'],
                    f'val_decode_{selection_metric}': score,
                    f'test_decode_{selection_metric}': test[name]['decode'][selection_metric],
                    'early_stopped': member.early.stopped,
                }
                if 'by_draft_len' in validation[name]:
                    epoch_log['val_decode_by_len'] = {
                        dl: round(v['decode'][selection_metric], 5)
                        for dl, v in validation[name]['by_draft_len'].items()
                        if v['decode'].get(selection_metric) is not None
                    }
                    union_key = selection_metric if selection_metric.startswith('union_') else f'union_{selection_metric}'
                    epoch_log['val_decode_union_by_len'] = {
                        dl: round(v['decode'][union_key], 5)
                        for dl, v in validation[name]['by_draft_len'].items()
                        if v['decode'].get(union_key) is not None
                    }
                print(json.dumps(epoch_log), flush=True)
            progress = Progress(epoch=epoch)
            checkpoint(progress)
    except _GracefulStopRequested:
        stopped_early = True
    finally:
        stop.restore()
        if stopped_early:
            _shutdown_loaders(loaders)

    if stopped_early:
        return {}

    try:
        for member in members.values():
            best = torch.load(member.directory / 'best.pt', map_location='cpu', weights_only=False)
            unwrap_model(member.model).load_state_dict(best['model'])
        validation = evaluate_split(members, loaders['val'], device, amp, features, eval_ks=eval_ks, eval_thresholds=eval_thresholds, amp_dtype=amp_dtype)
        test = evaluate_split(members, loaders['test'], device, amp, features, eval_ks=eval_ks, eval_thresholds=eval_thresholds, amp_dtype=amp_dtype)
        results = {}
        for name, member in members.items():
            result = {'validation': validation[name], 'test': test[name]}
            (member.directory / 'results.json').write_text(json.dumps(result, indent=2))
            results[name] = result
        if grouped:
            (out / 'summary.json').write_text(json.dumps(results, indent=2))
        return results
    finally:
        _shutdown_loaders(loaders)


def run(cfg, output, resume=None):
    """Keep the original single-model Python entry point."""
    name = cfg['model_name'] if 'model_name' in cfg else cfg['model']['type']
    return run_models({name: cfg}, output, resume)[name]
