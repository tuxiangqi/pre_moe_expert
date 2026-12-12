"""Checkpoint the shared epoch cursor and each model's independent state."""
import random
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Progress:
    epoch: int = 0
    samples: int = 0
    tokens: int = 0
    totals: dict | None = None


def save_checkpoint(path, state):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def save_progress(path, members, splits, progress, device):
    save_checkpoint(path, {
        'configs': {name: member.config for name, member in members.items()},
        'members': {name: member.state_dict() for name, member in members.items()},
        'splits': splits,
        'progress': vars(progress),
        'rng_python': random.getstate(),
        'rng_numpy': np.random.get_state(),
        'rng_torch': torch.get_rng_state(),
        'rng_cuda': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
    })


def comparable_configs(configs):
    comparable = {}
    for name, config in configs.items():
        # Recognize resolved configs from before dataset and loss settings were separated.
        data = dict(config['data'])
        legacy_model_path = data.pop('model_path', None)
        model_path = config.get('model_path', legacy_model_path)
        for key in ('max_requests_per_split', 'max_tokens_per_request'):
            if data.get(key) is None:
                data.pop(key, None)
        for key in ('num_workers', 'prefetch_factor'):
            data.pop(key, None)
        training = dict(config['training'])
        if training['scheduler'] != 'multistep':
            training.pop('lr_milestones', None)
        if training['scheduler'] not in ('multistep', 'step_lr'):
            training.pop('lr_gamma', None)
        loss = dict(config['loss'])
        if 'terms' not in loss and loss['type'] != 'bce_ranking_ce':
            loss.pop('ce_weight', None)
        comparable[name] = dict(config, data=data, model_path=model_path, training=training, loss=loss)
    return comparable


def restore_progress(path, members, splits, device):
    state = torch.load(path, map_location='cpu', weights_only=False)
    configs = {name: member.config for name, member in members.items()}
    if 'progress' in state:
        saved_configs, saved_members = state['configs'], state['members']
        progress = Progress(**state['progress'])
    else:
        # Checkpoints written by the original single-model entry point.
        name = next(iter(members))
        saved_configs, saved_members = {name: state['config']}, {name: state}
        progress = Progress(epoch=state['epoch'] + 1)
        if state.get('in_epoch'):
            progress = Progress(
                epoch=state['epoch'],
                samples=state['next_batch'] * state['config']['training']['batch_size'],
                tokens=state['epoch_tokens'],
                totals={name: state['epoch_total_loss']},
            )
    if comparable_configs(saved_configs) != comparable_configs(configs) or state['splits'] != splits:
        raise ValueError('Resume configs or request splits changed')
    for name, member in members.items():
        member.restore(saved_members[name])
    random.setstate(state['rng_python'])
    np.random.set_state(state['rng_numpy'])
    torch.set_rng_state(state['rng_torch'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state_all(state['rng_cuda'])
    return progress
