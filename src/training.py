"""Shared R1 velocity objective, fixed validation draws and CUDA training loop."""
from copy import deepcopy
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from .config import write_json
from .data import make_datasets
from .models import NORMALIZATION, build_policy, tensor_sha256


def draws(size, horizon, device, noise, time):
    z = torch.randn((size, horizon, 2), device=device, dtype=torch.float32, generator=noise)
    t = torch.rand((size, 1), device=device, dtype=torch.float32, generator=time)
    return z, t


def flow_loss(model, states, actions, z, t):
    a = (actions - model.action_mean) / model.action_std
    t_block = t.unsqueeze(-1)
    x_t = (1 - t_block) * z + t_block * a
    return (model(states, x_t, t) - (a - z)).square().mean()


class EMA:
    def __init__(self, model, decay, model_weight):
        self.model = deepcopy(model).requires_grad_(False).eval()
        self.decay = decay
        self.model_weight = model_weight
        self.average = list(self.model.parameters())
        self.current = list(model.parameters())
        self.updates = 0

    @torch.no_grad()
    def update(self):
        torch._foreach_mul_(self.average, self.decay)
        torch._foreach_add_(self.average, self.current, alpha=self.model_weight)
        self.updates += 1


def materialize(dataset, device):
    batches = list(DataLoader(dataset, batch_size=1024, shuffle=False, num_workers=0))
    return tuple(torch.cat(column).to(device) for column in zip(*batches, strict=True))


def validation_batches(dataset, batch_size, horizon, device, seed):
    states, actions = materialize(dataset, device)
    rng = torch.Generator(device=device).manual_seed(seed)
    return [(s, a, *draws(len(s), horizon, device, rng, rng))
            for s, a in zip(states.split(batch_size), actions.split(batch_size), strict=True)]


@torch.inference_mode()
def validation_loss(model, batches):
    model.eval()
    losses = torch.stack([flow_loss(model, *batch) for batch in batches])
    sizes = torch.tensor([len(batch[0]) for batch in batches], device=losses.device, dtype=torch.float32)
    return ((losses * sizes).sum() / sizes.sum()).item()


def save_checkpoint(path, config, policy, epoch, kind, updates, validation):
    payload = dict(model_variant=config['checkpoint_tag'], train_seed=config['seed'], epoch=epoch,
                   weight_type=kind, model_state_dict=policy.state_dict(), optimizer_updates=updates,
                   ema_updates=updates, val_velocity_mse=validation, public_config=config)
    with path.open('xb') as stream:
        torch.save(payload, stream)


def train(config, output, dataset_path=None):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if not torch.cuda.is_available():
        raise RuntimeError('The R1 training protocol requires CUDA.')
    device = 'cuda'
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    settings, init = config['training'], config['initialization']
    seed, horizon = config['seed'], config['evaluation']['horizon']
    data, val = make_datasets(config, dataset_path)
    model = build_policy(config)
    for name, value in zip(NORMALIZATION, data.normalization_stats(), strict=True):
        getattr(model, name).copy_(value)
    initial = tensor_sha256(model)
    if 'initial_sha256' in init and initial != init['initial_sha256']:
        raise RuntimeError(f'Initialization differs from the archive: {initial}')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'config.json', dict(config=config, initial_model_sha256=initial))

    model.to(device)
    ema = EMA(model, settings['ema_decay'], settings['ema_model_weight'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], betas=tuple(settings['betas']),
                                  eps=settings['eps'], weight_decay=settings['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings['updates'], eta_min=0)
    states, actions = materialize(data, device)
    batch_size = settings['batch_size']
    batches = validation_batches(val, batch_size, horizon, device, settings['validation_seed'])
    shuffle = torch.Generator().manual_seed(seed * 1000 + 1)
    loader = DataLoader(range(len(data)), batch_size=batch_size, shuffle=True, generator=shuffle,
                        drop_last=False, num_workers=0)
    if len(loader) != settings['steps_per_epoch'] or len(loader) * settings['epochs'] != settings['updates']:
        raise ValueError('Batch count or update budget differs from the configured R1 run.')
    noise = torch.Generator(device=device).manual_seed(seed * 1000 + 2)
    time = torch.Generator(device=device).manual_seed(seed * 1000 + 3)
    params = list(model.parameters())
    scalar = set(model.network.scalar_output.parameters()) if model.kind == 'official' else set()
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]), (output / 'epochs.jsonl').open('x') as log:
        if 'dropout_seed' in init:
            dropout = torch.Generator(device=device).manual_seed(init['dropout_seed'])
            torch.cuda.set_rng_state(dropout.get_state())
        for epoch in range(1, settings['epochs'] + 1):
            model.train()
            total = 0.0
            for indices in loader:
                size = len(indices)
                idx = indices.to(device)
                z, t = draws(size, horizon, device, noise, time)
                optimizer.zero_grad(set_to_none=True)
                loss = flow_loss(model, states[idx], actions[idx], z, t)
                loss.backward()
                if any((p.grad is None) != (p in scalar) for p in params):
                    raise RuntimeError('Gradient availability differs from the velocity objective.')
                torch.nn.utils.clip_grad_norm_(params, settings['gradient_clip'], error_if_nonfinite=True)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss.')
                optimizer.step()
                ema.update()
                scheduler.step()
                total += loss.item() * size
            raw, averaged = validation_loss(model, batches), validation_loss(ema.model, batches)
            row = dict(epoch=epoch, optimizer_updates=ema.updates, train_mse=total / len(data),
                       validation_raw_mse=raw, validation_ema_mse=averaged,
                       allocated_peak_bytes=torch.cuda.max_memory_allocated(), elapsed_seconds=perf_counter() - started)
            log.write(json.dumps(row, allow_nan=False) + '\n')
            log.flush()
            print(json.dumps(row, allow_nan=False), flush=True)
            if epoch in settings['save_epochs']:
                save_checkpoint(output / f'epoch_{epoch}_raw.pt', config, model, epoch, 'raw', ema.updates, raw)
                save_checkpoint(output / f'epoch_{epoch}_ema.pt', config, ema.model, epoch, 'ema', ema.updates, averaged)
