"""PushT Zarr state/action windows, with demonstration-level splitting first."""
import numpy as np
import torch
import zarr
from torch.utils.data import Dataset

from .config import ROOT


class PushTWindowDataset(Dataset):
    def __init__(self, states, actions, episode_ends, episode_ids, horizon):
        self.states = states
        self.actions = actions
        self.episode_ids = tuple(episode_ids)
        self.horizon = horizon
        self.window_starts = []
        episode_starts = np.concatenate(([0], episode_ends[:-1]))
        for episode_id in self.episode_ids:
            start = int(episode_starts[episode_id])
            end = int(episode_ends[episode_id])
            self.window_starts.extend(range(start, end - horizon + 1))

    def __len__(self):
        return len(self.window_starts)

    def __getitem__(self, index):
        start = self.window_starts[index]
        return self.states[start], self.actions[start:start + self.horizon]

    def normalization_stats(self):
        starts = torch.tensor(self.window_starts, dtype=torch.long)
        states = self.states[starts]
        action_rows = starts[:, None] + torch.arange(self.horizon)
        actions = self.actions[action_rows].reshape(-1, 2)
        return (states.mean(dim=0), states.std(dim=0, unbiased=False).clamp_min(1e-6),
                actions.mean(dim=0), actions.std(dim=0, unbiased=False).clamp_min(1e-6))


def make_datasets(config, path=None):
    spec = config['data']
    path = path if path is not None else ROOT / spec['path']
    horizon = config['evaluation']['horizon']
    fraction = spec['validation_fraction']
    if horizon < 1 or not 0 < fraction < 1:
        raise ValueError('Expected positive horizon and validation fraction in (0, 1).')
    root = zarr.open_group(str(path), mode='r')
    states = torch.from_numpy(root['data/state'][:]).float()
    actions = torch.from_numpy(root['data/action'][:]).float()
    ends = root['meta/episode_ends'][:]
    if ends.ndim != 1 or len(ends) < 2 or not np.all(np.diff(ends.astype(np.int64), prepend=0) > 0):
        raise ValueError('Expected strictly increasing demonstration boundaries.')
    if states.shape != (int(ends[-1]), 5) or actions.shape != (int(ends[-1]), 2):
        raise ValueError('Expected aligned PushT state and action arrays.')
    order = np.random.default_rng(spec['split_seed']).permutation(len(ends))
    n_val = min(len(ends) - 1, max(1, round(len(ends) * fraction)))
    train = PushTWindowDataset(states, actions, ends, order[n_val:].tolist(), horizon)
    val = PushTWindowDataset(states, actions, ends, order[:n_val].tolist(), horizon)
    expected = tuple(spec[k] for k in ('train_episodes', 'validation_episodes', 'train_windows', 'validation_windows'))
    if (len(train.episode_ids), len(val.episode_ids), len(train), len(val)) != expected:
        raise ValueError(f'Dataset split differs from the R1 archive. Expected {expected}.')
    return train, val
