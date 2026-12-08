"""Checkpoint-compatible PushT MLPs. See NOTICE.md for the upstream MIT notice."""
from collections import OrderedDict
import hashlib

import torch
from torch import nn

from .config import sha256
from .sampling import sample_euler


NORMALIZATION = ('state_mean', 'state_std', 'action_mean', 'action_std')


def encode_time(time, frequencies):
    angles = time * frequencies
    return torch.cat((angles.sin(), angles.cos()), dim=-1)


def orthogonal_linear(layer, gain):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)


class ResidualBlock(nn.Module):
    """Much Ado two-LayerNorm residual block, with identity slots for local variants."""

    def __init__(self, width, expansion, dropout, gain=1.0):
        super().__init__()
        expanded = width * expansion
        self.norm1 = nn.LayerNorm(width)
        self.linear1 = nn.Linear(width, expanded)
        self.activation = nn.GELU()
        self.dropout1 = nn.Dropout(dropout) if dropout else nn.Identity()
        self.norm2 = nn.LayerNorm(expanded)
        self.linear2 = nn.Linear(expanded, width)
        self.dropout2 = nn.Dropout(dropout) if dropout else nn.Identity()
        orthogonal_linear(self.linear1, gain)
        orthogonal_linear(self.linear2, gain)

    def forward(self, features):
        hidden = self.dropout1(self.activation(self.linear1(self.norm1(features))))
        return self.dropout2(self.linear2(self.norm2(hidden))) + features


class OfficialMLP(nn.Module):
    """Local velocity adapter uses only the main head and queries at s=t."""

    def __init__(self, spec, action_size):
        super().__init__()
        width, time_dim = spec['width'], spec['time_dim']
        gain = spec['orthogonal_gain']
        self.register_buffer('frequencies', torch.linspace(0, spec['max_frequency'], time_dim // 2))
        self.input_proj = nn.Linear(action_size + 2 * time_dim + 5, width)
        self.input_norm = nn.LayerNorm(width)
        self.input_activation = nn.GELU()
        self.residual_blocks = nn.ModuleList(
            ResidualBlock(width, spec['expansion'], spec['dropout'], gain) for _ in range(spec['blocks'])
        )
        self.final_norm = nn.LayerNorm(width)
        self.main_output = nn.Linear(width, action_size)
        self.scalar_output = nn.Linear(width, 1)
        orthogonal_linear(self.input_proj, gain)
        orthogonal_linear(self.main_output, gain)
        nn.init.zeros_(self.scalar_output.weight)
        nn.init.zeros_(self.scalar_output.bias)

    def forward(self, actions, s, t, condition):
        inputs = torch.cat((actions.flatten(1), encode_time(s.unsqueeze(-1), self.frequencies),
                            encode_time(t.unsqueeze(-1), self.frequencies), condition.flatten(1)), dim=-1)
        hidden = self.input_activation(self.input_norm(self.input_proj(inputs)))
        for block in self.residual_blocks:
            hidden = block(hidden)
        hidden = self.final_norm(hidden)
        return self.main_output(hidden).reshape_as(actions), self.scalar_output(hidden)


def local_network(spec, init, action_size, e1):
    width = spec['width']
    plain = spec['kind'] == 'plain'
    # Recreate the historical plain-MLP constructor RNG before replacing its input layer.
    layers = [nn.Linear(5 + action_size + 1, width), nn.SiLU()]
    for _ in range((spec['blocks'] if plain else 4) - 1):
        layers.extend((nn.Linear(width, width), nn.SiLU()))
    layers.append(nn.Linear(width, action_size))
    log_dim = 32 if e1 else spec['time_dim']
    with torch.random.fork_rng(devices=[]):
        projection = nn.Linear(5 + action_size + log_dim, width)
    if plain:
        return nn.Sequential(projection, *layers[1:])

    blocks = [(str(i + 1), ResidualBlock(width, spec['expansion'], spec['dropout'])) for i in range(4)]
    for i, seed in enumerate(init['extra_block_seeds'], start=5):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            blocks.append((f'added{i}', ResidualBlock(width, spec['expansion'], spec['dropout'])))
    head = layers[-1]
    generator = torch.Generator(device='cpu').manual_seed(init['output_seed'])
    nn.init.orthogonal_(head.weight, gain=init['output_gain'], generator=generator)
    if e1:
        projection = map_e1_projection(projection, spec, init, action_size)
    return nn.Sequential(OrderedDict([('0', projection), *blocks, ('5', head)]))


def map_e1_projection(old, spec, init, action_size):
    dim, width = spec['time_dim'], spec['width']
    grid = torch.linspace(0, 1, init['mapping_grid_size'], dtype=torch.float64).unsqueeze(1)
    linear = torch.linspace(0, spec['max_frequency'], dim // 2, dtype=torch.float32)
    logged = torch.logspace(0, 2, 16)
    official = encode_time(grid, linear.double())
    g2 = encode_time(grid, 2 * torch.pi * logged.double())
    gram = (official.T @ official) / len(grid)
    ridge = init['mapping_ridge'] * torch.eye(dim, dtype=gram.dtype)
    mapping = torch.linalg.solve(gram + ridge, (official.T @ g2) / len(grid))
    projection = nn.Linear(5 + action_size + 2 * dim, width, device='meta', dtype=old.weight.dtype)
    projection.to_empty(device='cpu')
    boundary = 5 + action_size
    with torch.no_grad():
        mapped = (old.weight[:, boundary:].double() @ mapping.T) / 2
        projection.weight.copy_(torch.cat((old.weight[:, 5:boundary], mapped, mapped, old.weight[:, :5]), dim=1))
        projection.bias.copy_(old.bias)
    return projection


class Policy(nn.Module):
    sample = sample_euler

    def __init__(self, config):
        super().__init__()
        spec, init = config['model'], config['initialization']
        self.horizon = config['evaluation']['horizon']
        self.kind = spec['kind']
        if self.kind in ('plain', 'outputorth'):
            self.register_buffer('time_frequencies', torch.logspace(0, 2, spec['time_dim'] // 2))
        self.register_buffer('state_mean', torch.zeros(5))
        self.register_buffer('state_std', torch.ones(5))
        self.register_buffer('action_mean', torch.zeros(2))
        self.register_buffer('action_std', torch.ones(2))
        if self.kind == 'e1_st':
            self.register_buffer('time_frequencies', torch.linspace(0, spec['max_frequency'], spec['time_dim'] // 2))
        action_size = 2 * self.horizon
        self.network = (OfficialMLP(spec, action_size) if self.kind == 'official'
                        else local_network(spec, init, action_size, e1=self.kind == 'e1_st'))

    def forward(self, states, x_t, t):
        state = (states - self.state_mean) / self.state_std
        if self.kind == 'official':
            time = t.squeeze(-1)
            return self.network(x_t, time, time, state)[0]
        if self.kind == 'e1_st':
            time = encode_time(t, self.time_frequencies)
            features = torch.cat((x_t.flatten(1), time, time, state), dim=1)
        else:
            angles = 2 * torch.pi * t * self.time_frequencies
            features = torch.cat((state, x_t.flatten(1), angles.sin(), angles.cos()), dim=1)
        return self.network(features).reshape_as(x_t)


def build_policy(config):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config['seed'])
        model = Policy(config)
    if sum(p.numel() for p in model.parameters()) != config['model']['parameters']:
        raise ValueError('Model configuration has an unexpected parameter count.')
    return model


def load_checkpoint(config, path, expected_sha256=None):
    if expected_sha256 and sha256(path) != expected_sha256:
        raise ValueError('Checkpoint SHA-256 does not match the selected artifact.')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    identity = checkpoint.get('model_variant'), checkpoint.get('train_seed')
    if identity != (config['checkpoint_tag'], config['seed']):
        raise ValueError(f'Checkpoint model or training seed does not match config: {identity}')
    model = build_policy(config)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    return model.eval(), checkpoint


def tensor_sha256(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode() + b'\0')
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
