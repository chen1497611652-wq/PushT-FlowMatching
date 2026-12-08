"""Load model-specific YAML with the shared R1 training and evaluation settings."""
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path, seed=None):
    config = yaml.safe_load(Path(path).read_text(encoding='utf-8-sig'))
    common = yaml.safe_load((ROOT / 'configs/r1.yaml').read_text(encoding='utf-8'))
    seed = config['default_seed'] if seed is None else seed
    if seed not in config['seeds']:
        raise ValueError(f"Available training seeds for {config['name']}: {list(config['seeds'])}")
    return {**common, **config, 'seed': seed, 'initialization': config['seeds'][seed]}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()
