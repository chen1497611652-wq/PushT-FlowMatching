"""Check imports, CPU forward, Euler sampling and optionally archived checkpoints."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from src.config import ROOT, load_config, read_json
from src.data import make_datasets
from src.models import NORMALIZATION, build_policy, load_checkpoint, tensor_sha256
from src.statistics import summarize
from src.training import flow_loss


ARCHITECTURES = {'Official-MLP-8L': 'official_mlp_8l', 'OutputOrth-G2': 'outputorth_g2',
                 'E1-8L': 'e1_8l', 'R1-Plain-MLP': 'r1_plain_mlp'}


def smoke_forward(model):
    model.eval()
    state = torch.tensor([[130., 95., 225., 268., .75], [213., 298., 180., 205., -.3]])
    z = torch.linspace(-1, 1, 32).reshape(2, 8, 2)
    t = torch.tensor([[.2], [.7]])
    with torch.inference_mode():
        assert model(state, z, t).shape == (2, 8, 2)
        assert torch.isfinite(flow_loss(model, state, torch.zeros_like(z), z, t))
        a, b = [model.sample(state, steps=40, generator=torch.Generator().manual_seed(17)) for _ in range(2)]
    assert a.shape == z.shape and torch.isfinite(a).all() and torch.equal(a, b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='Check the R1 split, normalization and initial tensor hashes.')
    parser.add_argument('--archive-root', type=Path, help='Read the original research archive for strict weight-load checks.')
    args = parser.parse_args()
    torch.set_num_threads(1)
    core = ROOT / 'results/evidence/official_comparison'
    reference = read_json(core / 'data_fingerprint.json')
    protocol = read_json(core / 'protocol.json')
    result = summarize(read_json(core / 'episodes.json'), protocol)['aggregate']
    assert [result['metrics'][m]['successes'] for m in list(ARCHITECTURES)[:3]] == [8, 49, 60]
    expected = {'OutputOrth-G2 minus Official-MLP-8L': (41, [31, 51]),
                'E1-8L minus Official-MLP-8L': (52, [39, 65]), 'E1-8L minus OutputOrth-G2': (11, [-2, 24])}
    for name, (diff, ci) in expected.items():
        row = result['paired'][name]
        np.testing.assert_allclose(row['delta'] * 120, diff)
        np.testing.assert_allclose(np.array(row['ci95']) * 120, ci)
    for noise, digest in protocol['initial_cpu_noise_sha256'].items():
        generator = torch.Generator().manual_seed(int(noise))
        sample = torch.randn((1, protocol['environment']['horizon'], 2), dtype=torch.float32, generator=generator)
        assert hashlib.sha256(sample.numpy().astype('<f4', copy=False).tobytes()).hexdigest() == digest
    print('Archived statistics match: 8/120, 49/120, 60/120 and all three intervals.')

    for name, stem in ARCHITECTURES.items():
        path = ROOT / 'configs' / f'{stem}.yaml'
        for seed in load_config(path)['seeds']:
            cfg = load_config(path, seed)
            model = build_policy(cfg)
            if args.data:
                data, _ = make_datasets(cfg, args.data)
                for key, value in zip(NORMALIZATION, data.normalization_stats(), strict=True):
                    assert value.tolist() == reference['normalization'][key], key
                    getattr(model, key).copy_(value)
                expected_hash = cfg['initialization'].get('initial_sha256')
                if expected_hash:
                    assert tensor_sha256(model) == expected_hash, name
            smoke_forward(model)
            print(f'{name} seed {seed}: CPU forward + repeatable Euler 40 passed.')
    if args.archive_root:
        for item in read_json(ROOT / 'results/checkpoints.json'):
            cfg = load_config(ROOT / 'configs' / f"{ARCHITECTURES[item['model']]}.yaml", item['train_seed'])
            model, info = load_checkpoint(cfg, args.archive_root / item['archive'], item['sha256'])
            assert (info['epoch'], info['weight_type'], info['optimizer_updates']) == (80, 'ema', 54400)
            smoke_forward(model)
            print(f"{item['filename']}: archive SHA-256, strict load and CPU sample passed.")


if __name__ == '__main__':
    main()
