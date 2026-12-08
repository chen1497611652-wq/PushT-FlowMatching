"""Read-only closed-loop statistics and stratified, paired cluster Bootstrap."""
from itertools import combinations

import numpy as np


ORDER = ('Official-MLP-8L', 'OutputOrth-G2', 'E1-8L')


def episode_metrics(rows, threshold):
    peaks = np.asarray([r['peak_coverage'] for r in rows])
    ends = np.asarray([r['final_coverage'] for r in rows])
    if not np.isfinite(peaks).all() or not np.isfinite(ends).all() or np.any(ends > peaks + 1e-12):
        raise ValueError('Invalid episode coverage.')
    n = len(rows)
    successes = int((peaks > threshold).sum())
    reached_80 = int((peaks >= .80).sum())
    near = int((peaks >= .90).sum())
    return dict(episodes=n, successes=successes, success_rate=successes / n,
                reached_50=int((peaks >= .5).sum()), reached_80=reached_80, reached_90=near,
                conversion_80=successes / reached_80 if reached_80 else None,
                conversion_90=successes / near if near else None,
                mean_peak=float(peaks.mean()), mean_drop=float((peaks - ends).mean()))


def validate_records(models, protocol):
    groups = {batch: [tuple(k) for k in pairs] for batch, pairs in protocol['pairs'].items()}
    cases = {k: batch for batch, keys in groups.items() for k in keys}
    if len(cases) != sum(map(len, groups.values())):
        raise ValueError('The evaluation protocol contains duplicate case keys.')
    for batch, keys in groups.items():
        offsets = protocol['environment']['noise_seed_offsets']
        base = protocol['environment']['noise_seed_base']
        lo, hi = protocol['bounds'][batch]
        if keys != [(seed, seed + base + offset) for seed in range(lo, hi + 1) for offset in offsets]:
            raise ValueError(f'Incomplete or misordered cluster keys: {batch}')
    threshold = protocol['environment']['success_coverage_strictly_above']
    lookup = {}
    for model, rows in models.items():
        table = {(row['seed'], row['noise_seed']): row for row in rows}
        if len(rows) != len(table) or set(table) != set(cases):
            raise ValueError(f'Incomplete or duplicate case keys: {model}')
        for k, row in table.items():
            if (row['batch'] != cases[k] or row['initial_observation'] != protocol['initial_observations'][str(k[0])]
                    or row['success'] != (row['peak_coverage'] > threshold)):
                raise ValueError(f'Episode disagrees with protocol: {model}, {k}')
        lookup[model] = table
    return lookup, groups, threshold


def summarize(models, protocol):
    lookup, groups, threshold = validate_records(models, protocol)
    names = [name for name in ORDER if name in lookup]
    names.extend(name for name in lookup if name not in names)
    width = len(protocol['environment']['noise_seed_offsets'])
    settings = protocol['bootstrap']
    output = {}
    for scope, segments in [('aggregate', list(groups.values())), *((k, [v]) for k, v in groups.items())]:
        rng = np.random.default_rng(settings['seed'])
        samples = np.zeros((settings['resamples'], len(names)), dtype=np.int64)
        totals = np.zeros(len(names), dtype=np.int64)
        all_cases = [case for segment in segments for case in segment]
        for segment in segments:
            successes = np.array([[int(lookup[name][case]['peak_coverage'] > threshold) for name in names]
                                  for case in segment])
            clusters = successes.reshape(-1, width, len(names)).sum(axis=1)
            chosen = rng.integers(len(clusters), size=(len(samples), len(clusters)))
            samples += clusters[chosen].sum(axis=1)
            totals += clusters.sum(axis=0)
        metrics = {name: episode_metrics([lookup[name][k] for k in all_cases], threshold) for name in names}
        comparisons = {}
        for a, b in combinations(range(len(names)), 2):
            diff = (samples[:, b] - samples[:, a]) / len(all_cases)
            comparisons[f'{names[b]} minus {names[a]}'] = dict(
                delta=float((totals[b] - totals[a]) / len(all_cases)), ci95=np.percentile(diff, [2.5, 97.5]).tolist())
        output[scope] = dict(metrics=metrics, paired=comparisons)
    return output
