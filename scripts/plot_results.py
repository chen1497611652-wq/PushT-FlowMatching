"""Plot archived matched comparisons and the separate G2 historical best."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from src.config import ROOT, read_json
from src.statistics import ORDER, episode_metrics, summarize


COLORS = ('#536476', '#157493', '#8462a3')
INK = '#192939'
MUTED = '#506477'
LIGHT = '#e5edf3'
CASESET = 'Training seed 44  /  Development starts 18240–18279  /  Epoch 80 EMA'
CORE = ROOT / 'results/evidence/official_comparison'
HISTORICAL = ROOT / 'results/evidence/m2_combined_orthogonal_seed44'


def title(fig, heading, subtitle):
    fig.text(.06, .92, heading, color=INK, fontsize=19, weight='bold')
    fig.text(.06, .84, subtitle, color=MUTED, fontsize=9.5)


def finish(fig, output, filename, note):
    fig.text(.06, .035, note, color=MUTED, fontsize=9)
    fig.savefig(output / filename, dpi=180, facecolor='white')
    plt.close(fig)


def style(ax):
    ax.spines[['top', 'right', 'left', 'bottom']].set_visible(False)
    ax.grid(axis='x', color=LIGHT, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)


def plot_success(result, historical, historical_bounds, output):
    fig, (matched_ax, historical_ax) = plt.subplots(2, 1, sharex=True, figsize=(8, 5.1), height_ratios=(3, 1))
    fig.subplots_adjust(left=.25, right=.96, top=.73, bottom=.18, hspace=.75)
    title(fig, 'Strict closed-loop success', 'Training seed 44  /  Epoch 80 EMA')
    start, end = historical_bounds
    panels = (
        (matched_ax, ORDER, result['metrics'], COLORS, 'Matched comparison · Development starts 18240–18279'),
        (historical_ax, ('OutputOrth-G2',), {'OutputOrth-G2': historical}, (COLORS[1],),
         f'Historical best · Separate development starts {start}–{end}'),
    )
    for ax, labels, metrics, colors, heading in panels:
        ax.set_title(heading, loc='left', pad=9, fontsize=10.5, fontweight='bold', color=INK)
        rates = [metrics[label]['success_rate'] for label in labels]
        ax.barh(labels, rates, color=colors, height=.50)
        for i, label in enumerate(labels):
            row = metrics[label]
            ax.text(rates[i] + .014, i, f"{rates[i]:.2%}  ({row['successes']}/{row['episodes']})", va='center', color=INK)
        ax.set_ylim(len(labels) - .5, -.5)
        style(ax)
    historical_ax.set(xlim=(0, 1), xlabel='Strict success rate')
    historical_ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    finish(fig, output, 'strict_success.png', 'Strict success requires peak coverage >95%. Each environment start has three noise draws.')


def plot_effects(result, output):
    contrasts = [('OutputOrth-G2', 'Official-MLP-8L', 'G2 − Official'),
                 ('E1-8L', 'Official-MLP-8L', 'E1-8L − Official'),
                 ('E1-8L', 'OutputOrth-G2', 'E1-8L − G2')]
    fig, ax = plt.subplots(figsize=(8, 3.7))
    fig.subplots_adjust(left=.22, right=.72, top=.73, bottom=.23)
    title(fig, 'Paired success-rate differences', CASESET)
    ax.axvline(0, color='#6c7c8b', linestyle='--', linewidth=1.2)
    for i, (left, right, _) in enumerate(contrasts):
        pair = result['paired'][f'{left} minus {right}']
        mean, (lo, hi) = 100 * pair['delta'], [100 * x for x in pair['ci95']]
        color = '#157493' if lo > 0 else '#8c651e'
        ax.errorbar(mean, i, xerr=[[mean - lo], [hi - mean]], fmt='o', markersize=6,
                    color=color, elinewidth=2, capsize=4)
        ax.text(1.06, i, f'{mean:+.2f}  [{lo:+.2f}, {hi:+.2f}]', transform=ax.get_yaxis_transform(),
                va='center', color=INK, fontsize=9)
    ax.set(yticks=range(3), yticklabels=[r[2] for r in contrasts], ylim=(2.65, -.65),
           xlim=(-8, 58), xlabel='Paired difference (percentage points)')
    style(ax)
    finish(fig, output, 'paired_success_gain.png', '95% percentile intervals from 50,000 paired resamples of development starts, stratified by segment.')


def plot_resources(rows, output):
    names = [ORDER[0], ORDER[1]]

    def bars(ax, field, scale, xlabel, limit):
        values = [float(rows[m][field]) / scale for m in names]
        ax.barh(names, values, color=COLORS[:2], height=.48)
        for i, val in enumerate(values):
            ax.text(val + limit * .025, i, f'{val:,.2f}', va='center', color=INK)
        ax.invert_yaxis()
        ax.set(xlim=(0, limit), xlabel=xlabel)
        style(ax)

    fig, ax = plt.subplots(figsize=(8, 3.3))
    fig.subplots_adjust(left=.25, right=.96, top=.73, bottom=.25)
    title(fig, 'Model size', CASESET)
    bars(ax, 'parameters', 1e6, 'Parameters (millions)', 20)
    saving = 1 - int(rows[names[1]]['parameters']) / int(rows[names[0]]['parameters'])
    finish(fig, output, 'model_complexity.png', f'G2 uses {saving:.2%} fewer parameters than the local official reproduction.')

    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    fig.subplots_adjust(left=.20, right=.96, top=.73, bottom=.23, wspace=.34)
    title(fig, 'Training resources', 'Seed 44  /  RTX 5070  /  80 epochs  /  54,400 optimizer updates')
    bars(a, 'training_seconds', 1, 'Wall time (s)', 850)
    bars(b, 'peak_allocated_mib', 1, 'Peak allocated CUDA memory (MiB)', 550)
    b.tick_params(labelleft=False)
    finish(fig, output, 'training_resources.png', 'Measured on the archive’s hardware and software stack. Runtime and memory are environment-specific.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/figures')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelcolor': MUTED,
                         'ytick.color': INK, 'xtick.color': MUTED})
    results = summarize(read_json(CORE / 'episodes.json'), read_json(CORE / 'protocol.json'))['aggregate']
    historical_protocol = read_json(HISTORICAL / 'protocol.json')
    historical = episode_metrics(read_json(HISTORICAL / 'episodes.json')['OutputOrth'],
                                 historical_protocol['environment']['success_coverage_strictly_above'])
    with (ROOT / 'results/summary.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = {r['model']: r for r in csv.DictReader(stream) if r['evidence'] == 'matched_official_development'}
    plot_success(results, historical, historical_protocol['environment_bounds'], args.output)
    plot_effects(results, args.output)
    plot_resources(rows, args.output)


if __name__ == '__main__':
    main()
