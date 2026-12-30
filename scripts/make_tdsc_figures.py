#!/usr/bin/env python3
"""Create the TDSC adaptation figure directly from verified run records."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / 'results/adaptive_expanded_statistics.json').read_text())
OUT = ROOT / 'figures/tdsc_adaptive.pdf'

COLORS = {'uniform': '#596B78', 'popular': '#C65D21', 'scarf3': '#6750A4'}
LABELS = {'uniform': 'Uniform', 'popular': 'Popular', 'scarf3': 'SCARF'}
MARKERS = {4: 'o', 8: 's', 12: '^'}
OFFSETS = {'uniform': -0.28, 'popular': 0.0, 'scarf3': 0.28}

plt.rcParams.update({
    'font.size': 8.5,
    'axes.titlesize': 9.5,
    'axes.labelsize': 8.5,
    'legend.fontsize': 7.5,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'axes.spines.top': False,
    'axes.spines.right': False,
})
fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.25), constrained_layout=True)

# (a) Every declared run, including the six 120-step endpoints.
runs = []
for summary in DATA['summaries']:
    for run in summary['runs']:
        runs.append((summary['method'], summary['budget'], summary['before']['top1'], run['top1'], run['steps'], run['seed']))
for item in DATA['budget_sensitivity']:
    summary = next(s for s in DATA['summaries'] if s['method'] == item['method'] and s['budget'] == item['budget'])
    runs.append((item['method'], item['budget'], summary['before']['top1'], item['top1'], item['steps'], item['seed']))
assert len(runs) == 33
assert sum(after > before for _, _, before, after, _, _ in runs) == 30
ax = axes[0]
for method, budget, before, after, steps, seed in runs:
    color = COLORS[method]
    ax.plot([0, 1], [100 * before, 100 * after], color=color, alpha=0.24,
            linewidth=0.85, zorder=2)
    ax.scatter([1], [100 * after], s=19, marker=MARKERS[budget], color=color,
               alpha=0.78, edgecolor='white', linewidth=0.35, zorder=3)
ax.scatter([0], [100 * runs[0][2]], s=1, alpha=0)  # stable axis autoscaling
ax.set_xlim(-0.18, 1.18)
ax.set_xticks([0, 1], ['Published', 'Adapted'])
ax.set_ylabel('Token top-1 (%)')
ax.set_title('(a) All 33 before/after runs')
ax.grid(axis='y', color='#D9E0E3', linewidth=0.6, alpha=0.75)
ax.text(0.04, 0.96, '30 increases; 3 decreases', transform=ax.transAxes,
        va='top', color='#26343C', fontsize=8,
        bbox=dict(boxstyle='round,pad=0.25', facecolor='#F2F6F6', edgecolor='none'))

# (b) Three-seed 60-step outcomes with all individual points and sample SD.
ax = axes[1]
for method in ['uniform', 'popular', 'scarf3']:
    summaries = sorted((s for s in DATA['summaries'] if s['method'] == method), key=lambda s: s['budget'])
    xs = np.array([s['budget'] for s in summaries], dtype=float) + OFFSETS[method]
    means = np.array([100 * s['top1_mean'] for s in summaries])
    sds = np.array([100 * s['top1_sd'] for s in summaries])
    ax.plot(xs, means, color=COLORS[method], marker='o', markersize=4.5,
            linewidth=1.5, label=LABELS[method], zorder=3)
    ax.fill_between(xs, means - sds, means + sds, color=COLORS[method], alpha=0.12, linewidth=0)
    for x, summary in zip(xs, summaries):
        ys = [100 * r['top1'] for r in summary['runs']]
        jitter = np.linspace(-0.09, 0.09, len(ys))
        ax.scatter(np.full(len(ys), x) + jitter, ys, s=15, color=COLORS[method],
                   alpha=0.72, edgecolor='white', linewidth=0.3, zorder=4)
ax.set_xticks([4, 8, 12])
ax.set_xlabel('Decoys per token and layer, $d$')
ax.set_ylabel('Adapted top-1 (%)')
ax.set_title('(b) Sixty steps: three seeds')
ax.grid(axis='y', color='#D9E0E3', linewidth=0.6, alpha=0.75)
ax.legend(frameon=False, loc='upper right')

# (c) Complete 60/120-step schedules at the common optimization seed.
ax = axes[2]
for item in sorted(DATA['budget_sensitivity'], key=lambda r: (r['method'], r['budget'])):
    summary = next(s for s in DATA['summaries'] if s['method'] == item['method'] and s['budget'] == item['budget'])
    old = next(r for r in summary['runs'] if r['seed'] == 7300)
    color = COLORS[item['method']]
    marker = MARKERS[item['budget']]
    ax.plot([60, 120], [100 * old['top1'], 100 * item['top1']], color=color,
            marker=marker, markersize=5, linewidth=1.2, alpha=0.88,
            label=f"{LABELS[item['method']]}, $d={item['budget']}$")
ax.set_xticks([60, 120])
ax.set_xlabel('Declared fine-tuning steps')
ax.set_ylabel('Adapted top-1 (%)')
ax.set_title('(c) Step-schedule sensitivity')
ax.grid(axis='y', color='#D9E0E3', linewidth=0.6, alpha=0.75)
# Method colors are defined in panel (b); budget markers are defined by
# the shared caption, avoiding a legend over the steep 120-step trajectories.

fig.savefig(OUT, bbox_inches='tight')
fig.savefig('/tmp/tdsc_adaptive_preview.png', dpi=160, bbox_inches='tight')
print(json.dumps({'figure': str(OUT), 'runs': len(runs), 'increased': 30, 'panels': 3}))
