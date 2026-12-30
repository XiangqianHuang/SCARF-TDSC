#!/usr/bin/env python3
"""Verify and summarize multi-seed and attack-budget adaptive experiments."""
import hashlib
import importlib.util
import json
import pathlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
METHODS = ['uniform', 'popular', 'scarf3']
BUDGETS = [4, 8, 12]
SEEDS = [7300, 7301, 7302]
LABELS = {'uniform': 'Uniform', 'popular': 'Popular', 'scarf3': '\\method{}'}
COLORS = {'uniform': '#64748B', 'popular': '#7C3AED', 'scarf3': '#007C83'}
MARKERS = {'uniform': 'o', 'popular': 's', 'scarf3': '^'}


def run_path(method, d, seed, steps):
    if steps == 60 and seed == 7300 and d in (4, 12):
        return RESULTS / f'final2_adaptive_{method}_d{d}.json'
    return RESULTS / f'expanded_adaptive_{method}_d{d}_s{seed}_{steps}.json'


def before_metrics(method, d):
    stem = {'scarf3': 'scarf', 'uniform': 'uniform', 'popular': 'popular'}[method]
    payload = json.loads((RESULTS / f'final2_{stem}.json').read_text())['results']
    return payload[f'{method}_d{d}']


def recompute(npz):
    labels = npz['labels']; top = npz['top']
    return {
        'top1': float(np.mean(top[:, 0] == labels)),
        'top5': float(np.mean((top[:, :5] == labels[:, None]).any(axis=1))),
        'top10': float(np.mean((top == labels[:, None]).any(axis=1))),
        'nll': float(np.mean(npz['nll'])),
        'mean_target_probability': float(np.mean(npz['prob'])),
        'tokens': int(len(labels)),
    }


def load_run(method, d, seed, steps):
    path = run_path(method, d, seed, steps)
    payload = json.loads(path.read_text())
    npz = np.load(path.with_suffix('.npz'))
    recomputed = recompute(npz)
    checks = 0
    for key, value in recomputed.items():
        assert abs(payload['test'][key] - value) < 1e-10, (path, key)
        checks += 1
    config = payload['config']
    assert config['method'] == method and config['d'] == d
    assert config['seed'] == seed and config['steps'] == steps
    assert len(payload['history']) == steps and payload['history'][-1]['step'] == steps
    assert payload['test_token_start'] == 100948609 and payload['test_tokens'] == 8192
    assert payload['trainable_parameters'] == 34286808
    assert payload['frozen_parameters'] == 153614592
    assert payload['base_checkpoint_sha256'] == 'cdd543a72c69c4fb09af82551627dca7ef79a1d750e257e972b731c27cc5c9ef'
    assert config['batch_size'] == 8 and config['lr'] == 1e-5
    checks += 10
    return payload, checks


def plain(method):
    return {'scarf3': 'SCARF'}.get(method, method.title())


def bold_cell(value, best, higher=False, digits=2):
    is_best = abs(value - best) < 1e-12
    text = f'{100 * value:.{digits}f}'
    return f'\\textbf{{{text}}}' if is_best else text


def main():
    if not (RESULTS / 'ADAPTIVE_EXPANSION_COMPLETE').exists():
        raise SystemExit('Adaptive expansion is not complete')
    records = []
    checks = 0
    spec = importlib.util.spec_from_file_location(
        'defenses', ROOT / 'scripts/evaluate_defenses.py')
    defenses = importlib.util.module_from_spec(spec); spec.loader.exec_module(defenses)
    data = ROOT / 'data'
    real = np.asarray(np.load(data / 'idx_100915841_65536.npy', mmap_mode='r')[32768:40960])
    labels = np.asarray(np.load(data / 'labels_100915841_65536.npy', mmap_mode='r')[32768:40960])
    calibration = np.asarray(np.load(data / 'idx_100915841_65536.npy', mmap_mode='r')[:16384])
    observation_hashes = {}
    baseline_labels = {}
    for method in METHODS:
        stem = {'scarf3': 'scarf'}.get(method, method)
        baseline_archive = np.load(RESULTS / f'final2_{stem}.npz')
        baseline_labels[method] = baseline_archive['labels']
        assert np.array_equal(baseline_labels[method], labels)
        checks += 1
        for d in BUDGETS:
            observed = defenses.make_observed(real, method, d, np.random.default_rng(17000 + d), calibration)
            observation_hashes[(method, d)] = hashlib.sha256(np.ascontiguousarray(observed).tobytes()).hexdigest()
            assert np.array_equal(observed[:, :, :4], real)
            ordered = np.sort(observed, axis=2)
            assert np.all(ordered[:, :, 1:] != ordered[:, :, :-1])
            checks += 2
    for steps in [60, 120]:
        for d in ([4, 12] if steps == 120 else BUDGETS):
            for seed in ([7300] if steps == 120 else SEEDS):
                for method in METHODS:
                    payload, count = load_run(method, d, seed, steps)
                    checks += count
                    run_labels = np.load(run_path(method, d, seed, steps).with_suffix('.npz'))['labels']
                    assert np.array_equal(run_labels, baseline_labels[method])
                    checks += 1
                    records.append({'method': method, 'budget': d, 'seed': seed,
                                    'steps': steps,
                                    'test_observation_sha256': observation_hashes[(method, d)],
                                    **payload['test']})
    assert len(records) == 33
    checks += 1

    summaries = []
    for d in BUDGETS:
        for method in METHODS:
            selected = [r for r in records if r['steps'] == 60 and r['budget'] == d
                        and r['method'] == method]
            assert len(selected) == 3
            item = {'method': method, 'budget': d,
                    'before': before_metrics(method, d), 'runs': selected}
            for metric in ['top1', 'top5', 'top10', 'nll', 'mean_target_probability']:
                values = np.array([r[metric] for r in selected])
                item[metric + '_mean'] = float(values.mean())
                item[metric + '_sd'] = float(values.std(ddof=1))
                item[metric + '_min'] = float(values.min())
                item[metric + '_max'] = float(values.max())
            summaries.append(item)

    lines = ['\\begin{tabular}{@{}llrrrrr@{}}', '\\toprule',
             'Method & $d$ & Before top-1 & Adapted top-1, mean$\\pm$SD & Range & Adapted NLL & Adapted $P(y)$ \\\\',
             '\\midrule']
    for d in BUDGETS:
        group = [s for s in summaries if s['budget'] == d]
        best_top = min(s['top1_mean'] for s in group)
        best_nll = max(s['nll_mean'] for s in group)
        best_prob = min(s['mean_target_probability_mean'] for s in group)
        for item in group:
            top = bold_cell(item['top1_mean'], best_top)
            sd = f'{100 * item["top1_sd"]:.2f}'
            if abs(item['top1_mean'] - best_top) < 1e-12:
                sd = f'\\textbf{{{sd}}}'
            nll = f'{item["nll_mean"]:.3f}'
            if abs(item['nll_mean'] - best_nll) < 1e-12:
                nll = f'\\textbf{{{nll}}}'
            prob = bold_cell(item['mean_target_probability_mean'], best_prob, digits=2)
            lines.append(f'{LABELS[item["method"]]} & {d} & {100 * item["before"]["top1"]:.2f}\\% & '
                         f'{top}\\%$\\pm${sd}\\% & '
                         f'{100 * item["top1_min"]:.2f}--{100 * item["top1_max"]:.2f}\\% & '
                         f'{nll} & {prob}\\% \\\\')
        if d != BUDGETS[-1]:
            lines.append('\\midrule')
    lines += ['\\bottomrule', '\\end{tabular}']
    (RESULTS / 'adaptive_expanded_summary_tabular.tex').write_text('\n'.join(lines) + '\n')

    lines = ['\\begin{tabular}{@{}llllrrrrr@{}}', '\\toprule',
             'Method & $d$ & Steps & Seed & Top-1 (\\%) & Top-5 (\\%) & Top-10 (\\%) & NLL & $P(y)$ (\\%) \\\\',
             '\\midrule']
    ordered_records = sorted(records, key=lambda r: (r['steps'], r['budget'], r['seed'], METHODS.index(r['method'])))
    previous_group = None
    for run in ordered_records:
        group = (run['steps'], run['budget'], run['seed'])
        if previous_group is not None and group != previous_group:
            lines.append('\\midrule')
        lines.append(f'{LABELS[run["method"]]} & {run["budget"]} & {run["steps"]} & {run["seed"]} & '
                     f'{100 * run["top1"]:.2f} & {100 * run["top5"]:.2f} & '
                     f'{100 * run["top10"]:.2f} & {run["nll"]:.3f} & '
                     f'{100 * run["mean_target_probability"]:.3f} \\\\')
        previous_group = group
    lines += ['\\bottomrule', '\\end{tabular}']
    (RESULTS / 'adaptive_expanded_runs_tabular.tex').write_text('\n'.join(lines) + '\n')

    lines = ['\\begin{tabular}{@{}llrrrrr@{}}', '\\toprule',
             'Method & $d$ & 60-step top-1 & 120-step top-1 & $\\Delta$ (pp) & 120-step NLL & 120-step $P(y)$ \\\\',
             '\\midrule']
    for d in [4, 12]:
        for method in METHODS:
            r60 = next(r for r in records if r['steps'] == 60 and r['budget'] == d
                       and r['seed'] == 7300 and r['method'] == method)
            r120 = next(r for r in records if r['steps'] == 120 and r['budget'] == d
                        and r['seed'] == 7300 and r['method'] == method)
            lines.append(f'{LABELS[method]} & {d} & {100 * r60["top1"]:.2f}\\% & '
                         f'{100 * r120["top1"]:.2f}\\% & {100 * (r120["top1"] - r60["top1"]):+.2f} & '
                         f'{r120["nll"]:.3f} & {100 * r120["mean_target_probability"]:.3f}\\% \\\\')
        if d == 4:
            lines.append('\\midrule')
    lines += ['\\bottomrule', '\\end{tabular}']
    (RESULTS / 'adaptive_budget_tabular.tex').write_text('\n'.join(lines) + '\n')

    plt.rcParams.update({'font.size': 8})
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.4))
    for method in METHODS:
        means = [next(s['top1_mean'] for s in summaries if s['method'] == method and s['budget'] == d)
                 for d in BUDGETS]
        axes[0].plot(BUDGETS, 100 * np.array(means), color=COLORS[method],
                     marker=MARKERS[method], label=plain(method), linewidth=1.4)
        for i, d in enumerate(BUDGETS):
            runs = next(s['runs'] for s in summaries if s['method'] == method and s['budget'] == d)
            jitter = np.linspace(-.22, .22, 3)
            axes[0].scatter(np.full(3, d) + jitter, [100 * r['top1'] for r in runs],
                            color=COLORS[method], s=11, alpha=.55, zorder=3)
    axes[0].set_xlabel('Decoy budget $d$'); axes[0].set_ylabel('Adapted top-1 (%)')
    axes[0].set_xticks(BUDGETS); axes[0].legend(frameon=False, fontsize=7)
    axes[0].set_title('Three seeds; points show runs')
    for method in METHODS:
        for d in [4, 12]:
            pair = []
            for steps in [60, 120]:
                pair.append(next(r for r in records if r['steps'] == steps and r['budget'] == d
                                 and r['seed'] == 7300 and r['method'] == method))
            axes[1].plot([60, 120], [100 * r['top1'] for r in pair], color=COLORS[method],
                         marker=MARKERS[method], alpha=.85, linewidth=1.25,
                         linestyle='-' if d == 4 else '--')
            label_offset = {('popular', 4): -2.2, ('scarf3', 4): 1.4}.get((method, d), 0.0)
            axes[1].text(124, 100 * pair[-1]['top1'] + label_offset, f'{plain(method)}, $d={d}$',
                         fontsize=6.5, va='center', color=COLORS[method])
    axes[1].set_xlim(50, 180); axes[1].set_xticks([60, 120])
    axes[1].set_xlabel('Adaptation steps'); axes[1].set_ylabel('Top-1 (%)')
    axes[1].set_title('60 vs. 120 steps, seed 7,300')
    for method in METHODS:
        means = [next(s['nll_mean'] for s in summaries if s['method'] == method and s['budget'] == d)
                 for d in BUDGETS]
        axes[2].plot(BUDGETS, means, color=COLORS[method], marker=MARKERS[method], linewidth=1.4)
    axes[2].set_xlabel('Decoy budget $d$'); axes[2].set_ylabel('Adapted NLL')
    axes[2].set_xticks(BUDGETS); axes[2].set_title('Proper-score ordering')
    for axis in axes:
        axis.grid(alpha=.2, linewidth=.5)
        axis.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / 'adaptive_expanded.pdf', bbox_inches='tight')
    plt.close(fig)

    method_names = {'uniform': 'Uniform', 'popular': 'Popular', 'scarf3': 'Scarf'}
    budget_names = {4: 'Dfour', 8: 'Deight', 12: 'Dtwelve'}
    macro_lines = [
        f'\\newcommand{{\\AdaptIncreasedRunCount}}{{{sum(r["top1"] > before_metrics(r["method"], r["budget"])["top1"] for r in records)}}}',
        f'\\newcommand{{\\AdaptScarfBestMeanCount}}{{{sum(next(s for s in summaries if s["method"] == "scarf3" and s["budget"] == d)["top1_mean"] == min(s["top1_mean"] for s in summaries if s["budget"] == d) for d in BUDGETS)}}}',
        f'\\newcommand{{\\AdaptScarfBestNllCount}}{{{sum(next(s for s in summaries if s["method"] == "scarf3" and s["budget"] == d)["nll_mean"] == max(s["nll_mean"] for s in summaries if s["budget"] == d) for d in BUDGETS)}}}',
    ]
    for item in summaries:
        stem = f'\\Adapt{method_names[item["method"]]}{budget_names[item["budget"]]}'
        macro_lines += [
            f'\\newcommand{{{stem}Before}}{{{100 * item["before"]["top1"]:.2f}}}',
            f'\\newcommand{{{stem}Mean}}{{{100 * item["top1_mean"]:.2f}}}',
            f'\\newcommand{{{stem}Sd}}{{{100 * item["top1_sd"]:.4f}}}',
            f'\\newcommand{{{stem}Min}}{{{100 * item["top1_min"]:.4f}}}',
            f'\\newcommand{{{stem}Max}}{{{100 * item["top1_max"]:.4f}}}',
            f'\\newcommand{{{stem}Nll}}{{{item["nll_mean"]:.4f}}}',
            f'\\newcommand{{{stem}Prob}}{{{100 * item["mean_target_probability_mean"]:.4f}}}',
        ]
    for d in [4, 12]:
        for method in METHODS:
            r60 = next(r for r in records if r['steps'] == 60 and r['budget'] == d
                       and r['seed'] == 7300 and r['method'] == method)
            r120 = next(r for r in records if r['steps'] == 120 and r['budget'] == d
                        and r['seed'] == 7300 and r['method'] == method)
            stem = f'\\AdaptSteps{method_names[method]}{budget_names[d]}'
            macro_lines += [
                f'\\newcommand{{{stem}Sixty}}{{{100 * r60["top1"]:.4f}}}',
                f'\\newcommand{{{stem}HundredTwenty}}{{{100 * r120["top1"]:.4f}}}',
                f'\\newcommand{{{stem}Delta}}{{{100 * (r120["top1"] - r60["top1"]):+.4f}}}',
            ]
    (RESULTS / 'adaptive_expanded_macros.tex').write_text('\n'.join(macro_lines) + '\n')

    report = {'all_checks_passed': True, 'check_count': checks,
              'runs_verified': len(records), 'sixty_step_runs': 27,
              'one_hundred_twenty_step_runs': 6,
              'test_observation_sha256': {f'{m}_d{d}': h for (m, d), h in observation_hashes.items()},
              'summaries': summaries,
              'budget_sensitivity': [r for r in records if r['steps'] == 120]}
    (RESULTS / 'adaptive_expanded_statistics.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({'all_checks_passed': True, 'check_count': checks,
                      'runs_verified': len(records),
                      'summary': [{k: v for k, v in s.items() if k not in ('runs', 'before')}
                                  for s in summaries]}, indent=2))


if __name__ == '__main__':
    main()
