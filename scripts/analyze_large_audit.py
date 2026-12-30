#!/usr/bin/env python3
"""Independently verify, tabulate, and visualize the frozen large audit."""
import importlib.util
import json
import math
import pathlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
METHODS = ['uniform', 'popular', 'sblend50', 'scarf3', 'cover_seq_min',
           'saliency_negative', 'saliency_layer_shuffle']
BUDGETS = [1, 2, 4, 8, 12, 16, 20]
LABELS = {
    'uniform': 'Uniform', 'popular': 'Popular', 'sblend50': 'Equal blend',
    'scarf3': '\\method{}', 'cover_seq_min': 'Sequence cover',
    'saliency_negative': 'Negative saliency',
    'saliency_layer_shuffle': 'Layer-shuffled saliency',
}
COLORS = {
    'uniform': '#64748B', 'popular': '#7C3AED', 'sblend50': '#C65D21',
    'scarf3': '#007C83', 'cover_seq_min': '#2E7D32',
    'saliency_negative': '#C62828', 'saliency_layer_shuffle': '#8D6E63',
}
MARKERS = {'uniform': 'o', 'popular': 's', 'sblend50': 'D', 'scarf3': '^',
           'cover_seq_min': 'v', 'saliency_negative': 'X',
           'saliency_layer_shuffle': 'P'}


def plain_method(method):
    return {'scarf3': 'SCARF', 'sblend50': 'Equal blend',
            'cover_seq_min': 'Sequence cover',
            'saliency_negative': 'Negative saliency',
            'saliency_layer_shuffle': 'Layer-shuffled saliency'}.get(method, method.title())


def ece10(confidence, correct):
    edges = np.linspace(0, 1, 11)
    value = 0.0
    for i in range(10):
        selected = ((confidence >= edges[i]) & (confidence <= edges[i + 1])) if i == 9 else \
                   ((confidence >= edges[i]) & (confidence < edges[i + 1]))
        if selected.any():
            value += selected.mean() * abs(correct[selected].mean() - confidence[selected].mean())
    return float(value)


def metrics_from_arrays(arrays):
    labels = arrays['labels']
    correct = arrays['top'][:, 0] == labels
    blocks = correct.reshape(-1, 32).mean(axis=1)
    return {
        'top1': float(correct.mean()),
        'top5': float((arrays['top'][:, :5] == labels[:, None]).any(axis=1).mean()),
        'top10': float((arrays['top'] == labels[:, None]).any(axis=1).mean()),
        'nll': float(arrays['nll'].mean()),
        'mean_target_probability': float(arrays['prob'].mean()),
        'median_target_probability': float(np.median(arrays['prob'])),
        'brier': float(arrays['brier'].mean()),
        'block_exact_recovery': float((blocks == 1).mean()),
        'block_at_least_80pct_recovery': float((blocks >= .8).mean()),
        'target_probability_above_0.9': float((arrays['prob'] > .9).mean()),
        'top1_ece_10bin': ece10(arrays['confidence'], correct),
        'tokens': int(len(labels)), 'blocks': int(len(labels) // 32),
        'route_fidelity': 1.0,
    }


def fmt(method, d, metric, value, best):
    if metric in ('nll', 'brier'):
        text = f'{value:.3f}'
    elif metric == 'mean_target_probability':
        text = f'{100 * value:.3f}'
    else:
        text = f'{100 * value:.2f}'
    if best:
        text = f'\\textbf{{{text}}}'
    return text


def make_table(results, budgets, path, full=True):
    metrics = (['top1', 'top5', 'top10', 'nll', 'mean_target_probability', 'brier']
               if full else ['top1', 'nll', 'mean_target_probability', 'brier'])
    headings = {
        'top1': 'Top-1 (\\%) $\\downarrow$', 'top5': 'Top-5 (\\%) $\\downarrow$',
        'top10': 'Top-10 (\\%) $\\downarrow$', 'nll': 'NLL $\\uparrow$',
        'mean_target_probability': '$P(y)$ (\\%) $\\downarrow$',
        'brier': 'Brier $\\uparrow$',
    }
    lines = ['\\begin{tabular}{@{}ll' + 'r' * len(metrics) + '@{}}', '\\toprule',
             'Method & $d$ & ' + ' & '.join(headings[m] for m in metrics) + ' \\\\', '\\midrule']
    for d in budgets:
        best = {}
        for metric in metrics:
            values = [results[f'{m}_d{d}'][metric] for m in METHODS]
            best[metric] = max(values) if metric in ('nll', 'brier') else min(values)
        for method in METHODS:
            values = results[f'{method}_d{d}']
            cells = [fmt(method, d, metric, values[metric],
                         abs(values[metric] - best[metric]) < 1e-12) for metric in metrics]
            lines.append(LABELS[method] + f' & {d} & ' + ' & '.join(cells) + ' \\\\')
        if d != budgets[-1]:
            lines.append('\\midrule')
    lines += ['\\bottomrule', '\\end{tabular}']
    path.write_text('\n'.join(lines) + '\n')


def make_tail_table(results, path):
    metrics = ['block_exact_recovery', 'block_at_least_80pct_recovery',
               'target_probability_above_0.9', 'top1_ece_10bin']
    lines = ['\\begin{tabular}{@{}llrrrr@{}}', '\\toprule',
             'Method & $d$ & Exact block (\\%) & $\\geq$80\\% block (\\%) & '
             '$P(y){>}0.9$ (\\%) & ECE \\\\', '\\midrule']
    for d in BUDGETS:
        for method in METHODS:
            values = results[f'{method}_d{d}']
            row = [f'{100 * values[m]:.2f}' if m != 'top1_ece_10bin' else f'{values[m]:.3f}'
                   for m in metrics]
            lines.append(f'{LABELS[method]} & {d} & ' + ' & '.join(row) + ' \\\\')
        if d != BUDGETS[-1]:
            lines.append('\\midrule')
    lines += ['\\bottomrule', '\\end{tabular}']
    path.write_text('\n'.join(lines) + '\n')


def paired_analysis(arrays, documents):
    unique_docs, doc_index = np.unique(documents, return_inverse=True)
    totals = np.bincount(doc_index).astype(np.float64)
    rng = np.random.default_rng(20261202)
    resamples = rng.integers(0, len(unique_docs), size=(5000, len(unique_docs)))
    sampled_totals = totals[resamples].sum(axis=1)
    counts = {}
    for method in METHODS:
        for d in BUDGETS:
            key = f'{method}_d{d}'
            correct = arrays[key]['top'][:, 0] == arrays[key]['labels']
            counts[key] = np.bincount(doc_index, weights=correct, minlength=len(unique_docs))
    cis = {}
    for key, count in counts.items():
        estimates = 100 * count[resamples].sum(axis=1) / sampled_totals
        cis[key] = [float(x) for x in np.percentile(estimates, [2.5, 97.5])]
    ci_lines = [
        '\\begin{tabular}{@{}llrr@{}}', '\\toprule',
        'Method & $d$ & Top-1 (\\%) & Document-clustered 95\\% CI (\\%) \\\\',
        '\\midrule'
    ]
    result_lookup = json.loads((RESULTS / 'large_audit.json').read_text())['results']
    for d in BUDGETS:
        for method in METHODS:
            key = f'{method}_d{d}'
            lo, hi = cis[key]
            ci_lines.append(f'{LABELS[method]} & {d} & {100 * result_lookup[key]["top1"]:.2f} & '
                            f'[{lo:.2f}, {hi:.2f}] \\\\')
        if d != BUDGETS[-1]:
            ci_lines.append('\\midrule')
    ci_lines += ['\\bottomrule', '\\end{tabular}']
    (RESULTS / 'large_ci_tabular.tex').write_text('\n'.join(ci_lines) + '\n')

    contrasts = []
    for d in [4, 12]:
        for baseline in ['uniform', 'popular', 'sblend50']:
            scarf = counts[f'scarf3_d{d}']
            base = counts[f'{baseline}_d{d}']
            differences = 100 * (scarf - base)[resamples].sum(axis=1) / sampled_totals
            point = 100 * (scarf.sum() - base.sum()) / totals.sum()
            lower_tail = (np.sum(differences >= 0) + 1) / (len(differences) + 1)
            upper_tail = (np.sum(differences <= 0) + 1) / (len(differences) + 1)
            p_value = min(1.0, 2 * min(lower_tail, upper_tail))
            contrasts.append({
                'budget': d, 'baseline': baseline,
                'delta_scarf_minus_baseline_pp': float(point),
                'ci95_pp': [float(x) for x in np.percentile(differences, [2.5, 97.5])],
                'bootstrap_p_two_sided': float(p_value),
            })
    ordered = sorted(range(len(contrasts)), key=lambda i: contrasts[i]['bootstrap_p_two_sided'])
    running = 0.0
    for rank, index in enumerate(ordered):
        adjusted = (len(contrasts) - rank) * contrasts[index]['bootstrap_p_two_sided']
        running = max(running, adjusted)
        contrasts[index]['holm_p'] = float(min(1.0, running))
    for item in contrasts:
        item['holm_rejected_at_0.05'] = bool(item['holm_p'] < .05)
    lines = [
        '\\begin{tabular}{@{}llrrrrr@{}}', '\\toprule',
        'Budget & Comparator & SCARF top-1 & Comparator top-1 & $\\Delta$ (pp) & 95\\% paired CI & Holm $p$ \\\\',
        '\\midrule'
    ]
    for item in contrasts:
        d = item['budget']; baseline = item['baseline']
        scarf_top = 100 * result_lookup[f'scarf3_d{d}']['top1']
        base_top = 100 * result_lookup[f'{baseline}_d{d}']['top1']
        lo, hi = item['ci95_pp']
        lines.append(f'$d={d}$ & {plain_method(baseline)} & {scarf_top:.2f}\\% & {base_top:.2f}\\% & '
                     f'{item["delta_scarf_minus_baseline_pp"]:+.2f} & [{lo:+.2f},{hi:+.2f}] & '
                     f'{item["holm_p"]:.4f} \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    (RESULTS / 'large_paired_tabular.tex').write_text('\n'.join(lines) + '\n')
    return {'unique_documents': int(len(unique_docs)), 'resamples': 5000,
            'top1_ci95_percent': cis, 'primary_contrasts': contrasts}


def mechanism_analysis(real, calibration):
    spec = importlib.util.spec_from_file_location(
        'defenses', ROOT / 'scripts/evaluate_defenses.py')
    defenses = importlib.util.module_from_spec(spec); spec.loader.exec_module(defenses)
    cal_frequency = np.zeros((24, 32), dtype=np.float64)
    for layer in range(24):
        cal_frequency[layer] = np.bincount(calibration[:, layer, :].ravel(), minlength=32)
    cal_frequency /= calibration.shape[0] * 4
    records = []
    invariant_checks = 0
    for d in BUDGETS:
        for method in METHODS:
            observed = defenses.make_observed(real, method, d, np.random.default_rng(17000 + d), calibration)
            assert observed.shape == (len(real), 24, 4 + d)
            assert np.array_equal(observed[:, :, :4], real)
            ordered = np.sort(observed, axis=2)
            assert np.all(ordered[:, :, 1:] != ordered[:, :, :-1])
            invariant_checks += 3
            if d not in (4, 12, 20):
                continue
            decoys = observed[:, :, 4:]
            real_rates = cal_frequency[np.arange(24)[None, :, None], decoys]
            entropies = []
            unique_counts = []
            modal_fractions = []
            for layer in range(24):
                counts = np.bincount(decoys[:, layer, :].ravel(), minlength=32).astype(float)
                probabilities = counts[counts > 0] / counts.sum()
                entropies.append(float(-(probabilities * np.log2(probabilities)).sum() / np.log2(32)))
                unique_counts.append(int(np.count_nonzero(counts)))
                # The observer receives an untagged set: canonicalize within-set
                # order before counting repeated realizations of the same set.
                canonical_sets = np.sort(decoys[:, layer, :], axis=1)
                _, set_counts = np.unique(canonical_sets, axis=0, return_counts=True)
                modal_fractions.append(float(set_counts.max() / len(decoys)))
            record = {
                'method': method, 'budget': d,
                'mean_calibration_real_frequency_of_decoys': float(real_rates.mean()),
                'normalized_decoy_identity_entropy': float(np.mean(entropies)),
                'unique_decoy_experts_per_layer': float(np.mean(unique_counts)),
                'modal_decoy_set_fraction': float(np.mean(modal_fractions)),
            }
            records.append(record)
    lines = [
        '\\begin{tabular}{@{}llrrrr@{}}', '\\toprule',
        'Method & $d$ & Real rate (\\%) & Identity $H/H_{\\max}$ & Unique experts & Modal set (\\%) \\\\',
        '\\midrule'
    ]
    for record in records:
        if record['budget'] == 20:
            continue
        lines.append(f'{LABELS[record["method"]]} & {record["budget"]} & '
                     f'{100 * record["mean_calibration_real_frequency_of_decoys"]:.2f} & '
                     f'{record["normalized_decoy_identity_entropy"]:.3f} & '
                     f'{record["unique_decoy_experts_per_layer"]:.1f} & '
                     f'{100 * record["modal_decoy_set_fraction"]:.1f} \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    (RESULTS / 'large_mechanism_tabular.tex').write_text('\n'.join(lines) + '\n')
    return records, invariant_checks


def make_figures(results, paired, mechanism):
    plt.rcParams.update({'font.size': 8, 'axes.linewidth': .7})
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.35))
    specs = [('top1', 'Token recovery top-1 (%) $\\downarrow$', True),
             ('nll', 'Target NLL $\\uparrow$', False),
             ('brier', 'Multiclass Brier score $\\uparrow$', False)]
    for axis, (metric, ylabel, logscale) in zip(axes, specs):
        clean_value = results['clean'][metric] * (100 if metric == 'top1' else 1)
        axis.axhline(clean_value, color='#263238', linestyle=':', linewidth=.9,
                     label='Clean (undefended)')
        axis.axvspan(16, 20, color='#EAF5F4', alpha=.7, zorder=0)
        for method in METHODS:
            values = [results[f'{method}_d{d}'][metric] for d in BUDGETS]
            if metric == 'top1':
                values = [100 * x for x in values]
            axis.plot(BUDGETS, values, marker=MARKERS[method], markersize=3.4,
                      linewidth=1.35, color=COLORS[method], label=plain_method(method))
        if logscale:
            axis.set_yscale('log')
        axis.set_xlabel('Decoys per token and layer, $d$')
        axis.set_ylabel(ylabel)
        axis.set_xticks(BUDGETS)
        plt.setp(axis.get_xticklabels(), rotation=25, ha='right')
        axis.grid(alpha=.2, linewidth=.5)
        axis.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc='upper center', frameon=False,
               bbox_to_anchor=(.5, 1.12), fontsize=7)
    fig.tight_layout(rect=[0, 0, 1, .94])
    fig.savefig(FIGURES / 'large_budget.pdf', bbox_inches='tight')
    plt.close(fig)

    contrasts = paired['primary_contrasts']
    fig, axis = plt.subplots(figsize=(7.1, 2.55))
    y = np.arange(len(contrasts))[::-1]
    for yi, item in zip(y, contrasts):
        delta = item['delta_scarf_minus_baseline_pp']
        lo, hi = item['ci95_pp']
        color = COLORS[item['baseline']]
        axis.plot([lo, hi], [yi, yi], color=color, linewidth=1.8, solid_capstyle='round')
        axis.scatter([delta], [yi], s=32, color=color, zorder=3)
        axis.text(1.015, yi, f'Holm p={item["holm_p"]:.4f}', fontsize=7,
                  va='center', transform=axis.get_yaxis_transform(), clip_on=False)
    axis.axvline(0, color='#263238', linestyle='--', linewidth=.8)
    axis.set_yticks(y, [f'$d={c["budget"]}$: SCARF $-$ {plain_method(c["baseline"])}' for c in contrasts])
    axis.tick_params(axis='y', length=0)
    axis.set_xlabel('Paired top-1 difference (percentage points); negative favors SCARF')
    axis.grid(axis='x', alpha=.22)
    axis.spines[['top', 'right', 'left']].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / 'large_paired_forest.pdf', bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75))
    for method in METHODS:
        rows = sorted([r for r in mechanism if r['method'] == method], key=lambda r: r['budget'])
        x = np.array([100 * r['mean_calibration_real_frequency_of_decoys'] for r in rows])
        entropy = np.array([r['normalized_decoy_identity_entropy'] for r in rows])
        unique = np.array([r['unique_decoy_experts_per_layer'] for r in rows])
        modal = np.array([100 * r['modal_decoy_set_fraction'] for r in rows])
        for axis, yvalues in [(axes[0], entropy), (axes[1], modal)]:
            xvalues = x if axis is axes[0] else unique
            axis.plot(xvalues, yvalues, color=COLORS[method], linewidth=1.15, alpha=.8)
            axis.scatter(xvalues, yvalues, marker=MARKERS[method], s=[24, 42, 66],
                         color=COLORS[method], label=plain_method(method), zorder=3)
            axis.annotate('', xy=(xvalues[-1], yvalues[-1]), xytext=(xvalues[-2], yvalues[-2]),
                          arrowprops={'arrowstyle': '->', 'color': COLORS[method], 'lw': 1.0})
    axes[0].set_xlabel('Public real-expert frequency of decoys (%)')
    axes[0].set_ylabel('Normalized decoy identity entropy')
    axes[0].set_title('Popularity and diversity need not align')
    axes[1].set_xlabel('Unique decoy experts per layer')
    axes[1].set_ylabel('Modal decoy-set fraction (%)')
    axes[1].set_title('Concentration persists at high budget')
    for axis in axes:
        axis.grid(alpha=.2, linewidth=.5)
        axis.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc='upper center', frameon=False,
               bbox_to_anchor=(.5, 1.13), fontsize=7)
    fig.tight_layout(rect=[0, 0, 1, .94])
    fig.savefig(FIGURES / 'large_mechanism.pdf', bbox_inches='tight')
    plt.close(fig)


def write_macros(results, paired):
    method_names = {'uniform': 'Uniform', 'popular': 'Popular', 'sblend50': 'Blend',
                    'scarf3': 'Scarf', 'cover_seq_min': 'Cover',
                    'saliency_negative': 'Negative',
                    'saliency_layer_shuffle': 'Shuffled'}
    budget_names = {1: 'Done', 4: 'Dfour', 12: 'Dtwelve', 20: 'Dtwenty'}
    lines = [
        f'\\newcommand{{\\LargeCleanTop}}{{{100 * results["clean"]["top1"]:.2f}}}',
        f'\\newcommand{{\\LargeCleanNll}}{{{results["clean"]["nll"]:.4f}}}',
        f'\\newcommand{{\\LargeCleanProb}}{{{100 * results["clean"]["mean_target_probability"]:.4f}}}',
        f'\\newcommand{{\\LargeCleanBrier}}{{{results["clean"]["brier"]:.4f}}}',
        f'\\newcommand{{\\LargeDocumentCount}}{{{paired["unique_documents"]}}}',
        f'\\newcommand{{\\LargeNegativeContrastCount}}{{{sum(c["delta_scarf_minus_baseline_pp"] < 0 for c in paired["primary_contrasts"])}}}',
    ]
    for method, method_name in method_names.items():
        for d, budget_name in budget_names.items():
            item = results[f'{method}_d{d}']
            stem = f'\\Large{method_name}{budget_name}'
            lines += [
                f'\\newcommand{{{stem}Top}}{{{100 * item["top1"]:.2f}}}',
                f'\\newcommand{{{stem}Nll}}{{{item["nll"]:.4f}}}',
                f'\\newcommand{{{stem}Prob}}{{{100 * item["mean_target_probability"]:.2f}}}',
                f'\\newcommand{{{stem}Brier}}{{{item["brier"]:.4f}}}',
                f'\\newcommand{{{stem}ExactBlock}}{{{100 * item["block_exact_recovery"]:.2f}}}',
                f'\\newcommand{{{stem}Tail}}{{{100 * item["target_probability_above_0.9"]:.2f}}}',
            ]
    for item in paired['primary_contrasts']:
        stem = f'\\LargeDelta{method_names[item["baseline"]]}{budget_names[item["budget"]]}'
        lo, hi = item['ci95_pp']
        lines += [
            f'\\newcommand{{{stem}}}{{{item["delta_scarf_minus_baseline_pp"]:+.4f}}}',
            f'\\newcommand{{{stem}Low}}{{{lo:+.4f}}}',
            f'\\newcommand{{{stem}High}}{{{hi:+.4f}}}',
            f'\\newcommand{{{stem}Holm}}{{{item["holm_p"]:.4f}}}',
        ]
    (RESULTS / 'large_macros.tex').write_text('\n'.join(lines) + '\n')


def main():
    aggregate_path = RESULTS / 'large_audit.json'
    if not aggregate_path.exists():
        raise SystemExit('Large audit is not complete: results/large_audit.json is missing')
    aggregate = json.loads(aggregate_path.read_text())['results']
    expected = {f'{method}_d{d}' for method in METHODS for d in BUDGETS}
    assert expected.issubset(aggregate) and 'clean' in aggregate
    arrays = {}
    checks = 0
    labels_reference = None
    documents_reference = None
    for stem, keys in [('clean', ['clean'])] + [
            (method, [f'{method}_d{d}' for d in BUDGETS]) for method in METHODS]:
        payload = json.loads((RESULTS / f'large_{stem}.json').read_text())['results']
        archive = np.load(RESULTS / f'large_{stem}.npz')
        labels = archive['labels']; documents = archive['documents']
        if labels_reference is None:
            labels_reference = labels; documents_reference = documents
        assert np.array_equal(labels, labels_reference)
        assert np.array_equal(documents, documents_reference)
        checks += 2
        for key in keys:
            prefix = '' if key == 'clean' else key + '_'
            item = {name: archive[prefix + name] for name in
                    ['top', 'nll', 'prob', 'brier', 'confidence']}
            item['labels'] = labels
            arrays[key] = item
            recomputed = metrics_from_arrays(item)
            for metric, value in recomputed.items():
                assert abs(payload[key][metric] - value) < 1e-10, (key, metric)
                assert abs(aggregate[key][metric] - value) < 1e-10, (key, metric)
                checks += 2
    full_real = np.load(DATA / 'idx_100981377_131072.npy', mmap_mode='r')
    full_labels = np.load(DATA / 'labels_100981377_131072.npy', mmap_mode='r')
    full_documents = np.load(DATA / 'document_ids_100981377_131072.npy', mmap_mode='r')
    blocks = np.load(DATA / 'large_audit_selected_blocks.npy')
    indices = (blocks[:, None] * 32 + np.arange(32)[None, :]).ravel()
    assert np.array_equal(labels_reference, full_labels[indices])
    assert np.array_equal(documents_reference, full_documents[indices])
    assert len(indices) == 32768 and len(blocks) == 1024
    checks += 3
    real = np.asarray(full_real[indices])
    calibration = np.asarray(np.load(DATA / 'idx_100915841_65536.npy', mmap_mode='r')[:16384])
    paired = paired_analysis(arrays, documents_reference)
    mechanism, invariant_checks = mechanism_analysis(real, calibration)
    checks += invariant_checks
    make_table(aggregate, BUDGETS, RESULTS / 'large_full_tabular.tex', full=True)
    make_table(aggregate, [4, 12, 20], RESULTS / 'large_main_tabular.tex', full=False)
    make_tail_table(aggregate, RESULTS / 'large_tail_tabular.tex')
    make_figures(aggregate, paired, mechanism)
    write_macros(aggregate, paired)
    report = {
        'all_checks_passed': True, 'check_count': checks,
        'defended_configurations': len(expected),
        'construction_invariant_checks': invariant_checks, 'scored_tokens': 32768,
        'scored_blocks': 1024, 'source_tokens': 131072,
        'selected_source_documents': paired['unique_documents'],
        'primary_contrasts': paired['primary_contrasts'],
        'mechanism_records': mechanism,
    }
    (RESULTS / 'large_verification.json').write_text(json.dumps(report, indent=2))
    (RESULTS / 'large_statistics.json').write_text(json.dumps(paired, indent=2))
    (RESULTS / 'large_mechanism_stats.json').write_text(json.dumps(mechanism, indent=2))
    print(json.dumps({'all_checks_passed': True, 'check_count': checks,
                      'configurations': len(expected),
                      'selected_documents': paired['unique_documents'],
                      'primary_contrasts': paired['primary_contrasts']}, indent=2))


if __name__ == '__main__':
    main()
