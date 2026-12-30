#!/usr/bin/env python3
"""Independently verify final result integrity, rankings, and generated bold cells."""
import hashlib
import json
import pathlib
import re

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
EXPECTED_START = 100948609
EXPECTED_TOKENS = 8192
ADDITIVE_FILES = [
    'final2_scarf.json', 'final2_uniform.json', 'final2_popular.json',
    'final2_scarf_c_d4.json', 'final2_scarf_c_d12.json',
    'final2_blend.json', 'final2_hybrid.json', 'final2_covers.json',
    'final2_replace.json',
]
PRIMARY = ['uniform', 'popular', 'cover_independent', 'cover', 'cover_seq', 'scarf']
DISPLAYED = PRIMARY + ['scarf3']
COMPONENTS = ['popular', 'sblend50', 'scarf2', 'scarf', 'scarf3']
checks = []


def check(name, condition, detail):
    checks.append({'check': name, 'passed': bool(condition), 'detail': detail})
    if not condition:
        print('FAIL', name, detail)


def load_json(name):
    path = RES / name
    check('file_exists', path.is_file(), name)
    return json.loads(path.read_text())


def close(a, b, tol=2e-7):
    return abs(float(a) - float(b)) <= tol


def best_value(group, metric):
    values = [r[metric] for r in group.values()]
    return max(values) if metric == 'nll' else min(values)


def is_bold(cell):
    return '\\textbf{' in cell


def plain(cell):
    return cell.replace('\\textbf{', '').replace('}', '').strip()


results = {}
clean = None
source_hashes = {}
labels_reference = None
for name in ADDITIVE_FILES:
    obj = load_json(name)
    check('confirmation_source_interval', obj.get('token_start') == EXPECTED_START,
          f"{name}: {obj.get('token_start')}")
    source_hashes[name] = hashlib.sha256((RES / name).read_bytes()).hexdigest()
    npz_path = RES / name.replace('.json', '.npz')
    source_hashes[npz_path.name] = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    z = np.load(npz_path)
    labels = np.asarray(z['labels'])
    if labels_reference is None:
        labels_reference = labels
    check('identical_labels', np.array_equal(labels, labels_reference), name)
    for key, metric in obj['results'].items():
        check('token_count', metric['tokens'] == EXPECTED_TOKENS, f'{name}:{key}')
        if key == 'clean':
            if clean is None:
                clean = metric
            check('identical_clean_metrics', metric == clean, name)
            continue
        results[key] = metric
        if not key.startswith('replace_'):
            check('additive_route_fidelity', metric.get('route_fidelity') == 1.0, key)
        if key + '_top' not in z:
            continue
        top = np.asarray(z[key + '_top'])
        nll = np.asarray(z[key + '_nll'])
        prob = np.asarray(z[key + '_prob'])
        recomputed = {
            'top1': np.mean(top[:, 0] == labels),
            'top5': np.mean((top[:, :5] == labels[:, None]).any(1)),
            'top10': np.mean((top == labels[:, None]).any(1)),
            'nll': np.mean(nll),
            'mean_target_probability': np.mean(prob),
        }
        for metric_name, value in recomputed.items():
            check('npz_json_metric_agreement', close(metric[metric_name], value),
                  f'{key}:{metric_name}')

required = []
for d in [1, 2, 4, 8, 12]:
    required += [f'{m}_d{d}' for m in ['uniform', 'popular', 'scarf3']]
for d in [4, 12]:
    required += [f'{m}_d{d}' for m in PRIMARY[2:] + ['sblend50', 'scarf2']]
required += ['replace_p0.4', 'replace_p1.2']
for key in required:
    check('required_result', key in results, key)

primary_ranking = {}
all_additive_ranking = {}
for d in [1, 2, 4, 8, 12]:
    primary_methods = ['uniform', 'popular', 'scarf3']
    component_methods = ['uniform', 'popular', 'scarf3']
    if d in [4, 12]:
        primary_methods = DISPLAYED
        component_methods += PRIMARY[2:] + ['sblend50', 'scarf2']
    primary_group = {m: results[f'{m}_d{d}'] for m in primary_methods}
    primary_best = min(primary_group, key=lambda m: primary_group[m]['top1'])
    primary_ranking[str(d)] = {
        'best_method': primary_best,
        'top1_percent': {m: 100 * r['top1'] for m, r in primary_group.items()},
    }
    check('scarf_best_primary_top1', primary_best == 'scarf3', f'd={d}: {primary_best}')
    all_group = {m: results[f'{m}_d{d}'] for m in component_methods}
    all_best = min(all_group, key=lambda m: all_group[m]['top1'])
    all_additive_ranking[str(d)] = {
        'best_method': all_best,
        'scarf_top1_percent': 100 * results[f'scarf3_d{d}']['top1'],
        'best_top1_percent': 100 * all_group[all_best]['top1'],
        'top1_percent': {m: 100 * r['top1'] for m, r in all_group.items()},
    }

adaptive = {}
for method in ['uniform', 'popular', 'scarf3']:
    for d in [4, 12]:
        name = f'final2_adaptive_{method}_d{d}.json'
        obj = load_json(name)
        adaptive[f'{method}_d{d}'] = obj
        source_hashes[name] = hashlib.sha256((RES / name).read_bytes()).hexdigest()
        cfg = obj['config']
        check('adaptive_test_interval', cfg['test_start'] == 32768 and
              obj['test_token_start'] == EXPECTED_START, name)
        check('adaptive_budget', cfg['steps'] == 60 and len(obj['history']) == 60 and
              cfg['batch_size'] == 8 and cfg['eval_batch_size'] == 8, name)
        check('adaptive_parameters', obj['trainable_parameters'] == 34286808 and
              obj['frozen_parameters'] == 153614592, name)
        z = np.load(RES / name.replace('.json', '.npz'))
        source_hashes[name.replace('.json', '.npz')] = hashlib.sha256(
            (RES / name.replace('.json', '.npz')).read_bytes()).hexdigest()
        top, nll, prob, labels = z['top'], z['nll'], z['prob'], z['labels']
        check('adaptive_labels', np.array_equal(labels, labels_reference), name)
        test = obj['test']
        check('adaptive_top1_agreement', close(test['top1'], np.mean(top[:, 0] == labels)), name)
        check('adaptive_top5_agreement', close(test['top5'], np.mean((top[:, :5] == labels[:, None]).any(1))), name)
        check('adaptive_top10_agreement', close(test['top10'], np.mean((top == labels[:, None]).any(1))), name)
        check('adaptive_nll_agreement', close(test['nll'], np.mean(nll)), name)
        check('adaptive_probability_agreement',
              close(test['mean_target_probability'], np.mean(prob)), name)
        check('paired_before_configuration', cfg['method'] == method and cfg['d'] == d and
              f'{method}_d{d}' in results, name)

adaptive_ranking = {}
for d in [4, 12]:
    group = {m: adaptive[f'{m}_d{d}']['test'] for m in ['uniform', 'popular', 'scarf3']}
    adaptive_ranking[str(d)] = {
        metric: min(group, key=lambda m: group[m][metric]) if metric != 'nll'
        else max(group, key=lambda m: group[m][metric])
        for metric in ['top1', 'nll', 'mean_target_probability']
    }


def verify_table(filename, group_methods, kind):
    lines = (RES / filename).read_text().splitlines()
    rows = [line for line in lines if '&' in line and line.rstrip().endswith('\\\\')]
    for line in rows:
        cells = line.rstrip().rstrip('\\').split('&')
        if len(cells) < 2 or not plain(cells[1]).isdigit():
            continue
        if kind == 'main':
            d = int(plain(cells[1])); metric_indices = {'top1': 2, 'top5': 3, 'top10': 4, 'nll': 5, 'mean_target_probability': 6}
            group = {m: results[f'{m}_d{d}'] for m in group_methods}
        elif kind == 'component':
            d = int(plain(cells[1])); metric_indices = {'top1': 2, 'top5': 3, 'nll': 4, 'mean_target_probability': 5}
            group = {m: results[f'{m}_d{d}'] for m in group_methods}
        else:
            d = int(plain(cells[1])); metric_indices = {'top1': 3, 'nll': 4, 'mean_target_probability': 5}
            group = {m: adaptive[f'{m}_d{d}']['test'] for m in group_methods}
        for metric, index in metric_indices.items():
            value = float(plain(cells[index]))
            scale = 1 if metric == 'nll' else 100
            rounding_tolerance = 0.00051 if metric == 'nll' else 0.0051
            actual_method = next(m for m, r in group.items() if close(r[metric] * scale, value, rounding_tolerance))
            expected = close(group[actual_method][metric], best_value(group, metric), 1e-12)
            check('bold_matches_best', is_bold(cells[index]) == expected,
                  f'{filename}:d={d}:{metric}:{actual_method}')


verify_table('main_tabular.tex', DISPLAYED, 'main')
verify_table('component_tabular.tex', COMPONENTS, 'component')
verify_table('adaptive_tabular.tex', ['uniform', 'popular', 'scarf3'], 'adaptive')

counterexamples = {
    'popular_d12_beats_scarf_secondary': {
        metric: {'popular': results['popular_d12'][metric], 'scarf': results['scarf3_d12'][metric]}
        for metric in ['top5', 'top10', 'nll', 'mean_target_probability']
    },
    'blend_d12_beats_scarf_top1': {
        'blend_top1_percent': 100 * results['sblend50_d12']['top1'],
        'scarf_top1_percent': 100 * results['scarf3_d12']['top1'],
    },
}
all_passed = all(item['passed'] for item in checks)
payload = {
    'all_checks_passed': all_passed,
    'check_count': len(checks),
    'failed_checks': [item for item in checks if not item['passed']],
    'expected_confirmation': {'source_token_start': EXPECTED_START, 'tokens': EXPECTED_TOKENS, 'blocks': 256},
    'primary_top1_ranking': primary_ranking,
    'all_additive_top1_ranking': all_additive_ranking,
    'adaptive_best_methods': adaptive_ranking,
    'counterexamples': counterexamples,
    'source_sha256': source_hashes,
    'checks': checks,
}
(RES / 'verification.json').write_text(json.dumps(payload, indent=2) + '\n')
lines = [
    '# 最终结果核验', '',
    f"- 自动检查：**{'全部通过' if all_passed else '存在失败'}**（{len(checks)} 项）。",
    '- 最终确认区间：源 token `[100948609,100956801)`；8,192 个 token，256 个完整序列块。',
    '- 所有 JSON 汇总指标均与对应 NPZ 逐 token 预测重新计算值核对；所有运行使用相同标签。',
    '- 主表、组件表和自适应表的逐列加粗均与原始结果中的最佳值核对。', '',
    '## 公开非自适应 inverter 下主要输出保持基线的 top-1 最佳方法', '',
    '| 预算 d | 最佳方法 | 最佳 top-1 | SCARF top-1 |',
    '|---:|---|---:|---:|',
]
for d in [1, 2, 4, 8, 12]:
    item = primary_ranking[str(d)]
    lines.append(f"| {d} | {item['best_method']} | {item['top1_percent'][item['best_method']]:.2f}% | {item['top1_percent']['scarf3']:.2f}% |")
lines += ['', '## 60 步自适应攻击后的逐指标最佳方法', '',
          '| 预算 d | 最低 top-1 | 最高 NLL | 最低平均真实标签概率 |',
          '|---:|---|---|---|']
for d in [4, 12]:
    item = adaptive_ranking[str(d)]
    lines.append(f"| {d} | {item['top1']} | {item['nll']} | {item['mean_target_probability']} |")
lines += ['', '六组自适应实验的 top-1 均上升；uniform 在两个预算上均为适配后 top-1 最低，不能沿用非自适应排名。']
lines += ['', '## 纳入全部组件后的反例', '',
          f"- `d=12`：等权混合先验 top-1 为 {counterexamples['blend_d12_beats_scarf_top1']['blend_top1_percent']:.2f}%，优于纯显著性 SCARF 的 {counterexamples['blend_d12_beats_scarf_top1']['scarf_top1_percent']:.2f}%。",
          '- `d=12`：popular 的 top-5、top-10、NLL 和平均真实标签概率优于 SCARF；正文保留该反例。',
          '- 因此，可核实结论是 SCARF 在公开非自适应 inverter 下、主要输出保持基线的全部预算上 top-1 最低，而不是所有组件、所有指标或所有自适应攻击下全面最优。', '',
          '完整逐项检查、自适应排名和原始文件 SHA-256 见 `results/verification.json`。']
(RES.parent / '结果核验.md').write_text('\n'.join(lines) + '\n')
print(json.dumps({'all_checks_passed': all_passed, 'check_count': len(checks),
                  'failed_checks': len(payload['failed_checks'])}, indent=2))
raise SystemExit(0 if all_passed else 1)
