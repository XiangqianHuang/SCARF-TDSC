#!/usr/bin/env python3
"""Independently audit TDSC results, LaTeX sources, figures, and final PDFs."""
import hashlib
import json
import math
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
checks = []


def check(name, condition, detail=''):
    checks.append({'name': name, 'passed': bool(condition), 'detail': detail})


def plain(cell):
    cell = cell.replace('\\method{}', 'SCARF').replace('\\%', '')
    cell = re.sub(r'\\textbf\{([^{}]*)\}', r'\1', cell)
    return cell.strip()


def number(cell):
    match = re.search(r'[+-]?\d+(?:\.\d+)?', plain(cell))
    if not match:
        raise ValueError(cell)
    return float(match.group())


def bold(cell):
    return '\\textbf{' in cell


def rows(path):
    output = []
    for line in path.read_text().splitlines():
        if '&' not in line or not line.rstrip().endswith('\\\\'):
            continue
        cells = line.rstrip().rstrip('\\').split('&')
        if len(cells) > 1 and plain(cells[1]).isdigit():
            output.append(cells)
    return output


large = json.loads((RES / 'large_audit.json').read_text())['results']
method_labels = {
    'Uniform': 'uniform', 'Popular': 'popular', 'Equal blend': 'sblend50',
    'SCARF': 'scarf3', 'Sequence cover': 'cover_seq_min',
    'Negative saliency': 'saliency_negative',
    'Layer-shuffled saliency': 'saliency_layer_shuffle',
}
for filename, metrics, expected_rows in [
    ('large_full_tabular.tex', ['top1', 'top5', 'top10', 'nll', 'mean_target_probability', 'brier'], 49),
    ('large_main_tabular.tex', ['top1', 'nll', 'mean_target_probability', 'brier'], 21),
]:
    table_rows = rows(RES / filename)
    check(filename + '_row_count', len(table_rows) == expected_rows, str(len(table_rows)))
    for cells in table_rows:
        method = method_labels[plain(cells[0])]
        d = int(plain(cells[1]))
        for offset, metric in enumerate(metrics, start=2):
            observed = number(cells[offset])
            actual = large[f'{method}_d{d}'][metric]
            scale = 1 if metric in ('nll', 'brier') else 100
            tolerance = 0.00051 if metric in ('nll', 'brier', 'mean_target_probability') else 0.0051
            check(filename + '_value', math.isclose(observed, actual * scale, abs_tol=tolerance),
                  f'{method}:d={d}:{metric}')
            group = [large[f'{m}_d{d}'][metric] for m in method_labels.values()]
            best = max(group) if metric in ('nll', 'brier') else min(group)
            check(filename + '_bold', bold(cells[offset]) == math.isclose(actual, best, abs_tol=1e-12),
                  f'{method}:d={d}:{metric}')

large_statistics = json.loads((RES / 'large_statistics.json').read_text())
ci_rows = rows(RES / 'large_ci_tabular.tex')
check('large_ci_row_count', len(ci_rows) == 49, str(len(ci_rows)))
for cells in ci_rows:
    method = method_labels[plain(cells[0])]
    d = int(plain(cells[1]))
    key = f'{method}_d{d}'
    check('large_ci_point', math.isclose(number(cells[2]), large[key]['top1'] * 100, abs_tol=.0051), key)
    interval_values = [float(x) for x in re.findall(r'[+-]?\d+(?:\.\d+)?', plain(cells[3]))]
    expected_interval = large_statistics['top1_ci95_percent'][key]
    check('large_ci_interval', len(interval_values) == 2 and
          all(math.isclose(a, b, abs_tol=.0051) for a, b in zip(interval_values, expected_interval)), key)

# Verify the secondary large-audit tables independently of their generator.
tail_rows = rows(RES / 'large_tail_tabular.tex')
check('large_tail_row_count', len(tail_rows) == 49, str(len(tail_rows)))
for cells in tail_rows:
    method = method_labels[plain(cells[0])]
    d = int(plain(cells[1]))
    item = large[f'{method}_d{d}']
    for index, metric, scale, tolerance in [
        (2, 'block_exact_recovery', 100, .0051),
        (3, 'block_at_least_80pct_recovery', 100, .0051),
        (4, 'target_probability_above_0.9', 100, .0051),
        (5, 'top1_ece_10bin', 1, .00051),
    ]:
        check('large_tail_value', math.isclose(number(cells[index]), item[metric] * scale,
                                               abs_tol=tolerance), f'{method}:d={d}:{metric}')

paired_rows = []
for line in (RES / 'large_paired_tabular.tex').read_text().splitlines():
    if '&' in line and line.rstrip().endswith('\\\\') and '$d=' in line:
        paired_rows.append(line.rstrip().rstrip('\\').split('&'))
check('large_paired_row_count', len(paired_rows) == 6, str(len(paired_rows)))
contrast_lookup = {(c['budget'], c['baseline']): c
                   for c in large_statistics['primary_contrasts']}
for cells in paired_rows:
    d = int(number(cells[0]))
    baseline = method_labels[plain(cells[1])]
    item = contrast_lookup[(d, baseline)]
    expected_values = [
        (2, large[f'scarf3_d{d}']['top1'] * 100, .0051, 'scarf_top1'),
        (3, large[f'{baseline}_d{d}']['top1'] * 100, .0051, 'baseline_top1'),
        (4, item['delta_scarf_minus_baseline_pp'], .0051, 'delta'),
        (6, item['holm_p'], .000051, 'holm_p'),
    ]
    for index, expected, tolerance, name in expected_values:
        check('large_paired_value', math.isclose(number(cells[index]), expected,
                                                 abs_tol=tolerance), f'{baseline}:d={d}:{name}')
    interval_values = [float(x) for x in re.findall(r'[+-]?\d+(?:\.\d+)?', plain(cells[5]))]
    check('large_paired_interval', len(interval_values) == 2 and
          all(math.isclose(a, b, abs_tol=.0051)
              for a, b in zip(interval_values, item['ci95_pp'])), f'{baseline}:d={d}:ci')

mechanism = json.loads((RES / 'large_mechanism_stats.json').read_text())
mechanism_lookup = {(r['method'], r['budget']): r for r in mechanism}
mechanism_rows = rows(RES / 'large_mechanism_tabular.tex')
check('large_mechanism_row_count', len(mechanism_rows) == 14, str(len(mechanism_rows)))
for cells in mechanism_rows:
    method = method_labels[plain(cells[0])]
    d = int(plain(cells[1]))
    item = mechanism_lookup[(method, d)]
    for index, metric, scale, tolerance in [
        (2, 'mean_calibration_real_frequency_of_decoys', 100, .0051),
        (3, 'normalized_decoy_identity_entropy', 1, .00051),
        (4, 'unique_decoy_experts_per_layer', 1, .051),
        (5, 'modal_decoy_set_fraction', 100, .051),
    ]:
        check('large_mechanism_value', math.isclose(number(cells[index]), item[metric] * scale,
                                                    abs_tol=tolerance), f'{method}:d={d}:{metric}')

adaptive = json.loads((RES / 'adaptive_expanded_statistics.json').read_text())
run_rows = rows(RES / 'adaptive_expanded_runs_tabular.tex')
check('adaptive_run_row_count', len(run_rows) == 33, str(len(run_rows)))
record_lookup = {(r['method'], r['budget'], r['seed'], r['steps']): r
                 for r in adaptive['summaries'] for r in r['runs']}
record_lookup.update({(r['method'], r['budget'], r['seed'], r['steps']): r
                      for r in adaptive['budget_sensitivity']})
for cells in run_rows:
    method = method_labels[plain(cells[0])]
    key = (method, int(plain(cells[1])), int(plain(cells[3])), int(plain(cells[2])))
    record = record_lookup[key]
    for index, metric, scale, tolerance in [
        (4, 'top1', 100, .0051), (5, 'top5', 100, .0051),
        (6, 'top10', 100, .0051), (7, 'nll', 1, .00051),
        (8, 'mean_target_probability', 100, .00051),
    ]:
        check('adaptive_run_value', math.isclose(number(cells[index]), record[metric] * scale, abs_tol=tolerance),
              str(key) + ':' + metric)

summary_rows = rows(RES / 'adaptive_expanded_summary_tabular.tex')
check('adaptive_summary_row_count', len(summary_rows) == 9, str(len(summary_rows)))
for cells in summary_rows:
    method = method_labels[plain(cells[0])]
    d = int(plain(cells[1]))
    item = next(s for s in adaptive['summaries'] if s['method'] == method and s['budget'] == d)
    group = [s for s in adaptive['summaries'] if s['budget'] == d]
    check('adaptive_summary_before', math.isclose(number(cells[2]), item['before']['top1'] * 100,
                                                  abs_tol=.0051), f'{method}:d={d}')
    mean_sd = [float(x) for x in re.findall(r'[+-]?\d+(?:\.\d+)?', plain(cells[3]))]
    check('adaptive_summary_mean_sd', len(mean_sd) == 2 and
          math.isclose(mean_sd[0], item['top1_mean'] * 100, abs_tol=.0051) and
          math.isclose(mean_sd[1], item['top1_sd'] * 100, abs_tol=.0051), f'{method}:d={d}')
    range_parts = plain(cells[4]).split('--')
    range_values = [number(part) for part in range_parts]
    check('adaptive_summary_range', len(range_values) == 2 and
          math.isclose(range_values[0], item['top1_min'] * 100, abs_tol=.0051) and
          math.isclose(range_values[1], item['top1_max'] * 100, abs_tol=.0051), f'{method}:d={d}')
    check('adaptive_summary_nll', math.isclose(number(cells[5]), item['nll_mean'],
                                               abs_tol=.00051), f'{method}:d={d}')
    check('adaptive_summary_probability', math.isclose(number(cells[6]),
                                                       item['mean_target_probability_mean'] * 100,
                                                       abs_tol=.0051), f'{method}:d={d}')
    best_top = min(s['top1_mean'] for s in group)
    check('adaptive_summary_top_bold', bold(cells[3]) == math.isclose(item['top1_mean'], best_top, abs_tol=1e-12),
          f'{method}:d={d}')
    check('adaptive_summary_nll_bold', bold(cells[5]) == math.isclose(item['nll_mean'], max(s['nll_mean'] for s in group), abs_tol=1e-12),
          f'{method}:d={d}')
    check('adaptive_summary_prob_bold', bold(cells[6]) == math.isclose(item['mean_target_probability_mean'], min(s['mean_target_probability_mean'] for s in group), abs_tol=1e-12),
          f'{method}:d={d}')

budget_rows = rows(RES / 'adaptive_budget_tabular.tex')
check('adaptive_budget_row_count', len(budget_rows) == 6, str(len(budget_rows)))
for cells in budget_rows:
    method = method_labels[plain(cells[0])]
    d = int(plain(cells[1]))
    r60 = next(run for summary in adaptive['summaries']
               if summary['method'] == method and summary['budget'] == d
               for run in summary['runs'] if run['seed'] == 7300)
    r120 = next(r for r in adaptive['budget_sensitivity']
                if r['method'] == method and r['budget'] == d and r['seed'] == 7300)
    for index, expected, tolerance, name in [
        (2, r60['top1'] * 100, .0051, 'top1_60'),
        (3, r120['top1'] * 100, .0051, 'top1_120'),
        (4, (r120['top1'] - r60['top1']) * 100, .0051, 'delta'),
        (5, r120['nll'], .00051, 'nll_120'),
        (6, r120['mean_target_probability'] * 100, .00051, 'probability_120'),
    ]:
        check('adaptive_budget_value', math.isclose(number(cells[index]), expected,
                                                    abs_tol=tolerance), f'{method}:d={d}:{name}')

macro_text = (RES / 'large_macros.tex').read_text() + '\n' + (RES / 'adaptive_expanded_macros.tex').read_text()
macros = dict(re.findall(r'\\newcommand\{\\([A-Za-z]+)\}\{([^{}]*)\}', macro_text))
for suffix, key, scale, tolerance in [('Top', 'top1', 100, .0051),
                                      ('Nll', 'nll', 1, .000051),
                                      ('Prob', 'mean_target_probability', 100, .000051),
                                      ('Brier', 'brier', 1, .000051)]:
    macro = f'LargeClean{suffix}'
    check('large_clean_macro', math.isclose(float(macros[macro]), large['clean'][key] * scale,
                                            abs_tol=tolerance), macro)
for method, stem in [('scarf3', 'Scarf'), ('uniform', 'Uniform'), ('popular', 'Popular'), ('sblend50', 'Blend')]:
    for d, budget in [(4, 'Dfour'), (12, 'Dtwelve'), (20, 'Dtwenty')]:
        macro = f'Large{stem}{budget}Top'
        check('large_macro_value', math.isclose(float(macros[macro]), large[f'{method}_d{d}']['top1'] * 100, abs_tol=.0051), macro)
for method, stem in [('scarf3', 'Scarf'), ('saliency_negative', 'Negative'),
                     ('saliency_layer_shuffle', 'Shuffled')]:
    macro = f'Large{stem}DoneTop'
    check('large_d1_control_macro', math.isclose(float(macros[macro]),
                                                 large[f'{method}_d1']['top1'] * 100,
                                                 abs_tol=.0051), macro)
for method, stem in [('scarf3', 'Scarf'), ('uniform', 'Uniform'), ('popular', 'Popular')]:
    for d, budget in [(4, 'Dfour'), (8, 'Deight'), (12, 'Dtwelve')]:
        item = next(s for s in adaptive['summaries'] if s['method'] == method and s['budget'] == d)
        for suffix, key, scale, tolerance in [
            ('Before', 'before', 100, .0051), ('Mean', 'top1_mean', 100, .0051),
            ('Sd', 'top1_sd', 100, .000051), ('Min', 'top1_min', 100, .000051),
            ('Max', 'top1_max', 100, .000051), ('Nll', 'nll_mean', 1, .000051),
            ('Prob', 'mean_target_probability_mean', 100, .000051),
        ]:
            macro = f'Adapt{stem}{budget}{suffix}'
            expected = item[key]['top1'] if key == 'before' else item[key]
            check('adaptive_macro_value', math.isclose(float(macros[macro]), expected * scale,
                                                       abs_tol=tolerance), macro)
        if d in (4, 12):
            r60 = next(run for run in item['runs'] if run['seed'] == 7300)
            r120 = next(run for run in adaptive['budget_sensitivity']
                        if run['method'] == method and run['budget'] == d and run['seed'] == 7300)
            macro = f'AdaptSteps{stem}{budget}Delta'
            check('adaptive_step_macro', math.isclose(float(macros[macro]),
                                                      (r120['top1'] - r60['top1']) * 100,
                                                      abs_tol=.000051), macro)

for d, budget in [(4, 'Dfour'), (12, 'Dtwelve'), (20, 'Dtwenty')]:
    item = large[f'scarf3_d{d}']
    for suffix, key in [('ExactBlock', 'block_exact_recovery'),
                        ('Tail', 'target_probability_above_0.9')]:
        macro = f'LargeScarf{budget}{suffix}'
        check('large_tail_macro', math.isclose(float(macros[macro]), item[key] * 100,
                                               abs_tol=.0051), macro)
negative_count = sum(c['delta_scarf_minus_baseline_pp'] < 0
                     for c in large_statistics['primary_contrasts'])
check('large_negative_count_macro', int(macros['LargeNegativeContrastCount']) == negative_count)
all_adapted = [run for summary in adaptive['summaries'] for run in summary['runs']]
all_adapted += adaptive['budget_sensitivity']
increased_count = 0
for run in all_adapted:
    before = next(summary['before']['top1'] for summary in adaptive['summaries']
                  if summary['method'] == run['method'] and summary['budget'] == run['budget'])
    increased_count += run['top1'] > before
check('adaptive_increased_count_macro', int(macros['AdaptIncreasedRunCount']) == increased_count)
for metric, macro, higher in [('top1_mean', 'AdaptScarfBestMeanCount', False),
                              ('nll_mean', 'AdaptScarfBestNllCount', True)]:
    count = 0
    for d in (4, 8, 12):
        group = [summary for summary in adaptive['summaries'] if summary['budget'] == d]
        scarf = next(summary for summary in group if summary['method'] == 'scarf3')
        best = max(s[metric] for s in group) if higher else min(s[metric] for s in group)
        count += scarf[metric] == best
    check('adaptive_best_count_macro', int(macros[macro]) == count, macro)

source_paths = [ROOT / 'main.tex', ROOT / 'supplement.tex',
                *sorted((ROOT / 'sections').glob('*.tex'))]
source_text = '\n'.join(path.read_text() for path in source_paths)
referenced_macros = set(re.findall(r'\\((?:Large|Adapt)[A-Za-z]+)', source_text))
check('all_result_macros_defined', referenced_macros.issubset(macros),
      ','.join(sorted(referenced_macros - set(macros))))

# Confirm that the three underlying result layers still pass independently of
# the manuscript checks. Their counts are kept separate from TDSC checks.
for report_name, expected_count in [
    ('verification.json', 474),
    ('large_verification.json', 1566),
    ('adaptive_expanded_statistics.json', 583),
]:
    report = json.loads((RES / report_name).read_text())
    check(report_name + '_all_passed', report.get('all_checks_passed') is True)
    check(report_name + '_check_count', report.get('check_count') == expected_count,
          str(report.get('check_count')))

abstract = (ROOT / 'sections/abstract.tex').read_text()
abstract_plain = re.sub(r'\\[A-Za-z]+(?:\[[^]]*\])?(?:\{[^{}]*\})?', ' ', abstract)
abstract_plain = re.sub(r'[{}$\\]', ' ', abstract_plain)
abstract_words = len(abstract_plain.split())
check('abstract_100_200_words', 100 <= abstract_words <= 200, str(abstract_words))
main = (ROOT / 'main.tex').read_text()
title = re.search(r'\\title\{([^{}]+)\}', main).group(1)
title_words = len(title.split())
check('title_at_most_20_words', title_words <= 20, str(title_words))
keyword_match = re.search(r'\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}', main, re.S)
check('ieee_keyword_block_present', keyword_match is not None)
keywords = [item.strip().rstrip('.') for item in keyword_match.group(1).split(',')] if keyword_match else []
check('keywords_5_to_8', 5 <= len(keywords) <= 8, str(len(keywords)))
check('named_author_main', r'\author{Xiangqian Huang' in main)
check('named_author_supplement', r'\author{Xiangqian Huang' in (ROOT / 'supplement.tex').read_text())
check('no_placeholder_affiliation',
      not re.search(r'Affiliation withheld|author@example|example\.com|TODO|PLACEHOLDER', source_text, re.I))

# Every bibliography entry must be cited, and every citation must resolve.
bib_text = (ROOT / 'references.bib').read_text()
bib_keys = set(re.findall(r'@\w+\s*\{\s*([^,\s]+)', bib_text))
cited_keys = set()
for group in re.findall(r'\\cite\w*\s*(?:\[[^]]*\]\s*){0,2}\{([^{}]+)\}', source_text):
    cited_keys.update(item.strip() for item in group.split(','))
check('bibliography_entry_count', len(bib_keys) == 29, str(len(bib_keys)))
check('all_bibliography_entries_cited', bib_keys == cited_keys,
      'uncited=' + ','.join(sorted(bib_keys - cited_keys)) +
      ';missing=' + ','.join(sorted(cited_keys - bib_keys)))

# Resolve all local inputs and graphics from every authored TeX source.
tex_sources = [*source_paths, *sorted((ROOT / 'figures').glob('*.tex'))]
tex_text = '\n'.join(path.read_text() for path in tex_sources)
for target in re.findall(r'\\input\{([^{}]+)\}', tex_text):
    relative = target if pathlib.Path(target).suffix else target + '.tex'
    check('input_exists:' + target, (ROOT / relative).is_file())
for target in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^{}]+)\}', tex_text):
    check('graphic_exists:' + target, (ROOT / target).is_file())

# Reject prohibited chart types in executable figure sources, not substrings
# such as "errorbar" or ordinary prose.
plot_source = '\n'.join(path.read_text() for path in (ROOT / 'scripts').glob('*.py'))
for chart_name, pattern in [('bar', r'\.bar\s*\('), ('barh', r'\.barh\s*\('), ('pie', r'\.pie\s*\(')]:
    check('no_' + chart_name + '_charts', re.search(pattern, plot_source) is None)

# PDF page, metadata, text, and fresh-log checks.
try:
    import pypdfium2 as pdfium
except ModuleNotFoundError:
    pdfium = None
    try:
        from PyPDF2 import PdfReader
    except ImportError:
        from PyPDF2 import PdfFileReader as PdfReader
pdf_pages = {}
underfull_counts = {}
for stem in ['main', 'supplement']:
    pdf_path = ROOT / (stem + '.pdf')
    check(stem + '_pdf_exists', pdf_path.is_file() and pdf_path.stat().st_size > 0)
    if pdfium is not None:
        document = pdfium.PdfDocument(str(pdf_path))
        pdf_pages[stem] = len(document)
        metadata = document.get_metadata_dict()
        pdf_text = '\n'.join(document[index].get_textpage().get_text_range()
                             for index in range(len(document)))
    else:
        with pdf_path.open('rb') as pdf_file:
            document = PdfReader(pdf_file)
            pages = document.pages if hasattr(document, 'pages') else [
                document.getPage(index) for index in range(document.getNumPages())]
            pdf_pages[stem] = len(pages)
            info = (document.metadata if hasattr(document, 'metadata')
                    else document.getDocumentInfo())
            metadata = {str(key).lstrip('/'): str(value) for key, value in (info or {}).items()}
            pdf_text = '\n'.join((page.extract_text() if hasattr(page, 'extract_text')
                                  else page.extractText()) or '' for page in pages)
    check(stem + '_named_pdf_metadata', metadata.get('Author') == 'Xiangqian Huang',
          str(metadata.get('Author')))
    check(stem + '_pdf_title_present', bool(metadata.get('Title')), str(metadata.get('Title')))
    check(stem + '_no_placeholder_pdf_text',
          not re.search(r'Affiliation withheld|author@example|example\.com|TODO|PLACEHOLDER', pdf_text, re.I))
    check(stem + '_author_visible_in_pdf',
          'XiangqianHuang' in re.sub(r'\s+', '', pdf_text))
    log_path = ROOT / (stem + '.log')
    check(stem + '_fresh_log_exists', log_path.is_file())
    log_text = log_path.read_text()
    check(stem + '_no_overfull_boxes', 'Overfull \\' not in log_text)
    check(stem + '_no_font_warnings', 'LaTeX Font Warning' not in log_text)
    check(stem + '_no_missing_characters', 'Missing character' not in log_text)
    check(stem + '_no_unresolved_references',
          re.search(r'(Citation|Reference).*undefined|undefined references', log_text) is None)
    underfull_counts[stem] = len(re.findall(r'Underfull \\[hv]box', log_text))
check('main_tdsc_8_to_12_pages', 8 <= pdf_pages['main'] <= 12, str(pdf_pages['main']))
check('supplement_nonempty', pdf_pages['supplement'] >= 1, str(pdf_pages['supplement']))

# Hash every numeric macro/table after independently checking its values. On
# later runs, unexpected byte-level changes fail even when rounded values agree.
numeric_paths = sorted((ROOT / 'results').glob('*.tex'))
numeric_hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in numeric_paths}
hash_path = RES / 'numeric_source_hashes.json'
refresh_hashes = '--refresh-hashes' in sys.argv[1:]
if hash_path.exists() and not refresh_hashes:
    expected_hashes = json.loads(hash_path.read_text()).get('sha256', {})
    for relative, digest in numeric_hashes.items():
        check('numeric_source_hash:' + relative, expected_hashes.get(relative) == digest)
    for relative in set(expected_hashes) - set(numeric_hashes):
        check('numeric_source_retained:' + relative, False, 'missing from current sources')
else:
    check('numeric_hash_baseline_initialized', True, 'created or explicitly refreshed')
hash_path.write_text(json.dumps({'algorithm': 'sha256', 'sha256': numeric_hashes}, indent=2) + '\n')

payload = {
    'all_checks_passed': all(c['passed'] for c in checks),
    'check_count': len(checks),
    'failed_checks': [c for c in checks if not c['passed']],
    'abstract_words_approximate': abstract_words,
    'title_words': title_words,
    'keyword_count': len(keywords),
    'bibliography_entries': len(bib_keys),
    'pdf_pages': pdf_pages,
    'underfull_counts_informational': underfull_counts,
    'numeric_sources_hashed': len(numeric_hashes),
    'large_full_rows': 49,
    'large_main_rows': 21,
    'adaptive_run_rows': 33,
    'raw_result_checks': 474 + 1566 + 583,
    'checks': checks,
}
(RES / 'tdsc_verification.json').write_text(json.dumps(payload, indent=2) + '\n')
print(json.dumps({k: v for k, v in payload.items() if k != 'checks'}, indent=2))
raise SystemExit(0 if payload['all_checks_passed'] else 1)
