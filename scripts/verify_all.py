#!/usr/bin/env python3
"""Recompute or summarize all SCARF result and TDSC delivery checks."""
import json
import pathlib
import runpy
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SUMMARY_ONLY = '--summary-only' in sys.argv[1:]


def run_script(relative):
    path = ROOT / relative
    if not path.is_file():
        raise SystemExit(f'Missing verification script: {relative}')
    try:
        runpy.run_path(str(path), run_name='__main__')
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise


if not SUMMARY_ONLY:
    # These analyses recompute reported statistics from the included JSON/NPZ
    # measurements. They do not perform model inference or adaptive training.
    for relative in [
        'scripts/verify_results.py',
        'scripts/analyze_large_audit.py',
        'scripts/analyze_adaptive_expansion.py',
        'scripts/make_tdsc_figures.py',
    ]:
        run_script(relative)

# Always audit the frozen tables, manuscript, bibliography, figures, and PDFs.
run_script('scripts/verify_tdsc.py')

report_specs = {
    'historical': 'verification.json',
    'large_audit': 'large_verification.json',
    'adaptive': 'adaptive_expanded_statistics.json',
    'tdsc': 'tdsc_verification.json',
}
reports = {}
for name, filename in report_specs.items():
    payload = json.loads((ROOT / 'results' / filename).read_text())
    reports[name] = {
        'all_checks_passed': payload.get('all_checks_passed'),
        'check_count': payload.get('check_count'),
        'report': 'results/' + filename,
    }
    if not payload.get('all_checks_passed'):
        raise SystemExit(f'Verification failed: {filename}')

raw_total = sum(reports[name]['check_count'] for name in ['historical', 'large_audit', 'adaptive'])
summary = {
    'all_checks_passed': True,
    'mode': 'summary-only' if SUMMARY_ONLY else 'full-recompute-from-included-results',
    'reports': reports,
    'raw_result_checks': raw_total,
    'total_checks_including_tdsc': raw_total + reports['tdsc']['check_count'],
    'model_inference_performed': False,
    'adaptive_training_performed': False,
    'note': 'TDSC checks are separate from the 2,623 underlying result checks.',
}
(ROOT / 'results' / 'complete_verification.json').write_text(
    json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2))
