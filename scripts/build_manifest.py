#!/usr/bin/env python3
"""Build data checksums and machine-readable TDSC experiment provenance."""
import hashlib
import json
import pathlib

from package_delivery import archive_files

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RES = ROOT / 'results'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    complete = json.loads((RES / 'complete_verification.json').read_text())
    if not complete.get('all_checks_passed'):
        raise SystemExit('Cannot build manifest: complete verification has not passed')
    for name, report in complete['reports'].items():
        if not report.get('all_checks_passed'):
            raise SystemExit(f'Cannot build manifest: {name} has not passed')

    data_paths = sorted(path for path in DATA.iterdir()
                        if path.is_file() and path.suffix in ('.npy', '.json'))
    data_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in data_paths}
    (DATA / 'SHA256SUMS').write_text(
        ''.join(f'{digest}  {name}\n' for name, digest in data_hashes.items()))

    large = json.loads((RES / 'large_verification.json').read_text())
    adaptive = json.loads((RES / 'adaptive_expanded_statistics.json').read_text())
    tdsc = json.loads((RES / 'tdsc_verification.json').read_text())

    # The manifest is the hash root and therefore cannot hash itself. PDF
    # hashes are stored in their own section; all other archive files are here.
    files = set(archive_files())
    files.discard(ROOT / 'provenance.json')
    pdf_paths = {ROOT / 'main.pdf', ROOT / 'supplement.pdf'}
    files.difference_update(pdf_paths)
    source_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in sorted(files)}

    try:
        import pypdfium2 as pdfium
    except ModuleNotFoundError:
        try:
            from PyPDF2 import PdfReader
        except ImportError:
            from PyPDF2 import PdfFileReader as PdfReader
        pdfium = None
    pdf_info = {}
    for stem in ['main', 'supplement']:
        path = ROOT / f'{stem}.pdf'
        if pdfium is not None:
            pages = len(pdfium.PdfDocument(str(path)))
        else:
            with path.open('rb') as pdf_file:
                document = PdfReader(pdf_file)
                pages = (len(document.pages) if hasattr(document, 'pages')
                         else document.getNumPages())
        pdf_info[stem] = {'pages': pages, 'sha256': sha256(path)}

    provenance = {
        'paper': 'Attack-Aware Obfuscation of Mixture-of-Experts Routing Telemetry With Exact Output Preservation',
        'venue': 'IEEE Transactions on Dependable and Secure Computing',
        'article_type': 'Regular Paper',
        'authors': [{
            'name': 'Xiangqian Huang',
            'affiliation': 'Zhejiang Yuexiu University of Foreign Languages, Shaoxing, China',
            'email': '2332671@stu.zyufl.edu.cn',
        }],
        'anonymous_placeholder_retained': False,
        'public_repository_url_asserted': True,
        'public_repository_url': 'https://github.com/XiangqianHuang/SCARF-TDSC',
        'template': {
            'class': 'IEEEtran.cls',
            'version': '1.8b',
            'date': '2015-08-26',
            'bibliography_style': 'IEEEtran.bst',
        },
        'routing_dataset': {
            'name': 'anpaurehf/openwebexpertselections',
            'commit': 'c1cdc53e1e49e886d0a37183f3a48329f954d0ba',
            'source_file': 'openwebtext_200m_idx.npy',
            'source_shape': [200000000, 24, 4],
            'dtype': 'uint16',
            'pinned_source_reverification': 'results/pinned_route_verification.json',
        },
        'text_dataset': {
            'name': 'vietgpt/openwebtext_en',
            'revision': '2c684932f00d2f597d6f03bff34e26d1f8818079',
            'tokenization': 'add_special_tokens=False; no cross-document continuity',
        },
        'public_attack': {
            'checkpoint': 'inverter_v5_l10_multihot.pt',
            'bytes': 751634553,
            'sha256': 'cdd543a72c69c4fb09af82551627dca7ef79a1d750e257e972b731c27cc5c9ef',
            'included_in_archive': False,
            'training_step': 25000,
            'tokens_seen': 100915841,
            'parameters': 187901400,
            'trainable_adaptive_parameters': 34286808,
            'frozen_vocabulary_projection_parameters': 153614592,
        },
        'historical_slice': {
            'source_interval': [100915841, 100981377],
            'tokens': 65536,
            'calibration_local_interval': [0, 16384],
            'confirmation_local_interval': [32768, 40960],
            'confirmation_source_interval': [100948609, 100956801],
            'confirmation_tokens': 8192,
            'confirmation_blocks': 256,
            'development_local_intervals': [[40960, 49152], [49152, 57344], [57344, 65536]],
        },
        'large_audit': {
            'source_interval': [100981377, 101112449],
            'source_tokens': 131072,
            'source_blocks': 4096,
            'source_documents': 126,
            'selection_seed': 20261201,
            'selection_rule': 'one block per consecutive four-block group',
            'scored_blocks': 1024,
            'scored_tokens': 32768,
            'selected_source_documents': large['selected_source_documents'],
            'defended_configurations': 49,
            'budgets': [1, 2, 4, 8, 12, 16, 20],
            'methods': ['uniform', 'popular', 'sblend50', 'scarf3', 'cover_seq_min',
                        'saliency_negative', 'saliency_layer_shuffle'],
            'construction_invariant_checks': large['construction_invariant_checks'],
            'analysis_plan': 'results/large_audit_analysis_plan.json',
        },
        'adaptive_robustness_audit': {
            'runs_verified': adaptive['runs_verified'],
            'sixty_step_runs': 27,
            'one_hundred_twenty_step_runs': 6,
            'budgets_for_seed_sweep': [4, 8, 12],
            'optimization_seeds': [7300, 7301, 7302],
            'test_interval_reused': True,
            'full_parameter_adaptation': False,
            'analysis_plan': 'results/adaptive_expansion_plan.json',
        },
        'statistics': {
            'historical': {'method': 'paired complete-block bootstrap', 'replicates': 2000},
            'large_audit': {
                'method': 'paired source-document-cluster bootstrap',
                'replicates': 5000,
                'seed': 20261202,
                'interval': '95 percent percentile',
                'primary_contrasts': 6,
                'multiplicity': 'Holm',
            },
        },
        'pdf': pdf_info,
        'verification': {
            'historical_checks': 474,
            'large_audit_checks': large['check_count'],
            'adaptive_checks': adaptive['check_count'],
            'raw_result_checks': 474 + large['check_count'] + adaptive['check_count'],
            'tdsc_checks': tdsc['check_count'],
            'total_checks': complete['total_checks_including_tdsc'],
            'all_passed': True,
        },
        'scope_limits': [
            'One MoE model, one corpus family, and one public inverter family',
            'Logical identity-set observations only; no physical indistinguishability measurement',
            'No end-to-end serving latency or memory-traffic measurement',
            'No cross-model or independent-corpus result',
            'No full-parameter adaptive attack or optimal-attacker upper bound',
            'No differential-privacy or conditional-min-entropy guarantee for the victim distribution',
        ],
        'sha256': source_hashes,
    }
    (ROOT / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps({
        'archive_files_hashed': len(source_hashes),
        'pdf_files_hashed': len(pdf_info),
        'large_configurations': 49,
        'adaptive_runs': adaptive['runs_verified'],
        'all_verifications_passed': True,
    }, indent=2))


if __name__ == '__main__':
    main()
