#!/usr/bin/env python3
"""Create and independently test the TDSC LaTeX/GitHub-ready archive."""
import hashlib
import json
import pathlib
import shutil
import subprocess
import tempfile
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT.parent
RES = ROOT / 'results'
ROOT_FILES = [
    'main.tex', 'supplement.tex', 'main.pdf', 'supplement.pdf',
    'references.bib', 'requirements.txt', 'IEEEtran.cls', 'IEEEtran.bst',
    'algorithm.sty', 'algorithmic.sty', 'README.md', 'LICENSE',
    '.gitignore', 'provenance.json',
]
EXCLUDED_RESULTS = {'manuscript_verification.json'}
CHECKPOINT_SUFFIXES = ('.pt', '.pth', '.ckpt', '.safetensors')


def archive_files():
    """Return every file intended for the single full submission archive."""
    files = {ROOT / name for name in ROOT_FILES if (ROOT / name).is_file()}
    for path in (ROOT / '.github').rglob('*'):
        if path.is_file():
            files.add(path)
    for directory, patterns in [
        ('sections', ('*.tex',)),
        ('figures', ('*.pdf', '*.tex')),
        ('scripts', ('*.py', '*.sh')),
        ('results', ('*.json', '*.npz', '*.tex')),
        ('data', ('*',)),
    ]:
        for pattern in patterns:
            for path in (ROOT / directory).glob(pattern):
                if not path.is_file() or path.name in EXCLUDED_RESULTS:
                    continue
                if path.suffix.lower() in CHECKPOINT_SUFFIXES:
                    continue
                files.add(path)
    return sorted(files)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run_checked(command, cwd):
    completed = subprocess.run(command, cwd=cwd, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if completed.returncode:
        print(completed.stdout)
        raise SystemExit(f'Independent archive test failed: {" ".join(command)}')


def pdf_page_count(path):
    try:
        import pypdfium2 as pdfium
        return len(pdfium.PdfDocument(str(path)))
    except ModuleNotFoundError:
        try:
            from PyPDF2 import PdfReader
        except ImportError:
            from PyPDF2 import PdfFileReader as PdfReader
        with pathlib.Path(path).open('rb') as handle:
            reader = PdfReader(handle)
            return len(reader.pages) if hasattr(reader, 'pages') else reader.getNumPages()


def compile_source(stem, cwd):
    tectonic = shutil.which('tectonic')
    if tectonic:
        run_checked([tectonic, '-X', 'compile', stem + '.tex', '--keep-logs'], cwd)
        return
    pdflatex = shutil.which('pdflatex')
    if not pdflatex:
        raise SystemExit('Tectonic or pdfTeX is required for the independent archive test')
    command = [pdflatex, '-interaction=nonstopmode', '-halt-on-error', stem + '.tex']
    run_checked(command, cwd)
    if stem == 'main':
        bibtex = shutil.which('bibtex')
        if not bibtex:
            raise SystemExit('BibTeX is required to compile the main paper')
        run_checked([bibtex, stem], cwd)
    run_checked(command, cwd)
    run_checked(command, cwd)


def main():
    complete = json.loads((RES / 'complete_verification.json').read_text())
    if not complete.get('all_checks_passed'):
        raise SystemExit('Final verification has not passed')
    for name, report in complete['reports'].items():
        if not report.get('all_checks_passed'):
            raise SystemExit(f'Component verification has not passed: {name}')
    for name in ROOT_FILES:
        if not (ROOT / name).is_file():
            raise SystemExit(f'Missing deliverable input: {name}')

    files = set(archive_files())
    provenance = json.loads((ROOT / 'provenance.json').read_text())
    covered = {ROOT / 'provenance.json'}
    for relative, expected in provenance['sha256'].items():
        path = ROOT / relative
        if not path.is_file():
            raise SystemExit(f'Manifest file missing: {relative}')
        if sha256(path) != expected:
            raise SystemExit(f'Manifest hash mismatch: {relative}')
        if path not in files:
            raise SystemExit(f'Manifest file omitted from archive: {relative}')
        covered.add(path)
    for stem, expected in provenance['pdf'].items():
        path = ROOT / f'{stem}.pdf'
        if sha256(path) != expected['sha256']:
            raise SystemExit(f'Manifest PDF hash mismatch: {path.name}')
        covered.add(path)
    unmanifested = files - covered
    if unmanifested:
        raise SystemExit('Archive files absent from manifest: ' +
                         ','.join(str(path.relative_to(ROOT)) for path in sorted(unmanifested)))

    for path in files:
        if path.stat().st_size == 0:
            raise SystemExit(f'Empty deliverable input: {path}')
        if path.stat().st_size >= 100_000_000:
            raise SystemExit(f'GitHub 100 MB single-file limit exceeded: {path}')
        if path.suffix.lower() in CHECKPOINT_SUFFIXES:
            raise SystemExit(f'Checkpoint must not be archived: {path}')

    main_pages = pdf_page_count(ROOT / 'main.pdf')
    supplement_pages = pdf_page_count(ROOT / 'supplement.pdf')
    if not 8 <= main_pages <= 12:
        raise SystemExit(f'Main paper is outside the TDSC target: {main_pages} pages')
    if supplement_pages < 1:
        raise SystemExit('Supplementary PDF is empty')

    main_out = OUT / 'SCARF_TDSC_投稿论文.pdf'
    supplement_out = OUT / 'SCARF_TDSC_补充材料.pdf'
    archive_out = OUT / 'SCARF_TDSC_投稿LaTeX与GitHub复现包.zip'
    shutil.copyfile(ROOT / 'main.pdf', main_out)
    shutil.copyfile(ROOT / 'supplement.pdf', supplement_out)
    with zipfile.ZipFile(archive_out, 'w', compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6) as archive:
        for path in sorted(files):
            archive.write(path, arcname=str(pathlib.Path('SCARF_TDSC') / path.relative_to(ROOT)))

    with zipfile.ZipFile(archive_out) as archive:
        if archive.testzip() is not None:
            raise SystemExit('ZIP CRC/integrity check failed')
        names = archive.namelist()
        if any(name.lower().endswith(CHECKPOINT_SUFFIXES) for name in names):
            raise SystemExit('Checkpoint found in final ZIP')
        if len(names) != len(files):
            raise SystemExit('ZIP member count mismatch')

    # Prove that the ZIP, rather than only the working directory, is sufficient.
    with tempfile.TemporaryDirectory(prefix='scarf_tdsc_archive_') as temporary:
        extracted = pathlib.Path(temporary) / 'extracted'
        with zipfile.ZipFile(archive_out) as archive:
            archive.extractall(extracted)
        unpacked = extracted / 'SCARF_TDSC'
        compile_source('main', unpacked)
        compile_source('supplement', unpacked)
        run_checked(['python3', 'scripts/verify_all.py', '--summary-only'], unpacked)
        if pdf_page_count(unpacked / 'main.pdf') != main_pages:
            raise SystemExit('Independent main-PDF page count changed')
        if pdf_page_count(unpacked / 'supplement.pdf') != supplement_pages:
            raise SystemExit('Independent supplement-PDF page count changed')

    largest = max(files, key=lambda path: path.stat().st_size)
    print(json.dumps({
        'archive_files': len(files),
        'deliverables': {path.name: path.stat().st_size for path in
                         [main_out, supplement_out, archive_out]},
        'main_pages': main_pages,
        'supplement_pages': supplement_pages,
        'largest_file': str(largest.relative_to(ROOT)),
        'largest_file_bytes': largest.stat().st_size,
        'checkpoint_included': False,
        'manifest_hashes_passed': True,
        'zip_integrity_passed': True,
        'independent_extract_compile_passed': True,
        'independent_extract_verification_passed': True,
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
