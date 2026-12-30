#!/usr/bin/env python3
"""Regenerate the 131,072-token large-audit source labels and document map.

The stream is aligned by first reproducing every label in the original
65,536-token slice. The audit source labels are the next 131,072 tokens and
therefore start at source token 100,981,377. Dispersed scored blocks are
selected separately by ``large_audit.py``.
"""
import hashlib
import json
import os
import pathlib
import time

os.environ['HF_ENDPOINT'] = os.environ.get('SCARF_HF_BASE', 'https://huggingface.co')
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
SOURCE_START = 100_915_841
ORIGINAL_TOKENS = 65_536
AUDIT_TOKENS = 131_072
START_DOC = 95_588
START_OFFSET = 1_824
REVISION = '2c684932f00d2f597d6f03bff34e26d1f8818079'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    original = np.load(DATA / 'labels_100915841_65536.npy')
    assert len(original) == ORIGINAL_TOKENS
    tokenizer = AutoTokenizer.from_pretrained(str(DATA), local_files_only=True)
    stream = load_dataset(
        'vietgpt/openwebtext_en', split='train', streaming=True,
        revision=REVISION)
    original_pos = 0
    audit = []
    audit_docs = []
    source_docs = []
    started = time.time()
    for doc_id, example in enumerate(stream):
        if doc_id < START_DOC:
            if doc_id % 10_000 == 0:
                print('skip document', doc_id, 'elapsed', round(time.time() - started, 1), flush=True)
            continue
        ids = tokenizer.encode(example['text'], add_special_tokens=False)
        if doc_id == START_DOC:
            ids = ids[START_OFFSET:]
        pos = 0
        if original_pos < ORIGINAL_TOKENS:
            take = min(len(ids), ORIGINAL_TOKENS - original_pos)
            expected = original[original_pos:original_pos + take]
            actual = np.asarray(ids[:take], dtype=np.int64)
            if not np.array_equal(actual, expected):
                mismatch = int(np.flatnonzero(actual != expected)[0])
                raise RuntimeError(
                    f'Original-label alignment failed at document {doc_id}, '
                    f'local token {original_pos + mismatch}')
            original_pos += take
            pos = take
        while pos < len(ids) and len(audit) < AUDIT_TOKENS:
            take = min(len(ids) - pos, AUDIT_TOKENS - len(audit))
            audit.extend(ids[pos:pos + take])
            audit_docs.extend([doc_id] * take)
            source_docs.append({
                'document_id': doc_id,
                'within_document_token_start': pos,
                'tokens': take,
            })
            pos += take
        if original_pos == ORIGINAL_TOKENS and len(audit) == AUDIT_TOKENS:
            break
    if original_pos != ORIGINAL_TOKENS or len(audit) != AUDIT_TOKENS:
        raise RuntimeError((original_pos, len(audit)))
    labels = np.asarray(audit, dtype=np.int64)
    docs = np.asarray(audit_docs, dtype=np.int32)
    label_path = DATA / f'labels_{SOURCE_START + ORIGINAL_TOKENS}_{AUDIT_TOKENS}.npy'
    doc_path = DATA / f'document_ids_{SOURCE_START + ORIGINAL_TOKENS}_{AUDIT_TOKENS}.npy'
    np.save(label_path, labels)
    np.save(doc_path, docs)
    manifest = {
        'text_dataset': 'vietgpt/openwebtext_en',
        'revision': REVISION,
        'source_token_start': SOURCE_START + ORIGINAL_TOKENS,
        'tokens': AUDIT_TOKENS,
        'start_document': START_DOC,
        'start_document_token_offset': START_OFFSET,
        'original_labels_reproduced': ORIGINAL_TOKENS,
        'original_labels_sha256': sha256(DATA / 'labels_100915841_65536.npy'),
        'audit_labels_sha256': sha256(label_path),
        'audit_document_ids_sha256': sha256(doc_path),
        'unique_documents': int(len(np.unique(docs))),
        'document_spans': source_docs,
        'elapsed_seconds': time.time() - started,
    }
    (DATA / f'labels_{SOURCE_START + ORIGINAL_TOKENS}_{AUDIT_TOKENS}.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k != 'document_spans'}, indent=2), flush=True)
    # Some streaming-pyarrow builds abort only during interpreter finalization.
    # All arrays and the manifest are durably written at this point.
    os._exit(0)


if __name__ == '__main__':
    main()
