#!/usr/bin/env python3
"""Run the frozen 49-configuration dispersed large-audit matrix.

Every configuration is evaluated on the same 1,024 complete 32-token blocks.
Volatile files are written locally and copied to the result mount only when an
entire method is complete, allowing safe resume without partial-result claims.
"""
import argparse
import importlib.util
import json
import os
import pathlib
import shutil
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
spec = importlib.util.spec_from_file_location('defenses', ROOT / 'scripts/evaluate_defenses.py')
defenses = importlib.util.module_from_spec(spec)
spec.loader.exec_module(defenses)

METHODS = [
    'uniform', 'popular', 'sblend50', 'scarf3', 'cover_seq_min',
    'saliency_negative', 'saliency_layer_shuffle'
]
BUDGETS = [1, 2, 4, 8, 12, 16, 20]


def selected_token_indices():
    plan = json.loads((RESULTS / 'large_audit_analysis_plan.json').read_text())
    selection = plan['selection']
    rng = np.random.default_rng(selection['selection_seed'])
    groups = np.arange(selection['groups'], dtype=np.int64)
    blocks = groups * selection['blocks_per_group'] + rng.integers(
        0, selection['blocks_per_group'], size=selection['groups'])
    tokens = (blocks[:, None] * selection['block_length']
              + np.arange(selection['block_length'])[None, :]).ravel()
    return blocks, tokens


def evaluate_extended(model, obs, labels, batch_size):
    """Evaluate sequence reconstruction and proper/tail scoring rules."""
    assert len(labels) % 32 == 0
    outputs = {k: [] for k in ['top', 'nll', 'prob', 'brier', 'confidence']}
    with torch.inference_mode():
        for start in range(0, len(labels), 32 * batch_size):
            end = min(len(labels), start + 32 * batch_size)
            n = (end - start) // 32
            x = torch.from_numpy(np.ascontiguousarray(
                obs[start:end].reshape(n, 32, 24, -1), dtype=np.int64))
            y = torch.from_numpy(np.ascontiguousarray(
                labels[start:end].reshape(n, 32)))
            mask = torch.ones((n, 32), dtype=torch.bool)
            logits = model(x, mask)
            top = torch.topk(logits, k=10, dim=-1).indices.numpy().reshape(-1, 10)
            lse = torch.logsumexp(logits, dim=-1)
            target = logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            nll = (lse - target).numpy().reshape(-1)
            prob = (target - lse).exp().numpy().reshape(-1)
            squared_probability_mass = torch.exp(
                2 * (logits - lse.unsqueeze(-1))).sum(dim=-1).numpy().reshape(-1)
            brier = squared_probability_mass - 2 * prob + 1
            confidence = torch.softmax(logits, dim=-1).max(dim=-1).values.numpy().reshape(-1)
            outputs['top'].append(top)
            outputs['nll'].append(nll)
            outputs['prob'].append(prob)
            outputs['brier'].append(brier)
            outputs['confidence'].append(confidence)
    arrays = {k: np.concatenate(v) for k, v in outputs.items()}
    correct = arrays['top'][:, 0] == labels
    block_correct = correct.reshape(-1, 32).mean(axis=1)
    confidence = arrays['confidence']
    ece = 0.0
    edges = np.linspace(0, 1, 11)
    for i in range(10):
        if i == 9:
            selected = (confidence >= edges[i]) & (confidence <= edges[i + 1])
        else:
            selected = (confidence >= edges[i]) & (confidence < edges[i + 1])
        if selected.any():
            ece += selected.mean() * abs(correct[selected].mean() - confidence[selected].mean())
    metrics = {
        'top1': float(correct.mean()),
        'top5': float((arrays['top'][:, :5] == labels[:, None]).any(axis=1).mean()),
        'top10': float((arrays['top'] == labels[:, None]).any(axis=1).mean()),
        'nll': float(arrays['nll'].mean()),
        'mean_target_probability': float(arrays['prob'].mean()),
        'median_target_probability': float(np.median(arrays['prob'])),
        'brier': float(arrays['brier'].mean()),
        'block_exact_recovery': float((block_correct == 1).mean()),
        'block_at_least_80pct_recovery': float((block_correct >= 0.8).mean()),
        'target_probability_above_0.9': float((arrays['prob'] > 0.9).mean()),
        'top1_ece_10bin': float(ece),
        'tokens': int(len(labels)),
        'blocks': int(len(labels) // 32),
        'route_fidelity': 1.0,
    }
    return metrics, arrays


def copy_complete(directory, stem, destination):
    shutil.copyfile(directory / f'{stem}.complete.json', destination.with_suffix('.json'))
    shutil.copyfile(directory / f'{stem}.complete.npz', destination.with_suffix('.npz'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default=os.environ.get(
        'SCARF_CKPT', '/tmp/scarf_inverter_v5.pt'))
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--methods', default=','.join(METHODS))
    args = parser.parse_args()
    torch.set_num_threads(2)
    methods = args.methods.split(',')

    blocks, token_indices = selected_token_indices()
    selection_path = DATA / 'large_audit_selected_blocks.npy'
    if selection_path.exists():
        if not np.array_equal(np.load(selection_path), blocks):
            raise RuntimeError('Frozen audit block selection does not match analysis plan')
    else:
        np.save(selection_path, blocks)
    selection_manifest = {
        'source_token_start': 100981377,
        'source_tokens': 131072,
        'selection_seed': 20261201,
        'selected_blocks': len(blocks),
        'scored_tokens': len(token_indices),
        'selected_block_sha256': __import__('hashlib').sha256(selection_path.read_bytes()).hexdigest(),
    }
    (DATA / 'large_audit_selected_blocks.json').write_text(json.dumps(selection_manifest, indent=2))

    full_real = np.load(DATA / 'idx_100981377_131072.npy', mmap_mode='r')
    full_labels = np.load(DATA / 'labels_100981377_131072.npy', mmap_mode='r')
    documents = np.load(DATA / 'document_ids_100981377_131072.npy', mmap_mode='r')
    real = np.asarray(full_real[token_indices])
    labels = np.asarray(full_labels[token_indices])
    selected_documents = np.asarray(documents[token_indices])
    calibration = np.asarray(np.load(
        DATA / 'idx_100915841_65536.npy', mmap_mode='r')[:16384])
    model = defenses.load_model(args.checkpoint)
    model.eval()
    temporary = pathlib.Path(os.environ.get('SCARF_LARGE_TMP', '/tmp/scarf_large_audit'))
    temporary.mkdir(parents=True, exist_ok=True)
    started = time.time()
    aggregate = {}
    clean_destination = RESULTS / 'large_clean.json'
    if clean_destination.exists() and clean_destination.with_suffix('.npz').exists():
        clean_payload = json.loads(clean_destination.read_text())
        aggregate['clean'] = clean_payload['results']['clean']
        print('SKIP clean', aggregate['clean'], flush=True)
    else:
        metrics, arrays = evaluate_extended(model, real, labels, args.batch_size)
        aggregate['clean'] = metrics
        stem = 'large_clean'
        payload = {'config': vars(args), 'source_token_start': 100981377,
                   'selection': selection_manifest, 'results': {'clean': metrics}}
        (temporary / f'{stem}.complete.json').write_text(json.dumps(payload, indent=2))
        np.savez_compressed(temporary / f'{stem}.complete.npz', labels=labels,
                            real=real, documents=selected_documents, **arrays)
        copy_complete(temporary, stem, clean_destination)
        print('clean', metrics, 'elapsed', round(time.time() - started, 1), flush=True)

    for method in methods:
        if method not in METHODS:
            raise ValueError(method)
        destination = RESULTS / f'large_{method}.json'
        if destination.exists() and destination.with_suffix('.npz').exists():
            previous = json.loads(destination.read_text())['results']
            expected = {f'{method}_d{d}' for d in BUDGETS}
            if expected.issubset(previous):
                aggregate.update(previous)
                print('SKIP complete', method, flush=True)
                continue
        method_results = {}
        details = {'labels': labels, 'real': real, 'documents': selected_documents}
        for d in BUDGETS:
            rng = np.random.default_rng(17000 + d)
            observed = defenses.make_observed(real, method, d, rng, calibration)
            key = f'{method}_d{d}'
            metrics, arrays = evaluate_extended(model, observed, labels, args.batch_size)
            method_results[key] = metrics
            for name, values in arrays.items():
                details[f'{key}_{name}'] = values
            print(key, metrics, 'elapsed', round(time.time() - started, 1), flush=True)
        stem = f'large_{method}'
        payload = {'config': vars(args), 'source_token_start': 100981377,
                   'selection': selection_manifest, 'results': method_results}
        (temporary / f'{stem}.complete.json').write_text(json.dumps(payload, indent=2))
        np.savez_compressed(temporary / f'{stem}.complete.npz', **details)
        copy_complete(temporary, stem, destination)
        aggregate.update(method_results)

    final_payload = {
        'analysis_plan': 'results/large_audit_analysis_plan.json',
        'source_token_start': 100981377,
        'source_tokens': 131072,
        'selection': selection_manifest,
        'results': aggregate,
    }
    final_json = temporary / 'large_audit.complete.json'
    final_json.write_text(json.dumps(final_payload, indent=2))
    shutil.copyfile(final_json, RESULTS / 'large_audit.json')
    print('COMPLETE', len(aggregate) - 1, 'defended configurations', flush=True)


if __name__ == '__main__':
    main()
