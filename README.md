# SCARF — IEEE TDSC Submission and Reproduction Artifact

The public repository is [XiangqianHuang/SCARF-TDSC](https://github.com/XiangqianHuang/SCARF-TDSC). Release [v1.0.0](https://github.com/XiangqianHuang/SCARF-TDSC/releases/tag/untagged-23a695af8233357be0e4) contains the complete 255-file LaTeX, code, data, and verification archive, plus the compiled manuscript and supplement PDFs. The paper is **“Attack-Aware Obfuscation of Mixture-of-Experts Routing Telemetry With Exact Output Preservation.”**

The manuscript is formatted with the bundled official `IEEEtran.cls` and `IEEEtran.bst`. The main paper is 8 pages and the separate supplement is 13 pages. The GitHub repository name requested for publication is `XiangqianHuang/SCARF-TDSC`.

## Headline findings and scope

SCARF preserves every real expert, router weight, and numerical output while appending read-only decoy identity events. On the frozen 32,768-token audit, it reduces published-inverter top-1 reconstruction from 92.19% (clean) to 22.20% at `d=4` and 1.50% at `d=12`. The archive also preserves the contrary findings: the equal blend is slightly better at `d=12`, negative saliency is better at `d=1`, and defense-aware adaptation raises top-1 in 30 of 33 runs. SCARF has the lowest mean adapted top-1 at none of the three evaluated budgets.

These are logical expert-identity-set results for one model, one corpus family, and one public inverter family. They are not a physical cache/page/TLB indistinguishability proof, a differential-privacy guarantee, a cross-model evaluation, an end-to-end serving benchmark, or an optimal-attacker bound.

## Repository map

- `main.tex`, `sections/`, `references.bib`: IEEE TDSC main paper.
- `supplement.tex`: independent supplementary material with full matrices, provenance, and reproduction commands.
- `main.pdf`, `supplement.pdf`: PDFs from the supplied archive. Recompile them after editing the sources before formal submission.
- `figures/`: PDF figures and editable TikZ source; no bar, horizontal-bar, or pie charts.
- `data/`: exact local route slices, labels, document IDs, selected-block indices, tokenizer configuration, and checksums.
- `results/`: raw JSON/NPZ outputs, analysis plans, generated LaTeX tables/macros, and verification reports.
- `scripts/`: data retrieval, model evaluation, adaptive training, analysis, figures, verification, manifest, and packaging.
- `provenance.json`: machine-readable source pins, split definitions, scope limits, and file hashes.

## Compile the submission

Install Tectonic 0.17 or a compatible recent version, then run from the repository root:

```bash
tectonic -X compile main.tex --keep-logs
tectonic -X compile supplement.tex --keep-logs
```

All required class, bibliography, algorithm-style, figure, table, and macro files are included. Tectonic obtains common LaTeX dependencies on first use. The `--keep-logs` option allows the verifier to reject overfull boxes, font substitutions, missing glyphs, and unresolved references.

Author metadata is set to Xiangqian Huang, Zhejiang Yuexiu University of Foreign Languages, Shaoxing, China (2332671@stu.zyufl.edu.cn).

## Verify the included measurements

The lightweight path checks the frozen raw results and does **not** rerun model inference or adaptive optimization:

```bash
python3 -m pip install pypdfium2
python3 scripts/verify_all.py --summary-only
```

It separately reports:

- 474 historical result checks;
- 1,566 large-audit checks, including 147 construction-invariant checks;
- 583 adaptive-expansion checks;
- the independently computed TDSC table, macro, bibliography, figure, PDF, metadata, page-limit, and numeric-hash checks.

The expected raw-result total is 2,623. TDSC checks are additional and are not relabeled as experimental runs. See `results/complete_verification.json` and `results/tdsc_verification.json` for machine-readable outcomes.

To recompute the historical, large-audit, and adaptive summaries from the included JSON/NPZ measurements before running the same TDSC checks:

```bash
python3 -m pip install -r requirements.txt
python3 scripts/verify_all.py
```

This full analysis path still performs no model inference or adaptive training. Unexpected byte-level edits to numeric tables fail their recorded SHA-256 checks. If an intentional regeneration changes only table formatting, explicitly refresh the baseline after reviewing the diff:

```bash
python3 scripts/verify_tdsc.py --refresh-hashes
```

## Public data and checkpoint

The exact scored slices are included, so verification does not require a large dataset download. Source locators are pinned for independent regeneration:

- Routing records: `anpaurehf/openwebexpertselections`, commit `c1cdc53e1e49e886d0a37183f3a48329f954d0ba`.
- Text: `vietgpt/openwebtext_en`, revision `2c684932f00d2f597d6f03bff34e26d1f8818079`.
- Public attack checkpoint: 751,634,553 bytes, SHA-256 `cdd543a72c69c4fb09af82551627dca7ef79a1d750e257e972b731c27cc5c9ef`.

The approximately 717 MiB checkpoint is deliberately **not** duplicated in this archive or intended for GitHub. Retrieve and verify it with:

```bash
python3 scripts/fetch_checkpoint.py
```

Use `scripts/fetch_slice.py`, `scripts/fetch_large_audit_labels.py`, and `scripts/fetch_labels.py` only when independently regenerating data. Their network downloads and streaming tokenization can be time-consuming. The supplement documents exact source intervals and the split-integrity checks.

## Reproduce model inference or adaptation

After installing `requirements.txt` and fetching the checkpoint, use the frozen command entry points:

```bash
bash scripts/run_final_confirmation.sh
bash scripts/run_adaptive_expansion.sh
```

Then regenerate analyses and figures with `python3 scripts/verify_all.py`. The original experiments were CPU-only research runs. Do not interpret Python construction time as production serving latency, and do not describe partially frozen adaptation as full-parameter fine-tuning.

## Public GitHub repository

The `main` branch provides the manuscript source, code, and compact artifact files. The complete 255-file archive is attached to [Release v1.0.0](https://github.com/XiangqianHuang/SCARF-TDSC/releases/tag/untagged-23a695af8233357be0e4), including the exact route slices, tokenizer, raw JSON/NPZ measurements, figures, full LaTeX sources, and verification scripts. The approximately 717 MiB attack checkpoint is excluded and can be fetched with `scripts/fetch_checkpoint.py`. The archive's workflow compiles both PDFs and runs the summary-only verifier.

## License and third-party materials

The MIT license in `LICENSE` covers the original SCARF code only. IEEEtran, algorithm styles, public datasets, tokenizer files, and the public checkpoint retain their respective licenses and terms. Data and third-party software are not relicensed by this repository. See `data/README.md`, source metadata, and bundled license notices.
