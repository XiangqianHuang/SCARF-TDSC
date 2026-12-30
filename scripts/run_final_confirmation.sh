#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export SCARF_CKPT="${SCARF_CKPT:-$PWD/data/inverter_v5_l10_multihot.pt}"
run_eval () {
  local out="$1"; shift
  python3 scripts/evaluate_defenses.py --tokens 8192 --start 16384 \
    --batch-size 8 --save-details --out "results/${out}.json" "$@" \
    > "results/${out}.log" 2>&1
}
run_eval final2_uniform --methods uniform --ds 1,2,4,8,12
run_eval final2_popular --methods popular --ds 1,2,4,8,12
run_eval final2_scarf --methods scarf3 --ds 1,2,4,8,12
run_eval final2_scarf_c_d4 --methods scarf --ds 4
run_eval final2_scarf_c_d12 --methods scarf --ds 12
run_eval final2_blend --methods sblend50 --ds 4,12
run_eval final2_hybrid --methods scarf2 --ds 4,12
run_eval final2_covers --methods cover_independent,cover,cover_seq --ds 4,12
run_eval final2_replace --methods replace --ds 4,12
for method in uniform popular scarf3; do
  for d in 4 12; do
    python3 scripts/adaptive_attack.py --method "$method" --d "$d" \
      --steps 60 --batch-size 8 --eval-batch-size 8 --test-start 32768 \
      --out "results/final2_adaptive_${method}_d${d}.json" \
      > "results/final2_adaptive_${method}_d${d}.log" 2>&1
  done
done
python3 - <<'PY'
import json, pathlib
required = ['final2_scarf.json', 'final2_uniform.json', 'final2_popular.json',
            'final2_scarf_c_d4.json', 'final2_scarf_c_d12.json',
            'final2_blend.json', 'final2_hybrid.json', 'final2_covers.json',
            'final2_replace.json']
for name in required:
    obj = json.loads((pathlib.Path('results') / name).read_text())
    assert obj.get('token_start') == 100948609, name
for method in ['uniform', 'popular', 'scarf3']:
    for d in [4, 12]:
        name = f'final2_adaptive_{method}_d{d}.json'
        obj = json.loads((pathlib.Path('results') / name).read_text())
        assert 'test' in obj and len(obj.get('history', [])) == 60, name
pathlib.Path('results/FINAL2_COMPLETE').write_text('final_confirmation_driver_complete\n')
PY
