#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export SCARF_CKPT="${SCARF_CKPT:-$PWD/data/inverter_v5_l10_multihot.pt}"
for pair in popular:4 popular:12 scarf3:4 scarf3:12; do
  method="${pair%%:*}"; d="${pair##*:}"
  out="results/final2_adaptive_${method}_d${d}.json"
  if python3 - "$out" <<'PY'
import json,sys,pathlib
try:
    obj=json.load(open(sys.argv[1]))
    npz=pathlib.Path(sys.argv[1]).with_suffix('.npz')
    raise SystemExit(0 if 'test' in obj and len(obj.get('history',[]))==60 and npz.is_file() else 1)
except Exception:
    raise SystemExit(1)
PY
  then
    echo "SKIP complete $out"
    continue
  fi
  python3 scripts/adaptive_attack.py --method "$method" --d "$d" \
    --steps 60 --batch-size 8 --eval-batch-size 8 --test-start 32768 \
    --out "$out" > "${out%.json}.log" 2>&1
done
python3 - <<'PY'
import json,pathlib
for method in ['uniform','popular','scarf3']:
    for d in [4,12]:
        p=pathlib.Path(f'results/final2_adaptive_{method}_d{d}.json')
        obj=json.loads(p.read_text())
        assert 'test' in obj and len(obj['history'])==60,p
pathlib.Path('results/FINAL2_COMPLETE').write_text('final_confirmation_driver_complete\n')
PY
