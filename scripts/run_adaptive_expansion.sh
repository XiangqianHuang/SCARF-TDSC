#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export SCARF_CKPT="${SCARF_CKPT:-$PWD/data/inverter_v5_l10_multihot.pt}"
export SCARF_HISTORY_DIR="${SCARF_HISTORY_DIR:-/tmp/scarf_adaptive_expansion_history}"
mkdir -p "$SCARF_HISTORY_DIR"

complete() {
  local json="$1"
  local npz="${json%.json}.npz"
  local steps="$2"
  [[ -s "$json" && -s "$npz" ]] || return 1
  python3 - "$json" "$steps" <<'PY'
import json, sys
p=json.load(open(sys.argv[1]))
steps=int(sys.argv[2])
assert 'test' in p and len(p.get('history',[]))==steps
assert p['history'][-1]['step']==steps
assert p['test']['tokens']==8192
PY
}

for d in 4 8 12; do
  for seed in 7300 7301 7302; do
    for method in uniform popular scarf3; do
      if [[ "$seed" == 7300 && ( "$d" == 4 || "$d" == 12 ) ]]; then
        # Existing final2 runs already satisfy this exact configuration.
        continue
      fi
      out="results/expanded_adaptive_${method}_d${d}_s${seed}_60.json"
      if complete "$out" 60; then
        echo "SKIP $out"
        continue
      fi
      python3 scripts/adaptive_attack.py --method "$method" --d "$d" \
        --steps 60 --seed "$seed" --out "$out" \
        > "${out%.json}.log" 2>&1
      tail -1 "${out%.json}.log"
    done
  done
done

for d in 4 12; do
  for method in uniform popular scarf3; do
    out="results/expanded_adaptive_${method}_d${d}_s7300_120.json"
    if complete "$out" 120; then
      echo "SKIP $out"
      continue
    fi
    python3 scripts/adaptive_attack.py --method "$method" --d "$d" \
      --steps 120 --seed 7300 --out "$out" \
      > "${out%.json}.log" 2>&1
    tail -1 "${out%.json}.log"
  done
done

python3 - <<'PY'
import json, pathlib
root=pathlib.Path('results')
expected=[]
for d in (4,8,12):
 for seed in (7300,7301,7302):
  for method in ('uniform','popular','scarf3'):
   if seed==7300 and d in (4,12):
    p=root/f'final2_adaptive_{method}_d{d}.json'
   else:
    p=root/f'expanded_adaptive_{method}_d{d}_s{seed}_60.json'
   expected.append((p,60))
for d in (4,12):
 for method in ('uniform','popular','scarf3'):
  expected.append((root/f'expanded_adaptive_{method}_d{d}_s7300_120.json',120))
for p,steps in expected:
 j=json.loads(p.read_text())
 assert len(j['history'])==steps and j['history'][-1]['step']==steps
 assert j['test']['tokens']==8192 and p.with_suffix('.npz').exists()
print(f'Validated {len(expected)} adaptive configurations in the expanded matrix.')
(root/'ADAPTIVE_EXPANSION_COMPLETE').write_text(
 f'{len(expected)} configurations validated: 27 sixty-step runs and 6 one-hundred-twenty-step runs; the six 120-step runs are additional budget-sensitivity runs.\n')
PY
