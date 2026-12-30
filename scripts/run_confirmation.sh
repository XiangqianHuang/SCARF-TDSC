#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export SCARF_CKPT="${SCARF_CKPT:-/tmp/scarf_inverter_v5.pt}"
run_eval () {
  local out="$1"; shift
  python3 scripts/evaluate_defenses.py --tokens 8192 --start 40960 \
    --batch-size 8 --save-details --out "results/${out}.json" "$@" \
    > "results/${out}.log" 2>&1
}
run_eval confirm_scarf_d12 --methods scarf --ds 12
run_eval confirm_saliency --methods saliency --ds 4,12
run_eval confirm_blend_d4 --methods sblend50 --ds 4
run_eval confirm_covers --methods cover_independent,cover,cover_seq --ds 4,12
run_eval confirm_replace --methods replace --ds 4,12
for method in uniform popular scarf2; do
  for d in 4 12; do
    python3 scripts/adaptive_attack.py --method "$method" --d "$d" \
      --steps 60 --batch-size 8 --eval-batch-size 8 --test-start 57344 \
      --out "results/confirm_adaptive_${method}_d${d}.json" \
      > "results/confirm_adaptive_${method}_d${d}.log" 2>&1
  done
done
printf 'confirmation_driver_complete\n' > results/CONFIRMATION_COMPLETE
