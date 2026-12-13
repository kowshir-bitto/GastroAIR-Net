#!/usr/bin/env bash
# Ablation of the proposed model, laid out exactly like the Swin ladder so the two
# are directly comparable row for row.
#
#   swin_tiny   -   -   -    the base, already 5/5 folds and verified bit-exact
#                            against the timm swin_tiny baseline (0.8431)
#   dap         Y   -   -    domain-adaptive pretraining alone
#   air         -   Y   -    acquisition-invariant regularisation alone
#   cdc         -   -   Y    confusion-derived cost alone
#   dap_air     Y   Y   -    do the two representation-level parts compose?
#   gastroair   Y   Y   Y    full proposed model
#
# Single-component rows are the point. The full model lost 0.0218 macro-F1 on fold
# 0 and three components were changed at once, so nothing said which one did it.
# With these rows a reviewer can see which part carries a result and which is
# decoration - and a null component gets reported as null instead of hiding inside
# the full model.
#
# Each row has its own frozen config under Codes/configs/proposed/ablate_*.yaml so
# what actually ran is recoverable from the run directory, not reconstructed from
# shell flags.
#
# Sequential (the GPU is shared), resumable (RunWriter refuses to overwrite a
# finished run, and a half-finished directory is cleared before retrying).
#
#   bash Codes/scripts/run_gastroair.sh
#   VARIANTS="dap" FOLDS="1 2 3 4" bash Codes/scripts/run_gastroair.sh
set -uo pipefail

cd "$(dirname "$0")/../.." || exit 1
PY=/home/bitto/venvs/gastro/bin/python
LOGDIR=Outputs/logs/s8_gastroair
mkdir -p "$LOGDIR"

# variant | config
ROWS=(
  "dap|Codes/configs/proposed/ablate_dap.yaml"
  "air|Codes/configs/proposed/ablate_air.yaml"
  "cdc|Codes/configs/proposed/ablate_cdc.yaml"
  "dap_air|Codes/configs/proposed/ablate_dap_air.yaml"
  "gastroair|Codes/configs/proposed/gastroair.yaml"
)

VARIANTS="${VARIANTS:-}"
FOLDS="${FOLDS:-0 1 2 3 4}"
SEED="${SEED:-42}"

if [ ! -f Outputs/dap/swin_tiny_hyperkvasir.pt ]; then
  echo "REFUSING TO START: Outputs/dap/swin_tiny_hyperkvasir.pt is missing." >&2
  echo "Rows using DAP would silently fall back to plain ImageNet weights and be" >&2
  echo "mislabelled in the ablation. Run: python Codes/scripts/dap_pretrain.py" >&2
  exit 1
fi

total=0; ok=0; skipped=0; failed=0
started=$(date +%s)

for spec in "${ROWS[@]}"; do
  IFS='|' read -r variant cfg <<< "$spec"
  [ -n "$VARIANTS" ] && ! grep -qw "$variant" <<< "$VARIANTS" && continue

  for f in $FOLDS; do
    total=$((total + 1))
    log="$LOGDIR/${variant}_f${f}_s${SEED}.log"
    printf '[%s] %-12s fold %s  ' "$(date +%H:%M:%S)" "$variant" "$f"

    # A crash or reboot leaves a directory with no metrics.json. RunWriter refuses
    # any existing directory, so without this the fold reports "already recorded"
    # and is skipped for good - which silently cost a fold once already.
    rd="Outputs/runs/gastroair__${variant}__gastropath__f${f}__s${SEED}"
    if [ -d "$rd" ] && [ ! -f "$rd/metrics.json" ]; then
      echo -n "[clearing incomplete] "
      rm -rf "$rd"
    fi

    "$PY" Codes/scripts/train.py --config "$cfg" \
      --fold "$f" --seed "$SEED" --variant "$variant" \
      --notes "GastroAIR ablation row '$variant'" > "$log" 2>&1
    rc=$?

    if [ $rc -eq 0 ]; then
      acc=$(grep -o "test  acc [0-9.]*" "$log" | tail -1 | awk '{print $3}')
      f1=$(grep -o "macro-F1 [0-9.]*" "$log" | tail -1 | awk '{print $2}')
      echo "ok    acc=${acc:-?} macroF1=${f1:-?}"
      ok=$((ok + 1))
    elif grep -qi "FileExistsError\|already exists" "$log"; then
      echo "skip  (already recorded)"
      skipped=$((skipped + 1))
    else
      echo "FAIL  rc=$rc  -> $log"
      tail -4 "$log" | sed 's/^/        /'
      failed=$((failed + 1))
    fi
  done
done

echo "----------------------------------------------------------------"
echo "$ok trained, $skipped present, $failed failed, of $total in $(( ($(date +%s) - started) / 60 )) min"
"$PY" Codes/scripts/build_excel.py
[ $failed -eq 0 ] || exit 1
