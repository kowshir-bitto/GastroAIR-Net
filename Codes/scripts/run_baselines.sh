#!/usr/bin/env bash
# S4 - train every baseline on every fold, sequentially, resumable.
#
# Sequential on purpose: this GPU is shared with other services, and two
# concurrent trainings would make the T8 latency and peak-VRAM figures useless
# while also inflating each other's wall-clock. Throughput is not the constraint
# here - a pretrained baseline is roughly 20 minutes per fold.
#
# Resumable because RunWriter refuses to overwrite an existing run directory: a
# run that already finished simply fails fast and the loop moves on, so this
# script can be re-run after an interruption without losing or duplicating work.
#
#   bash Codes/scripts/run_baselines.sh              # pretrained, all folds
#   bash Codes/scripts/run_baselines.sh scratch      # from-scratch comparison
#   MODELS="resnet50 vit_small" bash Codes/scripts/run_baselines.sh
set -uo pipefail

cd "$(dirname "$0")/../.." || exit 1
PY=/home/bitto/venvs/gastro/bin/python
CFG=Codes/configs/baselines/base.yaml
LOGDIR=Outputs/logs/s4_baselines
mkdir -p "$LOGDIR"

MODE="${1:-pretrained}"
case "$MODE" in
  pretrained) PRE=true;  SUFFIX=""         ;;
  scratch)    PRE=false; SUFFIX="_scratch" ;;
  *) echo "usage: $0 [pretrained|scratch]" >&2; exit 2 ;;
esac

MODELS="${MODELS:-resnet50 efficientnet_b0 vit_small swin_tiny deit_small}"
FOLDS="${FOLDS:-0 1 2 3 4}"
SEED="${SEED:-42}"

total=0; done_ok=0; skipped=0; failed=0
started=$(date +%s)

for m in $MODELS; do
  for f in $FOLDS; do
    total=$((total + 1))
    variant="${m}${SUFFIX}"
    log="$LOGDIR/${variant}_f${f}_s${SEED}.log"
    printf '[%s] %-22s fold %s  ' "$(date +%H:%M:%S)" "$variant" "$f"

    "$PY" Codes/scripts/train.py --config "$CFG" \
      --model-name "$m" --pretrained "$PRE" \
      --fold "$f" --seed "$SEED" --variant "$variant" \
      --notes "S4 baseline; ${MODE}; shared schedule from base.yaml" \
      > "$log" 2>&1
    rc=$?

    if [ $rc -eq 0 ]; then
      acc=$(grep -o "test  acc [0-9.]*" "$log" | tail -1 | awk '{print $3}')
      f1=$(grep -o "macro-F1 [0-9.]*" "$log" | tail -1 | awk '{print $2}')
      echo "ok    acc=${acc:-?} macroF1=${f1:-?}"
      done_ok=$((done_ok + 1))
    elif grep -qi "FileExistsError\|already exists" "$log"; then
      echo "skip  (already recorded)"
      skipped=$((skipped + 1))
    else
      echo "FAIL  rc=$rc  -> $log"
      tail -3 "$log" | sed 's/^/        /'
      failed=$((failed + 1))
    fi
  done
done

mins=$(( ($(date +%s) - started) / 60 ))
echo "----------------------------------------------------------------"
echo "$MODE: $done_ok trained, $skipped already present, $failed failed, of $total in ${mins} min"
echo "rebuilding the workbook so the new runs appear"
"$PY" Codes/scripts/build_excel.py
[ $failed -eq 0 ] || exit 1
