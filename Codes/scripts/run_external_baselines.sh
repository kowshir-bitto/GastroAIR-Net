#!/usr/bin/env bash
# Every baseline on GastroVision, under the same two protocols already run for
# dap_air. Without this the paper cannot compare the proposed model to anything
# on an external set - dap_air would be the only model there, which is not a
# comparison, it is a single measurement.
#
# Zero-shot first, and deliberately so. Acquisition-invariant regularisation
# makes a claim about transfer, not about in-distribution accuracy, so zero-shot
# is where it either pays off or does not. Fine-tuning adapts the model to the
# new dataset and answers a different question; it runs second because it costs
# ten times as much and is the weaker evidence.
#
# Sequential by design: concurrent runs would corrupt the latency figures and
# GastroVision fine-tuning already saturates the device.
#
#   bash Codes/scripts/run_external_baselines.sh            # both protocols
#   bash Codes/scripts/run_external_baselines.sh zeroshot   # just the fast half
set -u

cd "$(dirname "$0")/../.." || exit 1
PY="${PY:-$HOME/venvs/gastro/bin/python}"
DS=gastrovision
LOG="Outputs/logs/external_baselines_$(date +%Y%m%d_%H%M).log"
mkdir -p Outputs/logs

# variant name == model name for every baseline; the ablation family is excluded
# because dap_air is already on GastroVision and the other four ablation rungs
# answer an internal question, not an external one.
BASELINES=(resnet50 efficientnet_b0 vit_small swin_tiny deit_small)
WANT="${1:-all}"

echo "external baselines -> $DS   protocols: $WANT" | tee -a "$LOG"
echo "started $(date)" | tee -a "$LOG"

run () {                       # run <model> <protocol> <extra args...>
  local model="$1"; shift
  local proto="$1"; shift
  echo "" | tee -a "$LOG"
  echo "=== $model / $proto ===" | tee -a "$LOG"
  # RunWriter refuses to overwrite a finished run, so re-invoking this script
  # after an interruption skips what already completed.
  "$PY" Codes/scripts/eval_external.py \
      --dataset "$DS" --protocol "$proto" \
      --model "$model" --variant "$model" --all-folds "$@" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then
    echo "!! $model/$proto exited $rc - continuing so one failure does not "\
"cost the whole sweep; check the log before trusting the table" | tee -a "$LOG"
  fi
}

if [ "$WANT" = "all" ] || [ "$WANT" = "zeroshot" ]; then
  for m in "${BASELINES[@]}"; do run "$m" zeroshot; done
fi

if [ "$WANT" = "all" ] || [ "$WANT" = "finetune" ]; then
  for m in "${BASELINES[@]}"; do run "$m" finetune --epochs 50; done
fi

echo "" | tee -a "$LOG"
echo "finished $(date)" | tee -a "$LOG"
echo "log: $LOG"
