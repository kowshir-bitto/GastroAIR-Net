#!/usr/bin/env bash
# S10 - external validation, end to end. One entrypoint, nine stages, run in
# dependency order. Nothing is computed here: every stage is an existing CLI and
# this file only decides what runs, in what order, with which arguments, and what
# is safe to skip.
#
#   1 manifests   build_external_manifests.py   external folders -> our 5 classes
#   2 zeroshot    eval_external.py              the trained folds applied unchanged
#   3 finetune    eval_external.py              the external fine-tune arm
#   4 tables      build_tables.py               T3/T4/T6 + table_decisions.json
#   5 confusion   viz/confusion.py              R4 confusion matrices, per dataset
#   6 curves      viz/curves.py                 training-dynamics curves, per dataset
#   7 xai         viz/xai_external.py           R7b grid + T11 faithfulness, per dataset
#   8 stats       analysis/external_stats.py    internal-vs-external significance
#   9 excel       build_excel.py                rebuild the results workbook
#
# Stages 5, 6 and 7 take one dataset per invocation, so each expands into one
# command per entry in DATASETS. Running them bare would silently produce
# GastroPath figures from an external pipeline instead of external ones.
#
# Prerequisites are checked only for the stages actually selected, so a table or
# figure stage can be re-run on its own without the training prerequisites it
# never touches.
#
# SEQUENTIAL, DELIBERATELY. The GPU is shared with processes outside this project,
# so the T8 latency figures are already flagged unreliable; running two of our own
# stages at once would make them meaningless rather than merely noisy, and would
# change the numbers depending on which stages happened to overlap.
#
# THE THREE CAVEATS THAT TRAVEL WITH EVERY OUTPUT OF THIS PIPELINE
#   * Latency is measured on a shared GPU. Every latency figure is flagged
#     unreliable and must be re-measured on an idle device before submission.
#   * GastroVision is CLEANER, NOT UNSEEN. All five classes map, Cancer included,
#     but one of its two centres is Baerum - also the source of the HyperKvasir
#     data used for DAP pretraining - and no image-level overlap check has been
#     run. Read "external" as "not a dataset known to contain the pretraining
#     images", not as "unseen centre".
#   * The Cancer class is mapped from colorectal cancer only, so that row tests a
#     site-shifted subset of GastroPath's Cancer class.
# Codes/scripts/README_pipeline.md carries the long form and the artifact map.
#
#   bash Codes/scripts/run_external_pipeline.sh --dry-run
#   bash Codes/scripts/run_external_pipeline.sh
#   bash Codes/scripts/run_external_pipeline.sh --only tables,confusion
#   bash Codes/scripts/run_external_pipeline.sh --from tables
#   DATASETS=gastrovision bash Codes/scripts/run_external_pipeline.sh
set -uo pipefail

cd "$(dirname "$0")/../.." || exit 1

PY="${PY:-/home/bitto/venvs/gastro/bin/python}"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOGDIR=Outputs/logs/s10_external
PIPELOG="$LOGDIR/${STAMP}_pipeline.log"

DATASETS="${DATASETS:-gastrovision}"
FOLDS="${FOLDS:-0 1 2 3 4}"
SEED="${SEED:-42}"
VARIANT="${VARIANT:-dap_air}"          # best proposed row: 0.8422 macro-F1, 5 folds
DAP_CKPT=Outputs/dap/swin_tiny_hyperkvasir.pt
# The frozen external->5-class mapping. Used only as the marker for "the
# manifests stage has run": it is the artifact a reviewer reads, so if it is
# absent nothing downstream has a defensible label mapping behind it.
MAPPING_JSON="${MAPPING_JSON:-Data/external/label_mapping.json}"

# Attribution is the expensive stage - LIME resampling and an occlusion sweep per
# image - and its artifacts are keyed by dataset/variant/fold, so one fold is a
# complete row rather than a truncated one. Widen it deliberately, not by default.
XAI_FOLDS="${XAI_FOLDS:-0}"

# Dataset tokens that mark a run directory as external. Used only to decide what
# the hygiene sweep below is allowed to delete.
EXTERNAL_TOKENS="${EXTERNAL_TOKENS:-gastrovision}"

# The one place this file has to agree with eval_external.py's CLI: which flag
# selects the arm. Verified against its --help in preflight, because if the two
# arms were launched identically the pipeline would evaluate the same thing twice
# and report it as two.
ZEROSHOT_ARGS="${ZEROSHOT_ARGS:---protocol zeroshot}"
FINETUNE_ARGS="${FINETUNE_ARGS:---protocol finetune}"

# name | script | extra files the stage needs | what it produces
STAGES=(
  "manifests|Codes/scripts/build_external_manifests.py|Codes/src/data/external.py|per-image manifests + the external->5-class mapping artifact"
  "zeroshot|Codes/scripts/eval_external.py||zero-shot external runs under Outputs/runs/"
  "finetune|Codes/scripts/eval_external.py||external fine-tune runs under Outputs/runs/"
  "tables|Codes/scripts/build_tables.py|Codes/src/analysis/result_tables.py|Outputs/tables/T*.csv, T*.tex, table_decisions.json"
  "confusion|Codes/src/viz/confusion.py||Outputs/figures/results/R4_confusion_*"
  "curves|Codes/src/viz/curves.py||training-dynamics curves; fine-tune arm only"
  "xai|Codes/src/viz/xai_external.py||R7b/R7c figures + T11 faithfulness tables"
  "stats|Codes/src/analysis/external_stats.py||internal-vs-external significance artifacts"
  "excel|Codes/scripts/build_excel.py|Codes/src/analysis/excel_report.py|Outputs/GastroAIR_Results.xlsx"
)

DRY=0
KEEP_GOING=0
SELECTED=""
FROM=""
SKIP=""

# --------------------------------------------------------------------------
# stage table helpers
# --------------------------------------------------------------------------

all_stages() {
  local spec
  for spec in "${STAGES[@]}"; do printf '%s\n' "${spec%%|*}"; done
}

spec_for() {
  local spec
  for spec in "${STAGES[@]}"; do
    [ "${spec%%|*}" = "$1" ] && { printf '%s' "$spec"; return 0; }
  done
  return 1
}

script_for() {
  local spec; spec=$(spec_for "$1") || return 1
  IFS='|' read -r _ s _ _ <<< "$spec"; printf '%s' "$s"
}

usage() {
  # Read the header block out of this file rather than duplicating it, so the
  # help text cannot drift from the comment that documents the stages.
  awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"
  cat <<'EOF'
options:
  --dry-run              print the resolved plan and the preflight verdict
  --list                 print the stage table and exit
  --only a,b             run only these stages
  --from NAME            start at NAME and run everything after it
  --skip a,b             run everything except these
  --<stage>              shorthand for --only <stage>, repeatable
  --keep-going           carry on after a failing stage (default: stop)

env: PY DATASETS FOLDS SEED VARIANT XAI_FOLDS MAPPING_JSON EXTERNAL_TOKENS
     ZEROSHOT_ARGS FINETUNE_ARGS
EOF
}

# --------------------------------------------------------------------------
# argument parsing
# --------------------------------------------------------------------------

add_selected() { SELECTED="${SELECTED} ${1//,/ }"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run|-n)   DRY=1 ;;
    --keep-going)   KEEP_GOING=1 ;;
    --only)         shift; add_selected "${1:-}" ;;
    --from)         shift; FROM="${1:-}" ;;
    --skip)         shift; SKIP="${SKIP} ${1:-}"; SKIP="${SKIP//,/ }" ;;
    --list)         printf '%-11s %-42s %s\n' "STAGE" "SCRIPT" "PRODUCES"
                    for spec in "${STAGES[@]}"; do
                      IFS='|' read -r n s _ b <<< "$spec"
                      printf '%-11s %-42s %s\n' "$n" "$s" "$b"
                    done
                    exit 0 ;;
    -h|--help)      usage; exit 0 ;;
    --*)            cand="${1#--}"
                    if all_stages | grep -qx -- "$cand"; then
                      add_selected "$cand"
                    else
                      echo "unknown option $1 (valid stages: $(all_stages | tr '\n' ' '))" >&2
                      exit 2
                    fi ;;
    *)              echo "unexpected argument $1; see --help" >&2; exit 2 ;;
  esac
  shift
done

for name in $SELECTED $SKIP $FROM; do
  all_stages | grep -qx -- "$name" || {
    echo "'$name' is not a stage (valid: $(all_stages | tr '\n' ' '))" >&2; exit 2; }
done

PLAN=()
seen_from=0
for name in $(all_stages); do
  [ -n "$FROM" ] && [ "$name" = "$FROM" ] && seen_from=1
  [ -n "$FROM" ] && [ $seen_from -eq 0 ] && continue
  [ -n "$SELECTED" ] && ! grep -qw "$name" <<< "$SELECTED" && continue
  grep -qw "$name" <<< "$SKIP" && continue
  PLAN+=("$name")
done

if [ ${#PLAN[@]} -eq 0 ]; then
  echo "nothing selected to run; see --help" >&2
  exit 2
fi

mkdir -p "$LOGDIR"
say() { printf '%s\n' "$*" | tee -a "$PIPELOG"; }

# --------------------------------------------------------------------------
# CLI probing
# --------------------------------------------------------------------------
# The nine stage scripts were written independently against one brief, so this
# file cannot assume a flag exists just because it would be the obvious spelling.
# Each script's --help is read once and cached, and an optional flag is only
# passed if it appears there.
#
# When --help cannot be read at all (script absent, or its own imports fail) the
# flag is assumed to be supported. That errs towards a loud argparse error, which
# is visible and fixable, rather than towards a stage that silently drops
# "--dataset gastrovision" and succeeds at evaluating the wrong thing.

declare -A HELP_CACHE
HELP_PROBE_FAILED=()

help_text() {
  local script="$1"
  [ -n "${HELP_CACHE[$script]+set}" ] || {
    HELP_CACHE[$script]=$(timeout 180 "$PY" "$script" --help 2>&1) || HELP_CACHE[$script]=""
    [ -n "${HELP_CACHE[$script]}" ] || HELP_PROBE_FAILED+=("$script")
  }
  printf '%s' "${HELP_CACHE[$script]}"
}

supports() {
  local script="$1" flag="$2" text
  [ -f "$script" ] || return 0
  text=$(help_text "$script")
  [ -n "$text" ] || return 0
  # \b keeps --dataset from matching --datasets, which are different contracts.
  grep -qE -- "${flag}\\b" <<< "$text"
}

# --------------------------------------------------------------------------
# preflight - every reason to refuse, collected so one run reports all of them
# --------------------------------------------------------------------------

REFUSALS=()
refuse() { REFUSALS+=("$1"); }
MISSING=()

# True when any of the named stages is in this run. Prerequisites are scoped with
# it so that "--only excel" is not blocked by a missing external download, and
# "--from confusion" is not blocked by a checkpoint only the eval stages load.
plan_has() {
  local s
  for s in "$@"; do grep -qw "$s" <<< "${PLAN[*]}" && return 0; done
  return 1
}

has_images() {
  [ -d "$1" ] || return 1
  [ -n "$(find "$1" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) \
          -print -quit 2>/dev/null)" ]
}

# GastroVision was documented as dataset/<class>/ but unpacked as
# dataset/Gastrovision/<class>/. Accept either rather than refusing to start over
# a nesting level that build_external_manifests.py resolves for itself.
find_root() {
  local c
  for c in "$@"; do has_images "$c" && { printf '%s' "$c"; return 0; }; done
  return 1
}

GV_ROOT=$(find_root \
  Data/external/gastrovision/dataset/Gastrovision \
  Data/external/gastrovision/dataset \
  Data/external/gastrovision) || GV_ROOT=""

say "external pipeline  $STAMP  ${#PLAN[@]} stage(s): ${PLAN[*]}"
say "  python    $PY"
say "  datasets  $DATASETS"
say "  model     ${VARIANT}, folds [$FOLDS], seed $SEED   (xai folds [$XAI_FOLDS])"
say "  gastrovision  ${GV_ROOT:-<absent>}"
say "  logs      $LOGDIR/${STAMP}_*.log"
say ""

command -v "$PY" >/dev/null 2>&1 || refuse \
"$PY is not executable.
   Every stage needs the project venv (torch, timm, shap, lime, pytorch_grad_cam);
   the system python3 has none of it and would fail mid-pipeline instead of here.
   fix: PY=/path/to/venv/bin/python bash Codes/scripts/run_external_pipeline.sh"

NEEDS_IMAGES=$(plan_has manifests zeroshot finetune xai && echo 1 || echo 0)
NEEDS_WEIGHTS=$(plan_has zeroshot finetune xai && echo 1 || echo 0)

if [ $NEEDS_IMAGES -eq 1 ] && grep -qw gastrovision <<< "$DATASETS" && [ -z "$GV_ROOT" ]; then
  refuse \
"no GastroVision images found under Data/external/gastrovision/.
   It is the only external set in this work, so without it there is no external
   result at all.
   fix: restore the download - see README.md, section Data."
fi

[ $NEEDS_WEIGHTS -eq 0 ] || [ -s "$DAP_CKPT" ] || refuse \
"$DAP_CKPT is missing or empty.
   ${VARIANT} is a domain-adaptive-pretrained model: without this checkpoint the
   architecture would be rebuilt on plain ImageNet weights and the external
   numbers would be attributed to the wrong model.
   fix: $PY Codes/scripts/dap_pretrain.py"

# Both eval arms and the attribution stage start from the GastroPath-trained
# checkpoints - xai_external.py builds its run_id with __gastropath__ too - so
# this is the same prerequisite for all three.
missing_ckpt=""
if [ $NEEDS_WEIGHTS -eq 1 ]; then
  for f in $FOLDS; do
    ck="Outputs/runs/gastroair__${VARIANT}__gastropath__f${f}__s${SEED}/checkpoint.pt"
    [ -s "$ck" ] || missing_ckpt="${missing_ckpt}f${f} "
  done
fi
[ -z "$missing_ckpt" ] || refuse \
"no usable ${VARIANT} checkpoint for fold(s): ${missing_ckpt%% }
   External evaluation re-uses the trained main-dataset folds; a missing fold
   silently turns a 5-fold external row into a 4-fold one.
   fix: VARIANTS=\"${VARIANT}\" FOLDS=\"${missing_ckpt//f/}\" bash Codes/scripts/run_gastroair.sh"

[ -s Data/splits/folds.csv ] || refuse \
"Data/splits/folds.csv is missing.
   The frozen folds define which images each checkpoint may see; they are never
   regenerated (PLAN.md 3.1).
   fix: restore the file from backup. Do NOT re-run build_splits.py - new folds
        invalidate every recorded run."

[ -s Outputs/registry.csv ] || refuse \
"Outputs/registry.csv is missing, so the tables have no internal results to
   compare the external ones against.
   fix: restore it, or rebuild it from the run directories before continuing."

# Stage scripts. Missing ones are a hard refusal for a real run, but only an
# annotation in --dry-run: the dry run is what you use while these files are
# still being written, so it has to keep printing the plan.
for name in "${PLAN[@]}"; do
  IFS='|' read -r _ script needs _ <<< "$(spec_for "$name")"
  for f in $script $needs; do
    [ -f "$f" ] && continue
    grep -qw -- "$f" <<< "${MISSING[*]:-}" && continue   # eval_external.py serves two stages
    MISSING+=("$f")
    if [ $DRY -eq 1 ]; then
      say "  NOT ON DISK YET  $f  (stage '$name')"
    else
      refuse \
"stage '$name' needs $f and it does not exist.
   Nothing downstream of it can be trusted, so the pipeline stops here rather
   than building a table out of whatever is already on disk.
   fix: write $f, or exclude the stage:
        bash Codes/scripts/run_external_pipeline.sh --skip $name"
    fi
  done
done

# The arm selector is the one flag that must be right, so it is checked rather
# than hoped for.
if grep -Eqw 'zeroshot|finetune' <<< "${PLAN[*]}"; then
  [ "$ZEROSHOT_ARGS" != "$FINETUNE_ARGS" ] || refuse \
"ZEROSHOT_ARGS and FINETUNE_ARGS are identical (\"$ZEROSHOT_ARGS\").
   The two stages would run the same command and the second would be recorded as
   a fine-tune arm it never performed.
   fix: set them to the two arm flags eval_external.py actually accepts."

  eval_script=$(script_for zeroshot)
  if [ -f "$eval_script" ]; then
    supports "$eval_script" "${ZEROSHOT_ARGS%% *}" || refuse \
"$eval_script does not list ${ZEROSHOT_ARGS%% *} in its --help, so this file and
   that CLI disagree about how the zero-shot and fine-tune arms are selected.
   Guessing here would run one arm twice and label the second one wrongly.
   fix: $PY $eval_script --help, then re-run with
        ZEROSHOT_ARGS='<zero-shot flags>' FINETUNE_ARGS='<fine-tune flags>' \\
          bash Codes/scripts/run_external_pipeline.sh"
  fi
fi

# Every eval stage reads the label mapping. A warning, not a refusal: MAPPING_JSON
# is this file's guess at where build_external_manifests.py writes it, and a wrong
# guess must not be able to stop a working pipeline.
if plan_has manifests && ! supports "$(script_for manifests)" --datasets; then
  say "  NOTE: the manifests stage runs once over every dataset it knows and writes"
  say "        one shared $MAPPING_JSON. DATASETS scopes the later stages only."
fi

if plan_has zeroshot finetune xai && ! plan_has manifests && [ ! -s "$MAPPING_JSON" ]; then
  say "  NOTE: $MAPPING_JSON is absent and the manifests stage is not in this run,"
  say "        so the external label mapping may be stale or missing. Set"
  say "        MAPPING_JSON if build_external_manifests.py writes it elsewhere."
fi

if [ ${#REFUSALS[@]} -gt 0 ]; then
  echo "REFUSING TO START - ${#REFUSALS[@]} prerequisite(s) missing:" >&2
  for r in "${REFUSALS[@]}"; do echo " * $r" >&2; echo >&2; done
  exit 1
fi

# --------------------------------------------------------------------------
# resolve the plan into concrete commands
# --------------------------------------------------------------------------

CMDS=()
add_cmd() {                       # stage, tag, dataset, script, args
  CMDS+=("$1|$2|$3|$4 $5")
}

for name in "${PLAN[@]}"; do
  script=$(script_for "$name")
  case "$name" in
    manifests)
      # ONE invocation, never one per dataset. build_external_manifests.py writes
      # a single shared label_mapping.json covering whatever it was asked about,
      # so looping it per dataset leaves that file documenting only the last one.
      # Measured here: splitting this stage in two silently dropped GastroVision
      # out of the mapping - and the mapping is the artifact a reviewer reads
      # hardest, so a truncated one is worse than no run at all.
      if supports "$script" --datasets; then
        add_cmd "$name" "" "" "$script" "--datasets $DATASETS"
      else
        add_cmd "$name" "" "" "$script" ""
      fi ;;

    zeroshot|finetune)
      if [ "$name" = zeroshot ]; then mode="$ZEROSHOT_ARGS"; else mode="$FINETUNE_ARGS"; fi
      # One invocation per dataset when the CLI takes a single dataset; otherwise
      # it iterates internally and one invocation covers everything. Same for
      # folds - and one fold per invocation is preferred where it is offered,
      # because then a fold that fails owns its own log and its own resume point
      # instead of taking the other four down with it.
      if supports "$script" --dataset; then targets="$DATASETS"; else targets="__all__"; fi
      if supports "$script" --fold; then eval_folds="$FOLDS"; else eval_folds="__all__"; fi
      for ds in $targets; do
        for fold in $eval_folds; do
          args="$mode"
          [ "$ds" = "__all__" ] || args="--dataset $ds $args"
          supports "$script" --variant && args="$args --variant $VARIANT"
          if [ "$fold" = "__all__" ]; then
            supports "$script" --all-folds && args="$args --all-folds"
          else
            args="$args --fold $fold"
          fi
          supports "$script" --seed && args="$args --seed $SEED"
          ctag="${ds#__all__}"
          [ "$fold" = "__all__" ] || ctag="${ctag}_f${fold}"
          add_cmd "$name" "${ctag#_}" "${ds#__all__}" "$script" "$args"
        done
      done ;;

    confusion)
      # NOT --variants $VARIANT. eval_external.py puts the protocol in the
      # variant (dap_air_zeroshot, dap_air_finetune50, ...) and that suffix is
      # its business, not this file's, so the panel names are read off the run
      # directories instead of guessed. @EXTVARIANTS@ is expanded when the
      # command runs, because in a full pipeline those runs do not exist yet at
      # the moment the plan is built.
      for ds in $DATASETS; do
        args="--dataset $ds --variants @EXTVARIANTS@"
        supports "$script" --seed && args="$args --seed $SEED"
        add_cmd "$name" "$ds" "$ds" "$script" "$args"
      done ;;

    curves)
      # curves.py discovers variants itself for a given dataset, which beats any
      # guess this file could make.
      for ds in $DATASETS; do
        args="--dataset $ds"
        supports "$script" --variants && args="$args --variants all"
        supports "$script" --seed     && args="$args --seed $SEED"
        add_cmd "$name" "$ds" "$ds" "$script" "$args"
      done ;;

    xai)
      # Here $VARIANT is right as-is: xai_external.py loads the GastroPath
      # checkpoint (its run_id is hard-coded __gastropath__) and applies it to
      # external images, so it never names an external run.
      for ds in $DATASETS; do
        for fold in $XAI_FOLDS; do
          args="--dataset $ds"
          supports "$script" --variant && args="$args --variant $VARIANT"
          supports "$script" --fold    && args="$args --fold $fold"
          supports "$script" --seed    && args="$args --seed $SEED"
          add_cmd "$name" "${ds}_f${fold}" "$ds" "$script" "$args"
        done
      done ;;

    stats)
      args=""
      supports "$script" --datasets && args="--datasets $DATASETS"
      supports "$script" --variant  && args="$args --variant $VARIANT"
      supports "$script" --seed     && args="$args --seed $SEED"
      add_cmd "$name" "" "" "$script" "$args" ;;

    tables|excel)
      # Both read the registry and every run directory; neither takes a dataset.
      add_cmd "$name" "" "" "$script" "" ;;
  esac
done

if [ ${#HELP_PROBE_FAILED[@]} -gt 0 ]; then
  say "  NOTE: could not read --help from: ${HELP_PROBE_FAILED[*]}"
  say "        Optional flags are passed anyway, so an unsupported one shows up as"
  say "        an argparse error rather than as a silently mis-scoped stage."
  say ""
fi

# --------------------------------------------------------------------------
# run-directory hygiene
# --------------------------------------------------------------------------
# A run is usable only if it FINISHED and its arrays survived. metrics.json alone
# is not proof: one run here had a valid metrics.json next to a 0-byte probs.npy,
# and since every table and figure is regenerated from probs.npy (PLAN.md 2) that
# run was a silent hole in a 5-fold row. RunWriter refuses any directory that
# exists, so a leftover from a crash or a reboot makes the next attempt report
# "already recorded" and drop the fold for good - hence the sweep before each
# eval stage.

usable_run() {
  [ -f "$1/metrics.json" ] && [ -s "$1/probs.npy" ]
}

# The token must be the DATASET FIELD of the run_id, not a substring of it. A
# variant called dap_external would otherwise make every gastropath run of that
# variant look external and get deleted - and those cost days of GPU time. The
# explicit gastropath guard is a second lock on the same door.
external_run_dirs() {
  local d base tok
  for d in Outputs/runs/*/; do
    [ -d "$d" ] || continue
    base=$(basename "$d")
    case "$base" in *__gastropath__*) continue ;; esac
    for tok in $EXTERNAL_TOKENS; do
      if [[ "$base" =~ __${tok}[a-z0-9_]*__f[0-9]+__s[0-9]+$ ]]; then
        printf '%s\n' "${d%/}"; break
      fi
    done
  done
}

count_usable_external() {
  local d n=0
  while read -r d; do
    [ -n "$d" ] && usable_run "$d" && n=$((n + 1))
  done < <(external_run_dirs)
  printf '%s' "$n"
}

# The variant field of every usable run for one dataset, deduplicated. run_id is
# "{model}[__{variant}]__{dataset}__f{fold}__s{seed}", so strip the dataset
# onwards and then the leading model name; a run with no variant segment yields
# the model name, which is what confusion.py would need to name it anyway.
external_variants() {                       # $1 = dataset
  local d base v
  for d in Outputs/runs/*__"$1"__f*__s"$SEED"/; do
    [ -d "$d" ] || continue
    usable_run "${d%/}" || continue
    base=$(basename "$d")
    v=${base%%__"$1"__*}
    printf '%s\n' "${v#*__}"
  done | sort -u | tr '\n' ' '
}

sweep_broken_runs() {
  local d n=0
  while read -r d; do
    [ -n "$d" ] || continue
    usable_run "$d" && continue
    n=$((n + 1))
    if [ $DRY -eq 1 ]; then
      say "  would clear unusable run dir: $d"
    else
      say "  clearing unusable run dir: $d"
      rm -rf -- "$d"
    fi
  done < <(external_run_dirs)
  # The registry is append-only, so a cleared run that got as far as its registry
  # row leaves that row behind pointing at a directory that no longer exists.
  [ $n -eq 0 ] || say "  ($n cleared; check for stale rows: $PY Codes/src/engine/run_writer.py --list)"
}

# --------------------------------------------------------------------------
# the run loop
# --------------------------------------------------------------------------

RESULTS=()
n_ok=0; n_skip=0; n_none=0; n_fail=0
started=$(date +%s)
last_stage=""

idx=0
for entry in "${CMDS[@]}"; do
  idx=$((idx + 1))
  IFS='|' read -r name tag ds cmd <<< "$entry"
  label="$name${tag:+ ($tag)}"
  log="$LOGDIR/${STAMP}_$(printf '%02d' $idx)_${name}${tag:+_$tag}.log"

  # Sweep once per eval stage, not once per command, or the second dataset's
  # sweep would run after the first dataset's runs are already on disk.
  if { [ "$name" = zeroshot ] || [ "$name" = finetune ]; } && [ "$name" != "$last_stage" ]; then
    sweep_broken_runs
  fi
  last_stage="$name"

  if [[ "$cmd" == *@EXTVARIANTS@* ]]; then
    vs=$(external_variants "$ds")
    # Falling back to $VARIANT keeps the failure legible: the stage then reports
    # "no usable run for dataset X" naming the id it looked for, rather than
    # being handed an empty --variants and erroring on the flag instead.
    [ -n "$vs" ] || vs="$VARIANT"
    cmd=${cmd//@EXTVARIANTS@/${vs% }}
  fi

  if [ $DRY -eq 1 ]; then
    say "$(printf '%2d/%-2d %-20s %s' "$idx" "${#CMDS[@]}" "$label" "$PY $cmd")"
    continue
  fi

  before=$(count_usable_external)
  t0=$(date +%s)
  printf '[%s] %2d/%-2d %-20s ' "$(date +%H:%M:%S)" "$idx" "${#CMDS[@]}" "$label" | tee -a "$PIPELOG"

  # shellcheck disable=SC2086  # cmd is a deliberately word-split command line
  "$PY" $cmd > "$log" 2>&1
  rc=$?
  secs=$(( $(date +%s) - t0 ))

  detail=$(grep -v '^[[:space:]]*$' "$log" | tail -1 | cut -c1-64)
  if [ "$name" = zeroshot ] || [ "$name" = finetune ]; then
    after=$(count_usable_external)
    detail="+$((after - before)) usable run dir(s); $detail"
  fi

  if [ $rc -eq 0 ]; then
    status=ok; n_ok=$((n_ok + 1))
  elif grep -qi "FileExistsError\|runs are immutable\|already exists" "$log"; then
    # RunWriter's refusal IS the resume mechanism, not a failure: the fold is
    # already recorded. A stage that hit this and something else still shows as
    # skipped, so read the log when the run-dir delta is not what you expected.
    status=skip; n_skip=$((n_skip + 1))
  elif [ "$name" = curves ] \
       && grep -qi "readable history\|no runs matching" "$log"; then
    # curves.py plots history.csv. A zero-shot arm never trains, so it writes no
    # history and there is genuinely nothing to draw. That is an expected empty
    # result, reported as such - not a pass, and not a failure to chase.
    status=none; n_none=$((n_none + 1))
  else
    status=FAIL; n_fail=$((n_fail + 1))
  fi

  printf '%-5s %5ds  %s\n' "$status" "$secs" "$detail" | tee -a "$PIPELOG"
  [ "$status" = FAIL ] && tail -4 "$log" | sed 's/^/        /' | tee -a "$PIPELOG"
  RESULTS+=("$label|$status|$secs|$log")

  if [ "$status" = FAIL ] && [ $KEEP_GOING -eq 0 ]; then
    say ""
    say "STOPPING at '$label' (rc=$rc). The stages after it read what this one"
    say "writes, so continuing would produce tables from incomplete inputs."
    say "Fix it and resume with:  bash Codes/scripts/run_external_pipeline.sh --from $name"
    say "Or force on with --keep-going if you know the outputs are independent."
    break
  fi
done

# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------

say ""
say "----------------------------------------------------------------------"
if [ $DRY -eq 1 ]; then
  say "DRY RUN - nothing executed. ${#CMDS[@]} command(s) across ${#PLAN[@]} stage(s)."
  say "Preflight passed: external images, DAP checkpoint, ${VARIANT} folds, splits, registry."
  if [ ${#MISSING[@]} -eq 0 ]; then
    say "All stage scripts are present, so a real run would start."
  else
    say "${#MISSING[@]} required file(s) are not on disk yet; a real run would refuse."
  fi
  say "summary: $PIPELOG"
  exit 0
fi

for r in "${RESULTS[@]}"; do
  IFS='|' read -r label status secs log <<< "$r"
  printf '  %-22s %-5s %5ds  %s\n' "$label" "$status" "$secs" "$log" | tee -a "$PIPELOG"
done
not_run=$(( ${#CMDS[@]} - ${#RESULTS[@]} ))
say "$n_ok ok, $n_skip skipped (already recorded), $n_none nothing to produce, \
$n_fail failed, $not_run not reached, of ${#CMDS[@]} in $(( ($(date +%s) - started) / 60 )) min"
say "usable external run dirs now: $(count_usable_external)"
say "summary: $PIPELOG"
say ""
say "Reminder for anything quoted from this run: latency is measured on a shared"
say "GPU unless re-measured by scripts/remeasure_efficiency.py; GastroVision is"
say "cleaner but not unseen - one of its centres also sourced the HyperKvasir"
say "data used for DAP pretraining."

[ $n_fail -eq 0 ] || exit 1
