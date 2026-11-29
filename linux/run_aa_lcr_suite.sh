#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
source "$LINUX_SCRIPT_DIR/suite_common.sh"

usage() {
  echo 'Usage: bash linux/run_aa_lcr_suite.sh [suite-id]'
  echo 'Runs every AA-LCR workshop condition in turn and grades each with the executor when it finishes.'
  echo 'On Jarvis, submit it with: bash jarvis/run_suite.sh aa_lcr [suite-id]'
  echo 'Rerun with the same suite ID to resume: finished runs and grades are skipped, and an'
  echo 'unfinished folder is moved aside before it is retried.'
  echo 'ONLY=name,... runs a subset. AA_LCR_RECIPE="<hybrid flags>" adds the upgraded-recipe runs.'
  echo 'AA_LCR_GRADER=luna regrades the finished runs with GPT-5.6 Luna through OpenRouter instead.'
  echo 'THINKING=1 runs the planned thinking conditions (docs/jarvis_suites/THINKING.md), served SERVED_WINDOW'
  echo 'tokens (default 262144), at REASONING_EFFORT for DeepSeek-V4; PLANNED=1 runs the planned conditions'
  echo 'without thinking. MAX_ROWS=N takes the first N questions, for a pilot.'
  echo 'DRY_RUN=1 prints the commands without running them.'
}
case "${1:-}" in help|-h|--help) usage; exit 0 ;; esac
cd "$REPO_ROOT"

SUITE="${1:-$(date -u +%Y%m%dT%H%M%SZ)}"
SUITE_LABEL="AA-LCR SUITE"
ROOT="benchmark_artifacts/aa_lcr/suites/$SUITE"
LOG_DIR="$ROOT/logs"
DATA_DIR="${AA_LCR_DATA_DIR:-benchmark_data/aa_lcr/v1.1}"
SERVING_METADATA="${AA_LCR_SERVING_METADATA:-.cache/serving_metadata.json}"
EXECUTOR_URL="${OPENAI_COMPAT_EXECUTOR_BASE_URL:-http://127.0.0.1:8000/v1}"
EXECUTOR_MODEL="${OPENAI_COMPAT_EXECUTOR_MODEL:-Qwen/Qwen3.6-35B-A3B}"
GRADER="${AA_LCR_GRADER:-executor}"
ONLY="${ONLY:-}"
# Runs are graded afterwards by the executor (then by Luna); naming it here keeps a
# host's default evaluator, such as Jarvis's, out of the run manifests.
COMMON=(--output-root "$ROOT" --execution-only --max-output-tokens 4096 --fail-fast --serving-metadata "$SERVING_METADATA"
  --evaluator-model "$EXECUTOR_MODEL" --evaluator-base-url "$EXECUTOR_URL")
THINKING="${THINKING:-0}"
PLANNED="${PLANNED:-0}"
FULL="--context-window-tokens 262144 --max-input-tokens 258048"
if [[ "$THINKING" == 1 ]]; then
  ALLOWANCE="${THINKING_ALLOWANCE:?THINKING=1 needs THINKING_ALLOWANCE, the output allowance in tokens}"
  WINDOW="${SERVED_WINDOW:-262144}"
  # Each condition keeps its input budget; the allowance comes on top, in the whole window.
  COMMON+=(--thinking --context-window-tokens "$WINDOW" --max-output-tokens "$ALLOWANCE")
  if [[ -n "${REASONING_EFFORT:-}" ]]; then COMMON+=(--reasoning-effort "$REASONING_EFFORT"); fi
  # Long enough to write the whole allowance at 50 tokens a second.
  if (( ALLOWANCE / 50 > 1800 )); then COMMON+=(--request-timeout-seconds $((ALLOWANCE / 50))); fi
  # The thinking-off budget, unless the window leaves less beside the allowance. AA-LCR's longest prompt is
  # 122K tokens, so every prompt is still sent whole.
  FULL="--context-window-tokens 262144 --max-input-tokens $((WINDOW - ALLOWANCE < 258048 ? WINDOW - ALLOWANCE : 258048))"
fi
if [[ -n "${MAX_ROWS:-}" ]]; then COMMON+=(--max-rows "$MAX_ROWS"); fi

B64="--context-window-tokens 65536 --max-input-tokens 61440"
B32="--context-window-tokens 32768 --max-input-tokens 28672"
B80="--context-window-tokens 81920 --max-input-tokens 77824"
condition full          direct "$FULL"
condition no_context    direct "$B64 --no-context"
condition middle        direct "$B64 --direct-overflow middle"
condition middle_marked direct "$B64 --direct-overflow middle-marked"
condition head          direct "$B64 --direct-overflow head"
condition dense         hybrid "$B64"
condition position      hybrid "$B64 --evidence-selection position"
condition random0       hybrid "$B64 --evidence-selection random --selection-seed 0"
condition random1       hybrid "$B64 --evidence-selection random --selection-seed 1"
condition random2       hybrid "$B64 --evidence-selection random --selection-seed 2"
condition bm25          hybrid "$B64 --evidence-selection bm25"
condition fusion        hybrid "$B64 --evidence-selection fusion"
condition middle_32k    direct "$B32 --direct-overflow middle"
condition position_32k  hybrid "$B32 --evidence-selection position"
condition middle_80k    direct "$B80 --direct-overflow middle"
condition position_80k  hybrid "$B80 --evidence-selection position"
condition bm25_32k      hybrid "$B32 --evidence-selection bm25"
condition bm25_80k      hybrid "$B80 --evidence-selection bm25"
# The ladder adds the recipe's steps to fusion one at a time. AA-LCR is held out, so its rungs ran only after
# the recipe was fixed on MRCR and LongBench-v2. Ladder 3 is the recipe without --document-floor, so it
# isolates the floor on multi-document questions.
LADDER="--evidence-selection fusion --child-tokens 1024 --child-overlap-tokens 128"
LADDER3="$LADDER --neighbor-children 1 --packing fill"
condition ladder1       hybrid "$B64 $LADDER"
condition ladder2       hybrid "$B64 $LADDER --neighbor-children 1"
condition ladder3       hybrid "$B64 $LADDER3"
condition ladder3_32k   hybrid "$B32 $LADDER3"
condition ladder3_80k   hybrid "$B80 $LADDER3"
# The recipe's steps under question-blind and BM25 ranking, so the recipe's margin over position and BM25
# is not also a difference in chunking, packing and document coverage.
STEPS="--child-tokens 1024 --child-overlap-tokens 128 --neighbor-children 1 --packing fill --document-floor"
condition position_recipe     hybrid "$B64 --evidence-selection position $STEPS"
condition position_recipe_32k hybrid "$B32 --evidence-selection position $STEPS"
condition position_recipe_80k hybrid "$B80 --evidence-selection position $STEPS"
condition bm25_recipe         hybrid "$B64 --evidence-selection bm25 $STEPS"
condition bm25_recipe_32k     hybrid "$B32 --evidence-selection bm25 $STEPS"
condition bm25_recipe_80k     hybrid "$B80 --evidence-selection bm25 $STEPS"
# Regrading needs only the names, so Luna mode covers the recipe runs without the flags.
if [[ -n "${AA_LCR_RECIPE:-}" || "$GRADER" == luna ]]; then
  condition upgraded     hybrid "$B64 ${AA_LCR_RECIPE:-}"
  condition upgraded_32k hybrid "$B32 ${AA_LCR_RECIPE:-}"
  condition upgraded_80k hybrid "$B80 ${AA_LCR_RECIPE:-}"
fi
if [[ "$THINKING" == 1 || "$PLANNED" == 1 ]]; then
  # The same prompts again, with other sampling seeds when thinking, to measure how much a run varies.
  condition middle_repeat2   direct "$B64 --direct-overflow middle --sampling-seed 2"
  condition middle_repeat3   direct "$B64 --direct-overflow middle --sampling-seed 3"
  if [[ -n "${AA_LCR_RECIPE:-}" || "$GRADER" == luna ]]; then
    condition upgraded_repeat2 hybrid "$B64 ${AA_LCR_RECIPE:-} --sampling-seed 2"
    condition upgraded_repeat3 hybrid "$B64 ${AA_LCR_RECIPE:-} --sampling-seed 3"
  fi
  # The runs planned for every new model (docs/extension_experiments.csv), headline runs first.
  ONLY="${ONLY:-full,middle,upgraded,position,position_recipe,bm25_recipe,no_context,middle_repeat2,middle_repeat3,upgraded_repeat2,upgraded_repeat3,middle_32k,upgraded_32k,middle_80k,upgraded_80k}"
fi
select_conditions

case "$GRADER" in
  executor)
    GRADER_MODEL="$EXECUTOR_MODEL"
    GRADER_URL="$EXECUTOR_URL"
    GRADER_FLAGS=(--grader-api-style vllm) ;;
  luna)
    GRADER_MODEL=openai/gpt-5.6-luna
    GRADER_URL=https://openrouter.ai/api/v1
    GRADER_FLAGS=(--grader-api-style openai --grader-reasoning-effort medium
      --evaluator-api-key-env OPENROUTER_API_KEY) ;;
  *) fail "AA_LCR_GRADER must be executor or luna" ;;
esac
GRADES="$ROOT/regrades/${GRADER_MODEL##*/}"

# The runner and aa_lcr.regrade both write manifest.json last.
finished() { [[ -f "$1/manifest.json" ]]; }

regrade() {
  local run="$1" output="$2"; shift 2
  run_command "$BENCHMARK_VENV/bin/python" -m aa_lcr.regrade \
    --source-run "$ROOT/$run" --output-dir "$output" \
    --questions-csv "$DATA_DIR/AA-LCR_Dataset.csv" \
    --documents-root "$DATA_DIR/extracted_text/lcr" \
    --dataset-manifest "$DATA_DIR/dataset_manifest.json" \
    --evaluator-model "$GRADER_MODEL" --evaluator-base-url "$GRADER_URL" "${GRADER_FLAGS[@]}" "$@"
}

graded() { finished "$GRADES/$2/${SUITE}_$1"; }

grade() {
  local name="$1" run="$2/${SUITE}_$1"
  set_aside "$GRADES/$run"
  step "  grade: $GRADER_MODEL (log: $LOG_DIR/${name}.grade-${GRADER_MODEL##*/}.log)"
  logged "$LOG_DIR/${name}.grade-${GRADER_MODEL##*/}.log" regrade "$run" "$GRADES/$run"
}

after_run() {
  if graded "$1" "$2"; then
    step "  grade: already done"
  elif grade "$1" "$2"; then
    step "  grade: done"
  else
    step "  grade: FAILED; see $LOG_DIR/$1.grade-${GRADER_MODEL##*/}.log"
    FAILED+=("$1 (grade)")
  fi
}

RESUME="bash linux/run_aa_lcr_suite.sh $SUITE"
[[ "$GRADER" == executor ]] || RESUME="AA_LCR_GRADER=$GRADER $RESUME"
if [[ -n "${MAX_ROWS:-}" ]]; then RESUME="MAX_ROWS=$MAX_ROWS $RESUME"; fi
if [[ "$THINKING" == 1 ]]; then
  RESUME="THINKING=1 THINKING_ALLOWANCE=$ALLOWANCE ${SERVED_WINDOW:+SERVED_WINDOW=$SERVED_WINDOW }${REASONING_EFFORT:+REASONING_EFFORT=$REASONING_EFFORT }$RESUME"
elif [[ "$PLANNED" == 1 ]]; then
  RESUME="PLANNED=1 $RESUME"
fi
start_suite "grader $GRADER_MODEL"

if [[ "$GRADER" == luna ]]; then
  if [[ "${DRY_RUN:-0}" != 1 ]]; then
    if [[ -z "${OPENROUTER_API_KEY:-}" && -f .env ]]; then
      set -a; source .env; set +a
    fi
    [[ -n "${OPENROUTER_API_KEY:-}" ]] || fail "OPENROUTER_API_KEY is not set and not in .env"
  fi
  FINISHED=()
  for i in "${SELECTED[@]}"; do
    if finished "$ROOT/${MODES[$i]}/${SUITE}_${NAMES[$i]}" || [[ "${DRY_RUN:-0}" == 1 ]]; then
      FINISHED+=("$i")
    else
      step "${NAMES[$i]}: no finished run, skipping"
      FAILED+=("${NAMES[$i]} (no finished run)")
    fi
  done
  (( ${#FINISHED[@]} )) || fail "No finished runs to regrade in suite $SUITE"

  # One call first, so a bad key or empty credits stop the suite before the
  # parallel regrades. Reasoning tokens are not checked: Luna reasons adaptively
  # and often uses none on a grading prompt, even at high effort.
  first="${MODES[${FINISHED[0]}]}/${SUITE}_${NAMES[${FINISHED[0]}]}"
  check="$GRADES/check/${SUITE}_${NAMES[${FINISHED[0]}]}-$(date -u +%Y%m%dT%H%M%SZ)"
  step "Checking one Luna call on $first (question 1)"
  logged "$LOG_DIR/luna-check.log" regrade "$first" "$check" --question-ids 1 \
    || fail "The Luna check call failed; see $LOG_DIR/luna-check.log"

  step "Regrading ${#FINISHED[@]} runs in parallel"
  PIDS=()
  for i in "${FINISHED[@]}"; do
    step "${NAMES[$i]}"
    if graded "${NAMES[$i]}" "${MODES[$i]}"; then
      step "  grade: already done"
    elif [[ "${DRY_RUN:-0}" == 1 ]]; then
      grade "${NAMES[$i]}" "${MODES[$i]}"
    else
      grade "${NAMES[$i]}" "${MODES[$i]}" & PIDS+=("$!:${NAMES[$i]}")
    fi
  done
  for entry in ${PIDS[@]+"${PIDS[@]}"}; do
    if wait "${entry%%:*}"; then
      step "${entry#*:}: grade done"
    else
      step "${entry#*:}: grade FAILED; see $LOG_DIR/${entry#*:}.grade-${GRADER_MODEL##*/}.log"
      FAILED+=("${entry#*:}")
    fi
  done
else
  check_executor
  run_conditions aa_lcr "${COMMON[@]}"
fi

step "Results table:"
run_command "$BENCHMARK_VENV/bin/python" -m aa_lcr.results_table "$ROOT" --grader "${GRADER_MODEL##*/}" \
  || step "Results table failed; the runs and grades are unaffected"
finish_suite
