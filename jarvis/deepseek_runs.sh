#!/usr/bin/env bash
# Runs DeepSeek-V4-Flash-0731 on the planned conditions of one or more benchmarks, with thinking or without, with one
# command: it submits an executor pinned to an H200 node and one suite job that runs the listed suites in turn
# against it, regrades AA-LCR with Luna, recomputes the intervals and stops the executor. See
# docs/jarvis_suites/DEEPSEEK.md.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../linux/common.sh"
cd "$REPO_ROOT"

usage() {
  echo 'Usage: bash jarvis/deepseek_runs.sh <suite-id> <benchmarks: aa_lcr,mrcr,longbench in any order>'
  echo 'From the login node, with the CUDA 13.0 toolkit and gcc 13 loaded, submits a DeepSeek-V4-Flash-0731 executor'
  echo 'pinned to EXECUTOR_NODE (default g213) and one suite job that waits for it, runs the listed benchmarks'"'"''
  echo 'planned conditions with the recipe, regrades AA-LCR with Luna, recomputes the intervals and cancels the'
  echo 'executor. Submit the same command again to resume: finished runs and grades are skipped.'
  echo 'THINKING=1 thinks, at REASONING_EFFORT (low or high) with an output allowance of THINKING_ALLOWANCE tokens'
  echo '(both required); without it, answers are greedy and AA-LCR adds its repeats.'
  echo 'DEEPSEEK_TIME (default 24:00:00) is the time limit of both jobs. EXECUTOR_MIN_LOCAL_FREE_GB (default 20)'
  echo 'assumes the weights are on the node; a first start elsewhere downloads 167 GB and needs 200. For a pilot:'
  echo 'MAX_ROWS (AA-LCR and LongBench-v2) and MRCR_ROWS_PER_SOURCE limit the questions, and AA_LCR_ONLY,'
  echo 'MRCR_ONLY and LONGBENCH_ONLY choose the conditions.'
  echo 'DRY_RUN=1 prints every suite command on this node without submitting.'
}

MODE=submit
if [[ "${1:-}" == job ]]; then MODE=job; shift; fi
case "${1:-}" in help|-h|--help) usage; exit 0 ;; esac
SUITE="${1:-}"
BENCHMARKS="${2:-}"
MODEL=deepseek-ai/DeepSeek-V4-Flash-0731
NODE="${EXECUTOR_NODE:-g213}"
TIME_LIMIT="${DEEPSEEK_TIME:-24:00:00}"
WINDOW=1048576
MODULES_LOAD="module load gcc/13.1.0 cuda13.0/toolkit/13.0.2"
# vLLM 0.26.0, the release DeepSeek-V4's serving was checked with (docs/extension_todo.md, Smoke-test commands).
VLLM_VENV="$HOME/.venvs/adarsh-vllm-v4"
VLLM_ARGS="--trust-remote-code --kv-cache-dtype fp8 --block-size 256 --enable-expert-parallel --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 --max-num-seqs 1"
# Prepared with DeepSeek's tokenizer; the same questions as Qwen's benchmark_data/mrcr_v2_4needle_100k_1200k.
MRCR_DATA=benchmark_data/mrcr_v2_4needle_100k_1200k_deepseek_v4
# One record per node, so executors on two nodes can serve suites at the same time.
METADATA=".cache/serving_metadata-deepseek-$NODE.json"
RECIPE="--evidence-selection fusion --child-tokens 1024 --child-overlap-tokens 128 --neighbor-children 1 --packing fill --document-floor"

step() { echo "[DEEPSEEK] $*"; }
fail() { echo "[DEEPSEEK] ERROR: $*" >&2; exit 1; }
if [[ -z "$SUITE" || -z "$BENCHMARKS" ]]; then usage >&2; exit 2; fi
for benchmark in ${BENCHMARKS//,/ }; do
  [[ "$benchmark" == aa_lcr || "$benchmark" == mrcr || "$benchmark" == longbench ]] \
    || fail "Unknown benchmark $benchmark; use aa_lcr, mrcr or longbench"
done
if [[ "${THINKING:-0}" == 1 ]]; then
  [[ "${THINKING_ALLOWANCE:-}" =~ ^[1-9][0-9]*$ ]] || fail "Set THINKING_ALLOWANCE, the output allowance in tokens"
  [[ "${REASONING_EFFORT:-}" == low || "${REASONING_EFFORT:-}" == high ]] || fail "Set REASONING_EFFORT to low or high"
  export THINKING THINKING_ALLOWANCE REASONING_EFFORT
else
  [[ "${THINKING:-0}" == 0 ]] || fail "THINKING is $THINKING; use 1 or leave it unset"
  [[ -z "${THINKING_ALLOWANCE:-}${REASONING_EFFORT:-}" ]] \
    || fail "THINKING_ALLOWANCE and REASONING_EFFORT apply only with THINKING=1"
fi

RESUME="$MODULES_LOAD && "
for name in EXECUTOR_NODE THINKING THINKING_ALLOWANCE REASONING_EFFORT DEEPSEEK_TIME EXECUTOR_MIN_LOCAL_FREE_GB \
    MAX_ROWS MRCR_ROWS_PER_SOURCE AA_LCR_ONLY MRCR_ONLY LONGBENCH_ONLY; do
  if [[ -n "${!name:-}" ]]; then RESUME+="$name=$(printf '%q' "${!name}") "; fi
done
RESUME+="bash $(basename "$REPO_ROOT")/jarvis/deepseek_runs.sh $SUITE $BENCHMARKS"

# Waits while the executor job is queued or loading, which can include downloading the model to the node;
# the job's time limit bounds the wait.
wait_for_executor() {
  local state
  step "Waiting for executor job $DEEPSEEK_EXECUTOR_JOB ($DEEPSEEK_EXECUTOR_URL_FILE)"
  until [[ -s "$DEEPSEEK_EXECUTOR_URL_FILE" ]] && "$BENCHMARK_VENV/bin/python" -c \
      'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=10)' \
      "$(cat "$DEEPSEEK_EXECUTOR_URL_FILE")/models" 2> /dev/null; do
    state="$(squeue -h -j "$DEEPSEEK_EXECUTOR_JOB" -o %T 2> /dev/null || true)"
    [[ "$state" == PENDING || "$state" == CONFIGURING || "$state" == RUNNING ]] \
      || fail "Executor job $DEEPSEEK_EXECUTOR_JOB ended (${state:-no longer queued}) before it was ready"
    sleep 30
  done
  OPENAI_COMPAT_EXECUTOR_BASE_URL="$(cat "$DEEPSEEK_EXECUTOR_URL_FILE")"
  [[ "$OPENAI_COMPAT_EXECUTOR_BASE_URL" == "http://$NODE."* ]] \
    || fail "Executor is at $OPENAI_COMPAT_EXECUTOR_BASE_URL, not on $NODE"
  step "Executor ready at $OPENAI_COMPAT_EXECUTOR_BASE_URL"
}

# The record of step 4 of docs/jarvis_suites/EXECUTOR.md, for the H200 node, with the server's settings.
record_serving_metadata() {
  mkdir -p "$(dirname "$METADATA")"
  VLLM_VENV="$VLLM_VENV" VLLM_ARGS="$VLLM_ARGS" "$BENCHMARK_VENV/bin/python" - "$OPENAI_COMPAT_EXECUTOR_BASE_URL" "$METADATA" <<'EOF'
import datetime, json, os, subprocess, sys, urllib.request

base = sys.argv[1].rstrip("/")
with urllib.request.urlopen(base + "/models", timeout=10) as response:
    served = json.load(response)["data"]
vllm_python = os.path.join(os.environ["VLLM_VENV"], "bin", "python")
vllm = subprocess.run([vllm_python, "-c", "import importlib.metadata as m; print(m.version('vllm'))"],
                      capture_output=True, text=True, check=True).stdout.strip()
metadata = {
    "recorded_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "cluster": "Jarvis",
    "executor_base_url": base,
    "gpus": "4 x NVIDIA H200 NVL (gpu-h200 partition)",
    "tensor_parallel_size": 4,
    "vllm_version": vllm,
    "vllm_args": os.environ["VLLM_ARGS"],
    "served_models": [{"id": m["id"], "max_model_len": m.get("max_model_len")} for m in served],
}
with open(sys.argv[2], "w") as handle:
    handle.write(json.dumps(metadata, indent=2) + "\n")
print(json.dumps(metadata, indent=2))
EOF
}

run_deepseek() {
  local failed=() benchmark
  if [[ "${DRY_RUN:-0}" != 1 ]]; then
    trap 'scancel "$DEEPSEEK_EXECUTOR_JOB"' EXIT
    wait_for_executor
    record_serving_metadata
  fi
  export OPENAI_COMPAT_EXECUTOR_BASE_URL="${OPENAI_COMPAT_EXECUTOR_BASE_URL:-http://$NODE:8000/v1}"
  export OPENAI_COMPAT_EXECUTOR_MODEL="$MODEL" MRCR_DATA_DIR="$MRCR_DATA" SUITE_RESUME="$RESUME"
  export AA_LCR_SERVING_METADATA="$METADATA" MRCR_SERVING_METADATA="$METADATA" LONGBENCH_SERVING_METADATA="$METADATA"
  if [[ "${THINKING:-0}" == 1 ]]; then export SERVED_WINDOW="$WINDOW"; else export PLANNED=1; fi

  for benchmark in ${BENCHMARKS//,/ }; do
    case "$benchmark" in
      aa_lcr)
        ONLY="${AA_LCR_ONLY:-}" AA_LCR_RECIPE="$RECIPE" AA_LCR_GRADER=executor bash linux/run_aa_lcr_suite.sh "$SUITE" \
          || failed+=(AA-LCR)
        ONLY="${AA_LCR_ONLY:-}" AA_LCR_RECIPE="$RECIPE" AA_LCR_GRADER=luna bash linux/run_aa_lcr_suite.sh "$SUITE" \
          || failed+=("AA-LCR Luna regrade")
        run_command "$BENCHMARK_VENV/bin/python" -m aa_lcr.intervals "benchmark_artifacts/aa_lcr/suites/$SUITE" \
          || failed+=("AA-LCR intervals") ;;
      longbench)
        ONLY="${LONGBENCH_ONLY:-}" LONGBENCH_RECIPE="$RECIPE" bash linux/run_longbench_suite.sh "$SUITE" \
          || failed+=(LongBench-v2)
        run_command "$BENCHMARK_VENV/bin/python" -m long_bench_v2.intervals "benchmark_artifacts/longbench_v2/suites/$SUITE" \
          || failed+=("LongBench-v2 intervals") ;;
      mrcr)
        ONLY="${MRCR_ONLY:-}" MRCR_RECIPE="$RECIPE" bash linux/run_mrcr_suite.sh "$SUITE" || failed+=(MRCR)
        run_command "$BENCHMARK_VENV/bin/python" -m mrcr_v2.intervals "benchmark_artifacts/mrcr_v2/suites/$SUITE" \
          || failed+=("MRCR intervals") ;;
    esac
  done

  if (( ${#failed[@]} )); then
    fail "Failed: ${failed[*]}. See the lines above, fix the cause and submit $RESUME again."
  fi
  step "All runs, grades and intervals complete"
}

submit() {
  local output executor_job
  source "$SCRIPT_DIR/lib/env.sh"
  # DeepSeek-V4's attention kernels are compiled when the server starts, by nvcc from the CUDA 13.0 toolkit with
  # gcc 13 for C++20. The executor job inherits them from this shell, since a job's shell has no module command.
  [[ "$(nvcc --version 2> /dev/null)" == *"release 13.0"* && "$(gcc -dumpversion 2> /dev/null)" == 13* ]] \
    || fail "Load the CUDA 13.0 toolkit and gcc 13 first: $MODULES_LOAD"
  if [[ ",$BENCHMARKS," == *,mrcr,* && ! -f "$MRCR_DATA/dataset_manifest.json" ]]; then
    fail "$MRCR_DATA is missing; prepare it first (docs/jarvis_suites/DEEPSEEK.md, step 1)"
  fi
  # The partition is named so that settings left in the shell for another executor do not move it.
  output="$(EXECUTOR_PARTITION=gpu-h200 EXECUTOR_GRES=gpu:h200:4 EXECUTOR_MEM=400G EXECUTOR_TIME="$TIME_LIMIT" \
    EXECUTOR_MODEL="$MODEL" EXECUTOR_TP_SIZE=4 EXECUTOR_MAX_MODEL_LEN="$WINDOW" \
    EXECUTOR_MIN_LOCAL_FREE_GB="${EXECUTOR_MIN_LOCAL_FREE_GB:-20}" VLLM_GPU_MEMORY_UTILIZATION=0.90 \
    VLLM_EXTRA_ARGS="$VLLM_ARGS" VLLM_VENV="$VLLM_VENV" EXECUTOR_NODE="$NODE" bash "$SCRIPT_DIR/run.sh" submit executor)"
  echo "$output"
  executor_job="$(awk '/Submitted batch job/ {print $4}' <<< "$output")"
  [[ -n "$executor_job" ]] || fail "Could not read the executor's job ID"
  step "Executor job $executor_job on $NODE"
  DEEPSEEK_EXECUTOR_JOB="$executor_job" DEEPSEEK_EXECUTOR_URL_FILE="$PROJECT_LOG_DIR/executor-$executor_job.url" \
    EXECUTOR_NODE="$NODE" CLIENT_DEPENDENCY="after:$executor_job" CLIENT_TIME="$TIME_LIMIT" \
    CLIENT_CMD="bash jarvis/deepseek_runs.sh job $SUITE $BENCHMARKS" bash "$SCRIPT_DIR/run.sh" submit client-gpu
  step "The suite job starts once the executor does; follow it in $PROJECT_LOG_DIR/rlms-client-gpu-<job id>.out"
  step "Resume or repeat with: $RESUME"
}

if [[ "$MODE" == job || "${DRY_RUN:-0}" == 1 ]]; then run_deepseek; else submit; fi
