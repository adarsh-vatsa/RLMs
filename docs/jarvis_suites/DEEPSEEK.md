# DeepSeek runs (DeepSeek-V4-Flash-0731)

DeepSeek-V4-Flash-0731 on one gpu-h200 node, with thinking and without, on the conditions
planned for every new model in [extension_experiments.csv](../extension_experiments.csv).
The plan and its decisions are in [extension_todo.md](../extension_todo.md). One command
per configuration submits the executor and a suite job, as for
[Qwen with thinking](THINKING.md).

## What changes for DeepSeek

- **The executor.** vLLM 0.26.0 from `$HOME/.venvs/adarsh-vllm-v4`, with the settings of
  the smoke test: tensor parallel 4 with expert parallel, an FP8 KV cache, the whole
  1,048,576-token window and one request at a time, on g213, where the weights are
  cached. It compiles its kernels as it starts, about 12 minutes, which needs the CUDA
  13.0 toolkit and gcc 13 in the shell that submits it.
- **Token counting.** DeepSeek ships no chat template, so `execution.tokens.load_tokenizer`
  gives its tokenizer one that renders what vLLM renders with thinking off. It reproduces
  the smoke test's prompt counts (14, 26 and 269,018). Prompts are counted with thinking
  off, as Qwen's are.
- **The same questions.** Budgets are in each model's own tokens, and the questions are
  Qwen's: AA-LCR's 100; MRCR's 120, from data prepared with DeepSeek's tokenizer (step 1);
  LongBench-v2's 221, listed in `benchmark_data/long_bench_v2/workshop_source_ids.txt`.
  DeepSeek's tokenizer counts about 2% fewer tokens on MRCR, where every conversation stays
  within the prepared bounds, and about 6% fewer on LongBench-v2, where the token bounds
  would select 217 questions, only 212 of them Qwen's.
- **Without thinking.** Greedy, as every thinking-off run. DeepSeek's greedy answers do not
  repeat (smoke test), so AA-LCR runs `middle` and `upgraded` twice more each
  (`middle_repeat2`, `middle_repeat3`, `upgraded_repeat2`, `upgraded_repeat3`) to measure
  how much a run varies.
- **With thinking.** The card's temperature 1.0 and top_p 1.0, with a seed per question as
  for Qwen, at the effort level `REASONING_EFFORT` names. Each condition keeps its input
  budget, and the allowance comes on top in the 1M window; AA-LCR's full-context run keeps
  its thinking-off budget, 258,048. A request may take as long as writing the whole
  allowance at 50 tokens a second: 7,864 s at 393,216 (step 2 checks the rate).
- **Effort levels.** `REASONING_EFFORT` takes 0731's names, low or high. vLLM 0.26.0
  predates 0731 and names the levels as the preview did, so the runners send it `low` for
  low, which writes no instruction, and `max` for high, which writes the 79-token
  instruction that 0731's encoding gives high ("Reasoning Effort: Absolute maximum with no
  shortcuts permitted..."). The smoke test's request for `high` therefore ran at low. The
  check in step 3 shows which instruction the server wrote.
- **What each run records.** As for Qwen: `reasoning.jsonl`, and `reasoning_tokens` and
  `max_tokens` in `execution.jsonl`. The manifests record `reasoning_effort`, and
  `execution_manifest.json` records the request fields under `thinking_request`. The
  serving record names the H200 GPUs and vLLM's arguments.

## Before you start

Pull the code only after the Qwen runs, the no-context runs included, have ended: each run
reads the code as it starts. `adarsh-rlms/.env` needs `OPENROUTER_API_KEY` for the Luna
regrade, as in [SETUP.md](SETUP.md). In each new login shell, before the launcher, load
the toolchain; the launcher refuses to submit without it:

```bash
module load gcc/13.1.0 cuda13.0/toolkit/13.0.2
```

## 1. MRCR data (done 2026-11-29)

One CPU job downloads the four released files (2.6 GB) into the new dataset's `raw/`
folder, which git ignores, and counts every question with DeepSeek's tokenizer, in about
half an hour:

```bash
CLIENT_CMD=".venv/bin/python -m mrcr_v2.prepare_dataset --needles 4 \
  --download-bands 65536:131072,131072:262144,262144:524288,524288:1048576 \
  --min-source-tokens 100000 --max-source-tokens 1200000 \
  --executor-model deepseek-ai/DeepSeek-V4-Flash-0731 \
  --data-dir benchmark_data/mrcr_v2_4needle_100k_1200k_deepseek_v4" \
  bash adarsh-rlms/jarvis/run.sh submit client
```

If the job fails, delete `benchmark_data/mrcr_v2_4needle_100k_1200k_deepseek_v4` and submit
it again. Then check that it holds Qwen's questions, from the same released files:

```bash
cd adarsh-rlms && .venv/bin/python - <<'EOF'
import json
qwen, deepseek = (json.load(open(f"benchmark_data/{name}/dataset_manifest.json"))
                  for name in ("mrcr_v2_4needle_100k_1200k", "mrcr_v2_4needle_100k_1200k_deepseek_v4"))
print("same questions in the same order:", qwen["selected_example_ids"] == deepseek["selected_example_ids"])
print("same released files:", [s["sha256"] for s in qwen["sources"]] == [s["sha256"] for s in deepseek["sources"]])
EOF
cd ..
```

Both should print `True`; the runs then take the same 30 questions per conversation as
Qwen's. Commit the dataset with the results.

Results, 2026-11-29, on the dataset as pushed in `9dc5fde`:

- Both checks printed `True`. The 953 questions match Qwen's in every field but the token
  count, and the four transcripts match Qwen's byte for byte, so the runs' 30 questions
  per conversation and the pilots' 3 are Qwen's 120 and 12.
- DeepSeek counts 1.9 to 2.3% fewer tokens: 129,983 to 1,044,561 per question, against
  Qwen's 133,073 to 1,064,321, all within the prepared bounds. The shortest prompt still
  exceeds MRCR's largest planned budget, 126,976, so every planned condition truncates or
  packs every prompt, as for Qwen.
- The manifest's chat-template hash is that of the template in `execution.tokens`. The
  runs check it and the tokenizer's hashes before they start.

## 2. Pilots, one per effort level

The pilot of [extension_todo.md](../extension_todo.md#experiments-proposal), at the card's
384K allowance (393,216 tokens), once at each level: `full`, `middle` and `upgraded` on 20
AA-LCR questions, `middle_128k` and `upgraded_128k` on 12 MRCR questions and `middle` and
`upgraded` on 20 LongBench-v2 questions, the questions of Qwen's pilot:

```bash
for EFFORT in low high; do
  THINKING=1 REASONING_EFFORT=$EFFORT THINKING_ALLOWANCE=393216 MAX_ROWS=20 MRCR_ROWS_PER_SOURCE=3 \
  AA_LCR_ONLY=full,middle,upgraded MRCR_ONLY=middle_128k,upgraded_128k LONGBENCH_ONLY=middle,upgraded \
    bash adarsh-rlms/jarvis/deepseek_runs.sh 20261129_dsv4_${EFFORT}_pilot aa_lcr,mrcr,longbench
done
```

Both executors ask for g213, so the high pilot starts when the low pilot's job ends and
stops its executor; its suite job waits for it. To run the two at once, add
`EXECUTOR_NODE=<another gpu-h200 node> EXECUTOR_MIN_LOCAL_FREE_GB=200` to the second: its
first start downloads the 167 GB of weights to that node. Follow a job as in
[THINKING.md](THINKING.md), section 2.

Two checks while the pilots run:

**The answer constraint without thinking**, once, after the suite job's log shows
`[DEEPSEEK] Executor ready at`. LongBench-v2 limits every answer to one letter. The pilots
check that with thinking (their results tables should show no invalid answers), but the
runs without thinking reach LongBench-v2 only after AA-LCR and MRCR. This should print
`"content": "B"`; `<job id>` is the executor's, from the launcher's `Executor job <id> on
g213`. The server answers one request at a time, so this may wait behind a long answer.

```bash
URL=$(cat "$PROJECT_LOG_DIR/executor-<job id>.url")
curl -s "$URL/chat/completions" -H 'Content-Type: application/json' -d '{"model":"deepseek-ai/DeepSeek-V4-Flash-0731","messages":[{"role":"user","content":"Which is a fruit? A. car B. apple C. rock D. chair"}],"max_tokens":8,"temperature":0,"chat_template_kwargs":{"enable_thinking":false},"structured_outputs":{"choice":["A","B","C","D"]}}' | python3 -m json.tool
```

**The decode rate**, a few hours into each pilot. A request that runs past its timeout is
retried up to 5 times with no log line, about 11 hours at 393,216, and the smoke test
measured decoding only on a short prompt (about 110 tokens a second). This prints the rate
of every answer over 20,000 tokens, prefill included, so it slightly understates
decoding. Well above 50 is fine; near or below it, cancel the pilots' jobs and lengthen
the timeout, which the suites set to the allowance over 50 (`linux/run_*_suite.sh`).

```bash
adarsh-rlms/.venv/bin/python - <<'EOF'
import glob, json
for path in sorted(glob.glob("adarsh-rlms/benchmark_artifacts/*/suites/20261129_dsv4_*_pilot/*/*/execution.jsonl")):
    for row in map(json.loads, open(path)):
        if row["output_tokens"] > 20000:
            print(path.split("/")[-2], row["case_id"], f"{row['output_tokens']:,} tokens at",
                  round(row["output_tokens"] / row["generation_ms"] * 1000), "tokens/s")
EOF
```

## 3. Choosing the level and the allowance

Once both pilots have ended, this prints, for each run, the reasoning length, the time per
question, the answers past Qwen's 81,920-token allowance and at the cap, and whether the
server's prompt held the expected effort instruction: no more tokens than counted at low,
79 more at high:

```bash
adarsh-rlms/.venv/bin/python - <<'EOF'
import glob, json, os, statistics
for effort, instruction in (("low", 0), ("high", 79)):
    suite = f"20261129_dsv4_{effort}_pilot"
    for path in sorted(glob.glob(f"adarsh-rlms/benchmark_artifacts/*/suites/{suite}/*/*/execution.jsonl")):
        rows = [json.loads(line) for line in open(path)]
        reasoning = [row["reasoning_tokens"] for row in rows]
        benchmark, run = path.split("benchmark_artifacts/")[1].split("/")[0], os.path.basename(os.path.dirname(path))
        print(f"{effort} {benchmark} {run.removeprefix(suite + '_')}: {len(rows)} answers,",
              f"reasoning mean {statistics.mean(reasoning):,.0f}, median {statistics.median(reasoning):,.0f},",
              f"max {max(reasoning):,} tokens; {statistics.mean(row['generation_ms'] for row in rows) / 1000:.0f} s",
              f"per question; past 81,920: {sum(row['output_tokens'] > 81920 for row in rows)},",
              f"at the cap: {sum(row['finish_reason'] == 'length' for row in rows)};",
              f"effort instruction as expected: {sum(row['input_tokens'] - row['final_rendered_input_tokens'] == instruction for row in rows)} of {len(rows)}")
EOF
```

- **Effort instruction** must match on every answer. Any other count means vLLM rendered
  another level than the one named; find out why before the runs.
- **Accuracy** of each pilot is in its suites' results tables
  (`benchmark_artifacts/<benchmark>/suites/20261129_dsv4_<level>_pilot/results.md`).
- **Hours.** The thinking runs ask 4,569 questions: AA-LCR 15 runs of 100, MRCR 9 of 120
  and LongBench-v2 9 of 221. At a level's mean seconds per question they take about that
  times 4,569 / 3,600 hours, plus about 3 hours of embedding and packing; the runs without
  thinking take less than a day. Both must fit before 5 December, on g213 or on more than
  one node.
- **Allowance.** DeepSeek takes Qwen's 81,920 if almost no answer at the chosen level goes
  past it, so both models share one cap; otherwise it keeps 393,216
  ([Thinking budget](../extension_todo.md#thinking-budget-decided-2026-11-25)).

Record the level, the allowance and the pilot's numbers in
[extension_todo.md](../extension_todo.md) before the runs.

## 4. Full runs

One command per configuration, each with its own suite ID. First check that no pilot
setting is left in the shell; this should print nothing:

```bash
env | grep -E '^(MAX_ROWS|MRCR_ROWS_PER_SOURCE|AA_LCR_ONLY|MRCR_ONLY|LONGBENCH_ONLY|THINKING|THINKING_ALLOWANCE|REASONING_EFFORT)='
```

Then, with the level and allowance chosen in step 3:

```bash
bash adarsh-rlms/jarvis/deepseek_runs.sh 20261130_dsv4 aa_lcr,mrcr,longbench
THINKING=1 REASONING_EFFORT=<level> THINKING_ALLOWANCE=<allowance> \
  bash adarsh-rlms/jarvis/deepseek_runs.sh 20261130_dsv4_think aa_lcr,mrcr,longbench
```

- Each suite runs its planned conditions with the headline runs first. AA-LCR is graded
  by the executor after each run and by Luna at the end of the suite; the job then writes
  the results tables and intervals.
- On g213 alone the second configuration starts when the first one's job ends. To run
  them at once, give one of them another node, as in step 2.
- Jobs end after 24 hours. Resubmit as in [THINKING.md](THINKING.md), section 2, with the
  command the job log prints after `Resume or repeat with:`; it loads the toolchain
  first. Finished runs and grades are skipped, and folders moved aside as
  `<folder>.incomplete-<time>` are deleted as described there, with the suite IDs above.
- Do not `git pull` while a suite job is running: each run reads the code as it starts.

## 5. After the runs

This prints, for each thinking run, the reasoning length and the answers past 81,920 tokens
or at the cap, and checks each question's prompt against the run without thinking: the
same length and the same evidence, and the server's prompt longer only by the effort
instruction. Set `INSTRUCTION` to 0 at low and 79 at high:

```bash
adarsh-rlms/.venv/bin/python - <<'EOF'
import glob, json, os, re
THINK, OFF, INSTRUCTION = "20261130_dsv4_think", "20261130_dsv4", 79

def load(run):
    path = os.path.join(run, "execution.jsonl")
    return {row["case_id"]: row for row in map(json.loads, open(path))} if os.path.exists(path) else {}

for run in sorted(os.path.dirname(path) for path in glob.glob(f"adarsh-rlms/benchmark_artifacts/*/suites/{THINK}/*/*/execution.jsonl")):
    rows, off = load(run), load(run.replace(THINK, OFF))
    print(run.split("benchmark_artifacts/")[1].replace(f"/suites/{THINK}", ""), f"{len(rows)} answers,",
          f"mean reasoning {sum(row['reasoning_tokens'] for row in rows.values()) / len(rows):,.0f} tokens,",
          f"past 81,920: {sum(row['output_tokens'] > 81920 for row in rows.values())},",
          f"at the cap: {sum(row['finish_reason'] == 'length' for row in rows.values())},",
          f"instruction as expected: {sum(row['input_tokens'] - row['final_rendered_input_tokens'] == INSTRUCTION for row in rows.values())}")
    if off:
        same = sum(case in off and row["final_rendered_input_tokens"] == off[case]["final_rendered_input_tokens"]
                   and row["selected_evidence_ranges"] == off[case]["selected_evidence_ranges"]
                   for case, row in rows.items())
        print(f"  prompts as without thinking: {same} of {len(rows)}")
EOF
```

- **Prompts** should match on every question, as for Qwen: `100 of 100` on AA-LCR, `120 of
  120` on MRCR and `221 of 221` on LongBench-v2, and each repeat against its own run
  without thinking. Any other count means thinking changed the prompts.
- **Instruction as expected** should equal the number of answers.
- **Past 81,920 and at the cap** give the allowance hits by policy for the paper.
