# DeepSeek runs (DeepSeek-V4-Flash-0731)

DeepSeek-V4-Flash-0731 on the gpu-h200 nodes, with thinking and without, on the conditions
planned for every new model in [extension_experiments.csv](../extension_experiments.csv).
The plan and its decisions are in [extension_todo.md](../extension_todo.md). Each command
submits an executor and a suite job, as for [Qwen with thinking](THINKING.md).

## What changes for DeepSeek

- **The executor.** vLLM 0.26.0 from `$HOME/.venvs/adarsh-vllm-v4`, with the settings of
  the smoke test: tensor parallel 4 with expert parallel, an FP8 KV cache, the whole
  1,048,576-token window and one request at a time, on g213, where the weights are
  cached, and for the full runs also on g211 (step 4). It compiles its kernels as it
  starts, about 12 minutes, which needs the CUDA 13.0 toolkit and gcc 13 in the shell
  that submits it.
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

Results: the low pilot ran on 2026-11-29 (executor 1305037 on g213, suite job 1305038) and
the high pilot from then to early 30 November (1305039 and 1305040), pushed in `35345e3`
and `a861bb8`.

- **Answer constraint**, during the low pilot: `"content": "B"`, finish `stop`, 2 completion
  tokens and no reasoning. LongBench-v2's requests without thinking send the same two fields
  (`long_bench_v2/qwen_prompt.py`), so those runs answer with one letter.
- **Decode rate**, after both: 115–116 tokens a second on the low pilot's 2 answers over
  20,000 tokens and 111–117 on the high pilot's 15, the longest 38,795 tokens. No request
  was retried in either pilot.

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
- **Level**, by the [plan's rules](../extension_plan_20261129.md#deepseeks-effort-level-and-allowance):
  high if its thinking runs and the runs without thinking fit before 5 December, otherwise
  low. Accuracy does not choose it.
- **Allowance.** DeepSeek takes Qwen's 81,920, so both models share one cap, if at most one
  of the 124 answers at the chosen level finishes past it (past 81,920 but not at the cap);
  otherwise it keeps 393,216
  ([Thinking budget](../extension_todo.md#thinking-budget-decided-2026-11-25)).

Record the level, the allowance and the pilot's numbers in
[extension_todo.md](../extension_todo.md) before the runs.

Results, 2026-11-30. Reasoning tokens per answer, and generation seconds per question:

| Run | Low: reasoning mean (median, max) | Low: s | High: reasoning mean (median, max) | High: s |
|---|---|---|---|---|
| AA-LCR `full` | 2,244 (1,626, 7,094) | 26 | 3,284 (1,490, 19,928) | 31 |
| AA-LCR `middle` | 4,001 (2,386, 11,381) | 37 | 6,714 (3,214, 34,188) | 59 |
| AA-LCR `upgraded` | 1,875 (1,514, 6,083) | 22 | 3,424 (1,346, 23,010) | 33 |
| MRCR `middle_128k` | 4,754 (1,160, 29,145) | 47 | 7,801 (4,362, 28,304) | 74 |
| MRCR `upgraded_128k` | 1,072 (314, 4,708) | 19 | 5,336 (2,034, 21,435) | 56 |
| LongBench-v2 `middle` | 1,459 (564, 9,555) | 16 | 8,100 (2,536, 38,792) | 73 |
| LongBench-v2 `upgraded` | 2,583 (416, 27,664) | 25 | 8,527 (1,290, 38,068) | 76 |

- **Effort instruction**: as expected on all 124 answers at each level.
- **Allowance**: 81,920 at either level. No answer went past it or reached the cap; the
  longest wrote 38,795 tokens, at high.
- **Hours**, from each benchmark's mean weighted by its questions: about 36 at low (33 of
  generation, 3 of embedding and packing) and 81 at high (78 and 3). The runs without
  thinking need about 5 hours of generation at the pilots' prefill times, about half a day
  with embedding, packing and grading. The estimate leaves out two costs. A job that ends
  at 24 hours restarts its unfinished run from the first question. And loops: Qwen's pilot
  showed none, yet 74 answers of its runs looped to the cap, which took its generation
  from the projected 36.7 hours to 41.5. At 81,920, each such answer costs DeepSeek about
  12 minutes, and Qwen's rate of loops would add about 15 hours.
- **Level: high** (decided 2026-11-30), on two nodes. The partition's QOS
  (`queue_gpu_h200`) caps neither GPUs nor jobs per user, but every gpu-h200 node was in
  use that morning: Slurm's estimate for a whole node was 22:00 that day on g211 and about
  09:20 the next day on g212 and g213. High then needs about 4.2 days on one node, more
  than remained before 5 December, and 2.3 to 2.6 days on two (step 4), ending about 3
  December. Low would take about 50 node-hours on one node, against about 95 for high,
  and end about the same day.
- **Accuracy**, which does not choose the level: AA-LCR (Luna) `full`, `middle` and
  `upgraded` 18, 13 and 18 of 20 at low, 17, 12 and 17 at high; MRCR exact match on
  `middle_128k` and `upgraded_128k` 2 and 2 of 12 at low, 2 and 5 at high; LongBench-v2
  `middle` and `upgraded` 9 and 9 of 20 at low, 10 and 9 at high.
- **MRCR's misses.** Where the recipe's prompt held the target turn, the answer copied it
  exactly in 2 of 11 questions at low and 5 of 11 at high (Qwen's pilot with thinking: 8 of
  11). The misses mostly copy another of the four needle turns. Five answers, 1 at low and
  4 at high, are wrong only by typography: DeepSeek straightens curly quotes and drops
  spaces at line ends when it copies a turn, and in all five its reasoning had already
  written the turn out. They score 0.96 to 1.00 on MRCR's own measure, and exact match
  counts them wrong. None of Qwen's 5,520 MRCR answers, with thinking or without, differs
  from its target only in that way.
- **LongBench-v2's empty answer** at low (`6725d977bb02`, in both runs, 1 token) did not
  recur at high, which answered B and A after 31,537 and 38,795 tokens. No answer at high
  was empty or invalid.

## 4. Full runs

On two nodes, at the level and allowance chosen in step 3, in jobs that each finish well
within the 24-hour limit and are queued together, so that each node goes from one job to
the next without a resubmission. A job cut off at 24 hours restarts its unfinished run
from the first question, and the node may go to another user while it waits. g213 runs
AA-LCR and MRCR with thinking; g211 runs LongBench-v2 with thinking, then every run
without thinking. Each benchmark's runs within a configuration thus share a node, as the
[plan](../extension_plan_20261129.md#procedure) requires.

| Node | Jobs | Hours | With loops at Qwen's rate |
|---|---|---|---|
| g213 | AA-LCR with thinking in two jobs, then MRCR with thinking in two; 8 to 11 hours each | about 39 | about 48 |
| g211 | LongBench-v2 with thinking in three jobs, then the runs without thinking in one; 11 to 15 hours each, after the first start's download | about 55 | about 62 |

First check that no pilot setting is left in the shell; this should print nothing:

```bash
env | grep -E '^(MAX_ROWS|MRCR_ROWS_PER_SOURCE|AA_LCR_ONLY|MRCR_ONLY|LONGBENCH_ONLY|THINKING|THINKING_ALLOWANCE|REASONING_EFFORT)='
```

Then submit g213's four jobs and g211's first; each waits for its node:

```bash
L="bash adarsh-rlms/jarvis/deepseek_runs.sh"
T="THINKING=1 REASONING_EFFORT=high THINKING_ALLOWANCE=81920"
env $T AA_LCR_ONLY=full,middle,upgraded,position,middle_32k,upgraded_32k,middle_80k,upgraded_80k $L 20261130_dsv4_think aa_lcr
env $T AA_LCR_ONLY=position_recipe,bm25_recipe,no_context,middle_repeat2,middle_repeat3,upgraded_repeat2,upgraded_repeat3 $L 20261130_dsv4_think aa_lcr
env $T MRCR_ONLY=middle_128k,upgraded_128k,oracle_128k,bm25_recipe_128k $L 20261130_dsv4_think mrcr
env $T MRCR_ONLY=middle_64k,upgraded_64k,oracle_64k,middle_32k,upgraded_32k $L 20261130_dsv4_think mrcr
env EXECUTOR_NODE=g211 EXECUTOR_MIN_LOCAL_FREE_GB=200 $T LONGBENCH_ONLY=full,middle,upgraded $L 20261130_dsv4_think longbench
```

g211's first job downloads the 167 GB of weights, which then stay on the node; its 200 GB
check stops it if the node's disk is short. Once its log shows `[DEEPSEEK] Executor ready
at`, queue the rest of g211, at any time in that job's 14 hours or so. In a new shell,
load the toolchain and set `L` and `T` first.

```bash
env EXECUTOR_NODE=g211 $T LONGBENCH_ONLY=middle_128k,upgraded_128k,bm25_recipe $L 20261130_dsv4_think longbench
env EXECUTOR_NODE=g211 $T LONGBENCH_ONLY=middle_32k,upgraded_32k,no_context $L 20261130_dsv4_think longbench
env EXECUTOR_NODE=g211 $L 20261130_dsv4 aa_lcr,mrcr,longbench
```

- AA-LCR is graded by the executor after each run and by Luna at the end of each job.
  Each job then writes the results tables and intervals for the runs done so far, and a
  node's last job for all of them.
- If a job fails or reaches 24 hours, wait until both of its jobs have ended, then submit
  the command its log prints after `Resume or repeat with:`, which keeps the job's runs
  ([THINKING.md](THINKING.md), section 2). For g211's first job, leave out
  `EXECUTOR_MIN_LOCAL_FREE_GB=200` once the weights are on the node. Finished runs and
  grades are skipped, and folders moved aside as `<folder>.incomplete-<time>` are deleted
  as described there, with the suite IDs above.
- If the queued jobs do not work out, fall back to one job per node and configuration,
  resubmitted the same way after each 24 hours: `env $T $L 20261130_dsv4_think aa_lcr,mrcr`
  on g213, and on g211 `env EXECUTOR_NODE=g211 $T $L 20261130_dsv4_think longbench`, then
  `env EXECUTOR_NODE=g211 $L 20261130_dsv4 aa_lcr,mrcr,longbench`.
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
