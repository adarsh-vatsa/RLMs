# Thinking runs (Qwen3.6)

Qwen3.6-35B-A3B with thinking on, on the conditions planned for every new model in
[extension_experiments.csv](../extension_experiments.csv), and the no-context baseline for
every model. The plan and its decisions are in [extension_todo.md](../extension_todo.md).
One command per node submits the executor and a suite job, as the
[rerun](RERUN.md) and [parity](PARITY.md) commands did.

## What changes with thinking

- **The same prompts.** Each condition keeps the input budget of its thinking-off run in
  suite `20261029`, so the prompts are the same and thinking on and off are compared on
  identical inputs. Every run is served the whole 262,144-token window, with an output
  allowance of 81,920 tokens for the reasoning and the answer, set by `THINKING_ALLOWANCE`
  and chosen from the pilot
  ([Thinking budget](../extension_todo.md#thinking-budget-decided-2026-11-25)).
  - MRCR runs at 32K, 64K and 128K only: 262K would leave 4,096 tokens to think and
    answer.
  - AA-LCR's full-context run uses an input budget of 262,144 minus the allowance. Its
    longest prompt is 122K, so every prompt is still sent whole.
  - On LongBench-v2, the longest full prompts leave less than the allowance: 46 of the
    221, 13 of them less than 32,768. Those requests' output is capped at what the window
    leaves, and `max_tokens` in `execution.jsonl` records each request's limit.
- **Decoding.** Qwen's thinking settings for precise tasks: temperature 0.6, top_p 0.95,
  top_k 20, min_p 0 and presence penalty 0. Each question's seed comes from its ID, so every
  policy draws the same seed for a question. The repeats `middle_repeat2/3` and
  `upgraded_repeat2/3` use `--sampling-seed 2` and `3` to measure how much a sampled
  run varies.
- **One request at a time, on g101 or g102.** A greedy rerun repeats its answers on the
  same vLLM version and batch size, on g101 and g102 alike; the checks after the runs show
  whether seeded sampling does too. The executor is the one in [EXECUTOR.md](EXECUTOR.md);
  thinking is set per request.
- **What each run adds.** `reasoning.jsonl` holds the reasoning text of each answer, and
  `execution.jsonl` adds `reasoning_tokens` and `max_tokens`. The results tables label
  each run with the window its input budget belongs to and add a reasoning-tokens
  column (and, on LongBench-v2, output limit hits).
- **No context.** `no_context` sends the prompt with no source text: the instructions
  and the question, with the four options on LongBench-v2. AA-LCR's document block is
  empty, and LongBench-v2 shows the omission marker where its text was, as a prompt
  that keeps nothing would. It measures what the model answers from what it already
  knows.

## Before you start

Pull the code (`git -C adarsh-rlms pull`); nothing new needs installing.
`adarsh-rlms/.env` needs `OPENROUTER_API_KEY` for the Luna regrade, as in
[SETUP.md](SETUP.md).

## 1. Pilot (done 2026-11-26)

Suite `20261128_think_pilot` ran `full`, `middle` and `upgraded` on 20 AA-LCR questions,
`middle_128k` and `upgraded_128k` on 12 MRCR questions and `middle` and `upgraded` on 20
LongBench-v2 questions, on g101, in 1h12m once the executor was up:

```bash
EXECUTOR_NODE=g101 THINKING_ALLOWANCE=81920 MAX_ROWS=20 MRCR_ROWS_PER_SOURCE=3 \
AA_LCR_ONLY=full,middle,upgraded MRCR_ONLY=middle_128k,upgraded_128k LONGBENCH_ONLY=middle,upgraded \
  bash adarsh-rlms/jarvis/thinking_runs.sh 20261128_think_pilot aa_lcr,mrcr,longbench
```

- Mean reasoning ran from 2,337 to 5,499 tokens per question (medians 1,432 to 3,125),
  and generation took 20–40 s per question. No answer reached the 81,920-token cap and no
  request was retried. LongBench-v2 had no invalid answers, so the A–D constraint applies
  after the reasoning.
- LongBench-v2's reasoning has a long tail: 5 of its 40 answers took 9,000 to 35,590
  tokens, much of it re-checking an answer the model had already chosen; each still ended
  with an answer.
- The allowance stays at 81,920. One answer went past 32,768 (35,590 tokens, on
  LongBench-v2 `upgraded`), which the smaller cap would have cut off and scored zero; the
  larger cap costs time only on the answers that need it. That answer was wrong, so it
  scored zero either way (section 3).
- Every question's prompt matched its thinking-off run in suite `20261029`, in length and
  evidence.
- The full runs ask every pilot question again, with the same seed and the same allowance,
  so they also show whether a seeded run repeats itself (section 3).

## 2. Full runs (done 2026-11-29)

Two commands, one per node, with the same suite ID; submit both at once. Each benchmark's
thinking runs stay on one node, so the comparisons between them share a node; those with
thinking off cross nodes on AA-LCR and on part of MRCR (section 3). At the pilot's time
per question and the conditions' prompt lengths, LongBench-v2 was expected to take about
17 hours on g101, and AA-LCR (about 9) and MRCR (about 10) about 20 on g102 with grading.
Both took longer. g101 reached its 24-hour limit with eight of LongBench-v2's nine
conditions done and was resumed for the last one. On g102, AA-LCR and its grading filled
about the first 10½ hours of the job, and MRCR's first seven runs took 13½ (`oracle_64k`
alone took 1h07m). The job reached its 24-hour limit 1h22m into `middle_32k` and was
resumed to run MRCR's last two conditions.

First check that no pilot setting is left in the shell. This should print nothing; a
leftover `MAX_ROWS` would make 20-question runs, which the suite would then skip as
finished:

```bash
env | grep -E '^(MAX_ROWS|MRCR_ROWS_PER_SOURCE|AA_LCR_ONLY|MRCR_ONLY|LONGBENCH_ONLY)='
```

Then:

```bash
EXECUTOR_NODE=g101 THINKING_ALLOWANCE=81920 \
  bash adarsh-rlms/jarvis/thinking_runs.sh 20261130_think longbench
EXECUTOR_NODE=g102 THINKING_ALLOWANCE=81920 \
  bash adarsh-rlms/jarvis/thinking_runs.sh 20261130_think aa_lcr,mrcr
```

- Each suite runs its planned conditions with the headline runs first (P1, then P2, then
  P3 in the CSV). AA-LCR is graded by the executor after each run and by Luna at the end
  of the suite. The job then writes the results tables and intervals.
- Both jobs end after 24 hours. If one ends before its suites finish, or a run fails,
  check with `squeue -u "$USER"` that both of that node's jobs have ended, then submit
  the same command again; the job log prints it after `Resume or repeat with:`. Finished
  runs and grades are skipped. A run counts as finished only once every question has an
  answer, since each run stops at its first failed request, so the run that was cut off
  starts again from its first question. When only a few runs are left, put
  `THINKING_TIME=12:00:00` (or less) in front of the command: Slurm can start shorter
  jobs sooner.
- Do not `git pull` while a suite job is running: each run reads the code as it starts.
  A pull while both jobs are pending is safe.
- A resumed job moves the folder of each unfinished run or grade aside, to
  `<folder>.incomplete-<time>`. Do not commit those folders. MRCR's also reach its results
  table and stop its intervals, so a resumed job that retried an MRCR run ends with
  `Failed: MRCR intervals`. Once the job has ended, list and delete them, and if one was
  under `mrcr_v2`, rebuild MRCR's two tables:

  ```bash
  cd adarsh-rlms
  find benchmark_artifacts/*/suites/20261130_think -name '*.incomplete-*' -prune -print
  find benchmark_artifacts/*/suites/20261130_think -name '*.incomplete-*' -prune -exec rm -rf {} +
  .venv/bin/python -m mrcr_v2.results_table benchmark_artifacts/mrcr_v2/suites/20261130_think
  .venv/bin/python -m mrcr_v2.intervals benchmark_artifacts/mrcr_v2/suites/20261130_think
  ```
- Follow a job with `squeue -u "$USER"` and
  `tail -f "$PROJECT_LOG_DIR/rlms-client-gpu-<job id>.out"`; each run's own log is in
  the suite folder's `logs/`.
- To run only some conditions, set `AA_LCR_ONLY`, `MRCR_ONLY` or `LONGBENCH_ONLY` to
  condition names, in the order to run them.

## 3. After the runs

One script on the login node reads every finished run of the suite. For each run it
prints the mean reasoning length and how many answers went past 32,768 tokens or reached
the cap. It then checks each question's prompt against the thinking-off run in suite
`20261029`, with the same length and the same evidence, and for the pilot's questions,
whether the answer and the reasoning came out as in the pilot:

```bash
adarsh-rlms/.venv/bin/python - <<'EOF'
import glob, json, os, re
NEW, OLD, PILOT = "20261130_think", "20261029", "20261128_think_pilot"

def load(run, name="execution.jsonl"):
    path = os.path.join(run, name)
    return {row["case_id"]: row for row in map(json.loads, open(path))} if os.path.exists(path) else {}

for run in sorted(os.path.dirname(path) for path in glob.glob(f"adarsh-rlms/benchmark_artifacts/*/suites/{NEW}/*/*/execution.jsonl")):
    rows = load(run)
    print(run.split("benchmark_artifacts/")[1].replace(f"/suites/{NEW}", ""), f"{len(rows)} answers,",
          f"mean reasoning {sum(row.get('reasoning_tokens', 0) for row in rows.values()) / len(rows):,.0f} tokens,",
          f"past 32,768: {sum(row['output_tokens'] > 32768 for row in rows.values())},",
          f"at the cap: {sum(row['finish_reason'] == 'length' for row in rows.values())}")
    off = load(re.sub(r"_repeat\d$", "", run.replace(NEW, OLD)))
    if off:
        same = sum(case in off and row["final_rendered_input_tokens"] == off[case]["final_rendered_input_tokens"]
                   and row["selected_evidence_ranges"] == off[case]["selected_evidence_ranges"]
                   for case, row in rows.items())
        print(f"  prompts as in {OLD}: {same} of {len(rows)}")
    pilot = load(run.replace(NEW, PILOT))
    if pilot:
        before, now = load(run.replace(NEW, PILOT), "reasoning.jsonl"), load(run, "reasoning.jsonl")
        answers = sum(row["prediction"] == rows[case]["prediction"] for case, row in pilot.items())
        reasoning = sum(row["reasoning"] == now.get(case, {}).get("reasoning") for case, row in before.items())
        print(f"  pilot questions asked again: {answers} of {len(pilot)} answers and {reasoning} of {len(before)} reasoning texts identical")
EOF
```

- **Prompts** should match on every question: `100 of 100` on AA-LCR, `120 of 120` on
  MRCR and `221 of 221` on LongBench-v2. Any other count means thinking changed the
  prompts, so thinking on and off were not compared on identical inputs; find out why
  before reporting the runs. A run whose thinking-off counterpart does not exist yet, such
  as `no_context` before section 4, gets no prompts line.
- **Pilot questions** should repeat in full: 20 of 20 on AA-LCR and LongBench-v2, 12 of
  12 on MRCR. LongBench-v2 ran on g101 as the pilot did, so it tests a seeded rerun on
  the same node; AA-LCR and MRCR ran on g102, so they also test a rerun on another node.
  Identical reasoning is the stronger test, since the same short answer can follow
  different reasoning. If the reruns differ, report the runs as single samples without a
  reproducibility claim; the comparisons between thinking runs do not depend on it, since
  each benchmark's ran on one node.
- **Thinking on against off** shares a node on LongBench-v2 (g101) and MRCR's `middle`
  runs (g102). It crosses from g101 to g102 on the rest: all of AA-LCR, and MRCR's
  `oracle`, `upgraded` and `bm25_recipe` runs. On MRCR the two nodes gave the same greedy
  answers byte for byte, on all 120 questions; AA-LCR has never run on g102, so its pilot
  questions decide. If they repeat, the nodes compute alike on AA-LCR too. If not, treat
  AA-LCR's differences between thinking on and off of about 5 points or less as noise, as
  between g202 and g101.
- **Past 32,768 and at the cap** give the allowance hits by policy for the paper.

Results, 2026-11-29, on the suite as pushed in `8e8b37a`; accuracy with thinking against
without is in [extension_todo.md](../extension_todo.md#qwen-with-thinking-results-2026-11-29).

- Every run answered all its questions, with no retried requests or API errors; both
  graders graded every answer of the 15 AA-LCR runs, and no `.incomplete-*` folder was
  left.
- **Prompts** matched on every question of the 31 runs that have a thinking-off
  counterpart; the two `no_context` runs get theirs in section 4. The server's prompts
  were 2 tokens shorter than the counts on all 4,569 questions: the counts are made with
  thinking off, whose prompt ends with an empty think block, and thinking on opens one.
- **Pilot questions** repeated in full, answers and reasoning texts, in all seven pilot
  runs: 20 of 20 on AA-LCR and LongBench-v2 and 12 of 12 on MRCR. A seeded rerun repeats
  on one node (LongBench-v2, g101) and from g101 to g102 (AA-LCR and MRCR), so the two
  nodes compute alike on AA-LCR too, and its differences between thinking on and off need
  no allowance for node noise. A sampled run still varies with its seed: AA-LCR's repeats
  spread by up to 6 points.
- **Reasoning**, median per run: 2,161 to 2,868 tokens on AA-LCR (481 without context),
  1,508 to 2,010 on LongBench-v2 and 3,024 to 4,639 on MRCR. A cut-off answer counts its
  whole allowance as reasoning, so the means run higher, up to 10,420 on MRCR
  `middle_64k` (4,622 without its 9 cut-off answers). Give medians, or means without the
  cut-off answers.
- **Allowance hits**: 74 of the 4,569 answers reached the cap: 4 on AA-LCR, all under
  middle truncation; 22 on MRCR, 20 of them under middle truncation; and 48 on
  LongBench-v2, 4 to 8 in every run. All but one stopped at 81,920, and one LongBench-v2
  `full` answer at the 60,900 tokens its window left. 70 were repeating a phrase or
  passage, of 3 to 2,838 characters, when cut off. The other four, all on LongBench-v2,
  were two lists that never closed (words; one identifier after another from a table)
  and two that kept circling the same few hypotheses. Only one answer went past 32,768
  and finished, the pilot's 35,590-token LongBench-v2 `upgraded` answer again, wrong in
  both runs, so 32,768 would have given every run the same scores. The cut-off requests
  took 12.1 of the 41.5 hours of generation, and 60% of their tokens came after 32,768.
- A cut-off answer is empty. Luna grades it incorrect, MRCR scores it 0, and on
  LongBench-v2 each run's invalid answers are exactly its cut-off ones, so the A–D
  constraint applies after the reasoning.

## 4. No-context runs without thinking (done 2026-11-29)

Qwen3.6 with thinking off needs only the two no-context runs, added to suite `20261029`.
Run them on g101, where every other thinking-off run of both benchmarks ran, once it is
free. Start an executor as in [EXECUTOR.md](EXECUTOR.md) with `EXECUTOR_NODE=g101`, point
the suites at it and record its setup (steps 2–4), then:

```bash
ONLY=no_context bash adarsh-rlms/jarvis/run_suite.sh aa_lcr 20261029
ONLY=no_context bash adarsh-rlms/jarvis/run_suite.sh longbench 20261029
```

When both jobs end, regrade the AA-LCR run with Luna and stop the executor:

```bash
AA_LCR_GRADER=luna ONLY=no_context bash adarsh-rlms/jarvis/run_suite.sh aa_lcr 20261029
scancel "$EXECUTOR_JOB"
```

Each takes a few minutes: without the documents, the prompts are short. Then run the
script in section 3 again to check the thinking `no_context` prompts against them.

`run_suite.sh`, unlike `thinking_runs.sh`, writes no intervals, and on AA-LCR it writes
only its own grader's results table. Rebuild the table graded by Qwen, whose agreement
with Luna needs Luna's grades, and the two suites' intervals, which the paper's tables
read:

```bash
cd adarsh-rlms
.venv/bin/python -m aa_lcr.results_table benchmark_artifacts/aa_lcr/suites/20261029
.venv/bin/python -m aa_lcr.intervals benchmark_artifacts/aa_lcr/suites/20261029
.venv/bin/python -m long_bench_v2.intervals benchmark_artifacts/longbench_v2/suites/20261029
cd ~
```

Results, 2026-11-29, on the runs as pushed in `f18913c`; accuracy with thinking against
without is in [extension_todo.md](../extension_todo.md#qwen-with-thinking-results-2026-11-29).

- Both runs answered every question in one request, 100 on AA-LCR and 221 on
  LongBench-v2, with no API errors or answers at the output limit. They ran on g101 with
  vLLM 0.19.1, under a setup recorded half an hour before, and with the settings of the
  suite's other thinking-off runs: temperature 0, and output limits of 4,096 tokens on
  AA-LCR and 8 on LongBench-v2. Both graders graded all 100 AA-LCR answers and agree on
  every one, and no `.incomplete-*` folder was left.
- **Prompts** matched on every question: section 3's script gives the thinking
  `no_context` runs `100 of 100` and `221 of 221`, and the other 31 runs still match.
  Without thinking, the server's prompts equal the counts on every question; with
  thinking they are 2 tokens shorter, as in section 3. No evidence was sent: AA-LCR's
  prompts are 55 to 172 tokens.
- **Tables**: the rebuild filled the Qwen-graded AA-LCR table's agreement with Luna for
  `no_context` (100%) and added one `no_context` row to each intervals table. No other
  row changed, and `aaai-2027/tables/tables.py` writes the same paper tables as before.
