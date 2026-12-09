# Extension to-do: a second model family and thinking

The workshop deadline moved to 10 December 2026. This extension tests whether the paper's findings hold for a second model family and with thinking enabled, the two gaps the [17 November review](paper_review_20261117.md) left in Limitations. Started 2026-11-25. The paper's own to-do is [workshop_paper_todo.md](workshop_paper_todo.md). Experiment details stay proposals until the plan (see [Status](#status)) is written and dated before the first reported run.

## Configurations

| | Thinking off | Thinking on |
|---|---|---|
| Qwen3.6-35B-A3B | done: suites `20261029` (93 conditions, and the no-context baseline on 2026-11-29) | done 2026-11-29: suite `20261130_think`, on g101 and g102 ([results](#qwen-with-thinking-results-2026-11-29)) |
| DeepSeek-V4-Flash-0731 | done 2026-12-05: suite `20261130_dsv4`, on g213 ([results](#deepseek-results-2026-12-05)) | done 2026-12-05: suite `20261130_dsv4_think`, at high effort, on g212 and g213 ([results](#deepseek-results-2026-12-05)) |

The new configurations do not rerun all 93 conditions, and the paper need not report every run; see [Experiments](#experiments-proposal).

## Status

- [x] Feasibility study, 2026-11-25 (this file).
- [x] Hopper access, checked 2026-11-25 with a short script (not in the repo) that asks Slurm, through `sbatch --test-only`, whether a whole node of each GPU partition would be accepted. Membership of `jarvis-users-h100` opens all three Hopper partitions; the Slurm account is `llm_caching`.
  - gpu-h200: 3 nodes of 4 × H200 (141 GB each), 1.5 TB RAM, 24-hour jobs. A whole node was estimated to start the same evening.
  - gpu-h100sxm: 4 nodes of 4 × H100 (80 GB each), 515 GB RAM, 72-hour jobs. A whole node was estimated for the next morning.
  - gpu-h100: 4 nodes of 2 × H100 NVL, 24-hour jobs. Too small for DeepSeek.
- [x] L40S nodes, 2026-11-25: g201 is drained (hardware reseat). g101 and g102, which gave the same greedy answers byte for byte on MRCR, are up.
- [x] Experiment matrix, 2026-11-25: [extension_experiments.csv](extension_experiments.csv), one row per condition and one column per model, X when planned or completed.
- [x] Probe jobs on the Hopper nodes, 2026-11-25. Both nodes have driver 580.82.07 (CUDA 13.0), so any recent vLLM build runs, and both reach Hugging Face.
  - g213 (gpu-h200): 4 × H200 NVL (141 GB each), 1.5 TB RAM, 254 GB free on `/local`.
  - g013 (gpu-h100sxm): 4 × H100 80GB HBM3, 515 GB RAM, 1.3 TB free on `/local`.
- [x] Per-user limits, 2026-11-25: the `normal` QOS sets none (no cap on wall time, GPUs, jobs or submissions per user), so two L40S executors, one H200 executor and three one-GPU client jobs can run at once, as the nodes allow.
- [x] Qwen with thinking: code and tests, 2026-11-25 (see [Code](#code-for-qwen-with-thinking-done-2026-11-25)); how to run the pilot and the runs: [THINKING.md](jarvis_suites/THINKING.md).
- [x] Qwen with thinking: pilot, 2026-11-26, on g101 (suite `20261128_think_pilot`); it set the allowance at 81,920 (see [Thinking budget](#thinking-budget-decided-2026-11-25)).
- [x] Qwen with thinking: the runs (suite `20261130_think`), then the two no-context runs without thinking. The runs are done: 2026-11-27 to 29, LongBench-v2 on g101 and AA-LCR and MRCR on g102, pushed in `8e8b37a`, and every check after them passed ([results](#qwen-with-thinking-results-2026-11-29)). The no-context runs ran on g101 on 2026-11-29, pushed in `f18913c`, and passed the same checks ([THINKING.md](jarvis_suites/THINKING.md), section 4).
- [x] DeepSeek: environment and smoke test on one gpu-h200 node, then pilot and runs. Cut-off for a working server: 29 November; after that, the fallback model. The vLLM environment is installed (2026-11-26), and the server works at the full 1M window (2026-11-27, see [Smoke-test commands](#smoke-test-commands)), so the fallback is not needed. The code for steps 5–9 of [DeepSeek setup](#deepseek-setup-after-the-probe) is done (2026-11-27). It found that the smoke test thought at 0731's low effort, not high, so the pilot runs at both levels (step 8). The code is pushed (`51155d7`, 2026-11-29), and MRCR's data was prepared with it on Jarvis the same day, pushed in `9dc5fde`: Qwen's questions, from the same released files ([DEEPSEEK.md](jarvis_suites/DEEPSEEK.md), step 1). The pilots ran on 2026-11-29 and 30, pushed in `35345e3` and `a861bb8`, and passed every check. Decided from them on 2026-11-30: high effort, with an allowance of 81,920 (step 3). The runs ran from 1 to 5 December on g212 and g213, pushed in `2b037ef`, `295ca4e` and `cd102d5`, and passed every check ([results](#deepseek-results-2026-12-05); [DEEPSEEK.md](jarvis_suites/DEEPSEEK.md), steps 4 and 5).
- [x] Plan: the comparisons each configuration tests, written and dated before the first reported run, as the [12 October plan](workshop_paper_plan_20261012.md) was. The Qwen thinking results were read on 2026-11-29, before it was written; the primary comparisons were named under [Experiments](#experiments-proposal) on 2026-11-25, before the runs. Drafted 2026-11-29, during DeepSeek's high-effort pilot and before its full runs: [extension_plan_20261129.md](extension_plan_20261129.md). Agreed 2026-11-30, unchanged, after both pilots had been read.
- [x] Luna grading of the new AA-LCR runs, intervals, tables and the paper text. Luna has graded every new AA-LCR run, and every new suite has its intervals (2026-12-05). `tables.py` writes the table across configurations to `table10.tex`, Holm-significant differences in bold, and the 29 conditions' scores to `table11.tex`; `figures.py` draws the recipe's lead over middle truncation in each configuration to `figure5.pdf` (2026-12-06). The paper text was drafted the same day: the abstract, Introduction, a Setup paragraph on thinking and the second model, the ten comparisons in Statistics, a Results paragraph with the figure, Limitations, the Conclusion and an appendix section with both tables. Done 2026-12-06: the authors reviewed the text in their 6 December review of the whole paper and signed it off.

## Decisions

### Thinking budget (decided 2026-11-25)

Each condition keeps the input budget it had with thinking off, and the output allowance comes on top of it instead of out of it. The allowance is separate from the input budget, not from the window: the model writes its reasoning and then its answer in the same sequence as the prompt, so the served window must hold all three, and one `max_tokens` caps the reasoning and the answer together. Each request gets the allowance or what the window leaves after its prompt, whichever is smaller, and an answer uses only the tokens it needs. The Qwen executor serves 262,144 tokens. Token counting stays at `enable_thinking=False`, so Qwen's prompts with thinking are byte for byte those of the `20261029` runs. Thinking on and off are then compared on identical inputs, and MRCR evidence recall cannot change, so any effect of thinking shows in exact match given the target. Check the identity per question from `selected_evidence_ranges` and `final_rendered_input_tokens`.

Qwen's allowance is 32,768 or 81,920 tokens, set from the pilot, which runs at 81,920. The Qwen3.6 card recommends 32,768 "for most queries" and 81,920 "for benchmarking on highly complex problems, such as those found in math and programming competitions", and its thinking-mode examples use 81,920. The pilot counts, per policy, the answers that finish between 32,768 and 81,920, which the smaller cap would cut off, and the traces that reach 81,920, probably loops that no cap saves. If the first group is more than a few percent of answers, or concentrated in one policy, the runs use 81,920; otherwise 32,768, which limits a loop to about 4 minutes. Cap hits must stay rare: reasoning cut off at the cap leaves no answer, which scores zero, and with thinking off middle-truncated prompts drew 55% longer answers than full ones, so a tight cap would likely hit middle truncation hardest. Loops are a real risk, because the card's remedy for endless repetition, the presence penalty, is 0 here (see [Decoding with thinking](#decoding-with-thinking-decided-2026-11-25)).

Decided after the pilot (2026-11-26): 81,920. No answer of the pilot's 124 reached it, and one went past 32,768 (35,590 tokens, on LongBench-v2 `upgraded`), which the smaller cap would have cut off and scored zero; it was wrong, so it scored zero either way. The larger cap costs time only on the answers that need it, and the pilot had no loops. It also gives the full runs the pilot's requests, so the pilot's questions show whether a seeded run repeats itself without a separate rerun.

After the full runs (2026-11-29): the larger cap changed no score. 74 of the 4,569 answers reached it, 70 of them repeating a passage and the other four in lists that never closed or circling the same few hypotheses. The only answer that finished past 32,768 was the pilot's again, wrong again, so 32,768 would have given every run the same scores. The cut-off requests took 12.1 of the 41.5 hours of generation, and 60% of their tokens came after 32,768. Details: [THINKING.md](jarvis_suites/THINKING.md), section 3.

- Windows: with thinking, a condition's window names its input budget. At 64K the prompts stay 61,440 tokens (65,528 on LongBench-v2), and a request can reach 61,440 plus the allowance, 143,360 at 81,920. Every windowed condition fits 81,920 in full (LongBench-v2 at 128K, the tightest, leaves 131,080), and so does AA-LCR full context (its longest prompt leaves 140,032).
- MRCR at 262K: the input budget, 258,048, leaves 4,096 tokens for the reasoning and the answer together on the 90 questions from the three conversations longer than it; the 133K conversation fits whole. Answers there ran up to 950 tokens with thinking off, which would leave about 3,100–3,700 to think. So Qwen's largest MRCR window with thinking is 128K. To keep the models comparable, 128K is MRCR's main window for every new model; the thinking-off runs at 128K exist.
- LongBench-v2 full context: prompts run up to 258,844 tokens, which leaves 3,300. The window leaves less than the allowance for 13 of the 221 questions at 32,768 (3 of them under 16,384) and for 46 at 81,920. Cap `max_tokens` per request at what the window leaves, and flag those questions. A larger allowance gives no question less room, but full context then matches the windowed runs on fewer questions.
- Cost: a trace that runs on to 81,920 instead of stopping at 32,768 takes about 5–7 more minutes, so each 1% of the 4,569 Qwen thinking questions that does so adds about 4–5 executor-hours.
- DeepSeek: the 0731 card recommends a maximum output length of 384K tokens (393,216) at the high and max effort levels, and vLLM's recipe agrees. Its pilot runs at 384K, which the 1M window fits (262,136 + 393,216 = 655,352), once at low effort and once at high, and the effort level is chosen with the allowance (decided 2026-11-27; see [DeepSeek setup](#deepseek-setup-after-the-probe), step 8). DeepSeek takes Qwen's allowance if almost no answer goes past it under any policy, so both models share one cap; otherwise it keeps the card's figure, and the paper reports cap hits per model. The paper compares policies within each model, so each model needs a fixed cap, not the same one. If reasoning that long is too slow for the runs, 0731 also has a low effort level. Decided after the pilots (2026-11-30): 81,920, at either level. None of the 248 pilot answers went past it, and the longest wrote 38,795 tokens, at high ([DEEPSEEK.md](jarvis_suites/DEEPSEEK.md), step 3). After the full runs (2026-12-05): no answer finished past 81,920, and 16 of the 4,569 reached it, none on AA-LCR, 7 on MRCR and 9 on LongBench-v2. 7 were repeating a block verbatim and 8 were still going through the input item by item; the cut-off requests took 3.2 of the 67.0 hours of generation ([DEEPSEEK.md](jarvis_suites/DEEPSEEK.md), step 5).
- Paper: the thinking-off runs took their answer reserve out of the window, 4,096 tokens on AA-LCR and MRCR and 8 on LongBench-v2, so 64K meant 61,440 tokens of prompt on AA-LCR and MRCR. The paper says so, and gives the budget a reasoning trace would take as the reason thinking is off (`aaai-2027/main.tex`). It must add that the thinking runs keep those prompts and put the allowance on top, and revise that reason.
- Rejected: a fixed total window, in which the input budget shrinks by the allowance. At 32K it leaves almost no room for the documents, and it confounds thinking with less evidence.

### Decoding with thinking (decided 2026-11-25)

Sample with a fixed seed per question, derived from its case ID and the same in every policy, one request at a time on a fixed node, so that a rerun reproduces its answers. For Qwen, the full runs check this by asking the pilot's questions again ([THINKING.md](jarvis_suites/THINKING.md), section 3). They did (2026-11-29): all 124 of the pilot's answers came back byte for byte, reasoning included, on g101 and from g101 to g102. Thinking-off runs stay greedy, so turning thinking on also changes the decoding; the paper must say so.

- Qwen: the card's thinking settings for precise tasks: temperature 0.6, top_p 0.95, top_k 20, min_p 0, presence penalty 0. The general settings' presence penalty of 1.5 would penalize MRCR's verbatim answers. The Qwen3.6 card has no explicit warning against greedy decoding (the Qwen3 cards had one), but it recommends sampling in thinking mode.
- DeepSeek (proposed): temperature 1.0 and top_p 1.0, from its card. In the smoke test no request repeated its output, with thinking and the same seed or greedy without thinking (see [Smoke-test commands](#smoke-test-commands)), so every DeepSeek run is one sample, thinking off included. The full runs bear this out: AA-LCR's repeats give the same answer on 8 to 11 of 100 questions, with thinking and without.
- The seed makes runs reproducible, not less noisy: each condition is still one sample. Effects of 20 points or more (AA-LCR, MRCR) survive that; LongBench-v2's few-point differences will not. Each condition runs once per model, at one reasoning level (Qwen's thinking is on or off; DeepSeek's level, low or high, is chosen from its pilots, which run both). Only AA-LCR's main conditions run again, twice more each, to measure the run-to-run spread (P2 below): with thinking for both models, and without it for DeepSeek.

### Second family (proposed 2026-11-25; smoke test passed 2026-11-27)

Run it locally, not through an API (decided). Proposed model: DeepSeek-V4-Flash-0731. It has 284B parameters with 13B active per token, a 1M-token window, thinking off or at low, high or max effort in one checkpoint, and the MIT licence; it is 167 GB on disk (FP4 experts, FP8 elsewhere). The second model has to come from another family, switch thinking in the same weights, read 262K tokens plus the allowance, score well above the floor on long inputs, and run on our nodes. DeepSeek meets all five and adds two things:

- Size and strength: 8 times Qwen3.6's total parameters and about 4 times its active ones. Artificial Analysis's Intelligence Index, with reasoning, is 50 against Qwen3.6's 32. With one small model, a reviewer's first question is whether the effect holds for a stronger model. Family and size change together, so the paper cannot attribute differences to family; its claims are about overflow policies.
- The 1M window leaves room for thinking at every window, and could give MRCR a full-context reference on 3 or 4 of its conversations, which the paper lacks (not planned; see [Experiments](#experiments-proposal)).

Costs: it needs vLLM 0.25 or newer, and one 8 × H100 report has 0.26.0 working and 0.27.0 failing at startup. It ships no Jinja chat template, so our token counting needs an adapter for its `encoding` module. Jobs on the shared gpu-h200 partition last at most 24 hours. It is not the newest DeepSeek: Artificial Analysis lists 0731 as superseded by V4.1-Flash, which has 763B parameters and is not documented on one H200 node.

| Partition | Per node | Fits DeepSeek-V4-Flash-0731? |
|---|---|---|
| gpu-h200 | 4 × H200, 564 GB | Yes: about 340 GB free after the weights at 0.9 memory utilization. NVIDIA documents 4 × H200. |
| gpu-h100sxm | 4 × H100, 320 GB | Probably: about 120 GB free. 4 × H100 is reported only for the DSpark checkpoint, on vLLM 0.25 with two workarounds. |
| gpu-h100 | 2 × H100 NVL, 188 GB | No |
| gpu-l40s | 4 × L40S, 192 GB | No: the weights leave about 25 GB, and nothing documents these GPUs. |

Fallback, if DeepSeek is not serving by 29 November: Nemotron 3 Super (NVIDIA; 120B, 12B active; 1M window; the same `enable_thinking` switch as Qwen and a standard chat template, so almost no code changes; FP8 on H100 or H200; a hybrid Mamba-Transformer, the architecture most unlike Qwen's).

Other candidates:

| Model | Parameters (active) | Window | Thinking switch | Runs on | Concern |
|---|---|---|---|---|---|
| Mistral Small 4 | 119B (6B) | 256K | `reasoning_effort` none or high | H100/H200; maybe FP8 on L40S | 256K window; long-context quality unknown |
| Gemma 4 26B-A4B or 31B (Google) | 26B (4B), or 31B dense | 256K | chat-template switch; with thinking off it still emits an empty thought block | L40S, or one H200 GPU | 256K window; reported bugs in vLLM's Gemma 4 reasoning parser on 0.19 |
| Nemotron 3 Nano (NVIDIA) | 30B (3B) | 1M | `enable_thinking` | L40S | Its card reports AA-LCR 35.9, against 59.0 for Qwen3-30B-A3B-Thinking: near the floor |

The 256K models have Qwen's limit: no room for thinking at MRCR's 262K window, and no MRCR full-context reference. Ruled out: GLM-5 (744B; about 200K window), DeepSeek V4-Pro (1.6T) and Kimi K3 (Moonshot's earlier Kimi models had 1T parameters), all too big for one node; GLM-4.7-Flash (128K window); gpt-oss (no thinking-off mode, 128K window); MiniMax (always thinks); Llama 4 (no thinking mode); Qwen3.8 (same family).

Rejected: DeepSeek's own API, where `deepseek-flash` now serves V4.1-Flash-1017. The proposed runs would cost about $140–300 for both modes, and they would finish in about a day because requests can go in parallel. But the priority is running locally, the model behind an API name can change, and thinking mode ignores temperature, so it cannot be seeded.

### Scope (decided 2026-11-25)

Not all 93 conditions per configuration. The new models run the same conditions as one another, so that whatever the paper reports compares them on equal terms; [extension_experiments.csv](extension_experiments.csv) marks them (see [Experiments](#experiments-proposal)). The authors reviewed the marked set on 2026-11-25 and agreed it, and every marked run will run. P1–P3 only set the order: the headline results come first, and anything that slips is the least important, the same for every model. Added the same day: a no-context baseline on AA-LCR and LongBench-v2 for every model, Qwen without thinking included, and the new models' MRCR oracle moved from 32K to 64K. Not added: AA-LCR position at 32K and 80K, the position recipe at 32K and 80K, and marked middle truncation. Added 2026-11-27: AA-LCR's four repeats for DeepSeek without thinking too, since its greedy answers do not repeat (see [Smoke-test commands](#smoke-test-commands)).

### Hardware and traces (decided 2026-11-25)

Qwen with thinking runs on g101 and g102, the hardware of the thinking-off runs, which leaves gpu-h200 to DeepSeek. Reasoning traces are saved per run in their own file and committed with the other artifacts, up to about 80 MB per configuration.

## Feasibility numbers (2026-11-25)

- The 95 suite runs behind the 93 conditions took about 38 executor-hours: AA-LCR 7.5, MRCR 20 and LongBench-v2 10, from the run minutes in the suites' results tables.
- Qwen3.6 on 4 × L40S, one request at a time, fitted on the 13,507 requests of those suites: prefill takes 1.6 s at 32K, 3.4 s at 64K, 7.6 s at 128K and 16 s at 226K; decoding runs at 174, 161, 141 and 118 tokens/s. A 5K-token reasoning trace adds 30–40 s to questions that take 2–20 s now.
- Qwen with thinking, pilot of 2026-11-26: mean reasoning ran from 2,337 to 5,499 tokens per question and generation took 20–40 s per question. At those rates and the conditions' prompt lengths, the runs take about 17 hours for LongBench-v2 and about 20 for AA-LCR and MRCR together, with grading: one job per node. The full runs took 44.5 hours of run time, 35 s and 4,237 output tokens a question: 19.9 on LongBench-v2, 10.0 on AA-LCR and 14.6 on MRCR, from the run minutes in the results tables (the wall clock is in [THINKING.md](jarvis_suites/THINKING.md), section 2). The 31 runs that have a counterpart without thinking took 4.1 times as long as their counterparts: 2.9 times on AA-LCR (its repeats against `middle` and `upgraded`), 4.4 on MRCR and 5.2 on LongBench-v2. The 74 answers cut off at the cap, 1.6% of the 4,569, took 12.1 of the 41.5 hours of generation.
- DeepSeek on 4 × H200, smoke test of 2026-11-27: prefill about 15,700 tokens a second at 269K tokens and decoding about 110 tokens a second on a short prompt, the same order as Qwen on the L40S nodes (about 14,000 at 226K, and 118–174).
- DeepSeek's full runs (2026-12-05), from the run minutes in the results tables: with thinking, 69.6 hours of run time, 55 s and 5,820 output tokens a question: 34.6 on LongBench-v2, 15.9 on AA-LCR and 19.0 on MRCR, against the pilots' estimate of about 81 (the wall clock is in [DEEPSEEK.md](jarvis_suites/DEEPSEEK.md), step 4). Without thinking, 8.1 hours, 6 s and 166 output tokens a question. The thinking runs took 8.6 times as long as their counterparts: 7.8 times on AA-LCR, 6.1 on MRCR and 11.9 on LongBench-v2. The 16 answers cut off at the cap took 3.2 of the 67.0 hours of generation.
- Job limits: 24 hours on gpu-l40s (executors and every suite's one-GPU client job), gpu-h200 and compute-short (Luna grading), and 72 hours on gpu-h100sxm. No single run comes near 24 hours; the longest, LongBench-v2 with thinking, takes about 2–3.5 hours at 5K reasoning tokens and about 5 at 10K. So the limit means resubmitting, about once a day per node. A resubmitted suite keeps its finished runs and restarts the unfinished one from the beginning. `jarvis/thinking_runs.sh` submits an executor pinned to a node with a suite job that waits for it, records its setup and cancels it at the end, as `jarvis/rerun_g202_runs.sh` did, so each day's resubmission is one command.

## Experiments (proposal)

The same questions as the `20261029` suites: AA-LCR 100, MRCR 120 (30 per conversation) and LongBench-v2 221. The recipe stays as fixed on 2 November, with no tuning per model, and conditions keep their `20261029` names so runs pair one to one. The main window is 64K on AA-LCR and LongBench-v2 and 128K on MRCR for every new model, because Qwen with thinking cannot run MRCR at 262K. Qwen without thinking has every planned condition, the no-context baseline since 2026-11-29.

[extension_experiments.csv](extension_experiments.csv) tracks the conditions: one row per condition, one column per model, X when planned or completed, and the priority below. The Qwen thinking-off column marks its 95 completed conditions, the 2 no-context runs of 2026-11-29 among them. The three new models plan the same 29 conditions, and each adds 4 repeats, so 33 runs per model. With Qwen without thinking's 29, the comparable set is 128 runs: 116 model-condition results and 12 repeats, which the paper reports as a noise estimate rather than as conditions. 101 of the 128 are new: Qwen without thinking had 27 of its 29 already.

- **P0, pilot**, for each configuration before its runs: `middle` and `upgraded` on 20 AA-LCR questions at 64K, 12 MRCR questions (3 per conversation) at 128K and 20 LongBench-v2 questions at 64K; `full` on the 20 AA-LCR questions, to check the model is not near the floor. It measures:
  - reasoning length at the pilot's cap (81,920 for Qwen; 384K for DeepSeek, at low and at high effort), and how many answers go past 32,768 or reach the cap, per policy, which sets each model's allowance (see [Thinking budget](#thinking-budget-decided-2026-11-25));
  - time per question;
  - whether seeded reruns reproduce (Qwen's full runs check this; DeepSeek's do not, see [Smoke-test commands](#smoke-test-commands));
  - whether the A–D constraint applies after the reasoning;
  - whether speculative decoding speeds generation: not measured, since the pilots serve without it. Qwen runs without MTP (see [Code](#code-for-qwen-with-thinking-done-2026-11-25)); DeepSeek tests DSpark separately after its pilots, only if the level they choose is too slow for the runs (decided 2026-11-27).

  The runners take `--question-ids` or `--max-rows` (AA-LCR), `--max-rows-per-source` (MRCR) and `--max-rows` (LongBench-v2).
- **P1, headline** (9 runs): AA-LCR `full`, `middle` and `upgraded`; MRCR `middle_128k`, `upgraded_128k` and `oracle_128k`; LongBench-v2 `full`, `middle` and `upgraded`. It asks whether middle truncation costs and the recipe recovers for this configuration, and how close the recipe gets to full context.
- **P2, controls and noise** (11 runs, or 7 for Qwen without thinking): AA-LCR `position` and `position_recipe`, structure without the question; `bm25_recipe` at each main window; `no_context` on AA-LCR and LongBench-v2; and AA-LCR `middle` and `upgraded` twice more each (`middle_repeat2`, `middle_repeat3`, `upgraded_repeat2`, `upgraded_repeat3`), with other seeds when thinking. Qwen without thinking needs no repeats, since its greedy answers repeat exactly; DeepSeek's do not.
  - `no_context` sends the prompt with no source text, as a prompt that keeps nothing would: the instructions and the question, with the four options on LongBench-v2, where the omission marker stands in for the text. It does not depend on the window, so it is one run per model and benchmark. It measures what the model answers from prior knowledge, and on multiple choice by ruling options out: the floor every policy should beat. The 17 November review asked for it, and Limitations says LongBench-v2 cannot be read without it. With thinking it matters more, since reasoning can improve guessing. MRCR needs none, because its answers begin with a random string and reproduce a passage, which cannot be guessed.
- **P3, other windows** (13 runs): `middle` and `upgraded` on AA-LCR at 32K and 80K, MRCR at 32K and 64K and LongBench-v2 at 32K and 128K, plus MRCR `oracle_64k`. It completes the primary comparisons at every window, and gives MRCR's 64K and 128K windows their reference; 32K has none for the new models.
- **Not planned, model-specific**: MRCR at 262K, and MRCR full context in DeepSeek's 1M window (the 1.06M-token conversation may not fit). Qwen with thinking can run neither, so they would sit outside the comparison; decide later whether to report them apart.
- **Analyses, no extra runs** (Qwen with thinking: [results](#qwen-with-thinking-results-2026-11-29); DeepSeek: [results](#deepseek-results-2026-12-05)):
  - Thinking on against off on identical prompts (Qwen), per policy. Does thinking narrow the gap between middle truncation and the recipe? This tests the Limitations sentence that a reasoning phase "might make up for missing text or compound its loss".
  - MRCR: evidence recall is fixed by the prompt. Does thinking raise exact match given the target, and does any answer recover a target its prompt lacks?
  - Reasoning length and allowance hits by policy. With thinking off, answers to middle-truncated prompts were 55% longer than answers to full prompts.
  - Cost: tokens and time per question with thinking.
- **Not rerun**: random seeds, dense and fusion with default chunking, marked and head truncation, the ablation ladder, BM25 with default chunking, and the dense variants.

Qwen with thinking, in hours on one executor, for three guesses of the mean reasoning length: the tokens the model writes while thinking, before its answer, averaged over questions. The pilot has since measured them (see [Feasibility numbers](#feasibility-numbers-2026-11-25)). Add about 3 hours of embedding and packing; g101 and g102 together halve the wall-clock.

| Group | Runs | 2K | 5K | 10K |
|---|---:|---:|---:|---:|
| P1 | 9 | 7 | 15 | 27 |
| P2 | 11 | 6 | 13 | 25 |
| P3 | 13 | 9 | 19 | 35 |
| All | 33 | 22 | 47 | 87 |

LongBench-v2's share of P3 is about 9 hours at 5K tokens.

Primary comparisons, fixed in the [plan](extension_plan_20261129.md#primary-comparisons): the recipe against middle truncation at every window run, and against position on AA-LCR, Holm-corrected within each configuration. The thinking-on-against-off comparisons are exploratory.

## Qwen with thinking: results (2026-11-29)

Suite `20261130_think`: the 33 planned runs, which passed every check in [THINKING.md](jarvis_suites/THINKING.md), section 3. Each run is compared with its `20261029` run without thinking, on the same prompts; AA-LCR is graded by Luna. The thinking-on-against-off comparisons are exploratory, and each thinking run is one sample: AA-LCR's repeats spread by up to 6 points (`middle` 38, 42 and 39; `upgraded` 66, 69 and 72). The two no-context runs without thinking ran on 2026-11-29, on g101 in suite `20261029` ([THINKING.md](jarvis_suites/THINKING.md), section 4).

Full context, and each benchmark's main window (64K on AA-LCR and LongBench-v2, 128K on MRCR):

| % correct (exact match on MRCR), off → on | `full` | `middle` | `upgraded` | `bm25_recipe` | `oracle` |
|---|---|---|---|---|---|
| AA-LCR | 65 → 72 | 40 → 38 | 64 → 66 | 53 → 63 | |
| MRCR | | 26.7 → 32.5 | 55.8 → 65.8 | 57.5 → 75.8 | 59.2 → 76.7 |
| LongBench-v2 | 46.6 → 59.7 | 40.7 → 45.2 | 47.1 → 57.5 | 49.8 → 56.1 | |

At the other windows, `middle` and `upgraded`: AA-LCR 21 → 21 and 58 → 60 at 32K, 45 → 50 and 62 → 73 at 80K; MRCR 7.5 → 5.8 and 36.7 → 36.7 at 32K, 15.0 → 13.3 and 43.3 → 52.5 at 64K, with the oracle at 64K 63.3 → 85.0; LongBench-v2 38.9 → 45.2 and 46.2 → 51.6 at 32K, 44.8 → 56.1 and 46.6 → 56.6 at 128K. AA-LCR `position` 46 → 50 and `position_recipe` 52 → 55.

- **The recipe against middle truncation**, with thinking, from the suites' interval tables (95%, uncorrected): AA-LCR +39.0 points at 32K [+26.7, +51.5], +28.0 at 64K [+15.7, +39.4] and +23.0 at 80K [+13.9, +33.3]; MRCR +30.8 at 32K [+21.7, +40.0], +39.2 at 64K [+29.2, +49.2] and +33.3 at 128K [+24.2, +42.5]; LongBench-v2 +6.3 at 32K [−0.9, +13.8], +12.2 at 64K [+5.6, +19.0] and +0.5 at 128K [−3.7, +4.8]. Against position on AA-LCR, +16.0 [+7.7, +24.2]. Against full context, −6.0 on AA-LCR [−14.9, +1.3] and −2.3 on LongBench-v2 [−7.6, +2.8].
- **Does thinking narrow the gap?** No. Without thinking the recipe led middle truncation by 37, 24 and 17 points on AA-LCR (32K, 64K, 80K), 29.2, 28.3 and 29.2 on MRCR and 7.2, 6.3 and 1.8 on LongBench-v2 (32K, 64K, 128K). With thinking the lead widens by 4 to 11 points at AA-LCR's 64K and 80K (within its seed spread), MRCR's 64K and 128K and LongBench-v2's 64K, and moves by 2 points or less at the other four windows.
- **MRCR, exact match given the target.** The prompts are the same, so each condition shows the target on the same questions with thinking and without. No answer recovered a target its prompt lacked: with the target hidden, exact match is 0% in every run, as without thinking. With the target shown, thinking raises exact match at 128K in all four conditions, by 11 to 19 points (the recipe 62.6% → 73.8%, the oracle 59.2% → 76.7%), and at 64K for the recipe (61.2% → 74.1%) and the oracle (63.3% → 85.0%). It does not at 32K, where the recipe scores 77.2% either way, nor for middle truncation at 64K and 32K, where few prompts show the target: 16 of 21 and 7 of 11 correct, against 18 and 9 without thinking.
- **The BM25 recipe against the fusion recipe** (`upgraded`) on MRCR at 128K: 75.8% against 65.8% with thinking (fusion −10.0 [−17.5, −1.7]), 57.5% against 55.8% without. BM25's prompts show the target on 118 of the 120 questions and fusion's on 107; thinking raises exact match given the target from 58.5% to 77.1% with BM25 and from 62.6% to 73.8% with fusion. On AA-LCR and LongBench-v2 fusion stays ahead with thinking (66 against 63, 57.5% against 56.1%).
- **Reasoning and cap hits by policy**: middle truncation reasons longer than the recipe at every window on MRCR (median 3,465 to 4,639 tokens per run, against 3,024 to 4,133) and on LongBench-v2 (1,609 to 2,010, against 1,508 to 1,793), and at 64K and 80K on AA-LCR, but not at 32K. It drew all 4 of AA-LCR's cut-off answers and 20 of MRCR's 22; LongBench-v2 has 4 to 8 in every run, under every policy. Each cut-off answer was empty and scored zero; see [Thinking budget](#thinking-budget-decided-2026-11-25) and [THINKING.md](jarvis_suites/THINKING.md), section 3.
- **No context**, off → on: 1 → 3% on AA-LCR (1 and 3 of 100) and 32.1 → 29.4% on LongBench-v2 (71 and 65 of 221; with thinking 8 answers were cut off), against 25% for a guess among four options. Without thinking, 95 of the 100 AA-LCR answers say that the documents are missing, and the one correct answer is a "no" to a yes/no question (30). On LongBench-v2 the model without thinking beats a guess (p = 0.010, one-sided binomial), and not by favouring a letter: it answers B most (85 of 221), while C and D are the commonest answers, and its mix of letters would score about 56 by chance. P2 expected thinking might improve the guess, and it does not: it gains 27 questions and loses 33 (exact McNemar p = 0.52). Against middle truncation at 64K, from the suites' interval tables (95%, uncorrected), no context scores −8.6 points without thinking [−16.7, −0.4] (p = 0.058) and −15.8 with it [−23.4, −8.2], so without thinking middle truncation leads the LongBench-v2 floor by under 9 points.
- **Cost**: under [Feasibility numbers](#feasibility-numbers-2026-11-25).

## DeepSeek: results (2026-12-05)

Suites `20261130_dsv4` (thinking off) and `20261130_dsv4_think` (thinking on, at high effort with an allowance of 81,920): the 33 planned runs each, which passed every check in [DEEPSEEK.md](jarvis_suites/DEEPSEEK.md), step 5. Each thinking run is compared with its run without thinking, on the same prompts; AA-LCR is graded by Luna. Every DeepSeek run is one sample, thinking off included, and AA-LCR's three runs of `middle` and `upgraded` spread by up to 3 points in either configuration: 33, 31 and 33, and 43, 43 and 40 without thinking; 54, 53 and 56, and 78, 79 and 76 with it.

Full context, and each benchmark's main window (64K on AA-LCR and LongBench-v2, 128K on MRCR):

| % correct (exact match on MRCR), off → on | `full` | `middle` | `upgraded` | `bm25_recipe` | `oracle` |
|---|---|---|---|---|---|
| AA-LCR | 42 → 80 | 33 → 54 | 43 → 78 | 38 → 75 | |
| MRCR | | 19.2 → 21.7 | 31.7 → 50.0 | 28.3 → 59.2 | 35.8 → 56.7 |
| LongBench-v2 | 44.3 → 64.3 | 40.7 → 57.0 | 46.6 → 62.4 | 47.1 → 66.1 | |

At the other windows, `middle` and `upgraded`: AA-LCR 17 → 30 and 39 → 75 at 32K, 36 → 62 and 41 → 77 at 80K; MRCR 9.2 → 7.5 and 24.2 → 28.3 at 32K, 10.8 → 10.8 and 30.0 → 45.0 at 64K, with the oracle at 64K 33.3 → 66.7; LongBench-v2 40.3 → 48.0 and 44.3 → 66.1 at 32K, 43.0 → 65.2 and 47.1 → 68.3 at 128K. AA-LCR `position` 34 → 62 and `position_recipe` 36 → 67; `no_context` 2 → 2 on AA-LCR and 33.0 → 42.1 on LongBench-v2.

The plan's [primary comparisons](extension_plan_20261129.md#primary-comparisons), for all four configurations side by side, with no test between them: the recipe's lead in points and, in brackets, its p-value Holm-corrected across the configuration's ten comparisons. The differences and the uncorrected p-values come from the suites' interval tables, which give the 95% intervals. Qwen without thinking keeps its larger family in the paper's Table 4.

| Recipe against | Qwen, off | Qwen, on | DeepSeek, off | DeepSeek, on |
|---|---|---|---|---|
| `middle`, AA-LCR 32K | +37.0 (<0.001) | +39.0 (<0.001) | +22.0 (0.006) | +45.0 (<0.001) |
| `middle`, AA-LCR 64K | +24.0 (<0.001) | +28.0 (0.003) | +10.0 (0.435) | +24.0 (0.002) |
| `middle`, AA-LCR 80K | +17.0 (0.015) | +23.0 (0.001) | +5.0 (0.628) | +15.0 (0.070) |
| `position`, AA-LCR 64K | +18.0 (0.006) | +16.0 (0.011) | +9.0 (0.435) | +16.0 (0.070) |
| `middle`, MRCR 32K | +29.2 (<0.001) | +30.8 (<0.001) | +15.0 (0.011) | +20.8 (<0.001) |
| `middle`, MRCR 64K | +28.3 (<0.001) | +39.2 (<0.001) | +19.2 (0.002) | +34.2 (<0.001) |
| `middle`, MRCR 128K | +29.2 (<0.001) | +33.3 (<0.001) | +12.5 (0.041) | +28.3 (<0.001) |
| `middle`, LongBench-v2 32K | +7.2 (0.113) | +6.3 (0.240) | +4.1 (0.628) | +18.1 (<0.001) |
| `middle`, LongBench-v2 64K | +6.3 (0.113) | +12.2 (0.002) | +5.9 (0.359) | +5.4 (0.208) |
| `middle`, LongBench-v2 128K | +1.8 (0.290) | +0.5 (1.000) | +4.1 (0.435) | +3.2 (0.267) |
| Holm p below 0.05 | 7 of 10 | 8 of 10 | 4 of 10 | 6 of 10 |

- **Reading**, by the plan's rule. With thinking, DeepSeek supports the paper's finding on AA-LCR at 32K and 64K, on MRCR at every window and on LongBench-v2 at 32K. On AA-LCR at 80K and against position the recipe leads by 15.0 [+4.9, +25.3] and 16.0 [+5.0, +26.7] points, but neither lead survives the correction (uncorrected p 0.018 and 0.020), so DeepSeek with thinking does not show that structure alone falls short of the recipe. Without thinking, DeepSeek supports the finding on MRCR at every window and on AA-LCR at 32K only. Qwen supports it on AA-LCR and MRCR at every window in both configurations, and on LongBench-v2 at 64K with thinking.
- **AA-LCR without thinking.** DeepSeek scores 42 with the whole input, against 80 with thinking: without thinking it misreads figures and slips in arithmetic, and it answers 40 questions wrong that it answers right with thinking (2 the other way round). Middle truncation at 64K then costs only 9.0 points [0.0, +20.2] (p 0.12), and the recipe recovers all of it, 43 against 42. The three runs of each agree: the recipe leads middle truncation at 64K by 7 to 12 points in all nine pairings, against 20 to 26 with thinking.
- **Does thinking narrow the gap?** No. With thinking, the recipe's lead over middle truncation widens at 7 of the 9 windows: by 23, 14 and 10 points on AA-LCR (32K, 64K, 80K), by 5.8, 15.0 and 15.8 on MRCR and by 14.0 at LongBench-v2's 32K; at its 64K and 128K the lead moves by under a point. Thinking raises both policies, middle truncation on AA-LCR from 33 to 54 and the recipe from 43 to 78. For Qwen, the lead widened by 4 to 11 points at five windows and moved by 2 points or less at the other four.
- **References.** Against full context at 64K, the recipe scores −2.0 points on AA-LCR [−10.0, +6.0] and −1.8 on LongBench-v2 [−6.3, +2.8] with thinking, which recovers 92% and 75% of what middle truncation loses (24 of 26 points, and 12 of 16 questions). Without thinking it scores +1.0 [−9.1, +9.8] and +2.3 [−1.8, +6.3], where full context's own lead over middle truncation, 9.0 and 3.6 points, is not significant. On MRCR, the oracle leads the recipe by 6.7 [−4.2, +17.5] at 128K and 21.7 [+10.0, +33.3] at 64K with thinking, and by 4.2 [−2.5, +10.8] and 3.3 [−5.0, +11.7] without.
- **MRCR, exact match given the target.** No answer recovered a target its prompt lacked: with the target hidden, exact match is 0% in every run. With the target shown, thinking raises exact match at 128K in all four conditions, by 6 to 31 points (middle truncation 44.2% → 50.0%, the recipe 35.2% → 55.6%, BM25 28.8% → 60.2%, the oracle 35.8% → 56.7%), and at 64K for the recipe (41.9% → 62.8%) and the oracle (33.3% → 66.7%). It does not for middle truncation at 64K (13 of 23 either way) or at 32K (9 of 11, against 11 of 11). Without thinking, DeepSeek mostly copies the wrong turn: given all four (the oracle at 128K), 71 of its 77 misses copy another of the four turns that answer the same request, against 43 of Qwen's 49. With thinking, 27 of its 52 misses do, and 15 copy the target inexactly, 13 of them differing only in quote style or spaces at line ends.
- **MRCR with quote style and spaces at line ends ignored** ([open question 3](#open-questions)), exploratory: it adds 47 exact matches across DeepSeek's 9 runs with thinking (the recipe at 128K 60 → 70, the oracle 68 → 81, BM25 71 → 80), 1 across its runs without thinking and none to either Qwen configuration. Every lead of the recipe over middle truncation grows or stays the same.
- **The BM25 recipe against the fusion recipe** at the main windows: with thinking, fusion −9.2 on MRCR [−19.2, +0.8], −3.6 on LongBench-v2 [−7.7, +0.4] and +3.0 on AA-LCR [−2.8, +9.3]; without thinking +3.3, −0.5 and +5.0, every interval across zero. As for Qwen, BM25's prompts show the target on more MRCR questions at 128K than fusion's, 118 of 120 against 108.
- **Controls.** The position recipe against position on AA-LCR: +5.0 [−4.2, +14.2] with thinking and +2.0 [−6.6, +11.8] without. No context scores 2 of 100 on AA-LCR in both configurations: question 54 ("Operator") both times, with question 30 without thinking (a "No" to a yes/no question, as for Qwen) and question 97 ("Content creators") with it. On LongBench-v2, no context scores 33.0% without thinking and 42.1% with it, against 25% for a guess among four options (one-sided binomial p = 0.0045 and 2 × 10⁻⁸), and not by favouring a letter: either mix of letters would score about 54 to 56 of 221 by chance. Unlike Qwen's, DeepSeek's guess improves with thinking: it gains 50 questions and loses 30 (exact McNemar p = 0.033). Against middle truncation at 64K, no context scores −7.7 points without thinking [−15.2, 0.0] (p = 0.07) and −14.9 with it [−22.9, −7.2], so without thinking middle truncation leads the LongBench-v2 floor by under 8 points (Qwen: 8.6).
- **Reasoning and cap hits by policy**: middle truncation reasons longer than the recipe at every window on AA-LCR (median 1,820 to 4,336 tokens per run, against 1,090 to 1,539) and MRCR (3,494 to 6,092, against 1,593 to 2,544), and on LongBench-v2 at 32K and 64K (4,539 and 3,391, against 1,880 and 1,854) but not at 128K (1,619 against 1,709). Unlike Qwen's, the 16 answers cut off at the cap are spread across policies: 7 under middle truncation, 5 under the recipe, 2 under the oracle and 2 under full context, none on AA-LCR. 11 more MRCR answers came back empty because the model wrote its reply into its reasoning; none would have been an exact match ([DEEPSEEK.md](jarvis_suites/DEEPSEEK.md), step 5).
- **Grading**: DeepSeek's own grades of AA-LCR agree with Luna's on 96 to 100% of each run's answers with thinking and 94 to 99% without.
- **Cost**: under [Feasibility numbers](#feasibility-numbers-2026-11-25).

## Code for Qwen with thinking (done 2026-11-25)

How to run it: [THINKING.md](jarvis_suites/THINKING.md). All 273 tests pass.

1. `--thinking` and `--sampling-seed` are shared execution options (`execution/contracts.py`), so the four runners take them and record them in their manifests. `execution.client.with_thinking` turns thinking on in the request (`chat_template_kwargs: {"enable_thinking": true}`) and adds the sampling settings and the question's seed; without thinking, requests are unchanged. The AA-LCR grader and the cache verifier stay non-thinking.
2. Token counting stays at `enable_thinking=False` (`execution/tokens.py`), so prompts stay identical.
3. The shared config check now requires only that the input budget leave room in the window, and the pipeline caps each request's output at the allowance or what the window leaves after its prompt, whichever is smaller (`max_tokens` in `execution.jsonl`). AA-LCR keeps its own stricter check, so its thinking full-context run uses an input budget of 262,144 minus the allowance, which still sends every prompt whole.
4. The answer stays the response's `content`. The client reads the reasoning from `reasoning` or `reasoning_content`, and the pipeline records `reasoning_tokens` per question and writes the text to each run's `reasoning.jsonl`.
5. LongBench-v2 keeps the A–D constraint in the request; the pilot checks that it applies after the reasoning (invalid answers). Both LongBench-v2 runners now wait up to 1,800 s for a request, like the AA-LCR and MRCR runners; the hybrid runner's client had a fixed 120 s.
6. Manifests record thinking, temperature and the sampling seed in place of the hard-coded `enable_thinking: False` and `thinking_enabled: False`.
7. Suites: `THINKING=1` with `THINKING_ALLOWANCE` (required) runs the planned conditions, headline runs first (`ONLY` now also sets the order), adds AA-LCR's repeats and serves every run the whole window. Everything that labels or pairs runs by window uses the window that a run's input budget belongs to (`execution.results_table.window`), which pairs runs as keying by `max_input_tokens` would: the results tables and intervals of all three benchmarks, MRCR's visibility analysis and AA-LCR's acceptance check. The tables add a reasoning-tokens column, and on LongBench-v2 output limit hits. `jarvis/thinking_runs.sh` submits the executor and a suite job in one command per node.
8. `--no-context` (shared, direct mode) sends the prompt rendered with no evidence, for every benchmark and model, and the AA-LCR and LongBench-v2 suites have a `no_context` condition. On LongBench-v2 that rendering shows the omission marker where the text was, as a prompt that keeps nothing would, rather than the empty context first planned.
9. Tests with fake tokenizers and clients cover the request body and seeds, identical prompts, reasoning capture, the per-request cap, the no-context prompt, the window labels and the thinking suites.

Not done: speculative decoding (MTP). The thinking runs use the executor of the thinking-off runs; the pilot's hours fit the 24-hour jobs, so they run without it.

## DeepSeek setup (after the probe)

1. Done 2026-11-25: `jarvis/run.sh` takes `EXECUTOR_PARTITION`, `EXECUTOR_GRES` and `EXECUTOR_MEM` (defaults `gpu-l40s`, `gpu:l40s:4`, `220G`).
2. Done 2026-11-26: a separate vLLM environment, 0.26.0, installed on a GPU node so that `--torch-backend=auto` matches the driver. Pin DeepSeek to one node; in the default scratch storage mode the first executor start downloads DeepSeek-V4-Flash-0731 (167 GB) to that node's `/local/$USER/llm_caching` and later starts reuse it.
   - g213 has room for it, with about 85 GB to spare. The executor refuses to start below `EXECUTOR_MIN_LOCAL_FREE_GB` (250 by default): use 200 for the first start and about 20 once the weights are cached.
   - g013 (gpu-h100sxm) has 1.3 TB free and 72-hour jobs: the backup host, if 0731 runs on 4 × H100.
   - H200 NVL cards connect over NVLink bridges or only over PCIe; check with `nvidia-smi topo -m` inside the executor job, since tensor parallelism over PCIe slows prefill. g213's four are all linked by NVLink (checked 2026-11-27).
3. Serve it (done 2026-11-27, with these settings):
   - tensor parallel 4 with expert parallel;
   - `--kv-cache-dtype fp8 --block-size 256 --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 --trust-remote-code`. Checked against vLLM 0.26.0's source on 2026-11-26: both `deepseek_v4` values are registered. The recipe's H200 command, for 8 GPUs at tensor parallel 8, also sets the Rust frontend (`VLLM_USE_RUST_FRONTEND=1`, which on 0.26.0 needs a separate `vllm-rs` binary), `--reasoning-config` with empty start and end strings (0.26.0 fills them from the parser), a tool-call parser and DSpark speculative decoding. Its other examples serve without them, so the smoke test leaves them out; the reasoning comes back in its own field without `--reasoning-config`;
   - one request at a time;
   - the full 1M window, so the allowance can change between runs without a restart. Each run sets its own input budget, as the thinking-off suites did against one 262,144-token server (the 32K AA-LCR run recorded a 32,768 window), so the served window changes no prompt. The suites pass it as `--context-window-tokens`.

   Thinking is set per request (step 8). 0731's effort levels are low, high and max. Its card and vLLM's recipe allow up to 384K output tokens at high and max; the preview card gave 384K as the context window for max only. Max is not proposed: each model runs at one reasoning level (see [Decoding with thinking](#decoding-with-thinking-decided-2026-11-25)).
4. Smoke test, done 2026-11-27 (results under [Smoke-test commands](#smoke-test-commands)): start the server at 1M. vLLM refuses to start unless its KV cache holds one request of the full served length; if 1M does not fit, serve the largest input budget plus the allowance: 655,360 for the card's 384K, 294,912 for 32,768. Then thinking on and off, one prompt of about 250K tokens, and prefill and decode speed.
5. Done 2026-11-27: token counting. DeepSeek ships no chat template; vLLM renders its prompts in Python (`--tokenizer-mode deepseek_v4`). `execution.tokens.load_tokenizer` gives its tokenizer a chat template that renders the same text for the benchmarks' prompts, a user message after an optional system message, with thinking off, and the four runners and MRCR's preparation load the executor's tokenizer through it. It reproduces the smoke test's counts: 14, 26 and 269,018 prompt tokens.
6. Done 2026-11-27, and run 2026-11-29 (`9dc5fde`): MRCR's data with DeepSeek's tokenizer, one job in [DEEPSEEK.md](jarvis_suites/DEEPSEEK.md) (step 1), since the four released files are 2.6 GB. DeepSeek counts about 2% fewer tokens: 129,988, 261,525, 522,419 and 1,044,556 for the four conversations, against Qwen's 133,077 to 1,064,315. All 953 questions stay within the 100K–1.2M bounds, so the same 120 come out. MRCR pins each model's tokenizer commit (`mrcr_v2.dataset.REVISIONS`; DeepSeek's is `7872f01`). LongBench-v2 keeps the same 221 through a list, `benchmark_data/long_bench_v2/workshop_source_ids.txt`, which the suite now passes for every model: DeepSeek counts about 6% fewer tokens there, so the token bounds would select 217 questions, 212 of them Qwen's. The longest of the 221 is 250,134 DeepSeek tokens, so `full` still sends every prompt whole.
7. Done 2026-11-27: the AA-LCR repeats without thinking. `PLANNED=1` runs the planned conditions without thinking, repeats included, as `THINKING=1` does with thinking; a suite with neither defines no repeats, so Qwen's `20261029` is unchanged.
8. Done 2026-11-27: the request. `execution.client.thinking_request` gives each model's thinking fields: Qwen's as before, and for DeepSeek `enable_thinking` with the card's temperature 1.0 and top_p 1.0, at the level of `--reasoning-effort` (low or high, in 0731's names), which the manifests record. vLLM 0.26.0 (27 July) predates 0731 and names effort levels as the preview did: its `high`, which the plan and the smoke test sent, writes no instruction, which is 0731's low, and its `max` writes the 79-token instruction that 0731's encoding gives high. So the runners send `low` and `max`, and 0731's max cannot be reached on 0.26.0. vLLM took 0731's names in 0.27.0 (pull request 50580, 4 August), where thinking with no level named means high. At high the model is told to write out its "entire deliberation process", so its reasoning may run far longer, and the pilot runs at both levels (decided 2026-11-27).
9. Done 2026-11-27: `jarvis/deepseek_runs.sh`, the launcher for DeepSeek on g213, with and without thinking, as `jarvis/thinking_runs.sh` is for Qwen. It refuses to submit unless the CUDA 13.0 toolkit and gcc 13 are loaded, since `run.sh` skips `MODULES` in the job; it serves the whole 1M window with `EXECUTOR_MIN_LOCAL_FREE_GB=20`, records the H200 GPUs and vLLM's arguments, and points MRCR at DeepSeek's data. The suites take `SERVED_WINDOW` for the thinking runs' window, and AA-LCR's thinking full-context run keeps its thinking-off budget, 258,048, which 1M leaves room for. A request may take as long as writing the whole allowance at 50 tokens a second, 7,864 s at 393,216. How to run it: [DEEPSEEK.md](jarvis_suites/DEEPSEEK.md). All 279 tests pass.

### Smoke-test commands

Run on the Jarvis login node, from the directory that holds `adarsh-rlms`.

- [x] **vLLM environment**, done 2026-11-26 on g212: vLLM 0.26.0, torch 2.11.0+cu130 and CUDA 13.0, which the Hopper nodes' driver (580.82.07) supports. Installed on a GPU node, so that `--torch-backend=auto` picks the build that matches the driver. The first attempt, on 2026-11-25, was an interactive `srun --pty` job: it left no log, and a queued interactive job ends with the login session. A batch job keeps its place in the queue after logout and logs to `$HOME/adarsh-rlms-logs/rlms-vllm-install-<job id>.out`, whose last line gives the vLLM, torch and CUDA versions:
  ```bash
  sbatch --partition=gpu-h200 --gres=gpu:h200:1 --cpus-per-task=8 --mem=32G --time=01:00:00 \
    --job-name=rlms-vllm-install --output="$HOME/adarsh-rlms-logs/%x-%j.out" --wrap 'set -e
  uv venv "$HOME/.venvs/adarsh-vllm-v4" --python 3.12 --seed
  uv pip install --python "$HOME/.venvs/adarsh-vllm-v4/bin/python" "vllm==0.26.0" --torch-backend=auto
  "$HOME/.venvs/adarsh-vllm-v4/bin/python" -c "import vllm, torch; print(vllm.__version__, torch.__version__, torch.version.cuda)"'
  ```
- [x] **Server on g213**, at the full 1M window (step 4). Follow its log as in [EXECUTOR.md](jarvis_suites/EXECUTOR.md) and set `EXECUTOR_JOB` to its job ID; the first start also downloads the 167 GB of weights. If the log says the KV cache cannot hold one request of the served length, cancel the job and submit again with `EXECUTOR_MAX_MODEL_LEN=655360`. Once the weights are cached, later starts take `EXECUTOR_MIN_LOCAL_FREE_GB=20`. Four hours cover the download, the start and the checks, and a short job starts sooner on the shared partition. The first start (job 1299547, 2026-11-26) stopped a minute in, before the download: DeepSeek-V4's sparse-attention indexer needs DeepGEMM, whose kernels vLLM 0.26.0 compiles with nvcc when the server starts, and the node has no CUDA toolkit. The command loads the CUDA 13.0 toolkit, the version this vLLM build uses, and gcc 13, since DeepGEMM compiles C++20. It loads them in the login shell, before the submission, and the job inherits them: `run.sh` loads `MODULES` only if the job's shell has the `module` command, and says nothing otherwise. It prints nvcc's version and submits only if both modules loaded:
  ```bash
  ( module load gcc/13.1.0 cuda13.0/toolkit/13.0.2 && nvcc --version | grep release &&
    EXECUTOR_PARTITION=gpu-h200 EXECUTOR_GRES=gpu:h200:4 EXECUTOR_MEM=400G EXECUTOR_NODE=g213 EXECUTOR_TIME=04:00:00 \
    EXECUTOR_MODEL=deepseek-ai/DeepSeek-V4-Flash-0731 EXECUTOR_TP_SIZE=4 EXECUTOR_MAX_MODEL_LEN=1048576 \
    EXECUTOR_MIN_LOCAL_FREE_GB=200 VLLM_GPU_MEMORY_UTILIZATION=0.90 \
    VLLM_EXTRA_ARGS="--trust-remote-code --kv-cache-dtype fp8 --block-size 256 --enable-expert-parallel --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4 --max-num-seqs 1" \
    VLLM_VENV="$HOME/.venvs/adarsh-vllm-v4" \
      bash adarsh-rlms/jarvis/run.sh submit executor )
  ```
  It ran on 2026-11-27 as job 1300410. The weights downloaded in under 3 minutes, and the server was ready 12 minutes after the job started, 8 of them compiling and warming up kernels (1,281 for DeepGEMM). Its KV cache holds 9,051,390 tokens, 8.6 requests of the full 1M window.
- [x] **Checks once it is up**: thinking off; thinking on, twice, where the same seed should give the same answer and the reasoning should come back in its own field; and how the four GPUs are linked.
  ```bash
  URL=$(cat "$PROJECT_LOG_DIR/executor-$EXECUTOR_JOB.url"); M=deepseek-ai/DeepSeek-V4-Flash-0731
  curl -s "$URL/chat/completions" -H 'Content-Type: application/json' -d "{\"model\":\"$M\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of Australia? One word.\"}],\"max_tokens\":64,\"temperature\":0}" | python3 -m json.tool
  time curl -s "$URL/chat/completions" -H 'Content-Type: application/json' -d "{\"model\":\"$M\",\"messages\":[{\"role\":\"user\",\"content\":\"A train leaves at 9:40 and arrives at 13:15. How long is the trip?\"}],\"max_tokens\":8192,\"temperature\":1.0,\"top_p\":1.0,\"seed\":1,\"chat_template_kwargs\":{\"thinking\":true,\"reasoning_effort\":\"high\"}}" | python3 -m json.tool
  srun --jobid "$EXECUTOR_JOB" --overlap nvidia-smi topo -m
  ```
  Results, 2026-11-27: thinking off answered `Canberra` in 0.6 s, with no reasoning. Thinking on returned its reasoning in `reasoning`, the field `execution/client.py` reads first. No request repeated its output, sampled or greedy, one request at a time. Seed 1 twice gave the same answer with different reasoning (212 and 183 characters). A second test then sent three requests three times each, and every repeat differed from the first: that question with seed 1 (86, 92 and 86 output tokens), a longer answer with thinking and seed 1 (2,356, 4,086 and 1,521) and the same answer greedy without thinking (245, 213 and 237). vLLM's batch-invariance mode (`VLLM_BATCH_INVARIANT=1`, beta), the setting meant to make outputs repeat, lists DeepSeek models up to V3.1 only. The first sampled request took 25 s, the second 0.8 s for 86 tokens, about 110 tokens a second. The four H200s are linked to one another by NVLink (NV6), so tensor parallelism does not cross PCIe. The server counted 14 prompt tokens for the first question and 26 for the second, with thinking on; the token counting reproduces both (step 5). The 26 also show that no effort instruction was written, so these requests thought at 0731's low level (step 8).
- [x] **A prompt of about 250K tokens**, for prefill speed at length. It should answer 17999:
  ```bash
  python3 - "$URL" "$M" <<'EOF'
  import json, sys, time, urllib.request
  url, model = sys.argv[1], sys.argv[2]
  text = "\n".join(f"Line {i}: the quick brown fox jumps over the lazy dog." for i in range(18000))
  body = {"model": model, "max_tokens": 64, "temperature": 0, "messages": [{"role": "user",
          "content": text + "\n\nWhat number does the last line have? Answer with the number only."}]}
  request = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
  start = time.time()
  reply = json.load(urllib.request.urlopen(request, timeout=1800))
  print(f"{time.time() - start:.1f} s", reply["usage"], reply["choices"][0]["message"]["content"])
  EOF
  ```
  Result, 2026-11-27: `17999` in 17.1 s for 269,018 prompt tokens, about 15,700 tokens a second of prefill. The adapter should count 269,018 too.
- [x] Cancel the server when done: `scancel "$EXECUTOR_JOB"`.

## Timeline

| Dates | Work |
|---|---|
| 25–27 Nov | Qwen thinking code, tests, pilot (26 Nov) and runs (from 27 Nov); DeepSeek environment and smoke test (27 Nov); the plan |
| 28–29 Nov | Qwen no-context runs; DeepSeek's MRCR data and pilots at low and high effort (its code done 27 Nov) |
| 30 Nov–4 Dec | Runs: DeepSeek on gpu-h200 |
| 5–6 Dec | Luna grading, intervals and tables |
| 7–10 Dec | Writing, with one day of buffer |

## Open questions

1. Whether to report the model-specific runs (MRCR at 262K, and MRCR in DeepSeek's 1M window) apart from the comparison. Closed 2026-12-06: neither was run, as the [plan](extension_plan_20261129.md#procedure) says, so there is nothing to report.
2. DeepSeek's effort level, low or high, and its allowance, Qwen's 81,920 or its card's 384K, from its pilots ([DEEPSEEK.md](jarvis_suites/DEEPSEEK.md), step 3; see [Thinking budget](#thinking-budget-decided-2026-11-25)), by the rules in the [plan](extension_plan_20261129.md#deepseeks-effort-level-and-allowance). Decided 2026-11-30: high, at 81,920.
3. Whether to report, beside MRCR's exact match, exact match that ignores quote style and spaces at line ends. When DeepSeek copies a turn it straightens curly quotes, which cost it 4 of the high pilot's 24 MRCR exact matches; it cost Qwen none of its 5,520 ([DEEPSEEK.md](jarvis_suites/DEEPSEEK.md), step 3). To decide before the runs, so that the plan names it. It was not decided before the runs, and the plan names exact match alone, so the measure can be reported only as exploratory. In the full runs it adds 47 exact matches across DeepSeek's 9 MRCR runs with thinking, 1 without thinking and none for Qwen ([DeepSeek: results](#deepseek-results-2026-12-05)). Decided 2026-12-06: reported as exploratory, in one sentence of the paper's appendix (Thinking and a Second Model, MRCR).

## References

- Qwen3.6-35B-A3B model card: <https://huggingface.co/Qwen/Qwen3.6-35B-A3B>
- DeepSeek-V4-Flash: <https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash>; the 0731 release: <https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731>
- vLLM recipe for DeepSeek-V4-Flash: <https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4-Flash>
- NVIDIA Dynamo recipe for DeepSeek V4 Flash: <https://docs.nvidia.com/dynamo/latest/recipes/deepseek-v4-flash>
- DeepSeek API pricing and thinking mode: <https://api-docs.deepseek.com/quick_start/pricing>, <https://api-docs.deepseek.com/guides/thinking_mode>
- Nemotron 3 Super (FP8): <https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8>; vLLM blog: <https://vllm.ai/blog/2026-03-11-nemotron-3-super>
- Nemotron 3 Nano: <https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16>
- Mistral Small 4: <https://mistral.ai/news/mistral-small-4/>
- Gemma 4 model card: <https://ai.google.dev/gemma/docs/core/model_card_4>
- Artificial Analysis, DeepSeek V4 Flash against Qwen3.6 35B A3B: <https://artificialanalysis.ai/models/releases/comparisons/deepseek-v4-flash-vs-qwen3-6-35b-a3b>
