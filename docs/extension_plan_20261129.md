# Extension plan: 29 November 2026

What the extension's runs test and how they are read, fixed before the first full run of the
second model family, DeepSeek-V4-Flash-0731. It is the plan the [status list](extension_todo.md#status)
asks for, written as the [12 October plan](workshop_paper_plan_20261012.md) was. The decisions
behind the runs are in [extension_todo.md](extension_todo.md), and the conditions in
[extension_experiments.csv](extension_experiments.csv).

What had been read when it was written:

- **Qwen3.6 with thinking**: every run, read on 29 November. The primary comparisons below were
  named on 25 November, before those runs, and are unchanged; the rest of this plan comes after
  their results.
- **DeepSeek**: the low-effort pilot, 52 of the full runs' questions, read on 29 November. The
  high-effort pilot was running, and no full run had started.

Agreed on 30 November, unchanged, after the high-effort pilot had been read and before any
full run.

## Configurations

| Configuration | Suite | Decoding | Status, 29 November |
|---|---|---|---|
| Qwen3.6-35B-A3B, thinking off | `20261029` | greedy | done |
| Qwen3.6-35B-A3B, thinking on | `20261130_think` | sampled, with a seed per question; allowance 81,920 | done |
| DeepSeek-V4-Flash-0731, thinking off | `20261130_dsv4` | greedy | to run |
| DeepSeek-V4-Flash-0731, thinking on | `20261130_dsv4_think` | sampled, with a seed per question, at the [level and allowance below](#deepseeks-effort-level-and-allowance) | to run |

Every configuration answers the same questions, AA-LCR's 100, MRCR's 120 (30 per conversation)
and LongBench-v2's 221, with the recipe as fixed on 2 November and no tuning per model. Budgets
are in each model's own tokens. Runs pair one to one by condition name.

## Primary comparisons

In each configuration, the fusion recipe (`upgraded`) against:

- middle truncation at every window the configuration runs: AA-LCR 32K, 64K and 80K; MRCR 32K,
  64K and 128K; LongBench-v2 32K, 64K and 128K;
- position on AA-LCR at 64K, which keeps the recipe's structure without the question.

That is ten comparisons per configuration. Qwen without thinking ran position at more windows:
the paper's Table 4 keeps its larger family, and the table across configurations gives it these
ten.

- **Outcomes**: AA-LCR answers graded by Luna (`gpt-5.6-luna`); MRCR exact match; LongBench-v2
  accuracy. An answer cut off at the cap, empty, or not one of A–D is wrong.
- **Runs**: the first run of each condition. AA-LCR's repeats measure run-to-run spread and
  enter no test.
- **Tests**: the suites' interval tables (`execution/intervals.py`), as for Table 4: two-sided
  randomization tests that swap the two conditions' outcomes cluster by cluster, and paired
  bootstrap 95% intervals. AA-LCR's questions are resampled by document set, MRCR's within each
  conversation.
- **Correction**: Holm across the ten comparisons of each configuration, at 0.05. Intervals stay
  uncorrected.
- **Reading**: a configuration supports the paper's finding at each benchmark and window where
  the recipe beats middle truncation with a Holm-adjusted p below 0.05; on AA-LCR, beating
  position as well shows that structure alone does not explain it. Elsewhere the paper gives the
  difference and its interval without a claim. Each condition is one sample, so LongBench-v2's
  differences of a few points may not reach significance.

## Secondary analyses

Exploratory: reported with intervals or counts, uncorrected, and with no runs beyond the planned
ones.

- **References**: the recipe against full context at 64K on AA-LCR and LongBench-v2, with the
  share of middle truncation's loss it recovers; on MRCR, against the oracle at 64K and 128K.
- **Controls**: the BM25 recipe against the fusion recipe at each benchmark's main window; the
  position recipe against position on AA-LCR; no context against middle truncation at 64K on
  AA-LCR and LongBench-v2, and LongBench-v2's no context against a 25% guess.
- **Thinking on against off**, within each model, on the same prompts: does thinking narrow the
  gap between middle truncation and the recipe, and does it raise MRCR's exact match given the
  target? The prompts are checked per question after the runs
  ([THINKING.md](jarvis_suites/THINKING.md), section 3; [DEEPSEEK.md](jarvis_suites/DEEPSEEK.md),
  step 5).
- **Across models**: the differences side by side, without a test between models, whose prompts
  differ by tokenizer and whose decoding differs.
- **Noise**: the spread of AA-LCR's three runs of `middle` and `upgraded` in each configuration
  that has them.
- **Reasoning**: reasoning length, answers at the cap and empty answers, per policy.
- **Cost**: tokens and seconds per question.

## DeepSeek's effort level and allowance

Set from both pilots by these rules, written before the high-effort pilot was read, and not by
accuracy or by any comparison between policies:

- **Level**: high, which vLLM 0.27.0 uses for 0731 when thinking names no level, if the thinking
  runs at high and the runs without thinking fit before 5 December on the gpu-h200 nodes
  available, at the estimate of hours in [DEEPSEEK.md](jarvis_suites/DEEPSEEK.md), step 3;
  otherwise low.
- **Allowance**: Qwen's 81,920, so both models share one cap, if at most one of the 124 pilot
  answers at the chosen level finishes between 81,920 and 393,216 tokens; otherwise 393,216.
  Answers that reach the cap are loops, which neither allowance saves.
- **Stop**: if any pilot answer's prompt lacks the expected effort instruction, find out why
  before choosing.

## Procedure

- Within a configuration, each benchmark's runs share one node, so every paired comparison
  shares hardware.
- Prompts are counted with thinking off, so a thinking run sends its thinking-off run's prompts.
- An empty or invalid answer is not retried; the client retries only failed requests.
- AA-LCR's executor grades appear only as their agreement with Luna.
- MRCR at 262K and MRCR in DeepSeek's 1M window are not run (open question 1 in
  [extension_todo.md](extension_todo.md#open-questions)).

## Changes

A change after 29 November is added here, dated, with its reason and the results read before it.
