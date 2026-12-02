# LongBench-v2 suite 20261130_dsv4_think: paired differences, 95% intervals from 10,000 resamples of the 194 documents (seed 20261109). p: uncorrected two-sided randomization test, 100,000 swaps of the two runs' outcomes by document (seed 20261113)

| condition | window | baseline | baseline window | accuracy | baseline accuracy | difference | 95% low | 95% high | gained | lost | p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| upgraded | 65,536 | middle | 65,536 | 62.4% | 57.0% | +5.4% | -0.5% | +11.5% | 31 | 19 | 0.1 |
| upgraded_128k | 131,072 | middle_128k | 131,072 | 68.3% | 65.2% | +3.2% | -1.7% | +8.0% | 17 | 10 | 0.27 |
| bm25_recipe | 65,536 | middle | 65,536 | 66.1% | 57.0% | +9.0% | +3.3% | +14.9% | 33 | 13 | 0.0042 |
| full | 262,144 | middle | 65,536 | 64.3% | 57.0% | +7.2% | +1.4% | +12.9% | 30 | 14 | 0.026 |
| upgraded | 65,536 | full | 262,144 | 62.4% | 64.3% | -1.8% | -6.3% | +2.8% | 11 | 15 | 0.57 |
| upgraded | 65,536 | bm25_recipe | 65,536 | 62.4% | 66.1% | -3.6% | -7.7% | +0.4% | 8 | 16 | 0.13 |
| middle | 65,536 | full | 262,144 | 57.0% | 64.3% | -7.2% | -12.9% | -1.4% | 14 | 30 | 0.026 |
| middle_128k | 131,072 | full | 262,144 | 65.2% | 64.3% | +0.9% | -3.8% | +5.7% | 15 | 13 | 0.85 |
| bm25_recipe | 65,536 | full | 262,144 | 66.1% | 64.3% | +1.8% | -2.6% | +6.4% | 15 | 11 | 0.56 |
| upgraded_128k | 131,072 | full | 262,144 | 68.3% | 64.3% | +4.1% | -0.4% | +8.7% | 17 | 8 | 0.11 |
