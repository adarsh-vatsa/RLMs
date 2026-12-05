# LongBench-v2 suite 20261130_dsv4: paired differences, 95% intervals from 10,000 resamples of the 194 documents (seed 20261109). p: uncorrected two-sided randomization test, 100,000 swaps of the two runs' outcomes by document (seed 20261113)

| condition | window | baseline | baseline window | accuracy | baseline accuracy | difference | 95% low | 95% high | gained | lost | p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| upgraded | 65,536 | middle | 65,536 | 46.6% | 40.7% | +5.9% | +0.0% | +11.5% | 27 | 14 | 0.06 |
| bm25_recipe | 65,536 | middle | 65,536 | 47.1% | 40.7% | +6.3% | +0.9% | +12.1% | 28 | 14 | 0.038 |
| no_context | 65,536 | middle | 65,536 | 33.0% | 40.7% | -7.7% | -15.2% | +0.0% | 34 | 51 | 0.07 |
| upgraded_32k | 32,768 | middle_32k | 32,768 | 44.3% | 40.3% | +4.1% | -2.7% | +11.1% | 33 | 24 | 0.31 |
| upgraded_128k | 131,072 | middle_128k | 131,072 | 47.1% | 43.0% | +4.1% | +0.0% | +8.3% | 16 | 7 | 0.092 |
| full | 262,144 | middle | 65,536 | 44.3% | 40.7% | +3.6% | -0.9% | +8.4% | 19 | 11 | 0.18 |
| upgraded | 65,536 | full | 262,144 | 46.6% | 44.3% | +2.3% | -1.8% | +6.3% | 13 | 8 | 0.38 |
| upgraded | 65,536 | bm25_recipe | 65,536 | 46.6% | 47.1% | -0.5% | -4.6% | +3.9% | 9 | 10 | 1 |
| middle | 65,536 | full | 262,144 | 40.7% | 44.3% | -3.6% | -8.4% | +0.9% | 11 | 19 | 0.18 |
| middle_32k | 32,768 | full | 262,144 | 40.3% | 44.3% | -4.1% | -9.6% | +1.4% | 15 | 24 | 0.2 |
| middle_128k | 131,072 | full | 262,144 | 43.0% | 44.3% | -1.4% | -4.6% | +1.8% | 6 | 9 | 0.58 |
| bm25_recipe | 65,536 | full | 262,144 | 47.1% | 44.3% | +2.7% | -1.9% | +7.4% | 17 | 11 | 0.34 |
| upgraded_32k | 32,768 | full | 262,144 | 44.3% | 44.3% | +0.0% | -5.4% | +5.5% | 17 | 17 | 1 |
| upgraded_128k | 131,072 | full | 262,144 | 47.1% | 44.3% | +2.7% | -0.9% | +6.5% | 13 | 7 | 0.24 |
