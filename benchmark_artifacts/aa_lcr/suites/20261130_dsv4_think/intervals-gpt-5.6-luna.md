# AA-LCR suite 20261130_dsv4_think, graded by gpt-5.6-luna: paired differences, 95% intervals from 10,000 resamples of the 30 document sets (seed 20261109). p: uncorrected two-sided randomization test, 100,000 swaps of the two runs' outcomes by document set (seed 20261113). Gap recovered: (run − middle) / (full − middle) at the run's window

| condition | window | baseline | baseline window | accuracy | baseline accuracy | difference | 95% low | 95% high | gained | lost | p | reference | gap recovered | gap recovered 95% low | gap recovered 95% high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| upgraded | 65,536 | middle | 65,536 | 78.0% | 54.0% | +24.0% | +14.5% | +34.0% | 29 | 5 | 0.00033 | full | 92% |  |  |
| position | 65,536 | middle | 65,536 | 62.0% | 54.0% | +8.0% | -5.2% | +22.2% | 21 | 13 | 0.33 | full | 31% |  |  |
| upgraded_32k | 32,768 | middle_32k | 32,768 | 75.0% | 30.0% | +45.0% | +32.3% | +56.9% | 47 | 2 | 1e-05 | full | 90% | 74% | 110% |
| upgraded_80k | 81,920 | middle_80k | 81,920 | 77.0% | 62.0% | +15.0% | +4.9% | +25.3% | 24 | 9 | 0.018 | full | 83% |  |  |
| position_recipe | 65,536 | middle | 65,536 | 67.0% | 54.0% | +13.0% | -2.0% | +26.6% | 25 | 12 | 0.13 | full | 50% |  |  |
| bm25_recipe | 65,536 | middle | 65,536 | 75.0% | 54.0% | +21.0% | +11.5% | +30.3% | 28 | 7 | 0.001 | full | 81% |  |  |
| no_context | 65,536 | middle | 65,536 | 2.0% | 54.0% | -52.0% | -62.1% | -42.6% | 0 | 52 | 1e-05 | full | -200% |  |  |
| middle_repeat2 | 65,536 | middle | 65,536 | 53.0% | 54.0% | -1.0% | -6.9% | +5.0% | 5 | 6 | 1 | full | -4% |  |  |
| middle_repeat3 | 65,536 | middle | 65,536 | 56.0% | 54.0% | +2.0% | -2.9% | +6.8% | 5 | 3 | 0.69 | full | 8% |  |  |
| upgraded_repeat2 | 65,536 | middle | 65,536 | 79.0% | 54.0% | +25.0% | +14.3% | +34.4% | 31 | 6 | 0.00065 | full | 96% |  |  |
| upgraded_repeat3 | 65,536 | middle | 65,536 | 76.0% | 54.0% | +22.0% | +9.1% | +33.3% | 30 | 8 | 0.0068 | full | 85% |  |  |
| full | 262,144 | middle | 65,536 | 80.0% | 54.0% | +26.0% | +15.3% | +36.8% | 32 | 6 | 0.0003 |  |  |  |  |
| upgraded | 65,536 | position | 65,536 | 78.0% | 62.0% | +16.0% | +5.0% | +26.7% | 21 | 5 | 0.02 |  |  |  |  |
| upgraded | 65,536 | full | 262,144 | 78.0% | 80.0% | -2.0% | -10.0% | +6.0% | 7 | 9 | 0.81 |  |  |  |  |
| position_recipe | 65,536 | position | 65,536 | 67.0% | 62.0% | +5.0% | -4.2% | +14.2% | 9 | 4 | 0.5 |  |  |  |  |
| bm25_recipe | 65,536 | position_recipe | 65,536 | 75.0% | 67.0% | +8.0% | -1.9% | +18.6% | 15 | 7 | 0.21 |  |  |  |  |
| upgraded | 65,536 | position_recipe | 65,536 | 78.0% | 67.0% | +11.0% | +0.7% | +22.7% | 19 | 8 | 0.09 |  |  |  |  |
| upgraded | 65,536 | bm25_recipe | 65,536 | 78.0% | 75.0% | +3.0% | -2.8% | +9.3% | 9 | 6 | 0.51 |  |  |  |  |
| middle | 65,536 | full | 262,144 | 54.0% | 80.0% | -26.0% | -36.8% | -15.3% | 6 | 32 | 0.0003 |  |  |  |  |
| middle_32k | 32,768 | full | 262,144 | 30.0% | 80.0% | -50.0% | -63.5% | -34.7% | 6 | 56 | 1e-05 |  |  |  |  |
| middle_80k | 81,920 | full | 262,144 | 62.0% | 80.0% | -18.0% | -30.2% | -6.5% | 9 | 27 | 0.01 |  |  |  |  |
| bm25_recipe | 65,536 | full | 262,144 | 75.0% | 80.0% | -5.0% | -12.7% | +2.2% | 4 | 9 | 0.3 |  |  |  |  |
| upgraded_32k | 32,768 | full | 262,144 | 75.0% | 80.0% | -5.0% | -14.1% | +4.2% | 7 | 12 | 0.43 |  |  |  |  |
| upgraded_80k | 81,920 | full | 262,144 | 77.0% | 80.0% | -3.0% | -10.7% | +3.9% | 6 | 9 | 0.59 |  |  |  |  |
