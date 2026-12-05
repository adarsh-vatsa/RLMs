# AA-LCR suite 20261130_dsv4, graded by gpt-5.6-luna: paired differences, 95% intervals from 10,000 resamples of the 30 document sets (seed 20261109). p: uncorrected two-sided randomization test, 100,000 swaps of the two runs' outcomes by document set (seed 20261113). Gap recovered: (run − middle) / (full − middle) at the run's window

| condition | window | baseline | baseline window | accuracy | baseline accuracy | difference | 95% low | 95% high | gained | lost | p | reference | gap recovered | gap recovered 95% low | gap recovered 95% high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| upgraded | 65,536 | middle | 65,536 | 43.0% | 33.0% | +10.0% | +0.0% | +20.9% | 18 | 8 | 0.087 | full | 111% |  |  |
| position | 65,536 | middle | 65,536 | 34.0% | 33.0% | +1.0% | -8.6% | +10.6% | 14 | 13 | 1 | full | 11% |  |  |
| position_recipe | 65,536 | middle | 65,536 | 36.0% | 33.0% | +3.0% | -6.4% | +12.8% | 13 | 10 | 0.68 | full | 33% |  |  |
| bm25_recipe | 65,536 | middle | 65,536 | 38.0% | 33.0% | +5.0% | -3.8% | +14.1% | 14 | 9 | 0.39 | full | 56% |  |  |
| no_context | 65,536 | middle | 65,536 | 2.0% | 33.0% | -31.0% | -42.3% | -20.8% | 0 | 31 | 1e-05 | full | -344% |  |  |
| middle_repeat2 | 65,536 | middle | 65,536 | 31.0% | 33.0% | -2.0% | -7.5% | +4.5% | 5 | 7 | 0.75 | full | -22% |  |  |
| middle_repeat3 | 65,536 | middle | 65,536 | 33.0% | 33.0% | +0.0% | -5.0% | +6.3% | 5 | 5 | 1 | full | 0% |  |  |
| upgraded_repeat2 | 65,536 | middle | 65,536 | 43.0% | 33.0% | +10.0% | +1.6% | +21.4% | 18 | 8 | 0.06 | full | 111% |  |  |
| upgraded_repeat3 | 65,536 | middle | 65,536 | 40.0% | 33.0% | +7.0% | -3.9% | +20.5% | 18 | 11 | 0.31 | full | 78% |  |  |
| upgraded_32k | 32,768 | middle_32k | 32,768 | 39.0% | 17.0% | +22.0% | +12.2% | +31.5% | 28 | 6 | 0.00063 | full | 88% | 58% | 136% |
| upgraded_80k | 81,920 | middle_80k | 81,920 | 41.0% | 36.0% | +5.0% | -4.9% | +15.0% | 17 | 12 | 0.43 | full | 83% |  |  |
| full | 262,144 | middle | 65,536 | 42.0% | 33.0% | +9.0% | +0.0% | +20.2% | 17 | 8 | 0.12 |  |  |  |  |
| upgraded | 65,536 | position | 65,536 | 43.0% | 34.0% | +9.0% | +0.0% | +19.3% | 20 | 11 | 0.11 |  |  |  |  |
| upgraded | 65,536 | full | 262,144 | 43.0% | 42.0% | +1.0% | -9.1% | +9.8% | 12 | 11 | 1 |  |  |  |  |
| position_recipe | 65,536 | position | 65,536 | 36.0% | 34.0% | +2.0% | -6.6% | +11.8% | 17 | 15 | 0.83 |  |  |  |  |
| bm25_recipe | 65,536 | position_recipe | 65,536 | 38.0% | 36.0% | +2.0% | -6.2% | +9.8% | 10 | 8 | 0.81 |  |  |  |  |
| upgraded | 65,536 | position_recipe | 65,536 | 43.0% | 36.0% | +7.0% | -1.1% | +15.8% | 14 | 7 | 0.17 |  |  |  |  |
| upgraded | 65,536 | bm25_recipe | 65,536 | 43.0% | 38.0% | +5.0% | -3.6% | +14.4% | 12 | 7 | 0.39 |  |  |  |  |
| middle | 65,536 | full | 262,144 | 33.0% | 42.0% | -9.0% | -20.2% | +0.0% | 8 | 17 | 0.12 |  |  |  |  |
| middle_32k | 32,768 | full | 262,144 | 17.0% | 42.0% | -25.0% | -37.4% | -13.9% | 4 | 29 | 0.00027 |  |  |  |  |
| middle_80k | 81,920 | full | 262,144 | 36.0% | 42.0% | -6.0% | -18.5% | +6.2% | 11 | 17 | 0.44 |  |  |  |  |
| bm25_recipe | 65,536 | full | 262,144 | 38.0% | 42.0% | -4.0% | -12.9% | +3.9% | 8 | 12 | 0.49 |  |  |  |  |
| upgraded_32k | 32,768 | full | 262,144 | 39.0% | 42.0% | -3.0% | -12.5% | +6.4% | 11 | 14 | 0.69 |  |  |  |  |
| upgraded_80k | 81,920 | full | 262,144 | 41.0% | 42.0% | -1.0% | -11.6% | +8.8% | 10 | 11 | 1 |  |  |  |  |
