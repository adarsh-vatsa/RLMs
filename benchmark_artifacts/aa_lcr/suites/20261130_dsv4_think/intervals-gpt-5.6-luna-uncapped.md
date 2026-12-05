# AA-LCR suite 20261130_dsv4_think, graded by gpt-5.6-luna: each run against middle truncation at its window, leaving out the questions on which either answer reached the output cap; intervals and p as in intervals-gpt-5.6-luna

| condition | window | baseline | baseline window | questions | accuracy | baseline accuracy | difference | 95% low | 95% high | gained | lost | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| upgraded | 65,536 | middle | 65,536 | 100 | 78.0% | 54.0% | +24.0% | +14.5% | +34.0% | 29 | 5 | 0.00033 |
| position | 65,536 | middle | 65,536 | 100 | 62.0% | 54.0% | +8.0% | -5.2% | +22.2% | 21 | 13 | 0.33 |
| upgraded_32k | 32,768 | middle_32k | 32,768 | 100 | 75.0% | 30.0% | +45.0% | +32.3% | +56.9% | 47 | 2 | 1e-05 |
| upgraded_80k | 81,920 | middle_80k | 81,920 | 100 | 77.0% | 62.0% | +15.0% | +4.9% | +25.3% | 24 | 9 | 0.018 |
| position_recipe | 65,536 | middle | 65,536 | 100 | 67.0% | 54.0% | +13.0% | -2.0% | +26.6% | 25 | 12 | 0.13 |
| bm25_recipe | 65,536 | middle | 65,536 | 100 | 75.0% | 54.0% | +21.0% | +11.5% | +30.3% | 28 | 7 | 0.001 |
| no_context | 65,536 | middle | 65,536 | 100 | 2.0% | 54.0% | -52.0% | -62.1% | -42.6% | 0 | 52 | 1e-05 |
| middle_repeat2 | 65,536 | middle | 65,536 | 100 | 53.0% | 54.0% | -1.0% | -6.9% | +5.0% | 5 | 6 | 1 |
| middle_repeat3 | 65,536 | middle | 65,536 | 100 | 56.0% | 54.0% | +2.0% | -2.9% | +6.8% | 5 | 3 | 0.69 |
| upgraded_repeat2 | 65,536 | middle | 65,536 | 100 | 79.0% | 54.0% | +25.0% | +14.3% | +34.4% | 31 | 6 | 0.00065 |
| upgraded_repeat3 | 65,536 | middle | 65,536 | 100 | 76.0% | 54.0% | +22.0% | +9.1% | +33.3% | 30 | 8 | 0.0068 |
