# AA-LCR suite 20261130_think, graded by gpt-5.6-luna: each run against middle truncation at its window, leaving out the questions on which either answer reached the output cap; intervals and p as in intervals-gpt-5.6-luna

| condition | window | baseline | baseline window | questions | accuracy | baseline accuracy | difference | 95% low | 95% high | gained | lost | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| upgraded | 65,536 | middle | 65,536 | 99 | 65.7% | 38.4% | +27.3% | +15.2% | +38.9% | 30 | 3 | 0.00083 |
| position | 65,536 | middle | 65,536 | 99 | 49.5% | 38.4% | +11.1% | -1.1% | +24.2% | 22 | 11 | 0.15 |
| position_recipe | 65,536 | middle | 65,536 | 99 | 54.5% | 38.4% | +16.2% | +3.2% | +27.9% | 26 | 10 | 0.034 |
| bm25_recipe | 65,536 | middle | 65,536 | 99 | 62.6% | 38.4% | +24.2% | +12.9% | +36.6% | 29 | 5 | 0.0012 |
| no_context | 65,536 | middle | 65,536 | 99 | 3.0% | 38.4% | -35.4% | -45.4% | -25.3% | 3 | 38 | 3e-05 |
| middle_repeat2 | 65,536 | middle | 65,536 | 99 | 41.4% | 38.4% | +3.0% | -4.0% | +10.2% | 7 | 4 | 0.59 |
| middle_repeat3 | 65,536 | middle | 65,536 | 97 | 40.2% | 39.2% | +1.0% | -3.8% | +7.3% | 4 | 3 | 1 |
| upgraded_repeat2 | 65,536 | middle | 65,536 | 99 | 68.7% | 38.4% | +30.3% | +19.0% | +42.1% | 34 | 4 | 0.0002 |
| upgraded_repeat3 | 65,536 | middle | 65,536 | 99 | 71.7% | 38.4% | +33.3% | +21.6% | +44.3% | 35 | 2 | 6e-05 |
| upgraded_32k | 32,768 | middle_32k | 32,768 | 100 | 60.0% | 21.0% | +39.0% | +26.7% | +51.5% | 43 | 4 | 4e-05 |
| upgraded_80k | 81,920 | middle_80k | 81,920 | 99 | 72.7% | 50.5% | +22.2% | +13.0% | +32.3% | 28 | 6 | 0.00034 |
