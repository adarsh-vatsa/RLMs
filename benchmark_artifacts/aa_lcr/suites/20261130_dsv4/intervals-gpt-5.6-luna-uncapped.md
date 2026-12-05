# AA-LCR suite 20261130_dsv4, graded by gpt-5.6-luna: each run against middle truncation at its window, leaving out the questions on which either answer reached the output cap; intervals and p as in intervals-gpt-5.6-luna

| condition | window | baseline | baseline window | questions | accuracy | baseline accuracy | difference | 95% low | 95% high | gained | lost | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| upgraded | 65,536 | middle | 65,536 | 95 | 44.2% | 30.5% | +13.7% | +4.8% | +24.2% | 18 | 5 | 0.013 |
| position | 65,536 | middle | 65,536 | 96 | 34.4% | 32.3% | +2.1% | -8.1% | +12.2% | 14 | 12 | 0.84 |
| position_recipe | 65,536 | middle | 65,536 | 98 | 36.7% | 32.7% | +4.1% | -5.3% | +13.9% | 13 | 9 | 0.53 |
| bm25_recipe | 65,536 | middle | 65,536 | 98 | 38.8% | 32.7% | +6.1% | -3.0% | +15.4% | 14 | 8 | 0.29 |
| no_context | 65,536 | middle | 65,536 | 98 | 2.0% | 32.7% | -30.6% | -42.2% | -20.4% | 0 | 30 | 1e-05 |
| middle_repeat2 | 65,536 | middle | 65,536 | 96 | 30.2% | 32.3% | -2.1% | -7.8% | +4.7% | 4 | 6 | 0.75 |
| middle_repeat3 | 65,536 | middle | 65,536 | 98 | 33.7% | 32.7% | +1.0% | -3.8% | +7.1% | 5 | 4 | 1 |
| upgraded_repeat2 | 65,536 | middle | 65,536 | 96 | 43.8% | 31.2% | +12.5% | +3.1% | +25.0% | 18 | 6 | 0.023 |
| upgraded_repeat3 | 65,536 | middle | 65,536 | 98 | 40.8% | 32.7% | +8.2% | -2.9% | +21.7% | 18 | 10 | 0.23 |
| upgraded_32k | 32,768 | middle_32k | 32,768 | 98 | 38.8% | 17.3% | +21.4% | +11.4% | +31.0% | 27 | 6 | 0.0011 |
| upgraded_80k | 81,920 | middle_80k | 81,920 | 98 | 40.8% | 35.7% | +5.1% | -5.1% | +15.4% | 16 | 11 | 0.43 |
