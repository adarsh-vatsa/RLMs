# MRCR v2 suite 20261130_dsv4, 4 conversations: paired differences in exact match, 95% intervals from 10,000 resamples of the questions within each conversation (seed 20261109). p: uncorrected two-sided randomization test, 100,000 swaps of the two runs' outcomes by question (seed 20261113). Gap recovered: (run − middle) / (oracle − middle) at the run's window

| condition | window | baseline | baseline window | exact match | baseline exact match | difference | 95% low | 95% high | gained | lost | p | reference | gap recovered | gap recovered 95% low | gap recovered 95% high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| upgraded_128k | 131,072 | middle_128k | 131,072 | 31.7% | 19.2% | +12.5% | +5.0% | +20.8% | 21 | 6 | 0.0059 | oracle_128k | 75% |  |  |
| oracle_128k | 131,072 | middle_128k | 131,072 | 35.8% | 19.2% | +16.7% | +8.3% | +25.0% | 27 | 7 | 0.00084 |  |  |  |  |
| bm25_recipe_128k | 131,072 | middle_128k | 131,072 | 28.3% | 19.2% | +9.2% | +0.8% | +17.5% | 20 | 9 | 0.061 | oracle_128k | 55% |  |  |
| upgraded_64k | 65,536 | middle_64k | 65,536 | 30.0% | 10.8% | +19.2% | +10.0% | +28.3% | 30 | 7 | 0.00021 | oracle_64k | 85% | 52% | 132% |
| oracle_64k | 65,536 | middle_64k | 65,536 | 33.3% | 10.8% | +22.5% | +13.3% | +31.7% | 34 | 7 | 2e-05 |  |  |  |  |
| upgraded_32k | 32,768 | middle_32k | 32,768 | 24.2% | 9.2% | +15.0% | +6.7% | +23.3% | 24 | 6 | 0.0014 |  |  |  |  |
| oracle_64k | 65,536 | upgraded_64k | 65,536 | 33.3% | 30.0% | +3.3% | -5.0% | +11.7% | 16 | 12 | 0.57 |  |  |  |  |
| oracle_128k | 131,072 | upgraded_128k | 131,072 | 35.8% | 31.7% | +4.2% | -2.5% | +10.8% | 11 | 6 | 0.33 |  |  |  |  |
| upgraded_128k | 131,072 | bm25_recipe_128k | 131,072 | 31.7% | 28.3% | +3.3% | -4.2% | +10.8% | 14 | 10 | 0.54 |  |  |  |  |
