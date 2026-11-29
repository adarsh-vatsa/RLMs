# MRCR v2 suite 20261130_think, 4 conversations: paired differences in exact match, 95% intervals from 10,000 resamples of the questions within each conversation (seed 20261109). p: uncorrected two-sided randomization test, 100,000 swaps of the two runs' outcomes by question (seed 20261113). Gap recovered: (run − middle) / (oracle − middle) at the run's window

| condition | window | baseline | baseline window | exact match | baseline exact match | difference | 95% low | 95% high | gained | lost | p | reference | gap recovered | gap recovered 95% low | gap recovered 95% high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| upgraded_128k | 131,072 | middle_128k | 131,072 | 65.8% | 32.5% | +33.3% | +24.2% | +42.5% | 44 | 4 | 1e-05 | oracle_128k | 75% | 60% | 92% |
| oracle_128k | 131,072 | middle_128k | 131,072 | 76.7% | 32.5% | +44.2% | +34.2% | +53.3% | 58 | 5 | 1e-05 |  |  |  |  |
| bm25_recipe_128k | 131,072 | middle_128k | 131,072 | 75.8% | 32.5% | +43.3% | +34.2% | +52.5% | 56 | 4 | 1e-05 | oracle_128k | 98% | 83% | 116% |
| upgraded_64k | 65,536 | middle_64k | 65,536 | 52.5% | 13.3% | +39.2% | +29.2% | +49.2% | 54 | 7 | 1e-05 | oracle_64k | 55% | 42% | 67% |
| oracle_64k | 65,536 | middle_64k | 65,536 | 85.0% | 13.3% | +71.7% | +62.5% | +80.0% | 89 | 3 | 1e-05 |  |  |  |  |
| upgraded_32k | 32,768 | middle_32k | 32,768 | 36.7% | 5.8% | +30.8% | +21.7% | +40.0% | 39 | 2 | 1e-05 |  |  |  |  |
| oracle_64k | 65,536 | upgraded_64k | 65,536 | 85.0% | 52.5% | +32.5% | +23.3% | +42.5% | 46 | 7 | 1e-05 |  |  |  |  |
| oracle_128k | 131,072 | upgraded_128k | 131,072 | 76.7% | 65.8% | +10.8% | +3.3% | +18.3% | 19 | 6 | 0.014 |  |  |  |  |
| upgraded_128k | 131,072 | bm25_recipe_128k | 131,072 | 65.8% | 75.8% | -10.0% | -17.5% | -1.7% | 7 | 19 | 0.029 |  |  |  |  |
