# MRCR v2 suite 20261130_dsv4_think, 4 conversations: paired differences in exact match, 95% intervals from 10,000 resamples of the questions within each conversation (seed 20261109). p: uncorrected two-sided randomization test, 100,000 swaps of the two runs' outcomes by question (seed 20261113). Gap recovered: (run − middle) / (oracle − middle) at the run's window

| condition | window | baseline | baseline window | exact match | baseline exact match | difference | 95% low | 95% high | gained | lost | p | reference | gap recovered | gap recovered 95% low | gap recovered 95% high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| upgraded_128k | 131,072 | middle_128k | 131,072 | 50.0% | 21.7% | +28.3% | +17.5% | +39.2% | 46 | 12 | 1e-05 | oracle_128k | 81% | 51% | 114% |
| oracle_128k | 131,072 | middle_128k | 131,072 | 56.7% | 21.7% | +35.0% | +26.7% | +43.3% | 44 | 2 | 1e-05 |  |  |  |  |
| bm25_recipe_128k | 131,072 | middle_128k | 131,072 | 59.2% | 21.7% | +37.5% | +27.5% | +47.5% | 52 | 7 | 1e-05 | oracle_128k | 107% | 81% | 141% |
| upgraded_64k | 65,536 | middle_64k | 65,536 | 45.0% | 10.8% | +34.2% | +23.3% | +44.2% | 49 | 8 | 1e-05 | oracle_64k | 61% | 44% | 80% |
| oracle_64k | 65,536 | middle_64k | 65,536 | 66.7% | 10.8% | +55.8% | +45.8% | +65.8% | 72 | 5 | 1e-05 |  |  |  |  |
| upgraded_32k | 32,768 | middle_32k | 32,768 | 28.3% | 7.5% | +20.8% | +12.5% | +29.2% | 28 | 3 | 1e-05 |  |  |  |  |
| oracle_64k | 65,536 | upgraded_64k | 65,536 | 66.7% | 45.0% | +21.7% | +10.0% | +33.3% | 43 | 17 | 0.0012 |  |  |  |  |
| oracle_128k | 131,072 | upgraded_128k | 131,072 | 56.7% | 50.0% | +6.7% | -4.2% | +17.5% | 28 | 20 | 0.31 |  |  |  |  |
| upgraded_128k | 131,072 | bm25_recipe_128k | 131,072 | 50.0% | 59.2% | -9.2% | -19.2% | +0.8% | 14 | 25 | 0.11 |  |  |  |  |
