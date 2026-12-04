# MRCR v2 suite 20261130_dsv4_think: visibility

| condition | policy | window | questions | exact match | target visible | all needles visible | exact match given target visible | oracle exact match where target visible | exact match given target hidden | exact match given all needles visible | target visible at 130K | target visible at 262K | target visible at 522K | target visible at 1.04M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| middle_128k | truncation: middle | 131,072 | 120 | 21.7% | 43% | 26% | 50.0% | 59.6% | 0.0% | 48.4% | 97% | 53% | 13% | 10% |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 120 | 50.0% | 90% | 79% | 55.6% | 55.6% | 0.0% | 53.7% | 100% | 97% | 97% | 67% |
| oracle_128k | oracle: fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 120 | 56.7% | 100% | 100% | 56.7% | 56.7% |  | 56.7% | 100% | 100% | 100% | 100% |
| bm25_recipe_128k | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 120 | 59.2% | 98% | 95% | 60.2% | 56.8% | 0.0% | 60.5% | 100% | 100% | 97% | 97% |
| middle_64k | truncation: middle | 65,536 | 120 | 10.8% | 19% | 1% | 56.5% | 73.9% | 0.0% | 100.0% | 43% | 27% | 7% | 0% |
| upgraded_64k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 120 | 45.0% | 72% | 42% | 62.8% | 64.0% | 0.0% | 70.0% | 97% | 70% | 77% | 43% |
| oracle_64k | oracle: fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 120 | 66.7% | 100% | 100% | 66.7% | 66.7% |  | 66.7% | 100% | 100% | 100% | 100% |
| middle_32k | truncation: middle | 32,768 | 120 | 7.5% | 9% | 0% | 81.8% |  | 0.0% |  | 17% | 17% | 3% | 0% |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | 120 | 28.3% | 48% | 10% | 59.6% |  | 0.0% | 66.7% | 53% | 57% | 60% | 20% |
