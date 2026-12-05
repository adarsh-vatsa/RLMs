# MRCR v2 suite 20261130_dsv4: visibility

| condition | policy | window | questions | exact match | target visible | all needles visible | exact match given target visible | oracle exact match where target visible | exact match given target hidden | exact match given all needles visible | target visible at 130K | target visible at 262K | target visible at 522K | target visible at 1.04M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| middle_128k | truncation: middle | 131,072 | 120 | 19.2% | 43% | 26% | 44.2% | 40.4% | 0.0% | 35.5% | 97% | 53% | 13% | 10% |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 120 | 31.7% | 90% | 79% | 35.2% | 35.2% | 0.0% | 32.6% | 100% | 97% | 97% | 67% |
| oracle_128k | oracle: fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 120 | 35.8% | 100% | 100% | 35.8% | 35.8% |  | 35.8% | 100% | 100% | 100% | 100% |
| bm25_recipe_128k | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 120 | 28.3% | 98% | 95% | 28.8% | 35.6% | 0.0% | 28.9% | 100% | 100% | 97% | 97% |
| middle_64k | truncation: middle | 65,536 | 120 | 10.8% | 19% | 1% | 56.5% | 30.4% | 0.0% | 0.0% | 43% | 27% | 7% | 0% |
| upgraded_64k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 120 | 30.0% | 72% | 42% | 41.9% | 31.4% | 0.0% | 36.0% | 97% | 70% | 77% | 43% |
| oracle_64k | oracle: fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 120 | 33.3% | 100% | 100% | 33.3% | 33.3% |  | 33.3% | 100% | 100% | 100% | 100% |
| middle_32k | truncation: middle | 32,768 | 120 | 9.2% | 9% | 0% | 100.0% |  | 0.0% |  | 17% | 17% | 3% | 0% |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | 120 | 24.2% | 48% | 10% | 50.9% |  | 0.0% | 25.0% | 53% | 57% | 60% | 20% |
