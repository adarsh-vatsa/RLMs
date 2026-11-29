# MRCR v2 suite 20261130_think: visibility

| condition | policy | window | questions | exact match | target visible | all needles visible | exact match given target visible | oracle exact match where target visible | exact match given target hidden | exact match given all needles visible | target visible at 133K | target visible at 267K | target visible at 533K | target visible at 1.06M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| middle_128k | truncation: middle | 131,072 | 120 | 32.5% | 42% | 22% | 78.0% | 82.0% | 0.0% | 85.2% | 90% | 53% | 13% | 10% |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 120 | 65.8% | 89% | 77% | 73.8% | 76.6% | 0.0% | 76.1% | 100% | 97% | 93% | 67% |
| oracle_128k | oracle: fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 120 | 76.7% | 100% | 100% | 76.7% | 76.7% |  | 76.7% | 100% | 100% | 100% | 100% |
| bm25_recipe_128k | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 120 | 75.8% | 98% | 93% | 77.1% | 76.3% | 0.0% | 76.8% | 100% | 100% | 97% | 97% |
| middle_64k | truncation: middle | 65,536 | 120 | 13.3% | 18% | 1% | 76.2% | 81.0% | 0.0% | 100.0% | 37% | 27% | 7% | 0% |
| upgraded_64k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 120 | 52.5% | 71% | 41% | 74.1% | 84.7% | 0.0% | 85.7% | 97% | 70% | 73% | 43% |
| oracle_64k | oracle: fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 120 | 85.0% | 100% | 100% | 85.0% | 85.0% |  | 85.0% | 100% | 100% | 100% | 100% |
| middle_32k | truncation: middle | 32,768 | 120 | 5.8% | 9% | 0% | 63.6% |  | 0.0% |  | 17% | 17% | 3% | 0% |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | 120 | 36.7% | 48% | 9% | 77.2% |  | 0.0% | 100.0% | 53% | 57% | 60% | 20% |
