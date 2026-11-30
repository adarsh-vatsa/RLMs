# MRCR v2 suite 20261129_dsv4_high_pilot: visibility

| condition | policy | window | questions | exact match | target visible | all needles visible | exact match given target visible | oracle exact match where target visible | exact match given target hidden | exact match given all needles visible | target visible at 130K | target visible at 262K | target visible at 522K | target visible at 1.04M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| middle_128k | truncation: middle | 131,072 | 12 | 16.7% | 42% | 25% | 40.0% |  | 0.0% | 66.7% | 100% | 33% | 0% | 33% |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 12 | 41.7% | 92% | 75% | 45.5% |  | 0.0% | 44.4% | 100% | 100% | 100% | 67% |
