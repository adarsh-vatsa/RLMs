# MRCR v2 suite 20261129_dsv4_high_pilot

| condition | policy | window | questions | prompt kept | input tokens | exact match | MRCR score | correct | gained vs middle | lost vs middle | p vs middle | exact match at 130K | exact match at 262K | exact match at 522K | exact match at 1.04M | prefix compliance | output tokens | reasoning tokens | output limit hit | retried requests | generation s/question | retrieval + packing s/question | embedding minutes | run minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| middle_128k | truncation: middle | 131,072 | 12/12 | 46% | 126,976 | 16.7% | 0.268 | 2/12 |  |  |  | 33% | 33% | 0% | 0% | 100% | 8,162 | 7,801 | 0 | 0 | 74.1 |  |  | 15 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 12/12 | 46% | 126,956 | 41.7% | 0.672 | 5/12 | 3 | 0 | 0.250 | 33% | 67% | 33% | 33% | 100% | 5,707 | 5,336 | 0 | 0 | 55.8 | 3.0 | 1 | 13 |
