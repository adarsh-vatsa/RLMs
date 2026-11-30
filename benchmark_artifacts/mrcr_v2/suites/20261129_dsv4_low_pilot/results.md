# MRCR v2 suite 20261129_dsv4_low_pilot

| condition | policy | window | questions | prompt kept | input tokens | exact match | MRCR score | correct | gained vs middle | lost vs middle | p vs middle | exact match at 130K | exact match at 262K | exact match at 522K | exact match at 1.04M | prefix compliance | output tokens | reasoning tokens | output limit hit | retried requests | generation s/question | retrieval + packing s/question | embedding minutes | run minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| middle_128k | truncation: middle | 131,072 | 12/12 | 46% | 126,976 | 16.7% | 0.182 | 2/12 |  |  |  | 33% | 33% | 0% | 0% | 100% | 5,028 | 4,754 | 0 | 0 | 47.0 |  |  | 10 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 12/12 | 46% | 126,956 | 16.7% | 0.278 | 2/12 | 1 | 1 | 1.000 | 33% | 0% | 0% | 33% | 100% | 1,447 | 1,072 | 0 | 0 | 19.4 | 3.1 | 1 | 5 |
