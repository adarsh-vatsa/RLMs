# MRCR v2 suite 20261130_dsv4

| condition | policy | window | questions | prompt kept | input tokens | exact match | MRCR score | correct | gained vs middle | lost vs middle | p vs middle | exact match at 130K | exact match at 262K | exact match at 522K | exact match at 1.04M | prefix compliance | output tokens | output limit hit | retried requests | generation s/question | retrieval + packing s/question | embedding minutes | run minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| middle_128k | truncation: middle | 131,072 | 120/120 | 46% | 126,976 | 19.2% | 0.224 | 23/120 |  |  |  | 33% | 27% | 10% | 7% | 100% | 404 | 0 | 0 | 4.7 |  |  | 14 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 120/120 | 46% | 126,956 | 31.7% | 0.342 | 38/120 | 21 | 6 | 0.006 | 37% | 33% | 33% | 23% | 100% | 389 | 0 | 0 | 9.6 | 3.1 | 1 | 28 |
| oracle_128k | oracle: fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 120/120 | 46% | 126,954 | 35.8% | 0.380 | 43/120 | 27 | 7 | 0.001 | 43% | 27% | 40% | 33% | 100% | 394 | 0 | 0 | 9.6 | 3.0 | 1 | 28 |
| bm25_recipe_128k | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 120/120 | 46% | 126,956 | 28.3% | 0.309 | 34/120 | 20 | 9 | 0.061 | 40% | 20% | 27% | 27% | 100% | 393 | 0 | 0 | 9.6 | 3.3 | 0 | 28 |
| middle_64k | truncation: middle | 65,536 | 120/120 | 22% | 61,440 | 10.8% | 0.130 | 13/120 |  |  |  | 23% | 13% | 7% | 0% | 100% | 404 | 0 | 0 | 4.0 |  |  | 13 |
| upgraded_64k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 120/120 | 22% | 61,411 | 30.0% | 0.325 | 36/120 | 30 | 7 | 0.000 | 43% | 27% | 40% | 10% | 100% | 404 | 0 | 0 | 6.4 | 4.2 | 1 | 24 |
| oracle_64k | oracle: fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 120/120 | 22% | 61,416 | 33.3% | 0.364 | 40/120 | 34 | 7 | 0.000 | 37% | 33% | 37% | 27% | 100% | 387 | 0 | 0 | 6.2 | 4.2 | 1 | 24 |
| middle_32k | truncation: middle | 32,768 | 120/120 | 10% | 28,672 | 9.2% | 0.115 | 11/120 |  |  |  | 17% | 17% | 3% | 0% | 100% | 379 | 0 | 0 | 3.5 |  |  | 11 |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | 120/120 | 10% | 28,643 | 24.2% | 0.265 | 29/120 | 24 | 6 | 0.001 | 17% | 37% | 27% | 17% | 100% | 408 | 0 | 0 | 4.7 | 2.7 | 1 | 18 |
