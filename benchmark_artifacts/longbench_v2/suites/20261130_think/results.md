# LongBench-v2 suite 20261130_think

| condition | policy | window | questions | prompt kept | input tokens | accuracy | correct | gained vs middle | lost vs middle | p vs middle | invalid answers | reasoning tokens | output limit hit | retried requests | generation s/question | retrieval + packing s/question | embedding minutes | run minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | full prompt | 262,144 | 221 | 100% | 137,165 | 59.7% | 132/221 |  |  |  | 5 | 4,203 | 5 | 0 | 41.0 |  |  | 157 |
| middle | truncation: middle | 65,536 | 221 | 54% | 65,528 | 45.2% | 100/221 |  |  |  | 7 | 5,019 | 7 | 0 | 37.9 |  |  | 146 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 221 | 54% | 65,500 | 57.5% | 127/221 | 42 | 15 | 0.000 | 5 | 4,252 | 5 | 0 | 32.5 | 1.3 | 9 | 136 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 221 | 54% | 65,503 | 56.1% | 124/221 | 39 | 15 | 0.001 | 4 | 3,571 | 4 | 0 | 27.7 | 1.4 |  | 110 |
| no_context | no context | 65,536 | 221 | 0% | 372 | 29.4% | 65/221 | 23 | 58 | 0.000 | 8 | 5,098 | 8 | 0 | 30.5 |  |  | 117 |
| middle_32k | truncation: middle | 32,768 | 221 | 27% | 32,760 | 45.2% | 100/221 |  |  |  | 4 | 4,049 | 4 | 0 | 27.2 |  |  | 106 |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | 221 | 27% | 32,731 | 51.6% | 114/221 | 44 | 30 | 0.130 | 5 | 4,185 | 5 | 0 | 28.2 | 1.1 | 9 | 119 |
| middle_128k | truncation: middle | 131,072 | 221 | 89% | 114,262 | 56.1% | 124/221 |  |  |  | 4 | 3,934 | 4 | 0 | 35.9 |  |  | 139 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 221 | 89% | 114,250 | 56.6% | 125/221 | 11 | 10 | 1.000 | 6 | 4,562 | 6 | 0 | 41.0 | 0.8 | 6 | 162 |
