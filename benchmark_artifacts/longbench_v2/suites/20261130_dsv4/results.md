# LongBench-v2 suite 20261130_dsv4

| condition | policy | window | questions | prompt kept | input tokens | accuracy | correct | gained vs middle | lost vs middle | p vs middle | invalid answers | retried requests | generation s/question | retrieval + packing s/question | embedding minutes | run minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | full prompt | 262,144 | 221 | 100% | 129,091 | 44.3% | 98/221 |  |  |  | 0 | 0 | 7.1 |  |  | 28 |
| middle | truncation: middle | 65,536 | 221 | 57% | 65,386 | 40.7% | 90/221 |  |  |  | 0 | 0 | 3.2 |  |  | 15 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 221 | 57% | 65,367 | 46.6% | 103/221 | 27 | 14 | 0.060 | 0 | 0 | 3.2 | 1.2 | 9 | 27 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 221 | 57% | 65,365 | 47.1% | 104/221 | 28 | 14 | 0.044 | 0 | 0 | 3.2 | 1.2 |  | 19 |
| no_context | no context | 65,536 | 221 | 0% | 352 | 33.0% | 73/221 | 34 | 51 | 0.082 | 0 | 0 | 0.1 |  |  | 1 |
| middle_32k | truncation: middle | 32,768 | 221 | 29% | 32,760 | 40.3% | 89/221 |  |  |  | 0 | 0 | 1.5 |  |  | 8 |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | 221 | 29% | 32,735 | 44.3% | 98/221 | 33 | 24 | 0.289 | 0 | 0 | 1.6 | 1.1 | 9 | 21 |
| middle_128k | truncation: middle | 131,072 | 221 | 91% | 111,369 | 43.0% | 95/221 |  |  |  | 0 | 0 | 5.8 |  |  | 24 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 221 | 91% | 111,360 | 47.1% | 104/221 | 16 | 7 | 0.093 | 0 | 0 | 5.8 | 0.6 | 5 | 31 |
