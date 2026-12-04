# LongBench-v2 suite 20261130_dsv4_think

| condition | policy | window | questions | prompt kept | input tokens | accuracy | correct | gained vs middle | lost vs middle | p vs middle | invalid answers | reasoning tokens | output limit hit | retried requests | generation s/question | retrieval + packing s/question | embedding minutes | run minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | full prompt | 262,144 | 221 | 100% | 129,091 | 64.3% | 142/221 |  |  |  | 2 | 5,139 | 2 | 0 | 52.1 |  |  | 194 |
| middle | truncation: middle | 65,536 | 221 | 57% | 65,386 | 57.0% | 126/221 |  |  |  | 1 | 9,002 | 1 | 0 | 80.6 |  |  | 300 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 221 | 57% | 65,367 | 62.4% | 138/221 | 31 | 19 | 0.119 | 2 | 5,875 | 2 | 0 | 53.8 | 1.1 | 9 | 214 |
| middle_128k | truncation: middle | 131,072 | 221 | 91% | 111,369 | 65.2% | 144/221 |  |  |  | 0 | 5,515 | 0 | 0 | 53.4 |  |  | 200 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 221 | 91% | 111,360 | 68.3% | 151/221 | 17 | 10 | 0.248 | 1 | 5,756 | 1 | 0 | 55.4 | 0.6 | 5 | 214 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 221 | 57% | 65,365 | 66.1% | 146/221 | 33 | 13 | 0.005 | 0 | 4,867 | 0 | 0 | 44.9 | 1.2 |  | 173 |
| middle_32k | truncation: middle | 32,768 | 221 | 29% | 32,760 | 48.0% | 106/221 |  |  |  | 3 | 10,411 | 3 | 0 | 90.6 |  |  | 336 |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | 221 | 29% | 32,735 | 66.1% | 146/221 | 53 | 13 | 0.000 | 0 | 5,726 | 0 | 0 | 50.5 | 1.0 | 9 | 201 |
| no_context | no context | 65,536 | 221 | 0% | 352 | 42.1% | 93/221 | 26 | 59 | 0.000 | 0 | 7,869 | 0 | 0 | 66.5 |  |  | 246 |
