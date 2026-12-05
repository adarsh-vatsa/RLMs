# AA-LCR suite 20261130_dsv4, graded by DeepSeek-V4-Flash-0731

| condition | policy | window | prompt kept | input tokens | documents covered | questions missing a document | accuracy | correct | gained vs middle | lost vs middle | p vs middle | output tokens | output limit hit | retried requests | generation s/question | retrieval + packing s/question | embedding minutes | run minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | full prompt | 262,144 | 100% | 95,402 |  |  | 46.0% | 46/100 |  |  |  | 195 | 0 | 0 | 3.3 |  |  | 6 |
| middle | truncation: middle | 65,536 | 66% | 61,440 |  |  | 32.0% | 32/100 |  |  |  | 262 | 2 | 0 | 4.2 |  |  | 8 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 66% | 61,399 | 100% | 0 | 43.0% | 43/100 | 19 | 8 | 0.052 | 298 | 3 | 0 | 5.4 | 0.8 | 1 | 12 |
| position | position | 65,536 | 63% | 58,968 | 86% | 54 | 32.0% | 32/100 | 13 | 13 | 1.000 | 270 | 2 | 0 | 3.3 | 0.2 |  | 6 |
| position_recipe | position, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 66% | 61,406 | 100% | 0 | 37.0% | 37/100 | 14 | 9 | 0.405 | 192 | 0 | 0 | 3.5 | 0.8 |  | 8 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 66% | 61,402 | 100% | 0 | 38.0% | 38/100 | 15 | 9 | 0.307 | 200 | 0 | 0 | 4.6 | 0.8 |  | 10 |
| no_context | no context | 65,536 | 0% | 74 |  |  | 1.0% | 1/100 | 0 | 31 | 0.000 | 54 | 0 | 0 | 0.5 |  |  | 1 |
| middle_repeat2 | truncation: middle | 65,536 | 66% | 61,440 |  |  | 29.0% | 29/100 | 5 | 8 | 0.581 | 250 | 2 | 0 | 4.1 |  |  | 8 |
| middle_repeat3 | truncation: middle | 65,536 | 66% | 61,440 |  |  | 33.0% | 33/100 | 7 | 6 | 1.000 | 191 | 0 | 0 | 3.6 |  |  | 7 |
| upgraded_repeat2 | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 66% | 61,399 | 100% | 0 | 41.0% | 41/100 | 18 | 9 | 0.122 | 272 | 2 | 0 | 5.2 | 0.8 | 1 | 12 |
| upgraded_repeat3 | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 66% | 61,399 | 100% | 0 | 44.0% | 44/100 | 20 | 8 | 0.036 | 212 | 0 | 0 | 4.7 | 0.8 | 1 | 11 |
| middle_32k | truncation: middle | 32,768 | 31% | 28,672 |  |  | 17.0% | 17/100 |  |  |  | 210 | 1 | 0 | 2.7 |  |  | 5 |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | 31% | 28,636 | 98% | 6 | 38.0% | 38/100 | 27 | 6 | 0.000 | 224 | 1 | 0 | 3.2 | 0.8 | 1 | 8 |
| middle_80k | truncation: middle | 81,920 | 82% | 77,216 |  |  | 40.0% | 40/100 |  |  |  | 195 | 0 | 0 | 4.1 |  |  | 8 |
| upgraded_80k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 81,920 | 82% | 77,187 | 88% | 12 | 44.0% | 44/100 | 15 | 11 | 0.557 | 264 | 2 | 0 | 5.6 | 0.8 | 1 | 12 |
