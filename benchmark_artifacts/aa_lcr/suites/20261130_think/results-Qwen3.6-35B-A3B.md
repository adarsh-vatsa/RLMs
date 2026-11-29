# AA-LCR suite 20261130_think, graded by Qwen3.6-35B-A3B

| condition | policy | window | prompt kept | input tokens | documents covered | questions missing a document | accuracy | correct | gained vs middle | lost vs middle | p vs middle | agreement with gpt-5.6-luna | output tokens | reasoning tokens | output limit hit | retried requests | generation s/question | retrieval + packing s/question | embedding minutes | run minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | full prompt | 262,144 | 100% | 106,578 |  |  | 71.0% | 71/100 |  |  |  | 97% | 2,594 | 2,464 | 0 | 0 | 24.6 |  |  | 42 |
| middle | truncation: middle | 65,536 | 58% | 61,439 |  |  | 38.0% | 38/100 |  |  |  | 98% | 4,028 | 3,885 | 1 | 0 | 29.8 |  |  | 51 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 58% | 61,406 | 100% | 0 | 65.0% | 65/100 | 31 | 4 | 0.000 | 97% | 2,780 | 2,643 | 0 | 0 | 21.3 | 0.8 | 1 | 39 |
| position | position | 65,536 | 56% | 58,412 | 82% | 62 | 48.0% | 48/100 | 24 | 14 | 0.143 | 96% | 3,205 | 3,069 | 0 | 0 | 23.8 | 0.2 |  | 41 |
| position_recipe | position, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 58% | 61,390 | 100% | 0 | 56.0% | 56/100 | 29 | 11 | 0.006 | 99% | 2,900 | 2,777 | 0 | 0 | 22.1 | 0.8 |  | 39 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 58% | 61,394 | 100% | 0 | 65.0% | 65/100 | 32 | 5 | 0.000 | 98% | 2,778 | 2,647 | 0 | 0 | 21.3 | 0.8 |  | 37 |
| no_context | no context | 65,536 | 0% | 83 |  |  | 2.0% | 2/100 | 2 | 38 | 0.000 | 99% | 824 | 753 | 0 | 0 | 4.7 |  |  | 8 |
| middle_repeat2 | truncation: middle | 65,536 | 58% | 61,439 |  |  | 41.0% | 41/100 | 9 | 6 | 0.607 | 99% | 3,185 | 3,045 | 0 | 0 | 23.9 |  |  | 41 |
| middle_repeat3 | truncation: middle | 65,536 | 58% | 61,439 |  |  | 40.0% | 40/100 | 5 | 3 | 0.727 | 97% | 4,693 | 4,564 | 2 | 0 | 34.6 |  |  | 59 |
| upgraded_repeat2 | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 58% | 61,406 | 100% | 0 | 68.0% | 68/100 | 36 | 6 | 0.000 | 97% | 2,685 | 2,555 | 0 | 0 | 20.7 | 0.8 | 1 | 37 |
| upgraded_repeat3 | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 58% | 61,406 | 100% | 0 | 67.0% | 67/100 | 33 | 4 | 0.000 | 95% | 2,707 | 2,581 | 0 | 0 | 20.8 | 0.8 | 1 | 38 |
| middle_32k | truncation: middle | 32,768 | 27% | 28,671 |  |  | 19.0% | 19/100 |  |  |  | 98% | 3,150 | 3,003 | 0 | 0 | 20.4 |  |  | 35 |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | 27% | 28,628 | 98% | 7 | 58.0% | 58/100 | 43 | 4 | 0.000 | 98% | 3,246 | 3,106 | 0 | 0 | 21.0 | 0.8 | 1 | 38 |
| middle_80k | truncation: middle | 81,920 | 74% | 77,823 |  |  | 46.0% | 46/100 |  |  |  | 96% | 4,032 | 3,905 | 1 | 0 | 31.8 |  |  | 54 |
| upgraded_80k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 81,920 | 74% | 77,779 | 100% | 0 | 71.0% | 71/100 | 31 | 6 | 0.000 | 98% | 2,696 | 2,567 | 0 | 0 | 22.4 | 0.9 | 1 | 40 |
