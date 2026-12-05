# AA-LCR suite 20261130_dsv4_think, graded by DeepSeek-V4-Flash-0731

| condition | policy | window | prompt kept | input tokens | documents covered | questions missing a document | accuracy | correct | gained vs middle | lost vs middle | p vs middle | agreement with gpt-5.6-luna | output tokens | reasoning tokens | output limit hit | retried requests | generation s/question | retrieval + packing s/question | embedding minutes | run minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | full prompt | 262,144 | 100% | 95,402 |  |  | 80.0% | 80/100 |  |  |  | 98% | 3,117 | 3,055 | 0 | 0 | 28.4 |  |  | 48 |
| middle | truncation: middle | 65,536 | 66% | 61,440 |  |  | 56.0% | 56/100 |  |  |  | 98% | 6,286 | 6,225 | 0 | 0 | 55.7 |  |  | 94 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 66% | 61,399 | 100% | 0 | 78.0% | 78/100 | 26 | 4 | 0.000 | 98% | 2,569 | 2,508 | 0 | 0 | 24.9 | 0.7 | 1 | 44 |
| position | position | 65,536 | 63% | 58,968 | 86% | 54 | 60.0% | 60/100 | 21 | 17 | 0.627 | 96% | 4,324 | 4,262 | 0 | 0 | 38.0 | 0.2 |  | 64 |
| middle_32k | truncation: middle | 32,768 | 31% | 28,672 |  |  | 30.0% | 30/100 |  |  |  | 100% | 7,276 | 7,218 | 0 | 0 | 62.7 |  |  | 105 |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | 31% | 28,636 | 98% | 6 | 76.0% | 76/100 | 48 | 2 | 0.000 | 99% | 3,979 | 3,921 | 0 | 0 | 35.1 | 0.8 | 1 | 61 |
| middle_80k | truncation: middle | 81,920 | 82% | 77,216 |  |  | 63.0% | 63/100 |  |  |  | 97% | 4,741 | 4,679 | 0 | 0 | 43.0 |  |  | 73 |
| upgraded_80k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 81,920 | 82% | 77,187 | 88% | 12 | 78.0% | 78/100 | 23 | 8 | 0.011 | 97% | 3,061 | 2,998 | 0 | 0 | 29.5 | 0.8 | 1 | 52 |
| position_recipe | position, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 66% | 61,406 | 100% | 0 | 67.0% | 67/100 | 25 | 14 | 0.108 |  | 3,554 | 3,491 | 0 | 0 | 32.2 | 0.8 |  | 56 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 66% | 61,402 | 100% | 0 | 77.0% | 77/100 | 27 | 6 | 0.000 |  | 2,794 | 2,732 | 0 | 0 | 26.8 | 0.8 |  | 47 |
| no_context | no context | 65,536 | 0% | 74 |  |  | 2.0% | 2/100 | 0 | 54 | 0.000 |  | 1,923 | 1,897 | 0 | 0 | 16.2 |  |  | 27 |
| middle_repeat2 | truncation: middle | 65,536 | 66% | 61,440 |  |  | 54.0% | 54/100 | 6 | 8 | 0.791 |  | 6,221 | 6,156 | 0 | 0 | 55.2 |  |  | 93 |
| middle_repeat3 | truncation: middle | 65,536 | 66% | 61,440 |  |  | 57.0% | 57/100 | 6 | 5 | 1.000 |  | 6,181 | 6,123 | 0 | 0 | 54.9 |  |  | 93 |
| upgraded_repeat2 | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 66% | 61,399 | 100% | 0 | 79.0% | 79/100 | 30 | 7 | 0.000 |  | 2,947 | 2,885 | 0 | 0 | 28.1 | 0.7 | 1 | 50 |
| upgraded_repeat3 | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 66% | 61,399 | 100% | 0 | 75.0% | 75/100 | 29 | 10 | 0.003 |  | 2,854 | 2,788 | 0 | 0 | 27.3 | 0.7 | 1 | 48 |
