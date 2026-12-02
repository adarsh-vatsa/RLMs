# LongBench-v2 suite 20261130_dsv4_think: accuracy by category

| condition | policy | window | category | questions | accuracy | correct |
|---|---|---|---|---|---|---|
| full | full prompt | 262,144 | Code Repository Understanding | 12 | 58.3% | 7 |
| full | full prompt | 262,144 | Long In-context Learning | 44 | 72.7% | 32 |
| full | full prompt | 262,144 | Long Structured Data Understanding | 17 | 64.7% | 11 |
| full | full prompt | 262,144 | Long-dialogue History Understanding | 20 | 70.0% | 14 |
| full | full prompt | 262,144 | Multi-Document QA | 46 | 58.7% | 27 |
| full | full prompt | 262,144 | Single-Document QA | 82 | 62.2% | 51 |
| middle | truncation: middle | 65,536 | Code Repository Understanding | 12 | 66.7% | 8 |
| middle | truncation: middle | 65,536 | Long In-context Learning | 44 | 59.1% | 26 |
| middle | truncation: middle | 65,536 | Long Structured Data Understanding | 17 | 52.9% | 9 |
| middle | truncation: middle | 65,536 | Long-dialogue History Understanding | 20 | 55.0% | 11 |
| middle | truncation: middle | 65,536 | Multi-Document QA | 46 | 58.7% | 27 |
| middle | truncation: middle | 65,536 | Single-Document QA | 82 | 54.9% | 45 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Code Repository Understanding | 12 | 66.7% | 8 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Long In-context Learning | 44 | 68.2% | 30 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Long Structured Data Understanding | 17 | 76.5% | 13 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Long-dialogue History Understanding | 20 | 75.0% | 15 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Multi-Document QA | 46 | 54.3% | 25 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Single-Document QA | 82 | 57.3% | 47 |
| middle_128k | truncation: middle | 131,072 | Code Repository Understanding | 12 | 75.0% | 9 |
| middle_128k | truncation: middle | 131,072 | Long In-context Learning | 44 | 75.0% | 33 |
| middle_128k | truncation: middle | 131,072 | Long Structured Data Understanding | 17 | 76.5% | 13 |
| middle_128k | truncation: middle | 131,072 | Long-dialogue History Understanding | 20 | 80.0% | 16 |
| middle_128k | truncation: middle | 131,072 | Multi-Document QA | 46 | 50.0% | 23 |
| middle_128k | truncation: middle | 131,072 | Single-Document QA | 82 | 61.0% | 50 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | Code Repository Understanding | 12 | 66.7% | 8 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | Long In-context Learning | 44 | 75.0% | 33 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | Long Structured Data Understanding | 17 | 76.5% | 13 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | Long-dialogue History Understanding | 20 | 80.0% | 16 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | Multi-Document QA | 46 | 58.7% | 27 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | Single-Document QA | 82 | 65.9% | 54 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Code Repository Understanding | 12 | 58.3% | 7 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Long In-context Learning | 44 | 77.3% | 34 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Long Structured Data Understanding | 17 | 76.5% | 13 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Long-dialogue History Understanding | 20 | 70.0% | 14 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Multi-Document QA | 46 | 60.9% | 28 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Single-Document QA | 82 | 61.0% | 50 |
