# LongBench-v2 suite 20261130_think: accuracy by category

| condition | policy | window | category | questions | accuracy | correct |
|---|---|---|---|---|---|---|
| full | full prompt | 262,144 | Code Repository Understanding | 12 | 66.7% | 8 |
| full | full prompt | 262,144 | Long In-context Learning | 44 | 68.2% | 30 |
| full | full prompt | 262,144 | Long Structured Data Understanding | 17 | 58.8% | 10 |
| full | full prompt | 262,144 | Long-dialogue History Understanding | 20 | 70.0% | 14 |
| full | full prompt | 262,144 | Multi-Document QA | 46 | 56.5% | 26 |
| full | full prompt | 262,144 | Single-Document QA | 82 | 53.7% | 44 |
| middle | truncation: middle | 65,536 | Code Repository Understanding | 12 | 58.3% | 7 |
| middle | truncation: middle | 65,536 | Long In-context Learning | 44 | 47.7% | 21 |
| middle | truncation: middle | 65,536 | Long Structured Data Understanding | 17 | 35.3% | 6 |
| middle | truncation: middle | 65,536 | Long-dialogue History Understanding | 20 | 40.0% | 8 |
| middle | truncation: middle | 65,536 | Multi-Document QA | 46 | 50.0% | 23 |
| middle | truncation: middle | 65,536 | Single-Document QA | 82 | 42.7% | 35 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Code Repository Understanding | 12 | 50.0% | 6 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Long In-context Learning | 44 | 61.4% | 27 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Long Structured Data Understanding | 17 | 64.7% | 11 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Long-dialogue History Understanding | 20 | 65.0% | 13 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Multi-Document QA | 46 | 60.9% | 28 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Single-Document QA | 82 | 51.2% | 42 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Code Repository Understanding | 12 | 58.3% | 7 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Long In-context Learning | 44 | 63.6% | 28 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Long Structured Data Understanding | 17 | 64.7% | 11 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Long-dialogue History Understanding | 20 | 65.0% | 13 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Multi-Document QA | 46 | 52.2% | 24 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Single-Document QA | 82 | 50.0% | 41 |
| no_context | no context | 65,536 | Code Repository Understanding | 12 | 25.0% | 3 |
| no_context | no context | 65,536 | Long In-context Learning | 44 | 29.5% | 13 |
| no_context | no context | 65,536 | Long Structured Data Understanding | 17 | 35.3% | 6 |
| no_context | no context | 65,536 | Long-dialogue History Understanding | 20 | 30.0% | 6 |
| no_context | no context | 65,536 | Multi-Document QA | 46 | 34.8% | 16 |
| no_context | no context | 65,536 | Single-Document QA | 82 | 25.6% | 21 |
| middle_32k | truncation: middle | 32,768 | Code Repository Understanding | 12 | 58.3% | 7 |
| middle_32k | truncation: middle | 32,768 | Long In-context Learning | 44 | 50.0% | 22 |
| middle_32k | truncation: middle | 32,768 | Long Structured Data Understanding | 17 | 17.6% | 3 |
| middle_32k | truncation: middle | 32,768 | Long-dialogue History Understanding | 20 | 50.0% | 10 |
| middle_32k | truncation: middle | 32,768 | Multi-Document QA | 46 | 50.0% | 23 |
| middle_32k | truncation: middle | 32,768 | Single-Document QA | 82 | 42.7% | 35 |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | Code Repository Understanding | 12 | 58.3% | 7 |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | Long In-context Learning | 44 | 56.8% | 25 |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | Long Structured Data Understanding | 17 | 58.8% | 10 |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | Long-dialogue History Understanding | 20 | 55.0% | 11 |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | Multi-Document QA | 46 | 60.9% | 28 |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | Single-Document QA | 82 | 40.2% | 33 |
| middle_128k | truncation: middle | 131,072 | Code Repository Understanding | 12 | 58.3% | 7 |
| middle_128k | truncation: middle | 131,072 | Long In-context Learning | 44 | 56.8% | 25 |
| middle_128k | truncation: middle | 131,072 | Long Structured Data Understanding | 17 | 70.6% | 12 |
| middle_128k | truncation: middle | 131,072 | Long-dialogue History Understanding | 20 | 70.0% | 14 |
| middle_128k | truncation: middle | 131,072 | Multi-Document QA | 46 | 58.7% | 27 |
| middle_128k | truncation: middle | 131,072 | Single-Document QA | 82 | 47.6% | 39 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | Code Repository Understanding | 12 | 58.3% | 7 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | Long In-context Learning | 44 | 52.3% | 23 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | Long Structured Data Understanding | 17 | 64.7% | 11 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | Long-dialogue History Understanding | 20 | 70.0% | 14 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | Multi-Document QA | 46 | 60.9% | 28 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | Single-Document QA | 82 | 51.2% | 42 |
