# LongBench-v2 suite 20261130_dsv4: accuracy by category

| condition | policy | window | category | questions | accuracy | correct |
|---|---|---|---|---|---|---|
| full | full prompt | 262,144 | Code Repository Understanding | 12 | 58.3% | 7 |
| full | full prompt | 262,144 | Long In-context Learning | 44 | 45.5% | 20 |
| full | full prompt | 262,144 | Long Structured Data Understanding | 17 | 41.2% | 7 |
| full | full prompt | 262,144 | Long-dialogue History Understanding | 20 | 25.0% | 5 |
| full | full prompt | 262,144 | Multi-Document QA | 46 | 52.2% | 24 |
| full | full prompt | 262,144 | Single-Document QA | 82 | 42.7% | 35 |
| middle | truncation: middle | 65,536 | Code Repository Understanding | 12 | 50.0% | 6 |
| middle | truncation: middle | 65,536 | Long In-context Learning | 44 | 43.2% | 19 |
| middle | truncation: middle | 65,536 | Long Structured Data Understanding | 17 | 17.6% | 3 |
| middle | truncation: middle | 65,536 | Long-dialogue History Understanding | 20 | 35.0% | 7 |
| middle | truncation: middle | 65,536 | Multi-Document QA | 46 | 47.8% | 22 |
| middle | truncation: middle | 65,536 | Single-Document QA | 82 | 40.2% | 33 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Code Repository Understanding | 12 | 58.3% | 7 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Long In-context Learning | 44 | 52.3% | 23 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Long Structured Data Understanding | 17 | 47.1% | 8 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Long-dialogue History Understanding | 20 | 30.0% | 6 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Multi-Document QA | 46 | 47.8% | 22 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Single-Document QA | 82 | 45.1% | 37 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Code Repository Understanding | 12 | 58.3% | 7 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Long In-context Learning | 44 | 43.2% | 19 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Long Structured Data Understanding | 17 | 47.1% | 8 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Long-dialogue History Understanding | 20 | 35.0% | 7 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Multi-Document QA | 46 | 50.0% | 23 |
| bm25_recipe | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Single-Document QA | 82 | 48.8% | 40 |
| no_context | no context | 65,536 | Code Repository Understanding | 12 | 41.7% | 5 |
| no_context | no context | 65,536 | Long In-context Learning | 44 | 22.7% | 10 |
| no_context | no context | 65,536 | Long Structured Data Understanding | 17 | 35.3% | 6 |
| no_context | no context | 65,536 | Long-dialogue History Understanding | 20 | 30.0% | 6 |
| no_context | no context | 65,536 | Multi-Document QA | 46 | 41.3% | 19 |
| no_context | no context | 65,536 | Single-Document QA | 82 | 32.9% | 27 |
| middle_32k | truncation: middle | 32,768 | Code Repository Understanding | 12 | 58.3% | 7 |
| middle_32k | truncation: middle | 32,768 | Long In-context Learning | 44 | 31.8% | 14 |
| middle_32k | truncation: middle | 32,768 | Long Structured Data Understanding | 17 | 29.4% | 5 |
| middle_32k | truncation: middle | 32,768 | Long-dialogue History Understanding | 20 | 30.0% | 6 |
| middle_32k | truncation: middle | 32,768 | Multi-Document QA | 46 | 43.5% | 20 |
| middle_32k | truncation: middle | 32,768 | Single-Document QA | 82 | 45.1% | 37 |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | Code Repository Understanding | 12 | 50.0% | 6 |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | Long In-context Learning | 44 | 43.2% | 19 |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | Long Structured Data Understanding | 17 | 41.2% | 7 |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | Long-dialogue History Understanding | 20 | 30.0% | 6 |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | Multi-Document QA | 46 | 47.8% | 22 |
| upgraded_32k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 32,768 | Single-Document QA | 82 | 46.3% | 38 |
| middle_128k | truncation: middle | 131,072 | Code Repository Understanding | 12 | 50.0% | 6 |
| middle_128k | truncation: middle | 131,072 | Long In-context Learning | 44 | 43.2% | 19 |
| middle_128k | truncation: middle | 131,072 | Long Structured Data Understanding | 17 | 41.2% | 7 |
| middle_128k | truncation: middle | 131,072 | Long-dialogue History Understanding | 20 | 25.0% | 5 |
| middle_128k | truncation: middle | 131,072 | Multi-Document QA | 46 | 54.3% | 25 |
| middle_128k | truncation: middle | 131,072 | Single-Document QA | 82 | 40.2% | 33 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | Code Repository Understanding | 12 | 58.3% | 7 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | Long In-context Learning | 44 | 50.0% | 22 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | Long Structured Data Understanding | 17 | 47.1% | 8 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | Long-dialogue History Understanding | 20 | 30.0% | 6 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | Multi-Document QA | 46 | 50.0% | 23 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | Single-Document QA | 82 | 46.3% | 38 |
