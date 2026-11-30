# LongBench-v2 suite 20261129_dsv4_low_pilot: accuracy by category

| condition | policy | window | category | questions | accuracy | correct |
|---|---|---|---|---|---|---|
| middle | truncation: middle | 65,536 | Long In-context Learning | 5 | 80.0% | 4 |
| middle | truncation: middle | 65,536 | Long Structured Data Understanding | 3 | 33.3% | 1 |
| middle | truncation: middle | 65,536 | Multi-Document QA | 4 | 0.0% | 0 |
| middle | truncation: middle | 65,536 | Single-Document QA | 8 | 50.0% | 4 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Long In-context Learning | 5 | 80.0% | 4 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Long Structured Data Understanding | 3 | 33.3% | 1 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Multi-Document QA | 4 | 25.0% | 1 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | Single-Document QA | 8 | 37.5% | 3 |
