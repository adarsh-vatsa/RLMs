# LongBench-v2 suite 20261129_dsv4_low_pilot

| condition | policy | window | questions | prompt kept | input tokens | accuracy | correct | gained vs middle | lost vs middle | p vs middle | invalid answers | reasoning tokens | output limit hit | retried requests | generation s/question | retrieval + packing s/question | embedding minutes | run minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| middle | truncation: middle | 65,536 | 20 | 58% | 65,484 | 45.0% | 9/20 |  |  |  | 1 | 1,459 | 0 | 0 | 15.6 |  |  | 6 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 20 | 58% | 65,466 | 45.0% | 9/20 | 1 | 1 | 1.000 | 1 | 2,583 | 0 | 0 | 25.3 | 1.1 | 1 | 10 |
