# AA-LCR suite 20261129_dsv4_high_pilot, graded by DeepSeek-V4-Flash-0731

| condition | policy | window | prompt kept | input tokens | documents covered | questions missing a document | accuracy | correct | gained vs middle | lost vs middle | p vs middle | output tokens | reasoning tokens | output limit hit | retried requests | generation s/question | retrieval + packing s/question | embedding minutes | run minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | full prompt | 262,144 | 100% | 82,967 |  |  | 85.0% | 17/20 |  |  |  | 3,334 | 3,284 | 0 | 0 | 31.5 |  |  | 11 |
| middle | truncation: middle | 65,536 | 76% | 61,440 |  |  | 60.0% | 12/20 |  |  |  | 6,755 | 6,714 | 0 | 0 | 59.4 |  |  | 20 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 76% | 61,401 | 100% | 0 | 85.0% | 17/20 | 6 | 1 | 0.125 | 3,478 | 3,424 | 0 | 0 | 32.6 | 0.6 | 0 | 11 |
