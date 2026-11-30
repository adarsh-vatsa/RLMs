# AA-LCR suite 20261129_dsv4_low_pilot, graded by DeepSeek-V4-Flash-0731

| condition | policy | window | prompt kept | input tokens | documents covered | questions missing a document | accuracy | correct | gained vs middle | lost vs middle | p vs middle | output tokens | reasoning tokens | output limit hit | retried requests | generation s/question | retrieval + packing s/question | embedding minutes | run minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | full prompt | 262,144 | 100% | 82,967 |  |  | 90.0% | 18/20 |  |  |  | 2,392 | 2,244 | 0 | 0 | 26.1 |  |  | 9 |
| middle | truncation: middle | 65,536 | 76% | 61,440 |  |  | 65.0% | 13/20 |  |  |  | 4,163 | 4,001 | 0 | 0 | 37.2 |  |  | 13 |
| upgraded | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 76% | 61,401 | 100% | 0 | 95.0% | 19/20 | 6 | 0 | 0.031 | 2,021 | 1,875 | 0 | 0 | 22.0 | 0.7 | 0 | 8 |
