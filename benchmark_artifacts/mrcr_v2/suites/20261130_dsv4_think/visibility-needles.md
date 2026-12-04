# MRCR v2 suite 20261130_dsv4_think: exact matches where the target is visible, by needle turns visible

| condition | policy | window | needle turns visible | questions | exact matches | oracle exact matches |
|---|---|---|---|---|---|---|
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 2 | 1 | 1 | 0 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 3 | 12 | 8 | 6 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 4 | 95 | 51 | 54 |
| bm25_recipe_128k | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 3 | 4 | 2 | 2 |
| bm25_recipe_128k | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 4 | 114 | 69 | 65 |
| upgraded_64k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 1 | 2 | 1 | 1 |
| upgraded_64k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 2 | 14 | 8 | 10 |
| upgraded_64k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 3 | 20 | 10 | 14 |
| upgraded_64k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 4 | 50 | 35 | 30 |
