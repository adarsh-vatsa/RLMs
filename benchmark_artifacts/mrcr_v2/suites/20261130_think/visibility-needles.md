# MRCR v2 suite 20261130_think: exact matches where the target is visible, by needle turns visible

| condition | policy | window | needle turns visible | questions | exact matches | oracle exact matches |
|---|---|---|---|---|---|---|
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 2 | 1 | 0 | 1 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 3 | 14 | 9 | 12 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 4 | 92 | 70 | 69 |
| bm25_recipe_128k | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 2 | 1 | 1 | 1 |
| bm25_recipe_128k | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 3 | 5 | 4 | 3 |
| bm25_recipe_128k | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 4 | 112 | 86 | 86 |
| upgraded_64k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 1 | 2 | 2 | 2 |
| upgraded_64k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 2 | 13 | 6 | 12 |
| upgraded_64k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 3 | 21 | 13 | 16 |
| upgraded_64k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 4 | 49 | 42 | 42 |
