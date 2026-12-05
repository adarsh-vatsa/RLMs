# MRCR v2 suite 20261130_dsv4: exact matches where the target is visible, by needle turns visible

| condition | policy | window | needle turns visible | questions | exact matches | oracle exact matches |
|---|---|---|---|---|---|---|
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 2 | 1 | 0 | 0 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 3 | 12 | 7 | 4 |
| upgraded_128k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 4 | 95 | 31 | 34 |
| bm25_recipe_128k | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 3 | 4 | 1 | 1 |
| bm25_recipe_128k | bm25, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 131,072 | 4 | 114 | 33 | 41 |
| upgraded_64k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 1 | 2 | 2 | 1 |
| upgraded_64k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 2 | 14 | 7 | 5 |
| upgraded_64k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 3 | 20 | 9 | 4 |
| upgraded_64k | fusion, 1024-token chunks, 1 neighbour each side, fill packing, document floor | 65,536 | 4 | 50 | 18 | 17 |
