# Retrieval sweep

Gold passage in the top k, of 40 answerable questions. hit@5 shows a 95% Wilson interval; p is an exact paired McNemar test of hit@5 against the first row (gained/lost = questions the row hits that the baseline misses, and the reverse).

Attainable: gold text appears in the corpus for 36 of 40 questions, so hit@k cannot exceed 36. No gold text found for: xq_ADBE_003, xq_ADBE_009, xq_ADBE_019, xq_ADBE_022.

| configuration | hit@1 | hit@3 | hit@5 | hit@20 | full@5 | MRR | gained/lost vs baseline | p | ms/query |
|---|---|---|---|---|---|---|---|---|---|
| hybrid_fy (submitted baseline) | 0 | 4 | 7 (9%-32%) | 18 | 6 | 0.088 | - | - | 70 |
| v2: filter only | 0 | 5 | 12 (18%-45%) | 20 | 12 | 0.120 | 6/1 | 0.125 | 44 |
| v2: filter + clean query | 0 | 4 | 11 (16%-43%) | 21 | 11 | 0.114 | 6/2 | 0.289 | 36 |
| v2: filter + clean + expand  (= hybrid_v2) | 1 | 9 | 14 (22%-50%) | 27 | 14 | 0.175 | 8/1 | 0.039 | 47 |
| v2: filter + clean + expand + table prior x1.5 | 15 | 19 | 22 (40%-69%) | 30 | 20 | 0.466 | 15/0 | 0.000 | 46 |
| v2: filter + clean + expand + table prior x2.5 | 14 | 19 | 24 (45%-74%) | 34 | 22 | 0.466 | 17/0 | 0.000 | 46 |
| v2: filter + clean + expand + table prior x4 | 14 | 19 | 24 (45%-74%) | 34 | 22 | 0.465 | 17/0 | 0.000 | 47 |
| v2: filter + clean + expand + table prior x8 | 14 | 19 | 24 (45%-74%) | 34 | 22 | 0.465 | 17/0 | 0.000 | 47 |
| v2: no filter, clean + expand | 1 | 4 | 6 (7%-29%) | 8 | 6 | 0.079 | 3/4 | 1.000 | 48 |
| v2: vector only (filtered) | 0 | 2 | 6 (7%-29%) | 15 | 6 | 0.061 | 1/2 | 1.000 | 9 |
| v2: BM25 only (filtered) | 5 | 10 | 17 (29%-58%) | 29 | 17 | 0.250 | 11/1 | 0.006 | 36 |
| BM25 only + table prior x2.5 | 10 | 21 | 28 (55%-82%) | 34 | 27 | 0.431 | 21/0 | 0.000 | 35 |
| BM25 only + table prior x4 | 10 | 21 | 28 (55%-82%) | 34 | 27 | 0.431 | 21/0 | 0.000 | 36 |
| BM25 only + table prior x8 | 10 | 21 | 28 (55%-82%) | 34 | 27 | 0.431 | 21/0 | 0.000 | 41 |
| hybrid 0.8 BM25 / 0.2 vector + table prior x2.5 | 10 | 22 | 28 (55%-82%) | 33 | 25 | 0.441 | 21/0 | 0.000 | 47 |
| hybrid 0.8 BM25 / 0.2 vector + table prior x4 | 10 | 22 | 28 (55%-82%) | 33 | 25 | 0.441 | 21/0 | 0.000 | 44 |

## hit@5 by question category

| configuration | calculation | cross_period | management_explanation | reported_fact |
|---|---|---|---|---|
| hybrid_fy (submitted baseline) | 2/16 | 0/1 | 1/3 | 4/20 |
| v2: filter only | 2/16 | 0/1 | 1/3 | 9/20 |
| v2: filter + clean query | 2/16 | 0/1 | 0/3 | 9/20 |
| v2: filter + clean + expand  (= hybrid_v2) | 3/16 | 0/1 | 1/3 | 10/20 |
| v2: filter + clean + expand + table prior x1.5 | 8/16 | 0/1 | 2/3 | 12/20 |
| v2: filter + clean + expand + table prior x2.5 | 8/16 | 0/1 | 3/3 | 13/20 |
| v2: filter + clean + expand + table prior x4 | 8/16 | 0/1 | 3/3 | 13/20 |
| v2: filter + clean + expand + table prior x8 | 8/16 | 0/1 | 3/3 | 13/20 |
| v2: no filter, clean + expand | 0/16 | 0/1 | 1/3 | 5/20 |
| v2: vector only (filtered) | 2/16 | 0/1 | 0/3 | 4/20 |
| v2: BM25 only (filtered) | 5/16 | 0/1 | 2/3 | 10/20 |
| BM25 only + table prior x2.5 | 8/16 | 1/1 | 3/3 | 16/20 |
| BM25 only + table prior x4 | 8/16 | 1/1 | 3/3 | 16/20 |
| BM25 only + table prior x8 | 8/16 | 1/1 | 3/3 | 16/20 |
| hybrid 0.8 BM25 / 0.2 vector + table prior x2.5 | 10/16 | 0/1 | 3/3 | 15/20 |
| hybrid 0.8 BM25 / 0.2 vector + table prior x4 | 10/16 | 0/1 | 3/3 | 15/20 |
