# Held-out confirmation (selected on the dev set: hybrid 0.8 BM25 / 0.2 vector + table prior x2.5)

Gold passage in the top k, of 100 answerable questions. hit@5 shows a 95% Wilson interval; p is an exact paired McNemar test of hit@5 against the first row (gained/lost = questions the row hits that the baseline misses, and the reverse).

Attainable: gold text appears in the corpus for 81 of 100 questions, so hit@k cannot exceed 81. No gold text found for: xq_ADBE_030, xq_ADBE_027, xq_ADBE_011, xq_ADBE_013, xq_ADBE_004, xq_ADBE_012, xq_ADBE_029, xq_AMZN_014, xq_ADBE_001, xq_ADBE_005, xq_ADBE_026, xq_ADBE_020, xq_ADBE_014, xq_AMZN_011, xq_ADBE_002, xq_ADBE_023, xq_ADBE_024, xq_ADBE_010, xq_ADBE_028.

| configuration | hit@1 | hit@3 | hit@5 | hit@20 | full@5 | MRR | gained/lost vs baseline | p | ms/query |
|---|---|---|---|---|---|---|---|---|---|
| hybrid_fy (submitted baseline) | 8 | 20 | 27 (19%-36%) | 55 | 24 | 0.175 | - | - | 27 |
| hybrid 0.8 BM25 / 0.2 vector + table prior x2.5 | 44 | 64 | 71 (61%-79%) | 77 | 69 | 0.553 | 45/1 | 0.000 | 38 |

## hit@5 by question category

| configuration | calculation | reported_fact |
|---|---|---|
| hybrid_fy (submitted baseline) | 7/33 | 20/67 |
| hybrid 0.8 BM25 / 0.2 vector + table prior x2.5 | 21/33 | 50/67 |
