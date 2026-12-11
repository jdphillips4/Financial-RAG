# Retrieval v2 (branch `retrieval-v2`)

Goal: raise the share of answerable questions whose gold passage is in the top 5 (17.5% = 7/40 for the submitted
`hybrid_fy`). The submitted modes are unchanged, so the paper's numbers stay reproducible.

What the logs showed first: the submitted retriever already takes 78% of its top-5 chunks from the correct filing,
and 38 of 40 questions get at least one chunk from it. The misses are mostly *inside* the right filing (wrong
section or table), so v2 targets ranking within a filing as well as the filing choice.

| change | switch | idea |
|---|---|---|
| hard company / fiscal-year filter | `filter_mode="hard"` | search only the filing(s) the question names; relaxed if too few chunks match |
| query clean-up | `clean=True` | drop role-play preambles and formatting instructions that dilute the embedding |
| vocabulary expansion | `expand=True` | append the wording filings use ("COGS" -> "cost of revenue") for BM25 |
| table prior | `table_boost=1.5` | favour table chunks for figure questions, not for "what drove ..." questions |
| cross-encoder rerank | `rerank=True` | rerank a 50-100 chunk pool (downloads `cross-encoder/ms-marco-MiniLM-L-6-v2` once) |

Modes: `hybrid_v2` (filter + clean + expand) and `hybrid_v2_rerank` (the same + rerank), usable anywhere a mode is
accepted (`run_retrieval_eval`, `run_experiments`). `AGENT_RETRIEVAL_MODE=hybrid_v2` switches the agent's tools and
`rag_calc` / `rag_verified` to the new retriever.

## Run (no API cost)
    python -m evaluation.run_retrieval_sweep --questions evaluation/questions_eval50.json

Writes `evaluation/results/retrieval_sweep.md`. Diagnose BM25 (0 hits in the submitted run) without loading the
embedding model:

    python -m evaluation.diagnose_retrieval --questions evaluation/questions_eval50.json --no-vector

## Caveats to report with any improvement
- Every question here names a company and fiscal year, so the filter's gain is an upper bound for questions that do not.
- The synonym list and the table prior were chosen after reading these 50 questions. Pick the configuration on 40
  questions, then confirm on a fresh set (`generate_xbrl_questions` with another seed) before quoting it.
- A "hit" needs a verbatim gold snippet in a retrieved chunk, so it understates retrieval (see the paper's Limitations).
