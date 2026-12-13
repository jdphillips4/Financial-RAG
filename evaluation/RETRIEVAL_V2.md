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

## Results so far (dev set: the 40 answerable questions of questions_eval50.json)
hit@5 went 7 -> 24 of 40 with filter + clean + expand + table prior x2.5; filtered BM25 alone (17) beat the filtered
hybrid (14), and the cross-encoder did not help (13) and is ~20x slower. These were chosen on the same 40 questions
they are reported on, so treat them as development numbers and confirm on the held-out set below.

## Protocol: choose, freeze, confirm (one command)
    python -m evaluation.make_heldout
    python -m evaluation.run_retrieval_sweep --questions evaluation/questions_eval50.json --confirm evaluation/questions_heldout.json

The sweep picks the best configuration on the 50-question set by a fixed rule (most hit@5, then highest MRR, then the
earlier one in the list), then runs only that configuration and the baseline on the held-out questions and writes
`evaluation/results/retrieval_heldout.md`. Quote the held-out number.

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

## Result so far
Dev set (40 questions): hit@5 7 -> 28 (17.5% -> 70%). Held-out (100 questions, never used to choose anything): 27 -> 71
(27% -> 71%, 45 gained / 1 lost, exact McNemar p < 0.001). The preset is `BEST_V2` (mode `hybrid_v3`): filter + clean +
expand, fusion weights 0.8 BM25 / 0.2 vector, table prior x2.5.

Read it with these limits: the held-out questions are mostly templated XBRL questions; the synonym list and the table
prior were designed after reading the 50 original questions; and a few questions can never be a hit because their gold
text is not in the corpus in that form (the sweep report prints this as "Attainable").

## Does better retrieval improve answers? (costs a few cents to a few dollars)
Write to NEW files so the submitted results are never touched:

    python -m evaluation.run_experiments --questions evaluation/questions_eval50.json --fewshot evaluation/fewshot_examples.json \
        --models gemini:gemini-3.8-flash,openai:gpt-6-luna --modes hybrid_v3 --out evaluation/results/runs_v3.jsonl
    python -m evaluation.score_runs --runs evaluation/results/runs_v3.jsonl --out evaluation/results/scored_v3.jsonl --judge gemini:gemini-3.8-flash
    python -m evaluation.compare_runs --a evaluation/results/scored.jsonl --b evaluation/results/scored_v3.jsonl \
        --mode-a hybrid_fy --mode-b hybrid_v3 --model gemini:gemini-3.8-flash

For the agent and the verified mode, set the retriever with an environment variable:

    AGENT_RETRIEVAL_MODE=hybrid_v3 python -m evaluation.run_experiments ... --modes agent_nocritic,agent --out evaluation/results/runs_v3.jsonl

## A fresh held-out set for any further tuning
The first held-out set was used once to confirm the selected configuration. If you tune further, treat it as development
data and confirm on the questions that are left:

    python -m evaluation.make_heldout --exclude evaluation/questions_heldout.json --n 100 --out evaluation/questions_heldout2.json
