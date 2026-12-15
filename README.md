# Evidence-Verified Agentic RAG for Financial Research

**Author:** Jordan Phillips (CMPE 258-02, San José State University) · **Track:** Option 2, LLMs + AI agent system (evaluation-first)

| | |
|---|---|
| Final report | [`paper/main.pdf`](paper/main.pdf) (LaTeX source in [`paper/`](paper/)) |
| Video demo | https://drive.google.com/file/d/1lSDhgtCpGU0tsgL-9Aomt2qTUGJnSVO7/view?usp=sharing |
| Code | this repository |

**Research question.** Can claim-level evidence verification stop an assistant for SEC 10-K questions from giving plausible but unsupported financial answers, and what does it cost in correct answers, money and time?

## What I built

A question-answering system over the 10-K filings of six companies (NVIDIA, Qualcomm, AMD, Adobe, Microsoft, Amazon), with seven conditions evaluated on one fixed set of 50 questions (40 answerable, 10 unanswerable):

| Condition (`--modes`) | What it is |
|---|---|
| `direct` | LLM only, no retrieval |
| `hybrid_fy` | RAG: MiniLM vectors (FAISS) + BM25 fused with reciprocal rank fusion, boosted by company and fiscal year, top 5 |
| `rag_calc` | RAG + calculator tool |
| `rag_verified` | RAG + claim verifier; one revision, then abstain |
| `agent_nocritic` | Planner + executor (search, table lookup, calculator), no critic |
| `agent` | Planner–Executor–Critic: failed claims go back to the planner up to twice, then the code abstains |
| `oracle` | Gold evidence passages instead of retrieval (46 questions) |
| `vector`, `bm25`, `hybrid` | Retrieval ablations |

Models: `gemini:gemini-3.8-flash`, `openai:gpt-6-luna`, and the open-source `ollama:qwen3:4b-instruct` (run locally; no agent runs). The free-text answer judge is `gemini:gemini-3.8-flash`.

**Prompt versus code.** Language models write plans and answers. Code decides whether a number is supported (table row, fiscal-year header, rounding), recomputes calculations, and decides whether to answer or abstain. Only management explanations use an LLM check, and it must quote the evidence verbatim.

## Main findings (details and caveats in the paper)

- Retrieval is the bottleneck. Plain RAG answers 8 of 40 answerable questions for every model; the gold passage is in the top five for 17.5% of them. With gold evidence the three models answer 29/36, 25/36 and 24/36.
- The agent recovers most of this: 25 correct (Gemini) and 20 (OpenAI) against 8 for plain RAG.
- The critic did not help: it blocks some wrong answers but turns more correct answers into refusals, and roughly doubles Gemini's cost.
- Verifier agreement with my hand labels is κ = 0.79 (30 claims). It misses a quarter to a third of wrong-fiscal-year errors. The judge agrees with my grades at κ = 0.61 (20 answers).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q        # 62 tests, offline, no keys needed
```

For anything that calls a model or the SEC, create `.env` (it is git-ignored):

```
GEMINI_API_KEY=...
OPENAI_API_KEY=...
GEMINI_MODEL=gemini-3.8-flash
SEC_USER_AGENT="Your Name you@school.edu"
```

Qwen runs through [Ollama](https://ollama.com): `ollama pull qwen3:4b-instruct`.

## Reproducing the paper

The raw runs and scored results are committed in `evaluation/results/`, so **every table, figure and agreement statistic in the paper can be regenerated without API keys or filings**. Rerunning the models themselves needs keys and the corpus (next section).

| Paper item | Command | Output |
|---|---|---|
| Table I, Table II, Figs. 2, 3, 5, 6; the counts in Sections IV–V | `python paper/code/stats.py && python paper/code/figs.py && python paper/code/tables.py` | `paper/figs/*.pdf`, `paper/tab_*.tex`, `paper/numbers.json` (all computed from `evaluation/results/scored.jsonl`) |
| Fig. 4, retrieval hit rates | `python -m evaluation.run_retrieval_eval --modes vector,bm25,hybrid,hybrid_fy --questions evaluation/questions_eval50.json` (needs the corpus) | `evaluation/results/retrieval_eval.jsonl` |
| Fig. 5, injected-error test | `python -m evaluation.run_verifier_test --evidence oracle` and `--evidence hybrid_fy` (needs the corpus) | `evaluation/results/verifier_test_*.json` |
| Verifier and judge κ, disagreements | `python -m evaluation.labeling score` | `evaluation/labeling/agreement.md`, `disagreements.md` |
| Verifier audit (121 claims, sentence-match share) | `python -m evaluation.audit_verdicts` | `evaluation/results/audit_verdicts.md` |
| Retrieval diagnosis (where gold chunks rank) | `python -m evaluation.diagnose_retrieval --questions evaluation/questions_eval50.json` (needs the corpus) | printed |
| Built-in comparison tables | `python -m evaluation.analyze` | `evaluation/results/report.md`, charts |
| PDF | `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main` | `paper/main.pdf` |

Cost note: `evaluation/analyze.py` prices prompt plus completion tokens. The paper also counts Gemini's reasoning tokens (billed as output), so its Gemini single-call costs are higher than those in `evaluation/results/report*.md`. Prices are in `evaluation/prices.json`.

## Rebuilding from scratch

```bash
# corpus (10-Ks for six companies; raw and processed data are git-ignored)
python -m src.ingestion.download_filings --dry-run
python -m src.ingestion.download_filings
python -m src.ingestion.parse_filings
python -m src.ingestion.chunk_documents          # data/processed/chunks.json

# the 50 questions (deterministic, seed 7): 25 XBRL, 15 FinanceBench, 10 adversarial
python -m evaluation.generate_xbrl_questions --merge
python -m evaluation.import_financebench --map-evidence --merge
python -m evaluation.generate_adversarial questions --check-chunks --merge
python -m evaluation.make_eval50                 # evaluation/questions_eval50.json

# model runs (resumable)
Q=evaluation/questions_eval50.json
python -m evaluation.run_experiments --questions $Q --fewshot evaluation/fewshot_examples.json \
    --models gemini:gemini-3.8-flash,openai:gpt-6-luna,ollama:qwen3:4b-instruct \
    --modes direct,hybrid_fy,rag_calc,rag_verified,oracle
python -m evaluation.run_experiments --questions $Q --fewshot evaluation/fewshot_examples.json \
    --models gemini:gemini-3.8-flash,openai:gpt-6-luna --modes agent_nocritic,agent --sleep 1
python -m evaluation.run_experiments --questions $Q --models gemini:gemini-3.8-flash --modes vector,bm25,hybrid

# score, then analyse
python -m evaluation.score_runs --judge gemini:gemini-3.8-flash
python -m evaluation.analyze
```

## Using the agent

```bash
python -m app.server                       # web UI at http://127.0.0.1:5000
UI_MODEL=ollama:qwen3:4b-instruct python -m app.server    # or openai:<model>, gemini:<model>
```

Every prompt, tool call, guardrail decision, verdict, token count and latency is logged to `logs/app_runs.jsonl`; session memory is in `logs/sessions/`.

## Where things are

| Path | Contents |
|---|---|
| `src/ingestion/` | SEC download, HTML parsing, fiscal-year handling, chunking (180 words, 30 overlap) |
| `src/retrieval/` | vector store, finance-aware BM25 tokenizer, hybrid retriever with RRF and company/fiscal-year boost |
| `src/agents/` | `pec.py` (planner, executor, critic, replanning, abstain gate), `tools.py` (search, table lookup, calculator, call budget), `memory.py`, `guardrails.py`, `modes.py` |
| `src/verification/` | `claims.py` (claim splitter), `verify.py` (checks per claim type) |
| `src/models/llm.py` | Gemini, OpenAI-compatible and Ollama clients with retries, fallback, token and latency metadata |
| `app/` | Flask web UI |
| `evaluation/` | question generators, experiment runner, scoring, analysis, labeling, audits; `results/` holds the raw and scored runs |
| `evaluation/labeling/` | my hand labels, the instructions I labeled under, and agreement statistics |
| `tests/` | 62 offline tests (fake LLM, mocked SEC) |
| `paper/` | LaTeX source, vector figures, and the scripts that generate them from `evaluation/results/` |
| `novelty/`, `literature/` | early related-work notes, not used for results |

### Which claim types are checked by code

| Claim type | Decided by | How |
|---|---|---|
| Reported fact | code | table row for the metric, fiscal year from the column header, number compared within the claim's own rounding |
| Calculation | code | each input checked as a reported fact, result recomputed with `src/tools/calculator.py` |
| Cross-period change | code | per-year facts checked, then the stated direction |
| Management explanation, forward-looking | LLM + code guard | LLM must return a verbatim quote; code rejects it unless it appears in the evidence and overlaps the claim |
| Insufficient evidence | code | the answer itself abstains |

## Limitations

- 50 questions (40 answerable): differences of a few questions are not statistically firm, and the agent-versus-critic comparison is not significant.
- One configuration of retrieval (top five, MiniLM, 180-word chunks) is used for all models; BM25 alone found no gold passage, probably a tokenizer problem that I did not test.
- The verifier misses wrong-fiscal-year claims in about a quarter to a third of injected cases, and it checks only revenue, net income, cost of revenue, operating income, EPS, margins, R&D and gross profit.
- One human annotator, and the judge model is also one of the evaluated models.
- The large models may have seen these public filings during training.
- `rag_verified_flag` (audit without blocking) is implemented but not evaluated.

## Beyond the paper: retrieval v2/v3

The paper's end-to-end numbers all use the submitted retriever, and it argues that missed evidence is the main bottleneck. After submission-ready work was done, I tested that claim by improving retrieval on a separate branch (`retrieval-v2`) without touching the submitted results (`runs.jsonl`, `scored.jsonl`). The v3 runs are in `runs_v3.jsonl` and `scored_v3.jsonl`.

**What changed:** a hard company and fiscal-year filter, query cleaning and expansion, a prior that favors table chunks for questions that ask for a figure, and fusion weighted 0.8 keyword / 0.2 vector.

**Retrieval (gold evidence in the top 5):**

| Set | Submitted | v3 |
|---|---|---|
| Dev, 40 answerable questions | 7 (17.5%) | 28 (70%) |
| Held-out, 100 new questions | 27 | 71 (MRR 0.175 to 0.553, p < 0.001) |

**End to end (40 answerable questions, correct / wrong / declined):**

| Model, condition | Submitted | v3 |
|---|---|---|
| Gemini, plain RAG | 8 / 5 / 27 | 32 / 1 / 7 |
| Gemini, verified | 3 / 0 / 37 | 13 / 1 / 26 |
| OpenAI, plain RAG | 8 / 5 / 27 | 31 / 3 / 6 |
| OpenAI, verified | 6 / 3 / 31 | 19 / 1 / 20 |

**What it shows:** better retrieval roughly quadruples correct answers for plain RAG, which supports the paper's diagnosis. With good retrieval the claim verifier is still conservative (it declines 26 of 40 on Gemini and 20 of 40 on OpenAI) and blocks few wrong answers, so the verifier becomes the next thing to tune.

**Caveats:** the retriever settings were chosen using the same 40 answerable questions, so the end-to-end numbers are optimistic, and the held-out retrieval result is the unbiased one. Wrong-answer counts are 1 to 3. The 10 unanswerable questions, Qwen and the agent conditions were not re-run with v3.

Reproduce (on `retrieval-v2`): `bash scripts/run_retrieval_v3_experiments.sh 1` then `... score`. Details are in `evaluation/RETRIEVAL_V2.md`.

## AI assistance

I used Claude (Anthropic) for coding help, analysis scripts and drafting. I am responsible for the results: numbers in the paper are generated by the scripts above from the committed runs, and the references were each checked against a source.
