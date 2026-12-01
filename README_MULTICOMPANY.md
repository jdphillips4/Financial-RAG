# Financial-RAG: multi-company + claim verification (answers the Nov 27 feedback)

Nothing here touches your repo. Copy the folders over your project, review the diffs, commit what you want.
This bundle REPLACES the earlier "additions" zip (it includes everything in it). `README.md` of your repo is untouched.

## What changed, in terms of the feedback
| feedback | what this bundle does |
|---|---|
| ready-made slice instead of 50+ hand questions | `evaluation/import_financebench.py` (18 FinanceBench 10-K questions: AMD, Adobe, Microsoft, Amazon) + `evaluation/generate_xbrl_questions.py` (numeric questions straight from SEC XBRL for all six companies) |
| hand effort only for unanswerable/adversarial | `evaluation/generate_adversarial.py` makes unanswerable questions and a perturbed-claim test set by template, no annotation |
| 1-2 more companies / not just NVIDIA | NVIDIA, **Qualcomm**, AMD, Adobe, Microsoft, Amazon (`src/config.py` COMPANIES). Qualcomm is NOT in FinanceBench's public set, so it uses the XBRL generator only. |
| explain splitter + verifier | `src/verification/claims.py` and `verify.py` (docstrings state prompt vs code per claim type; table below) |
| first full comparison table ASAP | `python -m evaluation.analyze` prints "Main comparison (four conditions)" |

## Prompt vs code, per claim type (use this in the report)
| claim type | who decides | how |
|---|---|---|
| splitting + type label | LLM prompt, then CODE | LLM returns JSON claims; code re-extracts numbers/scale/year/company/metric from the claim text with regexes; bad JSON -> sentence-split fallback |
| reported fact | CODE only | find the table row naming the metric, map the column to a fiscal year from the table header, compare numbers within the claim's own rounding. Right row+year -> supported; different number for that metric+year -> contradicted; else unsupported |
| calculation | CODE only | each input verified as a reported fact, then recomputed with `src/tools/calculator.py` and compared with the claimed result |
| cross-period | CODE only | per-year facts verified, then the stated direction checked against the verified values |
| management explanation | LLM + CODE guard | LLM must return a verbatim quote; code rejects it unless the quote is really in the evidence, overlaps the claim, and contains cause wording |
| causal / forward-looking | LLM + CODE guard | same, plus code downgrades to "extrapolated" if the claim sounds certain (will) and the quote is hedged (may/could) |
| insufficient evidence | CODE | the answer itself abstains |

Gate (code, not LLM): after one revision round, any claim still contradicted/unsupported/extrapolated -> the system abstains.

## The four conditions (+1 ablation)
`direct` = LLM-only | `hybrid_fy` = RAG | `rag_calc` = RAG + calculator | `rag_verified` = RAG + claim verification
| `rag_verified_flag` = audits claims but never revises/abstains (isolates what the *gate* adds).

## config.py
Replace yours with `src/config.py` here. Decisions for you: `GEMINI_MODEL` (default `gemini-2.5-flash`),
chunk size 180 (for MiniLM). Put your real contact in `.env` only: `SEC_USER_AGENT="Your Name you@school.edu"`.
Verify the CIKs once: the downloader prints a WARNING if a CIK returns the wrong company name.

## Run order
```bash
pip install -r requirements.txt
pytest tests -q                                          # 38 offline tests, no keys

python -m src.ingestion.download_filings --dry-run       # check what it will fetch (and any missing years)
python -m src.ingestion.download_filings
python -m src.ingestion.parse_filings
python -m src.ingestion.chunk_documents                  # ONE combined data/processed/chunks.json

# questions (all programmatic)
python -m evaluation.generate_xbrl_questions --merge
python -m evaluation.import_financebench --map-evidence --merge
python -m evaluation.generate_adversarial questions --check-chunks --merge
python -m evaluation.generate_adversarial claims         # verifier test set
#   open questions.json: items with "needs_review": true have FinanceBench evidence that could not be aligned
#   to your chunks; fix with: python -m evaluation.annotate_evidence search "..." --ticker AMD --fy 2022

# first comparison table
python -m evaluation.run_retrieval_eval --modes bm25,vector,hybrid,hybrid_fy
python -m evaluation.run_experiments --models gemini:gemini-2.5-flash --modes direct,hybrid_fy,rag_calc,rag_verified,rag_verified_flag
python -m evaluation.score_runs --judge gemini:gemini-2.5-flash
python -m evaluation.analyze                             # evaluation/results/report.md + charts

# validate the verifier
python -m evaluation.run_verifier_test --evidence oracle      # checker alone
python -m evaluation.run_verifier_test --evidence hybrid_fy   # checker + retrieval

# other models, same fixed questions
python -m evaluation.run_experiments --models openai:gpt-4.1-mini,ollama:qwen3:8b --modes direct,hybrid_fy,rag_calc,rag_verified
```
Suggested order if time is short: Gemini on 4 conditions first -> that is your first table.

## Tested here vs not
Tested (38 offline tests + a synthetic 2-company end-to-end run): fiscal calendars for all six companies, downloader
(mocked SEC, incl. older-filing pages), parsing/chunking, company-aware retrieval boost, XBRL + FinanceBench + adversarial
generators, every verifier path, all four modes with a fake LLM, scoring and report.
NOT tested (needs your network/keys): real SEC downloads, real XBRL output, FAISS/sentence-transformers, live LLM calls,
FinanceBench evidence alignment against real parsed filings.

## Known limits (say them in the report)
- Reported-fact checking relies on table headers; if a header is not parsed, it falls back to "figure appears in that
  year's own filing" (`details.period_checked_from_header` = False). Report how often that happens.
- Reported-fact checking covers income-statement style rows and MD&A sentences; unusual tables may come out "unsupported".
- The LLM entailment path is only guarded, not proven: validate it on ~30 hand-labelled claims (2nd annotator on 20%).
- FinanceBench free-text answers need the LLM judge; hand-grade ~20 and report Cohen's kappa.
- FinanceBench evidence is PDF text; yours is SEC HTML, so some questions need hand review.
- A fiscal-year number found in the "wrong" column of an unparsed table can slip through (see first bullet).
