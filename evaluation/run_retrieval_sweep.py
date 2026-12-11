"""Retrieval ablation sweep: how much does each retrieval change help? No LLM calls, no API cost.

    python -m evaluation.run_retrieval_sweep --questions evaluation/questions_eval50.json
    python -m evaluation.run_retrieval_sweep --questions evaluation/questions_eval50.json --no-rerank   # skip the cross-encoder download

Scores every configuration on the answerable questions with gold evidence (same metrics as run_retrieval_eval:
hit@k = a gold snippet is in the top k; full@5 = every gold snippet is; MRR) and writes
evaluation/results/retrieval_sweep.md and retrieval_sweep.json.

Read the result with two cautions: (1) the filter uses the company and fiscal year named in the question, which
every question in this set states, so the gain is an upper bound for questions that do not; (2) the synonym list
was written after reading these questions, so confirm on questions it was not written from (for example a fresh
`generate_xbrl_questions --seed ...` set).
"""

import argparse
import json
import statistics
import time
from math import sqrt

from evaluation.common import RESULTS_DIR, build_retrievers, load_questions
from evaluation.metrics import KS, retrieval_metrics

# name -> kwargs for HybridRetriever.search_v2, or None for the original hybrid_fy (boost) retriever
CONFIGS = {
    "hybrid_fy (submitted baseline)": None,
    "v2: filter only": dict(clean=False, expand=False),
    "v2: filter + clean query": dict(clean=True, expand=False),
    "v2: filter + clean + expand  (= hybrid_v2)": dict(clean=True, expand=True),
    "v2: filter + clean + expand + table prior x1.5": dict(table_boost=1.5),
    "v2: filter + clean + expand + table prior x2.5": dict(table_boost=2.5),
    "v2: no filter, clean + expand": dict(filter_mode="none", clean=True, expand=True),
    "v2: vector only (filtered)": dict(keyword_weight=0.0),
    "v2: BM25 only (filtered)": dict(vector_weight=0.0),
    "v2: filter + clean + expand + rerank  (= hybrid_v2_rerank)": dict(rerank=True),
    "v2: ... + rerank + table prior x1.5": dict(rerank=True, table_boost=1.5),
}


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=None)
    ap.add_argument("--no-rerank", action="store_true", help="skip the cross-encoder configuration")
    ap.add_argument("--out", default=str(RESULTS_DIR / "retrieval_sweep"))
    args = ap.parse_args()

    questions = [q for q in load_questions(args.questions) if not q.get("should_abstain")]
    hybrid = build_retrievers(["hybrid"])["hybrid"]
    max_k = max(KS)

    rows, per_q = [], {}
    for name, kw in CONFIGS.items():
        if kw and kw.get("rerank") and args.no_rerank:
            continue
        ms, metrics = [], []
        for q in questions:
            t = time.perf_counter()
            if kw is None:
                res = hybrid.search(q["question"], top_k=max_k, boost_fiscal_year=True)
            else:
                res = hybrid.search_v2(q["question"], top_k=max_k, **kw)
            ms.append((time.perf_counter() - t) * 1000)
            m = retrieval_metrics(res, q)
            if m is not None:
                metrics.append((q["id"], m))
        n = len(metrics)
        row = {"config": name, "n": n, "mrr": statistics.mean(m["mrr"] for _, m in metrics),
               "ms_per_query": statistics.mean(ms)}
        for k in KS:
            row[f"hit@{k}"] = sum(m[f"hit@{k}"] for _, m in metrics)
        row["full@5"] = sum(m["full@5"] for _, m in metrics)
        rows.append(row)
        per_q[name] = {qid: m["first_relevant_rank"] for qid, m in metrics}
        print(f"{name:62s} hit@5 {row['hit@5']:>2}/{n}  hit@20 {row['hit@20']:>2}/{n}  MRR {row['mrr']:.3f}")

    lines = ["# Retrieval sweep", "",
             "Gold passage in the top k, of %d answerable questions (95%% Wilson interval for hit@5 in brackets)." % rows[0]["n"], "",
             "| configuration | hit@1 | hit@3 | hit@5 | hit@20 | full@5 | MRR | ms/query |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lo, hi = wilson(r["hit@5"], r["n"])
        lines.append(f"| {r['config']} | {r['hit@1']} | {r['hit@3']} | {r['hit@5']} ({lo:.0%}-{hi:.0%}) | {r['hit@20']} | "
                     f"{r['full@5']} | {r['mrr']:.3f} | {r['ms_per_query']:.0f} |")
    open(args.out + ".md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    json.dump({"rows": rows, "first_relevant_rank": per_q}, open(args.out + ".json", "w"), indent=1)
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
