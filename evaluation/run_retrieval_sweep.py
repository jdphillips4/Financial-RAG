"""Retrieval ablation sweep: how much does each retrieval change help? No LLM calls, no API cost.

    python -m evaluation.run_retrieval_sweep --questions evaluation/questions_eval50.json
    python -m evaluation.run_retrieval_sweep --questions evaluation/questions_eval50.json --rerank       # also run the (slow) cross-encoder rows
    python -m evaluation.run_retrieval_sweep --questions evaluation/questions_heldout.json --only "baseline,BM25 only + table prior x4" --out evaluation/results/retrieval_heldout

Choose a configuration on the 50-question set, FREEZE it, then run it once on the held-out set (make_heldout.py).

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

from evaluation.common import RESULTS_DIR, build_retrievers, load_questions, norm, question_targets, source_ok
from evaluation.metrics import KS, retrieval_metrics

# name -> kwargs for HybridRetriever.search_v2, or None for the original hybrid_fy (boost) retriever
CONFIGS = {
    "hybrid_fy (submitted baseline)": None,
    "v2: filter only": dict(clean=False, expand=False),
    "v2: filter + clean query": dict(clean=True, expand=False),
    "v2: filter + clean + expand  (= hybrid_v2)": dict(clean=True, expand=True),
    "v2: filter + clean + expand + table prior x1.5": dict(table_boost=1.5),
    "v2: filter + clean + expand + table prior x2.5": dict(table_boost=2.5),
    "v2: filter + clean + expand + table prior x4": dict(table_boost=4.0),
    "v2: filter + clean + expand + table prior x8": dict(table_boost=8.0),
    "v2: no filter, clean + expand": dict(filter_mode="none", clean=True, expand=True),
    "v2: vector only (filtered)": dict(keyword_weight=0.0),
    "v2: BM25 only (filtered)": dict(vector_weight=0.0),
    "BM25 only + table prior x2.5": dict(vector_weight=0.0, table_boost=2.5),
    "BM25 only + table prior x4": dict(vector_weight=0.0, table_boost=4.0),
    "BM25 only + table prior x8": dict(vector_weight=0.0, table_boost=8.0),
    "hybrid 0.8 BM25 / 0.2 vector + table prior x2.5": dict(vector_weight=0.2, keyword_weight=0.8, table_boost=2.5),
    "hybrid 0.8 BM25 / 0.2 vector + table prior x4": dict(vector_weight=0.2, keyword_weight=0.8, table_boost=4.0),
    # slow rows (cross-encoder on CPU); only with --rerank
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


def mcnemar_exact(gained, lost):
    """Two-sided exact McNemar p from discordant pairs."""
    from math import comb
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def evaluate(configs, questions, hybrid):
    """Run each (name, kwargs) over the answerable questions. Returns rows, per-question first ranks, hit@5 flags, category counts."""
    rows, per_q, hits5, by_cat = [], {}, {}, {}
    category_of = {q["id"]: q.get("category") or "?" for q in questions}
    max_k = max(KS)
    for name, kw in configs:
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
        hits5[name] = {qid: int(m["hit@5"]) for qid, m in metrics}
        cats = {}
        for qid, m in metrics:
            cats.setdefault(category_of[qid], []).append(int(m["hit@5"]))
        by_cat[name] = {c: (sum(v), len(v)) for c, v in cats.items()}
        print(f"{name:62s} hit@5 {row['hit@5']:>3.0f}/{n}  hit@20 {row['hit@20']:>3.0f}/{n}  MRR {row['mrr']:.3f}")
    return rows, per_q, hits5, by_cat


def attainable(questions, chunks):
    """Questions for which at least one gold snippet appears verbatim in some chunk of an acceptable filing.

    A question whose gold text is not in the corpus in that form (for example a value stored as 19,409,000 when the
    filing prints $19,409 in millions) cannot be a retrieval hit for ANY configuration, so it caps hit@k."""
    bodies = [norm(c.get("text")) for c in chunks]
    ok, missing = 0, []
    for q in questions:
        kind, targets = question_targets(q)
        if kind != "snippet":
            continue
        found = any(source_ok(c, q.get("acceptable_sources")) and any(t in b for t in targets) for c, b in zip(chunks, bodies))
        ok += found
        if not found:
            missing.append(q["id"])
    return ok, missing


def report(title, rows, per_q, hits5, by_cat, out, cap=None):
    base = rows[0]["config"]
    lines = [f"# {title}", "",
             "Gold passage in the top k, of %d answerable questions. hit@5 shows a 95%% Wilson interval; p is an exact paired "
             "McNemar test of hit@5 against the first row (gained/lost = questions the row hits that the baseline misses, and the reverse)." % rows[0]["n"], "",
             *([f"Attainable: gold text appears in the corpus for {cap[0]} of {rows[0]['n']} questions, so hit@k cannot exceed {cap[0]}. "
                f"No gold text found for: {', '.join(cap[1]) or 'none'}.", ""] if cap else []),
             "| configuration | hit@1 | hit@3 | hit@5 | hit@20 | full@5 | MRR | gained/lost vs baseline | p | ms/query |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lo, hi = wilson(r["hit@5"], r["n"])
        gained = sum(1 for q, h in hits5[r["config"]].items() if h and not hits5[base].get(q))
        lost = sum(1 for q, h in hits5[r["config"]].items() if not h and hits5[base].get(q))
        gl = "-" if r["config"] == base else f"{gained}/{lost}"
        pv = "-" if r["config"] == base else f"{mcnemar_exact(gained, lost):.3f}"
        lines.append(f"| {r['config']} | {r['hit@1']:.0f} | {r['hit@3']:.0f} | {r['hit@5']:.0f} ({lo:.0%}-{hi:.0%}) | {r['hit@20']:.0f} | "
                     f"{r['full@5']:.0f} | {r['mrr']:.3f} | {gl} | {pv} | {r['ms_per_query']:.0f} |")
    cats = sorted({c for d in by_cat.values() for c in d})
    lines += ["", "## hit@5 by question category", "", "| configuration | " + " | ".join(cats) + " |", "|---|" + "---|" * len(cats)]
    for r in rows:
        lines.append(f"| {r['config']} | " + " | ".join(
            f"{by_cat[r['config']].get(c, (0, 0))[0]}/{by_cat[r['config']].get(c, (0, 0))[1]}" for c in cats) + " |")
    lines.append("")
    open(out + ".md", "w", encoding="utf-8").write("\n".join(lines))
    json.dump({"rows": rows, "first_relevant_rank": per_q, "hit@5": hits5}, open(out + ".json", "w"), indent=1)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=None)
    ap.add_argument("--rerank", action="store_true", help="also run the cross-encoder rows (slow, downloads ~90 MB once)")
    ap.add_argument("--only", default=None, help="comma-separated substrings; run only configurations whose name contains one (the baseline is always kept)")
    ap.add_argument("--confirm", default=None, metavar="HELDOUT.json",
                    help="after the sweep, pick the best configuration by a fixed rule (most hit@5, then highest MRR, then the "
                         "simpler/earlier one) and run ONLY it and the baseline on this held-out question file")
    ap.add_argument("--out", default=str(RESULTS_DIR / "retrieval_sweep"))
    args = ap.parse_args()

    questions = [q for q in load_questions(args.questions) if not q.get("should_abstain")]
    hybrid = build_retrievers(["hybrid"])["hybrid"]

    chosen = []
    for name, kw in CONFIGS.items():
        if kw and kw.get("rerank") and not args.rerank:
            continue
        if args.only and kw is not None and not any(t.strip().lower() in name.lower() for t in args.only.split(",") if t.strip()):
            continue
        chosen.append((name, kw))
    rows, per_q, hits5, by_cat = evaluate(chosen, questions, hybrid)
    chunk_list = hybrid.bm25.chunks
    cap = attainable(questions, chunk_list)
    print("\n" + report("Retrieval sweep", rows, per_q, hits5, by_cat, args.out, cap))

    if args.confirm:
        # fixed rule, decided before looking at the held-out set: most hit@5, then highest MRR, then earliest in the list
        best = max(rows[1:], key=lambda r: (r["hit@5"], r["mrr"], -rows.index(r)))
        print(f"\nSelected on the development set: {best['config']}  (hit@5 {best['hit@5']:.0f}/{best['n']}, MRR {best['mrr']:.3f})")
        held = [q for q in load_questions(args.confirm) if not q.get("should_abstain")]
        pair = [c for c in chosen if c[0] in (rows[0]["config"], best["config"])]
        h_rows, h_per_q, h_hits5, h_cat = evaluate(pair, held, hybrid)
        out = args.out.replace("retrieval_sweep", "retrieval_heldout")
        out = out if out != args.out else args.out + "_heldout"
        print("\n" + report(f"Held-out confirmation (selected on the dev set: {best['config']})", h_rows, h_per_q, h_hits5, h_cat, out, attainable(held, chunk_list)))


if __name__ == "__main__":
    main()
