"""Error analysis for one retrieval configuration: where do the misses come from? No LLM calls.

    python -m evaluation.retrieval_failures --questions evaluation/questions_eval50.json
    python -m evaluation.retrieval_failures --questions evaluation/questions_heldout.json --config "hybrid 0.8 BM25 / 0.2 vector + table prior x2.5"

For every answerable question whose gold passage is NOT in the top 5, prints the gold chunk(s) (type, section, where
they rank, first words) next to what was retrieved instead, then a summary: what kind of chunk the gold evidence is,
and how many misses are 'near' (gold ranked 6-20) versus 'far' (not in the top 60). Writes
evaluation/results/retrieval_failures.md.
"""

import argparse
from collections import Counter

from evaluation.common import RESULTS_DIR, build_retrievers, gold_chunks_for, load_chunks, load_questions
from evaluation.metrics import retrieval_metrics
from evaluation.run_retrieval_sweep import CONFIGS


def short(text, n=110):
    return " ".join((text or "").split())[:n]


def describe(c):
    return f"{c.get('chunk_type') or '?'} | FY{c.get('fiscal_year')} | {short(c.get('section'), 40)} | {short(c.get('text'))}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=None)
    ap.add_argument("--config", default="hybrid 0.8 BM25 / 0.2 vector + table prior x2.5", help="a name from run_retrieval_sweep.CONFIGS")
    ap.add_argument("--out", default=str(RESULTS_DIR / "retrieval_failures.md"))
    args = ap.parse_args()
    if args.config not in CONFIGS or CONFIGS[args.config] is None:
        raise SystemExit("unknown --config; choose a v2 name from run_retrieval_sweep.CONFIGS")
    kw = CONFIGS[args.config]

    questions = [q for q in load_questions(args.questions) if not q.get("should_abstain")]
    chunks = load_chunks()
    hybrid = build_retrievers(["hybrid"])["hybrid"]

    gold_types, gold_sections, near, far, lines, n_eval, n_miss = Counter(), Counter(), 0, 0, [], 0, 0
    unmatchable = []
    for q in questions:
        results = hybrid.search_v2(q["question"], top_k=100, **kw)
        m = retrieval_metrics(results, q)
        if m is None:
            continue
        n_eval += 1
        gold = gold_chunks_for(q, chunks)
        for g in gold:
            gold_types[g.get("chunk_type") or "?"] += 1
            gold_sections[short(g.get("section"), 14)] += 1
        if not gold:
            unmatchable.append(q["id"])
        if m["hit@5"]:
            continue
        n_miss += 1
        rank = {c["chunk_id"]: i for i, c in enumerate(results, 1)}
        gold_ranks = sorted(rank[g["chunk_id"]] for g in gold if g["chunk_id"] in rank)
        if gold_ranks and gold_ranks[0] <= 20:
            near += 1
        else:
            far += 1
        lines += [f"### {q['id']} ({q.get('category')}) - first gold rank: {gold_ranks[0] if gold_ranks else 'not in top 60'}",
                  f"Q: {short(q['question'], 220)}",
                  "Gold: " + " || ".join(short(s, 90) for s in q.get("gold_evidence_snippets") or []),
                  "Gold chunk(s): " + (" ;; ".join(describe(g) for g in gold[:2]) or "none found in corpus"),
                  "Retrieved instead:"] + [f"  {i}. {describe(c)}" for i, c in enumerate(results[:3], 1)] + [""]

    head = [f"# Retrieval failures - {args.config}", "",
            f"{n_miss} of {n_eval} answerable questions miss the top 5. Of these, gold ranks 6-20 for {near} ('near': a better "
            f"ordering would fix them) and is outside the top 20 for {far} ('far': the candidate pool lacks it).",
            f"Chunk type of all gold chunks: {dict(gold_types)}",
            f"Section of all gold chunks: {dict(gold_sections.most_common(8))}",
            f"Questions whose gold text is not in the corpus (cannot be hit by any configuration): {len(unmatchable)} - {', '.join(unmatchable) or 'none'}", ""]
    text = "\n".join(head + lines)
    open(args.out, "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
