"""Why does retrieval miss? For each answerable question, find the GOLD chunk(s) and report where each retriever
ranks the best one (rank 1 = top). No LLM calls.

    python -m evaluation.diagnose_retrieval --questions evaluation/questions_eval50.json
    python -m evaluation.diagnose_retrieval --questions evaluation/questions_eval50.json --show 12 --no-vector

Reading it: rank 6-50 -> a re-ranking / top-k fix can work; rank in the hundreds or 'not found' -> chunking or
indexing problem; BM25 score 0 for the gold chunk -> tokenisation / index problem (a bug, not weak retrieval).
"""

import argparse
import statistics

import numpy as np

from evaluation.common import gold_chunks_for, load_chunks, load_questions
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.tokenize import tokenize

BUCKETS = (5, 20, 100, 1000)


def rank_in(results, gold_ids):
    for i, r in enumerate(results, 1):
        if r["chunk_id"] in gold_ids:
            return i
    return None


def label(c):
    return f"{c.get('ticker')} {c.get('filing_type')} FY{c.get('fiscal_year')} {c.get('chunk_type') or ''} [{c['chunk_id']}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=None)
    ap.add_argument("--show", type=int, default=8, help="how many questions to print in detail")
    ap.add_argument("--no-vector", action="store_true", help="skip the embedding model (BM25 + gold-chunk checks only)")
    ap.add_argument("--depth", type=int, default=1000)
    args = ap.parse_args()

    chunks = load_chunks()
    questions = [q for q in load_questions(args.questions) if not q.get("should_abstain")]
    bm25 = BM25Retriever(chunks=chunks)
    index_of = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    vector = hybrid = None
    if not args.no_vector:
        from src.retrieval.hybrid_retriever import HybridRetriever
        from src.retrieval.vector_store import VectorStore
        vector = VectorStore()
        hybrid = HybridRetriever(vector_store=vector, bm25=bm25)

    rows, shown = [], 0
    for q in questions:
        gold = gold_chunks_for(q, chunks)
        if not gold:
            continue
        gold_ids = {c["chunk_id"] for c in gold}
        qtok = tokenize(q["question"])
        scores = np.asarray(bm25.bm25.get_scores(qtok))
        best_gold = max(gold_ids, key=lambda g: scores[index_of[g]])
        gscore = float(scores[index_of[best_gold]])
        bm_rank = int((scores > gscore).sum()) + 1 if gscore > 0 else None
        row = {"qid": q["id"], "category": q.get("category"), "n_gold": len(gold_ids),
               "bm25": bm_rank, "bm25_gold_score": round(gscore, 2), "bm25_top_score": round(float(scores.max()), 2)}
        if vector:
            row["vector"] = rank_in(vector.search(q["question"], top_k=args.depth), gold_ids)
            row["hybrid_fy"] = rank_in(hybrid.search(q["question"], top_k=args.depth, boost_fiscal_year=True), gold_ids)
        rows.append(row)

        if shown < args.show:
            shown += 1
            top = chunks[int(scores.argmax())]
            gchunk = chunks[index_of[best_gold]]
            overlap = sorted(set(qtok) & set(tokenize(gchunk.get("search_text") or gchunk["text"])))
            print(f"\n--- {q['id']} ({q.get('category')}): {q['question'][:110]}")
            print(f"  query tokens   : {qtok}")
            print(f"  gold chunk     : {label(gchunk)}  ({len(gold_ids)} gold chunk(s))")
            print(f"    text         : {gchunk['text'][:200]!r}")
            print(f"    shared tokens: {overlap}")
            print(f"  BM25 top chunk : {label(top)}  score {scores.max():.2f}  (gold score {gscore:.2f}, gold rank {bm_rank})")
            print(f"    text         : {top['text'][:160]!r}")
            if vector:
                print(f"  ranks of gold  : bm25={bm_rank} vector={row['vector']} hybrid_fy={row['hybrid_fy']}")

    if not rows:
        print("No question has a gold chunk in chunks.json (snippets not found in any chunk). That itself is the problem:"
              " the gold snippets and the chunk text do not match.")
        return
    print(f"\n=== Rank of the best gold chunk, {len(rows)} questions (None = not in top {args.depth}) ===")
    for mode in ("bm25", "vector", "hybrid_fy"):
        if mode not in rows[0]:
            continue
        ranks = [r[mode] for r in rows]
        found = [x for x in ranks if x]
        parts = [f"<= {b}: {sum(1 for x in found if x <= b)}/{len(ranks)}" for b in BUCKETS]
        med = statistics.median(found) if found else None
        zero = sum(1 for r in rows if mode == "bm25" and r["bm25_gold_score"] == 0)
        print(f"{mode:10s} {'  '.join(parts)}  | missing: {len(ranks) - len(found)}  median rank: {med}"
              + (f"  | gold chunk BM25 score 0: {zero}" if mode == "bm25" else ""))
    gold_counts = [r["n_gold"] for r in rows]
    print(f"\ngold chunks per question: min {min(gold_counts)}, median {statistics.median(gold_counts)}, max {max(gold_counts)}")


if __name__ == "__main__":
    main()
