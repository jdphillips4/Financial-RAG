import numpy as np

from src.retrieval.bm25 import BM25Retriever
from src.retrieval.filters import parse_query_hints
from src.retrieval.query import clean_query, expand_query, wants_figures


# The configuration selected on the development questions (hit@5 28/40) and confirmed on 100 held-out questions.
BEST_V2 = dict(vector_weight=0.2, keyword_weight=0.8, table_boost=2.5)


class HybridRetriever:
    """Reciprocal-rank fusion of vector + BM25, with optional fiscal-year boost.

    Same output keys as before (vector_rank, keyword_rank, hybrid_score, ...), so
    existing scripts keep working. New: `boost_fiscal_year=True` multiplies the
    fused score of chunks whose company / fiscal_year / filing_type match hints in the query.
    """

    def __init__(self, vector_store=None, bm25=None):
        if vector_store is None:
            from src.retrieval.vector_store import VectorStore  # heavy import, keep lazy
            vector_store = VectorStore()
        self.vector_store = vector_store
        self.bm25 = bm25 or BM25Retriever()
        self.reranker = None
        self._meta = None

    def build(self):
        self.vector_store.build()

    def search(
        self,
        query,
        top_k=5,
        vector_weight=0.5,
        keyword_weight=0.5,
        rrf_k=60,
        boost_fiscal_year=False,
        fy_boost=1.6,
        form_boost=1.25,
        company_boost=2.0,
        pool=None,
    ):
        # Over-fetch so the boost has real candidates to promote.
        pool = pool or max(top_k * 6, 30)

        vector_results = self.vector_store.search(query, top_k=pool)
        keyword_results = self.bm25.search(query, top_k=pool)

        combined = {}

        def entry(result):
            return combined.setdefault(
                result["chunk_id"],
                {"chunk": result, "vector_rank": None, "keyword_rank": None,
                 "vector_score": None, "keyword_score": None, "rrf_score": 0.0},
            )

        for rank, result in enumerate(vector_results, start=1):
            e = entry(result)
            e["vector_rank"], e["vector_score"] = rank, result["score"]
            e["rrf_score"] += vector_weight / (rrf_k + rank)

        for rank, result in enumerate(keyword_results, start=1):
            e = entry(result)
            e["keyword_rank"], e["keyword_score"] = rank, result["score"]
            e["rrf_score"] += keyword_weight / (rrf_k + rank)

        hints = parse_query_hints(query) if boost_fiscal_year else None

        results = []
        for item in combined.values():
            chunk = item["chunk"].copy()
            score = item["rrf_score"]

            if hints:
                if hints["tickers"] and chunk.get("ticker") in hints["tickers"]:
                    score *= company_boost
                if hints["fiscal_years"] and chunk.get("fiscal_year") in hints["fiscal_years"]:
                    score *= fy_boost
                if hints["filing_type"] and chunk.get("filing_type") == hints["filing_type"]:
                    score *= form_boost

            chunk["vector_rank"] = item["vector_rank"]
            chunk["keyword_rank"] = item["keyword_rank"]
            chunk["vector_score"] = item["vector_score"]
            chunk["keyword_score"] = item["keyword_score"]
            chunk["hybrid_score"] = score
            results.append(chunk)

        results.sort(key=lambda x: x["hybrid_score"], reverse=True)
        return results[:top_k]

    # ------------------------------------------------------------------ retrieval v2
    def _chunk_meta(self):
        if self._meta is None:
            chunks = self.bm25.chunks
            self._meta = {
                "ticker": np.array([c.get("ticker") or "" for c in chunks]),
                "fy": np.array([c.get("fiscal_year") or -1 for c in chunks]),
                "form": np.array([c.get("filing_type") or "" for c in chunks]),
            }
        return self._meta

    def _candidate_mask(self, hints, filter_mode, fy_window, min_candidates):
        """Boolean mask of chunks allowed by the question's company / fiscal-year / form hints.

        'hard' keeps only chunks matching every hint the question gives. If that leaves fewer than
        `min_candidates` chunks (the hint was wrong or the filing is not in the corpus), the filter is
        relaxed step by step (drop form -> drop year -> drop company) so a question never gets nothing.
        Returns (mask, level) where level 0 = every hint applied.
        """
        meta = self._chunk_meta()
        n = len(meta["fy"])
        if filter_mode == "none":
            return np.ones(n, dtype=bool), -1
        years = sorted({y + k for y in hints["fiscal_years"] for k in range(fy_window + 1)})
        steps = [(True, True, True), (True, True, False), (True, False, False), (False, False, False)]
        for level, (use_t, use_y, use_f) in enumerate(steps):
            mask = np.ones(n, dtype=bool)
            if use_t and hints["tickers"]:
                mask &= np.isin(meta["ticker"], hints["tickers"])
            if use_y and years:
                mask &= np.isin(meta["fy"], years)
            if use_f and hints["filing_type"]:
                mask &= meta["form"] == hints["filing_type"]
            if mask.sum() >= min_candidates:
                return mask, level
        return np.ones(n, dtype=bool), len(steps)

    def search_v2(
        self,
        query,
        top_k=5,
        filter_mode="hard",      # "hard": search only the filing(s) the question names; "none": whole corpus
        clean=True,              # strip role-play preambles / formatting instructions before searching
        expand=True,             # append the wording filings use (COGS -> cost of revenue, ...)
        rerank=False,            # rerank the candidate pool with a cross-encoder
        pool=None,
        vector_weight=0.5,
        keyword_weight=0.5,
        rrf_k=60,
        fy_window=0,             # also allow filings up to N fiscal years AFTER the named year (comparative columns)
        min_candidates=20,
        table_boost=1.0,         # >1 favours table chunks for figure questions (not for "why / what drove" questions)
    ):
        """Filtered hybrid retrieval. Uses only the question text (company / year hints), never the gold evidence.

        Same output keys as `search`, plus `filter_level` (0 = all hints applied; higher = filter was relaxed).
        """
        pool = pool or (100 if rerank else 60)   # fixed, so top_k=5 is exactly the first 5 of top_k=20
        hints = parse_query_hints(query)
        q_dense = clean_query(query) if clean else query
        q_sparse = expand_query(q_dense) if expand else q_dense

        mask, level = self._candidate_mask(hints, filter_mode, fy_window, min_candidates)
        idx = np.flatnonzero(mask)

        v_scores = self.vector_store.score_all(q_dense)[idx] if vector_weight else None
        b_scores = self.bm25.score_all(q_sparse)[idx] if keyword_weight else None

        combined = {}

        def add(pos, rank, weight, kind, score):
            e = combined.setdefault(int(idx[pos]), {"rrf": 0.0, "vector_rank": None, "keyword_rank": None,
                                                    "vector_score": None, "keyword_score": None})
            e["rrf"] += weight / (rrf_k + rank)
            e[f"{kind}_rank"], e[f"{kind}_score"] = rank, float(score)

        if v_scores is not None:
            for rank, pos in enumerate(np.argsort(-v_scores, kind="stable")[:pool], start=1):
                add(pos, rank, vector_weight, "vector", v_scores[pos])
        if b_scores is not None:
            for rank, pos in enumerate(np.argsort(-b_scores, kind="stable")[:pool], start=1):
                if b_scores[pos] <= 0:
                    break
                add(pos, rank, keyword_weight, "keyword", b_scores[pos])

        if table_boost != 1.0 and wants_figures(q_dense):
            for ci, e in combined.items():
                if self.bm25.chunks[ci].get("chunk_type") == "table":
                    e["rrf"] *= table_boost

        ordered = sorted(combined.items(), key=lambda kv: -kv[1]["rrf"])[:pool]
        candidates = []
        for ci, e in ordered:
            c = self.bm25.chunks[ci].copy()
            c.update(vector_rank=e["vector_rank"], keyword_rank=e["keyword_rank"], vector_score=e["vector_score"],
                     keyword_score=e["keyword_score"], hybrid_score=e["rrf"], filter_level=level)
            candidates.append(c)

        if rerank:
            if self.reranker is None:
                from src.retrieval.rerank import CrossEncoderReranker
                self.reranker = CrossEncoderReranker()
            return self.reranker.rerank(q_dense, candidates, top_k)
        return candidates[:top_k]
