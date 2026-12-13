"""Offline tests for retrieval v2 (filter, query clean-up, rerank). No models, no corpus.

    pytest tests/test_retrieval_v2.py -q
"""

import numpy as np

from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.query import clean_query, expand_query, wants_figures
from src.retrieval.rerank import CrossEncoderReranker


def make_chunks():
    chunks = []
    for ticker in ("NVDA", "AMD"):
        for fy in (2022, 2023, 2024):
            for i in range(25):
                chunks.append({"chunk_id": f"{ticker}_{fy}_{i}", "ticker": ticker, "fiscal_year": fy,
                               "filing_type": "10-K", "text": f"{ticker} {fy} revenue passage {i}"})
    return chunks


class FakeBM25:
    def __init__(self, chunks, boost_id=None):
        self.chunks, self.boost_id = chunks, boost_id

    def score_all(self, query):
        s = np.ones(len(self.chunks))
        for i, c in enumerate(self.chunks):
            if c["chunk_id"] == self.boost_id:
                s[i] = 10.0
        return s


class FakeVectors:
    def __init__(self, chunks, boost_id=None):
        self.chunks, self.boost_id = chunks, boost_id

    def score_all(self, query):
        s = np.linspace(0.1, 0.2, len(self.chunks))
        for i, c in enumerate(self.chunks):
            if c["chunk_id"] == self.boost_id:
                s[i] = 0.9
        return s


def retriever(boost_id=None):
    chunks = make_chunks()
    return HybridRetriever(vector_store=FakeVectors(chunks, boost_id), bm25=FakeBM25(chunks, boost_id))


def test_hard_filter_keeps_only_named_company_and_year():
    # the best-scoring chunk is from AMD FY2022, but the question names NVIDIA fiscal 2023
    r = retriever(boost_id="AMD_2022_3")
    res = r.search_v2("What was NVIDIA's revenue in fiscal 2023?", top_k=5)
    assert len(res) == 5
    assert {(c["ticker"], c["fiscal_year"]) for c in res} == {("NVDA", 2023)}
    assert all(c["filter_level"] == 0 for c in res)


def test_filter_none_can_return_the_wrong_filing():
    r = retriever(boost_id="AMD_2022_3")
    res = r.search_v2("What was NVIDIA's revenue in fiscal 2023?", top_k=3, filter_mode="none")
    assert res[0]["chunk_id"] == "AMD_2022_3"


def test_two_named_years_keep_both_filings():
    r = retriever()
    res = r.search_v2("How did AMD revenue change from FY2022 to FY2023?", top_k=24)
    assert {(c["ticker"], c["fiscal_year"]) for c in res} == {("AMD", 2022), ("AMD", 2023)}


def test_fy_window_adds_later_filings():
    r = retriever()
    res = r.search_v2("AMD revenue fiscal 2022", top_k=36, fy_window=1)
    assert {c["fiscal_year"] for c in res} == {2022, 2023}


def test_filter_relaxes_when_filing_missing():
    r = retriever()
    res = r.search_v2("What was AMD's revenue in fiscal 2030?", top_k=5)   # no FY2030 filing in the corpus
    assert len(res) == 5 and {c["ticker"] for c in res} == {"AMD"}
    assert res[0]["filter_level"] >= 2          # the year constraint was dropped, the company kept


def test_no_hints_searches_everything():
    r = retriever(boost_id="AMD_2022_3")
    res = r.search_v2("What drove the change in gross margin?", top_k=3)
    assert res[0]["chunk_id"] == "AMD_2022_3"


def test_output_keys_match_the_original_retriever():
    res = retriever().search_v2("NVIDIA revenue fiscal 2023", top_k=2)
    for key in ("chunk_id", "text", "vector_rank", "keyword_rank", "hybrid_score", "ticker"):
        assert key in res[0]


def test_rerank_reorders_the_pool():
    r = retriever()
    r.reranker = CrossEncoderReranker(scorer=lambda pairs: [1.0 if "passage 7" in t else 0.0 for _, t in pairs])
    res = r.search_v2("NVIDIA revenue fiscal 2023", top_k=2, rerank=True)
    assert "passage 7" in res[0]["text"] and "rerank_score" in res[0]


def test_clean_query_strips_roleplay_and_formatting():
    q = ("You are an investment banker and your only resource(s) to answer the following question is (are): "
         "the statement of financial position and the cash flow statement. Here's the question: what is the "
         "FY2015 operating cash flow ratio for Adobe? Operating cash flow ratio is defined as: cash from "
         "operations / total current liabilities.")
    cleaned = clean_query(q)
    assert cleaned.startswith("what is the FY2015 operating cash flow ratio for Adobe")
    assert "investment banker" not in cleaned

    q2 = ("Answer the following question as if you are an equity research analyst and have lost internet "
          "connection so you do not have access to financial metric providers. What is the FY2015 D&A for Adobe?")
    assert clean_query(q2).startswith("What is the FY2015 D&A for Adobe")

    q3 = "What is the FY2016 COGS for Microsoft? Please state answer in USD millions. Round your answer to two decimal places."
    assert "decimal" not in clean_query(q3) and "USD millions" not in clean_query(q3)
    assert "COGS" in clean_query(q3)


def test_clean_query_never_returns_empty():
    assert clean_query("Here's the question:") != ""


def test_expand_query_adds_filing_wording_once():
    out = expand_query("What is the FY2016 COGS for Microsoft?")
    assert out.startswith("What is the FY2016 COGS for Microsoft?") and "cost of revenue" in out
    assert expand_query("Who is the CEO?") == "Who is the CEO?"
    assert expand_query("operating cash flow and cash from operations").count("net cash provided by operating activities") == 1


def test_table_boost_promotes_table_chunks_for_figure_questions_only():
    chunks = make_chunks()
    for c in chunks:
        if c["chunk_id"] == "NVDA_2023_3":
            c["chunk_type"] = "table"
    r = HybridRetriever(vector_store=FakeVectors(chunks), bm25=FakeBM25(chunks))
    plain = r.search_v2("NVIDIA revenue in fiscal 2023", top_k=1)
    boosted = r.search_v2("NVIDIA revenue in fiscal 2023", top_k=1, table_boost=50.0)
    assert plain[0]["chunk_id"] != "NVDA_2023_3" and boosted[0]["chunk_id"] == "NVDA_2023_3"
    why = r.search_v2("Why did NVIDIA revenue change in fiscal 2023?", top_k=1, table_boost=50.0)
    assert why[0]["chunk_id"] != "NVDA_2023_3"      # explanation questions are not pushed to tables


def test_wants_figures():
    assert wants_figures("What was Adobe's FY2022 operating margin?")
    assert not wants_figures("What drove operating margin change as of FY22 for AMD?")


def test_top_k_does_not_change_the_ranking():
    r = retriever(boost_id="NVDA_2023_9")
    ids5 = [c["chunk_id"] for c in r.search_v2("NVIDIA revenue fiscal 2023", top_k=5, table_boost=2.0)]
    ids20 = [c["chunk_id"] for c in r.search_v2("NVIDIA revenue fiscal 2023", top_k=20, table_boost=2.0)]
    assert ids5 == ids20[:5]


def test_best_preset_matches_the_sweep_row():
    from evaluation.run_retrieval_sweep import CONFIGS
    from src.retrieval.hybrid_retriever import BEST_V2
    assert CONFIGS["hybrid 0.8 BM25 / 0.2 vector + table prior x2.5"] == BEST_V2


def test_attainable_flags_gold_text_missing_from_corpus():
    from evaluation.run_retrieval_sweep import attainable
    chunks = [{"chunk_id": "a", "ticker": "ADBE", "fiscal_year": 2023, "text": "Total revenue | $19,409 | $17,606"}]
    present = {"id": "q1", "gold_evidence_snippets": ["Total revenue $19,409"]}
    missing = {"id": "q2", "gold_evidence_snippets": ["19,409,000"]}      # value stored in dollars, filing prints millions
    assert attainable([present, missing], chunks) == (1, ["q2"])


def test_compare_runs_outcomes():
    from evaluation.compare_runs import mcnemar, outcome
    assert outcome({"should_abstain": False, "abstained": True}) == "declined"
    assert outcome({"should_abstain": False, "abstained": False, "correct": True}) == "correct"
    assert outcome({"should_abstain": True}) is None
    assert mcnemar(0, 0) == 1.0 and abs(mcnemar(5, 0) - 0.0625) < 1e-9


def test_v3_runs_cannot_overwrite_submitted_results():
    import pytest
    from evaluation.run_experiments import refuse_to_mix
    default = "evaluation/results/runs.jsonl"
    with pytest.raises(SystemExit):
        refuse_to_mix(["hybrid_v3"], default, default, "hybrid_fy")
    with pytest.raises(SystemExit):
        refuse_to_mix(["agent"], default, default, "hybrid_v3")          # AGENT_RETRIEVAL_MODE=hybrid_v3
    refuse_to_mix(["hybrid_fy", "agent"], default, default, "hybrid_fy")  # the original setup is unaffected
    refuse_to_mix(["hybrid_v3"], "evaluation/results/runs_v3.jsonl", default, "hybrid_v3")
