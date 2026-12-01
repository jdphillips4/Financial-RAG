"""Offline tests for the multi-company layer, the verifier and the agentic modes.

    pytest tests -q
"""

import json

from evaluation.generate_adversarial import perturbed_claims, unanswerable
from evaluation.generate_xbrl_questions import build_questions
from evaluation.import_financebench import map_evidence, parse_doc_name, parse_numeric_answer
from evaluation.common import source_ok
from evaluation.run_verifier_test import evaluate, summarize
from src.agents.modes import AGENTIC_MODES
from src.ingestion.chunk_documents import extract_metadata
from src.ingestion.download_filings import get_filings, select
from src.ingestion.fiscal import fiscal_info
from src.models.llm import FakeLLM
from src.pipeline import ABSTAIN_TOKEN, RAGPipeline, build_prompt
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.filters import parse_company_hints, parse_query_hints
from src.verification.claims import extract_mentions, make_claim, split_claims
from src.verification.verify import (
    parse_cell, verify_attribution, verify_calculation, verify_claims, verify_cross_period, verify_reported,
)


# ---------------------------------------------------------------- fiscal calendars / companies
def test_fiscal_calendars_per_company():
    assert fiscal_info("2025-09-28", "10-K", "QCOM") == (2025, "FY")
    assert fiscal_info("2024-12-29", "10-Q", "QCOM") == (2025, "Q1")
    assert fiscal_info("2023-06-30", "10-K", "MSFT") == (2023, "FY")
    assert fiscal_info("2023-12-01", "10-K", "ADBE") == (2023, "FY")
    assert fiscal_info("2021-01-02", "10-K", "AMD") == (2020, "FY")      # 53-week year ending Jan 2
    assert extract_metadata("2025-11-05_10-K_000080432825000100.html", {"000080432825000100": {
        "report_date": "2025-09-28", "form": "10-K"}}, "QCOM")["fiscal_year"] == 2025


def test_company_hints_and_source_ok():
    assert parse_company_hints("What was Qualcomm's revenue in fiscal 2024?") == ["QCOM"]
    assert parse_company_hints("Compare AMD and Adobe") == ["AMD", "ADBE"]
    assert parse_query_hints("Microsoft FY2023 10-K cash")["tickers"] == ["MSFT"]
    chunk = {"ticker": "AMD", "filing_type": "10-K", "fiscal_year": 2022}
    assert source_ok(chunk, [{"ticker": "AMD", "filing_type": "10-K", "fiscal_year": 2022}])
    assert not source_ok(chunk, [{"ticker": "NVDA", "filing_type": "10-K", "fiscal_year": 2022}])


def test_company_boost_in_hybrid():
    from src.retrieval.hybrid_retriever import HybridRetriever

    def ch(i, t, name):
        text = "total revenue increased due to higher demand in fiscal 2024"
        return {"chunk_id": f"{t}{i}", "ticker": t, "company": name, "fiscal_year": 2024, "filing_type": "10-K",
                "chunk_type": "text", "text": text, "search_text": f"{name} ({t}) 10-K FY2024\n{text}"}
    chunks = [ch(1, "AMD", "AMD"), ch(2, "QCOM", "Qualcomm")]

    class V:
        def search(self, q, top_k=5):
            return [dict(c, score=1.0) for c in chunks]
    h = HybridRetriever(vector_store=V(), bm25=BM25Retriever(chunks=chunks))
    assert h.search("Qualcomm total revenue fiscal 2024", top_k=2, boost_fiscal_year=True)[0]["ticker"] == "QCOM"


# ---------------------------------------------------------------- downloader (mocked SEC)
class FakeResp:
    def __init__(self, data):
        self.data = data

    def json(self):
        return self.data

    def raise_for_status(self):
        pass


class FakeSession:
    def get(self, url, **kw):
        if url.endswith("CIK0000804328.json"):
            return FakeResp({"name": "QUALCOMM INC/DE", "filings": {
                "recent": {"form": ["10-K", "10-Q"], "filingDate": ["2025-11-05", "2025-08-01"],
                           "reportDate": ["2025-09-28", "2025-06-29"], "accessionNumber": ["0000804328-25-000100", "0000804328-25-000090"],
                           "primaryDocument": ["qcom-10k.htm", "qcom-10q.htm"]},
                "files": [{"name": "CIK0000804328-submissions-001.json"}]}})
        return FakeResp({"form": ["10-K"], "filingDate": ["2022-11-02"], "reportDate": ["2022-09-25"],
                         "accessionNumber": ["0000804328-22-000050"], "primaryDocument": ["old.htm"]})


def test_download_listing_reads_older_pages_and_selects_fiscal_years(monkeypatch):
    monkeypatch.setattr("src.ingestion.download_filings.DELAY", 0)
    filings = get_filings("QCOM", ("10-K", "10-Q"), FakeSession())
    assert {f["fiscal_year"] for f in filings if f["form"] == "10-K"} == {2025, 2022}
    picked = select(filings, "QCOM")
    assert [f["fiscal_year"] for f in picked] == [2022, 2025] and all(f["form"] == "10-K" for f in picked)
    assert any(f["form"] == "10-Q" for f in select(filings, "QCOM", include_10q=True, min_fy=2025))


# ---------------------------------------------------------------- question tooling
def qcom_facts():
    def e(end, start, val, filed):
        return {"start": start, "end": end, "val": val, "form": "10-K", "filed": filed}
    return {"facts": {"us-gaap": {"Revenues": {"units": {"USD": [
        e("2023-09-24", "2022-09-26", 35820e6, "2023-11-01"), e("2024-09-29", "2023-09-25", 38962e6, "2024-11-06"),
        e("2025-09-28", "2024-09-30", 44284e6, "2025-11-05")]}}}}}


def test_xbrl_questions_for_other_company():
    qs = build_questions(qcom_facts(), "QCOM")
    q = next(q for q in qs if q["question"] == "What was Qualcomm's total revenue in fiscal 2024?")
    assert q["ticker"] == "QCOM" and q["gold_numeric"]["value"] == 38962
    assert q["gold_evidence_snippets"] == ["38,962"]
    assert all(s["ticker"] == "QCOM" for s in q["acceptable_sources"])
    assert q["id"].startswith("xq_QCOM_")


def test_adobe_snippets_use_thousands():
    from evaluation.generate_xbrl_questions import fmt
    assert fmt("revenue", 19409e6, "ADBE") == "19,409,000"


def test_financebench_parsing_and_evidence_mapping():
    assert parse_doc_name("AMD_2022_10K") == ("AMD", 2022)
    assert parse_numeric_answer("4.2%")["unit"] == "percent"
    assert parse_numeric_answer("$8.738 billion")["value"] == 8738
    assert parse_numeric_answer("Yes. The quick ratio is 1.57, calculated as ...") is None
    chunks = [{"chunk_id": "a", "ticker": "AMD", "fiscal_year": 2022, "filing_type": "10-K",
               "text": "[TABLE]\nNet revenue | $23,601 | $16,434 | $9,763\n[/TABLE]"},
              {"chunk_id": "b", "ticker": "AMD", "fiscal_year": 2022, "filing_type": "10-K", "text": "unrelated text here"}]
    snips = map_evidence([{"evidence_text": "Net revenue $ 23,601 $ 16,434 $ 9,763"}], chunks, "AMD", 2022)
    assert snips and snips[0] in "net revenue $23,601 $16,434 $9,763"


def test_unanswerable_and_perturbation_sets():
    adv = unanswerable(False)
    assert adv and all(q["should_abstain"] and q["ticker"] for q in adv)
    qs = build_questions(qcom_facts(), "QCOM")
    tests = perturbed_claims(qs)
    kinds = {t["perturbation"] for t in tests}
    assert {"none", "number_changed", "wrong_year", "scale_error"} <= kinds


# ---------------------------------------------------------------- verifier: code-checked claims
TABLE = {"chunk_id": "t1", "ticker": "NVDA", "fiscal_year": 2025, "filing_type": "10-K", "chunk_type": "table",
         "text": "[TABLE]\nYear Ended | Jan 26, 2025 | Jan 28, 2024 | $ Change\n"
                 "Revenue | $130,497 | $60,922 | $69,575\nCost of revenue | $32,639 | $16,621 | $16,018\n"
                 "Net income | $72,880 | $29,760 | $43,120\n[/TABLE]"}


def test_cell_and_mention_parsing():
    assert parse_cell("(1,234)") == (-1234.0, False) and parse_cell("75.0%") == (75.0, True)
    m = extract_mentions("revenue was $130.5 billion in fiscal 2025")[0]
    assert m.value == 130500 and m.tol == 50
    assert not any(x.value == 2025 for x in extract_mentions("fiscal 2025 revenue of $5 million in 2024"))


def test_reported_fact_verdicts():
    def v(text):
        return verify_reported(make_claim("c", text), [TABLE]).verdict
    assert v("NVIDIA's revenue was $130,497 million in fiscal 2025.") == "supported"
    assert v("NVIDIA's revenue was $130.5 billion in fiscal 2025.") == "supported"           # rounding ok
    assert v("NVIDIA's revenue was $99,999 million in fiscal 2025.") == "contradicted"        # wrong number
    assert v("NVIDIA's revenue was $60,922 million in fiscal 2025.") == "contradicted"        # prior-year figure
    assert v("NVIDIA's net income was $130,497 million in fiscal 2025.") == "contradicted"    # wrong metric
    assert v("NVIDIA's revenue was $130,497 billion in fiscal 2025.") == "contradicted"       # scale error
    assert v("NVIDIA's operating income was $81,453 million in fiscal 2025.") == "unsupported"  # not in evidence
    assert verify_reported(make_claim("c", "AMD's revenue was $130,497 million in fiscal 2025."), [TABLE]).verdict == "unsupported"


def test_adobe_thousands_default():
    chunk = {"chunk_id": "x", "ticker": "ADBE", "fiscal_year": 2022, "filing_type": "10-K", "chunk_type": "table",
             "text": "[TABLE]\nYear Ended | December 2, 2022 | December 3, 2021\nTotal revenue | $17,606,000 | $15,785,000\n[/TABLE]"}
    assert verify_reported(make_claim("c", "Adobe's total revenue was $17,606 million in fiscal 2022."), [chunk]).verdict == "supported"


def test_calculation_is_recomputed():
    c = make_claim("c", "NVIDIA's revenue grew 114.2% from fiscal 2024 to fiscal 2025.", "calculation")
    c.operation = "growth_pct"
    c.operands = [make_claim("o1", "NVIDIA's revenue was $130,497 million in fiscal 2025."),
                  make_claim("o2", "NVIDIA's revenue was $60,922 million in fiscal 2024.")]
    assert verify_calculation(c, [TABLE]).verdict == "supported"
    c.numbers = make_claim("c", "NVIDIA's revenue grew 120.0%").numbers          # arithmetic error in the answer
    r = verify_calculation(c, [TABLE])
    assert r.verdict == "contradicted" and "recomputed" in r.reason
    c2 = make_claim("c", "Revenue grew by (130,497 - 60,922) / 60,922 = 114.2% in fiscal 2025.", "calculation")
    assert verify_calculation(c2, [TABLE]).verdict == "supported"                # expression fallback


def test_cross_period_direction():
    c = make_claim("c", "NVIDIA's revenue increased from fiscal 2024 to fiscal 2025.", "cross_period")
    c.direction = "increase"
    c.parts = [make_claim("p1", "NVIDIA's revenue was $60,922 million in fiscal 2024."),
               make_claim("p2", "NVIDIA's revenue was $130,497 million in fiscal 2025.")]
    assert verify_cross_period(c, [TABLE]).verdict == "supported"
    c.direction = "decrease"
    assert verify_cross_period(c, [TABLE]).verdict == "contradicted"


# ---------------------------------------------------------------- verifier: prompt + code guard
MDA = {"chunk_id": "m1", "ticker": "NVDA", "fiscal_year": 2025, "filing_type": "10-K", "chunk_type": "text",
       "text": "Gross margin increased primarily due to lower inventory provisions and product mix. "
               "Supply constraints may affect our results in the future."}


def entail(quote, verdict="entailed"):
    return FakeLLM(lambda p: json.dumps({"verdict": verdict, "passage": 1, "quote": quote}))


def test_attribution_guard_rejects_fabricated_quotes():
    claim = make_claim("c", "NVIDIA's gross margin increased due to lower inventory provisions.", "management_explanation")
    good = verify_attribution(claim, [MDA], entail("Gross margin increased primarily due to lower inventory provisions and product mix."))
    assert good.verdict == "supported" and good.quote
    fake = verify_attribution(claim, [MDA], entail("Management attributes the improvement to strong AI demand worldwide."))
    assert fake.verdict == "unsupported" and "verbatim" in fake.reason
    none = verify_attribution(claim, [MDA], entail("", "not_stated"))
    assert none.verdict == "unsupported"


def test_forward_looking_certainty_is_extrapolated():
    claim = make_claim("c", "NVIDIA's results will be reduced by supply constraints in the future.", "causal_forward")
    r = verify_attribution(claim, [MDA], entail("Supply constraints may affect our results in the future."))
    assert r.verdict == "extrapolated"


def test_split_claims_llm_json_and_fallback():
    payload = {"claims": [{"text": "NVIDIA's revenue was $130,497 million in fiscal 2025.", "type": "reported_fact", "cited": [1]},
                          {"text": "Something odd.", "type": "made_up_type"}]}
    claims, info = split_claims("x", FakeLLM(lambda p: json.dumps(payload)))
    assert info["method"] == "llm" and claims[0].company == "NVDA" and claims[0].fiscal_year == 2025
    assert claims[1].type in ("reported_fact", "calculation", "management_explanation", "cross_period", "causal_forward", "insufficient")
    claims, info = split_claims("NVIDIA's revenue was $130,497 million in fiscal 2025 [E1]. Margins rose due to mix.",
                                FakeLLM(lambda p: "not json"))
    assert info["method"] == "fallback" and len(claims) == 2 and claims[0].cited == [1]


def test_reretrieval_can_rescue_claim():
    claim = make_claim("c", "NVIDIA's revenue was $130,497 million in fiscal 2025.")
    verdicts, extra = verify_claims([claim], [MDA], None, retriever=lambda q, k: [TABLE])
    assert verdicts[0].verdict == "supported" and verdicts[0].details.get("after_reretrieval") and extra


# ---------------------------------------------------------------- agentic modes end to end
def corpus():
    return [dict(TABLE, search_text="NVIDIA (NVDA) 10-K FY2025\n" + TABLE["text"], company="NVIDIA"),
            dict(MDA, search_text="NVIDIA (NVDA) 10-K FY2025\n" + MDA["text"], company="NVIDIA")]


class OverlapVector:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, top_k=5):
        return [dict(c, score=1.0) for c in self.chunks][:top_k]


def make_pipeline(responder, tmp_path=None):
    from src.retrieval.hybrid_retriever import HybridRetriever
    chunks = corpus()
    bm25 = BM25Retriever(chunks=chunks)
    return RAGPipeline(FakeLLM(responder, name="fake:t"),
                       {"bm25": bm25, "vector": OverlapVector(chunks),
                        "hybrid": HybridRetriever(vector_store=OverlapVector(chunks), bm25=bm25)}, top_k=3)


def test_modes_registered():
    make_pipeline(lambda p: "")
    assert {"rag_calc", "rag_verified", "rag_verified_flag"} <= set(AGENTIC_MODES)


def test_prompt_is_company_neutral_with_fiscal_note():
    prompt = build_prompt("What was Qualcomm's revenue in fiscal 2024?", [])
    assert "September" in prompt and "NVIDIA" not in prompt


def test_rag_calc_uses_calculator():
    def responder(p):
        if "Calculator results" in p:
            assert "114.2" in p
            return "Reasoning: used calculator.\nFinal Answer: Revenue grew 114.2% [E1]."
        return "Reasoning: figures in [E1].\nCALC growth: (130497 - 60922) / 60922 * 100"
    rec = make_pipeline(responder).run("By what percentage did NVIDIA's revenue change between fiscal 2024 and fiscal 2025?", "rag_calc")
    assert rec["error"] is None and rec["calc_calls"] == 1 and "114.2" in rec["final_answer"] and rec["llm_calls"] == 2


def verified_responder(initial_answer, revised_answer=None):
    def responder(p):
        if p.startswith("Split the ANSWER"):
            text = p.split("ANSWER:\n", 1)[1]
            return json.dumps({"claims": [{"text": text.strip().split("[E")[0].strip(), "type": "reported_fact", "cited": [1]}]})
        if "Revise an answer" in p:
            return revised_answer
        return initial_answer
    return responder


def test_verified_mode_passes_correct_answer():
    rec = make_pipeline(verified_responder(
        "Reasoning: [E1].\nFinal Answer: NVIDIA's revenue was $130,497 million in fiscal 2025 [E1].")).run(
        "What was NVIDIA's revenue in fiscal 2025?", "rag_verified")
    assert rec["verifier_outcome"] == "all_supported" and rec["abstained"] is False and rec["n_claims"] == 1


def test_verified_mode_repairs_wrong_number():
    rec = make_pipeline(verified_responder(
        "Reasoning: [E1].\nFinal Answer: NVIDIA's revenue was $99,999 million in fiscal 2025 [E1].",
        "Reasoning: fixed.\nFinal Answer: NVIDIA's revenue was $130,497 million in fiscal 2025 [E1].")).run(
        "What was NVIDIA's revenue in fiscal 2025?", "rag_verified")
    assert rec["unsupported_in_initial_answer"] and rec["verifier_outcome"] == "revised_and_verified"
    assert "130,497" in rec["final_answer"]


def test_verified_mode_abstains_when_revision_still_wrong_but_flag_mode_keeps_answer():
    wrong = "Reasoning: [E1].\nFinal Answer: NVIDIA's revenue was $99,999 million in fiscal 2025 [E1]."
    gated = make_pipeline(verified_responder(wrong, wrong)).run("What was NVIDIA's revenue in fiscal 2025?", "rag_verified")
    assert gated["abstained"] is True and gated["verifier_outcome"] == "abstained_unverified"
    flagged = make_pipeline(verified_responder(wrong)).run("What was NVIDIA's revenue in fiscal 2025?", "rag_verified_flag")
    assert flagged["abstained"] is False and flagged["unsupported_in_initial_answer"] is True


def test_verifier_perturbation_harness():
    qs = build_questions(qcom_facts(), "QCOM")
    tests = perturbed_claims(qs)
    chunk = {"chunk_id": "q", "ticker": "QCOM", "fiscal_year": 2024, "filing_type": "10-K", "chunk_type": "table",
             "text": "[TABLE]\nFiscal Year Ended | September 29, 2024 | September 24, 2023\n"
                     "Revenues | $38,962 | $35,820 | $3,142\n[/TABLE]"}
    for t in tests:
        t["gold_evidence_snippets"] = ["38,962"]
        t["acceptable_sources"] = [{"ticker": "QCOM", "filing_type": "10-K", "fiscal_year": 2024}]
    rows = evaluate([t for t in tests if t["fiscal_year"] == 2024], [chunk])
    table = summarize(rows)
    assert table["none"]["supported_rate"] == 1.0
    for kind in ("number_changed", "wrong_year", "scale_error"):
        assert table[kind]["detection_rate"] == 1.0, kind


# ---------------------------------------------------------------- eval50 + few-shot + cost
def test_eval50_selection_is_deterministic_and_balanced():
    from evaluation.make_eval50 import select
    qs = []
    for t in ["NVDA", "QCOM", "AMD", "ADBE", "MSFT", "AMZN"]:
        for i in range(12):
            qs.append({"id": f"xq_{t}_{i}", "ticker": t, "category": "reported_fact" if i < 7 else "calculation",
                       "gold_source": "sec_xbrl_companyfacts", "gold_numeric": {"value": 1}})
        qs += [{"id": f"adv_{t}_{k}", "ticker": t, "should_abstain": True, "category": "insufficient_evidence"} for k in (1, 2)]
    for t in ["AMD", "ADBE", "MSFT", "AMZN"]:
        qs += [{"id": f"fb_{t}{i}", "ticker": t, "category": "calculation", "gold_source": "financebench",
                "gold_answer": "x"} for i in range(5)]
    a, b = select(qs), select(qs)
    assert len(a) == 50 and [q["id"] for q in a] == [q["id"] for q in b]
    assert sum(1 for q in a if q.get("should_abstain")) == 10


def test_fewshot_goes_into_every_prompt_and_is_off_by_default():
    from src.pipeline import FEWSHOT, build_direct_prompt, set_fewshot
    assert "Worked examples" not in build_prompt("What was NVIDIA's revenue in fiscal 2025?", [])
    set_fewshot([{"question": "Q?", "evidence": "[E1] x", "answer": "Reasoning: r\nFinal Answer: a [E1]"}])
    try:
        assert "Worked examples" in build_prompt("What was NVIDIA's revenue in fiscal 2025?", [])
        assert "Worked examples" in build_direct_prompt("What was NVIDIA's revenue in fiscal 2025?")
    finally:
        set_fewshot([])
    assert FEWSHOT == []


def test_fewshot_builder_uses_gold_chunk_window():
    from evaluation.make_fewshot import build_example
    chunk = {"chunk_id": "a", "ticker": "NVDA", "company": "NVIDIA", "fiscal_year": 2025, "filing_type": "10-K",
             "text": "[TABLE]\nYear | 2025 | 2024\nRevenue | $130,497 | $60,922\n[/TABLE]"}
    q = {"id": "xq_1", "question": "What was NVIDIA's revenue in fiscal 2025?", "gold_answer": "$130,497 million",
         "gold_evidence_snippets": ["130,497"], "acceptable_sources": [{"ticker": "NVDA", "filing_type": "10-K", "fiscal_year": 2025}]}
    ex = build_example(q, [chunk])
    assert "130,497" in ex["evidence"] and ex["answer"].endswith("[E1]")


def test_cost_column_in_condition_table():
    import pandas as pd
    from evaluation import analyze
    runs = pd.DataFrame([{"mode": "hybrid_fy", "model": "openai:gpt-4.1-mini", "error": None, "correct": 1.0,
                          "should_abstain": False, "abstained": False, "total_ms": 2000, "total_tokens": 3000,
                          "prompt_tokens": 2000, "completion_tokens": 1000, "llm_calls": 1}])
    analyze.load_prices = lambda: {"gpt-4.1-mini": {"input_per_1m": 1.0, "output_per_1m": 2.0}}
    t = analyze.condition_table(runs)
    assert abs(t["cost_per_q_usd"].iloc[0] - 0.004) < 1e-9
