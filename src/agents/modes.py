"""The two agentic conditions, registered into pipeline.AGENTIC_MODES.

  rag_calc          retrieve (hybrid_fy) -> LLM writes CALC lines for any arithmetic -> code evaluates them with
                    the safe calculator -> LLM writes the final answer using the computed numbers.
  rag_verified      retrieve -> answer -> split into claims -> verify each claim (src/verification) ->
                    if anything fails: targeted re-retrieval, then ONE revision round that may only keep
                    supported claims -> re-verify -> if still failing, ABSTAIN (the gate is code, not the LLM).
  rag_verified_flag same pipeline but never abstains/revises; it only records verdicts. Comparing it with
                    rag_verified shows what the verification GATE adds over merely auditing.
"""

import re
import time

from src.config import AGENT_RETRIEVAL_MODE
from src.pipeline import (
    ABSTAIN_TOKEN, AGENTIC_MODES, build_prompt, extract_citation_ids, extract_final_answer,
    format_evidence, is_abstention,
)
from src.retrieval.filters import parse_company_hints
from src.tools.calculator import calculate
from src.verification.claims import split_claims
from src.verification.verify import verify_claims

CALC_RULE = """
6. Do NOT do arithmetic yourself. For every calculation write one line `CALC <name>: <expression>` using only numbers
   copied from the evidence (no commas), e.g. `CALC growth: (130497 - 60922) / 60922 * 100`.
   Then stop after the CALC lines; the calculator results will be given to you."""


class Usage:
    """Adds up tokens/latency over every LLM call a mode makes."""

    def __init__(self):
        self.prompt = self.completion = self.ms = 0
        self.calls = 0
        self.error = None
        self.model_used = None

    def call(self, llm, prompt):
        r = llm.generate_with_meta(prompt)
        self.calls += 1
        self.prompt += r.prompt_tokens or 0
        self.completion += r.completion_tokens or 0
        self.ms += r.latency_ms or 0
        self.model_used = r.model_used or self.model_used
        self.error = self.error or r.error
        return r

    def fields(self):
        return {"prompt_tokens": self.prompt, "completion_tokens": self.completion,
                "total_tokens": self.prompt + self.completion, "llm_ms": round(self.ms, 1),
                "llm_calls": self.calls, "model_used": self.model_used, "error": self.error}


def _retrieve(pipe, question, record):
    t = time.perf_counter()
    chunks = pipe.retrieve(question, AGENT_RETRIEVAL_MODE)
    record["retrieval_ms"] = round(record.get("retrieval_ms", 0) + (time.perf_counter() - t) * 1000, 1)
    return chunks


def _record_chunks(record, chunks):
    record["retrieved_ids"] = [c["chunk_id"] for c in chunks]
    record["retrieved_meta"] = [{"chunk_id": c["chunk_id"], "fiscal_year": c.get("fiscal_year"),
                                 "filing_type": c.get("filing_type"), "section": c.get("section"),
                                 "ticker": c.get("ticker")} for c in chunks]


def _finalize(record, usage, answer):
    record.update(usage.fields())
    record["answer"] = answer
    if not usage.error:
        record["final_answer"] = extract_final_answer(answer)
        record["abstained"] = is_abstention(answer)
        record["cited_ids"] = extract_citation_ids(answer)
    return record


# --------------------------------------------------------------------------- RAG + calculator
def run_calc(pipe, question, record):
    usage = Usage()
    chunks = _retrieve(pipe, question, record)
    _record_chunks(record, chunks)

    base = build_prompt(question, chunks)
    first = usage.call(pipe.llm, base.replace("\nQuestion:", CALC_RULE + "\n\nQuestion:", 1)
                       .replace("Respond in this format:\nReasoning: <brief, with citations>\nFinal Answer: <one to three sentences, numbers with units, with citations>",
                                "Respond with:\nReasoning: <brief, with citations>\nCALC lines (if any arithmetic is needed)\n"
                                "Final Answer: <only if no arithmetic is needed>"))
    if first.error:
        return _finalize(record, usage, first.text or "")

    calcs = re.findall(r"CALC\s+([\w\- ]+):\s*([^\n]+)", first.text)
    record["calc_calls"] = len(calcs)
    if not calcs:
        return _finalize(record, usage, first.text)

    results = []
    for name, expr in calcs:
        clean = re.sub(r"[,$\s]+(?=\d)", " ", expr).replace(",", "").replace("$", "").replace("%", "").strip()
        try:
            results.append(f"{name.strip()}: {expr.strip()} = {calculate(clean):.4f}")
        except Exception as exc:
            results.append(f"{name.strip()}: {expr.strip()} -> ERROR {exc}")
    record["calc_results"] = results

    second = usage.call(pipe.llm, base + "\n\nYour reasoning so far:\n" + first.text +
                        "\n\nCalculator results (exact; use them, round sensibly):\n" + "\n".join(results) +
                        "\n\nNow write the final response in the required format.")
    return _finalize(record, usage, second.text)


# --------------------------------------------------------------------------- RAG + verification
REVISE_PROMPT = """Revise an answer so that EVERY claim is supported by the SEC evidence.

Question: {question}

Evidence:
{evidence}

Previous answer:
{answer}

Claim check results (done by code against the evidence):
{report}

Rules: keep only claims marked supported; fix contradicted claims using the quoted filing text; delete unsupported
and extrapolated claims; do not add new facts. If the remaining supported claims cannot answer the question, the
Final Answer must be exactly {abstain} followed by one sentence saying what is missing. Cite [E#].

Respond in this format:
Reasoning: <brief>
Final Answer: <one to three sentences>"""


def _report(verdicts):
    lines = []
    for v in verdicts:
        extra = f' Filing says: "{v.quote}"' if v.quote and v.verdict in ("contradicted",) else ""
        lines.append(f"- [{v.verdict.upper()}] {v.text} ({v.reason}).{extra}")
    return "\n".join(lines)


def _verify_answer(pipe, usage, answer, chunks, question, record, round_no):
    default_ticker = (parse_company_hints(question) or [None])[0] if len(parse_company_hints(question)) == 1 else None
    t = time.perf_counter()
    claims, info = split_claims(extract_final_answer(answer), pipe.llm, default_ticker)
    if info["meta"] is not None:
        m = info["meta"]
        usage.prompt += m.prompt_tokens or 0
        usage.completion += m.completion_tokens or 0
        usage.ms += m.latency_ms or 0
        usage.calls += 1
    retriever = lambda q, k: pipe.retrieve(q, AGENT_RETRIEVAL_MODE, top_k=k)
    verdicts, extra = verify_claims(claims, chunks, pipe.llm, retriever, default_ticker)
    for v in verdicts:                                       # entailment-call tokens
        llm = v.details.get("llm")
        if llm:
            usage.prompt += llm["prompt_tokens"] or 0
            usage.completion += llm["completion_tokens"] or 0
            usage.ms += llm["latency_ms"] or 0
            usage.calls += 1
    record["verify_ms"] = round(record.get("verify_ms", 0) + (time.perf_counter() - t) * 1000, 1)
    record[f"claims_round{round_no}"] = [v.to_dict() for v in verdicts]
    record["splitter_method"] = info["method"]
    return claims, verdicts, extra


def _run_verified(pipe, question, record, gate=True):
    usage = Usage()
    chunks = _retrieve(pipe, question, record)
    first = usage.call(pipe.llm, build_prompt(question, chunks))
    answer = first.text or ""
    if first.error or is_abstention(answer):
        _record_chunks(record, chunks)
        record["verifier_outcome"] = "initial_abstain" if not first.error else "error"
        return _finalize(record, usage, answer)

    claims, verdicts, extra = _verify_answer(pipe, usage, answer, chunks, question, record, 1)
    chunks = chunks + extra
    bad = [v for v in verdicts if v.verdict in ("contradicted", "unsupported", "extrapolated")]
    record["n_claims"], record["n_claims_failed_initial"] = len(verdicts), len(bad)
    record["unsupported_in_initial_answer"] = bool(bad)
    outcome = "all_supported" if not bad else "flagged"

    if bad and gate:
        revised = usage.call(pipe.llm, REVISE_PROMPT.format(
            question=question, evidence=format_evidence(chunks), answer=answer,
            report=_report(verdicts), abstain=ABSTAIN_TOKEN))
        if revised.error:
            record["verifier_outcome"] = "error"
            _record_chunks(record, chunks)
            return _finalize(record, usage, answer)
        answer = revised.text
        if is_abstention(answer):
            outcome = "abstained_after_revision"
        else:
            claims2, verdicts2, extra2 = _verify_answer(pipe, usage, answer, chunks, question, record, 2)
            chunks += extra2
            bad2 = [v for v in verdicts2 if v.verdict in ("contradicted", "unsupported", "extrapolated")]
            record["n_claims_failed_final"] = len(bad2)
            if bad2:
                answer = (f"Reasoning: claims could not be verified against the filings "
                          f"({'; '.join(v.reason for v in bad2)[:300]}).\n"
                          f"Final Answer: {ABSTAIN_TOKEN} The retrieved filings do not verifiably support an answer.")
                outcome = "abstained_unverified"
            else:
                outcome = "revised_and_verified"
    record["verifier_outcome"] = outcome
    _record_chunks(record, chunks)
    return _finalize(record, usage, answer)


def run_verified(pipe, question, record):
    return _run_verified(pipe, question, record, gate=True)


def run_verified_flag(pipe, question, record):
    return _run_verified(pipe, question, record, gate=False)


AGENTIC_MODES.update({"rag_calc": run_calc, "rag_verified": run_verified,
                      "rag_verified_flag": run_verified_flag})
