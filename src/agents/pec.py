"""Planner -> Executor -> Critic agent, registered as two conditions:

  agent            full loop: PLAN (LLM, JSON) -> EXECUTE (code runs the tools) -> ANSWER (LLM) -> CRITIC
                   (claim verifier, code) -> on failure REPLAN with the critic's feedback (max 2 replans) ->
                   still failing: ABSTAIN. The gate is code, not the LLM.
  agent_nocritic   same planner/executor/answerer but no critic and no replan (ablation: what does the critic add?)

Guardrails (src/agents/guardrails.py): refusal rules on the way in, citation requirement on the way out.
Tools (src/agents/tools.py): search_filings, table_lookup, calculator; every call is logged in record["tool_calls"].
Memory (src/agents/memory.py): used when the pipeline has a `.memory` (the web UI sets it; experiments do not).
"""

import json
import re

from src.agents.guardrails import check_citations, check_input
from src.agents.modes import Usage, _finalize, _record_chunks, _report, _verify_answer
from src.agents.tools import ToolBox
from src.config import COMPANIES
from src.pipeline import (ABSTAIN_TOKEN, AGENTIC_MODES, build_prompt, extract_final_answer, is_abstention)
from src.verification.claims import METRICS

MAX_REPLANS = 2

PLAN_PROMPT = """You are the PLANNER of a financial research agent. Produce a short tool plan (at most 5 steps) that
gathers what is needed to answer the question from SEC filings. Return ONLY JSON.

Tools:
  search_filings  args: query (required), ticker, fiscal_year, form ("10-K" or "10-Q"), top_k    -> evidence passages
  table_lookup    args: ticker, metric, fiscal_year    -> one exact number from a financial-statement table.
                  metric is one of: {metrics}
  calculator      args: expression  -> arithmetic. Use {{name}} to insert a number saved by an earlier step's "save_as".

Covered companies (tickers): {tickers}. Fiscal year N = the year the company's fiscal year ENDS.
Use table_lookup for any reported number, calculator for any growth/ratio/difference, search_filings for
explanations (why/what drove) and anything else. Every plan needs at least one search_filings step.

{context}{feedback}Question: {question}

JSON shape:
{{"steps": [{{"id": "s1", "tool": "table_lookup", "args": {{"ticker": "NVDA", "metric": "revenue", "fiscal_year": 2025}}, "save_as": "a"}},
           {{"id": "s2", "tool": "calculator", "args": {{"expression": "({{a}} - {{b}}) / {{b}} * 100"}}}}]}}"""

ANSWER_RULES = """
7. TOOL RESULTS below were computed by code; use those exact numbers (round sensibly) instead of doing arithmetic, and
   still cite the evidence [E#] that contains each reported figure. Every sentence of the Final Answer needs a citation."""


def _json(text):
    m = re.search(r"\{.*\}", text or "", flags=re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except ValueError:
        return None


def make_plan(usage, llm, question, context="", feedback=""):
    prompt = PLAN_PROMPT.format(metrics=", ".join(sorted(METRICS)), tickers=", ".join(sorted(COMPANIES)),
                                context=(context + "\n\n") if context else "",
                                feedback=(f"The previous attempt FAILED these checks; plan evidence that fixes them:\n{feedback}\n\n"
                                          if feedback else ""), question=question)
    r = usage.call(llm, prompt)
    data = None if r.error else _json(r.text)
    steps = data.get("steps") if isinstance(data, dict) else None
    if not isinstance(steps, list) or not steps:
        return [{"id": "s1", "tool": "search_filings", "args": {"query": question}}], "fallback"
    clean = []
    for i, s in enumerate(steps[:5], 1):
        if isinstance(s, dict) and isinstance(s.get("tool"), str):
            clean.append({"id": str(s.get("id") or f"s{i}"), "tool": s["tool"],
                          "args": s.get("args") if isinstance(s.get("args"), dict) else {},
                          "save_as": s.get("save_as")})
    return (clean or [{"id": "s1", "tool": "search_filings", "args": {"query": question}}]), "llm"


def execute_plan(box, plan, question):
    """Runs the steps in order. Failed steps are logged and skipped (the critic/abstain gate handles gaps)."""
    notes = []
    for step in plan:
        args = dict(step["args"])
        if step["tool"] == "calculator" and isinstance(args.get("expression"), str):
            try:
                args["expression"] = box.fill(args["expression"])
            except Exception as exc:
                box.log.append({"step": step["id"], "tool": "calculator", "args": step["args"], "ok": False,
                                "error": f"{type(exc).__name__}: {exc}", "ms": 0.0})
                continue
        result, entry = box.call(step["id"], step["tool"], args)
        if not entry["ok"]:
            continue
        if step["tool"] == "table_lookup":
            if step.get("save_as"):
                box.values[step["save_as"]] = result["value"]
            notes.append(f"table_lookup {result['ticker']} {result['metric']} FY{result['fiscal_year']} = "
                         f"{result['value']:,.4f} {result['unit']} (chunk {result['chunk_id']})")
        elif step["tool"] == "calculator":
            if step.get("save_as"):
                box.values[step["save_as"]] = result
            notes.append(f"calculator {entry['summary']}")
    if not box.chunks:                                    # guarantee some evidence
        box.call("fallback", "search_filings", {"query": question})
    return notes


def _answer_prompt(question, box, notes, feedback, memory_ctx):
    base = build_prompt(question, box.chunks)
    ids = {c["chunk_id"]: i for i, c in enumerate(box.chunks, 1)}
    tool = "\n".join(re.sub(r"\(chunk (\S+)\)", lambda m: f"([E{ids[m.group(1)]}])" if m.group(1) in ids else "", n)
                     for n in notes)
    extra = ANSWER_RULES
    block = ""
    if tool:
        block += f"\nTool results (exact):\n{tool}\n"
    if memory_ctx:
        block += f"\nConversation context (not evidence; do not cite):\n{memory_ctx}\n"
    if feedback:
        block += f"\nA previous answer failed these checks, do not repeat those claims unless now supported:\n{feedback}\n"
    return base.replace("\nQuestion:", extra + "\n\nQuestion:", 1).replace(
        "\nRespond in this format:", block + "\nRespond in this format:", 1)


def _abstain_text(reason, detail=""):
    """The Final Answer never repeats failed claims; the detail goes in Reasoning only."""
    return f"Reasoning: {detail or reason}\nFinal Answer: {ABSTAIN_TOKEN} {reason}"


def run_agent(pipe, question, record, critic=True):
    usage = Usage()
    memory = getattr(pipe, "memory", None)
    record.update(plan_rounds=[], tool_calls=[], rounds=0, guardrail=None, refused=False, verified_claims=[])

    block = check_input(question)
    if block:
        record.update(guardrail=block["category"], refused=True, verifier_outcome="refused_by_guardrail")
        ans = _abstain_text(block["message"])
        _finalize(record, usage, ans)
        if memory:
            memory.write(question, record, pipe.llm)
        return record

    eff_q = memory.resolve(question) if memory else question
    ctx = memory.context(eff_q) if memory else ""
    record["resolved_question"] = eff_q if eff_q != question else None
    record["memory_context"] = ctx or None

    box = ToolBox(pipe)
    feedback, answer, outcome = "", "", "no_critic"
    max_rounds = 1 + (MAX_REPLANS if critic else 0)
    for rnd in range(1, max_rounds + 1):
        record["rounds"] = rnd
        plan, how = make_plan(usage, pipe.llm, eff_q, ctx, feedback)
        record["plan_rounds"].append({"round": rnd, "method": how, "steps": plan})
        notes = execute_plan(box, plan, eff_q)
        r = usage.call(pipe.llm, _answer_prompt(eff_q, box, notes, feedback, ctx))
        if r.error:
            record["verifier_outcome"] = "error"
            break
        answer = r.text
        ok, why = check_citations(answer, len(box.chunks))
        if not ok:                                       # output guardrail: one repair call, then abstain
            record["guardrail"] = "citation_required"
            fix = usage.call(pipe.llm, _answer_prompt(eff_q, box, notes, f"- {why}. Cite [E#] for every claim.", ctx))
            answer = fix.text if not fix.error else answer
            ok, why = check_citations(answer, len(box.chunks))
            if not ok:
                answer, outcome = _abstain_text(f"Could not produce a cited answer ({why})."), "abstained_no_citation"
                break
        if is_abstention(answer):
            outcome = "initial_abstain" if rnd == 1 else "abstained_after_replan"
            break
        if not critic:
            break
        claims, verdicts, extra = _verify_answer(pipe, usage, answer, box.chunks, eff_q, record, rnd)
        box._add_chunks(extra)
        record["verified_claims"] = [v.to_dict() for v in verdicts]
        bad = [v for v in verdicts if v.verdict in ("contradicted", "unsupported", "extrapolated")]
        if rnd == 1:
            record["n_claims"], record["n_claims_failed_initial"] = len(verdicts), len(bad)
            record["unsupported_in_initial_answer"] = bool(bad)
        if not bad:
            outcome = "all_supported" if rnd == 1 else "replanned_and_verified"
            break
        feedback = _report(verdicts)
        if rnd == max_rounds:
            record["n_claims_failed_final"] = len(bad)
            answer = _abstain_text("The retrieved filings do not verifiably support an answer.",
                                   "claims could not be verified: " + "; ".join(v.reason for v in bad)[:300])
            outcome = "abstained_unverified"

    if record.get("verifier_outcome") != "error":
        record["verifier_outcome"] = outcome
    record["tool_calls"] = box.log
    record["n_tool_calls"] = len(box.log)
    _record_chunks(record, box.chunks)
    _finalize(record, usage, answer)
    record["evidence"] = [{"id": f"E{i}", "chunk_id": c["chunk_id"], "ticker": c.get("ticker"),
                           "fiscal_year": c.get("fiscal_year"), "filing_type": c.get("filing_type"),
                           "section": c.get("section"), "text": c["text"][:600]}
                          for i, c in enumerate(box.chunks, 1)]
    if memory and not record.get("error"):
        memory.write(question, record, pipe.llm)
    return record


AGENTIC_MODES.update({"agent": lambda p, q, r: run_agent(p, q, r, critic=True),
                      "agent_nocritic": lambda p, q, r: run_agent(p, q, r, critic=False)})
