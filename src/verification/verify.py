"""Claim-level verification. Which parts are CODE and which are PROMPT:

  reported_fact           CODE only. Finds the table row (or MD&A sentence) that names the metric, checks the
                          fiscal-year COLUMN from the table header, and compares the number with rounding
                          tolerance. Number present in the right row+year -> supported; the filing reports a
                          different number for that metric+year -> contradicted; otherwise unsupported.
  calculation             CODE only. Each operand is verified as a reported_fact; the result is RECOMPUTED with
                          the safe calculator and compared with the claimed result.
  cross_period            CODE only on top of per-year reported facts: each year verified, then the stated
                          direction (increase/decrease) is checked against the verified values.
  management_explanation  PROMPT + CODE GUARD. The LLM must return a verbatim quote; code checks the quote is
                          really in the evidence, overlaps the claim, and contains causal wording.
  causal_forward          same as above, plus code downgrades to "extrapolated" when the claim sounds certain
                          but the quote is hedged (may/could/expect).
  insufficient            CODE only; nothing to verify.

Verdicts: supported | contradicted | unsupported | extrapolated | insufficient
"""

import json
import re
from dataclasses import dataclass, field

from src.config import COMPANIES
from src.tools.calculator import calculate
from src.verification.claims import METRICS, Claim, extract_mentions

VERDICTS = ("supported", "contradicted", "unsupported", "extrapolated", "insufficient")
_YEAR = re.compile(r"\b(20\d\d|19\d\d)\b")
_CELL_NUM = re.compile(r"^\(?\$?\s?(\d[\d,]*(?:\.\d+)?)\s*(%?)\)?%?$")
CAUSE_CUES = re.compile(r"\b(due to|driven by|because|result of|resulted from|attributable|primarily|mainly|"
                        r"reflect|increase in|decrease in|increased|decreased|higher|lower|as a result|"
                        r"led to|contribut|offset)", re.IGNORECASE)
HEDGES = re.compile(r"\b(may|might|could|can|expect|expects|anticipate|believe|likely|uncertain)\b", re.IGNORECASE)
CERTAIN = re.compile(r"\b(will|always|guarantee|definitely|certainly|inevitably|ensures?)\b", re.IGNORECASE)

ATTRIBUTION_PROMPT = """You check whether a CLAIM is stated in company filing PASSAGES. Use only the passages.

CLAIM: {claim}

PASSAGES:
{passages}

Return ONLY JSON: {{"verdict": "entailed" | "contradicted" | "not_stated", "passage": <number>, "quote": "<one sentence copied EXACTLY from that passage>"}}
- "entailed": the quote itself states the claim (including the cause or direction the claim asserts).
- "contradicted": the quote states the opposite.
- "not_stated": no passage states it. Do not infer. A related topic is not enough.
The quote must be copied character for character; if you cannot quote it, answer not_stated."""


@dataclass
class Verdict:
    claim_id: str
    text: str
    type: str
    verdict: str
    method: str
    reason: str = ""
    evidence_ids: list = field(default_factory=list)
    quote: str = ""
    details: dict = field(default_factory=dict)

    def to_dict(self):
        return {k: getattr(self, k) for k in ("claim_id", "text", "type", "verdict", "method",
                                              "reason", "evidence_ids", "quote", "details")}


# --------------------------------------------------------------------------- helpers
def _norm(text):
    return re.sub(r"\s+", " ", (text or "").lower().replace("|", " ").replace("\xa0", " ")).strip()


def parse_cell(cell):
    """'$130,497' -> (130497.0, False); '(1,234)' -> (-1234.0, False); '75.0%' -> (75.0, True); else None."""
    c = cell.strip()
    m = _CELL_NUM.match(c)
    if not m:
        return None
    value = float(m.group(1).replace(",", ""))
    if c.startswith("(") and c.rstrip("%").endswith(")"):
        value = -value
    return value, ("%" in c)


def header_years(lines):
    """Fiscal years in the table header, in column order (first 4 lines that carry >=2 distinct years)."""
    for line in lines[:4]:
        years = []
        for y in _YEAR.findall(line):
            if int(y) not in years:
                years.append(int(y))
        if len(years) >= 2:
            return years
    return []


def unit_factor(chunk, ticker):
    """Multiply a table number by this to get MILLIONS."""
    text = (chunk.get("text") or "").lower()
    if "in thousands" in text:
        return 1e-3
    if "in billions" in text:
        return 1e3
    if "in millions" in text:
        return 1.0
    default = COMPANIES.get(ticker or chunk.get("ticker"), {}).get("units", "millions")
    return {"thousands": 1e-3, "billions": 1e3}.get(default, 1.0)


def _label_ok(metric, label):
    label = label.lower()
    if not any(p in label for p in METRICS[metric][1]):
        return False
    if metric == "revenue" and any(w in label for w in ("cost", "deferred", "unearned", "percent")):
        return False
    if metric == "gross_profit" and "%" in label:
        return False
    if metric in ("net_income", "operating_income") and ("per share" in label or "margin" in label):
        return False
    if metric == "eps" and "diluted" not in label and "per share" not in label:
        return False
    return True


def _matches(claim_mention, cell_value, is_pct, factor):
    """Does the table cell equal the claim's number within the claim's own rounding?"""
    if claim_mention.unit == "percent":
        return is_pct and abs(cell_value - claim_mention.value) <= claim_mention.tol + 1e-9
    if is_pct:
        return False
    if claim_mention.unit == "usd_per_share":
        return abs(cell_value - claim_mention.value) <= claim_mention.tol + 1e-9
    value_m = cell_value * factor
    return abs(value_m - claim_mention.value) <= claim_mention.tol + 1e-6 * abs(claim_mention.value)


# --------------------------------------------------------------------------- reported fact
def verify_reported(claim, chunks, default_ticker=None):
    """Returns Verdict (method='row_year_match' / 'sentence_match' / ...). Code only, no LLM."""
    v = Verdict(claim.id, claim.text, "reported_fact", "unsupported", "code")
    if not claim.numbers or claim.metric is None:
        v.reason = "claim has no checkable figure/metric"
        return v
    mention = claim.numbers[0]
    ticker = claim.company or default_ticker
    if ticker is None and len({c.get("ticker") for c in chunks if c.get("ticker")}) > 1:
        v.reason = "claim does not name a company and evidence spans several"
        return v

    candidates = [c for c in chunks if not ticker or c.get("ticker") == ticker]
    if not candidates:
        v.reason = f"no evidence from {ticker} was retrieved"
        return v

    reported = []                      # (year-column value, line, chunk) for the claim's year, for contradiction
    supported_hit = None
    for chunk in candidates:
        factor = unit_factor(chunk, ticker)
        lines = [l for l in chunk["text"].split("\n") if l not in ("[TABLE]", "[/TABLE]")]
        years = header_years(lines) if chunk.get("chunk_type") == "table" else []
        for line in lines:
            if "|" not in line:
                continue
            cells = [c.strip() for c in line.split("|")]
            if not cells[0] or not _label_ok(claim.metric, cells[0]):
                continue
            nums = []
            for cell in cells[1:]:
                p = parse_cell(cell)
                if p:
                    nums.append(p)
            for col, (val, is_pct) in enumerate(nums):
                col_year = years[col] if col < len(years) else None
                if claim.fiscal_year and col_year == claim.fiscal_year:
                    if claim.numbers[0].unit == "percent" and not is_pct:
                        continue
                    reported.append((val * (1 if is_pct or mention.unit != "usd_millions" else factor), line, chunk))
                if _matches(mention, val, is_pct, factor):
                    if claim.fiscal_year is None or col_year == claim.fiscal_year:
                        supported_hit = (line, chunk, "row_year_match", col_year is not None)
                    elif col_year is None and chunk.get("fiscal_year") == claim.fiscal_year and supported_hit is None:
                        supported_hit = (line, chunk, "row_filing_year_match", False)

        if chunk.get("chunk_type") != "table":                       # MD&A sentences
            for sent in re.split(r"(?<=[.!?])\s+", chunk["text"]):
                low = sent.lower()
                if not any(p in low for p in METRICS[claim.metric][0] + METRICS[claim.metric][1]):
                    continue
                sy = [int(x) for x in re.findall(r"(?:fiscal(?:\s+year)?|FY)\s*(\d{4})", sent, flags=re.I)]
                for m in extract_mentions(sent):
                    if m.unit == mention.unit and abs(m.value - mention.value) <= max(m.tol, mention.tol) + 1e-6 * abs(m.value):
                        if (claim.fiscal_year in sy) or (not sy and chunk.get("fiscal_year") == claim.fiscal_year):
                            supported_hit = supported_hit or (sent, chunk, "sentence_match", bool(sy))

    if supported_hit:
        line, chunk, how, checked = supported_hit
        v.verdict, v.method = "supported", how
        v.evidence_ids, v.quote = [chunk["chunk_id"]], line.strip()
        v.details = {"period_checked_from_header": checked, "matched_value": mention.value}
        v.reason = "figure found in a row/sentence for this metric and fiscal year"
        return v
    if reported:
        vals = sorted({round(x[0], 2) for x in reported})
        v.verdict, v.method = "contradicted", "row_year_mismatch"
        v.evidence_ids, v.quote = [reported[0][2]["chunk_id"]], reported[0][1].strip()
        v.details = {"reported_values": vals}
        v.reason = f"filing reports {vals} for this metric in fiscal {claim.fiscal_year}, not {mention.raw}"
        return v
    v.reason = "no row or sentence in the retrieved evidence states this figure for this metric and year"
    return v


# --------------------------------------------------------------------------- calculation
_OPS = {
    "growth_pct": lambda a, b: f"({a} / {b} - 1) * 100",
    "ratio_pct": lambda a, b: f"{a} / {b} * 100",
    "difference": lambda a, b: f"{a} - {b}",
    "sum": lambda a, b: f"{a} + {b}",
}


def verify_calculation(claim, chunks, default_ticker=None):
    v = Verdict(claim.id, claim.text, "calculation", "unsupported", "calculator")
    if not claim.numbers:
        v.reason = "claim has no result figure to check"
        return v
    if claim.operation not in _OPS or len(claim.operands) != 2:
        # fallback: an explicit expression in the text, e.g. (130,497 - 60,922) / 60,922
        m = re.search(r"\(?[\d,.\s]+(?:[-+*/]\s*[\d,.\s()]+)+", claim.text)
        if not m:
            v.reason = "no operation/operands and no explicit arithmetic expression to recompute"
            return v
        expr = re.sub(r"\s+", " ", m.group(0).replace(",", "")).strip()
        try:
            result = calculate(expr)
        except Exception as exc:
            v.reason = f"expression not computable: {exc}"
            return v
        nums = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", m.group(0))]
        text_all = " ".join(_norm(c["text"]) for c in chunks)
        missing = [n for n in nums if f"{n:,.0f}".lower() not in text_all and f"{n:g}" not in text_all]
        res_m = claim.numbers[-1]
        ok = abs(result - res_m.value) <= res_m.tol + 0.05 or abs(result * 100 - res_m.value) <= res_m.tol + 0.05
        v.details = {"expression": expr, "computed": result, "inputs_not_in_evidence": missing}
        if missing:
            v.reason = f"inputs {missing} are not in the retrieved evidence"
        elif ok:
            v.verdict, v.method, v.reason = "supported", "calculator_expression", "arithmetic recomputed; inputs in evidence"
        else:
            v.verdict, v.reason = "contradicted", f"recomputed {result:.3f}, claim says {res_m.raw}"
        return v

    sub = [verify_reported(op, chunks, default_ticker) for op in claim.operands]
    v.details["operands"] = [s.to_dict() for s in sub]
    v.evidence_ids = sorted({i for s in sub for i in s.evidence_ids})
    if any(s.verdict == "contradicted" for s in sub):
        v.verdict, v.reason = "contradicted", "an input figure contradicts the filing"
        return v
    if any(s.verdict != "supported" for s in sub):
        v.reason = "an input figure could not be verified"
        return v
    a, b = (op.numbers[0].value for op in claim.operands)
    try:
        computed = calculate(_OPS[claim.operation](a, b))
    except Exception as exc:
        v.reason = f"calculation failed: {exc}"
        return v
    res = claim.numbers[-1]
    claimed = res.value
    v.details.update({"computed": computed, "claimed": claimed, "operation": claim.operation})
    if abs(computed - claimed) <= res.tol + 0.05 + 1e-6 * abs(claimed):
        v.verdict, v.reason = "supported", f"inputs verified; recomputed {computed:.3f} matches claimed {res.raw}"
    else:
        v.verdict, v.reason = "contradicted", f"inputs verified but recomputed {computed:.3f}, claim says {res.raw}"
    return v


# --------------------------------------------------------------------------- cross period
def verify_cross_period(claim, chunks, default_ticker=None):
    v = Verdict(claim.id, claim.text, "cross_period", "unsupported", "per_period_code")
    if len(claim.parts) < 2 or claim.direction not in ("increase", "decrease"):
        v.reason = "needs two per-year figures and a direction"
        return v
    sub = [verify_reported(p, chunks, default_ticker) for p in claim.parts]
    v.details["parts"] = [s.to_dict() for s in sub]
    v.evidence_ids = sorted({i for s in sub for i in s.evidence_ids})
    if any(s.verdict == "contradicted" for s in sub):
        v.verdict, v.reason = "contradicted", "a per-year figure contradicts the filing"
        return v
    if any(s.verdict != "supported" for s in sub):
        v.reason = "a per-year figure could not be verified"
        return v
    ordered = sorted(claim.parts, key=lambda p: p.fiscal_year or 0)
    if ordered[0].fiscal_year == ordered[-1].fiscal_year:
        v.reason = "both parts have the same fiscal year"
        return v
    old, new = ordered[0].numbers[0].value, ordered[-1].numbers[0].value
    actual = "increase" if new > old else "decrease"
    ok = actual == claim.direction
    v.verdict = "supported" if ok else "contradicted"
    v.reason = f"verified values show an {actual}" + ("" if ok else f", not an {claim.direction}")
    return v


# --------------------------------------------------------------------------- attribution (prompt + guard)
def _content_words(text):
    stop = {"the", "a", "an", "of", "in", "to", "and", "was", "were", "is", "for", "by", "on", "its", "it",
            "that", "this", "as", "with", "from", "fiscal", "year", "company", "primarily", "due"}
    return {w for w in re.findall(r"[a-z][a-z\-]{2,}", text.lower()) if w not in stop}


def verify_attribution(claim, chunks, llm, max_passages=6):
    """LLM entailment + code guard (verbatim quote, overlap, cause wording, hedging)."""
    v = Verdict(claim.id, claim.text, claim.type, "unsupported", "llm_entailment+quote_guard")
    ticker = claim.company
    pool = [c for c in chunks if not ticker or c.get("ticker") == ticker][:max_passages]
    if not pool:
        v.reason = "no evidence from the named company"
        return v
    passages = "\n\n".join(f"[P{i}] {c['text'][:1800]}" for i, c in enumerate(pool, 1))
    result = llm.generate_with_meta(ATTRIBUTION_PROMPT.format(claim=claim.text, passages=passages))
    v.details["llm"] = {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
                        "latency_ms": result.latency_ms}
    if result.error:
        v.reason = f"entailment call failed: {result.error}"
        return v
    m = re.search(r"\{.*\}", result.text, flags=re.DOTALL)
    try:
        data = json.loads(m.group(0))
    except Exception:
        v.reason = "entailment output was not valid JSON"
        return v

    verdict, quote = str(data.get("verdict", "")).lower(), str(data.get("quote") or "").strip()
    if verdict not in ("entailed", "contradicted"):
        v.reason = "no passage states this claim"
        return v

    # ---- code guard: the quote must really be in the evidence ----
    nq = _norm(quote)
    source = next((c for c in pool if nq and nq in _norm(c["text"])), None)
    if source is None or len(nq.split()) < 6:
        v.reason = "entailment rejected: the quoted sentence is not verbatim in the retrieved evidence"
        return v
    v.quote, v.evidence_ids = quote, [source["chunk_id"]]
    if len(_content_words(claim.text) & _content_words(quote)) < max(2, int(0.25 * len(_content_words(claim.text)))):
        v.reason = "entailment rejected: the quote shares too little with the claim"
        return v
    if verdict == "contradicted":
        v.verdict, v.reason = "contradicted", "a verbatim passage states the opposite"
        return v
    if not CAUSE_CUES.search(quote) and not (claim.type == "causal_forward" and HEDGES.search(quote)):
        v.reason = "the quote does not state a cause or direction"
        return v
    if claim.type == "causal_forward" and CERTAIN.search(claim.text) and HEDGES.search(quote):
        v.verdict, v.reason = "extrapolated", "claim is stated as certain but the filing hedges (may/could/expect)"
        return v
    v.verdict, v.reason = "supported", "entailed by a verbatim quote that states the cause/direction"
    return v


# --------------------------------------------------------------------------- dispatch
def verify_claim(claim, chunks, llm=None, default_ticker=None):
    t = claim.type
    if t == "insufficient":
        return Verdict(claim.id, claim.text, t, "insufficient", "code", "answer itself declines")
    if t == "reported_fact":
        return verify_reported(claim, chunks, default_ticker)
    if t == "calculation":
        return verify_calculation(claim, chunks, default_ticker)
    if t == "cross_period":
        return verify_cross_period(claim, chunks, default_ticker)
    if llm is None:
        return Verdict(claim.id, claim.text, t, "unsupported", "no_llm", "needs the entailment prompt")
    return verify_attribution(claim, chunks, llm)


def verify_claims(claims, chunks, llm=None, retriever=None, default_ticker=None, top_k=5):
    """Verify every claim; for non-supported claims retrieve targeted evidence once and re-verify."""
    out, extra_chunks = [], []
    for claim in claims:
        verdict = verify_claim(claim, chunks, llm, default_ticker)
        if verdict.verdict in ("unsupported", "extrapolated") and retriever is not None and claim.type != "insufficient":
            more = retriever(claim.text, top_k)
            seen = {c["chunk_id"] for c in chunks}
            new = [c for c in more if c["chunk_id"] not in seen]
            if new:
                retry = verify_claim(claim, chunks + new, llm, default_ticker)
                if retry.verdict != verdict.verdict:
                    retry.details["after_reretrieval"] = True
                    extra_chunks += new
                    verdict = retry
        out.append(verdict)
    return out, extra_chunks
