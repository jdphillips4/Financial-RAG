"""Claim splitter: answer text -> atomic claims.

PROMPT part : an LLM splits the answer into short claims and labels each with one of six types
              (and, for calculations / cross-period claims, lists the operand / per-period sub-claims).
CODE part   : everything the verifier will rely on is re-derived by regex from the claim TEXT,
              never trusted from the LLM: the numbers (with scale and rounding precision), the
              fiscal year, the company, the metric, the unit. If the LLM returns bad JSON we fall
              back to a sentence splitter with a rule-based type guess.
"""

import json
import re
from dataclasses import dataclass, field

from src.config import COMPANIES

CLAIM_TYPES = ("reported_fact", "calculation", "management_explanation",
               "cross_period", "causal_forward", "insufficient")

SPLIT_PROMPT = """Split the ANSWER into atomic claims for fact-checking. Return ONLY JSON.

Each claim is one self-contained sentence that names the company, the fiscal year and the metric,
with exactly ONE figure. Resolve pronouns ("it", "that year") so the claim stands alone.
Keep the answer's own numbers; never add facts the answer does not state.

type must be one of:
  reported_fact            a figure the filing reports directly (revenue was $X in fiscal 2025)
  calculation              a figure derived by arithmetic (growth %, margin %, difference)
  management_explanation   what management says caused or drove something
  cross_period             a comparison across fiscal years or filings (higher than last year)
  causal_forward           your own causal inference or a forward-looking statement
  insufficient             the answer says the evidence is missing

For calculation claims add "operation" (growth_pct = (first/second-1)*100 | ratio_pct = first/second*100 |
difference = first-second | sum) and "operands": the input figures as standalone reported_fact sentences,
IN THE ORDER the operation uses them (growth_pct: later year first).
For cross_period claims add "direction" ("increase" or "decrease", later year vs earlier) and "parts":
one standalone reported_fact sentence per fiscal year.
"cited" lists the evidence numbers the answer cites for that claim, e.g. [1, 2].

JSON shape:
{{"claims": [{{"text": "...", "type": "...", "cited": [1], "operation": null, "operands": [], "direction": null, "parts": []}}]}}

ANSWER:
{answer}"""

# --- metric lexicon: key -> (phrases that name it in a CLAIM, phrases that label a table ROW) ---
METRICS = {
    "gross_margin": (["gross margin", "gross profit margin"], ["gross margin"]),
    "operating_margin": (["operating margin"], ["operating margin"]),
    "gross_profit": (["gross profit"], ["gross profit", "gross margin"]),
    "cost_of_revenue": (["cost of revenue", "cost of sales", "cost of goods sold"],
                        ["cost of revenue", "cost of sales", "cost of goods sold", "total cost of revenue"]),
    "operating_income": (["operating income", "income from operations", "operating profit"],
                         ["operating income", "income from operations", "operating profit"]),
    "net_income": (["net income", "net earnings"], ["net income", "net earnings"]),
    "rd_expense": (["research and development"], ["research and development"]),
    "eps": (["diluted earnings per share", "diluted eps", "earnings per share", "per diluted share"],
            ["diluted", "earnings per share"]),
    "revenue": (["total revenue", "net revenue", "total net sales", "net sales", "revenue", "sales"],
                ["total revenue", "net revenue", "revenue", "net sales", "total net sales"]),
}
_METRIC_ORDER = list(METRICS)       # specific before generic (see dict order)

_SCALE = {"trillion": 1e6, "billion": 1e3, "million": 1.0, "thousand": 1e-3,
          "tn": 1e6, "bn": 1e3, "mm": 1.0}
_NUM = re.compile(
    r"(?P<neg>\()?(?P<dollar>\$)?\s?(?P<num>\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<suffix>%|percent(?:age)?|trillion|billion|million|thousand|tn|bn|mm)?(?![A-Za-z])",
    re.IGNORECASE)
_FY_MENTION = re.compile(r"(?:fiscal(?:\s+year)?|FY)\s*'?(\d{4}|\d{2})\b", re.IGNORECASE)


@dataclass
class Mention:
    value: float            # in MILLIONS of dollars for usd, in points for percent, raw for per-share/count
    unit: str               # usd_millions | percent | usd_per_share | count
    tol: float              # half a unit of the last printed digit, in the same units as value
    raw: str


@dataclass
class Claim:
    id: str
    text: str
    type: str = "reported_fact"
    cited: list = field(default_factory=list)
    company: str = None     # ticker
    fiscal_year: int = None
    metric: str = None
    numbers: list = field(default_factory=list)
    operation: str = None
    operands: list = field(default_factory=list)   # list[Claim]
    direction: str = None
    parts: list = field(default_factory=list)      # list[Claim]


def find_company(text):
    low = text.lower()
    for ticker, info in COMPANIES.items():
        if any(re.search(rf"\b{re.escape(a)}\b", low) for a in info["aliases"]):
            return ticker
    return None


def find_fiscal_year(text):
    m = _FY_MENTION.search(text)
    if not m:
        return None
    y = int(m.group(1))
    return y + 2000 if y < 100 else y


def find_metric(text):
    low = text.lower()
    for key in _METRIC_ORDER:
        if any(p in low for p in METRICS[key][0]):
            return key
    return None


def extract_mentions(text):
    """All figures in a claim with scale + rounding precision. Fiscal-year mentions are removed first."""
    text = _FY_MENTION.sub(" ", text)
    text = re.sub(r"\b(?:19|20)\d\d\b(?![,.]\d)", " ", text)       # bare years
    out = []
    for m in _NUM.finditer(text):
        raw = m.group("num")
        digits = raw.replace(",", "")
        try:
            value = float(digits)
        except ValueError:
            continue
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        half_unit = 0.5 * 10 ** (-decimals)
        suffix = (m.group("suffix") or "").lower()
        neg = bool(m.group("neg")) and text[m.end("num"):m.end("num") + 8].lstrip().startswith(")")
        if neg:
            value = -value
        if suffix in ("%", "percent", "percentage"):
            out.append(Mention(value, "percent", half_unit, m.group(0).strip()))
        elif suffix in _SCALE:
            f = _SCALE[suffix]
            out.append(Mention(value * f, "usd_millions", half_unit * f, m.group(0).strip()))
        elif m.group("dollar") and re.search(r"per\s+(?:diluted\s+)?share|eps", text, re.IGNORECASE):
            out.append(Mention(value, "usd_per_share", half_unit, m.group(0).strip()))
        elif m.group("dollar"):
            out.append(Mention(value, "usd_millions", half_unit, m.group(0).strip()))  # tables are in millions
        else:
            out.append(Mention(value, "count", half_unit, m.group(0).strip()))
    return out


def make_claim(cid, text, ctype="reported_fact", cited=None, default_company=None, default_fy=None):
    ctype = ctype if ctype in CLAIM_TYPES else guess_type(text)
    return Claim(
        id=cid, text=text.strip(), type=ctype, cited=list(cited or []),
        company=find_company(text) or default_company,
        fiscal_year=find_fiscal_year(text) or default_fy,
        metric=find_metric(text),
        numbers=extract_mentions(text),
    )


_CAUSE = re.compile(r"\b(due to|driven by|because|result of|resulted from|attributable|primarily|mainly|reflect(?:s|ed)?|"
                    r"as a result|led to|contribut)", re.IGNORECASE)
_FORWARD = re.compile(r"\b(will|expects?|expected|going forward|outlook|likely|should continue|future|in the coming)\b",
                      re.IGNORECASE)
_CALC = re.compile(r"\b(grew|growth|increase[d]? by|decrease[d]? by|margin|percent(?:age)? change|ratio|"
                   r"difference|total of)\b", re.IGNORECASE)
_COMPARE = re.compile(r"\b(compared (?:to|with)|versus|vs\.?|higher than|lower than|up from|down from|than in)\b",
                      re.IGNORECASE)


def guess_type(text):
    """Rule-based fallback used only when the LLM output cannot be parsed."""
    if "INSUFFICIENT_EVIDENCE" in text.upper().replace(" ", "_"):
        return "insufficient"
    if _FORWARD.search(text):
        return "causal_forward"
    if _CAUSE.search(text) and not re.search(r"\d", text):
        return "management_explanation"
    if _CALC.search(text) and extract_mentions(text):
        return "calculation"
    if _COMPARE.search(text):
        return "cross_period"
    return "reported_fact"


def _json_block(text):
    m = re.search(r"\{.*\}", text or "", flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _sentences(text):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\[])", re.sub(r"\s+", " ", text).strip())
    return [p for p in parts if len(p.split()) >= 3]


def split_claims(answer, llm=None, default_company=None, default_fy=None):
    """Returns (claims, info). info = {"method": "llm"|"fallback", "error": str|None, "meta": LLMResult|None}."""
    info = {"method": "fallback", "error": None, "meta": None}
    data = None
    if llm is not None:
        result = llm.generate_with_meta(SPLIT_PROMPT.format(answer=answer))
        info["meta"] = result
        if result.error:
            info["error"] = result.error
        else:
            data = _json_block(result.text)
            if not data or not isinstance(data.get("claims"), list):
                info["error"] = "splitter returned unparseable JSON"
                data = None

    claims = []
    if data:
        info["method"] = "llm"
        for i, raw in enumerate(data["claims"], 1):
            text = str(raw.get("text") or "").strip()
            if not text:
                continue
            c = make_claim(f"c{i}", text, raw.get("type"), _ints(raw.get("cited")), default_company, default_fy)
            c.operation = raw.get("operation") if raw.get("operation") in (
                "growth_pct", "ratio_pct", "difference", "sum") else None
            c.direction = raw.get("direction") if raw.get("direction") in ("increase", "decrease") else None
            c.operands = [make_claim(f"c{i}.o{j}", str(t), "reported_fact", None, c.company, c.fiscal_year)
                          for j, t in enumerate(raw.get("operands") or [], 1) if str(t).strip()]
            c.parts = [make_claim(f"c{i}.p{j}", str(t), "reported_fact", None, c.company, None)
                       for j, t in enumerate(raw.get("parts") or [], 1) if str(t).strip()]
            claims.append(c)
    else:
        for i, s in enumerate(_sentences(answer), 1):
            claims.append(make_claim(f"c{i}", s, None, _ints(re.findall(r"\[E(\d+)\]", s)),
                                     default_company, default_fy))
    return claims, info


def _ints(values):
    out = []
    for v in values or []:
        try:
            out.append(int(v))
        except (TypeError, ValueError):
            pass
    return out
