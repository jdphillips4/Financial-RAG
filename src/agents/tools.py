"""The agent's three tools, all logged. The executor can ONLY call tools registered here (tool allowlist).

  search_filings(query, ticker?, fiscal_year?, form?, top_k?)   hybrid retrieval over the filing chunks
  table_lookup(ticker, metric, fiscal_year)                     exact table cell read by CODE (row label + header year)
  calculator(expression)                                        safe arithmetic (+ - * / ** only)

Every call is appended to ToolBox.log as {step, tool, args, ok, ms, summary, error}.
"""

import re
import time

from src.config import AGENT_RETRIEVAL_MODE, COMPANIES
from src.tools.calculator import calculate
from src.verification.claims import METRICS
from src.verification.verify import _label_ok, header_years, parse_cell, unit_factor

MAX_TOOL_CALLS = 8
MAX_TOP_K = 8
PERCENT_METRICS = {"gross_margin", "operating_margin"}


class ToolError(Exception):
    pass


def _num(x):
    return f"{x:,.4f}".rstrip("0").rstrip(".")


class ToolBox:
    def __init__(self, pipe, max_calls=MAX_TOOL_CALLS):
        self.pipe = pipe
        self.max_calls = max_calls
        self.log = []
        self.chunks = []           # evidence collected so far (deduped, order kept)
        self.values = {}           # save_as name -> number
        self.registry = {"search_filings": self.search_filings, "table_lookup": self.table_lookup,
                         "calculator": self.calculator}

    # ------------------------------------------------------------------ dispatch
    def call(self, step_id, tool, args):
        t = time.perf_counter()
        entry = {"step": step_id, "tool": tool, "args": args, "ok": False}
        try:
            if tool not in self.registry:
                raise ToolError(f"tool '{tool}' is not allowed (allowed: {sorted(self.registry)})")
            if len(self.log) >= self.max_calls:
                raise ToolError(f"tool-call budget of {self.max_calls} reached")
            result, summary = self.registry[tool](**self._clean(tool, args))
            entry.update(ok=True, summary=summary)
        except Exception as exc:
            result = None
            entry["error"] = f"{type(exc).__name__}: {exc}"
        entry["ms"] = round((time.perf_counter() - t) * 1000, 1)
        self.log.append(entry)
        return result, entry

    @staticmethod
    def _clean(tool, args):
        allowed = {"search_filings": {"query", "ticker", "fiscal_year", "form", "top_k"},
                   "table_lookup": {"ticker", "metric", "fiscal_year"},
                   "calculator": {"expression"}}[tool]
        if not isinstance(args, dict):
            raise ToolError("args must be an object")
        extra = set(args) - allowed
        if extra:
            raise ToolError(f"unexpected argument(s) {sorted(extra)}")
        return args

    def _add_chunks(self, chunks):
        seen = {c["chunk_id"] for c in self.chunks}
        new = [c for c in chunks if c["chunk_id"] not in seen]
        self.chunks.extend(new)
        return new

    # ------------------------------------------------------------------ tools
    def search_filings(self, query, ticker=None, fiscal_year=None, form=None, top_k=5):
        if not isinstance(query, str) or not query.strip():
            raise ToolError("query is required")
        ticker = self._ticker(ticker)
        top_k = max(1, min(int(top_k or 5), MAX_TOP_K))
        q = query.strip()
        if ticker and COMPANIES[ticker]["aliases"][0] not in q.lower():
            q = f"{COMPANIES[ticker]['aliases'][0]} {q}"
        if fiscal_year and str(fiscal_year) not in q:
            q = f"{q} fiscal {int(fiscal_year)}"
        if form and form.upper() not in q.upper():
            q = f"{q} {form}"
        hits = self.pipe.retrieve(q, AGENT_RETRIEVAL_MODE, top_k=top_k * 2 if ticker else top_k)
        if ticker:
            hits = [c for c in hits if c.get("ticker") == ticker] or hits
        hits = hits[:top_k]
        new = self._add_chunks(hits)
        return hits, f"{len(hits)} chunks ({len(new)} new): " + ", ".join(
            f"{c.get('ticker')} FY{c.get('fiscal_year')} {c.get('filing_type')}" for c in hits[:top_k])

    def table_lookup(self, ticker, metric, fiscal_year):
        ticker = self._ticker(ticker, required=True)
        if metric not in METRICS:
            raise ToolError(f"unknown metric '{metric}' (use one of {sorted(METRICS)})")
        fy = int(fiscal_year)
        name = COMPANIES[ticker]["aliases"][0]
        hits = self.pipe.retrieve(f"{name} {METRICS[metric][1][0]} fiscal {fy} 10-K", AGENT_RETRIEVAL_MODE, top_k=8)
        hits = [c for c in hits if c.get("ticker") == ticker]
        self._add_chunks(hits)
        for chunk in hits:
            if chunk.get("chunk_type") != "table":
                continue
            lines = [l for l in chunk["text"].split("\n") if l not in ("[TABLE]", "[/TABLE]")]
            years = header_years(lines)
            if fy not in years:
                continue
            col = years.index(fy)
            factor = unit_factor(chunk, ticker)
            for line in lines:
                cells = [c.strip() for c in line.split("|")]
                if "|" not in line or not cells[0] or not _label_ok(metric, cells[0]):
                    continue
                nums = [p for p in (parse_cell(c) for c in cells[1:]) if p]
                if col >= len(nums):
                    continue
                val, is_pct = nums[col]
                if metric in PERCENT_METRICS:
                    if not is_pct:
                        continue
                    unit = "percent"
                elif metric == "eps":
                    unit = "usd_per_share"
                else:
                    if is_pct:
                        continue
                    val, unit = val * factor, "usd_millions"
                result = {"ticker": ticker, "metric": metric, "fiscal_year": fy, "value": val, "unit": unit,
                          "row": line.strip(), "chunk_id": chunk["chunk_id"]}
                return result, f"{name} {metric} FY{fy} = {_num(val)} {unit} ({chunk['chunk_id']})"
        raise ToolError(f"no table row for {metric} FY{fy} of {ticker} found in the top retrieved tables")

    def calculator(self, expression):
        if not isinstance(expression, str):
            raise ToolError("expression must be a string")
        clean = re.sub(r"(?<=\d),(?=\d{3})", "", expression).replace("$", "").replace("%", "").strip()
        if len(clean) > 200:
            raise ToolError("expression too long")
        value = calculate(clean)
        return value, f"{expression.strip()} = {_num(value)}"

    @staticmethod
    def _ticker(ticker, required=False):
        if ticker in (None, ""):
            if required:
                raise ToolError("ticker is required")
            return None
        ticker = str(ticker).upper()
        if ticker not in COMPANIES:
            raise ToolError(f"company '{ticker}' is not covered (covered: {sorted(COMPANIES)})")
        return ticker

    def fill(self, text):
        """Replace {name} placeholders in a calculator expression with values saved by earlier steps."""
        def sub(m):
            if m.group(1) not in self.values:
                raise ToolError(f"unknown placeholder {{{m.group(1)}}}")
            return repr(float(self.values[m.group(1)]))
        return re.sub(r"\{(\w+)\}", sub, text)
