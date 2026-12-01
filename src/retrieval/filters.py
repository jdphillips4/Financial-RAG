"""Pull fiscal-year / filing-type hints out of a question.

Filings are near-duplicates year to year (and companies share boilerplate), so for "fiscal 2025 revenue"
a chunk from the FY2024 10-K can score just as high as the FY2025 one. These hints
let the retriever boost chunks from the filing the question is actually about.
"""

import re

from src.config import COMPANIES

_FY_PATTERNS = [
    r"fiscal(?:\s+year)?\s+(20\d\d)",
    r"\bFY\s?'?(20\d\d)\b",
    r"\bFY\s?'?(\d\d)\b",
    r"(20\d\d)\s+(?:annual\s+report|10-?K|10-?Q|filing|form\s+10-?K)",
]


def parse_query_hints(question):
    years = []
    for pattern in _FY_PATTERNS:
        for m in re.finditer(pattern, question, flags=re.IGNORECASE):
            y = int(m.group(1))
            if y < 100:
                y += 2000
            if 2000 <= y <= 2100 and y not in years:
                years.append(y)

    q = question.lower()
    form = None
    if re.search(r"\b10-?k\b|annual report", q):
        form = "10-K"
    elif re.search(r"\b10-?q\b|quarter", q):
        form = "10-Q"

    return {"fiscal_years": years, "filing_type": form, "tickers": parse_company_hints(question)}


def parse_company_hints(question):
    """Tickers of the companies named in the question (by name or ticker, whole word)."""
    q = question.lower()
    found = []
    for ticker, info in COMPANIES.items():
        for alias in info["aliases"]:
            if re.search(rf"\b{re.escape(alias)}\b", q):
                found.append(ticker)
                break
    return found
