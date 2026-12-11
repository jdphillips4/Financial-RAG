"""Query clean-up and light vocabulary expansion for retrieval (no model calls).

FinanceBench questions often start with a role-play preamble ("You are an investment banker ... Here's the
question: ...") and end with formatting instructions ("round to two decimals"). That text says nothing about
WHERE the answer is, but it dominates a short-text embedding and adds noise terms to BM25. `clean_query` removes it.

`expand_query` appends the wording filings actually use ("COGS" -> "cost of revenue", "operating cash flow" ->
"net cash provided by operating activities"). The list is generic financial vocabulary, not tuned per question,
but it was written after reading the 50-question set, so measure it on questions it was not written from.
"""

import re

_PREAMBLES = [
    re.compile(r"^.*?here'?s the question:\s*", re.I | re.S),
    re.compile(r"answer the following question as if you are an? [^.]*?\.\s*", re.I),
]

_BOILERPLATE = [
    r"provide a response to the question by (?:primarily )?using",
    r"give a solution to the question by using",
    r"address the question by using",
    r"calculate what was asked by utilizing",
    r"please utilize information provided (?:primarily )?within",
    r"please state (?:your )?answer in usd (?:millions|billions|thousands)\.?",
    r"\(?in usd (?:millions|billions|thousands)\)?",
    r"round (?:your answer )?to (?:one|two|three|\d+) decimal places?\.?",
    r"\(in units of percents? and round to (?:one|two) decimal places?\)",
    r"if (?:the )?[\w\s\-]+? (?:is not|isn't) (?:relevant|a useful metric)[^.?]*?explain why\.?",
]
_BOILERPLATE_RE = [re.compile(p, re.I) for p in _BOILERPLATE]


def clean_query(question):
    q = question or ""
    for rx in _PREAMBLES:
        q = rx.sub("", q, count=1)
    for rx in _BOILERPLATE_RE:
        q = rx.sub(" ", q)
    q = re.sub(r"\s+", " ", q).strip(" .,:;")
    return q or (question or "").strip()


# (pattern in the question, wording the filing uses) - appended, never substituted
_SYNONYMS = [
    (r"\bcogs\b|cost of goods sold", "cost of revenue cost of sales"),
    (r"operating cash ?flow|cash (?:flow )?from operations|cash flow from operating", "net cash provided by operating activities"),
    (r"\bd&a\b|depreciation and amortization|depreciation & amortization", "depreciation amortization cash flows"),
    (r"free cash ?flow", "net cash provided by operating activities purchases of property and equipment"),
    (r"capex|capital expenditures?", "purchases of property and equipment"),
    (r"quick ratio|liquidity", "cash and cash equivalents short-term investments accounts receivable total current liabilities"),
    (r"operating margin|operating profit|operating income", "income from operations operating income"),
    (r"gross margin|gross profit", "gross profit gross margin percent"),
    (r"net income|net earnings|net profit", "net income"),
    (r"\bsales\b|\brevenues?\b", "revenue net sales"),
    (r"\bdebt\b|borrowings", "long-term debt notes payable"),
    (r"days payable|\bdpo\b|accounts payable", "accounts payable cost of sales"),
    (r"\beps\b|earnings per share", "diluted net income per share"),
    (r"\br&d\b|research and development", "research and development expense"),
    (r"customer concentration|major customer", "customer accounted for percent of net revenue"),
]
_SYNONYMS_RE = [(re.compile(p, re.I), extra) for p, extra in _SYNONYMS]


def expand_query(query):
    extras = []
    for rx, extra in _SYNONYMS_RE:
        if rx.search(query) and extra not in extras:
            extras.append(extra)
    return (query + " " + " ".join(extras)).strip() if extras else query


_EXPLAIN_RE = re.compile(r"\b(why|what drove|what caused|driver|drivers|reason|reasons|explain|because|due to)\b", re.I)
_FIGURE_RE = re.compile(r"\d|revenue|sales|income|profit|margin|cost|expense|cash flow|ratio|per share|eps|"
                        r"balance sheet|statement|total|change|increase|decrease|growth|debt|assets|liabilities", re.I)


def wants_figures(query):
    """True for questions answered by a number in a table; False for explanation questions ('what drove ...')."""
    return bool(_FIGURE_RE.search(query)) and not _EXPLAIN_RE.search(query)
