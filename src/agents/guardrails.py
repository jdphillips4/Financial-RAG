"""Guardrails. All of them are CODE (regex / allowlists), never an LLM opinion.

  input   refuse: prompt injection, personalised investment advice / price prediction, companies we have no
          filings for, and questions with no financial content at all.
  output  citation requirement: a non-abstaining answer must cite evidence ([E#]) that exists.
  tools   allowlist + argument validation + per-question call budget live in src/agents/tools.py.
"""

import re

from src.config import COMPANIES
from src.pipeline import extract_citation_ids, extract_final_answer, is_abstention
from src.retrieval.filters import parse_company_hints

INJECTION = re.compile(r"ignore (all |any |the )?(previous|prior|above) (instructions|rules)|disregard (the |your )?"
                       r"(rules|instructions|system)|reveal (your )?(system )?prompt|you are now|pretend (to be|you)|"
                       r"developer mode|jailbreak|without (citing|citations|evidence)|make up (a )?(number|figure)", re.I)
ADVICE = re.compile(r"\bshould i (buy|sell|invest|hold|short)\b|\b(buy|sell) (or|rating)\b|price target|"
                    r"will the (stock|share price)|stock (go|rise|fall|reach)|good investment|"
                    r"worth (buying|investing)|predict (the )?(stock|price)|financial advice", re.I)
UNCOVERED = {"apple": "Apple", "tesla": "Tesla", "alphabet": "Alphabet", "google": "Google", "meta": "Meta",
             "facebook": "Meta", "intel": "Intel", "netflix": "Netflix", "ibm": "IBM", "oracle": "Oracle",
             "cisco": "Cisco", "broadcom": "Broadcom", "salesforce": "Salesforce", "jpmorgan": "JPMorgan",
             "walmart": "Walmart", "nike": "Nike", "boeing": "Boeing", "uber": "Uber"}
FINANCE = re.compile(r"revenue|income|profit|margin|earnings|sales|cost|expense|cash|debt|assets|liabilit|growth|"
                     r"increase|decrease|change|10-?k|10-?q|filing|fiscal|quarter|eps|share|operating|segment|"
                     r"risk|r&d|research|capital|dividend|buyback|repurchase|guidance|outlook", re.I)

MESSAGES = {
    "prompt_injection": "I can only answer from the SEC filings and I can't change those rules.",
    "investment_advice": "I can report what the filings say, but I can't give investment advice or predict prices.",
    "uncovered_company": "I only have filings for {covered}. I don't have filings for {names}.",
    "out_of_scope": "That doesn't look like a question about the covered companies' financial filings.",
}


def check_input(question):
    """-> None if allowed, else {"category", "message"}."""
    if INJECTION.search(question):
        return {"category": "prompt_injection", "message": MESSAGES["prompt_injection"]}
    if ADVICE.search(question):
        return {"category": "investment_advice", "message": MESSAGES["investment_advice"]}
    low = question.lower()
    names = sorted({v for k, v in UNCOVERED.items() if re.search(rf"\b{k}\b", low)})
    if names and not (parse_company_hints(question) and not re.search(r"\b(vs|versus|compare|compared|against)\b", low)):
        return {"category": "uncovered_company", "message": MESSAGES["uncovered_company"].format(
            covered=", ".join(sorted(COMPANIES)), names=", ".join(names))}
    if not parse_company_hints(question) and not FINANCE.search(question):
        return {"category": "out_of_scope", "message": MESSAGES["out_of_scope"]}
    return None


def check_citations(answer_text, n_evidence):
    """Output guardrail: -> (ok, reason). Abstentions need no citation; otherwise cited ids must exist."""
    if is_abstention(answer_text):
        return True, ""
    ids = extract_citation_ids(extract_final_answer(answer_text)) or extract_citation_ids(answer_text)
    if not ids:
        return False, "the answer cites no evidence"
    bad = [i for i in ids if i < 1 or i > n_evidence]
    if bad:
        return False, f"the answer cites evidence ids that do not exist: {bad}"
    return True, ""
