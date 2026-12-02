"""Stateful session memory with three explicit operations.

  WRITE      after each turn: the question/answer pair, plus one durable NOTE for every claim the critic verified
             (so later turns can reuse checked facts, with the company and fiscal year attached).
  SUMMARIZE  when the log grows past `max_turns`, the oldest turns are folded into a running summary
             (LLM summary; deterministic fallback if the call fails).
  RETRIEVE   notes/turns relevant to a new question are found by token overlap and handed to the planner;
             `resolve()` also fills in a missing company/fiscal year from the previous turn ("and its margin?").
"""

import json
import re
from pathlib import Path

from src.config import COMPANIES
from src.retrieval.filters import parse_company_hints, parse_query_hints
from src.retrieval.tokenize import tokenize

SUMMARY_PROMPT = """Update a running summary of a financial-research conversation. Keep company names, fiscal years,
metrics and the figures that were established. At most 120 words, plain text, no preamble.

Current summary:
{summary}

Turns to fold in:
{turns}"""


class SessionMemory:
    def __init__(self, path=None, max_turns=6, fold=3):
        self.path = Path(path) if path else None
        self.max_turns, self.fold = max_turns, fold
        self.turns, self.notes, self.summary = [], [], ""
        if self.path and self.path.exists():
            data = json.loads(self.path.read_text())
            self.turns, self.notes, self.summary = data["turns"], data["notes"], data["summary"]

    # ------------------------------------------------------------------ write
    def write(self, question, record, llm=None):
        self.turns.append({"question": question, "answer": record.get("final_answer"),
                           "abstained": bool(record.get("abstained")),
                           "tickers": parse_company_hints(question) or self._last("tickers", []),
                           "fiscal_years": parse_query_hints(question)["fiscal_years"] or self._last("fiscal_years", [])})
        for v in record.get("verified_claims", []):
            if v.get("verdict") == "supported" and v.get("text") not in {n["text"] for n in self.notes}:
                self.notes.append({"text": v["text"], "type": v.get("type"), "turn": len(self.turns)})
        if len(self.turns) > self.max_turns:
            self.summarize(llm)
        self._save()

    def _last(self, key, default):
        return self.turns[-1][key] if self.turns else default

    # ------------------------------------------------------------------ summarize
    def summarize(self, llm=None):
        old, self.turns = self.turns[:self.fold], self.turns[self.fold:]
        lines = "\n".join(f"Q: {t['question']}\nA: {t['answer'] or '(no answer)'}" for t in old)
        text = None
        if llm is not None:
            try:
                r = llm.generate_with_meta(SUMMARY_PROMPT.format(summary=self.summary or "(none)", turns=lines))
                text = None if r.error else r.text.strip()
            except Exception:
                text = None
        if not text:
            text = (self.summary + " | " if self.summary else "") + " | ".join(
                f"{t['question']} -> {(t['answer'] or 'no answer')[:100]}" for t in old)
        self.summary = text
        self._save()
        return text

    # ------------------------------------------------------------------ retrieve
    def retrieve(self, query, k=3):
        q = set(tokenize(query))
        scored = []
        for n in self.notes:
            toks = set(tokenize(n["text"]))
            if q and toks:
                scored.append((len(q & toks) / len(q | toks), n["text"]))
        scored.sort(reverse=True)
        return [text for s, text in scored[:k] if s > 0.08]

    def resolve(self, question):
        """Fill in the company / fiscal year from the previous turn when the question leaves them out."""
        if not self.turns:
            return question
        hints = parse_query_hints(question)
        add = []
        if not hints["tickers"] and self._last("tickers", []):
            add.append(", ".join(COMPANIES[t]["aliases"][0].title() for t in self._last("tickers", [])[:2]))
        if not hints["fiscal_years"] and self._last("fiscal_years", []) and re.search(
                r"\b(it|its|that|this|same|and|also|then|those|them)\b", question.lower()):
            add.append(f"fiscal {self._last('fiscal_years', [])[0]}")
        return f"{question} (about {'; '.join(add)})" if add else question

    def context(self, question):
        parts = []
        if self.summary:
            parts.append(f"Earlier in this conversation: {self.summary}")
        if self.turns:
            t = self.turns[-1]
            parts.append(f"Previous question: {t['question']}\nPrevious answer: {t['answer']}")
        notes = self.retrieve(question)
        if notes:
            parts.append("Facts already verified in this session:\n" + "\n".join(f"- {n}" for n in notes))
        return "\n".join(parts)

    # ------------------------------------------------------------------ misc
    def snapshot(self):
        return {"summary": self.summary, "turns": self.turns, "notes": self.notes}

    def _save(self):
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.snapshot(), ensure_ascii=False, indent=1))
