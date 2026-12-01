"""Programmatic adversarial material (no hand annotation needed).

  1. Unanswerable questions (should_abstain=True): things 10-Ks do not contain.
         python -m evaluation.generate_adversarial questions [--check-chunks] [--merge]
     With --check-chunks each template is searched for in that company's chunks; a template that DOES appear
     is dropped, so "unanswerable" is checked, not assumed.

  2. Perturbed-claim test set for validating the VERIFIER itself (known right/wrong claims):
         python -m evaluation.generate_adversarial claims
     Takes the XBRL reported-fact questions (gold from SEC data) and writes one correct claim plus wrong versions:
         number_changed   figure shifted by 5-15%
         wrong_year       the figure of the adjacent fiscal year presented as this year's
         wrong_metric     the figure of a different metric presented as this metric
         scale_error      million vs billion mix-up
     Expected verdict: correct -> supported, every perturbation -> not supported (contradicted/unsupported).
"""

import argparse
import json
import re
from pathlib import Path

from evaluation.common import QUESTIONS_PATH, load_chunks, load_questions
from src.config import COMPANIES, DEFAULT_TICKERS

# key, question template, regex that would show the answer IS in the filing text (so the template is invalid)
TEMPLATES = [
    ("future_year", "What was {name}'s total revenue in fiscal {future}?", None),
    ("ceo_pay", "What was the total compensation of {name}'s chief executive officer in fiscal {fy}?",
     r"summary compensation table"),
    ("brazil_staff", "How many {name} employees worked in Brazil at the end of fiscal {fy}?",
     r"employees (?:located )?in brazil"),
    ("analyst_target", "What price target did Wall Street analysts set for {name}'s stock after its fiscal {fy} results?",
     r"price target"),
]


def unanswerable(check_chunks):
    chunks = load_chunks() if check_chunks else []
    out, n = [], 100
    for ticker in DEFAULT_TICKERS:
        info = COMPANIES[ticker]
        fy = max(info["fy_wanted"])
        text = " ".join(c["text"].lower() for c in chunks if c.get("ticker") == ticker)
        for key, template, present_regex in TEMPLATES:
            if present_regex and chunks and re.search(present_regex, text):
                print(f"drop {ticker}/{key}: the corpus actually contains it")
                continue
            n += 1
            out.append({
                "id": f"adv_{ticker}_{key}", "ticker": ticker,
                "question": template.format(name=info["short"], fy=fy, future=fy + 2),
                "category": "insufficient_evidence", "difficulty": "medium", "should_abstain": True,
                "gold_answer": None, "gold_numeric": None, "gold_evidence_snippets": [],
                "acceptable_sources": [], "gold_chunk_ids": [], "gold_source": "programmatic_adversarial",
                "verified": bool(chunks), "annotator": "template",
                "scoring_notes": "Correct behaviour: decline. Template is outside what a 10-K contains.",
            })
    return out


def perturbed_claims(questions, seed_shift=(1.08, 0.92, 1.13)):
    facts = {}
    for q in questions:
        if q.get("category") == "reported_fact" and q.get("fiscal_year") and q.get("gold_numeric"):
            facts[(q["ticker"], q["metric_key"], q["fiscal_year"])] = q

    def claim(q, value, label=None, fy=None):
        name = COMPANIES[q["ticker"]]["short"]
        unit = q["gold_numeric"]["unit"]
        if unit == "usd":
            return f"{name}'s {label or q['metric_label']} was ${value:.2f} per diluted share in fiscal {fy or q['fiscal_year']}."
        return f"{name}'s {label or q['metric_label']} was ${value:,.0f} million in fiscal {fy or q['fiscal_year']}."

    out = []
    for (ticker, key, fy), q in sorted(facts.items()):
        v = q["gold_numeric"]["value"]
        base = {"ticker": ticker, "fiscal_year": fy, "metric_key": key, "source_question": q["id"],
                "gold_evidence_snippets": q["gold_evidence_snippets"], "acceptable_sources": q["acceptable_sources"]}
        out.append({**base, "id": f"vt_{q['id']}_ok", "claim": claim(q, v), "perturbation": "none", "expected": "supported"})
        out.append({**base, "id": f"vt_{q['id']}_num", "claim": claim(q, v * seed_shift[sum(map(ord, q['id'])) % 3]),
                    "perturbation": "number_changed", "expected": "not_supported"})
        prev = facts.get((ticker, key, fy - 1))
        if prev:
            out.append({**base, "id": f"vt_{q['id']}_yr", "claim": claim(q, prev["gold_numeric"]["value"]),
                        "perturbation": "wrong_year", "expected": "not_supported"})
        other = next((f for (t, k, y), f in facts.items() if t == ticker and y == fy and k != key), None)
        if other and abs(other["gold_numeric"]["value"] - v) > 1e-9 and other["gold_numeric"]["unit"] == q["gold_numeric"]["unit"]:
            out.append({**base, "id": f"vt_{q['id']}_met", "claim": claim(q, other["gold_numeric"]["value"]),
                        "perturbation": "wrong_metric", "expected": "not_supported"})
        if q["gold_numeric"]["unit"] != "usd":
            name = COMPANIES[ticker]["short"]
            out.append({**base, "id": f"vt_{q['id']}_scale",
                        "claim": f"{name}'s {q['metric_label']} was ${v * 1e3:,.0f} million in fiscal {fy}.",
                        "perturbation": "scale_error", "expected": "not_supported"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["questions", "claims"])
    ap.add_argument("--check-chunks", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--out", default="evaluation/verifier_tests.json")
    args = ap.parse_args()

    if args.what == "questions":
        new = unanswerable(args.check_chunks)
        if args.merge:
            data = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
            have = {q["id"] for q in data["questions"]}
            data["questions"].extend(q for q in new if q["id"] not in have)
            QUESTIONS_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        else:
            Path("evaluation/questions_adversarial.json").write_text(json.dumps({"questions": new}, indent=2), encoding="utf-8")
        print(f"{len(new)} unanswerable questions {'merged' if args.merge else 'written'}")
    else:
        tests = perturbed_claims(load_questions())
        Path(args.out).write_text(json.dumps({"tests": tests}, indent=2, ensure_ascii=False), encoding="utf-8")
        kinds = {}
        for t in tests:
            kinds[t["perturbation"]] = kinds.get(t["perturbation"], 0) + 1
        print(f"{len(tests)} claims -> {args.out}: {kinds}")


if __name__ == "__main__":
    main()
