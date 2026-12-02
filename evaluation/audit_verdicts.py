"""Free audit of the claim verifier over every logged run (no LLM calls, no API cost).

Answers three questions about the verifier's behaviour across ALL runs, not just the hand-labelled sample:
  1. How many 'supported' verdicts rest on each method (table row vs. sentence match vs. calculator vs. LLM)?
  2. How many sentence_match approvals are ambiguous (the matched sentence mentions several fiscal years)?
  3. How many claims are vague (no company or no fiscal year), and how many look like segment-vs-total mix-ups?

Usage: python -m evaluation.audit_verdicts [--runs evaluation/results/runs.jsonl] [--examples 8]
Writes evaluation/results/audit_verdicts.md and prints it.
"""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

from evaluation.common import RESULTS_DIR
from src.config import COMPANIES
from src.utils.run_logger import read_jsonl

AGENTIC_OR_VERIFIED = ("rag_verified", "rag_verified_flag", "agent", "agent_nocritic")
YEAR_TOKEN = re.compile(r"(?:fiscal(?:\s+year)?|FY)\s*'?(\d{2,4})", re.I)
SEGMENT_WORDS = re.compile(r"\b(segment|data center|gaming|client|embedded|azure|automotive|iot|qct|qtl|"
                           r"creative cloud|digital media|digital experience|compute|networking|graphics|"
                           r"intelligent cloud|productivity|more personal|enterprise)\b", re.I)
NAME_WORDS = sorted({w.lower() for c in COMPANIES.values()
                     for w in [c["short"], *c.get("aliases", [])] if w}, key=len, reverse=True)
CLAIM_YEAR = re.compile(r"\b(?:fy|fiscal(?:\s+year)?)\s*'?\d{2,4}\b|\b(?:19|20)\d\d\b", re.I)


def claims_of(rec):
    """Round-1 verdicts when logged, otherwise the final verified claims (agent modes)."""
    return rec.get("claims_round1") or rec.get("verified_claims") or []


def names_company(text):
    low = text.lower()
    return any(re.search(rf"\b{re.escape(n)}", low) for n in NAME_WORDS)


def years_in(quote):
    out = set()
    for y in YEAR_TOKEN.findall(quote or ""):
        y = int(y)
        out.add(y + 2000 if y < 100 else y)
    return out


def audit(runs, n_examples=8):
    by_method = defaultdict(Counter)             # model -> method -> count (supported only)
    totals = Counter()
    ambiguous, vague, segment = [], [], []
    seen = set()
    for r in runs:
        if r.get("mode") not in AGENTIC_OR_VERIFIED or r.get("error"):
            continue
        for v in claims_of(r):
            key = (r.get("run_id") or (r.get("qid"), r.get("mode"), r.get("model")), v["text"])
            if key in seen:
                continue
            seen.add(key)
            if v["type"] == "insufficient":
                continue
            totals["claims"] += 1
            model = r.get("model", "?")
            if v["verdict"] == "supported":
                by_method[model][v.get("method") or "?"] += 1
                totals["supported"] += 1
                if v.get("method") == "sentence_match":
                    totals["sentence_match"] += 1
                    ys = years_in(v.get("quote"))
                    if len(ys) >= 2:
                        ambiguous.append((model, v["text"], v.get("quote", "")[:260]))
            if not names_company(v["text"]):
                totals["no_company"] += 1
            if not CLAIM_YEAR.search(v["text"]) and v["type"] in ("reported_fact", "calculation", "cross_period"):
                totals["no_year"] += 1
            if v["type"] in ("reported_fact", "calculation", "cross_period") and \
                    not names_company(v["text"]) and not CLAIM_YEAR.search(v["text"]):
                vague.append((model, v["text"], v["verdict"]))
            if (v["type"] in ("reported_fact", "calculation") and SEGMENT_WORDS.search(v["text"])
                    and (v.get("method") or "").startswith("row_")):
                segment.append((model, v["text"], v["verdict"], v.get("reason", "")[:140]))

    out = ["# Verifier audit over all logged runs\n",
           f"Claims audited (excluding 'insufficient' meta-claims): **{totals['claims']}**, of which "
           f"**{totals['supported']}** were verified 'supported'.\n",
           "## 1. What each 'supported' verdict rests on\n",
           "| model | " + " | ".join(sorted({m for c in by_method.values() for m in c})) + " |",
           "|---|" + "---|" * len({m for c in by_method.values() for m in c})]
    methods = sorted({m for c in by_method.values() for m in c})
    for model, c in sorted(by_method.items()):
        out.append(f"| {model} | " + " | ".join(str(c.get(m, 0)) for m in methods) + " |")
    sm, sup = totals["sentence_match"], max(totals["supported"], 1)
    out += ["", f"`sentence_match` approvals: **{sm}** ({sm / sup:.0%} of all 'supported'). It checks that the figure, a "
            f"metric word and the fiscal year all appear in one sentence, not that they belong together (the c24 error).\n",
            f"## 2. Ambiguous sentence_match approvals (the matched sentence names 2+ fiscal years): **{len(ambiguous)}**\n",
            "These are the approvals at risk of the c24 failure. It is an upper bound on exposure, since most are fine.\n"]
    for model, claim, quote in ambiguous[:n_examples]:
        out += [f"- [{model}] {claim}", f"  - matched: \"{quote}\""]
    out += ["", f"## 3. Vague claims\n",
            f"- claims that name no company: **{totals['no_company']}** of {totals['claims']}",
            f"- numeric claims (fact/calculation/cross-period) naming no fiscal year: **{totals['no_year']}**",
            f"- numeric claims naming neither company nor year: **{len(vague)}**\n"]
    for model, text, verdict in vague[:n_examples]:
        out.append(f"- [{model}] ({verdict}) {text}")
    out += ["", f"## 4. Possible segment-vs-total mix-ups\n",
            "Numeric claims mentioning a segment or product line that were decided by a table row on a metric the verifier "
            "knows only as company totals (the c04 pattern). A manual look is needed; this list is a lead, not a count of errors.\n",
            f"Candidates: **{len(segment)}** (contradicted: {sum(1 for s in segment if s[2] == 'contradicted')})\n"]
    for model, text, verdict, reason in segment[:n_examples]:
        out += [f"- [{model}] ({verdict}) {text}", f"  - {reason}"]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RESULTS_DIR / "runs.jsonl"))
    ap.add_argument("--examples", type=int, default=8)
    args = ap.parse_args()
    report = audit(read_jsonl(args.runs), args.examples)
    path = Path(args.runs).with_name("audit_verdicts.md")
    path.write_text(report, encoding="utf-8")
    print(report)
    print("Saved", path)


if __name__ == "__main__":
    main()
