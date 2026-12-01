"""Import the FinanceBench slice for the companies in config (10-K questions only).

    python -m evaluation.import_financebench                       # writes evaluation/questions_financebench.json
    python -m evaluation.import_financebench --merge                # append into questions.json
    python -m evaluation.import_financebench --map-evidence         # also align evidence to YOUR chunks (needs chunks.json)

FinanceBench (Patronus AI, 150 public questions) is not in your corpus format: its evidence comes from PDF text,
yours from SEC HTML. --map-evidence therefore finds, for each evidence passage, the best-matching chunk of the right
company/year and stores the longest word-for-word overlap as a gold snippet in YOUR text format. Questions whose
evidence cannot be matched get verified=false and "needs_review" so you can fix them by hand with annotate_evidence.

Numeric answers are parsed conservatively: only short answers that are a single figure become gold_numeric;
everything else is graded by the LLM judge against the FinanceBench reference answer.
"""

import argparse
import difflib
import json
import re
from pathlib import Path

from evaluation.common import QUESTIONS_PATH, norm
from src.config import COMPANIES

DATA = Path(__file__).parent / "data"
_FB_TO_TICKER = {c["fb_name"]: t for t, c in COMPANIES.items() if c["fb_name"]}
_SCALE = {"billion": 1e3, "million": 1.0, "thousand": 1e-3}


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def parse_doc_name(doc_name):
    """'AMD_2022_10K' -> ('AMD', 2022); FinanceBench names the fiscal year of the filing."""
    m = re.match(r"(.+)_(\d{4})_10K$", doc_name, flags=re.IGNORECASE)
    return (m.group(1), int(m.group(2))) if m else (None, None)


def parse_numeric_answer(answer):
    """A single short figure -> gold_numeric dict, else None."""
    a = (answer or "").strip().rstrip(".")
    if len(a) > 40 or a.count("$") > 1:
        return None
    m = re.fullmatch(r"\$?\s?(-?\d[\d,]*(?:\.\d+)?)\s*(%|percent|billion|million|thousand)?", a, flags=re.IGNORECASE)
    if not m:
        return None
    val, suffix = float(m.group(1).replace(",", "")), (m.group(2) or "").lower()
    if suffix in ("%", "percent"):
        return {"value": val, "unit": "percent", "tolerance_abs": 0.15}
    if suffix in _SCALE:
        return {"value": val * _SCALE[suffix], "unit": "usd_millions", "tolerance_rel": 0.005}
    if a.startswith("$"):
        return {"value": val, "unit": "usd", "tolerance_abs": 0.011}
    if abs(val) < 10:                                   # ratios like 0.66 or 1.57
        return {"value": val, "unit": "count", "tolerance_abs": 0.011}
    return {"value": val, "unit": "count", "tolerance_rel": 0.005}


def classify(row, numeric):
    q = row["question"].lower()
    if not numeric and re.search(r"\b(why|what drove|driven|reason|primarily)\b", q):
        return "management_explanation"
    if re.search(r"\bfrom fy\d+ to fy\d+|change(?:d)? (?:from|between)|year[- ]over[- ]year|compared to\b", q):
        return "cross_period" if not numeric else "calculation"
    if "numerical" in (row.get("question_reasoning") or "").lower() or numeric:
        return "calculation" if re.search(r"ratio|margin|growth|percent|change|difference|average|%", q) else "reported_fact"
    if re.search(r"risk|litigation|legal|restat|going concern", q):
        return "risk"
    return "reported_fact"


# ----------------------------------------------------------------- evidence alignment
def _key(tok):
    return tok.strip("$()%,.;:").lower()


def best_overlap(evidence_text, chunk_text):
    """Longest run of words shared by the PDF evidence and a chunk, returned in the CHUNK's own wording."""
    ev = [t for t in norm(evidence_text).split() if t != "$"]
    ck = norm(chunk_text).split()
    sm = difflib.SequenceMatcher(None, [_key(t) for t in ck], [_key(t) for t in ev], autojunk=False)
    m = sm.find_longest_match(0, len(ck), 0, len(ev))
    return m.size, " ".join(ck[m.a:m.a + m.size])


def map_evidence(evidence_items, chunks, ticker, fy, min_words=4):
    pool = [c for c in chunks if c.get("ticker") == ticker and c.get("fiscal_year") == fy and c.get("filing_type") == "10-K"]
    snippets = []
    for item in evidence_items:
        text = item.get("evidence_text") or ""
        ev_tokens = {_key(t) for t in norm(text).split()}
        scored = sorted(pool, key=lambda c: -len(ev_tokens & {_key(t) for t in norm(c["text"]).split()}))[:6]
        best = max((best_overlap(text, c["text"]) for c in scored), default=(0, ""), key=lambda x: x[0])
        if best[0] >= min_words:
            snippets.append(" ".join(best[1].split()[:40]))      # a 40-word window is plenty to identify the chunk
    return snippets


def build(args):
    docs = {d["doc_name"]: d for d in load_jsonl(DATA / "financebench_document_information.jsonl")}
    rows = load_jsonl(DATA / "financebench_open_source.jsonl")
    chunks = json.loads(Path(args.chunks).read_text(encoding="utf-8")) if args.map_evidence else None

    out, n = [], 0
    for row in rows:
        ticker = _FB_TO_TICKER.get(row["company"])
        _, fy = parse_doc_name(row["doc_name"])
        if not ticker or not fy or docs.get(row["doc_name"], {}).get("doc_type", "10k").lower() not in ("10k", "10-k"):
            continue
        if fy not in COMPANIES[ticker]["fy_wanted"]:
            print(f"skip {row['financebench_id']}: {ticker} FY{fy} not in fy_wanted (add it in config.py to include)")
            continue
        n += 1
        numeric = parse_numeric_answer(row["answer"])
        evidence = row["evidence"] if isinstance(row["evidence"], list) else json.loads(row["evidence"])
        snippets = map_evidence(evidence, chunks, ticker, fy) if chunks is not None else []
        out.append({
            "id": f"fb_{row['financebench_id'].split('_')[-1]}",
            "ticker": ticker, "fb_id": row["financebench_id"],
            "question": row["question"],
            "category": classify(row, numeric),
            "difficulty": "medium",
            "should_abstain": False,
            "gold_answer": row["answer"],
            "gold_numeric": numeric,
            "gold_evidence_snippets": snippets,
            "acceptable_sources": [{"ticker": ticker, "filing_type": "10-K", "fiscal_year": fy}],
            "gold_chunk_ids": [],
            "gold_source": "financebench",
            "fb_evidence_text": [e.get("evidence_text") for e in evidence],      # kept for hand review
            "verified": bool(snippets) and (numeric is not None),
            "annotator": "financebench",
            "needs_review": (chunks is not None and not snippets),
            "scoring_notes": "FinanceBench reference answer; free-text answers need the LLM judge.",
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="evaluation/questions_financebench.json")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--map-evidence", action="store_true")
    ap.add_argument("--chunks", default=None)
    args = ap.parse_args()
    if args.map_evidence and not args.chunks:
        from src.config import CHUNKS_PATH
        args.chunks = str(CHUNKS_PATH)

    new = build(args)
    by_co = {}
    for q in new:
        by_co[q["ticker"]] = by_co.get(q["ticker"], 0) + 1
    print(f"{len(new)} FinanceBench questions: {by_co}")
    if args.map_evidence:
        print(f"  evidence matched for {sum(bool(q['gold_evidence_snippets']) for q in new)}; "
              f"{sum(q['needs_review'] for q in new)} need hand review")

    if args.merge:
        data = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
        have = {q["id"] for q in data["questions"]}
        data["questions"].extend(q for q in new if q["id"] not in have)
        QUESTIONS_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Merged into {QUESTIONS_PATH}")
    else:
        Path(args.out).write_text(json.dumps({"questions": new}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
