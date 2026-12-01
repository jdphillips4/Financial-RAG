"""Pick a fixed 50-question evaluation set from evaluation/questions.json.

    python -m evaluation.make_eval50                      # writes evaluation/questions_eval50.json
    python -m evaluation.make_eval50 --n-abstain 10 --n-fb 15 --n-xbrl 25 --seed 7

Composition (default): 10 unanswerable + 15 FinanceBench + 25 XBRL numeric = 50.
Companies are balanced round-robin; XBRL splits roughly 60/40 between reported facts and calculations.
The selection is deterministic for a given seed, so every model sees the SAME 50 questions.
Questions NOT chosen stay available as few-shot examples (make_fewshot.py) - they never overlap with the eval set.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from evaluation.common import QUESTIONS_PATH


def round_robin(pool, key, n, rng):
    """Take n items cycling through the groups of `key`, shuffling inside each group."""
    groups = defaultdict(list)
    for q in pool:
        groups[key(q)].append(q)
    for g in groups.values():
        rng.shuffle(g)
    order = sorted(groups)
    out = []
    while len(out) < n and any(groups.values()):
        for k in order:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    return out


def select(questions, n_abstain=10, n_fb=15, n_xbrl=25, seed=7):
    rng = random.Random(seed)
    answerable = [q for q in questions if not q.get("should_abstain")]
    abstain = [q for q in questions if q.get("should_abstain") and q.get("ticker")]
    fb = [q for q in answerable if q.get("gold_source") == "financebench"
          and (q.get("gold_numeric") or q.get("gold_answer"))]
    xbrl = [q for q in answerable if str(q.get("id", "")).startswith("xq_")]

    chosen = round_robin(abstain, lambda q: q["ticker"], n_abstain, rng)
    chosen += round_robin(fb, lambda q: q["ticker"], n_fb, rng)

    n_facts = round(n_xbrl * 0.6)
    chosen += round_robin([q for q in xbrl if q["category"] == "reported_fact"], lambda q: q["ticker"], n_facts, rng)
    chosen += round_robin([q for q in xbrl if q["category"] == "calculation"], lambda q: q["ticker"], n_xbrl - n_facts, rng)
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(QUESTIONS_PATH))
    ap.add_argument("--out", default="evaluation/questions_eval50.json")
    ap.add_argument("--n-abstain", type=int, default=10)
    ap.add_argument("--n-fb", type=int, default=15)
    ap.add_argument("--n-xbrl", type=int, default=25)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    data = json.loads(Path(args.src).read_text(encoding="utf-8"))
    qs = data["questions"] if isinstance(data, dict) else data
    chosen = select(qs, args.n_abstain, args.n_fb, args.n_xbrl, args.seed)

    ids = [q["id"] for q in chosen]
    assert len(ids) == len(set(ids)), "duplicate ids selected"
    Path(args.out).write_text(json.dumps({"questions": chosen}, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{len(chosen)} questions -> {args.out}")
    by = defaultdict(int)
    for q in chosen:
        by[(q.get("gold_source") or "seed", "abstain" if q.get("should_abstain") else q["category"])] += 1
    for k, v in sorted(by.items()):
        print(f"  {k[0]:24s} {k[1]:22s} {v}")
    per_co = defaultdict(int)
    for q in chosen:
        per_co[q.get("ticker")] += 1
    print("  per company:", dict(per_co))
    if len(chosen) < 50:
        print("WARNING: fewer than 50 questions - not enough of some kind; lower the other counts or generate more.")


if __name__ == "__main__":
    main()
