"""Compare end-to-end answers from two scored runs files (for example submitted retrieval vs hybrid_v3).

    python -m evaluation.compare_runs --a evaluation/results/scored.jsonl --b evaluation/results/scored_v3.jsonl \
        --mode-a hybrid_fy --mode-b hybrid_v3 --model gemini:gemini-3.8-flash

Counts correct / wrong / declined on the answerable questions and runs an exact paired McNemar test on 'correct'.
Never writes to either input file.
"""

import argparse
import json
from math import comb


def load(path, model, mode):
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("model") == model and r.get("mode") == mode and not r.get("error"):
            out[r["qid"]] = r
    return out


def outcome(r):
    if r.get("should_abstain"):
        return None
    if r.get("abstained") or r.get("abstain"):
        return "declined"
    return "correct" if r.get("correct") else "wrong"


def mcnemar(gained, lost):
    n = gained + lost
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(gained, lost) + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--mode-a", required=True)
    ap.add_argument("--mode-b", required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    A, B = load(args.a, args.model, args.mode_a), load(args.b, args.model, args.mode_b)
    common = sorted(q for q in set(A) & set(B) if outcome(A[q]))
    for name, d in ((f"A {args.mode_a}", A), (f"B {args.mode_b}", B)):
        c = {k: sum(1 for q in common if outcome(d[q]) == k) for k in ("correct", "wrong", "declined")}
        print(f"{name:28s} correct {c['correct']:>3}  wrong {c['wrong']:>3}  declined {c['declined']:>3}   (of {len(common)} answerable)")
    gained = sum(1 for q in common if outcome(B[q]) == "correct" and outcome(A[q]) != "correct")
    lost = sum(1 for q in common if outcome(A[q]) == "correct" and outcome(B[q]) != "correct")
    print(f"B correct where A was not: {gained}   A correct where B was not: {lost}   exact McNemar p = {mcnemar(gained, lost):.4f}")


if __name__ == "__main__":
    main()
