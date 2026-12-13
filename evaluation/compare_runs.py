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


def compare(a_path, b_path, model, mode_a, mode_b, label=None):
    A, B = load(a_path, model, mode_a), load(b_path, model, mode_b)
    common = sorted(q for q in set(A) & set(B) if outcome(A[q]))
    if not common:
        print(f"{model} | {label or mode_a + ' vs ' + mode_b}: no common answerable questions")
        return
    print(f"\n{model} | {label or mode_a + ' vs ' + mode_b}")
    for name, d in (("A (submitted) " + mode_a, A), ("B (retrieval v3) " + mode_b, B)):
        c = {k: sum(1 for q in common if outcome(d[q]) == k) for k in ("correct", "wrong", "declined")}
        print(f"  {name:36s} correct {c['correct']:>3}  wrong {c['wrong']:>3}  declined {c['declined']:>3}   (of {len(common)} answerable)")
    gained = sum(1 for q in common if outcome(B[q]) == "correct" and outcome(A[q]) != "correct")
    lost = sum(1 for q in common if outcome(A[q]) == "correct" and outcome(B[q]) != "correct")
    print(f"  B correct where A was not: {gained}   A correct where B was not: {lost}   exact McNemar p = {mcnemar(gained, lost):.4f}")


# condition in the submitted file -> condition in the v3 file
PAIRS = [("hybrid_fy", "hybrid_v3"), ("rag_calc", "rag_calc"), ("rag_verified", "rag_verified"),
         ("agent_nocritic", "agent_nocritic"), ("agent", "agent")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="evaluation/results/scored.jsonl", help="submitted scored runs")
    ap.add_argument("--b", default="evaluation/results/scored_v3.jsonl", help="retrieval-v3 scored runs")
    ap.add_argument("--model", default=None)
    ap.add_argument("--mode-a", default=None)
    ap.add_argument("--mode-b", default=None)
    ap.add_argument("--summary", action="store_true", help="every model and condition present in --b, against the submitted run")
    args = ap.parse_args()
    if args.summary:
        models = sorted({json.loads(l).get("model") for l in open(args.b, encoding="utf-8")})
        for model in models:
            for ma, mb in PAIRS:
                if load(args.b, model, mb):
                    compare(args.a, args.b, model, ma, mb)
        return
    if not (args.model and args.mode_a and args.mode_b):
        raise SystemExit("give --model, --mode-a and --mode-b, or use --summary")
    compare(args.a, args.b, args.model, args.mode_a, args.mode_b)


if __name__ == "__main__":
    main()
