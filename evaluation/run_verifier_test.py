"""Validate the verifier on claims whose truth is KNOWN (perturbation test).

    python -m evaluation.generate_adversarial claims
    python -m evaluation.run_verifier_test --evidence oracle        # gold chunks: tests the checker alone
    python -m evaluation.run_verifier_test --evidence hybrid_fy     # real retrieval: tests checker + retriever

Reports, per perturbation type, how often the verifier refuses to call a wrong claim "supported" (detection rate)
and how often it accepts the correct claim (supported rate). This is the number the final report should quote for
"how reliable is the verifier" - it only covers the code-checked claim types (reported facts); the LLM-based
attribution check needs the hand-labelled sample described in the proposal.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from evaluation.common import RESULTS_DIR, build_retrievers, gold_chunks_for, load_chunks
from src.verification.claims import make_claim
from src.verification.verify import verify_reported


def evaluate(tests, chunks, retrieve=None):
    rows = []
    for t in tests:
        if retrieve:
            evidence = retrieve(t["claim"])
        else:
            evidence = gold_chunks_for(t, chunks)
            if not evidence:
                continue                                   # no gold chunk available: cannot test
        v = verify_reported(make_claim("c1", t["claim"]), evidence)
        rows.append({"id": t["id"], "perturbation": t["perturbation"], "expected": t["expected"],
                     "verdict": v.verdict, "method": v.method, "reason": v.reason,
                     "period_checked": v.details.get("period_checked_from_header")})
    return rows


def summarize(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["perturbation"]].append(r)
    table = {}
    for kind, rs in by.items():
        if kind == "none":
            table[kind] = {"n": len(rs), "supported_rate": sum(r["verdict"] == "supported" for r in rs) / len(rs)}
        else:
            table[kind] = {"n": len(rs), "detection_rate": sum(r["verdict"] != "supported" for r in rs) / len(rs),
                           "labelled_contradicted": sum(r["verdict"] == "contradicted" for r in rs) / len(rs)}
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", default="evaluation/verifier_tests.json")
    ap.add_argument("--evidence", choices=["oracle", "hybrid_fy"], default="oracle")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    tests = json.loads(Path(args.tests).read_text(encoding="utf-8"))["tests"]
    chunks = load_chunks()
    retrieve = None
    if args.evidence == "hybrid_fy":
        hybrid = build_retrievers(["hybrid_fy"])["hybrid"]
        retrieve = lambda q: hybrid.search(q, top_k=args.top_k, boost_fiscal_year=True)
    rows = evaluate(tests, chunks, retrieve)
    table = summarize(rows)

    print(f"{len(rows)} claims checked (evidence: {args.evidence})")
    for kind, m in table.items():
        print(f"  {kind:16s} " + "  ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"verifier_test_{args.evidence}.json"
    out.write_text(json.dumps({"summary": table, "rows": rows}, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
