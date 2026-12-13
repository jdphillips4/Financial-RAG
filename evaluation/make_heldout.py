"""Build a held-out retrieval question set: answerable questions with gold evidence that are NOT in the 50-question
evaluation set and NOT few-shot examples, so retrieval settings tuned on the 50 can be confirmed on fresh questions.

    python -m evaluation.make_heldout                       # -> evaluation/questions_heldout.json (100 questions)
    python -m evaluation.run_retrieval_sweep --questions evaluation/questions_heldout.json --only "baseline,FROZEN-CONFIG"

Caveat: the pool is mostly templated XBRL questions (reported facts and calculations); it has only a few
FinanceBench questions, so it says little about free-form questions.
"""

import argparse
import json
import random
from collections import defaultdict

from evaluation.common import QUESTIONS_PATH, load_questions
from src.retrieval.filters import parse_company_hints


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="evaluation/questions_eval50.json")
    ap.add_argument("--fewshot", default="evaluation/fewshot_examples.json")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--exclude", action="append", default=[], metavar="FILE.json",
                    help="also leave out the questions in this file (repeat); use it to build a second, fresh held-out set")
    ap.add_argument("--out", default="evaluation/questions_heldout.json")
    args = ap.parse_args()

    used = {q["id"] for q in load_questions(args.eval)}
    for path in args.exclude:
        used |= {q["id"] for q in load_questions(path)}
    fs = json.load(open(args.fewshot, encoding="utf-8"))
    fs = fs if isinstance(fs, list) else fs.get("examples", [])
    used_text = {(x.get("question") or "").strip() for x in fs}
    pool = [q for q in load_questions(str(QUESTIONS_PATH))
            if q["id"] not in used and not q.get("should_abstain") and q.get("gold_evidence_snippets")
            and q["question"].strip() not in used_text]

    rng = random.Random(args.seed)
    groups = defaultdict(list)
    for q in pool:
        groups[(parse_company_hints(q["question"]) or ["?"])[0]].append(q)
    for g in groups.values():
        rng.shuffle(g)
    out = []
    while len(out) < args.n and any(groups.values()):
        for k in sorted(groups):
            if groups[k] and len(out) < args.n:
                out.append(groups[k].pop())
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)
    by_co = defaultdict(int)
    for q in out:
        by_co[(parse_company_hints(q["question"]) or ["?"])[0]] += 1
    print(f"held-out questions: {len(out)} (from a pool of {len(pool)})  by company: {dict(by_co)}")


if __name__ == "__main__":
    main()
