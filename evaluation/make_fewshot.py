"""Build the few-shot examples (the assignment requires them) from questions NOT in the eval set.

    python -m evaluation.make_fewshot                   # reads questions.json + questions_eval50.json + chunks.json
    -> evaluation/fewshot_examples.json   (5 examples: 2 reported facts, 1 calculation, 1 other company, 1 abstention)

Use:  python -m evaluation.run_experiments --fewshot evaluation/fewshot_examples.json ...
The same examples go into every condition and every model. They never overlap the eval set.
"""

import argparse
import json
import random
from pathlib import Path

from evaluation.common import QUESTIONS_PATH, gold_chunks_for, load_chunks, norm
from src.pipeline import ABSTAIN_TOKEN


def window(text, snippet, width=360):
    """~width chars of the chunk around the gold snippet, so the example evidence contains the figure."""
    low, target = text.lower(), snippet.lower()
    i = low.find(target)
    if i < 0:
        return text[:width]
    a = max(0, i - width // 2)
    return text[a:a + width].strip()


def build_example(q, chunks):
    gold = gold_chunks_for(q, chunks)
    if not gold:
        return None
    ev, cites = [], []
    for k, snip in enumerate(q["gold_evidence_snippets"][:2], 1):
        src = next((c for c in gold if norm(snip) in norm(c["text"])), gold[0])
        ev.append(f"[E{k}] {src.get('company') or ''} {src.get('filing_type')} | FY{src.get('fiscal_year')} | "
                  f"{src.get('section') or ''}\n{window(src['text'], snip)}")
        cites.append(f"[E{k}]")
    return {
        "question": q["question"],
        "evidence": "\n\n".join(ev),
        "answer": f"Reasoning: the figure(s) appear in {', '.join(cites)}.\nFinal Answer: {q['gold_answer']} {''.join(cites)}",
        "source_id": q["id"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(QUESTIONS_PATH))
    ap.add_argument("--eval", default="evaluation/questions_eval50.json")
    ap.add_argument("--out", default="evaluation/fewshot_examples.json")
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()

    load = lambda p: (lambda d: d["questions"] if isinstance(d, dict) else d)(json.loads(Path(p).read_text(encoding="utf-8")))
    eval_ids = {q["id"] for q in load(args.eval)}
    pool = [q for q in load(args.questions) if q["id"] not in eval_ids]
    chunks = load_chunks()
    rng = random.Random(args.seed)

    def pick(pred, n):
        cand = [q for q in pool if pred(q) and q.get("gold_evidence_snippets") and q.get("gold_answer")]
        rng.shuffle(cand)
        return cand[:n]

    xq = lambda q: str(q["id"]).startswith("xq_")
    chosen = (pick(lambda q: xq(q) and q["category"] == "reported_fact" and q["ticker"] == "NVDA", 1)
              + pick(lambda q: xq(q) and q["category"] == "reported_fact" and q["ticker"] in ("MSFT", "AMZN"), 1)
              + pick(lambda q: xq(q) and q["category"] == "calculation" and q["ticker"] in ("QCOM", "AMD", "ADBE"), 1)
              + pick(lambda q: xq(q) and q["category"] == "reported_fact" and q["ticker"] in ("QCOM", "ADBE", "AMD"), 1))
    examples = [e for e in (build_example(q, chunks) for q in chosen) if e]

    # one abstention example: a real question about a company the evidence does not answer
    filler = next((c for c in chunks if c.get("ticker") == "AMD" and c.get("chunk_type") == "text"
                   and 60 < c["word_count"] < 180), None)
    if filler:
        examples.append({
            "question": "How many AMD employees worked in Antarctica at the end of its latest fiscal year?",
            "evidence": f"[E1] AMD {filler.get('filing_type')} | FY{filler.get('fiscal_year')} | {filler.get('section') or ''}\n{filler['text'][:420]}",
            "answer": f"Reasoning: [E1] does not mention employees by country.\nFinal Answer: {ABSTAIN_TOKEN} The evidence does not say.",
            "source_id": "abstain_example",
        })
    Path(args.out).write_text(json.dumps({"examples": examples}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(examples)} few-shot examples -> {args.out} (none overlap the eval set)")


if __name__ == "__main__":
    main()
