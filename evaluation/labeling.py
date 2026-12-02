"""Hand-labelling sheets and agreement statistics (Cohen's kappa) for the two LLM-based parts of the study.

    python -m evaluation.labeling make            # writes evaluation/labeling/*.csv  (~30 claims, ~20 judged answers)
    ... you fill in the blank 'human_label' / 'human_grade' columns in the two *_to_label.csv files ...
    python -m evaluation.labeling html            # optional: a browser page for labelling instead of a spreadsheet
    python -m evaluation.labeling score           # kappa + confusion matrices -> evaluation/labeling/agreement.md

The verifier verdicts and judge grades are kept OUT of the sheets (in *_key.csv) so they cannot bias you.
Label from the evidence / reference answer shown on the sheet only; see LABELING_INSTRUCTIONS.md.
"""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from evaluation.common import EVAL_DIR, RESULTS_DIR, load_chunks, load_questions
from src.utils.run_logger import read_jsonl

LABEL_DIR = EVAL_DIR / "labeling"
LLM_CHECKED = {"management_explanation", "causal_forward"}
FAILED = {"contradicted", "unsupported", "extrapolated"}
INSTRUCTIONS = """# Labelling instructions

## claims_to_label.csv  (column: human_label)
Write `supported` or `not_supported`.
- `supported`: the EVIDENCE passages on that row state the claim - the right company, the right metric, the right
  fiscal year, and the same figure (rounding is fine, e.g. $130.5 billion = $130,497 million). For an explanation
  claim ("margin rose because of X"), the passage must itself say X caused it.
- `not_supported`: anything else - the figure is for another year or company, the number differs, the passage is on
  topic but does not say it, or the claim goes beyond what the passage says (certain wording for a hedged statement).
- Judge ONLY from the evidence shown. Do not use what you know about the company. If unsure, use `not_supported`
  and write why in the `notes` column.

## judged_to_label.csv  (column: human_grade)
Write `correct`, `partial` or `incorrect` by comparing the MODEL ANSWER with the REFERENCE ANSWER.
- `correct`: same key facts/figures, nothing contradicting.
- `partial`: some key facts right, others missing or wrong.
- `incorrect`: wrong, contradicts the reference, or does not answer.
Do not look at any other file while labelling. Save as CSV (not .xlsx) under the same name when you are done.
"""


# ----------------------------------------------------------------------------- sheet building
def _evidence_text(record, verdict, chunk_by_id, max_chunks=4, max_chars=600):
    ids = list(verdict.get("evidence_ids") or []) + [i for i in record.get("retrieved_ids", [])]
    seen, parts = set(), []
    for cid in ids:
        if cid in seen or cid not in chunk_by_id:
            continue
        seen.add(cid)
        c = chunk_by_id[cid]
        head = f"[{c.get('ticker')} {c.get('filing_type')} FY{c.get('fiscal_year')} {c.get('section') or ''}]"
        parts.append(f"{head} {c['text'][:max_chars]}")
        if len(parts) >= max_chunks:
            break
    return "\n---\n".join(parts)


def sample_claims(runs, chunk_by_id, n=30, seed=0):
    pool, seen = [], set()
    for r in runs:
        if r.get("mode") not in ("rag_verified", "agent") or r.get("error"):
            continue
        for v in r.get("claims_round1") or []:
            if v["type"] == "insufficient":          # statements about the answer itself; nothing to check in the filings
                continue
            key = (r.get("qid"), v["text"])
            if key in seen:
                continue
            seen.add(key)
            pool.append((r, v))
    rng = random.Random(seed)
    rng.shuffle(pool)
    llm = [p for p in pool if p[1]["type"] in LLM_CHECKED]
    code_ok = [p for p in pool if p[1]["type"] not in LLM_CHECKED and p[1]["verdict"] == "supported"]
    code_bad = [p for p in pool if p[1]["type"] not in LLM_CHECKED and p[1]["verdict"] in FAILED]
    chosen = llm[: n // 3] + code_ok[: n // 3] + code_bad[: n // 3]
    rest = [p for p in pool if p not in chosen]
    chosen += rest[: max(0, n - len(chosen))]
    rng.shuffle(chosen)
    rows, key = [], []
    for i, (r, v) in enumerate(chosen[:n], 1):
        cid = f"c{i:02d}"
        rows.append({"id": cid, "company_question": r.get("question", "")[:160], "claim_type": v["type"],
                     "claim": v["text"], "evidence": _evidence_text(r, v, chunk_by_id), "human_label": "", "notes": ""})
        key.append({"id": cid, "run_id": r.get("run_id"), "model": r.get("model"), "mode": r.get("mode"),
                    "verifier_verdict": v["verdict"], "verifier_reason": v.get("reason", ""), "method": v.get("method")})
    return rows, key


def sample_judged(scored, questions, n=20, seed=0):
    qmap = {q["id"]: q for q in questions}
    pool = [r for r in scored if r.get("scoring_note") == "llm judge" and r.get("judge_score") is not None
            and not r.get("abstained") and not r.get("error") and qmap.get(r["qid"], {}).get("gold_answer")]
    grade = {1.0: "correct", 0.5: "partial", 0.0: "incorrect"}
    by = defaultdict(list)
    for r in pool:
        by[grade.get(r["judge_score"], "incorrect")].append(r)
    rng = random.Random(seed)
    for v in by.values():
        rng.shuffle(v)
    chosen, i = [], 0
    while len(chosen) < n and any(by.values()):          # round-robin over the judge's grades
        for g in ("correct", "partial", "incorrect"):
            if by[g] and len(chosen) < n:
                chosen.append(by[g].pop())
    rng.shuffle(chosen)
    rows, key = [], []
    for i, r in enumerate(chosen, 1):
        jid = f"j{i:02d}"
        q = qmap[r["qid"]]
        rows.append({"id": jid, "question": q["question"], "reference_answer": q["gold_answer"],
                     "model_answer": r.get("final_answer", ""), "human_grade": "", "notes": ""})
        key.append({"id": jid, "run_id": r.get("run_id"), "model": r.get("model"), "mode": r.get("mode"),
                    "judge_grade": grade.get(r["judge_score"], "incorrect"), "judge_reason": r.get("judge_reason", "")})
    return rows, key


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def make_sheets(runs_path, scored_path, out_dir, questions_path=None, n_claims=30, n_answers=20, seed=0, force=False):
    out_dir = Path(out_dir)
    targets = [out_dir / n for n in ("claims_to_label.csv", "judged_to_label.csv")]
    if not force and any(t.exists() for t in targets):
        raise SystemExit(f"{out_dir} already has sheets (maybe with your labels). Use --force to overwrite.")
    chunk_by_id = {c["chunk_id"]: c for c in load_chunks()}
    claims, ckey = sample_claims(read_jsonl(runs_path), chunk_by_id, n_claims, seed)
    answers, akey = sample_judged(read_jsonl(scored_path), load_questions(questions_path), n_answers, seed)
    for name, rows in (("claims_to_label", claims), ("claims_key", ckey), ("judged_to_label", answers), ("judged_key", akey)):
        if rows:
            _write(out_dir / f"{name}.csv", rows)
    (out_dir / "LABELING_INSTRUCTIONS.md").write_text(INSTRUCTIONS, encoding="utf-8")
    return len(claims), len(answers)


# ----------------------------------------------------------------------------- agreement statistics
def cohen_kappa(a, b):
    """Unweighted Cohen's kappa for two equal-length label lists; None when undefined."""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


_CLAIM = {"supported": "supported", "s": "supported", "yes": "supported", "y": "supported",
          "not_supported": "not_supported", "unsupported": "not_supported", "not supported": "not_supported",
          "n": "not_supported", "no": "not_supported", "ns": "not_supported"}
_GRADE = {"correct": "correct", "c": "correct", "partial": "partial", "p": "partial",
          "incorrect": "incorrect", "i": "incorrect", "wrong": "incorrect"}


def _read(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _confusion(pairs, labels):
    lines = ["| human \\ system | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    for h in labels:
        lines.append(f"| {h} | " + " | ".join(str(sum(1 for x, y in pairs if x == h and y == s)) for s in labels) + " |")
    return "\n".join(lines)


def _fmt(k):
    return "undefined (one label only)" if k is None else f"{k:.2f}"


def agreement(label_dir):
    label_dir = Path(label_dir)
    out, problems = ["# Agreement with hand labels\n"], []

    # --- verifier ----------------------------------------------------------------------------
    rows, key = _read(label_dir / "claims_to_label.csv"), {r["id"]: r for r in _read(label_dir / "claims_key.csv")}
    pairs, by_type, skipped, meta = [], defaultdict(list), 0, 0
    for r in rows:
        if r["claim_type"] == "insufficient":      # statements about the answer itself ("does not identify..."), not checkable
            meta += 1
            continue
        h = _CLAIM.get(r["human_label"].strip().lower())
        if h is None:
            skipped += 1
            continue
        k = key[r["id"]]
        sysl = "supported" if k["verifier_verdict"] == "supported" else "not_supported"
        pairs.append((h, sysl))
        by_type[r["claim_type"]].append((h, sysl))
    if meta:
        problems.append(f"{meta} claims of type 'insufficient' (statements about the answer itself, not the filings) were excluded")
    if skipped:
        problems.append(f"{skipped} claim rows have no valid human_label and were skipped")
    if pairs:
        h, s = [p[0] for p in pairs], [p[1] for p in pairs]
        agree = sum(x == y for x, y in pairs) / len(pairs)
        tp = sum(1 for x, y in pairs if x == "supported" and y == "supported")
        fp = sum(1 for x, y in pairs if x == "not_supported" and y == "supported")
        fn = sum(1 for x, y in pairs if x == "supported" and y == "not_supported")
        out += [f"## Claim verifier vs. human ({len(pairs)} claims)\n",
                f"- Cohen's kappa: **{_fmt(cohen_kappa(h, s))}**, raw agreement {agree:.0%}",
                f"- Verifier said 'supported' when the human said not supported (unsafe errors): **{fp}**",
                f"- Verifier said not supported when the human said supported (false alarms): **{fn}**",
                f"- Precision of 'supported': {tp / (tp + fp):.0%}" if tp + fp else "- Precision of 'supported': n/a",
                f"- Recall of 'supported': {tp / (tp + fn):.0%}\n" if tp + fn else "- Recall of 'supported': n/a\n",
                _confusion(pairs, ["supported", "not_supported"]), "\n### By claim type\n",
                "| claim type | n | agreement | kappa |", "|---|---|---|---|"]
        for t, ps in sorted(by_type.items()):
            out.append(f"| {t}{' (LLM-checked)' if t in LLM_CHECKED else ' (code-checked)'} | {len(ps)} | "
                       f"{sum(x == y for x, y in ps) / len(ps):.0%} | {_fmt(cohen_kappa([p[0] for p in ps], [p[1] for p in ps]))} |")
        out.append("")

    # --- judge -------------------------------------------------------------------------------
    jp = label_dir / "judged_to_label.csv"
    if jp.exists():
        rows, key = _read(jp), {r["id"]: r for r in _read(label_dir / "judged_key.csv")}
        pairs, skipped = [], 0
        for r in rows:
            h = _GRADE.get(r["human_grade"].strip().lower())
            if h is None:
                skipped += 1
                continue
            pairs.append((h, key[r["id"]]["judge_grade"]))
        if skipped:
            problems.append(f"{skipped} judged rows have no valid human_grade and were skipped")
        if pairs:
            h, s = [p[0] for p in pairs], [p[1] for p in pairs]
            hb = ["correct" if x == "correct" else "not_correct" for x in h]
            sb = ["correct" if x == "correct" else "not_correct" for x in s]
            out += [f"## LLM judge vs. human ({len(pairs)} answers)\n",
                    f"- 3-class kappa (correct / partial / incorrect): **{_fmt(cohen_kappa(h, s))}**, raw agreement "
                    f"{sum(x == y for x, y in pairs) / len(pairs):.0%}",
                    f"- Binary kappa (correct vs. not; the scoring rule used in the tables): **{_fmt(cohen_kappa(hb, sb))}**\n",
                    _confusion(pairs, ["correct", "partial", "incorrect"]), ""]
    out += ["## Notes", *(f"- {p}" for p in problems)] if problems else []
    out.append("\nSmall samples: report these as indicative, with the counts. A kappa from ~20-30 items has a wide interval.")
    return "\n".join(out)


def disagreements(label_dir):
    """Markdown listing of every claim / answer where the system and the human labels differ (opens the key files)."""
    label_dir = Path(label_dir)
    out = ["# Where the system and the human disagree\n"]
    rows, key = _read(label_dir / "claims_to_label.csv"), {r["id"]: r for r in _read(label_dir / "claims_key.csv")}
    out.append("## Claim verifier\n")
    n = 0
    for r in rows:
        h = _CLAIM.get(r["human_label"].strip().lower())
        if h is None or r["claim_type"] == "insufficient":
            continue
        k = key[r["id"]]
        sysl = "supported" if k["verifier_verdict"] == "supported" else "not_supported"
        if h == sysl:
            continue
        n += 1
        kind = "UNSAFE ERROR (verifier approved, human rejected)" if sysl == "supported" else "FALSE ALARM (verifier rejected, human approved)"
        out += [f"### {r['id']} - {kind}", f"- model: {k['model']}, mode: {k['mode']}, type: {r['claim_type']}, method: {k.get('method')}",
                f"- claim: {r['claim']}", f"- verifier verdict: {k['verifier_verdict']} ({k['verifier_reason']})",
                f"- human label: {h}" + (f" - note: {r['notes']}" if r.get("notes") else ""),
                "- evidence shown:", "", "```", r["evidence"][:1500], "```", ""]
    if not n:
        out.append("None.\n")
    jp = label_dir / "judged_to_label.csv"
    if jp.exists():
        out.append("## LLM judge\n")
        rows, key = _read(jp), {r["id"]: r for r in _read(label_dir / "judged_key.csv")}
        m = 0
        for r in rows:
            h = _GRADE.get(r["human_grade"].strip().lower())
            if h is None:
                continue
            k = key[r["id"]]
            if h == k["judge_grade"]:
                continue
            m += 1
            out += [f"### {r['id']} - human: {h}, judge: {k['judge_grade']}", f"- model: {k['model']}, mode: {k['mode']}",
                    f"- question: {r['question']}", f"- reference: {r['reference_answer']}", f"- model answer: {r['model_answer']}",
                    f"- judge reason: {k['judge_reason']}" + (f"\n- your note: {r['notes']}" if r.get("notes") else ""), ""]
        if not m:
            out.append("None.\n")
    return "\n".join(out)


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Labeling tool</title>
<style>
:root{--ink:#14213D;--paper:#F7F5F0;--card:#fff;--line:#D8D2C3;--muted:#5A6475;--blue:#2F63C8;--ok:#1E7B4F;--bad:#B3261E;--warn:#9A6700}
@media (prefers-color-scheme:dark){:root{--ink:#E9ECF4;--paper:#10172A;--card:#18213A;--line:#2C3757;--muted:#9AA6C0;--blue:#7FA6F5;--ok:#5FD39A;--bad:#FF8A80;--warn:#E2A33B}}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 system-ui,Segoe UI,Arial,sans-serif}
header{display:flex;gap:12px;align-items:center;flex-wrap:wrap;padding:12px 20px;border-bottom:1px solid var(--line)}
header h1{font-size:17px;margin:0}header .sp{flex:1}button{font:inherit;color:inherit;background:var(--card);border:1px solid var(--line);border-radius:7px;padding:7px 14px;cursor:pointer}
button.on{background:var(--blue);color:#fff;border-color:var(--blue)}button.lab{padding:12px 20px;font-weight:600}
button.lab.sel{outline:3px solid var(--blue)}main{max-width:900px;margin:0 auto;padding:18px 20px 60px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin:12px 0}
.tag{font-size:12px;letter-spacing:.05em;text-transform:uppercase;color:var(--muted);margin-bottom:4px}
.big{font-size:19px;font-weight:600}.ev{white-space:pre-wrap;font:14px/1.5 ui-monospace,Menlo,Consolas,monospace;margin:0}
.evbox{border-left:3px solid var(--line);padding:2px 0 2px 12px;margin:10px 0}.muted{color:var(--muted)}
.row{display:flex;gap:10px;flex-wrap:wrap;margin:14px 0}textarea{width:100%;font:inherit;color:inherit;background:var(--paper);border:1px solid var(--line);border-radius:7px;padding:8px}
.bar{height:6px;background:var(--line);border-radius:4px;overflow:hidden}.bar i{display:block;height:100%;background:var(--blue)}
.done{color:var(--ok)}kbd{border:1px solid var(--line);border-radius:4px;padding:0 5px;font-size:12px}
</style></head><body>
<header><h1>Labeling tool</h1><button id="tabC">Claims</button><button id="tabJ">Answers</button><span class="sp"></span>
<span id="prog" class="muted"></span><button id="exp">Download CSVs</button></header>
<main><div class="bar"><i id="barfill"></i></div><div id="view"></div></main>
<script>
const DATA=__DATA__;
const KEYS={claims:"labeltool:c:"+DATA.stampC,answers:"labeltool:a:"+DATA.stampA};let state={claims:{},answers:{}};
for(const k of ["claims","answers"]){try{state[k]=JSON.parse(localStorage.getItem(KEYS[k]))||{}}catch(e){}}
let kind="claims",idx=0;
const CFG={claims:{rows:DATA.claims,col:"human_label",opts:[["supported","s","Supported"],["not_supported","n","Not supported"]]},
 answers:{rows:DATA.answers,col:"human_grade",opts:[["correct","c","Correct"],["partial","p","Partial"],["incorrect","i","Incorrect"]]}};
function save(){for(const k of ["claims","answers"]){try{localStorage.setItem(KEYS[k],JSON.stringify(state[k]))}catch(e){}}}
function el(t,c,x){const e=document.createElement(t);if(c)e.className=c;if(x!=null)e.textContent=x;return e}
function field(tag,text,cls){const d=el("div","card");d.append(el("div","tag",tag),el("div",cls||"",text));return d}
function render(){const cfg=CFG[kind],rows=cfg.rows,r=rows[idx],v=document.getElementById("view");v.replaceChildren();
 if(!rows.length){v.append(el("p","muted","No items in this sheet."));return}
 const st=state[kind],done=rows.filter(x=>st[x.id]&&st[x.id].label).length;
 document.getElementById("prog").textContent=kind+" "+(idx+1)+"/"+rows.length+" · labeled "+done+"/"+rows.length;
 document.getElementById("barfill").style.width=(100*done/rows.length)+"%";
 document.getElementById("tabC").className=kind=="claims"?"on":"";document.getElementById("tabJ").className=kind=="answers"?"on":"";
 if(kind=="claims"){v.append(field("Claim ("+r.claim_type+")",r.claim,"big"));
  const c=el("div","card");c.append(el("div","tag","Evidence shown to the system (judge ONLY from this)"));
  r.evidence.split("\n---\n").forEach(t=>{const b=el("div","evbox");b.append(el("pre","ev",t));c.append(b)});v.append(c);
  v.append(el("p","muted","Supported = the evidence states this claim: right company, metric, fiscal year and figure (rounding OK), or states the cause."))}
 else{v.append(field("Question",r.question,"big"),field("Reference answer",r.reference_answer),field("Model answer",r.model_answer));
  v.append(el("p","muted","Correct = same key facts, nothing contradicting. Partial = some right, some missing/wrong. Incorrect = wrong or no answer."))}
 const row=el("div","row");cfg.opts.forEach(([val,k,label])=>{const b=el("button","lab"+((st[r.id]||{}).label==val?" sel":""),label+" ("+k+")");b.onclick=()=>setLabel(val);row.append(b)});v.append(row);
 const ta=el("textarea");ta.rows=2;ta.placeholder="Notes (optional)";ta.value=(st[r.id]||{}).notes||"";ta.oninput=()=>{st[r.id]=Object.assign({},st[r.id],{notes:ta.value});save()};v.append(ta);
 const nav=el("div","row");const pv=el("button",null,"← Previous");pv.onclick=()=>go(-1);const nx=el("button",null,"Next →");nx.onclick=()=>go(1);
 const sk=el("button",null,"Next unlabeled");sk.onclick=nextUn;nav.append(pv,nx,sk);v.append(nav);
 v.append(el("p","muted","Keys: "+cfg.opts.map(o=>o[1]).join(" / ")+" to label · ←/→ to move"))}
function setLabel(val){const cfg=CFG[kind],r=cfg.rows[idx];state[kind][r.id]=Object.assign({},state[kind][r.id],{label:val});save();
 if(idx<cfg.rows.length-1)idx++;render()}
function go(d){const n=CFG[kind].rows.length;idx=Math.max(0,Math.min(n-1,idx+d));render()}
function nextUn(){const rows=CFG[kind].rows;for(let k=1;k<=rows.length;k++){const j=(idx+k)%rows.length;if(!(state[kind][rows[j].id]||{}).label){idx=j;render();return}}render()}
document.getElementById("tabC").onclick=()=>{kind="claims";idx=0;render()};document.getElementById("tabJ").onclick=()=>{kind="answers";idx=0;render()};
document.addEventListener("keydown",e=>{if(e.target.tagName=="TEXTAREA")return;if(e.key=="ArrowRight")go(1);else if(e.key=="ArrowLeft")go(-1);
 else{const o=CFG[kind].opts.find(o=>o[1]==e.key.toLowerCase());if(o)setLabel(o[0])}});
function q(s){return '"'+String(s==null?"":s).replace(/"/g,'""')+'"'}
function csv(kindName,file){const cfg=CFG[kindName],cols=DATA.cols[kindName];
 const lines=[cols.map(q).join(",")];cfg.rows.forEach(r=>{const s=state[kindName][r.id]||{};
  lines.push(cols.map(c=>c==cfg.col?q(s.label||""):c=="notes"?q(s.notes||r.notes||""):q(r[c])).join(","))});
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob(["\ufeff"+lines.join("\r\n")+"\r\n"],{type:"text/csv;charset=utf-8"}));a.download=file;document.body.append(a);a.click();a.remove()}
document.getElementById("exp").onclick=()=>{csv("claims","claims_to_label.csv");setTimeout(()=>csv("answers","judged_to_label.csv"),400)};
render();
</script></body></html>"""


def build_html(label_dir):
    label_dir = Path(label_dir)
    claims = _read(label_dir / "claims_to_label.csv")
    answers = _read(label_dir / "judged_to_label.csv") if (label_dir / "judged_to_label.csv").exists() else []
    stamp = lambda rows, f: str(len(rows)) + "-" + "|".join(r[f][:12] for r in rows[:5])
    data = {"claims": claims, "answers": answers, "stampC": stamp(claims, "claim"), "stampA": stamp(answers, "model_answer"),
            "cols": {"claims": list(claims[0]) if claims else [], "answers": list(answers[0]) if answers else []}}
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    out = label_dir / "label_tool.html"
    out.write_text(HTML_TEMPLATE.replace("__DATA__", payload), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["make", "score", "html", "disagreements"])
    ap.add_argument("--runs", default=str(RESULTS_DIR / "runs.jsonl"))
    ap.add_argument("--scored", default=str(RESULTS_DIR / "scored.jsonl"))
    ap.add_argument("--questions", default=None)
    ap.add_argument("--dir", default=str(LABEL_DIR))
    ap.add_argument("--claims", type=int, default=30)
    ap.add_argument("--answers", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.command == "html":
        print("Wrote", build_html(args.dir), "- open it in your browser; progress is saved automatically.")
        return
    if args.command == "disagreements":
        report = disagreements(args.dir)
        (Path(args.dir) / "disagreements.md").write_text(report, encoding="utf-8")
        print(report)
        return
    if args.command == "make":
        nc, na = make_sheets(args.runs, args.scored, args.dir, args.questions, args.claims, args.answers, args.seed, args.force)
        print(f"Wrote {nc} claims and {na} judged answers to {args.dir}")
        if na < args.answers:
            print(f"Only {na} judged answers were available (the judge only grades non-abstained free-text answers).")
        print("Fill in human_label / human_grade, save as CSV, then run: python -m evaluation.labeling score")
    else:
        report = agreement(args.dir)
        (Path(args.dir) / "agreement.md").write_text(report, encoding="utf-8")
        print(report)


if __name__ == "__main__":
    main()
