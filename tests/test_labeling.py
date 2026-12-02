import csv
import json

from evaluation import labeling
from evaluation.labeling import agreement, cohen_kappa, disagreements, make_sheets


def test_cohen_kappa_known_values():
    assert cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert abs(cohen_kappa(list("aabb"), list("abab"))) < 1e-9          # chance-level agreement
    assert cohen_kappa(list("aaaa"), list("aaaa")) is None              # undefined when only one label
    assert abs(cohen_kappa(["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15, ["y"] * 25 + ["n"] * 25) - 0.4) < 1e-9


def _fake_inputs(tmp_path, monkeypatch):
    chunks = [{"chunk_id": f"k{i}", "ticker": "NVDA", "filing_type": "10-K", "fiscal_year": 2025, "section": "MD&A",
               "text": f"Revenue was ${100 + i} million."} for i in range(6)]
    monkeypatch.setattr(labeling, "load_chunks", lambda: chunks)
    claims = []
    for i in range(12):
        claims.append({"claim_id": f"c{i}", "text": f"Claim number {i}", "type": ["reported_fact", "management_explanation"][i % 2],
                       "verdict": ["supported", "unsupported", "contradicted"][i % 3], "method": "code", "reason": "r",
                       "evidence_ids": [f"k{i % 6}"], "quote": "", "details": {}})
    runs = [{"run_id": "r1", "qid": "q1", "mode": "rag_verified", "model": "m", "question": "Q?", "retrieved_ids": ["k0", "k1"],
             "claims_round1": claims[:6]},
            {"run_id": "r2", "qid": "q2", "mode": "agent", "model": "m", "question": "Q2?", "retrieved_ids": ["k2"],
             "claims_round1": claims[6:]},
            {"run_id": "r3", "qid": "q3", "mode": "direct", "model": "m", "claims_round1": claims}]       # ignored mode
    scored = [{"run_id": f"s{i}", "qid": "t1", "mode": "hybrid_fy", "model": "m", "scoring_note": "llm judge",
               "judge_score": [1.0, 0.5, 0.0][i % 3], "judge_reason": "x", "abstained": False, "final_answer": f"answer {i}"}
              for i in range(9)] + [{"run_id": "sx", "qid": "t1", "scoring_note": "llm judge", "judge_score": 0.0, "abstained": True}]
    (tmp_path / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in runs))
    (tmp_path / "scored.jsonl").write_text("\n".join(json.dumps(r) for r in scored))
    qs = tmp_path / "qs.json"
    qs.write_text(json.dumps([{"id": "t1", "question": "What drove X?", "gold_answer": "Because Y."}]))
    return qs


def test_make_sheets_hides_system_labels_and_agreement_scores(tmp_path, monkeypatch):
    qs = _fake_inputs(tmp_path, monkeypatch)
    out = tmp_path / "lab"
    nc, na = make_sheets(tmp_path / "runs.jsonl", tmp_path / "scored.jsonl", out, qs, n_claims=8, n_answers=6)
    assert nc == 8 and na == 6
    sheet = (out / "claims_to_label.csv").read_text(encoding="utf-8-sig")
    assert "verdict" not in sheet.split("\n")[0] and "supported" not in sheet.split("\n")[0].replace("human_label", "")
    assert "judge" not in (out / "judged_to_label.csv").read_text(encoding="utf-8-sig").split("\n")[0]
    assert (out / "LABELING_INSTRUCTIONS.md").exists()
    try:
        make_sheets(tmp_path / "runs.jsonl", tmp_path / "scored.jsonl", out, qs)
        raise AssertionError("should refuse to overwrite")
    except SystemExit:
        pass

    # a human who agrees with the verifier on everything -> kappa 1.0; agrees with judge except one
    key = {r["id"]: r for r in csv.DictReader((out / "claims_key.csv").open(encoding="utf-8-sig"))}
    rows = list(csv.DictReader((out / "claims_to_label.csv").open(encoding="utf-8-sig")))
    for r in rows:
        r["human_label"] = "supported" if key[r["id"]]["verifier_verdict"] == "supported" else "NOT_SUPPORTED"
    with (out / "claims_to_label.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    jkey = {r["id"]: r for r in csv.DictReader((out / "judged_key.csv").open(encoding="utf-8-sig"))}
    jrows = list(csv.DictReader((out / "judged_to_label.csv").open(encoding="utf-8-sig")))
    for i, r in enumerate(jrows):
        r["human_grade"] = jkey[r["id"]]["judge_grade"] if i else ("correct" if jkey[r["id"]]["judge_grade"] != "correct" else "incorrect")
    with (out / "judged_to_label.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(jrows[0])); w.writeheader(); w.writerows(jrows)
    report = agreement(out)
    assert "Cohen's kappa: **1.00**" in report and "unsafe errors): **0**" in report
    assert "LLM judge vs. human (6 answers)" in report and "management_explanation (LLM-checked)" in report
    d = disagreements(out)
    assert "UNSAFE ERROR" not in d and "FALSE ALARM" not in d       # human agreed with verifier on every claim
    assert d.count("### j") == 1 and "judge reason" in d              # exactly the one answer we flipped
    # flip one claim -> exactly one claim disagreement, labelled by direction
    rows[0]["human_label"] = "NOT_SUPPORTED" if key[rows[0]["id"]]["verifier_verdict"] == "supported" else "supported"
    with (out / "claims_to_label.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    d = disagreements(out)
    assert d.count("UNSAFE ERROR") + d.count("FALSE ALARM") == 1


def test_unlabelled_rows_are_skipped_not_crashed(tmp_path, monkeypatch):
    qs = _fake_inputs(tmp_path, monkeypatch)
    out = tmp_path / "lab"
    make_sheets(tmp_path / "runs.jsonl", tmp_path / "scored.jsonl", out, qs, n_claims=4, n_answers=3)
    assert "skipped" in agreement(out)


def test_html_tool_is_blind_and_embeds_sheets(tmp_path, monkeypatch):
    qs = _fake_inputs(tmp_path, monkeypatch)
    out = tmp_path / "lab"
    make_sheets(tmp_path / "runs.jsonl", tmp_path / "scored.jsonl", out, qs, n_claims=4, n_answers=3)
    html = labeling.build_html(out).read_text(encoding="utf-8")
    assert "Claim number" in html and "What drove X?" in html
    assert "verifier_verdict" not in html and "judge_grade" not in html and "</script><script" not in html


def test_insufficient_claims_are_excluded_from_scoring(tmp_path, monkeypatch):
    qs = _fake_inputs(tmp_path, monkeypatch)
    out = tmp_path / "lab"
    make_sheets(tmp_path / "runs.jsonl", tmp_path / "scored.jsonl", out, qs, n_claims=6, n_answers=3)
    rows = list(csv.DictReader((out / "claims_to_label.csv").open(encoding="utf-8-sig")))
    rows[0]["claim_type"] = "insufficient"
    for r in rows:
        r["human_label"] = "supported"
    with (out / "claims_to_label.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report = agreement(out)
    assert "Claim verifier vs. human (5 claims)" in report and "1 claims of type 'insufficient'" in report


def test_sampling_never_includes_insufficient_claims(tmp_path, monkeypatch):
    qs = _fake_inputs(tmp_path, monkeypatch)
    runs = [json.loads(l) for l in (tmp_path / "runs.jsonl").read_text().splitlines()]
    for r in runs:
        for c in r["claims_round1"]:
            if c["claim_id"] in ("c0", "c1", "c6"):
                c["type"] = "insufficient"
    (tmp_path / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in runs))
    make_sheets(tmp_path / "runs.jsonl", tmp_path / "scored.jsonl", tmp_path / "lab", qs, n_claims=12, n_answers=3)
    sheet = (tmp_path / "lab" / "claims_to_label.csv").read_text(encoding="utf-8-sig")
    assert "insufficient" not in sheet and sheet.count("Claim number") == 9
