from evaluation.audit_verdicts import audit, years_in


def _v(text, verdict="supported", method="sentence_match", quote="", typ="reported_fact", reason=""):
    return {"text": text, "type": typ, "verdict": verdict, "method": method, "quote": quote, "reason": reason}


def test_audit_counts_methods_ambiguity_vague_and_segments():
    runs = [
        {"run_id": "r1", "mode": "rag_verified", "model": "m1", "claims_round1": [
            _v("Qualcomm reported $10.1 billion in revenue for fiscal 2025.",
               quote="Revenues were $44.3 billion in fiscal 2025 with net income of $10.1 billion in fiscal 2024."),
            _v("Revenue was $5 million.", verdict="unsupported", method="code"),
            _v("AMD Data Center segment sales were $3,694 million in FY21.", verdict="contradicted", method="row_year_mismatch",
               reason="filing reports [16434.0]"),
            _v("AMD net income was $1 in FY22.", method="row_year_match"),
            _v("The answer does not identify the company.", typ="insufficient"),
        ]},
        {"run_id": "r2", "mode": "direct", "model": "m1", "claims_round1": [_v("ignored")]},
        {"run_id": "r3", "mode": "agent", "model": "m2", "error": "boom", "claims_round1": [_v("ignored")]},
    ]
    text = audit(runs)
    assert "Claims audited (excluding 'insufficient' meta-claims): **4**" in text and "**2** were verified" in text
    assert "ambiguous sentence_match approvals (the matched sentence names 2+ fiscal years): **1**" in text.replace("Ambiguous", "ambiguous")
    assert "numeric claims naming neither company nor year: **1**" in text
    assert "Candidates: **1** (contradicted: 1)" in text
    assert years_in("fiscal 2025 and FY24") == {2025, 2024}
