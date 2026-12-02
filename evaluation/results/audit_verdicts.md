# Verifier audit over all logged runs

Claims audited (excluding 'insufficient' meta-claims): **121**, of which **60** were verified 'supported'.

## 1. What each 'supported' verdict rests on

| model | calculator | llm_entailment+quote_guard | per_period_code | row_filing_year_match | row_year_match | sentence_match |
|---|---|---|---|---|---|---|
| gemini:gemini-3.8-flash | 9 | 2 | 1 | 1 | 34 | 10 |
| ollama:qwen3:4b-instruct | 0 | 0 | 0 | 0 | 0 | 1 |
| openai:gpt-6-luna | 0 | 0 | 0 | 0 | 0 | 2 |

`sentence_match` approvals: **13** (22% of all 'supported'). It checks that the figure, a metric word and the fiscal year all appear in one sentence, not that they belong together (the c24 error).

## 2. Ambiguous sentence_match approvals (the matched sentence names 2+ fiscal years): **6**

These are the approvals at risk of the c24 failure. It is an upper bound on exposure, since most are fine.

- [gemini:gemini-3.8-flash] Qualcomm's net income in fiscal 2024 was $10.1 billion.
  - matched: "40
Fiscal 2024 Overview
Revenues were $39.0 billion, an increase of 9% compared to revenues of $35.8 billion in fiscal 2023, with net income of $10.1 billion, an increase of 40% compared to net income of $7.2 billion in fiscal 2023."
- [gemini:gemini-3.8-flash] Qualcomm's research and development expenditures were $9.0 billion in fiscal 2025.
  - matched: "•
Our research and development expenditures were $9.0 billion in fiscal 2025 and $8.9 billion in fiscal 2024."
- [gemini:gemini-3.8-flash] Qualcomm's total revenues were $44.2 billion in fiscal 2022.
  - matched: "Fiscal 2022 Overview and Other Recent Events
Revenues were $44.2 billion, an increase of 32% compared to revenues of $33.6 billion in fiscal 2021, with net income of $12.9 billion, an increase of 43% compared to net income of $9.0 billion in fiscal 2021."
- [gemini:gemini-3.8-flash] Qualcomm's total revenues were $35.8 billion in fiscal 2023.
  - matched: "Fiscal 2023 Overview
Revenues were $35.8 billion, a decrease of 19% compared to revenues of $44.2 billion in fiscal 2022, with net income of $7.2 billion, a decrease of 44% compared to net income of $12.9 billion in fiscal 2022."
- [openai:gpt-6-luna] Adobe's net income decreased by 8% from fiscal 2020 to fiscal 2021.
  - matched: "42
Table of Content
s
•
Net income of $4.82 billion decreased by $438 million, or 8%, during fiscal 2021 from $5.26 billion in fiscal 2020 primarily due to the change in provision for income taxes, which was largely driven by the non-recurring benefit from inc"
- [ollama:qwen3:4b-instruct] The company reported $10.1 billion in revenue for fiscal 2025.
  - matched: "38
Fiscal 2025 Overview
Revenues were $44.3 billion, an increase of 14% compared to revenues of $39.0 billion in fiscal 2024, with net income of $5.5 billion, a decrease of 45% compared to net income of $10.1 billion in fiscal 2024."

## 3. Vague claims

- claims that name no company: **26** of 121
- numeric claims (fact/calculation/cross-period) naming no fiscal year: **9**
- numeric claims naming neither company nor year: **8**

- [gemini:gemini-3.8-flash] (unsupported) The reported amount is $574,785 million.
- [gemini:gemini-3.8-flash] (unsupported) The reported figure is $17,055 million.
- [gemini:gemini-3.8-flash] (unsupported) The reported figure is $2,311 million.
- [gemini:gemini-3.8-flash] (unsupported) The figure is 6.41%.
- [gemini:gemini-3.8-flash] (unsupported) The figure is approximately 6.4%.
- [gemini:gemini-3.8-flash] (unsupported) The amount is $12,248 million.
- [gemini:gemini-3.8-flash] (unsupported) The amount is $12.2 billion.
- [gemini:gemini-3.8-flash] (unsupported) The calculated change between -$760 million and $60,922 million is -8,116.05%.

## 4. Possible segment-vs-total mix-ups

Numeric claims mentioning a segment or product line that were decided by a table row on a metric the verifier knows only as company totals (the c04 pattern). A manual look is needed; this list is a lead, not a count of errors.

Candidates: **3** (contradicted: 2)

- [gemini:gemini-3.8-flash] (contradicted) Data Center segment sales were $3,694 million in FY21.
  - filing reports [16434.0] for this metric in fiscal 2021, not $3,694 million
- [gemini:gemini-3.8-flash] (contradicted) Data Center segment sales were $6,043 million in FY22.
  - filing reports [23601.0] for this metric in fiscal 2022, not $6,043 million
- [gemini:gemini-3.8-flash] (supported) Adobe's Digital Media segment gross profit in fiscal 2023 was $13,551 million.
  - figure found in a row/sentence for this metric and fiscal year
