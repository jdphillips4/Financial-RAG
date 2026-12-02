# Labelling instructions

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
