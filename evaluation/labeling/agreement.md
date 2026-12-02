# Agreement with hand labels

## Claim verifier vs. human (30 claims)

- Cohen's kappa: **0.79**, raw agreement 90%
- Verifier said 'supported' when the human said not supported (unsafe errors): **1**
- Verifier said not supported when the human said supported (false alarms): **2**
- Precision of 'supported': 94%
- Recall of 'supported': 89%

| human \ system | supported | not_supported |
|---|---|---|
| supported | 16 | 2 |
| not_supported | 1 | 11 |

### By claim type

| claim type | n | agreement | kappa |
|---|---|---|---|
| calculation (code-checked) | 5 | 80% | 0.62 |
| cross_period (code-checked) | 2 | 100% | undefined (one label only) |
| management_explanation (LLM-checked) | 2 | 100% | undefined (one label only) |
| reported_fact (code-checked) | 21 | 90% | 0.80 |

## LLM judge vs. human (20 answers)

- 3-class kappa (correct / partial / incorrect): **0.61**, raw agreement 80%
- Binary kappa (correct vs. not; the scoring rule used in the tables): **0.57**

| human \ system | correct | partial | incorrect |
|---|---|---|---|
| correct | 11 | 3 | 0 |
| partial | 1 | 3 | 0 |
| incorrect | 0 | 0 | 2 |


Small samples: report these as indicative, with the counts. A kappa from ~20-30 items has a wide interval.