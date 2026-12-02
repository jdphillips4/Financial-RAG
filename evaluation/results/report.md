# Results

## Main comparison (four conditions)

accuracy = correct / scorable answerable+unanswerable questions; wrong_answer_rate = answered an answerable question incorrectly; wrongly_answered_unanswerable = should have declined but answered; false_abstain = declined an answerable question.

| model | condition | n | accuracy | wrong_answer_rate | wrongly_answered_unanswerable | false_abstain | total_s | tokens | llm_calls | cost_per_q_usd | cost_total_usd |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemini:gemini-3.8-flash | LLM-only | 50 | 0.780 | 0.075 | 0.200 | 0.150 | 7.063 | 1114.820 | 1.000 | 0.001 | 0.033 |
| gemini:gemini-3.8-flash | RAG | 50 | 0.360 | 0.125 | 0.000 | 0.675 | 6.224 | 3045.740 | 1.000 | 0.002 | 0.111 |
| gemini:gemini-3.8-flash | RAG + calculator | 50 | 0.360 | 0.125 | 0.000 | 0.675 | 6.298 | 2825.240 | 1.040 | 0.002 | 0.118 |
| gemini:gemini-3.8-flash | RAG + claim verification | 50 | 0.260 | 0.000 | 0.000 | 0.925 | 13.063 | 3121.460 | 1.460 | 0.003 | 0.138 |
| gemini:gemini-3.8-flash | Agent (no critic) | 50 | 0.700 | 0.075 | 0.000 | 0.300 | 20.099 | 4546.540 | 1.960 | 0.004 | 0.222 |
| gemini:gemini-3.8-flash | Planner-Executor-Critic agent | 50 | 0.560 | 0.050 | 0.000 | 0.500 | 55.304 | 8482.660 | 4.080 | 0.009 | 0.459 |
| ollama:qwen3:4b-instruct | LLM-only | 50 | 0.180 | 0.425 | 0.100 | 0.575 | 6.316 | 488.860 | 1.000 | 0.000 | 0.000 |
| ollama:qwen3:4b-instruct | RAG | 50 | 0.360 | 0.125 | 0.000 | 0.675 | 27.367 | 2638.800 | 1.000 | 0.000 | 0.000 |
| ollama:qwen3:4b-instruct | RAG + calculator | 50 | 0.360 | 0.150 | 0.000 | 0.650 | 37.171 | 3542.900 | 1.260 | 0.000 | 0.000 |
| ollama:qwen3:4b-instruct | RAG + claim verification | 50 | 0.300 | 0.025 | 0.000 | 0.850 | 36.236 | 3204.760 | 1.700 | 0.000 | 0.000 |
| openai:gpt-6-luna | LLM-only | 50 | 0.680 | 0.150 | 0.400 | 0.150 | 4.649 | 905.320 | 1.000 | 0.000 | 0.015 |
| openai:gpt-6-luna | RAG | 50 | 0.360 | 0.125 | 0.000 | 0.675 | 2.612 | 2391.000 | 1.000 | 0.000 | 0.017 |
| openai:gpt-6-luna | RAG + calculator | 50 | 0.360 | 0.150 | 0.000 | 0.650 | 2.801 | 2678.160 | 1.080 | 0.000 | 0.019 |
| openai:gpt-6-luna | RAG + claim verification | 50 | 0.320 | 0.075 | 0.000 | 0.775 | 3.920 | 2734.600 | 1.400 | 0.000 | 0.021 |
| openai:gpt-6-luna | Agent (no critic) | 50 | 0.600 | 0.075 | 0.000 | 0.425 | 6.024 | 3769.340 | 1.960 | 0.001 | 0.030 |
| openai:gpt-6-luna | Planner-Executor-Critic agent | 50 | 0.520 | 0.075 | 0.000 | 0.525 | 9.375 | 5183.800 | 3.020 | 0.001 | 0.044 |

## Correctness by architecture and model

1088 scored runs (12 excluded: errors or no gold label).

| mode | gemini:gemini-3.8-flash | ollama:qwen3:4b-instruct | openai:gpt-6-luna |
|---|---|---|---|
| direct | 0.780 | 0.180 | 0.680 |
| vector | 0.280 |  |  |
| bm25 | 0.240 |  |  |
| hybrid | 0.300 |  |  |
| hybrid_fy | 0.360 | 0.360 | 0.360 |
| oracle | 0.848 | 0.739 | 0.761 |
| rag_calc | 0.360 | 0.360 | 0.360 |
| rag_verified | 0.260 | 0.300 | 0.320 |
| agent_nocritic | 0.700 |  | 0.600 |
| agent | 0.560 |  | 0.520 |

![accuracy](chart_accuracy.png)

## What the verifier did

| mode | verifier_outcome | runs |
|---|---|---|
| agent | abstained_after_replan | 1 |
| agent | abstained_unverified | 12 |
| agent | all_supported | 33 |
| agent | initial_abstain | 46 |
| agent | refused_by_guardrail | 2 |
| agent | replanned_and_verified | 6 |
| rag_verified | abstained_after_revision | 11 |
| rag_verified | abstained_unverified | 10 |
| rag_verified | all_supported | 14 |
| rag_verified | initial_abstain | 111 |
| rag_verified | revised_and_verified | 4 |

## Correctness by question category

| category | direct | vector | bm25 | hybrid | hybrid_fy | oracle | rag_calc | rag_verified | agent_nocritic | agent |
|---|---|---|---|---|---|---|---|---|---|---|
| calculation | 0.417 | 0.062 | 0.000 | 0.000 | 0.125 | 0.524 | 0.125 | 0.000 | 0.500 | 0.281 |
| cross_period | 0.667 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.667 | 1.000 | 0.500 |
| insufficient_evidence | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| management_explanation | 0.556 | 0.000 | 0.000 | 0.000 | 0.000 | 0.667 | 0.000 | 0.000 | 0.667 | 0.167 |
| reported_fact | 0.533 | 0.100 | 0.100 | 0.200 | 0.250 | 0.870 | 0.250 | 0.200 | 0.575 | 0.575 |

## Insufficient-evidence behaviour

recall = unanswerable questions correctly declined; false-abstain = answerable questions wrongly declined.

| mode | model | abstain_recall | abstain_precision | false_abstain_rate |
|---|---|---|---|---|
| agent | gemini:gemini-3.8-flash | 1.000 | 0.333 | 0.500 |
| agent | openai:gpt-6-luna | 1.000 | 0.323 | 0.525 |
| agent_nocritic | gemini:gemini-3.8-flash | 1.000 | 0.455 | 0.300 |
| agent_nocritic | openai:gpt-6-luna | 1.000 | 0.370 | 0.425 |
| bm25 | gemini:gemini-3.8-flash | 1.000 | 0.217 | 0.900 |
| direct | gemini:gemini-3.8-flash | 0.800 | 0.571 | 0.150 |
| direct | ollama:qwen3:4b-instruct | 0.900 | 0.281 | 0.575 |
| direct | openai:gpt-6-luna | 0.600 | 0.500 | 0.150 |
| hybrid | gemini:gemini-3.8-flash | 1.000 | 0.238 | 0.800 |
| hybrid_fy | gemini:gemini-3.8-flash | 1.000 | 0.270 | 0.675 |
| hybrid_fy | ollama:qwen3:4b-instruct | 1.000 | 0.270 | 0.675 |
| hybrid_fy | openai:gpt-6-luna | 1.000 | 0.270 | 0.675 |
| oracle | gemini:gemini-3.8-flash | 1.000 | 0.625 | 0.167 |
| oracle | ollama:qwen3:4b-instruct | 1.000 | 0.667 | 0.139 |
| oracle | openai:gpt-6-luna | 1.000 | 0.556 | 0.222 |
| rag_calc | gemini:gemini-3.8-flash | 1.000 | 0.270 | 0.675 |
| rag_calc | ollama:qwen3:4b-instruct | 1.000 | 0.278 | 0.650 |
| rag_calc | openai:gpt-6-luna | 1.000 | 0.278 | 0.650 |
| rag_verified | gemini:gemini-3.8-flash | 1.000 | 0.213 | 0.925 |
| rag_verified | ollama:qwen3:4b-instruct | 1.000 | 0.227 | 0.850 |
| rag_verified | openai:gpt-6-luna | 1.000 | 0.244 | 0.775 |
| vector | gemini:gemini-3.8-flash | 1.000 | 0.238 | 0.800 |

## Latency (seconds)

| mode | retrieval_s | llm_s | total_s | total_p95_s |
|---|---|---|---|---|
| direct | 0.000 | 6.007 | 6.009 | 11.185 |
| vector | 0.106 | 6.011 | 6.117 | 9.638 |
| bm25 | 0.060 | 4.140 | 4.201 | 5.965 |
| hybrid | 0.116 | 4.895 | 5.011 | 7.878 |
| hybrid_fy | 0.396 | 11.670 | 12.068 | 31.092 |
| oracle | 0.000 | 12.046 | 12.048 | 38.490 |
| rag_calc | 0.387 | 15.034 | 15.423 | 55.054 |
| rag_verified | 0.365 | 17.271 | 17.739 | 61.181 |
| agent_nocritic | 0.000 | 12.839 | 13.061 | 40.538 |
| agent | 0.000 | 31.831 | 32.340 | 143.717 |

![latency](chart_latency.png)

## Tokens and cost per question


| mode | model | prompt_tokens | completion_tokens | avg_cost_usd |
|---|---|---|---|---|
| agent | gemini:gemini-3.8-flash | 7545.02000 | 937.64000 | 0.00917 |
| agent | openai:gpt-6-luna | 4266.40000 | 917.40000 | 0.00089 |
| agent_nocritic | gemini:gemini-3.8-flash | 4201.08000 | 345.46000 | 0.00445 |
| agent_nocritic | openai:gpt-6-luna | 3194.64000 | 574.70000 | 0.00061 |
| bm25 | gemini:gemini-3.8-flash | 2782.54000 | 72.48000 | 0.00236 |
| direct | gemini:gemini-3.8-flash | 432.24000 | 90.40000 | 0.00066 |
| direct | ollama:qwen3:4b-instruct | 406.60000 | 82.26000 | 0.00000 |
| direct | openai:gpt-6-luna | 383.58000 | 521.74000 | 0.00030 |
| hybrid | gemini:gemini-3.8-flash | 2568.00000 | 77.74000 | 0.00222 |
| hybrid_fy | gemini:gemini-3.8-flash | 2537.80000 | 86.06000 | 0.00223 |
| hybrid_fy | ollama:qwen3:4b-instruct | 2478.30000 | 160.50000 | 0.00000 |
| hybrid_fy | openai:gpt-6-luna | 2145.62000 | 245.38000 | 0.00034 |
| oracle | gemini:gemini-3.8-flash | 2567.19565 | 118.15217 | 0.00237 |
| oracle | ollama:qwen3:4b-instruct | 2506.10870 | 153.82609 | 0.00000 |
| oracle | openai:gpt-6-luna | 2068.97826 | 192.41304 | 0.00030 |
| rag_calc | gemini:gemini-3.8-flash | 2746.14000 | 79.10000 | 0.00236 |
| rag_calc | ollama:qwen3:4b-instruct | 3335.74000 | 207.16000 | 0.00000 |
| rag_calc | openai:gpt-6-luna | 2415.46000 | 262.70000 | 0.00037 |
| rag_verified | gemini:gemini-3.8-flash | 2981.04000 | 140.42000 | 0.00276 |
| rag_verified | ollama:qwen3:4b-instruct | 2975.14000 | 229.62000 | 0.00000 |
| rag_verified | openai:gpt-6-luna | 2357.14000 | 377.46000 | 0.00042 |
| vector | gemini:gemini-3.8-flash | 2424.06000 | 81.48000 | 0.00212 |

## Citation behaviour (attribution proxy)

citation_relevant_rate = share of cited chunks that contain gold evidence. This does not check that the claim is entailed by the passage - that is the claim-level verification step.

| mode | has_citation | citation_valid_rate | citation_relevant_rate |
|---|---|---|---|
| agent | 0.780 | 1.000 | 0.426 |
| agent_nocritic | 0.930 | 1.000 | 0.360 |
| bm25 | 0.440 | 1.000 | 0.000 |
| hybrid | 0.500 | 1.000 | 0.000 |
| hybrid_fy | 0.840 | 1.000 | 0.112 |
| oracle | 0.812 | 0.946 | 1.000 |
| rag_calc | 0.793 | 1.000 | 0.106 |
| rag_verified | 0.793 | 1.000 | 0.081 |
| vector | 0.520 | 1.000 | 0.045 |

## Failure triage (wrong answers)

| index | runs |
|---|---|
| declined an answerable question | 451 |
| no retrieval (model memory) | 68 |
| retrieval or generation (compare with oracle) | 56 |
| generation/reasoning (gold evidence was supplied) | 11 |

## Retrieval quality (no LLM)

| mode | mrr | hit@1 | hit@3 | hit@5 | hit@10 | full@5 | retrieval_ms |
|---|---|---|---|---|---|---|---|
| vector | 0.022 | 0.000 | 0.000 | 0.025 | 0.100 | 0.000 | 26.762 |
| bm25 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 34.127 |
| hybrid | 0.037 | 0.000 | 0.050 | 0.050 | 0.100 | 0.050 | 42.538 |
| hybrid_fy | 0.088 | 0.000 | 0.100 | 0.175 | 0.275 | 0.150 | 58.230 |

![retrieval](chart_retrieval.png)
