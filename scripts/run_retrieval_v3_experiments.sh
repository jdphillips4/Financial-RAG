#!/usr/bin/env bash
# End-to-end runs with the retrieval-v3 retriever. Writes ONLY to *_v3 files; the submitted
# evaluation/results/runs.jsonl and scored.jsonl are never touched (run_experiments refuses to).
# Every stage is resumable: re-run the same stage and finished questions are skipped.
#
#   bash scripts/run_retrieval_v3_experiments.sh 1     # plain RAG + calc + claim gate; Gemini + OpenAI  (~10 min, ~$0.4)
#   bash scripts/run_retrieval_v3_experiments.sh 2     # agent without / with critic; Gemini + OpenAI     (~1 h, ~$0.8)
#   bash scripts/run_retrieval_v3_experiments.sh 3     # local Qwen3 4B: RAG + claim gate                   (~1 h, free)
#   bash scripts/run_retrieval_v3_experiments.sh score # grade the answers and print the comparison
set -euo pipefail
Q=evaluation/questions_eval50.json
FEW=evaluation/fewshot_examples.json
OUT=evaluation/results/runs_v3.jsonl
GEM=gemini:gemini-3.8-flash
OAI=openai:gpt-6-luna
QWEN=ollama:qwen3:4b-instruct
export AGENT_RETRIEVAL_MODE=hybrid_v3     # rag_calc, rag_verified and the agent's tools use the new retriever

case "${1:-}" in
  1) python -m evaluation.run_experiments --questions $Q --fewshot $FEW --models $GEM,$OAI \
        --modes hybrid_v3,rag_calc,rag_verified --out $OUT ;;
  2) python -m evaluation.run_experiments --questions $Q --fewshot $FEW --models $GEM,$OAI \
        --modes agent_nocritic,agent --sleep 1 --out $OUT ;;
  3) python -m evaluation.run_experiments --questions $Q --fewshot $FEW --models $QWEN \
        --modes hybrid_v3,rag_verified --out $OUT ;;
  score)
     python -m evaluation.score_runs --runs $OUT --out evaluation/results/scored_v3.jsonl --judge $GEM
     python -m evaluation.compare_runs --summary ;;
  *) echo "usage: bash scripts/run_retrieval_v3_experiments.sh 1|2|3|score"; exit 1 ;;
esac
