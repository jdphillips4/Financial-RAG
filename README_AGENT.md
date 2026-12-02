# Planner-Executor-Critic agent, memory, guardrails, web UI

## Install
    pip install flask
    unzip -o agent-ui.zip          # from the repo root, on branch multicompany
    python -m pytest tests -q      # 55 pass offline

## Run the web UI
    python -m app.server           # http://127.0.0.1:5000
    UI_MODEL=ollama:qwen3:8b python -m app.server      # or openai:gpt-4.1-mini, gemini:<model>
Logs: logs/app_runs.jsonl (every prompt/response, tool call, guardrail decision, verdict, tokens, latency);
session memory: logs/sessions/<id>.json.

## Evaluate the agent (adds two conditions to the table)
    python -m evaluation.run_experiments --questions evaluation/questions_eval50.json \
        --models gemini:$GEMINI_MODEL --modes agent_nocritic,agent --sleep 1
    python -m evaluation.score_runs && python -m evaluation.analyze

## Where each assignment item lives
| Requirement | File |
|---|---|
| Planner / Executor / Critic | src/agents/pec.py (planner JSON plan, code executor, claim-verifier critic, replan x2, code abstain gate) |
| 2+ tools + tool-call log | src/agents/tools.py (search_filings, table_lookup, calculator); record["tool_calls"] |
| Stateful memory: write / summarize / retrieve | src/agents/memory.py |
| Guardrails: refusals, citations, tool restrictions | src/agents/guardrails.py (+ allowlist/budget in tools.py) |
| Web UI | app/server.py, app/index.html |
| Tests | tests/test_agent.py |
