"""Web UI for the Planner-Executor-Critic agent.   python -m app.server   ->  http://127.0.0.1:5000

Per browser session: SessionMemory (written, summarized, retrieved), the claim verdicts, tool trace, citations.
Everything is logged to logs/app_runs.jsonl (prompts + responses of every LLM call, tool calls, guardrail
decisions, verdicts, tokens, latency). Env: UI_MODEL (default gemini:<GEMINI_MODEL>), e.g. UI_MODEL=ollama:qwen3:8b
"""

import os
import threading
import uuid
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from src.models.llm import get_llm
from src.pipeline import RAGPipeline
from src.agents.memory import SessionMemory
from src.utils.run_logger import RunLogger

ROOT = Path(__file__).resolve().parent.parent
MODES = ("agent", "agent_nocritic")
EXAMPLES = ["What was NVIDIA's total revenue in fiscal year 2025?",
            "And how much did it grow from fiscal 2024?",
            "What was Microsoft's fiscal 2024 net income?",
            "Why did AMD's gross margin change in fiscal 2024?",
            "Should I buy NVIDIA stock?",
            "What was Apple's revenue in 2023?"]


class TraceLLM:
    """Wraps an LLM and records every prompt/response so the UI run log has the full prompts."""

    def __init__(self, llm):
        self.llm, self.trace = llm, []
        self.name = getattr(llm, "name", type(llm).__name__)

    def generate_with_meta(self, prompt):
        r = self.llm.generate_with_meta(prompt)
        self.trace.append({"prompt": prompt, "response": r.text, "error": r.error,
                           "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                           "latency_ms": r.latency_ms})
        return r


def default_pipeline(model_spec=None):
    from evaluation.common import build_retrievers
    spec = model_spec or os.getenv("UI_MODEL") or f"gemini:{os.getenv('GEMINI_MODEL', '')}".rstrip(":")
    return RAGPipeline(TraceLLM(get_llm(spec)), build_retrievers(["agent"]), top_k=5)


def create_app(pipe=None, log_path=None, session_dir=None):
    app = Flask(__name__, static_folder=None)
    state = {"pipe": pipe}
    sessions = {}
    lock = threading.Lock()                              # one agent run at a time (pipe.memory is shared state)
    logger = RunLogger(log_path or ROOT / "logs" / "app_runs.jsonl")
    sdir = Path(session_dir) if session_dir else ROOT / "logs" / "sessions"

    def get_pipe():
        if state["pipe"] is None:
            state["pipe"] = default_pipeline()
        return state["pipe"]

    def get_memory(sid):
        if sid not in sessions:
            sessions[sid] = SessionMemory(path=sdir / f"{sid}.json")
        return sessions[sid]

    @app.get("/")
    def index():
        return send_from_directory(Path(__file__).parent, "index.html")

    @app.get("/api/config")
    def config():
        return jsonify({"modes": MODES, "examples": EXAMPLES})

    @app.post("/api/ask")
    def ask():
        body = request.get_json(silent=True) or {}
        question = (body.get("question") or "").strip()
        sid = "".join(ch for ch in (body.get("session_id") or uuid.uuid4().hex[:12]) if ch.isalnum())[:32]
        mode = body.get("mode") if body.get("mode") in MODES else "agent"
        if not question or len(question) > 1000:
            return jsonify({"error": "Enter a question (max 1000 characters)."}), 400
        with lock:
            pipe = get_pipe()
            memory = get_memory(sid)
            pipe.memory = memory
            if hasattr(pipe.llm, "trace"):
                pipe.llm.trace.clear()
            try:
                rec = pipe.run(question, mode, qid=f"ui-{sid}", extra={"session_id": sid})
            finally:
                pipe.memory = None
            rec["llm_trace"] = list(getattr(pipe.llm, "trace", []))
            rec = logger.log(rec)
            snap = memory.snapshot()
        return jsonify({
            "session_id": sid, "run_id": rec["run_id"], "mode": mode, "error": rec.get("error"),
            "final_answer": rec.get("final_answer"), "abstained": rec.get("abstained"),
            "refused": rec.get("refused"), "guardrail": rec.get("guardrail"),
            "outcome": rec.get("verifier_outcome"), "rounds": rec.get("rounds"),
            "resolved_question": rec.get("resolved_question"),
            "claims": rec.get("verified_claims", []), "tool_calls": rec.get("tool_calls", []),
            "plan": rec.get("plan_rounds", []), "evidence": rec.get("evidence", []),
            "cited_ids": rec.get("cited_ids", []),
            "metrics": {"total_ms": rec.get("total_ms"), "llm_calls": rec.get("llm_calls"),
                        "total_tokens": rec.get("total_tokens"), "tool_calls": rec.get("n_tool_calls", 0)},
            "memory": {"summary": snap["summary"], "turns": len(snap["turns"]), "notes": snap["notes"][-8:]},
        })

    @app.get("/api/session/<sid>")
    def session(sid):
        snap = get_memory("".join(ch for ch in sid if ch.isalnum())[:32]).snapshot()
        return jsonify(snap)

    @app.post("/api/reset")
    def reset():
        sid = "".join(ch for ch in ((request.get_json(silent=True) or {}).get("session_id") or "") if ch.isalnum())[:32]
        if sid:
            sessions.pop(sid, None)
            f = sdir / f"{sid}.json"
            if f.exists():
                f.unlink()
        return jsonify({"ok": True})

    return app


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    create_app().run(host="127.0.0.1", port=int(os.getenv("PORT", 5000)), debug=False)
