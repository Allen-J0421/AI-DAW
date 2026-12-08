"""Observability: every agent run is saved as a JSON trace (prompts, model replies,
tool calls with arguments and results, token usage, timings)."""
import json
import time

from .. import state


class Trace:
    def __init__(self, project_id: str, mode: str, model: str | None, user_input: str = ""):
        self.started = time.time()
        self.data = {"id": state.new_id("tr"), "project_id": project_id, "mode": mode, "model": model,
                     "user_input": user_input, "started_at": state.now(), "events": [],
                     "usage": {"prompt_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "llm_calls": 0},
                     "outcome": None}

    @property
    def id(self) -> str:
        return self.data["id"]

    def event(self, kind: str, **payload) -> None:
        self.data["events"].append({"t": round(time.time() - self.started, 3), "kind": kind, **payload})

    def usage(self, meta) -> None:
        if meta is None:
            return
        u = self.data["usage"]
        u["llm_calls"] += 1
        u["prompt_tokens"] += getattr(meta, "prompt_token_count", 0) or 0
        u["output_tokens"] += getattr(meta, "candidates_token_count", 0) or 0
        u["thinking_tokens"] += getattr(meta, "thoughts_token_count", 0) or 0

    def finish(self, outcome: dict) -> dict:
        self.data["outcome"] = outcome
        self.data["duration_s"] = round(time.time() - self.started, 2)
        d = state.project_dir(self.data["project_id"]) / "traces"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{self.id}.json").write_text(json.dumps(self.data, indent=1, default=str))
        return self.data


def list_traces(project_id: str) -> list[dict]:
    d = state.project_dir(project_id) / "traces"
    out = []
    if d.exists():
        for f in sorted(d.glob("tr_*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            t = json.loads(f.read_text())
            out.append({"id": t["id"], "mode": t["mode"], "model": t["model"], "user_input": t["user_input"],
                        "started_at": t["started_at"], "duration_s": t.get("duration_s"), "usage": t["usage"],
                        "outcome": (t.get("outcome") or {}).get("status")})
    return out


def load_trace(project_id: str, trace_id: str) -> dict:
    return json.loads((state.project_dir(project_id) / "traces" / f"{trace_id}.json").read_text())
