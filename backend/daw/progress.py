"""Live progress for agent runs (auto-mix, chat), streamed to the browser as server-sent events.

The browser picks a run id, opens GET /api/progress/<run id>, then starts the work with
?run=<run id>. While the work runs, code anywhere below it calls step("Measuring 25 tracks")
and the step appears in the assistant panel as it happens. With no run active, step() does nothing.
"""
import contextvars
import re
import threading
import time
from contextlib import contextmanager

RUN_ID_RE = re.compile(r"[A-Za-z0-9_-]{6,64}")
_KEEP_S = 600  # forget finished runs after this long

_current: contextvars.ContextVar[str | None] = contextvars.ContextVar("progress_run", default=None)
_runs: dict[str, dict] = {}
_lock = threading.Lock()


def valid(run_id: str | None) -> bool:
    return bool(run_id and RUN_ID_RE.fullmatch(run_id))


def channel(run_id: str) -> dict:
    with _lock:
        now = time.time()
        for k in [k for k, r in _runs.items() if now - r["created"] > _KEEP_S]:
            del _runs[k]
        return _runs.setdefault(run_id, {"created": now, "events": [], "done": False})


@contextmanager
def running(run_id: str | None):
    """Report steps from the work inside this block to run_id (ignored if not a valid id)."""
    if not valid(run_id):
        yield
        return
    ch = channel(run_id)
    token = _current.set(run_id)
    try:
        yield
    finally:
        _current.reset(token)
        with _lock:
            ch["done"] = True


def step(text: str, kind: str = "step", **extra) -> None:
    """One line of progress. kind: step (a new stage), detail (a note under the current stage),
    thought (the model's own words between tool calls)."""
    run_id = _current.get()
    if not run_id:
        return
    ch = channel(run_id)
    with _lock:
        ch["events"].append({"kind": kind, "text": text, "t": round(time.time() - ch["created"], 2), **extra})


def current_steps() -> list[dict]:
    """The steps the active run has recorded so far, to keep with a chat reply."""
    run_id = _current.get()
    if not run_id or run_id not in _runs:
        return []
    with _lock:
        return [dict(e) for e in _runs[run_id]["events"]]


def snapshot(run_id: str, start: int) -> tuple[list[dict], bool]:
    ch = channel(run_id)
    with _lock:
        return [dict(e) for e in ch["events"][start:]], ch["done"]
