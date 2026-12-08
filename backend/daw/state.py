"""Project state, storage, the command history (apply/undo/redo) and the validator.

Every change, from the AI or the user, is an op inside a changeset:
    op = {id, track, path, from, to, reason, evidence, expect?}
Paths are whole groups so a change reads as one setting:
    gain_db | pan | reverb_send | hpf | eq.<n> | compressor | deesser
"""
import copy
import hashlib
import json
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

from . import config

GROUPS = ["gain_db", "pan", "reverb_send", "hpf", "eq", "compressor", "deesser"]
EQ_SLOTS = 4

_locks: dict[str, threading.RLock] = {}


def project_lock(pid: str) -> threading.RLock:
    return _locks.setdefault(pid, threading.RLock())


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def now() -> float:
    return round(time.time(), 3)


# ---------- defaults ----------

def default_chain() -> dict:
    return {
        "hpf": {"enabled": False, "freq": 30.0},
        "eq": [{"enabled": False, "type": "peak", "freq": 1000.0, "gain_db": 0.0, "q": 1.0} for _ in range(EQ_SLOTS)],
        "compressor": {"enabled": False, "threshold_db": -18.0, "ratio": 2.0, "attack_ms": 10.0,
                       "release_ms": 120.0, "makeup_db": 0.0},
        "deesser": {"enabled": False, "freq": 6000.0, "threshold_db": -30.0, "ratio": 4.0},
    }


def new_track(name: str, filename: str, asset_hash: str, n_samples: int, role: str,
              role_source: str, role_confirmed: bool) -> dict:
    return {
        "id": new_id("t"), "name": name, "filename": filename, "asset_hash": asset_hash,
        "n_samples": n_samples, "duration_s": round(n_samples / config.SR, 2),
        "role": role, "role_source": role_source, "role_confirmed": role_confirmed,
        "gain_db": 0.0, "pan": 0.0, "reverb_send": 0.0, "mute": False,
        "chain": default_chain(), "added_at": now(),
    }


def new_project(name: str) -> dict:
    return {
        "id": new_id("p"), "name": name, "created_at": now(), "intent": "", "reference": None,
        "tracks": [], "locks": [],              # locks: [{track, group}]
        "memory": {"rejected": [], "chat": []},  # rejected: [{track, path, direction, value, at}]
        "changesets": {}, "history": [], "redo": [], "version": 0,
    }


# ---------- storage ----------

def project_dir(pid: str) -> Path:
    return config.PROJECTS_DIR / pid


def save(project: dict) -> None:
    d = project_dir(project["id"])
    d.mkdir(parents=True, exist_ok=True)
    project["version"] += 1
    tmp = d / "state.json.tmp"
    tmp.write_text(json.dumps(project, indent=1))
    tmp.replace(d / "state.json")


def load(pid: str) -> dict:
    path = project_dir(pid) / "state.json"
    if not path.exists():
        raise KeyError(pid)
    return json.loads(path.read_text())


_PID_RE = re.compile(r"p_[0-9a-f]{8}")


def delete_project(pid: str) -> None:
    """Remove a project folder and everything in it (assets, caches, renders, exports, traces).
    Raises KeyError if no such project. The id comes from a URL, so it must look like one we
    issued and resolve to a direct child of PROJECTS_DIR before anything is removed."""
    if not _PID_RE.fullmatch(pid):
        raise KeyError(pid)
    root = config.PROJECTS_DIR.resolve()
    d = project_dir(pid).resolve()
    if d.parent != root or not (d / "state.json").is_file():
        raise KeyError(pid)
    shutil.rmtree(d)


def forget_lock(pid: str) -> None:
    _locks.pop(pid, None)


def list_projects() -> list[dict]:
    out = []
    if config.PROJECTS_DIR.exists():
        for d in sorted(config.PROJECTS_DIR.iterdir()):
            f = d / "state.json"
            if f.exists():
                p = json.loads(f.read_text())
                out.append({"id": p["id"], "name": p["name"], "tracks": len(p["tracks"]), "created_at": p["created_at"]})
    return out


# ---------- paths into a track ----------

def track_by_id(project: dict, tid: str) -> dict:
    for t in project["tracks"]:
        if t["id"] == tid:
            return t
    raise KeyError(f"unknown track {tid}")


def group_of(path: str) -> str:
    return path.split(".")[0]


def get_value(track: dict, path: str):
    if path in ("gain_db", "pan", "reverb_send"):
        return track[path]
    if path.startswith("eq."):
        return copy.deepcopy(track["chain"]["eq"][int(path.split(".")[1])])
    return copy.deepcopy(track["chain"][path])


def set_value(track: dict, path: str, value) -> None:
    if path in ("gain_db", "pan", "reverb_send"):
        track[path] = float(value)
    elif path.startswith("eq."):
        track["chain"]["eq"][int(path.split(".")[1])] = copy.deepcopy(value)
    else:
        track["chain"][path] = copy.deepcopy(value)


def render_params(track: dict) -> dict:
    """Everything that affects how a track sounds."""
    return {"asset": track["asset_hash"], "gain_db": track["gain_db"], "pan": track["pan"],
            "reverb_send": track["reverb_send"], "mute": track["mute"], "chain": track["chain"]}


def stable_hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def mix_hash(project: dict) -> str:
    return stable_hash([render_params(t) for t in project["tracks"]])


# ---------- validator ----------

LIMITS = {
    "gain_db": (-30.0, 12.0), "pan": (-1.0, 1.0), "reverb_send": (0.0, 1.0),
    "hpf.freq": (20.0, 400.0),
    "eq.freq": (30.0, 16000.0), "eq.gain_db": (-12.0, 6.0), "eq.q": (0.3, 8.0),
    "compressor.threshold_db": (-50.0, 0.0), "compressor.ratio": (1.0, 8.0),
    "compressor.attack_ms": (0.5, 100.0), "compressor.release_ms": (20.0, 1000.0),
    "compressor.makeup_db": (0.0, 12.0),
    "deesser.freq": (3000.0, 12000.0), "deesser.threshold_db": (-60.0, 0.0), "deesser.ratio": (1.0, 10.0),
}
EQ_TYPES = {"peak", "low_shelf", "high_shelf"}


def _check_range(key: str, value) -> str | None:
    lo, hi = LIMITS[key]
    try:
        v = float(value)
    except (TypeError, ValueError):
        return f"{key} must be a number"
    if not (lo - 1e-9 <= v <= hi + 1e-9):
        return f"{key}={v:g} outside allowed range [{lo:g}, {hi:g}]"
    return None


def check_op_value(path: str, value) -> str | None:
    group = group_of(path)
    if group in ("gain_db", "pan", "reverb_send"):
        return _check_range(group, value)
    if not isinstance(value, dict):
        return f"{path} expects an object"
    if group == "eq":
        idx = int(path.split(".")[1]) if "." in path else -1
        if not (0 <= idx < EQ_SLOTS):
            return f"EQ slot must be 0..{EQ_SLOTS - 1}"
        if value.get("type") not in EQ_TYPES:
            return f"EQ type must be one of {sorted(EQ_TYPES)}"
        for k in ("freq", "gain_db", "q"):
            if (err := _check_range(f"eq.{k}", value.get(k))):
                return err
        return None
    if group == "hpf":
        return _check_range("hpf.freq", value.get("freq"))
    if group in ("compressor", "deesser"):
        for key in LIMITS:
            if key.startswith(group + "."):
                if (err := _check_range(key, value.get(key.split(".")[1]))):
                    return err
        return None
    return f"unknown setting {path}"


def is_locked(project: dict, track_id: str, path: str) -> bool:
    g = group_of(path)
    return any(l["track"] == track_id and l["group"] in (g, "*") for l in project["locks"])


def direction(path: str, before, after) -> str:
    """Coarse direction of a change, used to remember rejections."""
    def scalar(v):
        if v is None:
            return 0.0
        if isinstance(v, dict):
            if not v.get("enabled"):
                return 0.0
            return float(v.get("gain_db", v.get("ratio", v.get("freq", 1.0))))
        return float(v)
    if isinstance(after, dict) and isinstance(before, dict) and after.get("enabled") != before.get("enabled"):
        return "on" if after.get("enabled") else "off"
    b, a = scalar(before), scalar(after)
    return "up" if a > b else "down" if a < b else "same"


def was_rejected(project: dict, op: dict) -> bool:
    d = direction(op["path"], op["from"], op["to"])
    return any(r["track"] == op["track"] and r["path"] == op["path"] and r["direction"] == d
               for r in project["memory"]["rejected"])


def validate(project: dict, ops: list[dict], author: str, mode: str) -> tuple[list, list, list]:
    """Return (ok_ops, blocked, warnings). mode: 'auto' (baseline / new track) or 'instruction'.
    Locks only constrain the AI. Rejected changes are blocked in auto mode, warned in instruction mode."""
    ok, blocked, warnings = [], [], []
    seen = set()
    for op in ops:
        try:
            track = track_by_id(project, op["track"])
        except KeyError:
            blocked.append({"op": op, "reason": f"unknown track {op['track']}"})
            continue
        if (op["track"], op["path"]) in seen:
            blocked.append({"op": op, "reason": "duplicate change to the same setting in one changeset"})
            continue
        if (err := check_op_value(op["path"], op["to"])):
            blocked.append({"op": op, "reason": err})
            continue
        if author == "ai" and is_locked(project, op["track"], op["path"]):
            blocked.append({"op": op, "reason": f"{track['name']} {group_of(op['path'])} is locked by the user"})
            continue
        if author == "ai" and was_rejected(project, op):
            if mode == "auto":
                blocked.append({"op": op, "reason": "the user rejected a similar change before"})
                continue
            warnings.append(f"{track['name']} {op['path']}: the user rejected a similar change before")
        seen.add((op["track"], op["path"]))
        ok.append(op)
    return ok, blocked, warnings


# ---------- command history ----------

def apply_ops(project: dict, ops: list[dict], reverse: bool = False) -> None:
    for op in (reversed(ops) if reverse else ops):
        track = track_by_id(project, op["track"])
        set_value(track, op["path"], op["from"] if reverse else op["to"])


def with_ops(project: dict, ops: list[dict]) -> dict:
    """A copy of the project with ops applied (for previews and verification)."""
    p = copy.deepcopy(project)
    apply_ops(p, ops)
    return p


def make_changeset(project: dict, author: str, trigger: str, title: str, ops: list[dict],
                   summary: str = "", status: str = "proposed") -> dict:
    for op in ops:
        op.setdefault("id", new_id("op"))
        op.setdefault("reason", "")
        op.setdefault("evidence", "")
    cs = {"id": new_id("cs"), "author": author, "trigger": trigger, "title": title, "summary": summary,
          "ops": ops, "status": status, "created_at": now(), "blocked": [], "warnings": [],
          "verification": [], "applied_op_ids": [], "trace_id": None}
    project["changesets"][cs["id"]] = cs
    return cs


def refresh_from_values(project: dict, ops: list[dict]) -> None:
    """Re-read 'from' values against the current state (pending changesets may be stale)."""
    for op in ops:
        op["from"] = get_value(track_by_id(project, op["track"]), op["path"])


def accept(project: dict, cs_id: str, accepted_op_ids: list[str]) -> dict:
    cs = project["changesets"][cs_id]
    if cs["status"] != "proposed":
        raise ValueError(f"changeset {cs_id} is {cs['status']}")
    accepted = [op for op in cs["ops"] if op["id"] in set(accepted_op_ids)]
    rejected = [op for op in cs["ops"] if op["id"] not in set(accepted_op_ids)]
    refresh_from_values(project, accepted)
    apply_ops(project, accepted)
    for op in rejected:
        project["memory"]["rejected"].append({
            "track": op["track"], "path": op["path"], "direction": direction(op["path"], op["from"], op["to"]),
            "value": op["to"], "changeset": cs_id, "at": now()})
    cs["applied_op_ids"] = [op["id"] for op in accepted]
    cs["status"] = "accepted" if accepted and not rejected else "partially_accepted" if accepted else "rejected"
    if accepted:
        project["history"].append(cs_id)
        project["redo"] = []
    return cs


def apply_user_edit(project: dict, edits: list[dict], title: str | None = None) -> dict:
    """Manual edits from the mixer: a user changeset applied immediately."""
    ops = []
    for e in edits:
        track = track_by_id(project, e["track"])
        ops.append({"track": e["track"], "path": e["path"], "from": get_value(track, e["path"]),
                    "to": e["to"], "reason": "manual edit"})
    ok, blocked, _ = validate(project, ops, author="user", mode="instruction")
    if blocked:
        raise ValueError("; ".join(b["reason"] for b in blocked))
    # pending AI changes to a setting the user just set by hand are stale: withdraw them
    edited = {(op["track"], op["path"]) for op in ok}
    for pcs in project["changesets"].values():
        if pcs["status"] != "proposed":
            continue
        stale = [op for op in pcs["ops"] if (op["track"], op["path"]) in edited]
        if stale:
            pcs["ops"] = [op for op in pcs["ops"] if op not in stale]
            pcs["blocked"] += [{"op": op, "reason": "withdrawn: you changed this setting by hand"} for op in stale]
            if not pcs["ops"]:
                pcs["status"] = "superseded"
    cs = make_changeset(project, "user", "manual", title or "Manual edit", ok, status="proposed")
    return accept(project, cs["id"], [op["id"] for op in ok])


def undo(project: dict) -> dict | None:
    if not project["history"]:
        return None
    cs_id = project["history"].pop()
    cs = project["changesets"][cs_id]
    ops = [op for op in cs["ops"] if op["id"] in cs["applied_op_ids"]]
    apply_ops(project, ops, reverse=True)
    project["redo"].append(cs_id)
    return cs


def redo(project: dict) -> dict | None:
    if not project["redo"]:
        return None
    cs_id = project["redo"].pop()
    cs = project["changesets"][cs_id]
    ops = [op for op in cs["ops"] if op["id"] in cs["applied_op_ids"]]
    apply_ops(project, ops)
    project["history"].append(cs_id)
    return cs
