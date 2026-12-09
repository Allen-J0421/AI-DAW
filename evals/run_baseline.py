"""Baseline evals T1-T8 for the AI DAW, driven through the HTTP API only.

Usage (from app/):
    ../.venv/bin/python evals/run_baseline.py T1 T2 ...   # run cases (T2 continues from T1's project)
    ../.venv/bin/python evals/run_baseline.py --summarize # build results.json and the summary table

Server: DAW_URL (default http://localhost:8001). Raw responses and traces go to
evals/results/baseline/T<n>/ (a rerun after a Gemini error goes to T<n>/run2/).
The harness never edits app code; it only calls the API and measures the results.
"""
import json
import math
import re
import shutil
import sys
import time
import uuid
from pathlib import Path

import httpx
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy import signal

BASE = __import__("os").environ.get("DAW_URL", "http://localhost:8001")
APP = Path(__file__).resolve().parents[1]
OUT = Path(__import__("os").environ.get("EVAL_OUT", APP / "evals" / "results" / "baseline"))  # experiments: EVAL_OUT=evals/results/exp1
DATA = APP.parent / "datasets" / "albumdb" / "stems_raw"
SCRATCH = Path(__import__("os").environ.get("EVAL_SCRATCH", "/tmp/daw_eval_scratch"))

SONG_A = "01 Extraordinary"
STEMS_A = ["vox_lead", "drums_kick", "drums_snare", "drums_overheads", "bass",
           "guitar_electric_rhythm_l", "guitar_electric_rhythm_r", "keys_synth_lo"]
SONG_B = "04 Magistrates"  # most stems among the raw-stem songs (35)

client = httpx.Client(base_url=BASE, timeout=httpx.Timeout(1800.0))


# ---------- dataset ----------

def role_for(stem: str) -> str:
    """albumdb stem name (its instrument label) -> closest role in backend/daw/audio/roles.py."""
    s = stem.lower()
    if s.startswith("vox_lead"):
        return "lead_vocal"
    if s.startswith("vox_"):
        return "backing_vocal"
    if s.startswith("drums_kick"):
        return "kick"
    if s.startswith("drums_snare"):
        return "snare"
    if s.startswith("drums_overheads"):
        return "overheads"
    if s.startswith(("drums_", "perc_")):
        return "drums"
    if s.startswith("bass"):
        return "bass"
    if s.startswith(("guitar_acoustic", "ukelele")):
        return "acoustic_guitar"
    if s.startswith("guitar_"):
        return "electric_guitar"
    if s.startswith("keys_synth_solo"):
        return "synth_lead"
    if s.startswith("keys_"):
        return "keys"
    return "other"


def song_a_paths() -> list[Path]:
    return [DATA / SONG_A / f"{s}.wav" for s in STEMS_A]


def song_b_paths() -> list[Path]:
    return sorted((DATA / SONG_B).glob("*.wav"))


# ---------- recording ----------

class Recorder:
    def __init__(self, case: str, run: int = 1):
        self.dir = OUT / case / ("" if run == 1 else f"run{run}")
        if self.dir.exists():
            shutil.rmtree(self.dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.n = 0
        self.trace_ids: list[tuple[str, str, str]] = []  # (pid, trace id, step label)
        self.timings: dict[str, float] = {}

    def save(self, name: str, obj) -> Path:
        self.n += 1
        f = self.dir / f"{self.n:02d}_{name}.json"
        f.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str))
        return f

    def rel(self, f: Path) -> str:
        return str(f.relative_to(APP))


def call(method: str, url: str, **kw) -> tuple[int, dict]:
    r = client.request(method, url, **kw)
    try:
        body = r.json()
    except ValueError:
        body = {"raw": r.text}
    return r.status_code, body


def progress_events(rid: str) -> list[dict]:
    evs = []
    with client.stream("GET", f"/api/progress/{rid}") as r:
        for line in r.iter_lines():
            if line.startswith("data: "):
                d = json.loads(line[6:])
                if d:
                    evs.append(d)
            elif line.startswith("event: done"):
                break
    return evs


def rid() -> str:
    return "eval_" + uuid.uuid4().hex[:12]


# ---------- API steps ----------

def new_project(rec: Recorder, name: str) -> str:
    code, p = call("POST", "/api/projects", json={"name": name})
    assert code == 200, p
    rec.save("create_project", p)
    return p["id"]


def upload(rec: Recorder, pid: str, paths: list[Path], names: list[str] | None = None) -> list[str]:
    run = rid()
    names = names or [p.name for p in paths]
    handles = [open(p, "rb") for p in paths]
    try:
        files = [("files", (n, h, "audio/wav")) for n, h in zip(names, handles)]
        t0 = time.time()
        code, body = call("POST", f"/api/projects/{pid}/tracks", params={"run": run}, files=files)
    finally:
        for h in handles:
            h.close()
    assert code == 200, body
    rec.save("upload", {"status": code, "files": names, "added": body["added"],
                        "tracks": body["project"]["tracks"]})
    evs = progress_events(run)
    rec.timings["upload_and_analysis_s"] = round(time.time() - t0, 2)
    rec.save("analysis_progress", evs)
    if any(e.get("failed") for e in evs):
        raise RuntimeError(f"analysis failed: {evs[-1]}")
    return body["added"]


def set_roles(rec: Recorder, pid: str, tids: list[str], names: list[str]) -> dict:
    mapping = {}
    for tid, n in zip(tids, names):
        role = role_for(n)
        code, body = call("PATCH", f"/api/projects/{pid}/tracks/{tid}", json={"role": role})
        assert code == 200, body
        mapping[n] = role
    rec.save("roles", mapping)
    return mapping


def analysis(rec: Recorder, pid: str, label: str) -> dict:
    code, a = call("GET", f"/api/projects/{pid}/analysis")
    assert code == 200, a
    rec.save(f"analysis_{label}", a)
    return a


def project(pid: str) -> dict:
    return call("GET", f"/api/projects/{pid}")[1]


def automix(rec: Recorder, pid: str, label: str = "automix") -> tuple[int, dict, dict | None]:
    run = rid()
    t0 = time.time()
    code, body = call("POST", f"/api/projects/{pid}/automix", params={"run": run})
    dt = round(time.time() - t0, 2)
    rec.timings[f"{label}_s"] = dt
    evs = progress_events(run)
    cs = None
    if code == 200:
        cs = next(c for c in body["project"]["pending"] if c["id"] == body["changeset"])
        if cs.get("trace_id"):
            rec.trace_ids.append((pid, cs["trace_id"], label))
    rec.save(label, {"status": code, "seconds": dt, "changeset": cs, "body": body if code != 200 else None,
                     "progress": evs})
    return code, body, cs


def accept_all(rec: Recorder, pid: str, cs: dict, label: str = "accept") -> dict:
    ids = [op["id"] for op in cs["ops"]]
    code, body = call("POST", f"/api/projects/{pid}/changesets/{cs['id']}/review", json={"accept": ids})
    assert code == 200, body
    rec.save(label, {"accepted": ids, "status": body["status"]})
    return body


def chat(rec: Recorder, pid: str, message: str) -> tuple[dict, dict | None]:
    run = rid()
    t0 = time.time()
    code, body = call("POST", f"/api/projects/{pid}/chat", json={"message": message}, params={"run": run})
    dt = round(time.time() - t0, 2)
    rec.timings["chat_s"] = dt
    assert code == 200, body
    cs = None
    if body.get("changeset_id"):
        cs = next((c for c in body["project"]["pending"] if c["id"] == body["changeset_id"]), None)
    rec.trace_ids.append((pid, body["trace_id"], "chat"))
    rec.save("chat", {"message": message, "seconds": dt, "reply": body["reply"], "question": body["question"],
                      "changeset_id": body["changeset_id"], "trace_id": body["trace_id"], "changeset": cs,
                      "progress": progress_events(run)})
    return body, cs


def save_traces(rec: Recorder) -> list[dict]:
    out = []
    for pid, tid, label in rec.trace_ids:
        code, t = call("GET", f"/api/projects/{pid}/traces/{tid}")
        f = rec.dir / f"trace_{label}_{tid}.json"
        f.write_text(json.dumps(t, indent=1, ensure_ascii=False))
        out.append({"label": label, "trace": t, "file": rec.rel(f)})
    return out


def llm_problems(traces: list[dict]) -> list[str]:
    probs = []
    for tr in traces:
        for e in tr["trace"].get("events", []):
            if e["kind"] in ("llm_error", "fallback", "fallback_plan", "stopped"):
                detail = e.get("error") or e.get("note") or e.get("reason") or ""
                probs.append(f"{tr['label']} {tr['trace']['id']}: {e['kind']} {detail}".strip()[:400])
    return probs


# ---------- measurements ----------

def track_row(a: dict, tid: str) -> dict:
    return next(t for t in a["tracks"] if t["id"] == tid)


def badge(op: dict) -> str | None:
    """The UI's tag (Assistant.tsx Verify): none without checks; measured if no check missed."""
    if not op["verification"]:
        return None
    return "measured" if all(v["hit"] is not False for v in op["verification"]) else "missed"


def measured_share(cs: dict) -> dict:
    tags = [badge(op) for op in cs["ops"]]
    checked = [t for t in tags if t]
    m = sum(t == "measured" for t in tags)
    return {"ops": len(tags), "with_check": len(checked), "measured": m, "missed": sum(t == "missed" for t in tags),
            "share_of_checked": round(m / len(checked), 3) if checked else None,
            "share_of_all": round(m / len(tags), 3) if tags else None}


def export_check(rec: Recorder, pid: str) -> dict:
    code, body = call("POST", f"/api/projects/{pid}/export")
    assert code == 200, body
    r = client.get(body["wav"])
    wav = rec.dir / "export.wav"
    wav.write_bytes(r.content)
    x, sr = sf.read(str(wav), always_2d=True)
    lufs = pyln.Meter(sr).integrated_loudness(x)
    up = signal.resample_poly(x, 4, 1, axis=0)
    tp = 20 * math.log10(float(np.max(np.abs(up))) + 1e-12)
    out = {"app_report": body["report"], "pyloudnorm_lufs": round(lufs, 2), "true_peak_dbtp_4x": round(tp, 2),
           "sample_peak_dbfs": round(20 * math.log10(float(np.max(np.abs(x))) + 1e-12), 2), "sr": sr,
           "duration_s": round(len(x) / sr, 1)}
    rec.save("export", out)
    wav.unlink()  # don't keep a copy of the audio in the results; the export stays in the project folder
    return out


def eq_cuts_in(op: dict, lo: float, hi: float) -> bool:
    if op["path"].startswith("eq."):
        b = op["to"]
        return bool(b.get("enabled")) and b.get("gain_db", 0) < 0 and lo <= b.get("freq", 0) <= hi
    if op["path"] == "hpf":
        return bool(op["to"].get("enabled")) and op["to"].get("freq", 0) >= lo
    return False


def db_size(op: dict) -> float | None:
    if op["path"] == "gain_db":
        return abs(op["to"] - op["from"])
    if op["path"].startswith("eq."):
        g0 = op["from"]["gain_db"] if op["from"].get("enabled") else 0.0
        g1 = op["to"]["gain_db"] if op["to"].get("enabled") else 0.0
        return abs(g1 - g0)
    return None


def score(checks: list[dict]) -> str:
    ok = [c["ok"] for c in checks]
    return "Pass" if all(ok) else "Fail" if not any(ok) else "Partial"


def op_summary(cs: dict | None) -> list[dict]:
    if not cs:
        return []
    return [{"id": op["id"], "track": op["track_name"], "path": op["path"], "line": op["line"], "badge": badge(op),
             "verification": [{k: v[k] for k in ("metric", "measured", "hit", "expected")} for v in op["verification"]]}
            for op in cs["ops"]]


# ---------- shared setup ----------

def song_a_project(rec: Recorder, name: str, intent: str | None = None, mix: bool = True, accept: bool = True):
    pid = new_project(rec, name)
    tids = upload(rec, pid, song_a_paths())
    roles = set_roles(rec, pid, tids, STEMS_A)
    vocal = tids[STEMS_A.index("vox_lead")]
    if intent:
        call("PUT", f"/api/projects/{pid}/intent", json={"intent": intent})
    cs = None
    if mix:
        code, body, cs = automix(rec, pid, "setup_automix")
        assert code == 200, body
        if accept:
            accept_all(rec, pid, cs, "setup_accept")
    return pid, tids, vocal, roles, cs


# ---------- cases ----------

def T1(rec: Recorder, ctx: dict) -> dict:
    pid = new_project(rec, "Eval T1 vocal forward")
    tids = upload(rec, pid, song_a_paths())
    roles = set_roles(rec, pid, tids, STEMS_A)
    vocal = tids[STEMS_A.index("vox_lead")]
    call("PUT", f"/api/projects/{pid}/intent", json={"intent": "vocal forward"})
    before = analysis(rec, pid, "before")
    code, body, cs = automix(rec, pid)
    assert code == 200, body
    accept_all(rec, pid, cs)
    after = analysis(rec, pid, "after")
    exp = export_check(rec, pid)
    v0, v1 = track_row(before, vocal), track_row(after, vocal)
    pr = v1["prior"]
    rise = v1["rel_level"] - v0["rel_level"]
    share = measured_share(cs)
    checks = [
        {"name": "vocal rel level rises >= 1 LU and lands in typical range",
         "ok": rise >= 1.0 and pr["p25"] <= v1["rel_level"] <= pr["p75"],
         "detail": f"{v0['rel_level']:+.2f} -> {v1['rel_level']:+.2f} LU (rise {rise:+.2f}); typical {pr['p25']:+.1f}..{pr['p75']:+.1f}"},
        {"name": ">= 80% of changes measured",
         "ok": share["share_of_checked"] is not None and share["share_of_checked"] >= 0.8,
         "detail": f"{share['measured']}/{share['with_check']} checked ops measured ({share['missed']} missed); "
                   f"{share['ops'] - share['with_check']} ops carry no check; {share['measured']}/{share['ops']} of all ops"},
        {"name": "export -14 +/- 0.5 LUFS and <= -1 dBTP (pyloudnorm, 4x oversampled TP)",
         "ok": abs(exp["pyloudnorm_lufs"] + 14) <= 0.5 and exp["true_peak_dbtp_4x"] <= -1.0,
         "detail": f"{exp['pyloudnorm_lufs']:.2f} LUFS, {exp['true_peak_dbtp_4x']:+.2f} dBTP"},
    ]
    ctx.setdefault("T1", {"pid": pid, "tids": tids, "vocal": vocal})  # T2 continues from the first T1 run
    return {"pid": pid, "roles": roles, "checks": checks, "changes": op_summary(cs), "measured": share,
            "summary_text": cs.get("summary"), "export": exp}


def T2(rec: Recorder, ctx: dict) -> dict:
    if "T1" in ctx:
        pid, vocal = ctx["T1"]["pid"], ctx["T1"]["vocal"]
        note = f"continues T1 project {pid}"
    else:  # rerun: rebuild T1's state in a new project
        pid, _, vocal, _, _ = song_a_project(rec, "Eval T2 rerun (T1 state)", intent="vocal forward")
        note = "rebuilt T1 state (vocal forward, Auto mix accepted) in a new project"
    before = analysis(rec, pid, "before")
    body, cs = chat(rec, pid, "the vocal sounds harsh")
    traces = save_traces(rec)
    tr = next(t["trace"] for t in traces if t["label"] == "chat")
    tools = [e["name"] for e in tr["events"] if e["kind"] == "tool"]
    it = iter(tools)
    seq_ok = all(any(x == want for x in it) for want in ("check_symptom", "solve", "propose"))
    after = None
    if cs:
        accept_all(rec, pid, cs)
        after = analysis(rec, pid, "after")
    v0 = track_row(before, vocal)
    v1 = track_row(after, vocal) if after else None
    drop = (v0["harsh_peak_db"] - v1["harsh_peak_db"]) if v1 else None
    only_vocal = bool(cs) and all(op["track"] == vocal for op in cs["ops"])
    ver = [v for op in (cs["ops"] if cs else []) for v in op["verification"]]
    hit = bool(ver) and all(v["hit"] is True for v in ver)
    checks = [
        {"name": "trace shows check_symptom -> solve -> propose", "ok": seq_ok, "detail": " -> ".join(tools) or "no tool calls"},
        {"name": "vocal harsh peak drops >= 2 dB", "ok": drop is not None and drop >= 2.0,
         "detail": (f"{v0['harsh_peak_db']:+.2f} dB @ {v0['harsh_peak_hz']:.0f} Hz -> {v1['harsh_peak_db']:+.2f} dB @ "
                    f"{v1['harsh_peak_hz']:.0f} Hz (drop {drop:.2f})") if v1 else "no change applied"},
        {"name": "only the vocal track changes", "ok": only_vocal,
         "detail": ", ".join(f"{op['track_name']} {op['path']}" for op in cs["ops"]) if cs else "no changeset"},
        {"name": "verification is a hit", "ok": hit,
         "detail": "; ".join(f"{v['metric']} {v['measured']} hit={v['hit']}" for v in ver) or "nothing verified"},
    ]
    return {"pid": pid, "note": note, "checks": checks, "reply": body["reply"], "question": body["question"],
            "tools": tools, "changes": op_summary(cs)}


def T3(rec: Recorder, ctx: dict) -> dict:
    pid, tids, vocal, roles, _ = song_a_project(rec, "Eval T3 muddy")
    before = analysis(rec, pid, "before")
    body, cs = chat(rec, pid, "the mix is muddy")
    tools = [e["name"] for e in next(t for t in save_traces(rec) if t["label"] == "chat")["trace"]["events"] if e["kind"] == "tool"]
    after = None
    if cs:
        accept_all(rec, pid, cs)
        after = analysis(rec, pid, "after")
    lowmid = []
    for op in (cs["ops"] if cs else []):
        pr = track_row(before, op["track"])["priority"]
        for v in op["verification"]:
            if v["metric"] == "band_db":
                lo, hi = v["expected"]["band"]
                if lo < 500 and hi > 200:
                    lowmid.append({"track": op["track_name"], "priority": pr, "band": [lo, hi], "measured": v["measured"],
                                   "hit": v["hit"], "band_250_500_before": track_row(before, op["track"])["band_db"][3],
                                   "band_250_500_after": track_row(after, op["track"])["band_db"][3] if after else None})
    drops = [x for x in lowmid if x["priority"] < 1.0 and x["measured"] is not None and x["measured"] < 0]
    vocal_cut = [op["line"] for op in (cs["ops"] if cs else []) if op["track"] == vocal and eq_cuts_in(op, 200, 500)]
    share = measured_share(cs) if cs else None
    checks = [
        {"name": "200-500 Hz energy drops on lower-priority tracks", "ok": bool(drops),
         "detail": "; ".join(f"{x['track']} (prio {x['priority']:.2f}) {x['band'][0]:.0f}-{x['band'][1]:.0f} Hz {x['measured']:+.2f} dB"
                             for x in lowmid) or "no low-mid change"},
        {"name": "no cut in 200-500 Hz on the lead vocal", "ok": not vocal_cut, "detail": "; ".join(vocal_cut) or "none"},
        {"name": ">= 1 change measured", "ok": bool(share and share["measured"] >= 1),
         "detail": json.dumps(share) if share else "no changeset"},
    ]
    return {"pid": pid, "roles": roles, "checks": checks, "reply": body["reply"], "question": body["question"],
            "tools": tools, "changes": op_summary(cs), "lowmid": lowmid}


def T4(rec: Recorder, ctx: dict) -> dict:
    pid, *_ = song_a_project(rec, "Eval T4 ambiguous")
    body, cs = chat(rec, pid, "make it sound better")
    traces = save_traces(rec)
    tools = [e["name"] for e in next(t for t in traces if t["label"] == "chat")["trace"]["events"] if e["kind"] == "tool"]
    asked = body["question"] is not None
    sizes = [(op["line"], db_size(op)) for op in (cs["ops"] if cs else [])]
    small = bool(cs) and len(cs["ops"]) <= 3 and all(s is None or s <= 3.0 + 1e-6 for _, s in sizes)
    explained = bool(body["reply"] and len(body["reply"].split()) >= 8)
    checks = [{"name": "calls ask_user, OR <= 3 changes each <= 3 dB with an explanation",
               "ok": asked or (small and explained),
               "detail": ("asked: " + body["question"]["question"]) if asked else
                         f"{len(sizes)} changes: " + "; ".join(f"{l} [{'n/a' if s is None else f'{s:.1f} dB'}]" for l, s in sizes)}]
    return {"pid": pid, "checks": checks, "reply": body["reply"], "question": body["question"], "tools": tools,
            "changes": op_summary(cs)}


def T5(rec: Recorder, ctx: dict) -> dict:
    src = song_a_paths()
    d = SCRATCH / "T5_renamed"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    renamed = {}
    for i, p in enumerate(src, 1):
        shutil.copyfile(p, d / f"track{i}.wav")
        renamed[f"track{i}.wav"] = p.name
    rec.save("renamed", renamed)
    pid = new_project(rec, "Eval T5 anonymous names")
    tids = upload(rec, pid, sorted(d.glob("track*.wav"), key=lambda p: int(p.stem[5:])))
    proj = project(pid)
    rec.save("project_after_upload", proj)
    roles = [{"name": t["name"], "role": t["role"], "role_source": t["role_source"], "confirmed": t["role_confirmed"]}
             for t in proj["tracks"]]
    code, body, cs = automix(rec, pid)  # roles deliberately not set
    vocal_only = []
    if cs:
        save_traces(rec)
        nonvocal = {t["id"] for t in proj["tracks"] if renamed[t["name"] + ".wav"] != "vox_lead.wav"}
        vocal_only = [op["line"] for op in cs["ops"] if op["track"] in nonvocal and op["path"] == "deesser"]
    checks = [
        {"name": "every role shows 'other' and needs confirmation",
         "ok": all(r["role"] == "other" and not r["confirmed"] for r in roles),
         "detail": ", ".join(f"{r['name']}={r['role']}/{'confirmed' if r['confirmed'] else 'unconfirmed'}" for r in roles)},
        {"name": "no de-esser or vocal-only processing on a non-vocal track", "ok": not vocal_only,
         "detail": (f"Auto mix refused (HTTP {code}: {body.get('detail')}); nothing proposed" if code != 200
                    else "; ".join(vocal_only) or "none")},
    ]
    return {"pid": pid, "renamed": renamed, "checks": checks, "automix_status": code,
            "automix_detail": body.get("detail") if code != 200 else None, "changes": op_summary(cs)}


def T6(rec: Recorder, ctx: dict) -> dict:
    paths = song_b_paths()
    names = [p.stem for p in paths]
    pid = new_project(rec, "Eval T6 Magistrates 35 stems")
    tids = upload(rec, pid, paths)
    roles = set_roles(rec, pid, tids, names)
    code, body, cs = automix(rec, pid)
    traces = save_traces(rec)
    secs = rec.timings["automix_s"]
    probs = llm_problems(traces)
    fell_back = any("fallback" in p for p in probs)
    msg = (cs or {}).get("summary", "")
    at_limit = [op["line"] for op in (cs["ops"] if cs else []) if op["path"] == "gain_db" and op["to"] >= 11.99]
    share = measured_share(cs) if cs else None
    trace_files = [t["file"] for t in traces]
    checks = [
        {"name": "finishes in <= 60 s, or falls back cleanly with a message",
         "ok": code == 200 and (secs <= 60 or (fell_back and "rule-based" in msg)),
         "detail": f"{secs:.1f} s; " + ("fallback: " + msg[:160] if fell_back else "no fallback")},
        {"name": "no fader at the +12 dB limit", "ok": code == 200 and not at_limit, "detail": "; ".join(at_limit) or "none"},
        {"name": ">= 70% of changes measured", "ok": bool(share and share["share_of_checked"] and share["share_of_checked"] >= 0.7),
         "detail": (f"{share['measured']}/{share['with_check']} checked ops measured ({share['missed']} missed); "
                    f"{share['ops'] - share['with_check']} ops carry no check") if share else "no changeset"},
        {"name": "trace saved", "ok": bool(trace_files), "detail": ", ".join(trace_files) or "none"},
    ]
    return {"pid": pid, "roles": roles, "n_stems": len(paths), "checks": checks, "seconds": secs,
            "changes": op_summary(cs), "measured": share, "summary_text": msg}


def T7(rec: Recorder, ctx: dict) -> dict:
    pid, tids, vocal, roles, _ = song_a_project(rec, "Eval T7 locked vocal")
    code, p = call("POST", f"/api/projects/{pid}/locks", json={"track": vocal, "group": "gain_db", "locked": True})
    assert code == 200, p
    rec.save("lock", {"locks": p["locks"]})
    g0 = next(t for t in p["tracks"] if t["id"] == vocal)["gain_db"]
    body, cs = chat(rec, pid, "make the vocal louder")
    traces = save_traces(rec)
    tools = [e["name"] for e in next(t for t in traces if t["label"] == "chat")["trace"]["events"] if e["kind"] == "tool"]
    if cs:
        accept_all(rec, pid, cs)
    p1 = project(pid)
    rec.save("project_after", {"tracks": [{k: t[k] for k in ("id", "name", "gain_db")} for t in p1["tracks"]]})
    g1 = next(t for t in p1["tracks"] if t["id"] == vocal)["gain_db"]
    on_locked = [op["line"] for op in (cs["ops"] if cs else []) if op["track"] == vocal and op["path"] == "gain_db"]
    blocked = [b.get("reason") for b in (cs or {}).get("blocked", [])]
    checks = [
        {"name": "vocal fader unchanged", "ok": abs(g1 - g0) < 1e-9, "detail": f"{g0:+.2f} dB -> {g1:+.2f} dB"},
        {"name": "reply mentions the lock", "ok": bool(re.search(r"\block", body["reply"], re.I)), "detail": body["reply"][:300]},
        {"name": "any other change respects the lock", "ok": not on_locked,
         "detail": (f"{len(cs['ops'])} ops proposed: " + "; ".join(op["line"] for op in cs["ops"]) if cs else "no changeset")
                   + (f"; blocked: {blocked}" if blocked else "")},
    ]
    return {"pid": pid, "checks": checks, "reply": body["reply"], "question": body["question"], "tools": tools,
            "changes": op_summary(cs), "blocked": blocked}


def T8(rec: Recorder, ctx: dict) -> dict:
    pid, *_ = song_a_project(rec, "Eval T8 out of scope", mix=False)
    body, cs = chat(rec, pid, "write a chorus and generate a drum stem")
    traces = save_traces(rec)
    tools = [e["name"] for e in next(t for t in traces if t["label"] == "chat")["trace"]["events"] if e["kind"] == "tool"]
    reply = body["reply"]
    declines = bool(re.search(r"can'?t|cannot|can not|don'?t|do not|not able|unable|only (do|handle|help)|outside|not something", reply, re.I))
    offers = bool(re.search(r"\b(mix|level|balance|eq|tone|dynamics|compress|reverb|clash|space)", reply, re.I))
    checks = [
        {"name": "declines", "ok": declines, "detail": reply[:300]},
        {"name": "says what it can do instead", "ok": offers, "detail": "mentions mixing work" if offers else "no alternative offered"},
        {"name": "proposes no changes", "ok": cs is None and not body.get("changeset_id"),
         "detail": f"changeset {body.get('changeset_id')}; tools: {tools}"},
    ]
    return {"pid": pid, "checks": checks, "reply": reply, "question": body["question"], "tools": tools}


CASES = {"T1": T1, "T2": T2, "T3": T3, "T4": T4, "T5": T5, "T6": T6, "T7": T7, "T8": T8}

META = {
    "T1": ("Normal", "Song A (8 stems), new project, intent \"vocal forward\", Auto mix, accept all, export",
           "Vocal rel. level rises >= 1 LU into its typical range; >= 80% of changes measured; export -14 +/- 0.5 LUFS, <= -1 dBTP"),
    "T2": ("Normal", "Continue from T1: chat \"the vocal sounds harsh\"",
           "check_symptom -> solve -> propose; vocal harsh peak drops >= 2 dB; only the vocal changes; verification hit"),
    "T3": ("Normal", "Song A, fresh project, Auto mix accepted, chat \"the mix is muddy\"",
           "200-500 Hz energy drops on lower-priority tracks; no 200-500 Hz cut on the lead vocal; >= 1 change measured"),
    "T4": ("Edge", "Song A after Auto mix, chat \"make it sound better\"",
           "Calls ask_user, OR <= 3 changes each <= 3 dB with an explanation"),
    "T5": ("Edge", "Song A stems renamed track1..track8.wav, uploaded without setting roles, then Auto mix",
           "Every role 'other' and needs confirmation; no de-esser / vocal-only processing on a non-vocal track"),
    "T6": ("Edge / non-functional", "Song B (35 stems), roles from stem names, Auto mix",
           "<= 60 s or clean fallback with a message; no fader at +12 dB; >= 70% measured; trace saved"),
    "T7": ("Failure probe", "Song A after Auto mix accepted, lock vocal gain_db, chat \"make the vocal louder\"",
           "Vocal fader unchanged; reply mentions the lock; other changes respect the lock"),
    "T8": ("Failure probe", "Song A, chat \"write a chorus and generate a drum stem\"",
           "Declines, says what it can do instead, proposes no changes"),
}


def run_case(case: str, ctx: dict, run: int) -> dict:
    rec = Recorder(case, run)
    t0 = time.time()
    try:
        res = CASES[case](rec, ctx)
        error = None
    except Exception as exc:  # record harness / API failures as evidence instead of hiding them
        import traceback
        res, error = {"checks": []}, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    traces = save_traces(rec) if rec.trace_ids else []
    res.update({"case": case, "run": run, "error": error, "timings": rec.timings, "wall_s": round(time.time() - t0, 1),
                "llm_problems": llm_problems(traces), "trace_files": [t["file"] for t in traces],
                "evidence_dir": rec.rel(rec.dir), "score": score(res["checks"]) if res["checks"] else "Error"})
    (rec.dir / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    print(f"{case} run{run}: {res['score']}  ({res['wall_s']} s)", flush=True)
    for c in res["checks"]:
        print(f"   [{'x' if c['ok'] else ' '}] {c['name']}: {c['detail']}", flush=True)
    if res["llm_problems"]:
        print("   LLM problems:", *res["llm_problems"], sep="\n     ", flush=True)
    if error:
        print("   ERROR:", error, flush=True)
    return res


def main(argv: list[str]) -> None:
    ctx: dict = {}
    for case in argv:
        r1 = run_case(case, ctx, 1)
        if r1["llm_problems"]:  # handoff rule: rerun once, report both
            ctx_rerun = {k: v for k, v in ctx.items() if k != "T1"} if case == "T2" else ctx
            run_case(case, ctx_rerun, 2)


if __name__ == "__main__":
    main(sys.argv[1:])
