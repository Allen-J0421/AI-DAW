"""HTTP API for the web app. Run from app/backend:
    ../../.venv/bin/uvicorn daw.api:app --reload --port 8000
"""
import asyncio
import copy
import json

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from . import config, engine, events, progress, state
from .agent import llm, loop
from .agent.trace import list_traces, load_trace
from .audio import io, roles
from .describe import op_line, setting, value
from .mix import rules

app = FastAPI(title="AI-native DAW")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


# ---------- helpers ----------

def _load(pid: str) -> dict:
    try:
        return state.load(pid)
    except KeyError:
        raise HTTPException(404, f"project {pid} not found")


def _cs_view(project: dict, cs: dict) -> dict:
    v = copy.deepcopy(cs)
    names = {t["id"]: t["name"] for t in project["tracks"]}
    for op in v["ops"]:
        op["track_name"] = names.get(op["track"], op["track"])
        op["line"] = op_line(op, op["track_name"])
        op["setting"] = setting(op["path"])
        op["from_text"], op["to_text"] = value(op["path"], op["from"]), value(op["path"], op["to"])
        op["verification"] = [x for x in cs["verification"] if x["op_id"] == op["id"]]
    for b in v["blocked"]:
        b["line"] = op_line(b["op"], names.get(b["op"].get("track"), "?")) if "from" in b["op"] else b["op"].get("path", "")
    return v


def view(project: dict) -> dict:
    v = {k: project[k] for k in ("id", "name", "intent", "locks", "history", "redo", "version", "tempo")}
    v["tracks"] = [dict(t, stem_key=engine.chain_key(t)) for t in project["tracks"]]
    v["chat"] = project["memory"]["chat"][-40:]
    v["rejected"] = project["memory"]["rejected"]
    v["pending"] = [_cs_view(project, cs) for cs in project["changesets"].values() if cs["status"] == "proposed"]
    v["applied"] = [{"id": c, "title": project["changesets"][c]["title"], "author": project["changesets"][c]["author"],
                     "ops": len(project["changesets"][c]["applied_op_ids"])} for c in project["history"]]
    return v


def _mutate(pid: str, fn):
    lock = state.project_lock(pid)
    if not lock.acquire(blocking=False):
        progress.step("Waiting for another change to this project to finish")
        lock.acquire()
    try:
        p = _load(pid)
        result = fn(p)
        state.save(p)
        return p, result
    finally:
        lock.release()


# ---------- meta ----------

@app.get("/api/health")
def health():
    return {"ok": True, "llm": llm.available(), "model": config.GEMINI_MODEL if llm.available() else "rules-only",
            "roles": roles.ROLES, "role_labels": roles.ROLE_LABELS, "groups": state.GROUPS,
            "symptoms": rules.SYMPTOMS, "priors": rules.measured_priors()}


@app.get("/api/projects")
def projects():
    return state.list_projects()


class NewProject(BaseModel):
    name: str


@app.post("/api/projects")
def create_project(body: NewProject):
    p = state.new_project(body.name.strip() or "Untitled")
    state.save(p)
    return view(p)


@app.get("/api/projects/{pid}")
def get_project(pid: str):
    return view(_load(pid))


@app.delete("/api/projects/{pid}")
def delete_project(pid: str):
    # Taking the project lock waits for any automix, export or edit in progress to finish.
    with state.project_lock(pid):
        try:
            state.delete_project(pid)
        except KeyError:
            raise HTTPException(404, f"project {pid} not found")
    io.forget_project(pid)
    state.forget_lock(pid)
    return {"deleted": pid}


# ---------- tracks ----------

@app.post("/api/projects/{pid}/tracks")
async def upload_tracks(pid: str, files: list[UploadFile] = File(...), run: str | None = None):
    """Store the audio and create the tracks, then return so they can be played at once.
    Measuring (and, in a project being mixed, proposing settings for the new tracks) continues
    in the background; follow it on /api/progress/<run>."""
    blobs = [(f.filename or "track.wav", await f.read()) for f in files]

    def add(p):
        new_ids = []
        for filename, data in blobs:
            h, n = _store(pid, filename, data)
            t = _new_track(filename.rsplit(".", 1)[0], filename, h, n)
            p["tracks"].append(t)
            new_ids.append(t["id"])
        return {"added": new_ids}

    p, result = await run_in_threadpool(_mutate, pid, add)
    events.analyze_in_background(pid, result["added"], run)
    return {"project": view(p), **result, "analyzing": True, "changeset": None}


def _store(pid: str, filename: str, data: bytes) -> tuple[str, int]:
    try:
        return io.store_asset(state.project_dir(pid), filename, data)
    except Exception as exc:
        raise HTTPException(400, f"could not read {filename}: {exc}")


def _new_track(name: str, filename: str, h: str, n: int) -> dict:
    """A track for new audio, its role guessed from the name (to be confirmed by the user)."""
    sug = roles.suggest_role(filename)
    return state.new_track(name, filename, h, n, sug["role"], "filename" if sug["confident"] else "default", False)


def _take_clips(h: str, n: int, start_s: float, cycle: tuple[float, float] | None, lane0: int,
                min_s: float) -> list[dict]:
    """Clips for one recorded file. `start_s` is the song position of its first sample (negative
    when recording began in a count-in). Linear: one clip. Cycle (L, R): the file runs on through
    each loop, so it becomes one clip per pass, all starting at L, newest on top, each on its own
    lane (Cubase's cycle takes); a last pass shorter than `min_s` is dropped."""
    sr = config.SR
    start = round(start_s * sr)
    if cycle is None:
        offset = max(0, -start)
        return [state.make_clip(h, n, start=max(0, start), offset=offset, lane=lane0)] if offset < n else []
    lo, hi = round(cycle[0] * sr), round(cycle[1] * sr)
    out, file_pos, song_pos, k = [], 0, start, 0
    while file_pos < n:
        end = hi if song_pos < hi else song_pos  # first pass may start before L (pre-roll)
        length = min(end - song_pos, n - file_pos)
        a, off = song_pos, file_pos
        if a < 0:  # count-in: keep only what falls on the timeline
            off, length, a = off - a, length + a, 0
        if length > 0 and (length >= min_s * sr or not out):
            out.append(state.make_clip(h, n, start=a, offset=off, length=length, lane=lane0 + k))
            k += 1
        file_pos += end - song_pos
        song_pos = lo
        if hi - lo <= 0:
            break
    return out


@app.post("/api/projects/{pid}/record")
async def record(pid: str, files: list[UploadFile] = File(...), targets: list[str] = Form(...),
                 start_s: float = Form(...), cycle_start_s: float | None = Form(None),
                 cycle_end_s: float | None = Form(None), run: str | None = None):
    """Recorded takes, one file per armed input. Each target is a track id (the take is laid on
    top of that track's clips; nothing is overwritten) or "new:<name>" (a new track). The whole
    recording is one undoable step. Analysis continues in the background like an import."""
    if len(files) != len(targets):
        raise HTTPException(400, "one target per file")
    cycle = None
    if cycle_start_s is not None and cycle_end_s is not None:
        if cycle_end_s - cycle_start_s < 0.1 or cycle_start_s < 0:
            raise HTTPException(400, "the cycle range is too short")
        cycle = (cycle_start_s, cycle_end_s)
    blobs = [(f.filename or "take.wav", await f.read()) for f in files]

    def rec(p):
        ops, tids = [], []
        bpm = p.get("tempo", {}).get("bpm", 120)
        for (filename, data), target in zip(blobs, targets):
            h, n = _store(pid, filename, data)
            if target.startswith("new:"):
                name = target[4:].strip() or f"Audio {len(p['tracks']) + 1}"
                clips = _take_clips(h, n, start_s, cycle, 0, 60.0 / bpm)
                if not clips:
                    continue
                t = _new_track(name, name + ".wav", h, n)
                t["clips"] = clips
                state.sync_length(t)
                ops.append(state.track_op(p, track=t, index=len(p["tracks"]) + sum(op["path"] == "track" for op in ops)))
                tids.append(t["id"])
            else:
                try:
                    t = state.track_by_id(p, target)
                except KeyError:
                    raise HTTPException(404, f"track {target} not found")
                lane0 = max((c["lane"] for c in t["clips"]), default=-1) + 1
                clips = _take_clips(h, n, start_s, cycle, lane0, 60.0 / bpm)
                if not clips:
                    continue
                ops.append({"track": t["id"], "path": "clips", "from": copy.deepcopy(t["clips"]),
                            "to": t["clips"] + clips})
                tids.append(t["id"])
        if not ops:
            raise HTTPException(400, "nothing was recorded after the start position")
        names = ", ".join(op["to"]["track"]["name"] if op["path"] == "track" else state.track_by_id(p, op["track"])["name"]
                          for op in ops)
        state.apply_user_ops(p, ops, f"Recorded {names}"[:90], trigger="record")
        return {"tracks": tids, "new": [op["track"] for op in ops if op["path"] == "track"]}

    p, result = await run_in_threadpool(_mutate, pid, rec)
    events.analyze_in_background(pid, result["tracks"], run, propose_for=result.pop("new"))
    return {"project": view(p), **result, "analyzing": True}


class NewTrack(BaseModel):
    name: str = ""


@app.post("/api/projects/{pid}/tracks/empty")
def empty_track(pid: str, body: NewTrack):
    """An audio track with no clips yet, to arm and record into (undoable)."""
    def add(p):
        name = body.name.strip() or f"Audio {len(p['tracks']) + 1}"
        sug = roles.suggest_role(name)
        t = state.new_track(name, name + ".wav", "0" * 16, 1, sug["role"], "filename" if sug["confident"] else "default", False)
        t["clips"] = []
        state.sync_length(t)
        state.apply_user_ops(p, [state.track_op(p, track=t)], f"New track {name}")
        return t["id"]
    p, tid = _mutate(pid, add)
    return {"project": view(p), "track": tid}


@app.get("/api/projects/{pid}/assets/{asset}/peaks")
def asset_peaks(pid: str, asset: str):
    """Waveform overview of one recording: int8 pairs (min, max) per 256 samples, mono.
    Clips draw from these, so a take shows its own audio even where another clip covers it."""
    import numpy as np
    from fastapi import Response
    if not state._ASSET_RE.fullmatch(asset) or not io.asset_exists(state.project_dir(pid), asset):
        raise HTTPException(404, "recording not found")
    a = io.load_asset(state.project_dir(pid), asset).mean(axis=1)
    b = 256
    n = -(-len(a) // b)
    pad = np.zeros(n * b, dtype=np.float32)
    pad[:len(a)] = a
    blocks = pad.reshape(n, b)
    out = np.empty((n, 2), dtype=np.int8)
    out[:, 0] = np.clip(np.round(blocks.min(axis=1) * 127), -127, 127)
    out[:, 1] = np.clip(np.round(blocks.max(axis=1) * 127), -127, 127)
    return Response(out.tobytes(), media_type="application/octet-stream",
                    headers={"Cache-Control": "max-age=31536000, immutable", "X-Bucket": str(b)})


@app.post("/api/projects/{pid}/tracks/{tid}/replace")
async def replace_track(pid: str, tid: str, file: UploadFile = File(...)):
    data = await file.read()

    def rep(p):
        h, n = _store(pid, file.filename or "track.wav", data)
        t = state.track_by_id(p, tid)
        if state.plain_asset(t) == h:
            return {"changed": False, "changeset": None}
        state.apply_user_ops(p, [{"track": tid, "path": "clips", "from": copy.deepcopy(t["clips"]),
                                  "to": [state.make_clip(h, n)]}], f"Replaced audio of {t['name']}")
        cs = events.on_tracks_changed(p, [tid])
        return {"changed": True, "changeset": cs["id"] if cs else None}

    p, result = _mutate(pid, rep)
    return {"project": view(p), **result}


class TrackPatch(BaseModel):
    role: str | None = None
    mute: bool | None = None
    name: str | None = None


@app.patch("/api/projects/{pid}/tracks/{tid}")
def patch_track(pid: str, tid: str, body: TrackPatch):
    def patch(p):
        t = state.track_by_id(p, tid)
        if body.role is not None:
            if body.role not in roles.ROLES:
                raise HTTPException(400, f"role must be one of {roles.ROLES}")
            changed = body.role != t["role"]
            t["role"], t["role_source"], t["role_confirmed"] = body.role, "user", True
            # a pending new-track proposal was built for the old role: redo it
            stale = [cs for cs in p["changesets"].values() if changed and cs["status"] == "proposed"
                     and cs["trigger"] == "new_track" and any(op["track"] == tid for op in cs["ops"])]
            for cs in stale:
                cs["status"] = "rejected"
            if stale:
                events.on_tracks_changed(p, [tid])
        if body.mute is not None:
            t["mute"] = body.mute
        if body.name:
            t["name"] = body.name
    p, _ = _mutate(pid, patch)
    return view(p)


@app.delete("/api/projects/{pid}/tracks/{tid}")
def delete_track(pid: str, tid: str):
    def rm(p):
        try:
            name = state.track_by_id(p, tid)["name"]
        except KeyError:
            raise HTTPException(404, "track not found")
        state.apply_user_ops(p, [state.track_op(p, tid=tid)], f"Deleted track {name}")
        for cs in p["changesets"].values():
            if cs["status"] == "proposed" and any(op["track"] == tid for op in cs["ops"]):
                cs["status"] = "rejected"
    p, _ = _mutate(pid, rm)
    return view(p)


# ---------- tempo ----------

class Tempo(BaseModel):
    bpm: float
    sig: list[int] = [4, 4]
    offset_s: float = 0.0


@app.put("/api/projects/{pid}/tempo")
def set_tempo(pid: str, body: Tempo):
    if not (20 <= body.bpm <= 300):
        raise HTTPException(400, "tempo must be 20-300 BPM")
    if len(body.sig) != 2 or not (1 <= body.sig[0] <= 16) or body.sig[1] not in (2, 4, 8, 16):
        raise HTTPException(400, "time signature must look like 4/4, 3/4, 6/8")
    if body.offset_s < 0:
        raise HTTPException(400, "bar 1 can't start before 0:00")
    tempo = {"bpm": round(body.bpm, 3), "sig": body.sig, "offset_s": round(body.offset_s, 4)}
    p, _ = _mutate(pid, lambda p: p.update(tempo=tempo))
    return view(p)


@app.post("/api/projects/{pid}/tempo/detect")
def detect_tempo(pid: str):
    """Estimate the tempo from the rhythm section (drums, bass), or from everything if there is none.
    Returns the estimate; nothing changes until the user applies it."""
    import numpy as np
    from .audio import tempo
    with state.project_lock(pid):
        p = _load(pid)
        if not p["tracks"]:
            raise HTTPException(400, "no audio to detect a tempo from")
        ctx = engine.MixContext(p)
        rhythm = [t for t in p["tracks"] if t["role"] in ("drums", "kick", "snare", "overheads", "bass")] or p["tracks"]
        parts = [ctx.raw(t) for t in rhythm]
    n = max(len(a) for a in parts)
    mix = np.zeros((n, 2), dtype=np.float32)
    for a in parts:
        mix[:len(a)] += a
    return tempo.estimate(mix, config.SR)


# ---------- intent, locks, manual edits ----------

class Intent(BaseModel):
    intent: str


@app.put("/api/projects/{pid}/intent")
def set_intent(pid: str, body: Intent):
    p, _ = _mutate(pid, lambda p: p.update(intent=body.intent.strip()))
    return view(p)


class Lock(BaseModel):
    track: str
    group: str
    locked: bool


@app.post("/api/projects/{pid}/locks")
def set_lock(pid: str, body: Lock):
    if body.group not in state.GROUPS + ["*"]:
        raise HTTPException(400, f"group must be one of {state.GROUPS + ['*']}")

    def lock(p):
        state.track_by_id(p, body.track)
        p["locks"] = [l for l in p["locks"] if not (l["track"] == body.track and l["group"] == body.group)]
        if body.locked:
            p["locks"].append({"track": body.track, "group": body.group})
    p, _ = _mutate(pid, lock)
    return view(p)


class Edit(BaseModel):
    track: str
    path: str
    to: float | dict | list


class Edits(BaseModel):
    edits: list[Edit]


@app.post("/api/projects/{pid}/edit")
def edit(pid: str, body: Edits):
    def do(p):
        for e in body.edits:  # clips may only refer to audio stored in this project
            if e.path == "clips" and isinstance(e.to, list):
                for c in e.to:
                    if not (isinstance(c, dict) and isinstance(c.get("asset"), str)
                            and state._ASSET_RE.fullmatch(c["asset"]) and io.asset_exists(state.project_dir(pid), c["asset"])):
                        raise HTTPException(400, "clip refers to audio that isn't in this project")
        try:
            names = [f"{state.track_by_id(p, e.track)['name']} · {setting(e.path)}" for e in body.edits]
            return state.apply_user_edit(p, [e.model_dump() for e in body.edits], title=", ".join(names)[:90])
        except (ValueError, KeyError) as exc:
            raise HTTPException(400, str(exc))
    p, _ = _mutate(pid, do)
    return view(p)


# ---------- analysis ----------

@app.get("/api/projects/{pid}/analysis")
def analysis(pid: str):
    return engine.measurements(_load(pid))


# ---------- AI ----------

@app.post("/api/projects/{pid}/automix")
def automix(pid: str, run: str | None = None):
    def plan(p):
        if not p["tracks"]:
            raise HTTPException(400, "upload some stems first")
        if any(not t["role_confirmed"] for t in p["tracks"]):
            raise HTTPException(400, "confirm every track's role first")
        for cs in p["changesets"].values():  # one open full-mix proposal at a time
            if cs["status"] == "proposed" and cs["trigger"] == "automix":
                cs["status"] = "rejected"
        return loop.plan_mix(p, "automix")["id"]
    with progress.running(run):
        p, cs_id = _mutate(pid, plan)
    return {"project": view(p), "changeset": cs_id}


class Chat(BaseModel):
    message: str


@app.post("/api/projects/{pid}/chat")
def chat(pid: str, body: Chat, run: str | None = None):
    if not body.message.strip():
        raise HTTPException(400, "empty message")
    with progress.running(run):
        p, result = _mutate(pid, lambda p: loop.instruct(p, body.message.strip()))
    return {"project": view(p), **result}


@app.get("/api/progress/{run_id}")
async def progress_stream(run_id: str, request: Request):
    """Server-sent events: one `data:` line per progress step, then `event: done`. Events are
    numbered, so a browser that reconnects (Last-Event-ID) resumes instead of replaying."""
    if not progress.valid(run_id):
        raise HTTPException(400, "bad run id")
    last = request.headers.get("last-event-id", "")
    start = int(last) if last.isdigit() else 0

    async def events():
        sent, quiet = start, 0  # quiet: 0.1 s ticks since the last step
        while quiet < 9000:  # give up after 15 min without news (a run that never starts or never ends)
            new, done = progress.snapshot(run_id, sent)
            for i, e in enumerate(new, start=sent + 1):
                yield f"id: {i}\ndata: {json.dumps(e)}\n\n"
            sent += len(new)
            if done:
                yield "event: done\ndata: {}\n\n"
                return
            quiet = 0 if new else quiet + 1
            if quiet and quiet % 150 == 0:  # comment line every 15 s keeps proxies from closing the stream
                yield ": keep-alive\n\n"
            await asyncio.sleep(0.1)

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


class Review(BaseModel):
    accept: list[str]


@app.post("/api/projects/{pid}/changesets/{cid}/review")
def review(pid: str, cid: str, body: Review):
    def do(p):
        if cid not in p["changesets"]:
            raise HTTPException(404, "changeset not found")
        try:
            return state.accept(p, cid, body.accept)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
    p, cs = _mutate(pid, do)
    return {"project": view(p), "status": cs["status"]}


@app.post("/api/projects/{pid}/undo")
def undo(pid: str):
    p, cs = _mutate(pid, state.undo)
    return {"project": view(p), "undone": cs["title"] if cs else None}


@app.post("/api/projects/{pid}/redo")
def redo(pid: str):
    p, cs = _mutate(pid, state.redo)
    return {"project": view(p), "redone": cs["title"] if cs else None}


# ---------- audio ----------

@app.get("/api/projects/{pid}/preview")
def preview(pid: str, changeset: str | None = None):
    """Loudness-matched preview: the current mix, or the mix with a pending changeset applied."""
    with state.project_lock(pid):
        p = _load(pid)
        if not p["tracks"]:
            raise HTTPException(400, "no tracks")
        if changeset and changeset not in p["changesets"]:
            raise HTTPException(404, "changeset not found")
        name, report = engine.preview_file(p, changeset)
    return {"url": f"/api/projects/{pid}/files/renders/{name}", "report": report}


@app.get("/api/projects/{pid}/tracks/{tid}/stem")
def stem(pid: str, tid: str):
    with state.project_lock(pid):
        p = _load(pid)
        try:
            t = state.track_by_id(p, tid)
        except KeyError:
            raise HTTPException(404, "track not found")
        info = engine.stem_file(p, t)
    return {"url": f"/api/projects/{pid}/files/stems/{info['name']}", "gain_db": info["gain_db"], "key": info["key"]}


class Audition(BaseModel):
    op_ids: list[str]


@app.post("/api/projects/{pid}/audition")
def audition(pid: str, body: Audition):
    with state.project_lock(pid):
        p = _load(pid)
        out = engine.audition(p, body.op_ids)
    for t in out["tracks"].values():
        if t["stem"]:
            t["stem"] = {"url": f"/api/projects/{pid}/files/stems/{t['stem']['name']}", "gain_db": t["stem"]["gain_db"],
                         "key": t["stem"]["key"]}
    return out


_IR_CACHE: dict[str, bytes] = {}


@app.get("/api/reverb-ir")
def reverb_ir():
    """The mix bus reverb as a 4-channel impulse response for browser playback."""
    import io as _io
    import soundfile as sf
    from fastapi import Response
    from .audio import render
    if "ir" not in _IR_CACHE:
        buf = _io.BytesIO()
        sf.write(buf, render.reverb_ir(config.SR), config.SR, format="WAV", subtype="FLOAT")
        _IR_CACHE["ir"] = buf.getvalue()
    return Response(_IR_CACHE["ir"], media_type="audio/wav", headers={"Cache-Control": "max-age=86400"})


@app.post("/api/projects/{pid}/export")
def export(pid: str):
    with state.project_lock(pid):
        p = _load(pid)
        name, report = engine.export(p)
    return {"wav": f"/api/projects/{pid}/files/exports/{name}",
            "json": f"/api/projects/{pid}/files/exports/{name}.json", "report": report}


@app.get("/api/projects/{pid}/files/{kind}/{name}")
def files(pid: str, kind: str, name: str):
    if kind not in ("renders", "exports", "stems") or "/" in name or ".." in name:
        raise HTTPException(400, "bad path")
    f = state.project_dir(pid) / kind / name
    if not f.exists():
        raise HTTPException(404, "file not found")
    headers = {"Cache-Control": "max-age=31536000, immutable"} if kind == "stems" else None
    return FileResponse(f, filename=name if kind == "exports" else None, headers=headers)


# ---------- observability ----------

@app.get("/api/projects/{pid}/traces")
def traces(pid: str):
    _load(pid)
    return list_traces(pid)


@app.get("/api/projects/{pid}/traces/{trace_id}")
def trace(pid: str, trace_id: str):
    try:
        return JSONResponse(load_trace(pid, trace_id))
    except FileNotFoundError:
        raise HTTPException(404, "trace not found")
