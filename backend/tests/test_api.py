"""End-to-end journey through the HTTP API on synthetic stems, rules-only (no LLM)."""
from fastapi.testclient import TestClient

from conftest import synthetic_song, wav_bytes
from daw.api import app

client = TestClient(app)


def upload(pid, stems, run=None):
    files = [("files", (name, wav_bytes(a), "audio/wav")) for name, a in stems.items()]
    r = client.post(f"/api/projects/{pid}/tracks", files=files, params={"run": run} if run else None)
    assert r.status_code == 200, r.text
    return r.json()


def wait_for_progress(run_id):
    """Block until a background run finishes; returns the parsed steps."""
    import json
    with client.stream("GET", f"/api/progress/{run_id}") as r:
        body = r.read().decode()
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: {\"")]


def test_full_journey():
    song = synthetic_song()
    pad = song.pop("synth_pad.wav")
    pid = client.post("/api/projects", json={"name": "journey"}).json()["id"]

    # 1. upload, roles suggested from filenames
    proj = upload(pid, song)["project"]
    assert {t["role"] for t in proj["tracks"]} == {"lead_vocal", "electric_guitar", "bass", "drums"}
    assert client.post(f"/api/projects/{pid}/automix").status_code == 400  # roles not confirmed yet
    for t in proj["tracks"]:
        client.patch(f"/api/projects/{pid}/tracks/{t['id']}", json={"role": t["role"]})

    # 2. analysis
    a = client.get(f"/api/projects/{pid}/analysis").json()
    assert len(a["tracks"]) == 4 and all(t["lufs"] is not None for t in a["tracks"])

    # 3. first proposal, verified; lock a setting first
    vocal = next(t for t in proj["tracks"] if t["role"] == "lead_vocal")
    client.post(f"/api/projects/{pid}/locks", json={"track": vocal["id"], "group": "reverb_send", "locked": True})
    client.put(f"/api/projects/{pid}/intent", json={"intent": "indie, vocal forward"})
    r = client.post(f"/api/projects/{pid}/automix").json()
    cs = next(c for c in r["project"]["pending"] if c["id"] == r["changeset"])
    assert cs["ops"], "baseline proposed nothing"
    assert not any(op["track"] == vocal["id"] and op["path"] == "reverb_send" for op in cs["ops"])
    assert any(b["reason"].endswith("locked") for b in cs["blocked"])
    misses = [v for v in cs["verification"] if v["hit"] is False]
    assert not misses, misses
    prev = client.get(f"/api/projects/{pid}/preview", params={"changeset": cs["id"]}).json()
    assert client.get(prev["url"]).status_code == 200

    # accept all but one, then undo / redo
    keep = [op["id"] for op in cs["ops"][1:]]
    rejected_op = cs["ops"][0]
    proj = client.post(f"/api/projects/{pid}/changesets/{cs['id']}/review", json={"accept": keep}).json()["project"]
    assert len(proj["rejected"]) == 1
    assert client.post(f"/api/projects/{pid}/undo").json()["undone"]
    assert client.post(f"/api/projects/{pid}/redo").json()["redone"]

    # 4. instruction (fallback parser): out of scope, ambiguous, then a symptom
    out = client.post(f"/api/projects/{pid}/chat", json={"message": "write me a chorus melody"}).json()
    assert out["changeset_id"] is None and "not writing" in out["reply"]
    out = client.post(f"/api/projects/{pid}/chat", json={"message": "it sounds weird"}).json()
    assert out["question"]
    out = client.post(f"/api/projects/{pid}/chat", json={"message": "the vocal is too sibilant"}).json()
    assert out["trace_id"]

    # 5. continuous: add a pad → proposal only touches the pad and tracks it clashes with
    r = upload(pid, {"synth_pad.wav": pad}, run="run_pad_import")
    assert r["analyzing"] and r["changeset"] is None  # returns before analysis: the pad is playable now
    steps = wait_for_progress("run_pad_import")
    assert any(s["text"].startswith("Analyzing synth_pad") for s in steps)
    cs_id = steps[-1].get("changeset")
    assert steps[-1]["text"] == "Analysis ready" and cs_id
    new_cs = next(c for c in client.get(f"/api/projects/{pid}").json()["pending"] if c["id"] == cs_id)
    pad_id = r["added"][0]
    clash_targets = {op["track"] for op in new_cs["ops"] if op["path"].startswith("eq.")}
    other_ops = [op for op in new_cs["ops"] if op["track"] != pad_id and op["track"] not in clash_targets]
    assert not other_ops, other_ops
    assert not any(op["track"] == rejected_op["track"] and op["path"] == rejected_op["path"] for op in new_cs["ops"])

    # 6. export meets loudness and true-peak targets
    rep = client.post(f"/api/projects/{pid}/export").json()["report"]
    assert rep["lufs_ok"] and rep["true_peak_ok"], rep

    # observability
    traces = client.get(f"/api/projects/{pid}/traces").json()
    assert {t["mode"] for t in traces} >= {"planning", "instruction"}


def test_delete_project():
    from daw import config, state
    from daw.audio import io

    keep = client.post("/api/projects", json={"name": "keep"}).json()["id"]
    pid = client.post("/api/projects", json={"name": "doomed"}).json()["id"]
    song = synthetic_song(seconds=2.0)
    upload(pid, {"bass.wav": song["bass.wav"], "drums.wav": song["drums.wav"]})
    client.get(f"/api/projects/{pid}/analysis")
    assert any(k.startswith(f"{pid}/") for k in io._assets.items)

    r = client.delete(f"/api/projects/{pid}")
    assert r.status_code == 200 and r.json() == {"deleted": pid}
    assert not (config.PROJECTS_DIR / pid).exists()
    assert not any(k.startswith(f"{pid}/") for k in io._assets.items)
    assert pid not in state._locks
    ids = [p["id"] for p in client.get("/api/projects").json()]
    assert pid not in ids and keep in ids
    assert client.get(f"/api/projects/{pid}").status_code == 404
    assert client.delete(f"/api/projects/{pid}").status_code == 404

    # ids that are not ours never reach the filesystem
    for bad in ["..", "p_..", "p_1234567", "P_DEADBEEF", "p_deadbeef"]:
        assert client.delete(f"/api/projects/{bad}").status_code in (404, 405), bad
    assert config.PROJECTS_DIR.exists() and (config.PROJECTS_DIR / keep / "state.json").exists()


def test_progress_stream():
    pid = client.post("/api/projects", json={"name": "progress"}).json()["id"]
    song = synthetic_song(seconds=2.0)
    proj = upload(pid, {k: song[k] for k in ("lead_vocal.wav", "bass.wav", "drums.wav")})["project"]
    for t in proj["tracks"]:
        client.patch(f"/api/projects/{pid}/tracks/{t['id']}", json={"role": t["role"]})

    def stream(run_id):
        with client.stream("GET", f"/api/progress/{run_id}") as r:
            assert r.headers["content-type"].startswith("text/event-stream")
            return r.read().decode()

    r = client.post(f"/api/projects/{pid}/automix", params={"run": "run_automix_1"})
    assert r.status_code == 200
    body = stream("run_automix_1")  # the run is over, so the stream replays every step and ends
    assert "Measuring 3 tracks" in body and "Rendering" in body and body.rstrip().endswith("data: {}")

    r = client.post(f"/api/projects/{pid}/chat", params={"run": "run_chat_1"}, json={"message": "the vocal sounds harsh"}).json()
    assert "Reading your message" in stream("run_chat_1")
    reply = r["project"]["chat"][-1]
    assert reply["role"] == "assistant" and any("Reading your message" in s["text"] for s in reply["steps"])

    assert client.get("/api/progress/bad id!").status_code in (400, 404)
    # without a run id nothing is recorded and nothing breaks
    assert client.post(f"/api/projects/{pid}/chat", json={"message": "the bass is muddy"}).status_code == 200


def test_import_returns_before_analysis_and_overlaps_safely():
    pid = client.post("/api/projects", json={"name": "overlap"}).json()["id"]
    song = synthetic_song(seconds=3.0)
    r = upload(pid, {k: song[k] for k in ("lead_vocal.wav", "bass.wav", "drums.wav", "electric_guitar.wav")}, run="run_overlap")
    assert r["analyzing"] and len(r["project"]["tracks"]) == 4
    tid = r["project"]["tracks"][0]["id"]
    assert client.get(f"/api/projects/{pid}/tracks/{tid}/stem").status_code == 200  # playable straight away
    a = client.get(f"/api/projects/{pid}/analysis").json()  # races the background job on the same tracks
    steps = wait_for_progress("run_overlap")
    assert steps[-1]["text"] == "Analysis ready" and steps[-1]["total"] == 4
    assert client.get(f"/api/projects/{pid}/analysis").json()["tracks"] == a["tracks"]
    from daw import config
    cache = config.PROJECTS_DIR / pid / "cache"
    assert not list(cache.glob("*.tmp")) and len(list(cache.glob("*.json"))) == len(list(cache.glob("*.npz"))) >= 4
