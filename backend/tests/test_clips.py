"""Clips (audio events on a track's timeline), clip edits with undo, and recording."""
import copy
import json

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from conftest import SR, stereo, tone, wav_bytes
from daw import config, engine, state
from daw.api import app
from daw.audio import io

client = TestClient(app)


def new_project(name="clips"):
    return client.post("/api/projects", json={"name": name}).json()["id"]


def upload(pid, stems):
    files = [("files", (name, wav_bytes(a), "audio/wav")) for name, a in stems.items()]
    r = client.post(f"/api/projects/{pid}/tracks", files=files)
    assert r.status_code == 200, r.text
    return r.json()["project"]


def edit_clips(pid, tid, clips, expect=200):
    r = client.post(f"/api/projects/{pid}/edit", json={"edits": [{"track": tid, "path": "clips", "to": clips}]})
    assert r.status_code == expect, r.text
    return r.json()


def raw(pid, tid):
    p = state.load(pid)
    return engine.MixContext(p).raw(state.track_by_id(p, tid))


def ramp_audio(n, seed=0):
    rng = np.random.default_rng(seed)
    return stereo((rng.standard_normal(n) * 0.2).astype(np.float32))


def record(pid, takes, start_s, cycle=None, run=None):
    files = [("files", (f"take{i}.wav", wav_bytes(a), "audio/wav")) for i, (a, _) in enumerate(takes)]
    data = {"targets": [t for _, t in takes], "start_s": str(start_s)}
    if cycle:
        data["cycle_start_s"], data["cycle_end_s"] = str(cycle[0]), str(cycle[1])
    r = client.post(f"/api/projects/{pid}/record", files=files, data=data, params={"run": run} if run else None)
    return r


# ---------- compose ----------

def test_compose_topmost_clip_plays_and_cuts_are_faded(tmp_path):
    a, b = ramp_audio(SR, 1), ramp_audio(SR, 2)
    ha, _ = io.store_asset(tmp_path, "a.wav", wav_bytes(a))
    hb, _ = io.store_asset(tmp_path, "b.wav", wav_bytes(b))
    under = state.make_clip(ha, SR)
    top = state.make_clip(hb, SR, start=SR // 4, offset=SR // 4, length=SR // 2)
    out = io.compose(tmp_path, [under, top])
    f = io.FADE
    q, h = SR // 4, SR // 2
    # outside the top clip: the clip underneath, untouched except right at the cut
    np.testing.assert_array_equal(out[:q - f], a[:q - f])
    np.testing.assert_array_equal(out[q + h + f:], a[q + h + f:])
    # inside: the top clip (its middle exactly; both ends faded because they cut into the file)
    np.testing.assert_array_equal(out[q + f:q + h - f], b[q + f:q + h - f])
    assert np.all(np.abs(out[q - f:q]) <= np.abs(a[q - f:q]) + 1e-7)
    assert abs(out[q - 1, 0]) < abs(a[q - 1, 0]) or a[q - 1, 0] == 0
    # muted top clip is transparent
    top["mute"] = True
    np.testing.assert_array_equal(io.compose(tmp_path, [under, top]), a)
    # nothing on top: a file's own start and end are not faded
    np.testing.assert_array_equal(io.compose(tmp_path, [under]), a)


def test_compose_envelope_and_gaps(tmp_path):
    a = stereo(np.full(SR, 0.5, np.float32))
    h, _ = io.store_asset(tmp_path, "a.wav", wav_bytes(a))
    c = state.make_clip(h, SR, start=SR)  # starts at 1 s: silence before it
    c["env"] = [[0, -6.0206], [SR, -6.0206]]
    out = io.compose(tmp_path, [c])
    assert out.shape == (2 * SR, 2)
    assert np.all(out[:SR] == 0)
    np.testing.assert_allclose(out[SR + 10:2 * SR - 10], 0.25, atol=1e-4)


def test_split_then_glue_is_bit_exact(tmp_path):
    a = ramp_audio(SR, 3)
    h, _ = io.store_asset(tmp_path, "a.wav", wav_bytes(a))
    whole = state.make_clip(h, SR)
    left = dict(whole, id="c_l", length=12345)
    right = dict(whole, id="c_r", start=12345, offset=12345, length=SR - 12345)
    np.testing.assert_array_equal(io.compose(tmp_path, [left, right]), a)  # the split point doesn't click or dip
    np.testing.assert_array_equal(io.compose(tmp_path, [right, left]), a)  # in either stacking order


# ---------- migration and caches ----------

def test_old_project_migrates_and_keeps_its_cache_key():
    pid = new_project("legacy")
    proj = upload(pid, {"bass.wav": stereo(tone(55, SR))})
    tid = proj["tracks"][0]["id"]
    p = state.load(pid)
    t = state.track_by_id(p, tid)
    asset = t["clips"][0]["asset"]
    key_before = engine.chain_key(t)
    # rewrite it the way older versions stored tracks
    old = state.load(pid)
    ot = state.track_by_id(old, tid)
    ot["asset_hash"] = ot.pop("clips")[0]["asset"]
    path = state.project_dir(pid) / "state.json"
    path.write_text(json.dumps(old))
    p2 = state.load(pid)
    t2 = state.track_by_id(p2, tid)
    assert t2["clips"][0]["asset"] == asset and "asset_hash" not in t2
    assert state.source_key(t2) == asset and engine.chain_key(t2) == key_before
    assert state.load(pid)["tracks"][0]["clips"][0]["id"] == t2["clips"][0]["id"]  # stable across loads


# ---------- clip edits through the API ----------

def test_clip_edits_are_undoable_and_move_across_tracks():
    pid = new_project("edits")
    proj = upload(pid, {"bass.wav": ramp_audio(SR, 4), "drums.wav": ramp_audio(SR, 5)})
    bass, drums = proj["tracks"]
    original = copy.deepcopy(bass["clips"])

    # split at 0.5 s: two clips, same sound
    c = bass["clips"][0]
    half = SR // 2
    split = [dict(c, length=half), dict(c, id="c_split", start=half, offset=half, length=SR - half)]
    before = raw(pid, bass["id"]).copy()
    proj = edit_clips(pid, bass["id"], split)
    np.testing.assert_array_equal(raw(pid, bass["id"]), before)
    assert proj["history"][-1] and "Clips" in proj["applied"][-1]["title"]

    # move the second half onto the drums track at 2 s: one step, two tracks
    moved = dict(split[1], start=2 * SR)
    r = client.post(f"/api/projects/{pid}/edit", json={"edits": [
        {"track": bass["id"], "path": "clips", "to": split[:1]},
        {"track": drums["id"], "path": "clips", "to": drums["clips"] + [moved]}]})
    assert r.status_code == 200, r.text
    p = r.json()
    t_b = next(t for t in p["tracks"] if t["id"] == bass["id"])
    t_d = next(t for t in p["tracks"] if t["id"] == drums["id"])
    assert len(t_b["clips"]) == 1 and t_b["duration_s"] == 0.5
    assert len(t_d["clips"]) == 2 and t_d["duration_s"] == 2.5
    assert t_b["stem_key"] != bass["stem_key"]

    client.post(f"/api/projects/{pid}/undo")  # undo the move: both tracks back at once
    p = client.get(f"/api/projects/{pid}").json()
    assert len(next(t for t in p["tracks"] if t["id"] == drums["id"])["clips"]) == 1
    assert len(next(t for t in p["tracks"] if t["id"] == bass["id"])["clips"]) == 2
    client.post(f"/api/projects/{pid}/undo")  # undo the split
    p = client.get(f"/api/projects/{pid}").json()
    assert next(t for t in p["tracks"] if t["id"] == bass["id"])["clips"] == original
    client.post(f"/api/projects/{pid}/redo")
    p = client.get(f"/api/projects/{pid}").json()
    assert len(next(t for t in p["tracks"] if t["id"] == bass["id"])["clips"]) == 2


def test_bad_clips_are_rejected():
    pid = new_project("bad")
    proj = upload(pid, {"bass.wav": ramp_audio(SR, 6)})
    t = proj["tracks"][0]
    c = t["clips"][0]
    edit_clips(pid, t["id"], [dict(c, length=SR + 1)], expect=400)          # past the end of the file
    edit_clips(pid, t["id"], [dict(c, start=-5)], expect=400)               # before 0:00
    edit_clips(pid, t["id"], [dict(c, asset="0123456789abcdef")], expect=400)  # not in this project
    edit_clips(pid, t["id"], [c, dict(c)], expect=400)                      # duplicate id
    edit_clips(pid, t["id"], [dict(c, env=[[0, 40.0]])], expect=400)        # envelope too loud


def test_assistant_cannot_edit_clips_or_tracks():
    p = state.new_project("ai")
    t = state.new_track("bass", "bass.wav", "0123456789abcdef", SR, "bass", "user", True)
    p["tracks"].append(t)
    ops = [{"track": t["id"], "path": "clips", "from": t["clips"], "to": []},
           {"track": t["id"], "path": "track", "from": None, "to": None}]
    ok, blocked, _ = state.validate(p, ops, author="ai", mode="auto")
    assert not ok and len(blocked) == 2


def test_delete_track_can_be_undone():
    pid = new_project("delete")
    proj = upload(pid, {"bass.wav": ramp_audio(SR, 7), "drums.wav": ramp_audio(SR, 8)})
    bass = proj["tracks"][0]
    p = client.delete(f"/api/projects/{pid}/tracks/{bass['id']}").json()
    assert [t["id"] for t in p["tracks"]] == [proj["tracks"][1]["id"]]
    client.post(f"/api/projects/{pid}/undo")
    p = client.get(f"/api/projects/{pid}").json()
    assert [t["id"] for t in p["tracks"]] == [t["id"] for t in proj["tracks"]]  # back in its place


def test_empty_track_still_analyzes():
    pid = new_project("empty")
    proj = upload(pid, {"bass.wav": ramp_audio(SR, 9), "drums.wav": ramp_audio(SR, 10)})
    edit_clips(pid, proj["tracks"][0]["id"], [])
    a = client.get(f"/api/projects/{pid}/analysis")
    assert a.status_code == 200, a.text
    s = client.get(f"/api/projects/{pid}/tracks/{proj['tracks'][0]['id']}/stem")
    assert s.status_code == 200, s.text


# ---------- recording ----------

def test_record_new_track_and_on_top_of_existing_in_one_undo():
    from test_api import wait_for_progress
    pid = new_project("record")
    proj = upload(pid, {"bass.wav": ramp_audio(2 * SR, 11)})
    bass = proj["tracks"][0]
    before = raw(pid, bass["id"]).copy()
    take_a, take_b = ramp_audio(SR, 12), ramp_audio(SR // 2, 13)
    r = record(pid, [(take_a, bass["id"]), (take_b, "new:Lead vocal")], start_s=0.5, run="r_rec1")
    assert r.status_code == 200, r.text
    steps = wait_for_progress("r_rec1")
    assert any("Analysis ready" in s["text"] for s in steps)
    p = client.get(f"/api/projects/{pid}").json()
    assert len(p["tracks"]) == 2
    t_b = next(t for t in p["tracks"] if t["id"] == bass["id"])
    assert len(t_b["clips"]) == 2 and t_b["clips"][0] == bass["clips"][0]  # the original is untouched
    top = t_b["clips"][-1]
    assert top["start"] == SR // 2 and top["length"] == SR and top["lane"] == 1
    new = next(t for t in p["tracks"] if t["id"] != bass["id"])
    assert new["name"] == "Lead vocal" and new["role"] == "lead_vocal" and not new["role_confirmed"]
    assert new["clips"][0]["start"] == SR // 2 and new["duration_s"] == 1.0
    out = raw(pid, bass["id"])
    np.testing.assert_array_equal(out[SR // 2 + 100:3 * SR // 2 - 100], take_a[100:SR - 100])
    np.testing.assert_array_equal(out[:SR // 2 - io.FADE], before[:SR // 2 - io.FADE])

    client.post(f"/api/projects/{pid}/undo")  # one step removes the whole recording
    p = client.get(f"/api/projects/{pid}").json()
    assert len(p["tracks"]) == 1 and p["tracks"][0]["clips"] == bass["clips"]
    np.testing.assert_array_equal(raw(pid, bass["id"]), before)
    client.post(f"/api/projects/{pid}/redo")
    assert len(client.get(f"/api/projects/{pid}").json()["tracks"]) == 2


def test_record_count_in_is_trimmed():
    pid = new_project("countin")
    take = ramp_audio(SR, 14)
    r = record(pid, [(take, "new:Guitar")], start_s=-0.25)  # 0.25 s of count-in before 0:00
    assert r.status_code == 200, r.text
    c = r.json()["project"]["tracks"][0]["clips"][0]
    assert c["start"] == 0 and c["offset"] == SR // 4 and c["length"] == SR - SR // 4


def test_cycle_recording_makes_one_clip_per_pass_on_lanes():
    pid = new_project("cycle")
    # 3.5 passes of a 1 s cycle [1 s, 2 s), recording started at the left locator
    take = ramp_audio(int(3.5 * SR), 15)
    r = record(pid, [(take, "new:Vox")], start_s=1.0, cycle=(1.0, 2.0))
    assert r.status_code == 200, r.text
    clips = r.json()["project"]["tracks"][0]["clips"]
    assert len(clips) == 4  # the last half pass is longer than a beat at 120 BPM, so it is kept
    assert [c["lane"] for c in clips] == [0, 1, 2, 3]
    assert all(c["start"] == SR for c in clips)
    assert [c["offset"] for c in clips] == [0, SR, 2 * SR, 3 * SR]
    assert [c["length"] for c in clips] == [SR, SR, SR, SR // 2]
    # the newest pass is on top
    p = state.load(pid)
    out = engine.MixContext(p).raw(p["tracks"][0])
    np.testing.assert_array_equal(out[SR + 100:SR + SR // 2 - 100], take[3 * SR + 100:3 * SR + SR // 2 - 100])
    np.testing.assert_array_equal(out[SR + SR // 2 + 100:2 * SR - 100], take[2 * SR + SR // 2 + 100:3 * SR - 100])


def test_cycle_drops_a_last_pass_shorter_than_a_beat():
    pid = new_project("cycle2")
    take = ramp_audio(int(2.2 * SR), 16)  # 2 passes + 0.2 s (< 0.5 s beat at 120 BPM)
    r = record(pid, [(take, "new:Vox")], start_s=0.0, cycle=(0.0, 1.0))
    assert r.status_code == 200, r.text
    assert len(r.json()["project"]["tracks"][0]["clips"]) == 2


# ---------- tempo ----------

def click_track(bpm, seconds, offset_s=0.0):
    n = int(seconds * SR)
    x = np.zeros(n, np.float32)
    rng = np.random.default_rng(0)
    burst = (rng.standard_normal(400) * np.exp(-np.arange(400) / 60)).astype(np.float32)
    t = offset_s
    while t * SR + 400 < n:
        i = int(round(t * SR))
        x[i:i + 400] += burst
        t += 60.0 / bpm
    return stereo(x * 0.5)


def test_tempo_estimate_on_click_tracks():
    from daw.audio import tempo
    for bpm in (92.0, 120.0, 140.0):
        est = tempo.estimate(click_track(bpm, 20, offset_s=0.1), SR)
        assert abs(est["bpm"] - bpm) < 1.0, (bpm, est)
        beat = 60 / bpm
        d = (est["offset_s"] - 0.1) % beat
        assert min(d, beat - d) < 0.025, (bpm, est)  # one analysis frame is 23 ms


def test_tempo_endpoints():
    pid = new_project("tempo")
    assert client.get(f"/api/projects/{pid}").json()["tempo"] == {"bpm": 120.0, "sig": [4, 4], "offset_s": 0.0}
    upload(pid, {"drums.wav": click_track(100, 15)})
    est = client.post(f"/api/projects/{pid}/tempo/detect").json()
    assert abs(est["bpm"] - 100) < 1
    p = client.put(f"/api/projects/{pid}/tempo", json={"bpm": est["bpm"], "sig": [3, 4], "offset_s": 0.5}).json()
    assert p["tempo"]["sig"] == [3, 4] and p["tempo"]["offset_s"] == 0.5
    assert client.put(f"/api/projects/{pid}/tempo", json={"bpm": 5}).status_code == 400


def test_empty_track_then_record_into_it():
    pid = new_project("empty-rec")
    r = client.post(f"/api/projects/{pid}/tracks/empty", json={"name": "Lead vox"})
    assert r.status_code == 200, r.text
    tid = r.json()["track"]
    t = r.json()["project"]["tracks"][0]
    assert t["clips"] == [] and t["role"] == "lead_vocal" and t["duration_s"] == 0
    assert client.get(f"/api/projects/{pid}/tracks/{tid}/stem").status_code == 200
    r = record(pid, [(ramp_audio(SR, 20), tid)], start_s=1.0)
    assert r.status_code == 200, r.text
    c = r.json()["project"]["tracks"][0]["clips"]
    assert len(c) == 1 and c[0]["start"] == SR and c[0]["lane"] == 0
    client.post(f"/api/projects/{pid}/undo")
    client.post(f"/api/projects/{pid}/undo")  # and the track itself
    assert client.get(f"/api/projects/{pid}").json()["tracks"] == []


def test_asset_peaks():
    pid = new_project("peaks")
    a = stereo(np.concatenate([np.zeros(512, np.float32), np.full(256, 0.5, np.float32), np.full(256, -1.0, np.float32)]))
    proj = upload(pid, {"x.wav": a})
    h = proj["tracks"][0]["clips"][0]["asset"]
    r = client.get(f"/api/projects/{pid}/assets/{h}/peaks")
    assert r.status_code == 200 and r.headers["x-bucket"] == "256"
    pk = np.frombuffer(r.content, dtype=np.int8).reshape(-1, 2)
    assert pk.tolist() == [[0, 0], [0, 0], [64, 64], [-127, -127]]
    assert client.get(f"/api/projects/{pid}/assets/zzzz/peaks").status_code == 404


def test_recording_does_not_start_proposals_until_mixing_has_begun():
    from test_api import wait_for_progress
    pid = new_project("no-noise")
    proj = upload(pid, {"bass.wav": ramp_audio(SR, 30), "drums.wav": ramp_audio(SR, 31)})
    for t in proj["tracks"]:
        client.patch(f"/api/projects/{pid}/tracks/{t['id']}", json={"role": t["role"]})
    edit_clips(pid, proj["tracks"][0]["id"], proj["tracks"][0]["clips"])  # a clip edit is not mixing
    record(pid, [(ramp_audio(SR // 2, 32), "new:Vox")], start_s=0.0, run="r_noise1")
    steps = wait_for_progress("r_noise1")
    assert not steps[-1].get("changeset") and client.get(f"/api/projects/{pid}").json()["pending"] == []
    # once a mix setting has been applied, a new track gets a proposal; a take on an existing one doesn't
    client.post(f"/api/projects/{pid}/edit", json={"edits": [{"track": proj["tracks"][0]["id"], "path": "gain_db", "to": -2.0}]})
    record(pid, [(ramp_audio(SR // 2, 33), proj["tracks"][1]["id"])], start_s=0.0, run="r_noise2")
    assert not wait_for_progress("r_noise2")[-1].get("changeset")
    record(pid, [(ramp_audio(SR // 2, 34), "new:Guitar")], start_s=0.0, run="r_noise3")
    assert wait_for_progress("r_noise3")[-1].get("changeset")
