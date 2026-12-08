"""Command history and validator (build plan §12, step 1)."""
from daw import state
from daw.audio.roles import suggest_role


def project_with_track():
    p = state.new_project("t")
    t = state.new_track("vox", "vox.wav", "abc", 44100, "lead_vocal", "filename", True)
    p["tracks"].append(t)
    return p, t["id"]


def test_apply_undo_redo():
    p, tid = project_with_track()
    cs = state.make_changeset(p, "ai", "test", "t", [{"track": tid, "path": "gain_db", "from": 0.0, "to": -3.0}])
    state.accept(p, cs["id"], [cs["ops"][0]["id"]])
    assert state.track_by_id(p, tid)["gain_db"] == -3.0
    state.undo(p)
    assert state.track_by_id(p, tid)["gain_db"] == 0.0
    state.redo(p)
    assert state.track_by_id(p, tid)["gain_db"] == -3.0


def test_validator_blocks_out_of_range_and_locked():
    p, tid = project_with_track()
    p["locks"].append({"track": tid, "group": "reverb_send"})
    ops = [{"track": tid, "path": "gain_db", "from": 0.0, "to": 40.0},
           {"track": tid, "path": "reverb_send", "from": 0.0, "to": 0.2},
           {"track": tid, "path": "eq.0", "from": None,
            "to": {"enabled": True, "type": "peak", "freq": 3000.0, "gain_db": -3.0, "q": 2.0}}]
    ok, blocked, _ = state.validate(p, ops, author="ai", mode="auto")
    assert [o["path"] for o in ok] == ["eq.0"]
    reasons = " ".join(b["reason"] for b in blocked)
    assert "outside allowed range" in reasons and "locked" in reasons


def test_user_can_edit_locked_setting():
    p, tid = project_with_track()
    p["locks"].append({"track": tid, "group": "gain_db"})
    state.apply_user_edit(p, [{"track": tid, "path": "gain_db", "to": -2.0}])
    assert state.track_by_id(p, tid)["gain_db"] == -2.0


def test_rejection_is_remembered():
    p, tid = project_with_track()
    op = {"track": tid, "path": "gain_db", "from": 0.0, "to": -3.0}
    cs = state.make_changeset(p, "ai", "test", "t", [dict(op)])
    state.accept(p, cs["id"], [])  # reject all
    ok, blocked, _ = state.validate(p, [dict(op)], author="ai", mode="auto")
    assert not ok and "rejected" in blocked[0]["reason"]
    ok, blocked, warnings = state.validate(p, [dict(op)], author="ai", mode="instruction")
    assert ok and warnings


def test_role_suggestions():
    assert suggest_role("Lead Vox.wav")["role"] == "lead_vocal"
    assert suggest_role("BV_harmony_2.wav")["role"] == "backing_vocal"
    assert suggest_role("kick_in.wav")["role"] == "kick"
    assert suggest_role("Bass DI.wav")["role"] == "bass"
    assert suggest_role("track07.wav")["role"] == "other"


def test_manual_edit_withdraws_stale_ai_change():
    p, tid = project_with_track()
    cs = state.make_changeset(p, "ai", "automix", "t", [{"track": tid, "path": "gain_db", "from": 0.0, "to": -3.0},
                                                       {"track": tid, "path": "pan", "from": 0.0, "to": 0.2}])
    state.apply_user_edit(p, [{"track": tid, "path": "gain_db", "to": -6.0}], title="vox · Fader")
    assert [op["path"] for op in cs["ops"]] == ["pan"]
    assert "by hand" in cs["blocked"][-1]["reason"]
    assert p["changesets"][p["history"][-1]]["title"] == "vox · Fader"
