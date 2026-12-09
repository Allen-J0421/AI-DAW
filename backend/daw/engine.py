"""Glue between project state and audio: cached analysis of processed tracks, the
project measurement view, proposing changesets (with verification), previews, export.

Processed analysis is cached by (asset, chain) and measured at 0 dB fader; the fader
is then applied as a pure offset, so changing gains never needs a re-render.
"""
import copy
import json
import os
import threading
from collections import OrderedDict

import numpy as np
import soundfile as sf

from . import config, progress, state
from .audio import analysis, masking, render
from .audio.io import load_asset, load_clips
from .mix import rules, solver

_processed: OrderedDict[str, np.ndarray] = OrderedDict()
_PROCESSED_MAX_BYTES = 1_200_000_000
_analysis_mem: dict[str, tuple[dict, dict]] = {}

# Analysis runs in request threads and in the background import job at the same time.
# _mem_lock guards the in-memory caches; one lock per (project, asset, chain) key makes a
# second caller wait for a computation already under way instead of repeating it.
_mem_lock = threading.Lock()
_key_locks: dict[str, threading.Lock] = {}


def _key_lock(key: str) -> threading.Lock:
    with _mem_lock:
        return _key_locks.setdefault(key, threading.Lock())


def _save_npz(path, arrays: dict) -> None:
    with open(path, "wb") as f:  # a file object, so numpy doesn't append ".npz" to the temp name
        np.savez_compressed(f, **arrays)


def _write_atomic(path, write) -> None:
    tmp = path.with_name(path.name + f".{threading.get_ident()}.tmp")
    write(tmp)
    os.replace(tmp, path)


def chain_key(track: dict, chain: dict | None = None) -> str:
    return state.stable_hash({"asset": state.source_key(track), "chain": chain or track["chain"]})


class MixContext:
    """Measurement view of one project state. Cheap to create; caches are shared."""

    def __init__(self, project: dict, priority_overrides: dict[str, float] | None = None):
        self.project = project
        self.pdir = state.project_dir(project["id"])
        self.sr = config.SR
        self.priority_overrides = priority_overrides or {}
        self._masking = None

    # ----- audio and analysis -----
    def raw(self, track: dict) -> np.ndarray:
        plain = state.plain_asset(track)
        if plain:
            return load_asset(self.pdir, plain)
        return load_clips(self.pdir, state.source_key(track), track["clips"])

    def processed(self, track: dict, chain: dict | None = None) -> np.ndarray:
        key = f"{self.pdir.name}/{chain_key(track, chain)}"
        with _mem_lock:
            if key in _processed:
                _processed.move_to_end(key)
                return _processed[key]
        with _key_lock("proc:" + key):
            with _mem_lock:
                if key in _processed:
                    return _processed[key]
            audio = render.render_chain(self.raw(track), chain or track["chain"], self.sr)
            with _mem_lock:
                _processed[key] = audio
                while sum(a.nbytes for a in _processed.values()) > _PROCESSED_MAX_BYTES and len(_processed) > 1:
                    _processed.popitem(last=False)
        return audio

    def analysis0(self, track: dict, chain: dict | None = None) -> tuple[dict, dict]:
        """(summary, arrays) of the processed track at 0 dB fader."""
        key = chain_key(track, chain)
        mem_key = f"{self.pdir.name}/{key}"
        hit = _analysis_mem.get(mem_key)
        if hit is not None:
            return hit
        with _key_lock("an:" + mem_key):
            hit = _analysis_mem.get(mem_key)
            if hit is not None:  # another thread finished it while we waited
                return hit
            cache = self.pdir / "cache"
            jf, nf = cache / f"{key}.json", cache / f"{key}.npz"
            if jf.exists() and nf.exists():
                summary = json.loads(jf.read_text())
                with np.load(nf) as z:
                    arrays = {k: z[k] for k in z.files}
            else:
                summary, arrays = analysis.analyze(self.processed(track, chain), self.sr)
                cache.mkdir(parents=True, exist_ok=True)
                # arrays first, summary last and both atomic: a reader that sees the .json sees a complete .npz
                _write_atomic(nf, lambda p: _save_npz(p, arrays))
                _write_atomic(jf, lambda p: p.write_text(json.dumps(summary)))
            _analysis_mem[mem_key] = (summary, arrays)
        return summary, arrays

    def summary(self, track: dict) -> dict:
        """Processed measurements with the track's fader applied."""
        return analysis.shift(self.analysis0(track)[0], track["gain_db"])

    def raw_summary(self, track: dict) -> dict:
        from .state import default_chain
        return self.analysis0(track, default_chain())[0]

    # ----- roles, priorities, priors -----
    def live_tracks(self) -> list[dict]:
        return [t for t in self.project["tracks"] if not t.get("mute")]

    def priority(self, track: dict) -> float:
        return self.priority_overrides.get(track["id"], rules.ROLE_RULES[track["role"]]["priority"])

    def prior(self, track: dict) -> dict:
        return rules.prior_for(track["role"])

    def levels(self) -> dict[str, float]:
        out = {}
        for t in self.live_tracks():
            s = self.summary(t)
            if s["lufs"] is not None:
                out[t["id"]] = s["lufs"]
        return out

    def rel_levels(self) -> dict[str, float]:
        from .mix.solver import rel_levels
        return rel_levels(self.levels())

    def mix_lufs_estimate(self) -> float | None:
        lv = list(self.levels().values())
        return round(float(10 * np.log10(np.sum(10 ** (np.array(lv) / 10)))), 2) if lv else None

    def masking(self) -> list[dict]:
        if self._masking is None:
            frames, share = {}, {}
            for t in self.live_tracks():
                s0, arrays = self.analysis0(t)
                frames[t["id"]] = arrays["frames"] + t["gain_db"]
                share[t["id"]] = s0["band_share_db"]
            self._masking = masking.masking_matrix(frames, share)
        return self._masking

    def masking_issues(self, min_score: float = 0.35) -> list[dict]:
        """Clashes where a higher-priority track is masked by a lower-priority one."""
        out = []
        for e in self.masking():
            t = state.track_by_id(self.project, e["target"])
            m = state.track_by_id(self.project, e["masker"])
            if e["score"] >= min_score and self.priority(t) > self.priority(m):
                out.append(e)
        return sorted(out, key=lambda e: -e["score"])

    def name(self, tid: str) -> str:
        return state.track_by_id(self.project, tid)["name"]


# ---------- measurement view for the UI and the agent ----------

def measurements(project: dict) -> dict:
    ctx = MixContext(project)
    rel = ctx.rel_levels()
    tracks = []
    for t in project["tracks"]:
        s = ctx.summary(t)
        pr = ctx.prior(t)
        r = rel.get(t["id"])
        status = None
        if r is not None:
            status = "below" if r < pr["p25"] else "above" if r > pr["p75"] else "in range"
        tracks.append({
            "id": t["id"], "name": t["name"], "role": t["role"], "priority": ctx.priority(t), "mute": t["mute"],
            "lufs": s["lufs"], "rel_level": round(r, 2) if r is not None else None, "prior": pr, "balance": status,
            "peak_dbfs": s["peak_dbfs"], "true_peak_dbtp": s["true_peak_dbtp"], "crest_db": s["crest_db"],
            "loudness_range": s["loudness_range"], "sibilance_par_db": s["sibilance_par_db"],
            "noise_floor_db": s["noise_floor_db"], "band_db": s["band_db"], "band_share_db": s["band_share_db"],
            "centroid_hz": s["centroid_hz"], "harsh_peak_hz": s["harsh_peak_hz"], "harsh_peak_db": s["harsh_peak_db"],
            "boxy_peak_hz": s["boxy_peak_hz"], "boxy_peak_db": s["boxy_peak_db"], "spectrum_db": s["spectrum_db"],
        })
    matrix = ctx.masking()
    for e in matrix:
        e["target_name"], e["masker_name"] = ctx.name(e["target"]), ctx.name(e["masker"])
    issues = [dict(e, target_name=ctx.name(e["target"]), masker_name=ctx.name(e["masker"]))
              for e in ctx.masking_issues()]
    return {"tracks": tracks, "masking": matrix, "issues": issues[:12], "bands": analysis.BAND_LABELS,
            "spectrum_freqs": [round(float(f), 1) for f in analysis.SPEC_FREQS],
            "mix_lufs_estimate": ctx.mix_lufs_estimate()}


# ---------- proposing with verification ----------

def _band_change(after_ctx, track, band, op) -> float | None:
    """This op's own effect on a band: the final chain vs. the final chain with only this op
    reverted. Other ops in the same changeset (a de-esser next to an EQ cut) don't blur it;
    the fader is excluded (gains are checked as levels)."""
    t1 = state.track_by_id(after_ctx.project, track["id"])
    counterfactual = copy.deepcopy(t1)
    state.set_value(counterfactual, op["path"], copy.deepcopy(op["from"]))
    b0 = after_ctx.analysis0(t1, counterfactual["chain"])[1]
    b1 = after_ctx.analysis0(t1)[1]
    lo, hi = band
    m = (b0["psd_freqs"] >= lo) & (b0["psd_freqs"] < hi)
    if not m.any():
        return None
    e0 = 10 * np.log10(np.sum(b0["psd"][m]) + 1e-20)
    e1 = 10 * np.log10(np.sum(b1["psd"][m]) + 1e-20)
    return float(e1 - e0)


def verify(before: dict, after: dict, ops: list[dict]) -> list[dict]:
    """Render the changed tracks, re-measure, and check every op's expectations."""
    bctx, actx = MixContext(before), MixContext(after)
    rel_after = actx.rel_levels()
    results = []
    for op in ops:
        for chk in op.get("expect", []) or []:
            tid = chk["track"]
            track = state.track_by_id(after, tid)
            metric = chk["metric"]
            measured, ok = None, None
            if metric == "band_db":
                measured = _band_change(actx, track, chk["band"], op) if op["track"] == tid else None
            elif metric == "rel_level":
                measured = rel_after.get(tid)
            elif metric in ("sibilance_par_db", "loudness_range"):
                s0 = bctx.summary(state.track_by_id(before, tid))[metric]
                s1 = actx.summary(track)[metric]
                measured = None if s0 is None or s1 is None else s1 - s0
            elif metric == "spot_db":  # height of the diagnosed spot after the change (same measure as the diagnosis)
                a1 = actx.analysis0(track)[1]
                measured = solver.spot_height(a1["psd_freqs"].astype(float), a1["psd"], chk["hz"], 2000, 5000)
            elif metric == "harsh_peak_db":  # highest spot anywhere in 2-5 kHz after the change
                measured = actx.analysis0(track)[0]["harsh_peak_db"]
            elif metric == "top_share_db":  # 5-16 kHz share of the track: the 'dull' measure
                measured = rules.band_rel_db(actx.analysis0(track)[1], 5000, 16000)
            if measured is None:
                ok = None
            elif "max_value" in chk:
                ok = measured <= chk["max_value"] + chk.get("tol", 0.0) + 1e-6
            elif "min_value" in chk:
                ok = measured >= chk["min_value"] - chk.get("tol", 0.0) - 1e-6
            elif "change_db" in chk:
                ok = abs(measured - chk["change_db"]) <= chk.get("tol", 0.75)
            elif "max_change_db" in chk:
                ok = measured <= chk["max_change_db"] + 1e-6
            elif "range" in chk:
                lo, hi = chk["range"]
                ok = lo - chk.get("tol", 0.5) <= measured <= hi + chk.get("tol", 0.5)
            results.append({"op_id": op["id"], "track": tid, "track_name": track["name"], "metric": metric,
                            "expected": {k: v for k, v in chk.items() if k not in ("metric", "track")},
                            "measured": round(measured, 2) if measured is not None else None, "hit": ok})
    return results


def propose(project: dict, ops: list[dict], author: str, trigger: str, title: str, mode: str,
            summary: str = "", replace_cs: str | None = None) -> dict:
    """Validate → create a pending changeset → render and re-measure → record hit/miss."""
    for op in ops:
        op.setdefault("id", state.new_id("op"))
    state.refresh_from_values(project, ops)
    ops = [op for op in ops if op["from"] != op["to"]]
    progress.step(f"Checking {len(ops)} change{'s' if len(ops) != 1 else ''} against your locks and safe limits")
    ok, blocked, warnings = state.validate(project, ops, author=author, mode=mode)
    if blocked:
        progress.step(f"{len(blocked)} blocked (locked or out of range)", kind="detail")
    if replace_cs and replace_cs in project["changesets"]:
        del project["changesets"][replace_cs]
    cs = state.make_changeset(project, author, trigger, title, ok, summary=summary)
    cs["blocked"] = [{"op": b["op"], "reason": b["reason"]} for b in blocked]
    cs["warnings"] = warnings
    if ok:
        changed = {op["track"] for op in ok}
        progress.step(f"Rendering {len(changed)} changed track{'s' if len(changed) != 1 else ''} and re-measuring each change")
        cs["verification"] = verify(project, state.with_ops(project, ok), ok)
        hits = sum(v["hit"] is True for v in cs["verification"])
        misses = sum(v["hit"] is False for v in cs["verification"])
        progress.step(f"Proposed {len(ok)} change{'s' if len(ok) != 1 else ''}: {hits} check{'s' if hits != 1 else ''} landed as predicted"
                      + (f", {misses} missed" if misses else ""), kind="detail")
    return cs


# ---------- previews and export ----------

def _render_master(project: dict) -> np.ndarray:
    ctx = MixContext(project)
    items = [(ctx.processed(t), t) for t in project["tracks"]]
    return render.mixdown(items, config.SR)


def preview_file(project: dict, cs_id: str | None = None) -> tuple[str, dict]:
    """Loudness-matched preview of the current mix, or of the mix with a changeset applied."""
    p = project
    if cs_id:
        cs = project["changesets"][cs_id]
        p = state.with_ops(project, [op for op in cs["ops"]])
    h = state.mix_hash(p)
    out_dir = state.project_dir(project["id"]) / "renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / f"preview_{h}.flac"
    meta = out_dir / f"preview_{h}.json"
    if not f.exists():
        audio, report = render.finalize(_render_master(p), config.SR, config.PREVIEW_LUFS, -1.0)
        sf.write(str(f), audio, config.SR, subtype="PCM_16")
        meta.write_text(json.dumps(report))
    return f.name, json.loads(meta.read_text())


def stem_file(project: dict, track: dict) -> dict:
    """The track after its chain (fader, pan and send are applied live in the browser).
    FLAC is integer, so a stem that peaks above full scale is stored scaled down and
    `gain_db` says how much to add back."""
    key = chain_key(track)
    d = state.project_dir(project["id"]) / "stems"
    f, meta = d / f"{key}.flac", d / f"{key}.json"
    if not f.exists() or not meta.exists():
        d.mkdir(parents=True, exist_ok=True)
        audio = MixContext(project).processed(track)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        scale = 1.0 if peak <= 0.999 else 0.999 / peak
        sf.write(str(f), audio * scale, config.SR, subtype="PCM_24")
        meta.write_text(json.dumps({"gain_db": round(-20 * np.log10(scale), 4)}))
    return {"name": f.name, "key": key, **json.loads(meta.read_text())}


def audition(project: dict, op_ids: list[str]) -> dict:
    """What playback needs to hear a set of pending ops: changed stems, the new fader/pan/send
    values, and both mixes' estimated loudness (to loudness-match A and B)."""
    ops = [op for cs in project["changesets"].values() if cs["status"] == "proposed"
           for op in cs["ops"] if op["id"] in set(op_ids)]
    after = state.with_ops(project, ops)
    changed = {op["track"] for op in ops}
    tracks = {}
    for tid in changed:
        t0, t1 = state.track_by_id(project, tid), state.track_by_id(after, tid)
        tracks[tid] = {"gain_db": t1["gain_db"], "pan": t1["pan"], "reverb_send": t1["reverb_send"],
                       "stem": stem_file(after, t1) if chain_key(t1) != chain_key(t0) else None}
    return {"tracks": tracks, "lufs_a": MixContext(project).mix_lufs_estimate(),
            "lufs_b": MixContext(after).mix_lufs_estimate()}


def export(project: dict) -> tuple[str, dict]:
    audio, report = render.finalize(_render_master(project), config.SR, config.EXPORT_LUFS, config.EXPORT_CEILING_DBTP)
    out_dir = state.project_dir(project["id"]) / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{project['name'].replace(' ', '_')}_{state.mix_hash(project)}.wav"
    sf.write(str(out_dir / name), audio, config.SR, subtype="PCM_24")
    report.update({"target_lufs": config.EXPORT_LUFS, "ceiling_dbtp": config.EXPORT_CEILING_DBTP,
                   "lufs_ok": report["lufs"] is not None and abs(report["lufs"] - config.EXPORT_LUFS) <= 0.5,
                   "true_peak_ok": report["true_peak_dbtp"] <= config.EXPORT_CEILING_DBTP + 1e-6})
    (out_dir / (name + ".json")).write_text(json.dumps({"report": report, "state": project["tracks"]}, indent=1))
    return name, report
