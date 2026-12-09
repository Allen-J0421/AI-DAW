"""Layer 2: engineering knowledge as code.

- ROLE_RULES: priority, typical high-pass, reverb default, default balance range per role.
- check_symptom: evidence tests for the symptoms in mixing_foundations.md §4, with suggested targets.
- baseline: the rule-based mix in engineering order (corrective → dynamics → tone →
  relational → space → balance).
- solve_targets: turn structured targets (from the agent or a symptom check) into ops.

Thresholds marked TUNE are first guesses; calibrate them on the test songs.
"""
import copy
import json

import numpy as np

from .. import config, state
from ..audio.analysis import BAND_LABELS, BANDS, SPEC_FREQS
from ..audio.roles import ROLE_LABELS
from . import solver

# prior = (p25, median, p75) in LU relative to the rest of the mix; used when no measured prior exists.
ROLE_RULES = {
    "lead_vocal":      dict(priority=1.00, hpf=90,  reverb=0.12, prior=(-4.4, -2.2, -0.8)),
    "backing_vocal":   dict(priority=0.55, hpf=120, reverb=0.18, prior=(-13.0, -10.0, -7.0)),
    "drums":           dict(priority=0.80, hpf=30,  reverb=0.04, prior=(-9.1, -6.5, -4.7)),
    "kick":            dict(priority=0.80, hpf=30,  reverb=0.0,  prior=(-11.0, -8.5, -6.0)),
    "snare":           dict(priority=0.75, hpf=80,  reverb=0.08, prior=(-12.0, -9.5, -7.0)),
    "overheads":       dict(priority=0.50, hpf=150, reverb=0.05, prior=(-17.0, -14.0, -11.0)),
    "bass":            dict(priority=0.80, hpf=30,  reverb=0.0,  prior=(-10.6, -8.5, -4.9)),
    "electric_guitar": dict(priority=0.55, hpf=100, reverb=0.08, prior=(-12.0, -9.0, -6.0)),
    "acoustic_guitar": dict(priority=0.55, hpf=100, reverb=0.10, prior=(-12.0, -9.0, -6.0)),
    "keys":            dict(priority=0.50, hpf=60,  reverb=0.12, prior=(-13.0, -10.0, -7.0)),
    "synth_pad":       dict(priority=0.35, hpf=150, reverb=0.20, prior=(-16.0, -13.0, -10.0)),
    "synth_lead":      dict(priority=0.65, hpf=120, reverb=0.12, prior=(-10.0, -7.5, -5.0)),
    "strings":         dict(priority=0.40, hpf=100, reverb=0.20, prior=(-14.0, -11.0, -8.0)),
    "other":           dict(priority=0.40, hpf=60,  reverb=0.08, prior=(-12.0, -9.0, -6.0)),
}
VOCAL_ROLES = {"lead_vocal", "backing_vocal"}
PANNABLE = {"electric_guitar", "acoustic_guitar", "keys", "synth_pad", "backing_vocal", "strings", "overheads"}
PAN_POSITIONS = [-0.4, 0.4, -0.7, 0.7, -0.2, 0.2]

# Starting EQ moves for descriptor words: (lo_hz, hi_hz, change_db). Unverified starting points:
# check against SAFE (mixing_foundations.md §6) and expect users to disagree.
DESCRIPTORS = {
    "warm": [(120, 400, 1.5), (6000, 12000, -1.5)],
    "bright": [(5000, 12000, 2.0)],
    "dark": [(5000, 12000, -2.5)],
    "airy": [(10000, 16000, 2.0)],
    "full": [(80, 250, 2.0)],
    "thinner": [(150, 400, -2.5)],
    "clear": [(200, 500, -2.0), (2000, 5000, 1.0)],
    "present": [(2000, 5000, 2.0)],
    "less_harsh": [(2000, 5000, -2.5)],
    "less_boomy": [(60, 200, -3.0)],
}

SYMPTOMS = ["muddy", "boomy", "boxy", "harsh", "sibilant", "thin", "dull", "buried", "too_loud",
            "flat", "dry", "washy"]

# TUNE: evidence thresholds
SIBILANT_PAR_DB = 15.0
BASELINE_SIBILANT_PAR_DB = 18.0
HARSH_PEAK_DB = 3.0
BOXY_PEAK_DB = 4.0
BOOM_PEAK_DB = 5.0
COMPRESS_LRA = {"lead_vocal": 6.0, "backing_vocal": 7.0, "bass": 6.0}
COMPRESS_LRA_OTHER = 10.0


# ---------- priors ----------

_measured = None


def measured_priors() -> dict:
    global _measured
    if _measured is None:
        try:
            _measured = json.loads(config.PRIORS_PATH.read_text())
        except FileNotFoundError:
            _measured = {"roles": {}}
    return _measured


# Experiment 2: Auto mix balances groups, with targets learned from the engineer's mixes (group_priors.py).
from .group_priors import ANCHOR as GROUP_ANCHOR, GROUP_LABELS, GROUP_OF_ROLE  # noqa: E402

_groups = None
ANCHOR_RANGE = (-1.0, 1.0)  # the anchor group (lead vocal) sits at 0 by definition; allow 1 dB either way


def group_priors() -> dict:
    global _groups
    if _groups is None:
        try:
            _groups = json.loads((config.DATA_DIR / "group_priors.json").read_text())
        except FileNotFoundError:
            _groups = {"groups": {}}
    return _groups


def group_of(track: dict) -> str:
    return GROUP_OF_ROLE.get(track["role"], "other")


def group_target(group: str) -> dict | None:
    """(p25, median, p75) of a group's level against the lead vocal, learned from real mixes.
    Groups with no data use the 'other' group's numbers; None if there is nothing to use."""
    if group == GROUP_ANCHOR:
        return {"p25": ANCHOR_RANGE[0], "median": 0.0, "p75": ANCHOR_RANGE[1], "n": None}
    g = group_priors().get("groups", {})
    return g.get(group) or g.get("other")


def group_levels(levels: dict[str, float], groups: dict[str, str]) -> dict[str, float]:
    """Loudness of each group: the power sum of its tracks' levels."""
    acc: dict[str, float] = {}
    for tid, lv in levels.items():
        if lv is None or not np.isfinite(lv):
            continue
        acc[groups[tid]] = acc.get(groups[tid], 0.0) + 10 ** (lv / 10)
    return {g: float(10 * np.log10(v)) for g, v in acc.items() if v > 0}


def group_positions(glev: dict[str, float], shifts: dict[str, float] | None = None) -> dict[str, float]:
    """Each group's level relative to the others, on the learned scale: G_k minus the common reference
    A = mean over groups of (G_k - target_k). A group exactly on its learned level reads its median."""
    shifts = shifts or {}
    tg = {g: group_target(g) for g in glev}
    tg = {g: t for g, t in tg.items() if t}
    if not tg:
        return {}
    ref = float(np.mean([glev[g] - (tg[g]["median"] + shifts.get(g, 0.0)) for g in tg]))
    return {g: glev[g] - ref for g in tg}


def prior_for(role: str) -> dict:
    m = measured_priors().get("roles", {}).get(role)
    if m:
        return {"p25": m["p25"], "median": m["median"], "p75": m["p75"],
                "source": f"measured ({measured_priors().get('dataset')}, n={m['n']})"}
    p25, med, p75 = ROLE_RULES[role]["prior"]
    return {"p25": p25, "median": med, "p75": p75, "source": "default (not measured)"}


# ---------- helpers ----------

def label(track: dict) -> str:
    """Role name for sentences: 'lead vocal', 'drum kit', 'supporting part'."""
    special = {"drums": "drum kit", "other": "supporting part", "overheads": "overheads"}
    return special.get(track["role"], ROLE_LABELS.get(track["role"], track["role"]).lower())


def a_label(track: dict) -> str:
    word = label(track)
    return ("an " if word[0] in "aeio" else "a ") + word


def fmt_hz(f: float) -> str:
    return f"{f / 1000:.1f} kHz" if f >= 1000 else f"{f:.0f} Hz"


def make_op(track: dict, path: str, to, reason: str, evidence: str, expect=None, predicted=None) -> dict:
    return {"id": state.new_id("op"), "track": track["id"], "path": path, "from": None, "to": to,
            "reason": reason, "evidence": evidence, "expect": expect or [], "predicted": predicted}


def free_eq_slot(track: dict) -> int | None:
    eq = track["chain"]["eq"]
    for i, b in enumerate(eq):
        if not b["enabled"]:
            return i
    return None


def band_rel_db(arrays: dict, lo: float, hi: float) -> float:
    f, p = arrays["psd_freqs"], arrays["psd"]
    m = (f >= lo) & (f < hi)
    total = np.sum(p[(f >= 20)]) + 1e-20
    return float(10 * np.log10(np.sum(p[m]) / total + 1e-20)) if m.any() else -120.0


class Builder:
    """Accumulates ops on a working copy so later passes measure the result of earlier ones.
    Locked settings and previously rejected changes are skipped (and reported)."""

    def __init__(self, project: dict, priority_overrides=None, respect_rejections=True):
        from ..engine import MixContext
        self.original = project
        self.work = copy.deepcopy(project)
        self.MixContext = MixContext
        self.priority_overrides = priority_overrides or {}
        self.respect_rejections = respect_rejections
        self.ops: list[dict] = []
        self.skipped: list[dict] = []

    def ctx(self):
        return self.MixContext(self.work, self.priority_overrides)

    def track(self, tid: str) -> dict:
        return state.track_by_id(self.work, tid)

    def add(self, op: dict | None) -> bool:
        if op is None:
            return False
        t = self.track(op["track"])
        op["from"] = state.get_value(t, op["path"])
        if op["from"] == op["to"]:
            return False
        if state.is_locked(self.original, op["track"], op["path"]):
            self.skipped.append({"op": op, "reason": f"{t['name']} {state.group_of(op['path'])} is locked"})
            return False
        if self.respect_rejections and state.was_rejected(self.original, op):
            self.skipped.append({"op": op, "reason": "the user rejected a similar change before"})
            return False
        state.apply_ops(self.work, [op])
        self.ops.append(op)
        return True


# ---------- single-track moves ----------

def highpass_op(b: Builder, t: dict, freq: float | None = None, require_energy: bool = True) -> dict | None:
    f = float(freq or ROLE_RULES[t["role"]]["hpf"])
    hpf = t["chain"]["hpf"]
    if hpf["enabled"] and abs(hpf["freq"] - f) < 5:
        return None
    _, arrays = b.ctx().analysis0(t)
    low = band_rel_db(arrays, 20, f)
    if require_energy and low < -45:  # nothing worth removing
        return None
    expect = [{"metric": "band_db", "track": t["id"], "band": [20, f * 0.6], "max_change_db": -3.0}] if f * 0.6 > 25 else []
    return make_op(t, "hpf", {"enabled": True, "freq": f},
                   f"High-pass at {fmt_hz(f)}: {a_label(t)} has little useful content below about {fmt_hz(f)}, "
                   "so this removes rumble and low-end build-up without touching the part's body.",
                   f"Energy below {fmt_hz(f)} is {low:.1f} dB relative to the whole track.", expect)


def deesser_op(b: Builder, t: dict, reduce_db: float = 4.0) -> dict | None:
    ctx = b.ctx()
    s0, _ = ctx.analysis0(t)
    chain = copy.deepcopy(t["chain"])
    chain["deesser"]["enabled"] = False
    pre = ctx.processed(t, chain)
    cur = t["chain"]["deesser"]
    total = reduce_db
    if cur["enabled"]:  # already de-essing: add to what it already takes off the loudest sibilants
        p99 = solver.deesser_params(pre, ctx.sr, SPEC_FREQS, np.array(s0["spectrum_db"]), 0.0)["threshold_db"]
        total = min(12.0, max(0.0, (p99 - cur["threshold_db"]) * (1 - 1 / cur["ratio"])) + reduce_db)
    params = solver.deesser_params(pre, ctx.sr, SPEC_FREQS, np.array(s0["spectrum_db"]), total)
    return make_op(t, "deesser", params,
                   f"De-ess around {fmt_hz(params['freq'])} and up: tames S and T sounds by about {total:.0f} dB"
                   + (f" in total ({reduce_db:.0f} dB more than now)" if cur["enabled"] else "")
                   + " without dulling the whole part (a static high cut would).",
                   f"Sibilance peaks rise {s0['sibilance_par_db']:.1f} dB above the typical 5–9 kHz level.",
                   [{"metric": "sibilance_par_db", "track": t["id"], "max_change_db": -1.0}])


def compressor_op(b: Builder, t: dict, amount: str) -> dict | None:
    s0, _ = b.ctx().analysis0(t)
    if amount == "off":
        to = dict(t["chain"]["compressor"], enabled=False)
        return make_op(t, "compressor", to, "Turn the compressor off to restore natural dynamics.",
                       f"Loudness range now {s0['loudness_range']:.1f} LU, crest factor {s0['crest_db']:.1f} dB.")
    params = solver.compressor_params(s0, t["role"], amount)
    return make_op(t, "compressor", params,
                   f"{amount.capitalize()} compression ({params['ratio']}:1, threshold {params['threshold_db']} dB) "
                   f"keeps the {label(t)} at a steadier level so it neither drops out nor jumps forward.",
                   f"Short-term loudness varies over {s0['loudness_range']:.1f} LU "
                   f"(10th–95th percentile {s0['loudness_p10']:.1f} to {s0['loudness_p95']:.1f} LUFS).",
                   [{"metric": "loudness_range", "track": t["id"], "max_change_db": -0.5}])


def eq_band_op(b: Builder, t: dict, lo: float, hi: float, change_db: float, reason: str, evidence: str,
               kind: str = "peak") -> dict | None:
    slot = free_eq_slot(t)
    if slot is None:
        b.skipped.append({"op": {"track": t["id"], "path": "eq"}, "reason": f"{t['name']}: all 4 EQ bands in use"})
        return None
    _, arrays = b.ctx().analysis0(t)
    res = solver.eq_for_band(arrays["psd_freqs"].astype(float), arrays["psd"], lo, hi, change_db, config.SR, kind)
    if abs(res["gain_db"]) < 0.3:
        return None
    to = {"enabled": True, "type": res["type"], "freq": res["freq"], "gain_db": res["gain_db"], "q": res["q"]}
    return make_op(t, f"eq.{slot}", to, reason, evidence,
                   [{"metric": "band_db", "track": t["id"], "band": [lo, hi], "change_db": res["predicted_change_db"],
                     "tol": 0.75}],
                   predicted={"band_change_db": res["predicted_change_db"]})


def tone_ops(b: Builder, t: dict, descriptor: str) -> list[dict]:
    ops = []
    for lo, hi, change in DESCRIPTORS[descriptor]:
        kind = "high_shelf" if lo >= 10000 else "peak"
        op = eq_band_op(b, t, lo, hi, change,
                        f"Tone '{descriptor.replace('_', ' ')}': {change:+.1f} dB around {fmt_hz(lo)}–{fmt_hz(hi)}. "
                        "Starting value from a descriptor table; refine by ear.",
                        f"Band {fmt_hz(lo)}–{fmt_hz(hi)} currently holds {band_rel_db(b.ctx().analysis0(t)[1], lo, hi):.1f} dB "
                        "of the track's energy.", kind)
        if b.add(op):
            ops.append(op)
    return ops


def reverb_op(t: dict, amount: float, reason: str | None = None) -> dict | None:
    return make_op(t, "reverb_send", round(float(amount), 2),
                   reason or f"Taste choice: a little shared reverb so the {label(t)} sits in the same space as the rest. Adjust freely.",
                   "Default send for this role; no measurement drives this.")


def level_op(b: Builder, t: dict, rel_target: float | None = None, change_db: float | None = None) -> dict | None:
    ctx = b.ctx()
    rel = ctx.rel_levels().get(t["id"])
    if rel is None:
        return None
    if change_db is None:
        change_db = rel_target - rel
    new = round(float(np.clip(t["gain_db"] + change_db, -30, 12)), 1)
    pr = prior_for(t["role"])
    return make_op(t, "gain_db", new,
                   f"Level: move the {label(t)} {change_db:+.1f} dB, to about {rel + change_db:+.1f} LU relative to the rest of the mix.",
                   f"Now {rel:+.1f} LU relative to the rest (typical range for {a_label(t)}: {pr['p25']:+.1f} to {pr['p75']:+.1f} LU, {pr['source']}).",
                   [{"metric": "rel_level", "track": t["id"], "range": [rel + change_db - 0.5, rel + change_db + 0.5]}],
                   predicted={"rel_level": round(rel + change_db, 2)})


# ---------- passes ----------

def corrective_pass(b: Builder, tids: list[str]):
    for tid in tids:
        t = b.track(tid)
        b.add(highpass_op(b, t))
        if t["role"] in VOCAL_ROLES and not t["chain"]["deesser"]["enabled"]:
            s0, _ = b.ctx().analysis0(t)
            if s0["sibilance_par_db"] >= BASELINE_SIBILANT_PAR_DB:
                b.add(deesser_op(b, b.track(tid), 4.0))


def dynamics_pass(b: Builder, tids: list[str]):
    for tid in tids:
        t = b.track(tid)
        if t["chain"]["compressor"]["enabled"] or t["role"] in ("drums", "kick", "snare", "overheads"):
            continue
        s0, _ = b.ctx().analysis0(t)
        lra = s0["loudness_range"]
        threshold = COMPRESS_LRA.get(t["role"], COMPRESS_LRA_OTHER)
        if lra >= threshold:
            b.add(compressor_op(b, t, "heavy" if lra >= threshold + 6 else "medium" if t["role"] in COMPRESS_LRA else "light"))


def relational_pass(b: Builder, scope: list[str] | None, max_ops: int = 4):
    ctx = b.ctx()
    issues = ctx.masking_issues()
    if scope is not None:
        issues = [e for e in issues if e["target"] in scope or e["masker"] in scope]
    done = set()
    count = 0
    for e in issues:
        key = (e["masker"], e["band"])
        if key in done or (e["masker"], e["target"]) in done or count >= max_ops:
            continue
        T, M = b.track(e["target"]), b.track(e["masker"])
        lo, hi = BANDS[e["band"]]
        cut = float(np.clip(2.0 + 5.0 * (e["score"] - 0.35), 2.0, 4.5))
        evidence = (f"Masking score {e['score']:.2f}: in {e['band_label']} Hz, {M['name']} is within 6 dB of "
                    f"{T['name']} or louder; it is louder on {e['masked_pct']:.0f}% of the frames where {T['name']} "
                    f"plays there (median difference {e['margin_db']:+.1f} dB).")
        if e["margin_db"] > 3:
            evidence += (f" {M['name']} is much louder than {T['name']} in this band, so EQ can only reduce the clash: "
                         "it may be an arrangement issue (both parts in the same register).")
        op = eq_band_op(b, M, lo, hi, -cut,
                        f"Make room for {T['name']} in {e['band_label']} Hz: {M['name']} gives way there because the "
                        f"{label(T)} has the higher priority.", evidence)
        if b.add(op):
            done.add(key); done.add((e["masker"], e["target"]))
            count += 1


def space_pass(b: Builder, tids: list[str]):
    by_role: dict[str, list[dict]] = {}
    for t in b.work["tracks"]:
        if t["role"] in PANNABLE and not t["mute"]:
            by_role.setdefault(t["role"], []).append(t)
    for role, group in by_role.items():
        if len(group) < 2:
            continue
        used = {round(t["pan"], 2) for t in group if t["id"] not in tids or t["pan"] != 0}
        free = [p for p in PAN_POSITIONS if round(p, 2) not in used]
        for t in group:
            if t["id"] in tids and t["pan"] == 0 and free:
                pos = free.pop(0)
                b.add(make_op(t, "pan", pos,
                              f"Pan {'left' if pos < 0 else 'right'} ({pos:+.1f}): {len(group)} {label(t)} parts share a role, "
                              "so spreading them gives each its own place and clears the centre for the lead.",
                              f"{len(group)} tracks with role {role}; all were centred."))
    for tid in tids:
        t = b.track(tid)
        amount = ROLE_RULES[t["role"]]["reverb"]
        if amount > 0 and t["reverb_send"] == 0:
            b.add(reverb_op(t, amount))


def balance_pass(b: Builder, movable: list[str], shifts: dict[str, float] | None = None, anchor: float = -18.0):
    """Experiment 2: balance by group. Each group (lead vocal, backing vocals, kick, snare, cymbals, other drums,
    bass, guitars, keys, ...) is aimed at its level relative to the others as learned from the engineer's mixes
    of other songs; tracks of the same group share the group's level equally. Intent shifts move a group."""
    shifts = shifts or {}
    ctx = b.ctx()
    items = []
    for t in ctx.live_tracks():
        s0, _ = ctx.analysis0(t)
        if s0["lufs"] is None:
            continue
        items.append({"id": t["id"], "level0": s0["lufs"], "gain": t["gain_db"], "group": group_of(t),
                      "weight": ctx.priority(t),
                      "fixed": t["id"] not in movable or state.is_locked(b.original, t["id"], "gain_db")})
    if len(items) < 2:
        return
    gshift: dict[str, list[float]] = {}
    for it in items:
        if it["id"] in shifts:
            gshift.setdefault(it["group"], []).append(float(shifts[it["id"]]))
    gshift_mean = {g: float(np.mean(v)) for g, v in gshift.items()}
    targets = {}
    for g in {it["group"] for it in items}:
        tg = group_target(g)
        if tg:
            sh = gshift_mean.get(g, 0.0)
            targets[g] = {"lo": tg["p25"] + sh, "hi": tg["p75"] + sh, "median": tg["median"] + sh,
                          "weight": max(it["weight"] for it in items if it["group"] == g)}
    gains = solver.balance_groups(items, targets, anchor)
    groups = {it["id"]: it["group"] for it in items}
    before = group_positions(group_levels({it["id"]: it["level0"] + it["gain"] for it in items}, groups), gshift_mean)
    after = group_positions(group_levels({it["id"]: it["level0"] + gains[it["id"]] for it in items}, groups), gshift_mean)
    sizes = {g: sum(1 for it in items if it["group"] == g) for g in targets}
    for it in items:
        if it["fixed"] or abs(gains[it["id"]] - it["gain"]) < 0.5:
            continue
        t, g = b.track(it["id"]), it["group"]
        if g not in targets:
            continue
        tg, sh = targets[g], gshift_mean.get(g, 0.0)
        n = sizes[g]
        b.add(make_op(t, "gain_db", gains[it["id"]],
                      f"Balance by group: the {GROUP_LABELS.get(g, g)}" + (f" ({n} tracks together)" if n > 1 else "")
                      + f" set to about {after.get(g, 0):+.1f} dB on the learned scale (lead vocal = 0; typical "
                      f"{tg['lo']:+.1f} to {tg['hi']:+.1f}" + (f", shifted {sh:+.1f} by your intent" if sh else "")
                      + ")" + ("; tracks in the group share its level equally." if n > 1 else "."),
                      f"Group now at {before.get(g, 0):+.1f}. Targets learned from the engineer's mixes of "
                      f"{len(group_priors().get('songs', []))} other AlbumDB songs.",
                      [{"metric": "group_level", "track": t["id"], "group": g, "range": [tg["lo"], tg["hi"]],
                        "shifts": gshift_mean, "tol": 0.5}],
                      predicted={"group_level": round(after.get(g, 0.0), 2)}))


def baseline(project: dict, scope: list[str] | None = None, shifts: dict | None = None,
             priority_overrides: dict | None = None, tone: list[dict] | None = None) -> tuple[list, list]:
    """Rule-based proposal. scope=None: the whole mix; otherwise only these tracks (new-track mode):
    their own processing, clashes that involve them, and their fader."""
    b = Builder(project, priority_overrides)
    tids = scope or [t["id"] for t in project["tracks"] if not t["mute"]]
    corrective_pass(b, tids)
    dynamics_pass(b, tids)
    for item in tone or []:
        if item.get("track") in tids and item.get("descriptor") in DESCRIPTORS:
            tone_ops(b, b.track(item["track"]), item["descriptor"])
    relational_pass(b, scope)
    space_pass(b, tids)
    balance_pass(b, tids, shifts)
    return b.ops, b.skipped


# ---------- symptom checks (the evidence column of mixing_foundations §4) ----------

def check_symptom(project: dict, tid: str, symptom: str) -> dict:
    from ..engine import MixContext
    ctx = MixContext(project)
    if symptom not in SYMPTOMS:
        return {"error": f"unknown symptom {symptom}; use one of {SYMPTOMS}"}
    if tid == "mix":
        return _check_mix(ctx, symptom)
    t = state.track_by_id(project, tid)
    s = ctx.summary(t)
    s0, arrays = ctx.analysis0(t)
    pr = prior_for(t["role"])
    rel = ctx.rel_levels().get(t["id"])
    out = {"track": t["name"], "symptom": symptom, "likely": False, "strength": 0.0, "evidence": "",
           "suggested_targets": [], "preference": symptom in PREFERENCE_SYMPTOMS}

    def verdict(likely, strength, evidence, targets=(), preference_targets=()):
        """Defects (harsh, muddy...) get targets only when measured. Preferences (level, space) always
        get a modest step: the user's ear decides; the evidence says where it sits vs. typical."""
        chosen = targets if likely else preference_targets
        out.update(likely=bool(likely), strength=round(float(np.clip(strength, 0, 1)), 2), evidence=evidence,
                   suggested_targets=list(chosen))
        return out

    if symptom == "harsh":
        f, peak, var = s["harsh_peak_hz"], s["harsh_peak_db"], s["harsh_variation_db"]
        share = band_rel_db(arrays, 2000, 5000)
        likely = peak >= HARSH_PEAK_DB or share > -8
        return verdict(likely, max(peak / 8, (share + 14) / 10),
                       f"Peak {peak:+.1f} dB above the smoothed spectrum at {fmt_hz(f)}; 2–5 kHz holds {share:.1f} dB of the "
                       f"track's energy; it varies {var:.1f} dB over time ({'comes and goes' if var > 6 else 'fairly constant'}).",
                       [{"type": "band", "track": tid, "band_hz": [max(2000, f / 1.4), min(5000, f * 1.4)], "change_db": -3.0}])
    if symptom == "sibilant":
        par = s["sibilance_par_db"]
        return verdict(par >= SIBILANT_PAR_DB, (par - 10) / 12,
                       f"Sibilance peaks rise {par:.1f} dB above the typical 5–9 kHz level (likely above {SIBILANT_PAR_DB:.0f} dB).",
                       [{"type": "sibilance", "track": tid, "reduce_db": 4.0}])
    if symptom == "boxy":
        f, peak = s["boxy_peak_hz"], s["boxy_peak_db"]
        return verdict(peak >= BOXY_PEAK_DB, peak / 8,
                       f"Narrow peak {peak:+.1f} dB above the smoothed spectrum at {fmt_hz(f)}.",
                       [{"type": "band", "track": tid, "band_hz": [f / 1.2, f * 1.2], "change_db": -3.0}])
    if symptom == "boomy":
        f, peak = s["boom_peak_hz"], s["boom_peak_db"]
        low = band_rel_db(arrays, 40, 200)
        likely = peak >= BOOM_PEAK_DB or (low > -3 and t["role"] not in ("bass", "kick", "drums"))
        return verdict(likely, max(peak / 10, (low + 9) / 9),
                       f"Resonant peak {peak:+.1f} dB at {fmt_hz(f)}; 40–200 Hz holds {low:.1f} dB of the track's energy.",
                       [{"type": "band", "track": tid, "band_hz": [max(40, f / 1.3), min(200, f * 1.3)], "change_db": -3.0}])
    if symptom == "muddy":
        lm = band_rel_db(arrays, 200, 500)
        return verdict(lm > -6, (lm + 10) / 8,
                       f"200–500 Hz holds {lm:.1f} dB of the track's energy (muddy above about −6 dB).",
                       [{"type": "band", "track": tid, "band_hz": [200, 500], "change_db": -2.5}])
    if symptom == "thin":
        body = band_rel_db(arrays, 100, 300)
        hpf = t["chain"]["hpf"]
        targets = [{"type": "band", "track": tid, "band_hz": [100, 300], "change_db": 2.0}]
        if hpf["enabled"] and hpf["freq"] > ROLE_RULES[t["role"]]["hpf"]:
            targets.insert(0, {"type": "highpass", "track": tid, "freq_hz": ROLE_RULES[t["role"]]["hpf"]})
        return verdict(body < -14, (-10 - body) / 8,
                       f"100–300 Hz holds only {body:.1f} dB of the track's energy"
                       + (f"; high-pass is at {fmt_hz(hpf['freq'])}" if hpf["enabled"] else "") + ".", targets)
    if symptom == "dull":
        top = band_rel_db(arrays, 5000, 16000)
        return verdict(top < -22, (-18 - top) / 8, f"5–16 kHz holds only {top:.1f} dB of the track's energy.",
                       [{"type": "tone", "track": tid, "descriptor": "bright"}])
    if symptom in ("buried", "too_loud"):
        if rel is None:
            return verdict(False, 0, "Track is silent.")
        issues = [e for e in ctx.masking_issues(0.3) if e["target"] == tid]
        if symptom == "buried":
            likely = rel < pr["p25"] or bool(issues)
            ev = (f"{rel:+.1f} LU relative to the rest (typical {pr['p25']:+.1f} to {pr['p75']:+.1f}). "
                  + ("; ".join(f"masked by {ctx.name(e['masker'])} in {e['band_label']} Hz (score {e['score']:.2f})" for e in issues[:3])
                     or "No strong masking."))
            targets = [{"type": "level", "track": tid, "rel_level_lu": round(min(max(pr["median"], rel + 1.5), pr["p75"] + 1.0), 1)}]
            targets += [{"type": "band", "track": e["masker"], "band_hz": list(BANDS[e["band"]]), "change_db": -2.5}
                        for e in issues[:2]]
            return verdict(likely, (pr["p25"] - rel + 2) / 6, "Level first, then room on competing parts. " + ev, targets,
                           [{"type": "level", "track": tid, "rel_level_lu": round(rel + 1.5, 1)}])
        return verdict(rel > pr["p75"], (rel - pr["p75"]) / 4,
                       f"{rel:+.1f} LU relative to the rest (typical {pr['p25']:+.1f} to {pr['p75']:+.1f}).",
                       [{"type": "level", "track": tid, "rel_level_lu": pr["median"]}],
                       [{"type": "level", "track": tid, "rel_level_lu": round(rel - 1.5, 1)}])
    if symptom == "flat":
        comp = t["chain"]["compressor"]
        likely = s["crest_db"] < 9 or (comp["enabled"] and s["loudness_range"] < 3)
        return verdict(likely, (12 - s["crest_db"]) / 6,
                       f"Crest factor {s['crest_db']:.1f} dB; loudness range {s['loudness_range']:.1f} LU; "
                       f"compressor {'on, ' + str(comp['ratio']) + ':1' if comp['enabled'] else 'off'}.",
                       [{"type": "dynamics", "track": tid, "amount": "light" if comp["enabled"] else "off"}])
    if symptom in ("dry", "washy"):
        send = t["reverb_send"]
        more = [a for a in ("low", "medium", "high") if REVERB_AMOUNTS[a] > send + 0.01][:1]
        less = [a for a in ("medium", "low", "none") if REVERB_AMOUNTS[a] < send - 0.01][:1]
        if symptom == "dry":
            return verdict(send < 0.1, (0.15 - send) / 0.15, f"Reverb send {send:.2f}.",
                           [{"type": "reverb", "track": tid, "amount": "medium" if send < 0.08 else "high"}],
                           [{"type": "reverb", "track": tid, "amount": a} for a in more])
        return verdict(send > 0.25, (send - 0.2) / 0.3, f"Reverb send {send:.2f}.",
                       [{"type": "reverb", "track": tid, "amount": "low"}],
                       [{"type": "reverb", "track": tid, "amount": a} for a in less])
    return out


def _check_mix(ctx, symptom: str) -> dict:
    """Mix-level check: currently 'muddy' (summed low-mids) and 'harsh' (summed upper mids)."""
    bands = {"muddy": (200, 500, -2.5), "harsh": (2000, 5000, -2.0), "boomy": (60, 200, -2.5)}
    if symptom not in bands:
        return {"error": f"mix-level check supports {sorted(bands)}; check a track instead"}
    lo, hi, change = bands[symptom]
    contrib = []
    for t in ctx.live_tracks():
        _, arrays = ctx.analysis0(t)
        f, p = arrays["psd_freqs"], arrays["psd"]
        m = (f >= lo) & (f < hi)
        contrib.append((float(10 * np.log10(np.sum(p[m]) + 1e-20) + t["gain_db"]), t))
    contrib.sort(key=lambda x: -x[0])
    total = 10 * np.log10(sum(10 ** (c / 10) for c, _ in contrib))
    lines = [f"{t['name']} {c - total:+.1f} dB" for c, t in contrib[:4]]
    # lower-priority big contributors give way
    targets = [{"type": "band", "track": t["id"], "band_hz": [lo, hi], "change_db": change}
               for c, t in contrib[:4] if c - total > -8 and ctx.priority(t) < 0.9][:2]
    return {"track": "mix", "symptom": symptom, "likely": bool(targets), "strength": 0.6 if targets else 0.0,
            "evidence": f"Biggest contributors to {fmt_hz(lo)}–{fmt_hz(hi)}: " + ", ".join(lines) + ".",
            "suggested_targets": targets}


# ---------- targets → ops (the solve tool) ----------

PREFERENCE_SYMPTOMS = {"buried", "too_loud", "dry", "washy"}
TARGET_TYPES = ["band", "level", "balance", "sibilance", "dynamics", "highpass", "reverb", "tone", "pan"]
REVERB_AMOUNTS = {"none": 0.0, "low": 0.06, "medium": 0.14, "high": 0.25}


def solve_targets(project: dict, targets: list[dict]) -> tuple[list[dict], list[dict]]:
    """Each target becomes zero or more ops, computed on a working copy so targets compose.
    Rejections are not blocked here (instruction mode); the validator warns instead."""
    overrides = {}
    for tg in targets:
        if tg.get("type") == "balance" and tg.get("focus_track"):
            overrides[tg["focus_track"]] = 1.0
    b = Builder(project, overrides, respect_rejections=False)
    errors = []
    for tg in targets:
        kind = tg.get("type")
        try:
            if kind == "balance":
                shifts = {s["track"]: float(s["shift_lu"]) for s in tg.get("shifts", [])}
                if tg.get("focus_track"):
                    shifts.setdefault(tg["focus_track"], 1.5)
                balance_pass(b, [t["id"] for t in b.work["tracks"] if not t["mute"]], shifts)
                continue
            t = b.track(tg["track"])
            if kind == "band":
                lo, hi = sorted(float(x) for x in tg["band_hz"])
                change = float(np.clip(tg["change_db"], -12, 6))
                b.add(eq_band_op(b, t, lo, hi, change,
                                 tg.get("reason") or f"{change:+.1f} dB in {fmt_hz(lo)}–{fmt_hz(hi)} on {t['name']}.",
                                 f"Band {fmt_hz(lo)}–{fmt_hz(hi)} holds {band_rel_db(b.ctx().analysis0(t)[1], lo, hi):.1f} dB "
                                 "of the track's energy."))
            elif kind == "level":
                b.add(level_op(b, t, rel_target=tg.get("rel_level_lu"), change_db=tg.get("change_db")))
            elif kind == "sibilance":
                b.add(deesser_op(b, t, float(np.clip(tg.get("reduce_db", 4.0), 1, 10))))
            elif kind == "dynamics":
                b.add(compressor_op(b, t, tg.get("amount", "medium")))
            elif kind == "highpass":
                f = tg.get("freq_hz")
                if f == "off":
                    b.add(make_op(t, "hpf", dict(t["chain"]["hpf"], enabled=False), "Remove the high-pass filter.", ""))
                else:
                    b.add(highpass_op(b, t, float(f or ROLE_RULES[t["role"]]["hpf"]), require_energy=False))
            elif kind == "reverb":
                b.add(reverb_op(t, REVERB_AMOUNTS.get(tg.get("amount", "medium"), 0.14),
                                f"Reverb send set to '{tg.get('amount', 'medium')}'."))
            elif kind == "tone":
                if tg.get("descriptor") not in DESCRIPTORS:
                    raise ValueError(f"descriptor must be one of {sorted(DESCRIPTORS)}")
                tone_ops(b, t, tg["descriptor"])
            elif kind == "pan":
                pos = float(np.clip(tg["position"], -1, 1))
                b.add(make_op(t, "pan", pos, f"Pan to {pos:+.1f}.", "Placement is a taste decision."))
            else:
                raise ValueError(f"unknown target type {kind}; use one of {TARGET_TYPES}")
        except (KeyError, ValueError, TypeError) as exc:
            errors.append({"target": tg, "error": str(exc)})
    return b.ops, b.skipped + errors
