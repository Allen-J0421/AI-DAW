"""Human-readable one-liners for ops (shared by the API, the UI and the agent tools)."""
from .mix.rules import fmt_hz

NAMES = {"gain_db": "Fader", "pan": "Pan", "reverb_send": "Reverb send", "hpf": "High-pass",
         "compressor": "Compressor", "deesser": "De-esser", "clips": "Clips", "track": "Track"}


def value(path: str, v) -> str:
    if v is None:
        return "—"
    group = path.split(".")[0]
    if group == "clips":
        return f"{len(v)} clip{'' if len(v) == 1 else 's'}"
    if group == "track":
        return v["track"]["name"]
    if group == "gain_db":
        return f"{v:+.1f} dB"
    if group == "pan":
        return "C" if abs(v) < 0.01 else f"{'L' if v < 0 else 'R'}{abs(v) * 100:.0f}"
    if group == "reverb_send":
        return f"{v:.2f}"
    if not v.get("enabled"):
        return "off"
    if group == "hpf":
        return fmt_hz(v["freq"])
    if group == "eq":
        kind = {"peak": "peak", "low_shelf": "low shelf", "high_shelf": "high shelf"}[v["type"]]
        return f"{kind} {v['gain_db']:+.1f} dB @ {fmt_hz(v['freq'])}, Q {v['q']:.1f}"
    if group == "compressor":
        return f"{v['ratio']:g}:1 @ {v['threshold_db']:.0f} dB, {v['attack_ms']:g}/{v['release_ms']:g} ms"
    if group == "deesser":
        return f"{fmt_hz(v['freq'])}+, {v['threshold_db']:.0f} dB, {v['ratio']:g}:1"
    return str(v)


def setting(path: str) -> str:
    if path.startswith("eq."):
        return f"EQ band {int(path.split('.')[1]) + 1}"
    return NAMES.get(path, path)


def op_line(op: dict, track_name: str) -> str:
    return f"{track_name} · {setting(op['path'])}: {value(op['path'], op['from'])} → {value(op['path'], op['to'])}"


METRIC_TEXT = {"band_db": "energy", "rel_level": "level vs rest of mix", "sibilance_par_db": "sibilance peaks",
               "loudness_range": "loudness range", "spot_db": "bright spot above its surroundings",
               "harsh_peak_db": "highest spot in 2–5 kHz", "top_share_db": "5–16 kHz share (dull below −22)"}


def verification_line(v: dict) -> str:
    """'lead_vocals: 2.1–4.1 kHz energy −2.97 dB (target −2.95 ±0.75) ✓'"""
    e = v["expected"]
    what = METRIC_TEXT.get(v["metric"], v["metric"])
    if "band" in e:
        lo, hi = e["band"]
        what = f"{fmt_hz(lo)}–{fmt_hz(hi)} {what}"
    if "change_db" in e:
        target = f"target {e['change_db']:+.1f} ±{e.get('tol', 0.75)}"
    elif "max_change_db" in e:
        target = f"target ≤ {e['max_change_db']:+.1f}"
    elif "max_value" in e:
        target = f"target ≤ {e['max_value'] + e.get('tol', 0):+.1f}"
    elif "min_value" in e:
        target = f"target ≥ {e['min_value'] - e.get('tol', 0):+.1f}"
    elif "range" in e:
        target = f"target {e['range'][0]:+.1f} to {e['range'][1]:+.1f}"
    else:
        target = ""
    unit = "LU" if v["metric"] == "rel_level" else "dB"
    measured = "n/a" if v["measured"] is None else f"{v['measured']:+.1f} {unit}"
    mark = "✓" if v["hit"] else "✗ missed" if v["hit"] is False else "?"
    return f"{v['track_name']}: {what} {measured} ({target}) {mark}"


def fmt_hz(f: float) -> str:
    return f"{f / 1000:.1f} kHz" if f >= 1000 else f"{f:.0f} Hz"
