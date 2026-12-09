"""Layer 3: turn a target into exact settings. No musical judgment here.

- eq_for_band: EQ band that changes a frequency band's energy by a target amount,
  predicted from the track's exact spectrum and the same biquads the renderer uses.
- balance_gains: fader gains that put each track's level (relative to the rest of
  the mix) inside its prior range, weighted by priority, preferring small moves.
- deesser_params / compressor_params: settings from measurements (rule-based, Ma et al.-style).
"""
import numpy as np
from scipy import optimize

from ..audio import dsp


def _band_mask(freqs, lo, hi):
    return (freqs >= lo) & (freqs < hi)


def predict_band_change(freqs, psd, sos, lo, hi, sr) -> float:
    m = _band_mask(freqs, lo, hi)
    if not m.any():
        return 0.0
    h = 10 ** (dsp.response_db(sos, freqs[m], sr) / 10)
    return float(dsp.db(np.sum(psd[m] * h)) - dsp.db(np.sum(psd[m])))


def eq_for_band(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float, change_db: float,
                sr: int, kind: str = "peak") -> dict:
    """Find {type, freq, gain_db, q} so the band [lo, hi) changes by change_db, with little
    effect outside the band. Returns the settings plus the predicted result."""
    lo, hi = max(lo, 25.0), min(hi, sr / 2 * 0.95)
    m_in = _band_mask(freqs, lo, hi)
    # collateral region: one octave either side of the band
    m_out = (_band_mask(freqs, lo / 2, lo) | _band_mask(freqs, hi, hi * 2)) & (freqs > 20)
    grid_out = freqs[m_out]
    center = np.sqrt(lo * hi)
    bw_oct = np.log2(hi / lo)
    q0 = float(np.clip(1.0 / max(bw_oct, 0.3) * 1.4, 0.5, 6.0))

    def build(params):
        if kind == "peak":
            f = np.exp(params[0]); g = params[1]; q = np.exp(params[2])
        else:
            f = np.exp(params[0]); g = params[1]; q = 0.707
        return f, g, q

    def objective(params):
        f, g, q = build(params)
        sos = dsp.rbj_sos(kind, f, g, q, sr)
        pred = predict_band_change(freqs, psd, sos, lo, hi, sr)
        coll = dsp.response_db(sos, grid_out, sr) if len(grid_out) else np.zeros(1)
        return (pred - change_db) ** 2 + 0.08 * float(np.mean(coll ** 2)) + 0.002 * g ** 2

    gmax = 6.0 if change_db > 0 else 0.0
    gmin = 0.0 if change_db > 0 else -12.0
    if kind == "peak":
        bounds = [(np.log(lo), np.log(hi)), (gmin, gmax), (np.log(0.5), np.log(6.0))]
        # start at the band centre and at the spectral peak inside the band
        peak_f = float(freqs[m_in][np.argmax(psd[m_in])]) if m_in.any() else center
        starts = [[np.log(center), change_db * 1.3, np.log(q0)],
                  [np.log(np.clip(peak_f, lo, hi)), change_db * 1.3, np.log(q0 * 1.5)]]
    else:
        edge = hi if kind == "low_shelf" else lo
        bounds = [(np.log(lo), np.log(hi)), (gmin, gmax)]
        starts = [[np.log(edge), change_db * 1.3]]
    best = None
    for x0 in starts:
        x0 = [float(np.clip(v, b[0], b[1])) for v, b in zip(x0, bounds)]
        r = optimize.minimize(objective, x0, method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    f, g, q = build(best.x)
    sos = dsp.rbj_sos(kind, f, g, q, sr)
    pred = predict_band_change(freqs, psd, sos, lo, hi, sr)
    return {"type": kind, "freq": round(float(f), 1), "gain_db": round(float(g), 2), "q": round(float(q), 2),
            "predicted_change_db": round(pred, 2)}


def _powsum(levels: np.ndarray) -> float:
    return float(dsp.db(np.sum(10 ** (levels / 10))))


def rel_levels(levels: dict[str, float]) -> dict[str, float]:
    """Each track's level minus the power-sum of all the others (uncorrelated approximation)."""
    ids = list(levels)
    arr = np.array([levels[i] for i in ids])
    out = {}
    for k, i in enumerate(ids):
        others = np.delete(arr, k)
        out[i] = float(arr[k] - _powsum(others)) if len(others) else 0.0
    return out


def balance_gains(items: list[dict], anchor_lufs: float = -18.0) -> dict[str, float]:
    """items: {id, level0 (LUFS at 0 dB fader), gain, lo, hi, target, weight, fixed}.
    Returns new absolute gains per id."""
    ids = [it["id"] for it in items]
    L0 = np.array([it["level0"] for it in items])
    g0 = np.array([it["gain"] for it in items])
    lo = np.array([it["lo"] for it in items]); hi = np.array([it["hi"] for it in items])
    tgt = np.array([it["target"] for it in items]); w = np.array([it["weight"] for it in items])
    fixed = np.array([it["fixed"] for it in items])

    def objective(g):
        L = L0 + g
        p = 10 ** (L / 10)
        total = p.sum()
        rest = dsp.db(np.maximum(total - p, 1e-20))
        rel = L - rest
        out = np.maximum(lo - rel, 0) + np.maximum(rel - hi, 0)
        mix = dsp.db(total)
        return float(np.sum(w * (out ** 2 + 0.25 * (rel - tgt) ** 2))
                     + 0.01 * np.sum((g - g0) ** 2) + 0.3 * (mix - anchor_lufs) ** 2)

    bounds = [(gi, gi) if f else (-30.0, 12.0) for gi, f in zip(g0, fixed)]
    r = optimize.minimize(objective, g0, method="L-BFGS-B", bounds=bounds)
    return {i: round(float(g), 1) for i, g in zip(ids, r.x)}


def balance_groups(items: list[dict], targets: dict[str, dict], anchor_lufs: float = -18.0) -> dict[str, float]:
    """items: {id, level0, gain, group, fixed}; targets: {group: {lo, hi, median, weight}} on the learned scale
    (lead vocal = 0). Each group's level relative to the others is pulled into [lo, hi] and toward its median;
    tracks of the same group are pulled toward equal loudness; a -18 LUFS mix is preferred, and among
    equally good answers, smaller moves (kept weak: with dozens of tracks a strong move cost outweighs the group goals).
    Returns new absolute gains per id."""
    ids = [it["id"] for it in items]
    L0 = np.array([it["level0"] for it in items])
    g0 = np.array([it["gain"] for it in items])
    fixed = np.array([it["fixed"] for it in items])
    gnames = sorted({it["group"] for it in items})
    member = np.array([[it["group"] == g for it in items] for g in gnames], dtype=float)  # groups x tracks
    has_t = np.array([g in targets for g in gnames])
    med = np.array([targets[g]["median"] if g in targets else 0.0 for g in gnames])
    lo = np.array([targets[g]["lo"] if g in targets else 0.0 for g in gnames])
    hi = np.array([targets[g]["hi"] if g in targets else 0.0 for g in gnames])
    w = np.array([targets[g]["weight"] if g in targets else 0.0 for g in gnames])
    count = member.sum(axis=1)

    def objective(g):
        L = L0 + g
        p = 10 ** (L / 10)
        G = 10 * np.log10(member @ p + 1e-20)
        ref = np.mean((G - med)[has_t]) if has_t.any() else 0.0
        x = G - ref
        out = np.maximum(lo - x, 0) + np.maximum(x - hi, 0)
        group_cost = np.sum((w * (out ** 2 + 0.25 * (x - med) ** 2))[has_t])
        mean_in_group = (member @ L) / np.maximum(count, 1)
        spread = np.sum((L - member.T @ mean_in_group) ** 2)
        mix = 10 * np.log10(p.sum())
        return float(group_cost + 0.3 * spread + 0.001 * np.sum((g - g0) ** 2) + 0.3 * (mix - anchor_lufs) ** 2)

    bounds = [(gi, gi) if f else (-30.0, 12.0) for gi, f in zip(g0, fixed)]
    r = optimize.minimize(objective, g0, method="L-BFGS-B", bounds=bounds)
    return {i: round(float(g), 1) for i, g in zip(ids, r.x)}


def deesser_params(audio: np.ndarray, sr: int, spectrum_freqs: np.ndarray, spectrum_db: np.ndarray,
                   reduce_db: float, ratio: float = 4.0) -> dict:
    """Crossover below the sibilance peak; threshold set so the loudest sibilants (99th pct of
    the detector envelope) are reduced by about reduce_db."""
    m = (spectrum_freqs >= 4500) & (spectrum_freqs <= 10000)
    peak_f = float(spectrum_freqs[m][np.argmax(spectrum_db[m])]) if m.any() else 6500.0
    freq = float(np.clip(peak_f / 1.6, 4000, 7000))
    _, env_db = dsp.deesser_detector(audio, sr, freq)
    active = env_db > env_db.max() - 50
    p99 = float(np.percentile(env_db[active], 99)) if active.any() else -30.0
    threshold = p99 - reduce_db / (1 - 1 / ratio)
    return {"enabled": True, "freq": round(freq, 0), "threshold_db": round(float(np.clip(threshold, -60, 0)), 1),
            "ratio": ratio}


COMP_STYLE = {  # role: (attack_ms, release_ms, ratios for light/medium/heavy)
    "lead_vocal": (8.0, 120.0, (2.5, 3.5, 5.0)),
    "backing_vocal": (8.0, 120.0, (2.5, 3.5, 5.0)),
    "bass": (15.0, 150.0, (3.0, 4.0, 6.0)),
    "drums": (25.0, 100.0, (2.0, 3.0, 4.0)),
    "kick": (25.0, 90.0, (2.0, 3.0, 4.0)),
    "snare": (20.0, 90.0, (2.0, 3.0, 4.0)),
}
DEFAULT_STYLE = (15.0, 150.0, (2.0, 2.5, 3.5))
AMOUNTS = {"light": 0, "medium": 1, "heavy": 2}
THRESH_OFFSET = {"light": 4.0, "medium": 1.0, "heavy": -3.0}


def compressor_params(summary: dict, role: str, amount: str) -> dict:
    attack, release, ratios = COMP_STYLE.get(role, DEFAULT_STYLE)
    # threshold relative to the track's typical short-term loudness (≈ active RMS)
    base = summary.get("loudness_p50") or summary.get("rms_dbfs") or -20.0
    return {"enabled": True, "threshold_db": round(float(np.clip(base + THRESH_OFFSET[amount], -50, 0)), 1),
            "ratio": ratios[AMOUNTS[amount]], "attack_ms": attack, "release_ms": release, "makeup_db": 0.0}
