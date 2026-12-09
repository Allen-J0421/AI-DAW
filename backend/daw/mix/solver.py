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


def _spot_model(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float):
    """Precompute what's needed to predict the 'spot' measure (analysis._residual_peak): how far the
    1/12-octave-smoothed spectrum stands above the 1-octave-smoothed one, at the analysis grid points in
    [lo, hi). Returns (grid, fine_idx, coarse_idx, sub_freqs, sub_psd) over the frequencies that matter."""
    from ..audio.analysis import SPEC_FREQS
    grid = SPEC_FREQS[(SPEC_FREQS >= lo) & (SPEC_FREQS < hi)]
    keep = (freqs >= lo / 1.5) & (freqs < hi * 1.5)
    sub_f, sub_p = freqs[keep], psd[keep]
    fine = [np.where((sub_f >= f * 2 ** (-1 / 24)) & (sub_f < f * 2 ** (1 / 24)))[0] for f in grid]
    coarse = [np.where((sub_f >= f * 2 ** -0.5) & (sub_f < f * 2 ** 0.5))[0] for f in grid]
    return grid, fine, coarse, sub_f, sub_p


def _spot_profile(model, gain_lin: np.ndarray | None = None) -> np.ndarray:
    """Height in dB of every grid point above its surroundings, optionally after an EQ with power gain gain_lin."""
    grid, fine, coarse, sub_f, sub_p = model
    p = sub_p if gain_lin is None else sub_p * gain_lin
    return np.array([float(dsp.db(p[fi].mean()) - dsp.db(p[ci].mean())) if len(fi) and len(ci) else -120.0
                     for fi, ci in zip(fine, coarse)])


def _spot_at(model, profile: np.ndarray, hz: float) -> float:
    """Height of the spot at hz: the highest of the nearest grid point and its two neighbours."""
    i = int(np.argmin(np.abs(np.log(model[0] / hz))))
    return float(profile[max(0, i - 1): i + 2].max())


def _max_q() -> float:
    """The narrowest EQ band the app's safe limits allow (state validation), so the solver never proposes a
    setting the validator will block."""
    from .. import state
    return float(state.LIMITS["eq.q"][1])


def eq_for_spot(freqs: np.ndarray, psd: np.ndarray, peak_hz: float, lo: float, hi: float,
                target_db: float, ceiling_db: float, sr: int) -> dict:
    """Find a peaking cut that brings the spot at peak_hz down to target_db, without leaving any spot in
    [lo, hi) at or above ceiling_db. It predicts the same spot measure the analysis uses (a narrow peak
    against its surroundings), not a band's energy. Among cuts that reach the goal, it picks the one that
    changes the [lo, hi) area least, so the sound around the spot is left alone; if none reaches it within
    -12 dB, the one that gets closest."""
    model = _spot_model(freqs, psd, lo, hi)
    prof0 = _spot_profile(model)
    sub_f, sub_p = model[3], model[4]
    band = _band_mask(sub_f, lo, hi)
    e0 = float(np.sum(sub_p[band]))
    best, best_key = None, None
    for f in peak_hz * 2 ** np.linspace(-1 / 12, 1 / 12, 5):
        for q in [q for q in (2.0, 3.0, 4.0, 6.0, 8.0) if q <= _max_q()]:
            for g in np.arange(-0.5, -12.01, -0.25):
                sos = dsp.rbj_sos("peak", float(f), float(g), q, sr)
                gain_lin = 10 ** (dsp.response_db(sos, sub_f, sr) / 10)
                prof = _spot_profile(model, gain_lin)
                spot, top = _spot_at(model, prof, peak_hz), float(prof.max())
                band_change = float(dsp.db(np.sum(sub_p[band] * gain_lin[band])) - dsp.db(e0))
                reached = spot <= target_db and top < ceiling_db
                # reached first; then the least change to the area; then the smallest cut
                key = (0, -band_change, -g) if reached else (1, max(spot - target_db, top - ceiling_db), -band_change)
                if best_key is None or key < best_key:
                    best_key = key
                    best = {"type": "peak", "freq": round(float(f), 1), "gain_db": round(float(g), 2),
                            "q": round(float(q), 2), "predicted_spot_db": round(spot, 2),
                            "predicted_top_db": round(top, 2), "predicted_change_db": round(band_change, 2),
                            "reached": bool(reached)}
                if reached:
                    break  # deeper cuts at this frequency and width only change the area more
    best["spot_before_db"] = round(_spot_at(model, prof0, peak_hz), 2)
    return best


def spot_height(freqs: np.ndarray, psd: np.ndarray, hz: float, lo: float, hi: float) -> float:
    """Measured height of the spot at hz (used by verification, same measure as above)."""
    model = _spot_model(freqs, psd, lo, hi)
    return _spot_at(model, _spot_profile(model), hz)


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
