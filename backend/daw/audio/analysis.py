"""Layer 1 perception: exact measurements per track. Makes no decisions.

analyze() returns (summary, arrays):
  summary: JSON-safe numbers (loudness, peaks, bands, spectrum, symptom evidence)
  arrays:  frames (n_frames, n_bands) band levels in dB over time (46 ms frames), used for masking;
           psd_freqs / psd: the exact Welch spectrum, used by the solver to predict EQ results
"""
import numpy as np
from scipy import signal

from . import dsp

BANDS = [(20, 60), (60, 120), (120, 250), (250, 500), (500, 1000), (1000, 2000),
         (2000, 4000), (4000, 6000), (6000, 10000), (10000, 20000)]
BAND_LABELS = ["20–60", "60–120", "120–250", "250–500", "500–1k", "1–2k", "2–4k", "4–6k", "6–10k", "10–20k"]
SPEC_FREQS = np.geomspace(20, 20000, 120)
FRAME = 2048
SIBILANCE_BAND = (5000, 9000)
HARSH_BAND = (2000, 5000)


def band_index(freq: float) -> int:
    for i, (lo, hi) in enumerate(BANDS):
        if lo <= freq < hi:
            return i
    return len(BANDS) - 1


def _smooth_log(freqs, psd_db, fraction: float) -> np.ndarray:
    """Average a dB spectrum over a moving window of `fraction` octaves, evaluated at SPEC_FREQS."""
    out = np.empty_like(SPEC_FREQS)
    lin = 10 ** (psd_db / 10)
    for i, f in enumerate(SPEC_FREQS):
        lo, hi = f * 2 ** (-fraction / 2), f * 2 ** (fraction / 2)
        m = (freqs >= lo) & (freqs < hi)
        out[i] = dsp.db(lin[m].mean()) if m.any() else dsp.db(np.interp(f, freqs, lin))
    return out


def _residual_peak(fine, coarse, lo, hi):
    m = (SPEC_FREQS >= lo) & (SPEC_FREQS < hi)
    resid = fine[m] - coarse[m]
    i = int(np.argmax(resid))
    return float(SPEC_FREQS[m][i]), float(resid[i])


def band_energy_db(freqs, psd, lo, hi) -> float:
    m = (freqs >= lo) & (freqs < hi)
    df = freqs[1] - freqs[0]
    return float(dsp.db(np.sum(psd[m]) * df))


def analyze(audio: np.ndarray, sr: int) -> tuple[dict, dict]:
    mono = audio.mean(axis=1).astype(np.float64)
    n = len(mono)
    peak = float(np.max(np.abs(audio))) if n else 0.0
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) if n else 0.0

    # average spectrum
    nper = min(8192, max(256, n))
    freqs, psd = signal.welch(mono, fs=sr, nperseg=nper, noverlap=nper // 2)
    psd_db = dsp.db(psd)
    fine = _smooth_log(freqs, psd_db, 1 / 12)
    coarse = _smooth_log(freqs, psd_db, 1.0)
    display = _smooth_log(freqs, psd_db, 1 / 6)
    total_db = band_energy_db(freqs, psd, 20, 20000)
    band_db = [band_energy_db(freqs, psd, lo, hi) for lo, hi in BANDS]

    # frame-wise band levels
    f_stft, _, Z = signal.stft(mono, fs=sr, nperseg=FRAME, noverlap=0, boundary=None, padded=True)
    power = (np.abs(Z) ** 2).T  # (frames, bins)
    frames = np.stack([dsp.db(power[:, (f_stft >= lo) & (f_stft < hi)].sum(axis=1)) for lo, hi in BANDS], axis=1)
    frame_total = dsp.db(power.sum(axis=1))
    loud = frame_total.max() if len(frame_total) else -120
    active = frame_total > max(loud - 40, -100)
    sib = dsp.db(power[:, (f_stft >= SIBILANCE_BAND[0]) & (f_stft < SIBILANCE_BAND[1])].sum(axis=1))
    harsh = dsp.db(power[:, (f_stft >= HARSH_BAND[0]) & (f_stft < HARSH_BAND[1])].sum(axis=1))

    def pct(x, q):
        return float(np.percentile(x, q)) if len(x) else -120.0

    sib_act, harsh_rel = sib[active], (harsh - frame_total)[active]

    # loudness
    lufs = dsp.integrated_lufs(audio, sr)
    st = dsp.short_term_lufs(audio, sr)
    st_active = st[st > (lufs - 20 if np.isfinite(lufs) else -70)]
    frame_rms_db = dsp.db(np.mean(mono[: len(mono) // FRAME * FRAME].reshape(-1, FRAME) ** 2, axis=1)) \
        if n >= FRAME else np.array([dsp.db(rms ** 2)])

    centroid = float(np.sum(freqs * psd) / max(np.sum(psd), 1e-20))
    harsh_f, harsh_db = _residual_peak(fine, coarse, 2000, 5000)
    boxy_f, boxy_db = _residual_peak(fine, coarse, 300, 800)
    boom_f, boom_db = _residual_peak(fine, coarse, 40, 200)

    summary = {
        "duration_s": round(n / sr, 2),
        "lufs": round(lufs, 2) if np.isfinite(lufs) else None,
        "peak_dbfs": round(20 * np.log10(max(peak, 1e-9)), 2),
        "true_peak_dbtp": round(dsp.true_peak_dbtp(audio), 2) if n else None,
        "rms_dbfs": round(20 * np.log10(max(rms, 1e-9)), 2),
        "crest_db": round(20 * np.log10(max(peak, 1e-9) / max(rms, 1e-9)), 2),
        "active_fraction": round(float(active.mean()), 3) if len(active) else 0.0,
        "loudness_p10": round(pct(st_active, 10), 2), "loudness_p50": round(pct(st_active, 50), 2),
        "loudness_p95": round(pct(st_active, 95), 2),
        "loudness_range": round(pct(st_active, 95) - pct(st_active, 10), 2),
        "noise_floor_db": round(pct(frame_rms_db[np.isfinite(frame_rms_db)], 5), 2),
        "band_db": [round(b, 2) for b in band_db],
        "band_share_db": [round(b - total_db, 2) for b in band_db],
        "centroid_hz": round(centroid, 1),
        "sibilance_db": round(band_energy_db(freqs, psd, *SIBILANCE_BAND), 2),
        "sibilance_par_db": round(pct(sib_act, 99) - pct(sib_act, 50), 2),
        "harsh_peak_hz": round(harsh_f, 1), "harsh_peak_db": round(harsh_db, 2),
        "harsh_variation_db": round(pct(harsh_rel, 95) - pct(harsh_rel, 50), 2),
        "boxy_peak_hz": round(boxy_f, 1), "boxy_peak_db": round(boxy_db, 2),
        "boom_peak_hz": round(boom_f, 1), "boom_peak_db": round(boom_db, 2),
        "spectrum_db": [round(float(x), 2) for x in display],
    }
    arrays = {"frames": frames.astype(np.float32), "psd_freqs": freqs.astype(np.float32),
              "psd": psd.astype(np.float64)}
    return summary, arrays


LEVEL_KEYS = ["lufs", "peak_dbfs", "true_peak_dbtp", "rms_dbfs", "loudness_p10", "loudness_p50",
              "loudness_p95", "noise_floor_db", "sibilance_db"]


def shift(summary: dict, gain_db: float) -> dict:
    """Apply a pure gain change to a measurement summary (everything level-like moves by gain_db)."""
    s = dict(summary)
    for k in LEVEL_KEYS:
        if s.get(k) is not None:
            s[k] = round(s[k] + gain_db, 2)
    s["band_db"] = [round(b + gain_db, 2) for b in summary["band_db"]]
    s["spectrum_db"] = [round(b + gain_db, 2) for b in summary["spectrum_db"]]
    return s
