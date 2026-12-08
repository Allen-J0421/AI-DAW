"""Low-level DSP: filters, de-esser, pan, limiter, loudness, true peak.

EQ and high-pass filters are implemented here (not with pedalboard) so that the
solver's predicted frequency response is exactly what the renderer applies.
"""
import numpy as np
import pyloudnorm as pyln
from pyloudnorm.iirfilter import IIRfilter
from scipy import ndimage, signal

EPS = 1e-12


def db(x):
    return 10.0 * np.log10(np.maximum(x, EPS))


def db_to_lin(d):
    return 10.0 ** (np.asarray(d) / 20.0)


# ---------- filters ----------

def rbj_sos(kind: str, freq: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    """RBJ cookbook biquad as a one-row SOS array. kind: peak | low_shelf | high_shelf."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq / sr
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * q)
    if kind == "peak":
        b0, b1, b2 = 1 + alpha * A, -2 * cw, 1 - alpha * A
        a0, a1, a2 = 1 + alpha / A, -2 * cw, 1 - alpha / A
    elif kind in ("low_shelf", "high_shelf"):
        sa = 2.0 * np.sqrt(A) * alpha
        if kind == "low_shelf":
            b0 = A * ((A + 1) - (A - 1) * cw + sa)
            b1 = 2 * A * ((A - 1) - (A + 1) * cw)
            b2 = A * ((A + 1) - (A - 1) * cw - sa)
            a0 = (A + 1) + (A - 1) * cw + sa
            a1 = -2 * ((A - 1) + (A + 1) * cw)
            a2 = (A + 1) + (A - 1) * cw - sa
        else:
            b0 = A * ((A + 1) + (A - 1) * cw + sa)
            b1 = -2 * A * ((A - 1) + (A + 1) * cw)
            b2 = A * ((A + 1) + (A - 1) * cw - sa)
            a0 = (A + 1) - (A - 1) * cw + sa
            a1 = 2 * ((A - 1) - (A + 1) * cw)
            a2 = (A + 1) - (A - 1) * cw - sa
    else:
        raise ValueError(f"unknown filter type {kind}")
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def hpf_sos(freq: float, sr: int) -> np.ndarray:
    return signal.butter(2, freq, btype="highpass", fs=sr, output="sos")


def chain_filter_sos(chain: dict, sr: int) -> np.ndarray | None:
    """Combined SOS for the high-pass + EQ part of a track chain."""
    sections = []
    hpf = chain.get("hpf", {})
    if hpf.get("enabled"):
        sections.append(hpf_sos(hpf["freq"], sr))
    for band in chain.get("eq", []):
        if band.get("enabled") and abs(band.get("gain_db", 0.0)) > 1e-6:
            sections.append(rbj_sos(band["type"], band["freq"], band["gain_db"], band["q"], sr))
    return np.vstack(sections) if sections else None


def response_db(sos: np.ndarray | None, freqs: np.ndarray, sr: int) -> np.ndarray:
    if sos is None:
        return np.zeros_like(freqs, dtype=float)
    _, h = signal.sosfreqz(sos, worN=freqs, fs=sr)
    return 20.0 * np.log10(np.maximum(np.abs(h), EPS))


def apply_sos(audio: np.ndarray, sos: np.ndarray | None) -> np.ndarray:
    if sos is None:
        return audio
    return signal.sosfilt(sos, audio, axis=0).astype(np.float32)


# ---------- dynamics / utility ----------

def deesser_detector(audio: np.ndarray, sr: int, freq: float) -> tuple[np.ndarray, np.ndarray]:
    """Zero-phase split above `freq` and its ~5 ms power envelope in dB.
    Zero phase matters: subtracting a phase-shifted high band would boost the crossover region."""
    high = signal.sosfiltfilt(signal.butter(4, freq, btype="highpass", fs=sr, output="sos"), audio, axis=0)
    power = np.mean(high ** 2, axis=1)
    a = np.exp(-1.0 / (0.005 * sr))
    env = signal.lfilter([1 - a], [1, -a], power)
    return high, db(env)


def deesser(audio: np.ndarray, sr: int, freq: float, threshold_db: float, ratio: float) -> np.ndarray:
    """Split-band de-esser: compresses only the band above `freq`.
    Output = x - high * (1 - g): exactly the input when there is no gain reduction, never louder."""
    high, env_db = deesser_detector(audio, sr, freq)
    over = np.maximum(env_db - threshold_db, 0.0)
    gain = 10.0 ** (-(over * (1.0 - 1.0 / ratio)) / 20.0)
    return (audio - high * (1.0 - gain)[:, None]).astype(np.float32)


def pan_gains(pan: float) -> tuple[float, float]:
    """Constant-power pan, normalised so that centre is unity on both channels."""
    theta = (np.clip(pan, -1.0, 1.0) + 1.0) * np.pi / 4.0
    return float(np.cos(theta) * np.sqrt(2.0)), float(np.sin(theta) * np.sqrt(2.0))


def limiter(audio: np.ndarray, sr: int, ceiling_db: float = -1.0,
            lookahead_ms: float = 1.5, hold_ms: float = 40.0) -> np.ndarray:
    """Look-ahead peak limiter (sample peak). Gain never exceeds what keeps every
    sample at or below the ceiling; a final clip guards rounding."""
    c = float(db_to_lin(ceiling_db))
    peak = np.max(np.abs(audio), axis=1)
    g = np.minimum(1.0, c / np.maximum(peak, EPS))
    if g.min() >= 1.0:
        return audio
    L = max(1, int(sr * lookahead_ms / 1000))
    R = max(L, int(sr * hold_ms / 1000))
    size = L + R + 1
    gmin = ndimage.minimum_filter1d(g, size=size, origin=(R - L) // 2, mode="nearest")
    # Smoothing over L+1 samples stays at or below g at every peak, because every
    # gmin value within L/2 of a peak already includes that peak in its window.
    gs = ndimage.uniform_filter1d(gmin, size=L + 1, mode="nearest")
    out = audio * gs[:, None]
    return np.clip(out, -c, c).astype(np.float32)


# ---------- loudness ----------

def k_weight(audio: np.ndarray, sr: int) -> np.ndarray:
    shelf = IIRfilter(4.0, 1 / np.sqrt(2), 1500.0, sr, "high_shelf")
    hp = IIRfilter(0.0, 0.5, 38.0, sr, "high_pass")
    x = signal.lfilter(shelf.b, shelf.a, audio, axis=0)
    return signal.lfilter(hp.b, hp.a, x, axis=0)


def integrated_lufs(audio: np.ndarray, sr: int) -> float:
    if audio.shape[0] < int(0.5 * sr) or np.max(np.abs(audio)) < 1e-7:
        return float("-inf")
    value = pyln.Meter(sr).integrated_loudness(audio.astype(np.float64))
    return float(value)


def short_term_lufs(audio: np.ndarray, sr: int, win_s: float = 3.0, hop_s: float = 1.0) -> np.ndarray:
    """Short-term loudness (3 s windows, 1 s hop) per BS.1770 weighting, ungated."""
    kw = k_weight(audio, sr)
    ms = np.sum(kw ** 2, axis=1)
    win, hop = int(win_s * sr), int(hop_s * sr)
    if len(ms) < win:
        return np.array([-0.691 + db(np.mean(ms))])
    csum = np.concatenate([[0.0], np.cumsum(ms)])
    starts = np.arange(0, len(ms) - win + 1, hop)
    means = (csum[starts + win] - csum[starts]) / win
    return -0.691 + db(means)


def true_peak_dbtp(audio: np.ndarray, chunk: int = 1 << 18) -> float:
    """4x-oversampled peak, processed in chunks to bound memory."""
    peak = 0.0
    n = audio.shape[0]
    for start in range(0, n, chunk):
        seg = audio[max(0, start - 64): min(n, start + chunk + 64)].astype(np.float32)
        up = signal.resample_poly(seg, 4, 1, axis=0)
        peak = max(peak, float(np.max(np.abs(up))))
    return float(20 * np.log10(max(peak, EPS)))
