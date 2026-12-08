"""Tempo estimation for the project grid: spectral-flux onset strength, autocorrelation over
60-200 BPM with a mild preference for ~120 (to settle half/double-time ambiguity), then the beat
period and phase that line the grid up with the onsets. Good enough to set a click and a snap
grid; the user can always type or tap the tempo instead."""
import numpy as np
from scipy import signal

HOP = 512
SR_A = 22050


def onset_envelope(audio: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    if sr != SR_A:
        g = np.gcd(sr, SR_A)
        mono = signal.resample_poly(mono, SR_A // g, sr // g)
    _, _, z = signal.stft(mono, fs=SR_A, nperseg=2048, noverlap=2048 - HOP, boundary=None, padded=False)
    mag = np.log1p(100 * np.abs(z))
    flux = np.maximum(0.0, np.diff(mag, axis=1)).sum(axis=0)
    flux -= signal.medfilt(flux, 15) if len(flux) >= 15 else flux.mean()
    return np.maximum(flux, 0.0), SR_A / HOP


def estimate(audio: np.ndarray, sr: int, lo: float = 60.0, hi: float = 200.0) -> dict:
    """{bpm, offset_s, confidence}. offset_s is the time of the first beat (mod one beat)."""
    env, fps = onset_envelope(audio[: int(90 * sr)], sr)
    if len(env) < fps * 4 or not np.any(env):
        return {"bpm": None, "offset_s": 0.0, "confidence": 0.0}
    e = env - env.mean()
    ac = np.correlate(e, e, mode="full")[len(e) - 1:]
    ac /= ac[0] + 1e-12
    lags = np.arange(len(ac))
    valid = (lags >= fps * 60 / hi) & (lags <= fps * 60 / lo)
    bpm_at = 60 * fps / np.maximum(lags, 1)
    prior = np.exp(-0.5 * (np.log2(bpm_at / 120.0) / 0.9) ** 2)
    k = int(np.argmax(np.where(valid, ac * prior, -np.inf)))

    # refine period and phase together: the beat grid (fractional frames) that collects the
    # most onset energy. A small tempo error would otherwise drift the grid off the later beats.
    frames = np.arange(len(env), dtype=np.float64)
    best = (-1.0, float(k), 0.0)
    for period in np.linspace(k - 1.0, k + 1.0, 81):  # the lag k is a whole frame; the beat is not
        n_beats = int((len(env) - 1) // period)
        if n_beats < 4:
            continue
        idx = np.arange(n_beats) * period
        for ph in np.arange(0.0, period, 0.25):
            total = float(np.interp(idx + ph, frames, env).mean())
            if total > best[0]:
                best = (total, period, ph)
    _, period, phase = best
    bpm = 60 * fps / period
    offset_s = ((phase + 1) * HOP + 1024) / SR_A  # flux[m] is the rise into frame m+1; frame centre
    offset_s %= 60.0 / bpm
    if 60.0 / bpm - offset_s < 0.025:  # a hair before the next beat is the same grid as one at 0
        offset_s = 0.0
    return {"bpm": round(float(bpm), 2), "offset_s": round(float(offset_s), 4),
            "confidence": round(float(max(0.0, ac[k])), 3)}
