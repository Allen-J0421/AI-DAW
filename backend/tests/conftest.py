import io
import os
import tempfile

import numpy as np
import pytest
import soundfile as sf

os.environ["DAW_PROJECTS_DIR"] = tempfile.mkdtemp(prefix="daw_test_projects_")
# Tests run the rules-only path. Set the keys to empty rather than removing them:
# daw.config loads app/.env with setdefault, which would otherwise restore a real key.
os.environ["GEMINI_API_KEY"] = ""
os.environ["GOOGLE_API_KEY"] = ""

SR = 44100


def pink(n, seed=0):
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    spec[1:] /= np.sqrt(f[1:])
    x = np.fft.irfft(spec, n)
    return (x / np.max(np.abs(x)) * 0.3).astype(np.float32)


def tone(freq, n, amp=0.3):
    t = np.arange(n) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def stereo(x):
    return np.stack([x, x], axis=1)


def wav_bytes(audio):
    buf = io.BytesIO()
    sf.write(buf, audio, SR, format="WAV", subtype="FLOAT")
    return buf.getvalue()


def synthetic_song(seconds=6.0):
    """Five stems with deliberate clashes: a 'vocal' with mid content and bursts of hiss
    (sibilance), a guitar overlapping the vocal's mids, bass, drums-like noise bursts, a pad."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(1)
    vocal = tone(220, n, 0.2) + tone(440, n, 0.1) + tone(1800, n, 0.08) + tone(3000, n, 0.05)
    env = (np.sin(2 * np.pi * 0.5 * t) > 0).astype(np.float32) * 0.8 + 0.2
    vocal *= env
    hiss = rng.standard_normal(n).astype(np.float32) * 0.15
    bursts = ((t % 1.0) < 0.06).astype(np.float32)
    from scipy import signal
    hiss = signal.sosfilt(signal.butter(4, 5500, "highpass", fs=SR, output="sos"), hiss).astype(np.float32) * bursts
    vocal = vocal + hiss + 0.01 * rng.standard_normal(n).astype(np.float32)
    guitar = tone(440, n, 0.25) + tone(880, n, 0.15) + tone(1800, n, 0.12) + 0.02 * pink(n, 2)
    from scipy import signal as _sig
    body = _sig.sosfilt(_sig.butter(4, 300, "lowpass", fs=SR, output="sos"), pink(n, 5)).astype(np.float32)
    bass = tone(55, n, 0.3) + tone(110, n, 0.15) + body * 0.8
    drums = pink(n, 3) * ((t % 0.5) < 0.08).astype(np.float32) * 2.0
    pad = tone(330, n, 0.1) + tone(660, n, 0.05) + 0.03 * pink(n, 4)
    return {"lead_vocal.wav": stereo(vocal), "electric_guitar.wav": stereo(guitar), "bass.wav": stereo(bass),
            "drums.wav": stereo(drums), "synth_pad.wav": stereo(pad)}


@pytest.fixture
def song():
    return synthetic_song()
