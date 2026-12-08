"""Rendering: a track's chain → audio, and the mixdown.

Chain order: high-pass → EQ → compressor → de-esser → gain → pan. A post-fader
send feeds one shared reverb return. Analysis and playback both use this code,
so what the AI measures is what the user hears.
"""
import numpy as np
import pedalboard as pb

from . import dsp

REVERB_PREDELAY_S = 0.02


def render_chain(audio: np.ndarray, chain: dict, sr: int) -> np.ndarray:
    """Process a track through its chain at unity gain, centred (used for analysis)."""
    x = dsp.apply_sos(audio, dsp.chain_filter_sos(chain, sr))
    comp = chain.get("compressor", {})
    if comp.get("enabled"):
        c = pb.Compressor(threshold_db=comp["threshold_db"], ratio=comp["ratio"],
                          attack_ms=comp["attack_ms"], release_ms=comp["release_ms"])
        x = c(np.ascontiguousarray(x.T), sr).T * dsp.db_to_lin(comp.get("makeup_db", 0.0))
    de = chain.get("deesser", {})
    if de.get("enabled"):
        x = dsp.deesser(x, sr, de["freq"], de["threshold_db"], de["ratio"])
    return np.ascontiguousarray(x, dtype=np.float32)


def place(processed: np.ndarray, track: dict) -> tuple[np.ndarray, np.ndarray]:
    """Apply fader and pan; return (dry, send)."""
    g = float(dsp.db_to_lin(track["gain_db"]))
    gl, gr = dsp.pan_gains(track["pan"])
    dry = processed * g
    dry = np.stack([dry[:, 0] * gl, dry[:, 1] * gr], axis=1)
    return dry, dry * float(track["reverb_send"])


def mixdown(items: list[tuple[np.ndarray, dict]], sr: int) -> np.ndarray:
    """items: (processed_audio, track). Returns the raw master bus (no normalisation)."""
    live = [(a, t) for a, t in items if not t.get("mute")]
    if not live:
        return np.zeros((sr, 2), dtype=np.float32)
    n = max(a.shape[0] for a, _ in live)
    bus = np.zeros((n, 2), dtype=np.float32)
    send = np.zeros((n, 2), dtype=np.float32)
    for audio, track in live:
        dry, s = place(audio, track)
        bus[: dry.shape[0]] += dry
        send[: s.shape[0]] += s
    if np.any(send):
        bus += reverb_board()(np.ascontiguousarray(send.T), sr).T
    return bus


def reverb_board() -> pb.Pedalboard:
    """The shared reverb return (linear and time-invariant, so it is exactly an impulse response)."""
    return pb.Pedalboard([
        pb.Delay(delay_seconds=REVERB_PREDELAY_S, feedback=0.0, mix=1.0),
        pb.Reverb(room_size=0.45, damping=0.5, wet_level=1.0, dry_level=0.0, width=1.0),
    ])


def reverb_ir(sr: int, seconds: float = 4.0) -> np.ndarray:
    """True-stereo impulse response (n, 4): L→L, L→R, R→L, R→R, the channel order the
    Web Audio ConvolverNode expects, so browser monitoring uses the same reverb as the render."""
    n = int(seconds * sr)
    out = []
    for ch in (0, 1):
        imp = np.zeros((2, n), dtype=np.float32)
        imp[ch, 0] = 1.0
        out.append(reverb_board()(imp, sr))
    return np.stack([out[0][0], out[0][1], out[1][0], out[1][1]], axis=1).astype(np.float32)


def finalize(master: np.ndarray, sr: int, target_lufs: float, ceiling_dbtp: float) -> tuple[np.ndarray, dict]:
    """Normalise to target loudness and limit to the ceiling. Returns (audio, report)."""
    lufs = dsp.integrated_lufs(master, sr)
    gain = (target_lufs - lufs) if np.isfinite(lufs) else 0.0
    out = master * float(dsp.db_to_lin(gain))
    ceiling = ceiling_dbtp - 0.3  # sample-peak margin for inter-sample overs
    for _ in range(3):
        out = dsp.limiter(out, sr, ceiling_db=ceiling)
        tp = dsp.true_peak_dbtp(out)
        if tp <= ceiling_dbtp:
            break
        ceiling -= (tp - ceiling_dbtp) + 0.1
    final_lufs = dsp.integrated_lufs(out, sr)
    return out, {"input_lufs": round(lufs, 2) if np.isfinite(lufs) else None, "gain_db": round(gain, 2),
                 "lufs": round(final_lufs, 2) if np.isfinite(final_lufs) else None,
                 "true_peak_dbtp": round(dsp.true_peak_dbtp(out), 2)}
