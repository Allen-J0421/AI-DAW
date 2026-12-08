"""Masking between tracks, per band, over time (layer 1: measurement only).

For a target track T and a masker M in band b, on every frame where T is active
in that band we take the margin M_b - T_b (dB). A margin of -6 dB or less counts
as no masking, +6 dB or more as full masking (linear in between). The score is
the mean over T's active frames, weighted by how much of T's energy sits in the band.
"""
import numpy as np

from .analysis import BAND_LABELS, BANDS


def _pad(frames: np.ndarray, n: int) -> np.ndarray:
    if frames.shape[0] >= n:
        return frames[:n]
    pad = np.full((n - frames.shape[0], frames.shape[1]), -120.0, dtype=frames.dtype)
    return np.vstack([frames, pad])


def masking_matrix(frames: dict[str, np.ndarray], band_share: dict[str, list[float]]) -> list[dict]:
    """frames: track_id -> (n_frames, n_bands) dB (gain applied). Returns one entry per ordered
    pair and band with a non-trivial score: {target, masker, band, score, active_pct, margin_db}."""
    ids = list(frames)
    if len(ids) < 2:
        return []
    n = max(f.shape[0] for f in frames.values())
    F = {k: _pad(v, n) for k, v in frames.items()}
    out = []
    for t in ids:
        T = F[t]
        tmax = T.max(axis=0)
        for b in range(len(BANDS)):
            importance = float(np.clip((band_share[t][b] + 20.0) / 14.0, 0.0, 1.0))
            if importance <= 0:
                continue
            active = T[:, b] > max(tmax[b] - 30.0, -90.0)
            if active.sum() < 3:
                continue
            for m in ids:
                if m == t:
                    continue
                margin = F[m][active, b] - T[active, b]
                contrib = np.clip((margin + 6.0) / 12.0, 0.0, 1.0)
                score = float(contrib.mean()) * importance * float(active.mean() ** 0.5)
                if score < 0.05:
                    continue
                out.append({"target": t, "masker": m, "band": b, "band_label": BAND_LABELS[b],
                            "score": round(score, 3), "active_pct": round(100 * float(active.mean()), 1),
                            "margin_db": round(float(np.median(margin)), 1),
                            "masked_pct": round(100 * float((margin > 0).mean()), 1)})
    return out
