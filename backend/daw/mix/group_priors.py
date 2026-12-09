"""Group balance rules learned from real mixes (Experiment 2).

Offline script. Engineers balance a handful of groups (vocals, drums, bass, guitars, keys) rather than
every track against everything else. For every training song in AlbumDB, add up the engineer's processed
stems of each group (stems_mixed_dry: the processed stems without reverb and other time-based effects) and
measure each group's integrated loudness against the lead vocal:

    offset(group) = LUFS(sum of the group's stems) - LUFS(lead vocal)

Measuring every group against one anchor keeps the numbers the same whatever other groups a song has and
however many tracks are in each group. The median and 25th-75th percentile per group across songs go to
daw/data/group_priors.json. No reference song is used when mixing: the app only uses these numbers.

Usage (from app/backend):
    ../../.venv/bin/python -m daw.mix.group_priors --exclude "01 Extraordinary,04 Magistrates"
"""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import soundfile as sf

from .. import config
from ..audio import dsp

GROUP_OF_ROLE = {
    "lead_vocal": "lead_vocal", "backing_vocal": "backing_vocals",
    "kick": "kick", "snare": "snare", "overheads": "cymbals", "drums": "drums_other",
    "bass": "bass", "electric_guitar": "guitars", "acoustic_guitar": "guitars",
    "keys": "keys", "synth_pad": "keys", "synth_lead": "keys",
    "strings": "strings", "other": "other",
}
GROUP_LABELS = {
    "lead_vocal": "lead vocal", "backing_vocals": "backing vocals", "kick": "kick", "snare": "snare",
    "cymbals": "overheads / cymbals", "drums_other": "other drums and percussion", "bass": "bass",
    "guitars": "guitars", "keys": "keys and synths", "strings": "strings", "other": "other parts",
}
ANCHOR = "lead_vocal"


def stem_role(stem: str) -> str:
    """AlbumDB stem name -> role. The same mapping the evals use to confirm roles from stem names."""
    s = stem.lower()
    if s.startswith("vox_lead"):
        return "lead_vocal"
    if s.startswith("vox_"):
        return "backing_vocal"
    if s.startswith("drums_kick"):
        return "kick"
    if s.startswith("drums_snare"):
        return "snare"
    if s.startswith("drums_overheads"):
        return "overheads"
    if s.startswith(("drums_", "perc_")):
        return "drums"
    if s.startswith("bass"):
        return "bass"
    if s.startswith(("guitar_acoustic", "ukelele")):
        return "acoustic_guitar"
    if s.startswith("guitar_"):
        return "electric_guitar"
    if s.startswith("keys_synth_solo"):
        return "synth_lead"
    if s.startswith("keys_"):
        return "keys"
    return "other"


def song_offsets(song_dir: Path) -> dict[str, float]:
    buses: dict[str, np.ndarray] = {}
    sr = None
    for wav in sorted(song_dir.glob("*.wav")):
        audio, rate = sf.read(wav, dtype="float32", always_2d=True)
        sr = sr or rate
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        g = GROUP_OF_ROLE[stem_role(wav.stem)]
        bus = buses.get(g)
        if bus is None:
            buses[g] = audio[:, :2].copy()
        else:
            n = max(len(bus), len(audio))
            out = np.zeros((n, 2), dtype=np.float32)
            out[: len(bus)] += bus
            out[: len(audio)] += audio[:, :2]
            buses[g] = out
    levels = {g: dsp.integrated_lufs(a, sr) for g, a in buses.items()}
    levels = {g: float(v) for g, v in levels.items() if np.isfinite(v)}
    if ANCHOR not in levels:
        return {}
    return {g: round(v - levels[ANCHOR], 2) for g, v in levels.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(config.DATASETS_DIR / "albumdb" / "stems_mixed_dry"))
    ap.add_argument("--exclude", default="", help="comma-separated song folders kept out (the test songs)")
    args = ap.parse_args()
    exclude = {s.strip() for s in args.exclude.split(",") if s.strip()}
    per_song = {}
    for song in sorted(p for p in Path(args.root).iterdir() if p.is_dir() and p.name not in exclude):
        per_song[song.name] = song_offsets(song)
        print(song.name, per_song[song.name], flush=True)
    groups = {}
    for g in GROUP_LABELS:
        vals = np.array([o[g] for o in per_song.values() if g in o])
        if g == ANCHOR or len(vals) == 0:
            continue
        groups[g] = {"median": round(float(np.median(vals)), 2), "p25": round(float(np.percentile(vals, 25)), 2),
                     "p75": round(float(np.percentile(vals, 75)), 2), "n": int(len(vals))}
    out = {"dataset": "AlbumDB stems_mixed_dry", "songs": sorted(per_song), "excluded": sorted(exclude),
           "date": date.today().isoformat(), "anchor": ANCHOR,
           "definition": "LUFS(sum of the group's processed stems) - LUFS(lead vocal), integrated loudness",
           "groups": groups, "per_song": per_song}
    path = config.DATA_DIR / "group_priors.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
