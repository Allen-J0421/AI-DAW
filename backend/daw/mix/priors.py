"""Balance priors: how loud each role sits relative to the rest of the mix in real mixes.

Offline script. For every song with stems that sum to the released mix, measure
    rel_level(stem) = LUFS(stem) - LUFS(mix - stem)
(integrated loudness, which gates out silence), then store the median and
25th–75th percentile per role in daw/data/priors.json.

MUSDB stems map to roles: vocals → lead_vocal, drums → drums, bass → bass.
"other" is a catch-all of every remaining instrument, so it is not used.
Roles without measured data fall back to the defaults in rules.py.

Usage (from app/backend):
    ../../.venv/bin/python -m daw.mix.priors --root ../../datasets/musdb18hq          # MUSDB18-HQ (wav)
    ../../.venv/bin/python -m daw.mix.priors --root ../../datasets/MUSDB18-7 --stems  # 7 s previews (.stem.mp4)
    --exclude "Song A,Song B"  keeps evaluation songs out of the priors
"""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np

from .. import config
from ..audio import dsp

STEM_ROLES = {"vocals": "lead_vocal", "drums": "drums", "bass": "bass"}
STEM_NAMES = ["vocals", "drums", "bass", "other"]


def _iter_wav_songs(root: Path):
    import soundfile as sf
    for split in ("train", "test"):
        d = root / split
        if not d.exists():
            continue
        for song in sorted(p for p in d.iterdir() if p.is_dir()):
            stems = {}
            for name in STEM_NAMES:
                f = song / f"{name}.wav"
                if f.exists():
                    audio, sr = sf.read(str(f), dtype="float32", always_2d=True)
                    stems[name] = audio
            if len(stems) == 4:
                yield song.name, stems, sr


def _iter_stem_songs(root: Path):
    import musdb
    db = musdb.DB(root=str(root), subsets=["train", "test"], is_wav=False)
    for track in db.tracks:
        stems = {name: track.targets[name].audio.astype(np.float32) for name in STEM_NAMES}
        yield track.name, stems, track.rate


def measure(root: Path, stem_files: bool, exclude: set[str]) -> dict:
    values: dict[str, list[float]] = {r: [] for r in STEM_ROLES.values()}
    songs = 0
    it = _iter_stem_songs(root) if stem_files else _iter_wav_songs(root)
    for name, stems, sr in it:
        if name in exclude:
            continue
        songs += 1
        total = sum(stems.values())
        for stem_name, role in STEM_ROLES.items():
            stem = stems[stem_name]
            rest = total - stem
            ls, lr = dsp.integrated_lufs(stem, sr), dsp.integrated_lufs(rest, sr)
            if np.isfinite(ls) and np.isfinite(lr):
                values[role].append(ls - lr)
        if songs % 10 == 0:
            print(f"  {songs} songs measured")
    out = {}
    for role, v in values.items():
        if len(v) >= 5:
            a = np.array(v)
            out[role] = {"median": round(float(np.median(a)), 2), "p25": round(float(np.percentile(a, 25)), 2),
                         "p75": round(float(np.percentile(a, 75)), 2), "n": len(v), "source": "measured"}
    return {"dataset": root.name, "songs": songs, "date": date.today().isoformat(),
            "definition": "LUFS(stem) - LUFS(mix - stem), integrated loudness", "roles": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--stems", action="store_true", help="dataset is .stem.mp4 (MUSDB18 / MUSDB18-7)")
    ap.add_argument("--exclude", default="", help="comma-separated song names to leave out")
    ap.add_argument("--out", type=Path, default=config.PRIORS_PATH)
    args = ap.parse_args()
    exclude = {s.strip() for s in args.exclude.split(",") if s.strip()}
    result = measure(args.root, args.stems, exclude)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
