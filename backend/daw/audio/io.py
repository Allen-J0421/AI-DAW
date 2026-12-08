"""Loading audio assets. Assets are immutable and stored by content hash."""
import hashlib
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from .. import config


def content_hash(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:16]


def _read_any(path: Path) -> tuple[np.ndarray, int]:
    """WAV/FLAC/AIFF via libsndfile; anything else FFmpeg can open (MP4, M4A, MP3, AAC,
    OGG, video files with a soundtrack) via PyAV, which bundles FFmpeg."""
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return audio, sr
    except sf.LibsndfileError:
        pass
    import av
    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                raise ValueError("the file has no audio track")
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="flt", layout="stereo", rate=config.SR)
            chunks = []
            for frame in container.decode(stream):
                for out in resampler.resample(frame):
                    chunks.append(out.to_ndarray().reshape(-1, 2))
            for out in resampler.resample(None):  # flush
                chunks.append(out.to_ndarray().reshape(-1, 2))
    except av.error.FFmpegError as exc:
        raise ValueError(f"not a readable audio or video file ({exc})") from exc
    if not chunks:
        raise ValueError("the audio track is empty")
    return np.concatenate(chunks).astype(np.float32), config.SR


def decode(path: Path) -> np.ndarray:
    """Read a file as float32 stereo at config.SR."""
    audio, sr = _read_any(path)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    if sr != config.SR:
        g = np.gcd(sr, config.SR)
        audio = signal.resample_poly(audio, config.SR // g, sr // g, axis=0).astype(np.float32)
    return np.ascontiguousarray(audio)


def store_asset(project_dir: Path, filename: str, data: bytes) -> tuple[str, int]:
    """Decode an upload, store it as <hash>.wav (normalised format). Returns (hash, n_samples)."""
    assets = project_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    h = content_hash(data)
    target = assets / f"{h}.wav"
    if not target.exists():
        tmp = assets / f"upload_{h}{Path(filename).suffix.lower() or '.wav'}"
        tmp.write_bytes(data)
        try:
            audio = decode(tmp)
        finally:
            tmp.unlink(missing_ok=True)
        if not len(audio):
            raise ValueError("the audio is empty")
        part = assets / f"{h}.{threading.get_ident()}.part.wav"
        sf.write(str(part), audio, config.SR, subtype="FLOAT")
        part.replace(target)
    n = sf.info(str(target)).frames
    return h, n


def asset_exists(project_dir: Path, asset_hash: str) -> bool:
    return (project_dir / "assets" / f"{asset_hash}.wav").is_file()


# ---------- clips ----------

FADE = 64  # samples (~1.5 ms) of fade at a cut, so an edit point never clicks


def _seamless(a: dict, b: dict, at: int) -> bool:
    """Does clip b continue clip a's audio exactly at timeline position `at`? (e.g. a split)"""
    return (a["asset"] == b["asset"] and a["offset"] - a["start"] == b["offset"] - b["start"]
            and a["env"] == b["env"] == [])


def _env_gain(clip: dict, pos: np.ndarray) -> np.ndarray | None:
    if not clip["env"]:
        return None
    xs = np.array([p for p, _ in clip["env"]], dtype=np.float64)
    db = np.array([g for _, g in clip["env"]], dtype=np.float64)
    return (10.0 ** (np.interp(pos, xs, db) / 20.0)).astype(np.float32)


def compose(project_dir: Path, clips: list[dict]) -> np.ndarray:
    """Render a track's clips to one stereo array: at every moment the topmost unmuted clip
    plays (later in the list = on top), silence where there is none. Where the audio switches
    between clips, or a clip starts or stops mid-recording, both sides get a FADE-sample fade.
    Seamless joins (the two halves of a split) and a file's own start and end are left exact."""
    n = max((c["start"] + c["length"] for c in clips), default=0)
    if not any(not c["mute"] for c in clips):  # nothing audible: a second of silence keeps analysis valid
        return np.zeros((max(n, config.SR), 2), dtype=np.float32)
    out = np.zeros((n, 2), dtype=np.float32)
    owner = np.full(n, -1, dtype=np.int32)
    for i, c in enumerate(clips):
        if not c["mute"]:
            owner[c["start"]:c["start"] + c["length"]] = i
    edges = np.flatnonzero(np.diff(owner)) + 1
    bounds = [0, *edges.tolist(), n]
    runs = [(bounds[k], bounds[k + 1], int(owner[bounds[k]])) for k in range(len(bounds) - 1)]
    for k, (a, b, i) in enumerate(runs):
        if i < 0:
            continue
        c = clips[i]
        src = load_asset(project_dir, c["asset"])
        lo = c["offset"] + (a - c["start"])
        seg = np.zeros((b - a, 2), dtype=np.float32)
        avail = src[lo:lo + (b - a)]
        seg[:len(avail)] = avail
        gain = _env_gain(c, np.arange(a, b, dtype=np.float64) - c["start"])
        if gain is not None:
            seg *= gain[:, None]
        prev = runs[k - 1][2] if k > 0 else -1
        nxt = runs[k + 1][2] if k + 1 < len(runs) else -1
        f = min(FADE, (b - a) // 2)
        if f > 0:
            cut_in = (prev < 0 and lo > 0) or (prev >= 0 and not _seamless(clips[prev], c, a))
            cut_out = ((nxt < 0 and lo + (b - a) < c["asset_len"])
                       or (nxt >= 0 and not _seamless(c, clips[nxt], b)))
            ramp = (np.arange(1, f + 1, dtype=np.float32) / (f + 1))[:, None]
            if cut_in:
                seg[:f] *= ramp
            if cut_out:
                seg[-f:] *= ramp[::-1]
        out[a:b] = seg
    return out


def load_clips(project_dir: Path, key: str, clips: list[dict]) -> np.ndarray:
    """compose(), cached like an asset under the track's source key."""
    return _assets.get(f"{project_dir.name}/{key}", lambda: compose(project_dir, clips))


class _AudioCache:
    """Small in-memory LRU for decoded assets."""

    def __init__(self, max_bytes: int = 1_500_000_000):
        self.max_bytes = max_bytes
        self.items: OrderedDict[str, np.ndarray] = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key: str, loader):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
        value = loader()  # outside the lock: decoding a file can take a while
        with self.lock:
            self.items[key] = value
            while sum(v.nbytes for v in self.items.values()) > self.max_bytes and len(self.items) > 1:
                self.items.popitem(last=False)
        return value

    def drop_prefix(self, prefix: str) -> None:
        with self.lock:
            for key in [k for k in self.items if k.startswith(prefix)]:
                del self.items[key]


_assets = _AudioCache()


def forget_project(pid: str) -> None:
    """Free decoded audio held for a deleted project (keys are '<pid>/<hash>')."""
    _assets.drop_prefix(f"{pid}/")


def load_asset(project_dir: Path, asset_hash: str) -> np.ndarray:
    path = project_dir / "assets" / f"{asset_hash}.wav"
    return _assets.get(f"{project_dir.name}/{asset_hash}",
                       lambda: sf.read(str(path), dtype="float32", always_2d=True)[0])
