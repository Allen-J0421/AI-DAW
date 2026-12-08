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
        sf.write(str(target), audio, config.SR, subtype="FLOAT")
    n = sf.info(str(target)).frames
    return h, n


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
