"""Compressed and container formats (MP4/AAC, MP3) upload and decode to the same length."""
import io

import av
import numpy as np
from fastapi.testclient import TestClient

from conftest import SR, stereo, tone
from daw.api import app

client = TestClient(app)


def encode(audio: np.ndarray, fmt: str, codec: str) -> bytes:
    buf = io.BytesIO()
    with av.open(buf, "w", format=fmt) as c:
        s = c.add_stream(codec, rate=SR, layout="stereo")
        frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(audio.T), format="fltp", layout="stereo")
        frame.sample_rate = SR
        for pkt in s.encode(frame):
            c.mux(pkt)
        for pkt in s.encode(None):
            c.mux(pkt)
    return buf.getvalue()


def test_mp4_and_mp3_upload():
    x = stereo(tone(440, SR * 3, 0.3))
    pid = client.post("/api/projects", json={"name": "formats"}).json()["id"]
    files = [("files", ("vocal take.mp4", encode(x, "mp4", "aac"), "video/mp4")),
             ("files", ("bass.mp3", encode(x, "mp3", "mp3"), "audio/mpeg"))]
    r = client.post(f"/api/projects/{pid}/tracks", files=files)
    assert r.status_code == 200, r.text
    tracks = r.json()["project"]["tracks"]
    assert [t["role"] for t in tracks] == ["lead_vocal", "bass"]
    for t in tracks:  # encoder padding may add a few ms, never seconds
        assert abs(t["duration_s"] - 3.0) < 0.1, t["duration_s"]


def test_unreadable_file_is_a_clear_error():
    pid = client.post("/api/projects", json={"name": "bad"}).json()["id"]
    r = client.post(f"/api/projects/{pid}/tracks", files=[("files", ("notes.mp4", b"not media at all", "video/mp4"))])
    assert r.status_code == 400 and "could not read notes.mp4" in r.json()["detail"]
