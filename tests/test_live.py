"""Live conversion plumbing without a sound card (sounddevice is mocked)."""

import threading
import time
import types

import numpy as np
import pytest
import torch

from utils.live import StreamResampler
from utils.resample import resample


@pytest.mark.parametrize(
    "rates", [(48000, 16000), (16000, 48000), (44100, 16000), (16000, 16000)]
)
def test_stream_resampler_matches_offline(rates):
    a, b = rates
    rng = np.random.default_rng(0)
    x = rng.standard_normal(20000).astype(np.float32)
    r = StreamResampler(a, b)
    outs, i = [], 0
    while i < len(x):
        n = int(rng.integers(1, 900))
        outs.append(r.push(x[i : i + n]))
        i += n
    y = np.concatenate(outs)
    ref = resample(torch.from_numpy(x), a, b).numpy()
    assert len(ref) - len(y) <= r.delay * b // a + 2
    assert np.abs(y - ref[: len(y)]).max() < 1e-5


class FakeStream:
    """Calls the callback from a thread like PortAudio, at 10x real time."""

    def __init__(self, samplerate, blocksize, callback, **_):
        self.rate, self.block, self.callback = samplerate, blocksize, callback
        self.latency = (0.01, 0.01)
        self.active = False

    def start(self):
        self.active = True

        def run():
            t = 0
            status = types.SimpleNamespace(input_overflow=False, output_underflow=False)
            while self.active:
                n = np.arange(t, t + self.block) / self.rate
                mic = (0.3 * np.sin(2 * np.pi * 150 * n)).astype(np.float32)[:, None]
                out = np.zeros((self.block, 1), np.float32)
                self.callback(mic, out, self.block, None, status)
                t += self.block
                time.sleep(self.block / self.rate / 10)

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def stop(self):
        self.active = False
        self.thread.join()

    def close(self):
        pass


def test_live_session_converts(monkeypatch, tmp_path):
    sd = pytest.importorskip("sounddevice")
    from models.streamvc import StreamVC
    from utils.inference import StreamVCEngine
    from utils.live import LiveSession

    torch.manual_seed(0)
    model = StreamVC(content_channels=8, speaker_channels=4, decoder_channels=4)
    ckpt = tmp_path / "gen.pt"
    hp = dict(content_channels=8, speaker_channels=4, decoder_channels=4)
    torch.save(
        {
            "hyper_parameters": hp,
            "state_dict": {f"model.{k}": v for k, v in model.state_dict().items()},
        },
        ckpt,
    )
    engine = StreamVCEngine(str(ckpt), device="cpu")

    info = {"name": "fake", "default_samplerate": 48000.0}
    monkeypatch.setattr(sd, "query_devices", lambda *a, **k: info)
    monkeypatch.setattr(sd, "Stream", FakeStream)
    session = LiveSession(engine, torch.randn(32000) * 0.1, chunk_frames=2)
    assert session.rate == 48000 and session.block == 1920
    for _ in range(100):
        time.sleep(0.05)
        if session.blocks >= 20:
            break
    status = session.status()
    session.stop()
    assert status["error"] is None
    assert status["blocks"] >= 20
    assert status["out_level"] > 0  # converted audio reached the speaker side
    assert status["latency_ms"] > 60
