"""Live voice conversion: sound card input -> StreamVC -> sound card output.

Used by realtime.py (command line) and the web UI (Live card). Sound cards
usually run at 44.1 / 48 kHz, so the stream is opened at the devices' own
rate and resampled to and from the model's 16 kHz with a streaming
resampler (sinc, < 1 ms of extra delay).

Threads:
* the PortAudio callback only moves samples: it queues the microphone block
  and plays whatever converted audio is ready (silence and an "underrun"
  count when the converter falls behind),
* a worker thread runs the converter on every block.

Latency (reported in `status()`): model latency (frame + lookahead, 60 ms)
+ one block of buffering + compute time + the sound card buffers.
"""

from __future__ import annotations

import math
import queue
import threading
import time
from collections import deque

import numpy as np
import torch

from utils.inference import RealtimeConverter, StreamVCEngine
from utils.resample import _sinc_kernel, resample

LOWPASS_WIDTH, ROLLOFF = 6, 0.99  # same filter as utils.resample.resample


class StreamResampler:
    """Chunk-by-chunk version of `utils.resample.resample`.

    Keeps the input samples the filter still needs and only emits output
    samples whose full filter window has arrived, so concatenated outputs
    equal one offline resample, delayed by `delay` input samples.
    """

    def __init__(self, orig_sr: int, new_sr: int) -> None:
        self.identity = orig_sr == new_sr
        g = math.gcd(orig_sr, new_sr)
        self.orig, self.new = orig_sr // g, new_sr // g
        if not self.identity:
            _, self.width = _sinc_kernel(self.orig, self.new, LOWPASS_WIDTH, ROLLOFF)
        else:
            self.width = 0
        self.orig_sr, self.new_sr = orig_sr, new_sr
        self.buffer = np.zeros(0, np.float32)
        self.start = 0  # global input index of buffer[0], a multiple of `orig`
        self.emitted = 0  # output samples produced so far

    @property
    def delay(self) -> int:
        """Input samples between a sample arriving and its output."""
        return 0 if self.identity else self.width + self.orig

    def push(self, x: np.ndarray) -> np.ndarray:
        if self.identity:
            return x.astype(np.float32, copy=False)
        self.buffer = np.concatenate([self.buffer, x.astype(np.float32, copy=False)])
        end = self.start + len(self.buffer)
        # Output j needs input up to j * orig / new + width + orig.
        ready = max(0, ((end - self.width - self.orig) * self.new) // self.orig)
        if ready <= self.emitted:
            return np.zeros(0, np.float32)
        # Left padding of resample() supplies zeros before the buffer; the
        # buffer keeps `width` real samples of history, so only outputs at or
        # after start + width are exact (all earlier ones were emitted).
        y = resample(
            torch.from_numpy(self.buffer),
            self.orig_sr,
            self.new_sr,
            LOWPASS_WIDTH,
            ROLLOFF,
        ).numpy()
        first = self.start * self.new // self.orig
        out = y[self.emitted - first : ready - first]
        self.emitted = ready
        # Drop input no later output needs (keep `width` + one block of history).
        keep_from = (ready * self.orig // self.new) - self.width - self.orig
        drop = max(0, (keep_from - self.start) // self.orig * self.orig)
        if drop:
            self.buffer = self.buffer[drop:]
            self.start += drop
        return out


def list_devices() -> dict:
    """Input / output devices of the default host API for the UI."""
    import sounddevice as sd

    devices = sd.query_devices()
    apis = sd.query_hostapis()
    out = {"inputs": [], "outputs": [], "default": list(sd.default.device)}
    for index, d in enumerate(devices):
        item = {
            "index": index,
            "name": d["name"],
            "api": apis[d["hostapi"]]["name"],
            "rate": int(d["default_samplerate"]),
        }
        if d["max_input_channels"] > 0:
            out["inputs"].append(item)
        if d["max_output_channels"] > 0:
            out["outputs"].append(item)
    return out


class LiveSession:
    """One running microphone -> speaker conversion."""

    def __init__(
        self,
        engine: StreamVCEngine,
        reference: torch.Tensor,
        input_device: int | None = None,
        output_device: int | None = None,
        chunk_frames: int = 2,
        passthrough: bool = False,
    ) -> None:
        import sounddevice as sd

        self.engine = engine
        self.chunk_frames = chunk_frames
        self.passthrough = passthrough  # monitor the microphone unconverted
        in_info = sd.query_devices(input_device, "input")
        out_info = sd.query_devices(output_device, "output")
        rate = int(out_info["default_samplerate"])
        if int(in_info["default_samplerate"]) != rate:
            try:  # one rate for both directions
                sd.check_input_settings(input_device, samplerate=rate, channels=1)
            except Exception:  # noqa: BLE001 - fall back to the input's rate
                rate = int(in_info["default_samplerate"])
        self.rate = rate
        self.block = int(round(chunk_frames * engine.hop * rate / engine.sample_rate))
        self.devices = (in_info["name"], out_info["name"])

        self.converter = RealtimeConverter(engine, reference)
        self.to_model = StreamResampler(rate, engine.sample_rate)
        self.to_device = StreamResampler(engine.sample_rate, rate)
        self.inbox: queue.Queue[np.ndarray | None] = queue.Queue()
        self.outbox: deque[np.ndarray] = deque()
        self.out_lock = threading.Lock()
        self.pending_out = 0
        # Start with one block of silence so the first conversion has time to run.
        self.outbox.append(np.zeros(self.block, np.float32))
        self.pending_out = self.block

        self.compute_ms: deque[float] = deque(maxlen=500)
        self.underruns = 0
        self.overflows = 0
        self.blocks = 0
        self.in_level = 0.0
        self.out_level = 0.0
        self.error: str | None = None
        self.started = time.time()
        self.running = True

        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()
        self.stream = sd.Stream(
            samplerate=rate,
            blocksize=self.block,
            channels=1,
            dtype="float32",
            device=(input_device, output_device),
            callback=self._callback,
            latency="low",
        )
        self.stream.start()

    # ---------------------------------------------------------- audio thread
    def _callback(self, indata, outdata, frames, time_info, status) -> None:
        if status.input_overflow or status.output_underflow:
            self.overflows += 1
        mic = indata[:, 0].copy()
        # Peak since the last status() call, so the meters do not flicker.
        self.in_level = max(self.in_level, float(np.abs(mic).max(initial=0.0)))
        self.inbox.put(mic)
        filled = 0
        with self.out_lock:
            while filled < frames and self.outbox:
                piece = self.outbox[0]
                n = min(frames - filled, len(piece))
                outdata[filled : filled + n, 0] = piece[:n]
                filled += n
                if n == len(piece):
                    self.outbox.popleft()
                else:
                    self.outbox[0] = piece[n:]
            self.pending_out -= filled
        if filled < frames:
            outdata[filled:, 0] = 0
            if self.blocks > 2:
                self.underruns += 1
        self.out_level = max(
            self.out_level, float(np.abs(outdata[:, 0]).max(initial=0.0))
        )

    # --------------------------------------------------------- worker thread
    def _work(self) -> None:
        torch.set_num_threads(min(8, torch.get_num_threads()))
        try:
            while self.running:
                mic = self.inbox.get()
                if mic is None:
                    break
                t0 = time.perf_counter()
                if self.passthrough:
                    out = mic
                else:
                    x = self.to_model.push(mic)
                    y = self.converter.push(torch.from_numpy(x)).numpy()
                    out = self.to_device.push(y)
                self.compute_ms.append(1000 * (time.perf_counter() - t0))
                self.blocks += 1
                with self.out_lock:
                    # Too far behind (e.g. after a hiccup): drop old audio to
                    # keep the latency bounded.
                    if self.pending_out > 4 * self.block:
                        self.outbox.clear()
                        self.pending_out = 0
                    if len(out):
                        self.outbox.append(out.astype(np.float32, copy=False))
                        self.pending_out += len(out)
        except Exception as exc:  # noqa: BLE001 - reported by status()
            self.error = f"{type(exc).__name__}: {exc}"
            self.running = False

    # -------------------------------------------------------------- control
    def stop(self) -> None:
        self.running = False
        self.inbox.put(None)
        try:
            self.stream.stop()
            self.stream.close()
        finally:
            self.worker.join(timeout=2)
            self.converter.close()

    def status(self) -> dict:
        ms = np.array(self.compute_ms) if self.compute_ms else np.zeros(1)
        block_ms = 1000 * self.block / self.rate
        device_ms = 1000 * (sum(self.stream.latency) if self.stream.active else 0.0)
        resample_ms = 1000 * (
            self.to_model.delay / self.rate
            + self.to_device.delay / self.engine.sample_rate
        )
        p95 = float(np.percentile(ms, 95))
        in_level, out_level = self.in_level, self.out_level
        self.in_level = self.out_level = 0.0
        return {
            "running": self.running,
            "error": self.error,
            "rate": self.rate,
            "devices": self.devices,
            "chunk_ms": round(block_ms, 1),
            "blocks": self.blocks,
            "compute_mean_ms": round(float(ms.mean()), 2),
            "compute_p95_ms": round(p95, 2),
            "rtf": round(float(ms.mean()) / block_ms, 3),
            "underruns": self.underruns,
            "xruns": self.overflows,
            "latency_ms": round(
                self.engine.model.latency_ms + block_ms + p95 + resample_ms + device_ms,
                1,
            ),
            "device_latency_ms": round(device_ms, 1),
            "in_level": round(in_level, 3),
            "out_level": round(out_level, 3),
            "elapsed_s": round(time.time() - self.started, 1),
            "passthrough": self.passthrough,
        }
