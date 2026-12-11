"""StreamVC model tests: shapes, causality, streaming == offline, Yin accuracy."""

import math

import pytest
import torch

from models.pitch import PitchEnergy
from models.streaming import streaming
from models.streamvc import HOP, StreamVC

SMALL = {
    "v1": dict(content_channels=8, speaker_channels=4, decoder_channels=4),
    "v2": dict(
        architecture="v2",
        content_channels=32,
        speaker_channels=16,
        speaker_dim=16,
        decoder_channels=16,
        encoder_blocks=2,
        decoder_blocks=2,
    ),
}
ARCHS = pytest.mark.parametrize("arch", ["v1", "v2"])


def small_model(arch: str = "v1", **kw) -> StreamVC:
    torch.manual_seed(0)
    return StreamVC(**SMALL[arch], **kw).eval()


def speech_like(seconds: float, sr: int = 16000, seed: int = 0) -> torch.Tensor:
    """Gliding harmonic tone with silence and noise: exercises voiced and unvoiced paths."""
    g = torch.Generator().manual_seed(seed)
    n = int(seconds * sr)
    t = torch.arange(n) / sr
    f0 = 120 + 60 * torch.sin(2 * math.pi * 0.7 * t)
    phase = 2 * math.pi * torch.cumsum(f0, 0) / sr
    wav = torch.stack([torch.sin(k * phase) / k for k in range(1, 6)]).sum(0) * 0.2
    wav[n // 3 : n // 2] = 0.01 * torch.randn(n // 2 - n // 3, generator=g)
    return wav


@ARCHS
def test_shapes_and_alignment(arch):
    model = small_model(arch)
    wav = speech_like(1.0)[None].repeat(2, 1)
    spk = model.speaker_embedding(wav, torch.tensor([16000, 8000]))
    out, logits = model(wav, spk)
    assert out.shape == wav.shape
    assert logits.shape == (2, 16000 // HOP, 100)
    assert model.latency_ms == pytest.approx(60.0)
    conv = model.convert(speech_like(0.77)[None], spk[:1])
    assert conv.shape == (1, int(0.77 * 16000))


@ARCHS
def test_causality(arch):
    """Changing input after sample n never changes output before sample n."""
    model = small_model(arch)
    wav = speech_like(1.0)[None]
    spk = model.speaker_embedding(wav)
    base, base_logits = model(wav, spk, whitening="running")
    cut = 9600  # frame boundary
    changed = wav.clone()
    changed[:, cut:] = torch.randn(1, wav.shape[1] - cut)
    out, logits = model(changed, spk, whitening="running")
    assert torch.allclose(out[:, :cut], base[:, :cut], atol=1e-6)
    assert torch.allclose(
        logits[:, : cut // HOP], base_logits[:, : cut // HOP], atol=1e-6
    )
    assert not torch.allclose(out[:, cut:], base[:, cut:])


@ARCHS
@pytest.mark.parametrize("chunk_frames", [1, 3])
def test_streaming_matches_offline(arch, chunk_frames):
    model = small_model(arch)
    wav = speech_like(1.2)[None].repeat(2, 1)
    wav[1] *= 0.5
    spk = model.speaker_embedding(wav)
    with torch.no_grad():
        offline, _ = model(wav, spk, whitening="running")
        chunk = chunk_frames * HOP
        pieces = []
        with streaming(model):
            for start in range(0, wav.shape[1], chunk):
                pieces.append(model(wav[:, start : start + chunk], spk)[0])
    online = torch.cat(pieces, dim=-1)
    assert online.shape == offline.shape
    assert (online - offline).abs().max() < 1e-5


def test_yin_finds_f0():
    pitch = PitchEnergy()
    sr = 16000
    for f0 in (90.0, 150.0, 220.0, 400.0):
        t = torch.arange(sr) / sr
        wav = 0.3 * torch.stack(
            [torch.sin(2 * math.pi * k * f0 * t) / k for k in (1, 2, 3)]
        ).sum(0)
        frames = torch.nn.functional.pad(wav, (640, 0)).unfold(0, 960, 320)[5:]
        est, cmnd, unvoiced = pitch.yin(frames)
        assert unvoiced.max() == 0
        assert (est - f0).abs().max() / f0 < 0.01, (f0, est[:3])
    # Silence and white noise are unvoiced.
    _, _, unvoiced = pitch.yin(torch.zeros(4, 960))
    assert unvoiced.min() == 1
    noise = torch.randn(20, 960, generator=torch.Generator().manual_seed(0))
    _, _, unvoiced = pitch.yin(noise)
    assert unvoiced[:, 0].mean() > 0.9


def test_whitening_removes_pitch_level():
    """Same melody one octave apart -> same whitened f0 (only intonation is kept)."""
    pitch = PitchEnergy()
    sr = 16000
    t = torch.arange(2 * sr) / sr
    contour = 1 + 0.1 * torch.sin(2 * math.pi * 1.5 * t)

    def tone(base):
        phase = 2 * math.pi * torch.cumsum(base * contour, 0) / sr
        return 0.3 * (torch.sin(phase) + 0.5 * torch.sin(2 * phase))

    low = pitch(tone(110.0)[None])
    high = pitch(tone(220.0)[None])
    assert (low[0, 1, 3:] - high[0, 1, 3:]).abs().max() < 0.15
    assert low[0, 1].abs().max() > 0.5  # the contour is still there


def test_v2_latency_budget():
    """The iSTFT overlap must fit in the lookahead (latency stays 60 ms)."""
    with pytest.raises(ValueError):
        small_model("v2", lookahead=0)
    assert small_model("v2", lookahead=1).latency_ms == pytest.approx(40.0)


def test_adamw_groups_and_cosine_schedule():
    from models.lightning_module import StreamVCModule

    module = StreamVCModule(
        **SMALL["v2"],
        wave_scales=0,
        stft_ffts=(),
        mpd_periods=(2, 3),
        mrd_ffts=(256,),
        optimizer="adamw",
        weight_decay=0.01,
        lr_schedule="cosine",
        warmup_batches=10,
        lr_decay_batches=110,
        lr_min_ratio=0.1,
    )
    optimizers, _ = module.configure_optimizers()
    opt_g, opt_d = optimizers  # type: ignore[misc]
    for opt in (opt_g, opt_d):
        assert isinstance(opt, torch.optim.AdamW)
        decay, no_decay = opt.param_groups
        assert decay["weight_decay"] == 0.01 and no_decay["weight_decay"] == 0.0
        assert all(p.ndim > 1 for p in decay["params"])
    assert module._lr_factor(0) == pytest.approx(0.1)
    assert module._lr_factor(10) == pytest.approx(1.0)
    assert module._lr_factor(110) == pytest.approx(0.1)
    wav = speech_like(0.64)[None].repeat(2, 1)
    outs = module.discriminator(wav)
    assert len(outs) == 3 and all(torch.isfinite(o[0]).all() for o in outs)
