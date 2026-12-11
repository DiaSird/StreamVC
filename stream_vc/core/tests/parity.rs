//! Rust inference == Python inference on tiny random-weight models.
//! Fixtures: `python stream_vc/tools/make_fixtures.py`.

use std::path::PathBuf;

use stream_vc_core::model::Model;
use stream_vc_core::pitch::Whitening;
use stream_vc_core::resample::{StreamResampler, resample};
use stream_vc_core::weights::Weights;

fn fixture(arch: &str) -> (Weights, Model) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(format!("tiny_{arch}.safetensors"));
    let weights = Weights::load(&path).unwrap_or_else(|e| panic!("{e:#}"));
    let model = Model::from_weights(&weights).unwrap_or_else(|e| panic!("{e:#}"));
    (weights, model)
}

fn tensor(w: &Weights, name: &str) -> Vec<f32> {
    w.get(name).unwrap_or_else(|e| panic!("{e:#}")).1
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// Max difference ignoring the `skip` worst samples (rare Yin decision flips).
fn robust_diff(a: &[f32], b: &[f32], skip: usize) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    let mut d: Vec<f32> = a.iter().zip(b).map(|(x, y)| (x - y).abs()).collect();
    d.sort_by(f32::total_cmp);
    d[d.len() - 1 - skip.min(d.len() - 1)]
}

fn check(arch: &str) {
    let (w, model) = fixture(arch);
    let source = tensor(&w, "test.source");
    let reference = tensor(&w, "test.reference");

    let spk = model
        .speaker_embedding(&reference)
        .unwrap_or_else(|e| panic!("{e:#}"));
    let d = max_diff(&spk, &tensor(&w, "test.speaker"));
    eprintln!("{arch} speaker embedding differs by {d}");
    assert!(d < 1e-4, "{arch} speaker embedding differs by {d}");

    let mut stream = model.new_stream(spk.clone(), Whitening::Running);
    let latent = model
        .content_latent(&source, &mut stream)
        .unwrap_or_else(|e| panic!("{e:#}"));
    let d = max_diff(&latent.data, &tensor(&w, "test.latent"));
    eprintln!("{arch} content latent differs by {d}");
    assert!(d < 1e-4, "{arch} content latent differs by {d}");
    let feats = model.pitch_features(&source, &mut stream);
    let d = robust_diff(&feats.data, &tensor(&w, "test.pitch"), 2);
    eprintln!("{arch} pitch features differ by {d}");
    assert!(d < 1e-3, "{arch} pitch features differ by {d}");

    for (name, whitening) in [
        ("test.running", Whitening::Running),
        ("test.offline", Whitening::Utterance),
    ] {
        let mut stream = model.new_stream(spk.clone(), whitening);
        let out = model
            .process(&source, &mut stream)
            .unwrap_or_else(|e| panic!("{e:#}"));
        let d = max_diff(&out, &tensor(&w, name));
        eprintln!("{arch} {name} differs by {d}");
        assert!(d < 1e-3, "{arch} {name} differs by {d}");
    }
    for frames in [1_usize, 3] {
        let chunk = frames * 320;
        let mut x = source.clone();
        x.resize(x.len().div_ceil(chunk) * chunk, 0.0);
        let mut stream = model.new_stream(spk.clone(), Whitening::Running);
        let mut out = Vec::new();
        for piece in x.chunks(chunk) {
            out.extend(
                model
                    .process(piece, &mut stream)
                    .unwrap_or_else(|e| panic!("{e:#}")),
            );
        }
        let d = max_diff(&out, &tensor(&w, &format!("test.stream{frames}")));
        eprintln!("{arch} streaming x{frames} differs by {d}");
        assert!(d < 1e-3, "{arch} streaming x{frames} differs by {d}");
    }
}

#[test]
fn v1_matches_python() {
    check("v1");
}

#[test]
fn v2_matches_python() {
    check("v2");
}

#[test]
fn resampler_matches_python() {
    let (w, _) = fixture("v2");
    let source = tensor(&w, "test.source");
    let d = max_diff(
        &resample(&source[..4410], 16000, 44100),
        &tensor(&w, "test.resample_44k"),
    );
    eprintln!("16k -> 44.1k differs by {d}");
    assert!(d < 1e-5, "16k -> 44.1k differs by {d}");
    let round = resample(&resample(&source, 16000, 48000), 48000, 16000);
    let d = max_diff(&round, &tensor(&w, "test.resample_48k_16k"));
    eprintln!("48k round trip differs by {d}");
    assert!(d < 1e-5, "48k round trip differs by {d}");

    // Streaming in odd chunks == offline, delayed by `delay` input samples.
    let mut rs = StreamResampler::new(16000, 48000);
    let mut out = Vec::new();
    for piece in source.chunks(333) {
        out.extend(rs.push(piece));
    }
    let offline = resample(&source, 16000, 48000);
    let n = out.len().min(offline.len());
    assert!(n > offline.len() - 3 * rs.delay() * 3 - 10);
    let d = max_diff(&out[..n], &offline[..n]);
    eprintln!("streaming resampler differs by {d}");
    assert!(d < 1e-5, "streaming resampler differs by {d}");
}
