//! The Rust fingerprint pipeline must reproduce Python audfprint
//! exactly on the fixture clip: same peaks, same hashes.
//!
//! Fixtures (see `tests/generate_golden.py` for how they were made):
//! - `clip.raw.b64`: 10 s of Planet Money, ffmpeg-decoded to 11025 Hz
//!   mono s16le, starting 60 s into the episode, base64-encoded
//!   (the raw PCM is binary, so the fixture ships encoded and the
//!   test decodes it).
//! - `clip.peaks`: the Python peak list, one `time_frame freq_bin`
//!   per line.
//! - `clip.hashes`: the Python deduplicated hash list, one
//!   `time_frame hash` per line.
//! - `clip.peaks100`, `clip.hashes100`: the same, at density 100 --
//!   the production density.

use audfprint_rs::analyze::Analyzer;
use base64::{engine::general_purpose::STANDARD, Engine};
use std::collections::HashSet;
use std::fs;

fn read_samples(path: &str) -> Vec<f32> {
    let b64 = fs::read_to_string(path).unwrap();
    let bytes = STANDARD.decode(b64.trim()).unwrap();
    bytes
        .chunks_exact(2)
        .map(|c| {
            let v = i16::from_le_bytes([c[0], c[1]]);
            v as f32 / 32768.0
        })
        .collect()
}

fn read_pairs(path: &str) -> Vec<(i32, i32)> {
    let text = fs::read_to_string(path).unwrap();
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut it = l.split_whitespace();
            (
                it.next().unwrap().parse().unwrap(),
                it.next().unwrap().parse().unwrap(),
            )
        })
        .collect()
}

fn diff_report<T: std::fmt::Debug + Ord + Copy + std::hash::Hash>(
    name: &str,
    got: &[T],
    expected: &[T],
) {
    let got_set: HashSet<T> = got.iter().copied().collect();
    let exp_set: HashSet<T> = expected.iter().copied().collect();
    let only_got: Vec<T> = got_set.difference(&exp_set).copied().collect();
    let only_exp: Vec<T> = exp_set.difference(&got_set).copied().collect();
    println!("{name}: got {}, expected {}", got.len(), expected.len());
    println!(
        "  only in Rust: {} {:?}",
        only_got.len(),
        &only_got[..only_got.len().min(10)]
    );
    println!(
        "  only in Python: {} {:?}",
        only_exp.len(),
        &only_exp[..only_exp.len().min(10)]
    );
}

#[test]
fn peaks_and_hashes_match_python() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let samples = read_samples(&format!("{dir}/clip.raw.b64"));
    let an = Analyzer::new(20.0);

    let peaks = an.find_peaks(&samples);
    let expected_peaks: Vec<(usize, usize)> = read_pairs(&format!("{dir}/clip.peaks"))
        .into_iter()
        .map(|(a, b)| (a as usize, b as usize))
        .collect();
    if peaks != expected_peaks {
        diff_report("peaks", &peaks, &expected_peaks);
    }
    assert_eq!(peaks, expected_peaks, "peak lists differ");

    let hashes = an.analyze_pcm(&samples);
    let expected_hashes = read_pairs(&format!("{dir}/clip.hashes"));
    if hashes != expected_hashes {
        diff_report("hashes", &hashes, &expected_hashes);
    }
    assert_eq!(hashes, expected_hashes, "hash lists differ");
}

/// The production density (100) must match Python too, not just the
/// spike's density 20: production passes --density 100.
#[test]
fn peaks_and_hashes_match_python_at_density_100() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let samples = read_samples(&format!("{dir}/clip.raw.b64"));
    let an = Analyzer::new(100.0);

    let peaks = an.find_peaks(&samples);
    let expected_peaks: Vec<(usize, usize)> = read_pairs(&format!("{dir}/clip.peaks100"))
        .into_iter()
        .map(|(a, b)| (a as usize, b as usize))
        .collect();
    if peaks != expected_peaks {
        diff_report("peaks100", &peaks, &expected_peaks);
    }
    assert_eq!(peaks, expected_peaks, "peak lists differ at density 100");

    let hashes = an.analyze_pcm(&samples);
    let expected_hashes = read_pairs(&format!("{dir}/clip.hashes100"));
    if hashes != expected_hashes {
        diff_report("hashes100", &hashes, &expected_hashes);
    }
    assert_eq!(hashes, expected_hashes, "hash lists differ at density 100");
}
