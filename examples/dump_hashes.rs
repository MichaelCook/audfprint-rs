//! Debug tool for the spike: fingerprint a raw PCM file (11025 Hz
//! mono s16le, as ffmpeg produces for audfprint) and print the peaks
//! or hashes, one `time value` per line, for comparison against
//! Python audfprint.
//!
//! Usage: cargo run --release --example dump_hashes -- <raw> [peaks|hashes]

use audfprint_rs::analyze::Analyzer;
use std::env;
use std::fs;

fn main() {
    let args: Vec<String> = env::args().collect();
    let path = &args[1];
    let what = args.get(2).map(|s| s.as_str()).unwrap_or("hashes");
    let bytes = fs::read(path).unwrap();
    let samples: Vec<f32> = bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
        .collect();
    let an = Analyzer::new(20.0);
    match what {
        "peaks" => {
            let peaks = an.find_peaks(&samples);
            eprintln!("peaks: {}", peaks.len());
            for (t, b) in peaks {
                println!("{} {}", t, b);
            }
        }
        _ => {
            let hashes = an.analyze_pcm(&samples);
            eprintln!("hashes: {}", hashes.len());
            for (t, h) in hashes {
                println!("{} {}", t, h);
            }
        }
    }
}
