//! Audio decoding: symphonia for the container/codec, rubato for the
//! resample to the 11025 Hz mono the analyzer expects.
//!
//! The Python pipeline shells to ffmpeg (`-f s16le -ac 1 -ar 11025`).
//! symphonia's mp3 decoder and rubato's sinc resampler are different
//! implementations, so the samples differ in the last bits from
//! ffmpeg's. That does not change the spans: the landmark hashes are
//! robust to sub-frame sample differences, and the end-to-end tests
//! compare spans, not samples. See README.md.

use std::fs::File;
use std::path::Path;

use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::analyze::TARGET_SR;

/// Decode an audio file (mp3, wav, ...) to mono f32 samples at
/// TARGET_SR (11025 Hz).
pub fn decode_to_mono_11025(path: &Path) -> Result<Vec<f32>, String> {
    let (samples, rate, channels) = decode_interleaved(path)?;
    let mono = to_mono(&samples, channels);
    if rate as usize == TARGET_SR {
        return Ok(mono);
    }
    resample_mono(&mono, rate, TARGET_SR as u32)
}

/// Decode a file to interleaved f32 samples at its native rate.
/// Returns the samples, the sample rate, and the channel count.
fn decode_interleaved(path: &Path) -> Result<(Vec<f32>, u32, usize), String> {
    let file = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| format!("{}: unsupported audio format ({e})", path.display()))?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| format!("{}: no audio track", path.display()))?;
    let track_id = track.id;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| format!("{}: unsupported codec ({e})", path.display()))?;

    let mut interleaved: Vec<f32> = vec![];
    let mut sample_buf: Option<SampleBuffer<f32>> = None;
    let mut rate: Option<u32> = None;
    let mut channels: usize = 0;
    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(Error::ResetRequired) => {
                return Err(format!(
                    "{}: stream reset (chained streams unsupported)",
                    path.display()
                ));
            }
            Err(_) => break, // EOF or unrecoverable error: stop decoding.
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(decoded) => {
                if sample_buf.is_none() {
                    let spec = *decoded.spec();
                    rate = Some(spec.rate);
                    channels = spec.channels.count();
                    sample_buf = Some(SampleBuffer::<f32>::new(decoded.capacity() as u64, spec));
                }
                if let Some(buf) = &mut sample_buf {
                    buf.copy_interleaved_ref(decoded);
                    interleaved.extend_from_slice(buf.samples());
                }
            }
            Err(Error::DecodeError(_)) | Err(Error::IoError(_)) => continue,
            Err(e) => return Err(format!("{}: decode failed ({e})", path.display())),
        }
    }
    let rate = rate.ok_or_else(|| format!("{}: no audio decoded", path.display()))?;
    Ok((interleaved, rate, channels))
}

/// Average the channels of interleaved samples down to mono.
/// ffmpeg's `-ac 1` downmix averages the channels the same way.
fn to_mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    let inv = 1.0 / channels as f32;
    interleaved
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() * inv)
        .collect()
}

/// Resample mono f32 samples from `from_rate` to `to_rate` with a
/// sinc (Blackman-Harris windowed) interpolator. The resampler is
/// fed fixed-size chunks; the last chunk is zero-padded, and zero
/// chunks flush the filter tail so the output length is
/// `round(len * to_rate / from_rate)` frames.
fn resample_mono(input: &[f32], from_rate: u32, to_rate: u32) -> Result<Vec<f32>, String> {
    if from_rate == to_rate {
        return Ok(input.to_vec());
    }
    let ratio = to_rate as f64 / from_rate as f64;
    let params = SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: 0.95,
        oversampling_factor: 256,
        interpolation: SincInterpolationType::Cubic,
        window: WindowFunction::BlackmanHarris2,
    };
    let chunk_size = 4096usize;
    let mut resampler = SincFixedIn::<f32>::new(ratio, 1.0, params, chunk_size, 1)
        .map_err(|e| format!("resampler: {e}"))?;
    let expected = (input.len() as f64 * ratio).round() as usize;
    let mut out: Vec<f32> = Vec::with_capacity(expected + 1024);
    let mut pos = 0;
    while pos < input.len() {
        let end = (pos + chunk_size).min(input.len());
        let mut chunk = input[pos..end].to_vec();
        chunk.resize(chunk_size, 0.0);
        let res = resampler
            .process(&[chunk], None)
            .map_err(|e| format!("resample: {e}"))?;
        out.extend_from_slice(&res[0]);
        pos = end;
    }
    // Flush the filter tail with zero chunks until the expected
    // output length is reached.
    let mut guard = 0;
    while out.len() < expected && guard < 16 {
        let res = resampler
            .process(&[vec![0.0f32; chunk_size]], None)
            .map_err(|e| format!("resample: {e}"))?;
        out.extend_from_slice(&res[0]);
        guard += 1;
    }
    out.truncate(expected);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_identity_rate_is_a_noop() {
        let input = vec![0.1, -0.2, 0.3, 0.0, 0.5];
        assert_eq!(resample_mono(&input, 11025, 11025).unwrap(), input);
    }

    #[test]
    fn resample_down_4x_keeps_length_ratio() {
        // 44100 -> 11025 is exactly 4:1; a 4096-frame input (one
        // chunk) resamples to 1024 frames.
        let input: Vec<f32> = (0..4096).map(|i| (i as f32 / 4096.0).sin()).collect();
        let out = resample_mono(&input, 44100, 11025).unwrap();
        assert_eq!(out.len(), 1024);
    }

    #[test]
    fn to_mono_averages_channels() {
        assert_eq!(to_mono(&[1.0, 3.0, 2.0, 2.0], 2), vec![2.0, 2.0]);
        assert_eq!(to_mono(&[1.0, 2.0, 3.0], 1), vec![1.0, 2.0, 3.0]);
    }
}
