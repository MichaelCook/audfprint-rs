//! Short-time Fourier transform, matching audfprint's `stft.py`.
//!
//! The Python original pads the signal by `n_fft / 2` on each side
//! (reflect mode, edge value not repeated), frames it at `hop_length`,
//! windows each frame, and returns the complex rfft of each frame.
//! Only magnitudes are used downstream, so this returns the magnitude
//! spectrogram as `[bin][frame]`, bins `0..=n_fft / 2`.

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;

/// Hann window exactly as `np.hanning(n_fft + 2)[1:-1]` in `find_peaks`.
/// `np.hanning(M)` is `0.5 - 0.5 * cos(2 * pi * n / (M - 1))`, so with
/// `M = n_fft + 2` the denominator is `n_fft + 1`, and dropping the
/// endpoints shifts the index by one: `0.5 - 0.5 * cos(2 * pi * (i + 1)
/// / (n_fft + 1))`.
pub fn hanning_window(n_fft: usize) -> Vec<f64> {
    let step = 2.0 * PI / (n_fft + 1) as f64;
    (0..n_fft)
        .map(|i| 0.5 - 0.5 * (step * (i + 1) as f64).cos())
        .collect()
}

/// Reflect-pad, as `np.pad(signal, (pad,), mode='reflect')`: the edge
/// value is not repeated, so the left pad is `d[pad], d[pad-1], ..., d[1]`
/// and the right pad is `d[n-2], d[n-3], ..., d[n-1-pad]`.
fn reflect_pad(signal: &[f64], pad: usize) -> Vec<f64> {
    let n = signal.len();
    let mut out = Vec::with_capacity(n + 2 * pad);
    for i in 0..pad {
        out.push(signal[pad - i]);
    }
    out.extend_from_slice(signal);
    for i in 0..pad {
        out.push(signal[n - 2 - i]);
    }
    out
}

pub struct Stft {
    n_fft: usize,
    hop: usize,
    window: Vec<f64>,
    fft: Arc<dyn Fft<f64>>,
}

impl Stft {
    pub fn new(n_fft: usize, hop: usize, window: Vec<f64>) -> Self {
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(n_fft);
        Stft {
            n_fft,
            hop,
            window,
            fft,
        }
    }

    /// Magnitude spectrogram, `[bin][frame]` with `n_fft / 2 + 1` bins.
    /// Frames are complete only; a trailing partial frame is dropped,
    /// as in the Python `frame()` helper.
    pub fn magnitude(&self, signal: &[f64]) -> Vec<Vec<f64>> {
        let pad = self.n_fft / 2;
        let padded = reflect_pad(signal, pad);
        let n_frames = 1 + (padded.len() - self.n_fft) / self.hop;
        let mut out = vec![vec![0.0; n_frames]; self.n_fft / 2 + 1];
        let mut buf = vec![Complex::new(0.0, 0.0); self.n_fft];
        for frame in 0..n_frames {
            let start = frame * self.hop;
            for i in 0..self.n_fft {
                buf[i] = Complex::new(padded[start + i] * self.window[i], 0.0);
            }
            self.fft.process(&mut buf);
            for bin in 0..=self.n_fft / 2 {
                out[bin][frame] = buf[bin].re.hypot(buf[bin].im);
            }
        }
        out
    }
}
