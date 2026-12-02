//! Fingerprint analysis: spectrogram peaks -> landmarks -> hashes.
//!
//! Faithful port of `audfprint_analyze.py` (`Analyzer`), with the
//! production parameters: 11025 Hz sample rate, 512-point FFT, 256 hop,
//! density 20. Where the Python code has a quirk (plateau peaks,
//! tuple-sort tie-breaks, the exact Hann window), the Rust follows it.

use crate::stft::{hanning_window, Stft};

pub const TARGET_SR: usize = 11025;
pub const N_FFT: usize = 512;
pub const N_HOP: usize = 256;
/// Target landmarks per second.
pub const DENSITY: f64 = 20.0;
/// Width of the Gaussian spread used for the decaying threshold.
pub const F_SD: f64 = 30.0;
/// Maximum local maxima kept per frame.
pub const MAX_PKS_PER_FRAME: usize = 5;
/// Maximum landmark pairs made from each peak (fanout).
pub const MAX_PAIRS_PER_PEAK: usize = 3;
/// Maximum frequency difference (bins) within a landmark pair.
pub const TARGET_DF: i32 = 31;
/// Minimum time separation (frames) within a landmark pair.
pub const MIN_DT: usize = 2;
/// Maximum time separation (frames) within a landmark pair.
pub const TARGET_DT: usize = 63;
/// High-pass filter pole for onset emphasis.
pub const HPF_POLE: f64 = 0.98;

/// Hash packing: 8 bits for the first bin, 6 for the bin difference,
/// 6 for the time difference.
pub const F1_BITS: u32 = 8;
pub const DF_BITS: u32 = 6;
pub const DT_BITS: u32 = 6;

pub struct Analyzer {
    pub density: f64,
}

impl Analyzer {
    pub fn new(density: f64) -> Self {
        Analyzer { density }
    }

    /// Decay constant of the masking threshold envelope.
    fn a_dec(&self) -> f64 {
        1.0 - 0.01 * (self.density * (N_HOP as f64 / 352.8).sqrt() / 35.0)
    }
}

/// Local maxima, as `locmax` in the Python code. End points are peaks
/// if larger than their single neighbor; on a plateau the last element
/// of the plateau is the peak.
fn locmax(vec: &[f64]) -> Vec<bool> {
    let n = vec.len();
    (0..n)
        .map(|i| {
            let left = i == 0 || vec[i] >= vec[i - 1];
            let right = i == n - 1 || vec[i + 1] < vec[i];
            left && right
        })
        .collect()
}

/// Gaussian profile `exp(-0.5 * ((k / width) ** 2))` for
/// `k` in `-npoints..=npoints`, indexed by `k + npoints`.
fn gauss_profile(width: f64, npoints: usize) -> Vec<f64> {
    (-(npoints as isize)..=(npoints as isize))
        .map(|k| {
            let t = k as f64 / width;
            (-0.5 * (t * t)).exp()
        })
        .collect()
}

/// Lay a Gaussian bump at each `(pos, val)` peak over `base`
/// (or zeros), taking the elementwise maximum.
fn spread_peaks(
    peaks: &[(usize, f64)],
    npoints: usize,
    profile: &[f64],
    base: Option<&[f64]>,
) -> Vec<f64> {
    let mut vec = match base {
        Some(b) => b.to_vec(),
        None => vec![0.0; npoints],
    };
    for &(pos, val) in peaks {
        for b in 0..npoints {
            let g = val * profile[b + npoints - pos];
            if g > vec[b] {
                vec[b] = g;
            }
        }
    }
    vec
}

/// Spread the local maxima of `vector` by the Gaussian profile.
fn spread_peaks_in_vector(vector: &[f64], profile: &[f64]) -> Vec<f64> {
    let lm = locmax(vector);
    let peaks: Vec<(usize, f64)> = (0..vector.len())
        .filter(|&i| lm[i])
        .map(|i| (i, vector[i]))
        .collect();
    spread_peaks(&peaks, vector.len(), profile, None)
}

/// Sort `(value, position)` pairs the way Python's
/// `sorted(zip(values, positions), reverse=True)` does:
/// value descending, position descending on ties.
fn sort_value_desc(vals: &mut [(f64, usize)]) {
    vals.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(b.1.cmp(&a.1)));
}

impl Analyzer {
    /// The log-magnitude spectrogram with onset emphasis, as
    /// `[bin][frame]` with 256 bins (the Nyquist bin dropped).
    /// This is the matrix `find_peaks` runs its threshold passes on.
    pub fn spectrogram(&self, samples: &[f32]) -> Vec<Vec<f64>> {
        if samples.is_empty() {
            return vec![];
        }
        let d: Vec<f64> = samples.iter().map(|&s| s as f64).collect();
        let stft = Stft::new(N_FFT, N_HOP, hanning_window(N_FFT));
        let mut sgram = stft.magnitude(&d);

        let sgrammax = sgram
            .iter()
            .flatten()
            .fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        if sgrammax > 0.0 {
            let floor = sgrammax / 1e6;
            let mut sum = 0.0;
            let mut count = 0usize;
            for row in sgram.iter_mut() {
                for v in row.iter_mut() {
                    *v = (*v).max(floor).ln();
                    sum += *v;
                    count += 1;
                }
            }
            let mean = sum / count as f64;
            for row in sgram.iter_mut() {
                for v in row.iter_mut() {
                    *v -= mean;
                }
            }
        }
        // High-pass filter onset emphasis, one row (frequency bin) at a
        // time along the time axis; then drop the Nyquist bin so bins
        // fit in 8 bits.
        let mut sgram: Vec<Vec<f64>> = sgram
            .into_iter()
            .map(|row| {
                let mut y = vec![0.0; row.len()];
                let mut prev_x = 0.0;
                let mut prev_y = 0.0;
                for (i, &x) in row.iter().enumerate() {
                    let yi = if i == 0 {
                        x
                    } else {
                        x - prev_x + HPF_POLE * prev_y
                    };
                    y[i] = yi;
                    prev_x = x;
                    prev_y = yi;
                }
                y
            })
            .collect();
        sgram.pop();
        sgram
    }

    /// Find the local peaks in the spectrogram, as a list of
    /// `(time_frame, freq_bin)` pairs in column-major order.
    pub fn find_peaks(&self, samples: &[f32]) -> Vec<(usize, usize)> {
        if samples.is_empty() {
            return vec![];
        }
        let a_dec = self.a_dec();
        let sgram = self.spectrogram(samples);
        let ncols = sgram[0].len();
        let nrows = sgram.len();

        let profile = gauss_profile(F_SD, nrows);
        let mut peaks = vec![vec![false; ncols]; nrows];

        // Forward pass: decaying threshold from the peaks in the first
        // 10 frames, keeping the strongest few local maxima per frame.
        let first = ncols.min(10);
        let colmax: Vec<f64> = (0..nrows)
            .map(|r| {
                (0..first)
                    .map(|c| sgram[r][c])
                    .fold(f64::NEG_INFINITY, f64::max)
            })
            .collect();
        let mut sthresh = spread_peaks_in_vector(&colmax, &profile);
        for col in 0..ncols {
            let scol: Vec<f64> = (0..nrows).map(|r| sgram[r][col]).collect();
            let lm = locmax(&scol);
            let mut cands: Vec<(f64, usize)> = (0..nrows)
                .filter(|&r| lm[r] && scol[r] > sthresh[r])
                .map(|r| (scol[r], r))
                .collect();
            sort_value_desc(&mut cands);
            for &(val, pos) in cands.iter().take(MAX_PKS_PER_FRAME) {
                for b in 0..nrows {
                    let g = val * profile[b + nrows - pos];
                    if g > sthresh[b] {
                        sthresh[b] = g;
                    }
                }
                peaks[pos][col] = true;
            }
            for v in sthresh.iter_mut() {
                *v *= a_dec;
            }
        }

        // Backward pass: prune peaks closely followed by a larger peak.
        let last_col: Vec<f64> = (0..nrows).map(|r| sgram[r][ncols - 1]).collect();
        let mut sthresh = spread_peaks_in_vector(&last_col, &profile);
        for col in (1..=ncols).rev() {
            let pkposs: Vec<usize> = (0..nrows).filter(|&r| peaks[r][col - 1]).collect();
            let mut vals: Vec<(f64, usize)> =
                pkposs.iter().map(|&r| (sgram[r][col - 1], r)).collect();
            sort_value_desc(&mut vals);
            for &(val, pos) in &vals {
                if val >= sthresh[pos] {
                    sthresh = spread_peaks(&[(pos, val)], nrows, &profile, Some(&sthresh));
                    // Delete any following peak at the same bin.
                    if col < ncols {
                        peaks[pos][col] = false;
                    }
                } else {
                    peaks[pos][col - 1] = false;
                }
            }
            for v in sthresh.iter_mut() {
                *v *= a_dec;
            }
        }

        let mut pklist = vec![];
        for col in 0..ncols {
            for r in 0..nrows {
                if peaks[r][col] {
                    pklist.push((col, r));
                }
            }
        }
        pklist
    }

    /// Form landmark pairs from a peak list, as `peaks2landmarks`.
    pub fn peaks_to_landmarks(pklist: &[(usize, usize)]) -> Vec<(i32, i32, i32, i32)> {
        let mut landmarks = vec![];
        if pklist.is_empty() {
            return landmarks;
        }
        let scols = pklist.last().unwrap().0 + 1;
        let mut peaks_at: Vec<Vec<usize>> = vec![vec![]; scols];
        for &(col, bin) in pklist {
            peaks_at[col].push(bin);
        }
        for col in 0..scols {
            for &peak in &peaks_at[col] {
                let mut pairs = 0;
                for col2 in (col + MIN_DT)..scols.min(col + TARGET_DT) {
                    if pairs < MAX_PAIRS_PER_PEAK {
                        for &peak2 in &peaks_at[col2] {
                            if (peak2 as i32 - peak as i32).abs() < TARGET_DF {
                                if pairs < MAX_PAIRS_PER_PEAK {
                                    landmarks.push((
                                        col as i32,
                                        peak as i32,
                                        peak2 as i32,
                                        (col2 - col) as i32,
                                    ));
                                    pairs += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        landmarks
    }

    /// Pack landmarks into `(time, hash)` pairs, as `landmarks2hashes`.
    pub fn landmarks_to_hashes(landmarks: &[(i32, i32, i32, i32)]) -> Vec<(i32, i32)> {
        landmarks
            .iter()
            .map(|&(t, b1, b2, dt)| {
                let hash = ((b1 & 0xFF) << (DF_BITS + DT_BITS))
                    | (((b2 - b1) & 0x3F) << DT_BITS)
                    | (dt & 0x3F);
                (t, hash)
            })
            .collect()
    }

    /// Fingerprint raw mono samples at 11025 Hz into deduplicated,
    /// sorted `(time_frame, hash)` pairs, as `wavfile2hashes`.
    pub fn analyze_pcm(&self, samples: &[f32]) -> Vec<(i32, i32)> {
        self.analyze_pcm_shifted(samples, 1)
    }

    /// Fingerprint with `shifts` part-frame shifted analyses, as
    /// Python does for `match` (shifts=4 by default): each shift
    /// drops the first `shift/shifts * n_hop` samples, analyses the
    /// rest, and the hashes are unioned and deduplicated. This
    /// catches alignments whose frame grid falls between the stored
    /// track's frames. `add` uses shifts=1 (a single analysis).
    pub fn analyze_pcm_shifted(&self, samples: &[f32], shifts: usize) -> Vec<(i32, i32)> {
        if shifts < 2 {
            let peaks = self.find_peaks(samples);
            let landmarks = Self::peaks_to_landmarks(&peaks);
            let mut hashes = Self::landmarks_to_hashes(&landmarks);
            hashes.sort();
            hashes.dedup();
            return hashes;
        }
        let mut hashes: Vec<(i32, i32)> = vec![];
        for shift in 0..shifts {
            let shift_samples = (shift as f64 / shifts as f64 * N_HOP as f64) as usize;
            if shift_samples >= samples.len() {
                continue;
            }
            let peaks = self.find_peaks(&samples[shift_samples..]);
            let landmarks = Self::peaks_to_landmarks(&peaks);
            hashes.extend(Self::landmarks_to_hashes(&landmarks));
        }
        hashes.sort();
        hashes.dedup();
        hashes
    }
}
