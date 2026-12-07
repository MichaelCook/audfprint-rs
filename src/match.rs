//! Time-offset matching: a port of Python's `audfprint_match.Matcher`
//! (the approximate path, which is what production uses --
//! `--exact-count` is accepted by the CLI but ignored, see README).
//!
//! The query hashes hit the store, each hit carrying the time skew
//! (stored time minus query time) for one matching hash. The tracks
//! with the most hits (weighted by 1/hashes-stored, so long tracks
//! don't win by chance) are examined: the skew histogram for a track
//! peaks at the alignment where the two recordings agree, and the
//! time range of the query hashes at that alignment is the repeated
//! span. Callers parse the "Matched ..." lines below with a regex,
//! so the format must stay byte-compatible.

use std::collections::HashMap;

use crate::analyze::{N_HOP, TARGET_SR};
use crate::store::{Hit, Store, TrackInfo};

/// The hop between analysis frames, in seconds (256/11025).
const T_HOP: f64 = N_HOP as f64 / TARGET_SR as f64;

pub struct Matcher {
    /// Maximum tolerable frame skew around a mode to count as a match.
    pub window: i32,
    /// Minimum matching hashes to count as a match.
    pub threshcount: i64,
    /// Maximum matches to report per query.
    pub max_returns: usize,
    /// How far down the weighted-count ranking to look for candidates.
    pub search_depth: usize,
    /// Sort the reported matches by time skew instead of count.
    pub sort_by_time: bool,
    /// Report the time range (5th/95th percentile) of each match.
    pub find_time_range: bool,
    /// Quantile at the extremes of the time range.
    pub time_quantile: f64,
}

impl Default for Matcher {
    fn default() -> Self {
        Matcher {
            window: 2,
            threshcount: 5,
            max_returns: 1,
            search_depth: 100,
            sort_by_time: false,
            find_time_range: false,
            time_quantile: 0.05,
        }
    }
}

/// One reported match, in the columns Python's `match_hashes`
/// returns: (track id, filtered count, time skew, raw count,
/// original rank, min time, max time). Times and skews are in
/// frames at TARGET_SR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Match {
    pub track_id: i64,
    pub track_name: String,
    pub filt_count: i64,
    pub mode_skew: i32,
    pub raw_count: i64,
    pub rank: usize,
    pub min_time: i32,
    pub max_time: i32,
}

/// Local maxima, as `locmax` in the Python code. End points are peaks
/// if larger than their single neighbor; on a plateau the last
/// element of the plateau is the peak.
fn locmax(counts: &[i64]) -> Vec<bool> {
    let n = counts.len();
    (0..n)
        .map(|i| {
            let left = i == 0 || counts[i] >= counts[i - 1];
            let right = i == n - 1 || counts[i + 1] < counts[i];
            left && right
        })
        .collect()
}

impl Matcher {
    /// Match query hashes against the store. Returns the top matches,
    /// sorted by filtered count (or by time skew when sort_by_time).
    pub fn match_hashes(
        &self,
        store: &mut Store,
        query: &[(i32, i32)],
        tracks: &[TrackInfo],
    ) -> Result<Vec<Match>, String> {
        let mut hits = store.hits_for_query(query)?;
        if hits.is_empty() {
            return Ok(vec![]);
        }
        // Raw hit counts per track, and the stored hash count used to
        // weight them (downweighting long tracks).
        let hashes_per_track: HashMap<i64, i64> = tracks.iter().map(|t| (t.id, t.hashes)).collect();
        let mut rawcounts: HashMap<i64, i64> = HashMap::new();
        for hit in &hits {
            *rawcounts.entry(hit.track_id).or_insert(0) += 1;
        }
        // Candidates: raw count above the threshold, ordered by
        // weighted count descending, up to search_depth.
        let mut candidates: Vec<(i64, i64)> = rawcounts
            .iter()
            .filter(|(_, &raw)| raw > self.threshcount)
            .map(|(&id, &raw)| (id, raw))
            .collect();
        candidates.sort_by(|&(id_a, raw_a), &(id_b, raw_b)| {
            let wa = raw_a as f64 / *hashes_per_track.get(&id_a).unwrap_or(&1) as f64;
            let wb = raw_b as f64 / *hashes_per_track.get(&id_b).unwrap_or(&1) as f64;
            wb.partial_cmp(&wa)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(raw_b.cmp(&raw_a))
                .then(id_a.cmp(&id_b))
        });
        candidates.truncate(self.search_depth);
        if candidates.is_empty() {
            return Ok(vec![]);
        }
        let names: HashMap<i64, &str> = tracks.iter().map(|t| (t.id, t.name.as_str())).collect();

        // Group the hits by track, skew-sorted within each track, so
        // each candidate's skew histogram is a contiguous slice.
        hits.sort_by_key(|h| (h.track_id, h.skew));
        let mut results: Vec<Match> = vec![];
        for (urank, &(id, raw_count)) in candidates.iter().enumerate() {
            let start = hits.partition_point(|h| h.track_id < id);
            let end = hits.partition_point(|h| h.track_id <= id);
            let track_hits = &hits[start..end];
            if track_hits.is_empty() {
                continue;
            }
            let min_skew = track_hits.first().unwrap().skew;
            let max_skew = track_hits.last().unwrap().skew;
            let width = (max_skew - min_skew + 1) as usize;
            let mut bincounts = vec![0i64; width];
            for hit in track_hits {
                bincounts[(hit.skew - min_skew) as usize] += 1;
            }
            let peaks = locmax(&bincounts);
            let mut filtered: Vec<i64> = bincounts
                .iter()
                .zip(peaks.iter())
                .map(|(&c, &p)| if p { c } else { 0 })
                .collect();
            let mut found_this_id = 0;
            loop {
                // np.argmax: the FIRST maximum, not the last.
                let mut mode: Option<usize> = None;
                for (i, &c) in filtered.iter().enumerate() {
                    if mode.map_or(true, |m| c > filtered[m]) {
                        mode = Some(i);
                    }
                }
                let mode = match mode {
                    Some(m) if filtered[m] > self.threshcount => m,
                    _ => break,
                };
                let lo = mode.saturating_sub(self.window as usize);
                let hi = (mode + self.window as usize).min(bincounts.len() - 1);
                let count: i64 = bincounts[lo..=hi].iter().sum();
                let (min_time, max_time) = if self.find_time_range {
                    self.time_range(track_hits, min_skew, lo, hi)
                } else {
                    (0, 0)
                };
                results.push(Match {
                    track_id: id,
                    track_name: names.get(&id).unwrap_or(&"").to_string(),
                    filt_count: count,
                    mode_skew: mode as i32 + min_skew,
                    raw_count,
                    rank: urank,
                    min_time,
                    max_time,
                });
                for v in filtered.iter_mut().take(hi + 1).skip(lo) {
                    *v = 0;
                }
                found_this_id += 1;
                if found_this_id > 100 {
                    break;
                }
            }
        }
        // Sort by filtered count descending (ties: skew descending,
        // then track id -- Python's argsort order for ties is
        // unspecified, so a deterministic order is chosen here).
        results.sort_by(|a, b| {
            b.filt_count
                .cmp(&a.filt_count)
                .then(b.mode_skew.cmp(&a.mode_skew))
                .then(a.track_id.cmp(&b.track_id))
        });
        if self.sort_by_time {
            results.sort_by(|a, b| b.mode_skew.cmp(&a.mode_skew));
        }
        results.truncate(self.max_returns);
        // A match refreshes the stored track's `added_at`, so a
        // clip that keeps matching does not expire (see
        // `Store::touch_tracks`). Only the reported matches are
        // refreshed.
        let mut ids: Vec<i64> = results.iter().map(|m| m.track_id).collect();
        ids.sort_unstable();
        ids.dedup();
        store.touch_tracks(&ids)?;
        Ok(results)
    }

    /// The time support of a match: the query times of the hits whose
    /// skew falls in the mode's window, at the 5th/95th percentile
    /// (by order, as Python's quantile indexing does). The window is
    /// given as bincount indices [lo, hi]; the skews are
    /// `min_skew + index`.
    fn time_range(&self, track_hits: &[Hit], min_skew: i32, lo: usize, hi: usize) -> (i32, i32) {
        let skew_lo = min_skew + lo as i32;
        let skew_hi = min_skew + hi as i32;
        let mut times: Vec<i32> = track_hits
            .iter()
            .filter(|h| h.skew >= skew_lo && h.skew <= skew_hi)
            .map(|h| h.query_time)
            .collect();
        if times.is_empty() {
            return (0, 0);
        }
        times.sort_unstable();
        let len = times.len();
        let min_idx = (len as f64 * self.time_quantile) as usize;
        let max_idx = (len as f64 * (1.0 - self.time_quantile)) as i64 - 1;
        let max_idx = if max_idx < 0 {
            (len as i64 + max_idx) as usize
        } else {
            max_idx as usize
        };
        (times[min_idx.min(len - 1)], times[max_idx.min(len - 1)])
    }
}

/// Format one match the way Python's `file_match_to_msgs` does in
/// verbose mode, so a caller can parse it with a regex:
/// `Matched {dur} s starting at {start} s in {query} to time
/// {db_start} s in {db_name} with {count} of {raw} common hashes
/// at rank {rank}`. Durations are in seconds.
pub fn format_match(m: &Match, query_name: &str) -> String {
    let dur = (m.max_time - m.min_time) as f64 * T_HOP;
    let start = m.min_time as f64 * T_HOP;
    let db_start = (m.min_time + m.mode_skew) as f64 * T_HOP;
    format!(
        "Matched {:6.1} s starting at {:6.1} s in {} to time {:6.1} s in {} with {:5} of {:5} common hashes at rank {:2}",
        dur, start, query_name, db_start, m.track_name, m.filt_count, m.raw_count, m.rank
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Store;
    use std::path::PathBuf;

    fn tmp_db(tag: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "audfprint-rs-match-test-{tag}-{}.db",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&p);
        p
    }

    fn matcher() -> Matcher {
        Matcher {
            window: 2,
            threshcount: 5,
            max_returns: 10,
            search_depth: 100,
            sort_by_time: false,
            find_time_range: true,
            time_quantile: 0.05,
        }
    }

    /// A stored track and a query sharing a run of hashes at a fixed
    /// skew: the query is the stored segment shifted 100 frames
    /// later in the query's own timebase.
    #[test]
    fn match_finds_the_alignment_and_span() {
        let path = tmp_db("align");
        let mut store = Store::create(&path, 11025).unwrap();
        let stored: Vec<(i32, i32)> = (0..200).map(|t| (t, 1000 + t)).collect();
        store.add_track("ref.mp3", &stored).unwrap();
        let tracks = store.list_tracks().unwrap();
        // Query: the same hashes, at times 500..700 (skew -500).
        let query: Vec<(i32, i32)> = (500..700).map(|t| (t, 1000 + (t - 500))).collect();
        let results = matcher().match_hashes(&mut store, &query, &tracks).unwrap();
        assert_eq!(results.len(), 1);
        let m = &results[0];
        assert_eq!(m.track_name, "ref.mp3");
        assert_eq!(m.mode_skew, -500);
        assert_eq!(m.filt_count, 200);
        // The span is the query times at the 5th/95th percentile:
        // 500 + 10 = 510 .. 500 + 189 = 689.
        assert_eq!(m.min_time, 510);
        assert_eq!(m.max_time, 689);
        let _ = std::fs::remove_file(&path);
    }

    /// A match refreshes the matched track's `added_at`, so a clip
    /// that keeps matching does not expire. `added_at` is not
    /// exposed on TrackInfo, so the test reads it through a direct
    /// connection to the database file.
    #[test]
    fn match_refreshes_added_at() {
        let path = tmp_db("match-touch");
        let mut store = Store::create(&path, 11025).unwrap();
        let stored: Vec<(i32, i32)> = (0..200).map(|t| (t, 1000 + t)).collect();
        store.add_track("ref.mp3", &stored).unwrap();
        let tracks = store.list_tracks().unwrap();
        let id = tracks[0].id;
        // Backdate the track.
        let conn = rusqlite::Connection::open(&path).unwrap();
        conn.execute("UPDATE tracks SET added_at = 1000 WHERE id = ?1", [id])
            .unwrap();
        drop(conn);
        let query: Vec<(i32, i32)> = (500..700).map(|t| (t, 1000 + (t - 500))).collect();
        let results = matcher().match_hashes(&mut store, &query, &tracks).unwrap();
        assert_eq!(results.len(), 1);
        let conn = rusqlite::Connection::open(&path).unwrap();
        let added_at: i64 = conn
            .query_row(
                "SELECT added_at FROM tracks WHERE id = ?1",
                [id],
                |row| row.get(0),
            )
            .unwrap();
        assert!(added_at > 1000);
        drop(conn);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn no_match_below_threshold() {
        let path = tmp_db("below");
        let mut store = Store::create(&path, 11025).unwrap();
        store.add_track("ref.mp3", &[(0, 11), (1, 12)]).unwrap();
        let tracks = store.list_tracks().unwrap();
        let results = matcher()
            .match_hashes(&mut store, &[(0, 11), (1, 12)], &tracks)
            .unwrap();
        assert!(results.is_empty());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn format_match_matches_python() {
        let m = Match {
            track_id: 0,
            track_name: "track-a.mp3".to_string(),
            filt_count: 1234,
            mode_skew: 44100,
            raw_count: 1500,
            rank: 0,
            min_time: 2205,
            max_time: 6615,
        };
        let line = format_match(&m, "track-b.mp3");
        // (6615-2205)*256/11025 = 102.4s; 2205 frames = 51.2s;
        // db start = (2205+44100)*256/11025 = 1075.2s.
        assert_eq!(
            line,
            "Matched  102.4 s starting at   51.2 s in track-b.mp3 to time 1075.2 s in track-a.mp3 with  1234 of  1500 common hashes at rank  0"
        );
    }
}
