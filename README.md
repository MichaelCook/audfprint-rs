# audfprint-rs

Rust rewrite of [audfprint](https://github.com/dpwe/audfprint) (Dan Ellis),
the audio fingerprinting tool. Built for podcast ad detection:
fingerprinting is the most expensive processing step (an NPR-Hourly track
took 34s to fingerprint vs 1.1s to reduce), and the Python version rewrites
its whole pickled hash table on every add. This rewrite keeps the landmark
fingerprinting algorithm but stores hashes in an incremental on-disk store
(sqlite), so adding a track no longer costs O(database size).

Status: the store, the match/add/new/list/remove commands, and MP3
decoding are implemented. A valid invocation runs; a bad invocation
exits 2 with a usage message.

## Build

Requires a Rust toolchain (cargo). From this directory:

    cargo build
    cargo build --release
    cargo install --path . --root ~/.local

The binary is `~/.local/bin/audfprint-rs`.

## Tests

    cargo test

## Validation

The analysis pipeline (`src/stft.rs`, `src/analyze.rs`) is a faithful
port of the Python `Analyzer`, and it reproduces Python audfprint
exactly — same peaks, same hashes:

- `tests/analyze_matches_python.rs` compares peaks and hashes on a
  10 s fixture clip (`tests/fixtures/clip.raw.b64`, 11025 Hz mono
  s16le from a Planet Money episode, base64-encoded because the raw
  PCM is binary) against Python-generated golden files.
  Regenerate the goldens with `tests/generate_golden.py` (needs the
  Python audfprint source and numpy/scipy).
- Full-track check, not checked in: the whole 29-minute episode —
  17,827 peaks and 38,495 hashes, identical to Python.
- The production density is covered too: the same clip at density
  100 (`clip.peaks100`, `clip.hashes100`) matches Python exactly
  (249 peaks, 709 hashes).
- Timing on the full episode, release build: ~3.6 s wall vs ~9 s for
  the Python analyzer on the same machine, including file I/O and
  startup on both sides. (The bigger win comes later, from the
  incremental sqlite store replacing the whole-pickle rewrite.)

The store and matcher (`src/store.rs`, `src/match.rs`) are a port
of Python's `HashTable` + `Matcher` (the approximate path, which is
what production uses). `cargo test` covers the store (add/list/
remove round-trip, idempotent re-add, the skew carried by hits)
and the matcher (alignment, span, threshold) on synthetic data.
The end-to-end check is `tests/compare_spans.py`, which drives
both binaries on the same reference track and query clip at the
production flags and compares the `list` output, the add hash
counts, and the parsed spans:

- WAV (identical samples for both tools): exact agreement -- the
  same 145,551 hashes on add, the same `Matched 52.0 s starting
  at 3.9 s ... with 5393 of 11722 common hashes` line.
- MP3 (symphonia + rubato vs ffmpeg): the spans agree within
  0.2 s (3.9-56.0 s vs 3.8-56.1 s) and the hash counts within
  0.25% -- the decoder difference, not a matching difference.
- Timing on the 29-minute episode, release build: add 11.8 s vs
  Python's 43 s; match 0.6 s vs Python's 11.5 s. (The debug build
  is far slower -- the rubato resample in particular -- so time
  the release binary.)

One Python behavior the match depends on: for `match` Python
analyses the query with shifts=4 (four part-frame shifted
analyses, unioned), while `add` uses shifts=1. The first version
of this tool used shifts=1 for both and the match counts came
out low (4303 of 6269 vs Python's 5393 of 11722); matching
Python's shifts default makes the WAV match line byte-identical.

The twin case works: adding the same audio under two names and
matching a clip of it reports one span per twin, and `remove`
deletes a track and its hashes (the file shrinks -- VACUUM runs
after the delete).

`examples/dump_hashes.rs` fingerprints a raw PCM file and prints the
peaks or hashes, for comparison against Python:

    cargo run --release --example dump_hashes -- <raw> [peaks|hashes]

## The store

One sqlite database per feed, with the same `<feed>.db` name the pickle files had. The schema (`src/store.rs`):

- `meta`: format version and samplerate.
- `tracks`: one row per stored track -- the name (the path passed to
  `add`, as Python stores it), the hash count, the add time.
- `hashes`: one row per (hash, track, time), in a WITHOUT ROWID
  table keyed by (hash, track_id, time), so the rows live in that
  B-tree itself with no separate rowid table. Times are full frame
  counts, not truncated to maxtimebits.

Differences from the Python hash table, all deliberate:

- No depth cap: Python keeps at most 100 entries per hash bucket
  and drops the rest by reservoir sampling. The sqlite store keeps
  every hash, so a long-retained feed does not silently lose
  fingerprints as buckets fill.
- No time truncation: Python stores times modulo 2^maxtimebits
  (2^18 frames, ~101 min at the production settings), so the match
  breaks for longer tracks. The Rust store keeps full frame times.
- Adding the same name twice is idempotent (Python appends the
  hashes a second time, doubling the counts).
- Pruning is left to the caller, which drives `list` and
  `remove` against this CLI exactly as it did against the Python
  tool. `remove` runs VACUUM after deleting, so the file size
  reflects the live data and any size cap accounting stays
  honest (auto_vacuum alone cannot compact the half-empty pages a
  whole-track delete leaves in the hash B-tree).

## Usage

    audfprint-rs (match|add|new|list|remove) --dbase <path> [options] <file>...

Commands and flags mirror the Python audfprint CLI, including
the `Matched ...` output lines, so existing callers need no changes:

- `match`: fingerprint the query (with shifts=4 by default, as
  Python does -- see below) and report the matches.
- `add` / `new`: fingerprint the files (shifts=1) and store them;
  `new` creates a fresh database, overwriting an existing file.
- `list`: print `<name> (<count> hashes)` per stored track.
- `remove`: delete tracks by stored name.

Options: `--density` (default 20; production uses 100),
`--samplerate` (default 11025), `--shifts` (default 0, meaning 4
for match and 1 for add/new, as Python defaults it), `--match-win`
(2), `--min-count` (5), `--max-matches` (1), `--search-depth`
(100), `--time-quantile` (0.05), `--find-time-range`,
`--sortbytime`, `--verbose` (1). Some options are accepted but
ignored, and some commands are not implemented — see
"Not implemented" below.

Audio is decoded with symphonia (mp3, wav, ...) and resampled to
11025 Hz mono with rubato, instead of shelling to ffmpeg. The
samples differ from ffmpeg's in the last bits, so a few borderline
peaks flip and the hash counts differ by ~0.25% on MP3 -- but the
spans agree within 0.2 s (see Validation).

## Not implemented

What this deliberately leaves out:

- `precompute`, `merge`, and `newmerge` are not implemented.
- These options are accepted but ignored (each prints a stderr
  warning): `--maxtimebits`, `--maxtime`, `--hashbits`,
  `--bucketsize`, `--ncores` (single-threaded), `--exact-count`
  (only the approximate match counts are implemented).
- The sqlite store is a new format: it cannot read Python
  audfprint's pickled `.db` files, and there is no migration path.
  Re-fingerprint to populate a new database.
- Pruning is left to the caller (see "The store" above).

## License

MIT, like the original audfprint.
