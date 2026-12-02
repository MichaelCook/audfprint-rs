"""Regenerate the golden fingerprint fixtures in tests/fixtures/.

The fixture clip is 10 s of Planet Money episode 1, starting 60 s in,
as ffmpeg-decoded 11025 Hz mono s16le PCM (the exact samples Python
audfprint sees in production). Run from the audfprint-rs directory:

    python3 tests/generate_golden.py \
        --audfprint-src <path to the audfprint checkout> \
        --raw <path to the decoded ep1.raw> \
        --out-dir tests/fixtures

Writes clip.raw, clip.peaks (one "time_frame freq_bin" per line) and
clip.hashes (one "time_frame hash" per line) from the Python Analyzer.
Pass --density 100 --suffix 100 for the production-density set.
"""
import argparse
import base64
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    """Write the golden fixtures for one density."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--audfprint-src", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out-dir", required=True)
    # Production runs at density 100; the default-20 fixtures are the
    # spike's. Pass --density 100 --suffix 100 for the production set.
    ap.add_argument("--density", type=float, default=20.0)
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()

    sys.path.insert(0, args.audfprint_src)
    import audfprint_analyze as afa

    # 10 s starting at 60 s: 11025 samples/s, 2 bytes/sample.
    raw = np.fromfile(args.raw, dtype="<i2")
    start = 60 * 11025
    clip = raw[start:start + 10 * 11025]
    d = clip.astype(np.float32) / 32768.0

    an = afa.Analyzer(density=args.density)
    peaks = an.find_peaks(d, 11025)
    landmarks = an.peaks2landmarks(peaks)
    hashes = afa.landmarks2hashes(landmarks)
    hh = (hashes[:, 0].astype(np.uint64) << np.uint64(32)) + hashes[:, 1].astype(
        np.uint64,
    )
    uh = np.sort(np.unique(hh))
    uniq = np.hstack(
        [
            (uh >> np.uint64(32))[:, np.newaxis],
            (uh & np.uint64((1 << 32) - 1))[:, np.newaxis],
        ],
    ).astype(np.int32)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)
    # The raw PCM is binary, and the repo's push tooling only handles
    # UTF-8, so the fixture ships base64-encoded; the test decodes it.
    (out_dir / "clip.raw.b64").write_text(
        base64.b64encode(clip.astype("<i2").tobytes()).decode(), encoding="utf-8",
    )
    with (out_dir / f"clip.peaks{args.suffix}").open("w", encoding="utf-8") as f:
        f.writelines(f"{col} {b}\n" for col, b in peaks)
    with (out_dir / f"clip.hashes{args.suffix}").open("w", encoding="utf-8") as f:
        f.writelines(f"{t} {h}\n" for t, h in uniq)
    print("samples:", len(d), "peaks:", len(peaks), "hashes:", len(uniq))


if __name__ == "__main__":
    main()
