"""Cross-language span comparison: Python audfprint vs audfprint-rs.

Drives both binaries on the same reference track and query clip
(at the production flags) and compares
what the caller would see: the `list` output, the add hash
counts, and the `Matched ...` lines (parsed the way the caller
parses them, into spans).

For WAV input the samples are identical for both tools, so the
spans must match exactly. For MP3 the decoders differ (ffmpeg vs
symphonia) and the resamplers differ (libswresample vs rubato),
so a few borderline peaks flip; the spans must then agree within
--tolerance seconds (default 0.5), which is far inside the 15 s
minimum span the caller keeps.

Usage (from the audfprint-rs directory):

    python3 tests/compare_spans.py \
        --audfprint-py <path to audfprint.py> \
        --rust-bin <path to the audfprint-rs binary> \
        --ref <reference audio, e.g. ep1.mp3> \
        --query <query audio, e.g. clip60.mp3> \
        [--tolerance 0.5] [--work-dir <dir>]
"""
import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

MATCH_RE = re.compile(
    r"^Matched\s+([\d.]+) s starting at\s+([\d.]+) s in (\S+)"
    r" to time\s+([\d.]+) s in (\S+)"
    r" with\s+(\d+) of\s+(\d+) common hashes at rank\s+(\d+)$",
)
LIST_RE = re.compile(r"^(.+) \((\d+) hashes\)$")

FLAGS = [
    "--density",
    "100",
    "--samplerate",
    "11025",
    "--maxtimebits",
    "18",
    "--ncores",
    "4",
]
MATCH_FLAGS = [
    "--find-time-range",
    "--min-count",
    "200",
    "--max-matches",
    "100",
    "--sortbytime",
]


def run(cmd: list[str], what: str) -> str:
    """Run a command, exiting with its output if it fails.

    Returns:
        The command's stdout.

    """
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if p.returncode != 0:
        print(f"FAIL: {what} exited {p.returncode}\n{p.stdout}{p.stderr}")
        sys.exit(1)
    return p.stdout


def parse_matches(output: str) -> list[tuple[float, float, str, int]]:
    """Parse `Matched ...` lines into (start, end, db name, count) spans.

    Returns:
        The spans, in output order.

    """
    spans: list[tuple[float, float, str, int]] = []
    for line in output.splitlines():
        m = MATCH_RE.match(line)
        if m:
            dur, start, _q, _db_start, db, common, _total, _rank = m.groups()
            spans.append((float(start), float(start) + float(dur), db, int(common)))
    return spans


def main() -> None:
    """Compare Python audfprint and audfprint-rs on one ref + query."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--audfprint-py", required=True)
    ap.add_argument("--rust-bin", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--tolerance", type=float, default=0.5)
    ap.add_argument("--work-dir", default=None)
    args = ap.parse_args()

    work = Path(args.work_dir or tempfile.mkdtemp(prefix="audfprint-rs-compare-"))
    work.mkdir(exist_ok=True, parents=True)
    py_db = work / "py.db"
    rs_db = work / "rs.db"
    failures: list[str] = []

    # Add the reference track to both databases.
    py_add = run(
        [sys.executable, args.audfprint_py, "new", "--dbase", str(py_db), *FLAGS, args.ref],
        "python add",
    )
    rs_add = run(
        [args.rust_bin, "new", "--dbase", str(rs_db), *FLAGS, args.ref],
        "rust add",
    )
    py_saved = re.search(r"Saved fprints for \d+ files \( (\d+) hashes\)", py_add)
    rs_added = re.search(r"Added (\d+) hashes", rs_add)
    py_n = int(py_saved.group(1)) if py_saved else None
    rs_n = int(rs_added.group(1)) if rs_added else None
    print(f"add hashes: python={py_n} rust={rs_n}")
    if py_n is None or rs_n is None:
        failures.append("could not read the add hash counts")
    elif py_n == rs_n:
        print("  exact match")
    elif abs(py_n - rs_n) <= max(1, py_n // 100):
        print("  within 1% (decoder difference)")
    else:
        failures.append(f"add hash counts differ: python={py_n} rust={rs_n}")

    # list must agree on the track name and count.
    py_list = [
        (m.group(1), int(m.group(2)))
        for line in run(
            [sys.executable, args.audfprint_py, "list", "--dbase", str(py_db)],
            "python list",
        ).splitlines()
        if (m := LIST_RE.match(line))
    ]
    rs_list = [
        (m.group(1), int(m.group(2)))
        for line in run([args.rust_bin, "list", "--dbase", str(rs_db)], "rust list").splitlines()
        if (m := LIST_RE.match(line))
    ]
    print(f"list: python={py_list} rust={rs_list}")
    # Names must match exactly; counts use the same tolerance as the
    # add (decoders differ on MP3, so the counts differ slightly).
    py_names = [n for n, _ in py_list]
    rs_names = [n for n, _ in rs_list]
    if py_names != rs_names:
        failures.append(f"list names differ: python={py_names} rust={rs_names}")
    elif len(py_list) != len(rs_list):
        failures.append(f"list length differs: python={py_list} rust={rs_list}")
    else:
        for (pn, pc), (_, rc) in zip(py_list, rs_list, strict=True):
            if pc != rc and abs(pc - rc) > max(1, pc // 100):
                failures.append(f"list count differs for {pn}: python={pc} rust={rc}")

    # Match the query against both.
    py_out = run(
        [
            sys.executable,
            args.audfprint_py,
            "match",
            "--dbase",
            str(py_db),
            *FLAGS,
            *MATCH_FLAGS,
            args.query,
        ],
        "python match",
    )
    rs_out = run(
        [args.rust_bin, "match", "--dbase", str(rs_db), *FLAGS, *MATCH_FLAGS, args.query],
        "rust match",
    )
    py_spans = parse_matches(py_out)
    rs_spans = parse_matches(rs_out)
    print(f"python spans: {py_spans}")
    print(f"rust spans:   {rs_spans}")
    if len(py_spans) != len(rs_spans):
        failures.append(
            f"span count differs: python={len(py_spans)} rust={len(rs_spans)}",
        )
    else:
        for (ps, pe, pdb, _pc), (rs_s, rs_e, rdb, _rc) in zip(
            py_spans, rs_spans, strict=True,
        ):
            if Path(pdb).name != Path(rdb).name:
                failures.append(f"span db differs: {pdb} vs {rdb}")
            if abs(ps - rs_s) > args.tolerance or abs(pe - rs_e) > args.tolerance:
                failures.append(
                    f"span differs: python={ps:.1f}-{pe:.1f} rust={rs_s:.1f}-{rs_e:.1f} "
                    f"(tolerance {args.tolerance}s)",
                )
    if failures:
        print("FAIL:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("PASS: python and rust agree")


if __name__ == "__main__":
    main()
