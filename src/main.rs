//! audfprint-rs: Rust rewrite of audfprint (audio fingerprinting).
//!
//! Commands match the Python audfprint CLI: `match`, `add`, `new`,
//! `list`, `remove`, with the same
//! flags and the same `Matched ...` output lines, so the caller
//! needs no changes. The store is sqlite (see store.rs), not the
//! Python pickle, and the audio is decoded with symphonia instead
//! of ffmpeg (see decode.rs).

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use audfprint_rs::analyze::Analyzer;
use audfprint_rs::decode::decode_to_mono_11025;
use audfprint_rs::r#match::{format_match, Matcher};
use audfprint_rs::store::Store;

const USAGE: &str =
    "usage: audfprint-rs (match|add|new|list|remove) --dbase <path> [options] <file>...

options:
  --dbase <path>       fingerprint database (required)
  --density <n>        hashes per second [default: 20]
  --samplerate <n>     analysis sample rate [default: 11025]
  --shifts <n>         part-frame shifts [default: 0 = 4 for match, 1 for add]
  --maxtimebits <n>    accepted, ignored (the store keeps full times)
  --maxtime <n>        accepted, ignored (the store keeps full times)
  --hashbits <n>       accepted, ignored (no fixed hash buckets)
  --bucketsize <n>     accepted, ignored (no fixed hash buckets)
  --ncores <n>         accepted, ignored (single-threaded)
  --match-win <n>      match: tolerable frame skew [default: 2]
  --min-count <n>      match: minimum matching hashes [default: 5]
  --max-matches <n>    match: maximum matches to report [default: 1]
  --search-depth <n>   match: how far down the ranking to look [default: 100]
  --time-quantile <n>  match: time-range quantile [default: 0.05]
  --find-time-range    match: report the time range of the match
  --sortbytime         match: sort matches by time skew
  --exact-count        accepted, ignored (approximate counts only)
  --verbose <n>        0 for terse match output [default: 1]";

/// The subcommands, matching the Python audfprint CLI.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Command {
    Match,
    Add,
    New,
    List,
    Remove,
}

/// A parsed invocation.
#[derive(Debug)]
struct Args {
    command: Command,
    dbase: PathBuf,
    files: Vec<PathBuf>,
    density: f64,
    samplerate: i64,
    shifts: usize,
    match_win: i32,
    min_count: i64,
    max_matches: usize,
    search_depth: usize,
    time_quantile: f64,
    find_time_range: bool,
    sort_by_time: bool,
    verbose: i64,
    /// Options that were passed but have no effect, one warning
    /// each, printed to stderr before the command runs.
    warnings: Vec<String>,
}

/// Value-taking options, accepted for compatibility with the Python CLI.
const VALUE_OPTIONS: &[&str] = &[
    "--dbase",
    "--density",
    "--samplerate",
    "--shifts",
    "--maxtimebits",
    "--maxtime",
    "--hashbits",
    "--bucketsize",
    "--ncores",
    "--match-win",
    "--min-count",
    "--max-matches",
    "--search-depth",
    "--time-quantile",
    "--verbose",
];

/// Boolean options, accepted for compatibility with the Python CLI.
const FLAG_OPTIONS: &[&str] = &["--find-time-range", "--sortbytime", "--exact-count"];

/// The reason an accepted option has no effect, for the warning.
fn ignored_reason(flag: &str) -> &'static str {
    match flag {
        "--maxtimebits" | "--maxtime" => "the store keeps full frame times",
        "--hashbits" | "--bucketsize" => "the store has no fixed hash buckets",
        "--ncores" => "audfprint-rs is single-threaded",
        "--exact-count" => "only approximate counts are implemented",
        _ => unreachable!(),
    }
}

/// Record the warning for an ignored option, once per option.
fn warn_ignored(warnings: &mut Vec<String>, flag: &str) {
    let warning = format!(
        "warning: {flag} is accepted but ignored ({})",
        ignored_reason(flag)
    );
    if !warnings.contains(&warning) {
        warnings.push(warning);
    }
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut command: Option<Command> = None;
    let mut dbase: Option<PathBuf> = None;
    let mut files: Vec<PathBuf> = vec![];
    let mut density = 20.0f64;
    let mut samplerate = 11025i64;
    let mut shifts = 0usize;
    let mut match_win = 2i32;
    let mut min_count = 5i64;
    let mut max_matches = 1usize;
    let mut search_depth = 100usize;
    let mut time_quantile = 0.05f64;
    let mut find_time_range = false;
    let mut sort_by_time = false;
    let mut verbose = 1i64;
    let mut warnings: Vec<String> = vec![];
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].clone();
        let (flag, inline_val) = match arg.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f.to_string(), Some(v.to_string())),
            _ => (arg.clone(), None),
        };
        if VALUE_OPTIONS.contains(&flag.as_str()) {
            let value = match inline_val {
                Some(v) => {
                    if v.is_empty() {
                        return Err(format!("{flag} needs a value"));
                    }
                    v
                }
                None => {
                    i += 1;
                    args.get(i)
                        .cloned()
                        .ok_or_else(|| format!("{flag} needs a value"))?
                }
            };
            let parse_num = |what: &str| -> Result<f64, String> {
                value
                    .parse::<f64>()
                    .map_err(|_| format!("{flag} needs a number, got {what}"))
            };
            match flag.as_str() {
                "--dbase" => dbase = Some(PathBuf::from(value)),
                "--density" => density = parse_num(&value)?,
                "--samplerate" => samplerate = parse_num(&value)? as i64,
                "--shifts" => shifts = parse_num(&value)? as usize,
                "--match-win" => match_win = parse_num(&value)? as i32,
                "--min-count" => min_count = parse_num(&value)? as i64,
                "--max-matches" => max_matches = parse_num(&value)? as usize,
                "--search-depth" => search_depth = parse_num(&value)? as usize,
                "--time-quantile" => time_quantile = parse_num(&value)?,
                "--verbose" => verbose = parse_num(&value)? as i64,
                // Accepted for CLI compatibility; the sqlite store has
                // no fixed buckets and keeps full frame times.
                "--maxtimebits" | "--maxtime" | "--hashbits" | "--bucketsize" | "--ncores" => {
                    warn_ignored(&mut warnings, flag.as_str());
                }
                _ => unreachable!(),
            }
        } else if FLAG_OPTIONS.contains(&flag.as_str()) {
            if inline_val.is_some() {
                return Err(format!("{flag} takes no value"));
            }
            match flag.as_str() {
                "--find-time-range" => find_time_range = true,
                "--sortbytime" => sort_by_time = true,
                // Accepted for CLI compatibility; only the approximate
                // counts are implemented, so the flag is dropped.
                "--exact-count" => warn_ignored(&mut warnings, flag.as_str()),
                _ => unreachable!(),
            }
        } else if flag.starts_with("--") {
            return Err(format!("unknown option: {flag}"));
        } else if command.is_none() {
            command = Some(match arg.as_str() {
                "match" => Command::Match,
                "add" => Command::Add,
                "new" => Command::New,
                "list" => Command::List,
                "remove" => Command::Remove,
                other => return Err(format!("unknown subcommand: {other}")),
            });
        } else {
            files.push(PathBuf::from(arg));
        }
        i += 1;
    }
    let command = command
        .ok_or_else(|| "missing subcommand: match, add, new, list, or remove".to_string())?;
    let dbase = dbase.ok_or_else(|| "missing --dbase <path>".to_string())?;
    match command {
        Command::Match | Command::Add | Command::New => {
            if files.is_empty() {
                return Err("missing <audio-file>".to_string());
            }
        }
        Command::Remove => {
            if files.is_empty() {
                return Err("missing <track-name>".to_string());
            }
        }
        Command::List => {}
    }
    Ok(Args {
        command,
        dbase,
        files,
        density,
        samplerate,
        shifts,
        match_win,
        min_count,
        max_matches,
        search_depth,
        time_quantile,
        find_time_range,
        sort_by_time,
        verbose,
        warnings,
    })
}

/// Fingerprint one audio file into sorted (time, hash) pairs, as
/// Python's `wavfile2hashes`. `shifts` is the part-frame shift count
/// (4 for match, 1 for add when the caller passes 0, as Python
/// defaults it). Returns the hashes and the duration.
fn fingerprint_file(
    path: &PathBuf,
    density: f64,
    shifts: usize,
) -> Result<(Vec<(i32, i32)>, f64), String> {
    let samples = decode_to_mono_11025(path)?;
    let dur = samples.len() as f64 / audfprint_rs::analyze::TARGET_SR as f64;
    let analyzer = Analyzer::new(density);
    Ok((analyzer.analyze_pcm_shifted(&samples, shifts), dur))
}

/// The effective shift count: an explicit --shifts wins, else 4 for
/// match and 1 for add/new, as Python's setup_analyzer defaults it.
fn effective_shifts(requested: usize, command: Command) -> usize {
    if requested != 0 {
        requested
    } else if command == Command::Match {
        4
    } else {
        1
    }
}

fn run(args: Args) -> Result<(), String> {
    let started = Instant::now();
    match args.command {
        Command::New | Command::Add => {
            let mut store = if args.command == Command::New {
                Store::create(&args.dbase, args.samplerate)?
            } else {
                Store::open(&args.dbase)?
            };
            let mut total_hashes = 0usize;
            let mut total_dur = 0.0f64;
            let shifts = effective_shifts(args.shifts, args.command);
            for (ix, file) in args.files.iter().enumerate() {
                println!("ingesting #{ix}: {} ...", file.display());
                let (hashes, dur) = fingerprint_file(file, args.density, shifts)?;
                total_hashes += hashes.len();
                total_dur += dur;
                // The stored name is the path passed to `add`, as
                // Python stores it.
                store.add_track(&file.to_string_lossy(), &hashes)?;
            }
            println!(
                "Added {total_hashes} hashes ({:.1} hashes/sec)",
                total_hashes as f64 / total_dur.max(1e-9)
            );
            println!(
                "Processed {} files ({:.1} s total dur) in {:.1} s = {:.3} x RT",
                args.files.len(),
                total_dur,
                started.elapsed().as_secs_f64(),
                started.elapsed().as_secs_f64() / total_dur.max(1e-9)
            );
            Ok(())
        }
        Command::Match => {
            let mut store = Store::open(&args.dbase)?;
            let tracks = store.list_tracks()?;
            let matcher = Matcher {
                window: args.match_win,
                threshcount: args.min_count,
                max_returns: args.max_matches,
                search_depth: args.search_depth,
                sort_by_time: args.sort_by_time,
                find_time_range: args.find_time_range,
                time_quantile: args.time_quantile,
            };
            let mut total_dur = 0.0f64;
            let shifts = effective_shifts(args.shifts, args.command);
            for file in &args.files {
                let (hashes, dur) = fingerprint_file(file, args.density, shifts)?;
                total_dur += dur;
                let results = matcher.match_hashes(&mut store, &hashes, &tracks)?;
                let query = file.to_string_lossy();
                if results.is_empty() {
                    if args.verbose != 0 {
                        println!("NOMATCH {query} {dur:.1} sec {} raw hashes", hashes.len());
                    } else {
                        println!("{query}\t");
                    }
                } else if args.verbose != 0 {
                    for m in &results {
                        println!("{}", format_match(m, &query));
                    }
                } else {
                    for m in &results {
                        println!("{query}\t{}", m.track_name);
                    }
                }
            }
            println!(
                "Processed {} files ({:.1} s total dur) in {:.1} s = {:.3} x RT",
                args.files.len(),
                total_dur,
                started.elapsed().as_secs_f64(),
                started.elapsed().as_secs_f64() / total_dur.max(1e-9)
            );
            Ok(())
        }
        Command::List => {
            let store = Store::open(&args.dbase)?;
            for track in store.list_tracks()? {
                println!("{} ({} hashes)", track.name, track.hashes);
            }
            Ok(())
        }
        Command::Remove => {
            let mut store = Store::open(&args.dbase)?;
            let names: Vec<String> = args
                .files
                .iter()
                .map(|f| f.to_string_lossy().into_owned())
                .collect();
            let removed = store.remove_tracks(&names)?;
            for track in removed {
                println!("Removed {} ({} hashes).", track.name, track.hashes);
            }
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    let argv: Vec<String> = env::args().skip(1).collect();
    if argv.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return ExitCode::from(0);
    }
    match parse_args(&argv) {
        Ok(args) => {
            for warning in &args.warnings {
                eprintln!("{warning}");
            }
            match run(args) {
                Ok(()) => ExitCode::from(0),
                Err(msg) => {
                    eprintln!("audfprint-rs: {msg}");
                    ExitCode::from(1)
                }
            }
        }
        Err(msg) => {
            eprintln!("audfprint-rs: {msg}");
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn valid_match_args_parse() {
        let parsed = parse_args(&args(&[
            "match",
            "--dbase",
            "/tmp/test.db",
            "--density",
            "20",
            "--find-time-range",
            "--min-count",
            "200",
            "--max-matches",
            "100",
            "--sortbytime",
            "test-123.mp3",
        ]))
        .unwrap();
        assert_eq!(parsed.command, Command::Match);
        assert_eq!(parsed.dbase, PathBuf::from("/tmp/test.db"));
        assert_eq!(parsed.files, vec![PathBuf::from("test-123.mp3")]);
        assert_eq!(parsed.density, 20.0);
        assert_eq!(parsed.min_count, 200);
        assert_eq!(parsed.max_matches, 100);
        assert!(parsed.find_time_range);
        assert!(parsed.sort_by_time);
    }

    #[test]
    fn equals_form_values_parse() {
        let parsed = parse_args(&args(&["add", "--dbase=/tmp/x.db", "f.mp3"])).unwrap();
        assert_eq!(parsed.command, Command::Add);
    }

    #[test]
    fn unknown_subcommand_is_rejected() {
        assert!(parse_args(&args(&["frobnicate", "--dbase", "x.db", "f.mp3"])).is_err());
    }

    #[test]
    fn missing_dbase_is_rejected() {
        assert!(parse_args(&args(&["add", "f.mp3"])).is_err());
    }

    #[test]
    fn list_needs_no_file_and_remove_needs_names() {
        assert!(parse_args(&args(&["list", "--dbase", "x.db"])).is_ok());
        assert!(parse_args(&args(&["remove", "--dbase", "x.db"])).is_err());
        assert!(parse_args(&args(&["remove", "--dbase", "x.db", "a.mp3"])).is_ok());
    }

    #[test]
    fn production_flags_parse() {
        // The exact production flags.
        let parsed = parse_args(&args(&[
            "match",
            "--dbase",
            "/tmp/test.db",
            "--density",
            "100",
            "--samplerate",
            "11025",
            "--maxtimebits",
            "18",
            "--ncores",
            "4",
            "--find-time-range",
            "--min-count",
            "200",
            "--max-matches",
            "100",
            "--sortbytime",
            "f.mp3",
        ]))
        .unwrap();
        assert_eq!(parsed.density, 100.0);
        assert_eq!(parsed.samplerate, 11025);
        assert_eq!(parsed.min_count, 200);
    }

    #[test]
    fn ignored_options_warn_once_each() {
        let parsed = parse_args(&args(&[
            "add",
            "--dbase",
            "x.db",
            "--maxtimebits",
            "18",
            "--maxtimebits",
            "20",
            "--ncores",
            "4",
            "--exact-count",
            "f.mp3",
        ]))
        .unwrap();
        assert_eq!(parsed.warnings.len(), 3);
        assert!(parsed.warnings[0].contains("--maxtimebits"));
        assert!(parsed.warnings[1].contains("--ncores"));
        assert!(parsed.warnings[2].contains("--exact-count"));
        for w in &parsed.warnings {
            assert!(w.starts_with("warning: "));
            assert!(w.contains("accepted but ignored"));
        }
    }

    #[test]
    fn used_options_do_not_warn() {
        let parsed = parse_args(&args(&[
            "match",
            "--dbase",
            "x.db",
            "--density",
            "100",
            "--find-time-range",
            "--min-count",
            "200",
            "f.mp3",
        ]))
        .unwrap();
        assert!(parsed.warnings.is_empty());
    }
}
