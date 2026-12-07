//! The sqlite fingerprint store: one database per feed.
//!
//! This replaces the Python hash table, which is a fixed
//! 2^20-bucket x 100-deep array of uint32 pickled (gzipped) to disk
//! on every add. That design has two costs the Rust store removes:
//! the whole table is rewritten on every add (ingest grows with db
//! size), and buckets over 100 entries drop hashes by reservoir
//! sampling. The sqlite store keeps every hash, adds incrementally,
//! and is indexed by hash for the match lookup.
//!
//! Schema:
//!   meta   -- key/value: format version, samplerate.
//!   tracks -- one row per stored track: the name (the path passed to
//!             `add`, as Python stores it), the hash count, and
//!             `added_at`, the time the track was last seen. The name
//!             is historical: a match refreshes it (see
//!             `touch_tracks`), so it means "last added or matched",
//!             and the caller's 30-day pruning reads it as the
//!             last-seen time.
//!   hashes -- one row per (hash, track, time); WITHOUT ROWID so the
//!             rows live in the (hash, track_id, time) B-tree itself,
//!             with no separate rowid table. Times are full frame
//!             counts, not truncated to maxtimebits: Python wraps
//!             times past 2^18 frames (~101 min) and the match breaks
//!             for longer tracks; the Rust store has no such limit.
//!
//! Pruning (30-day retention, 800MB total cap) is not implemented
//! here: it is left to the caller, which drives `list` and
//! `remove` against this CLI, exactly as it did against the Python
//! tool. What the store must provide for that is `list` and
//! `remove`, plus a file size that reflects the live data -- hence
//! `remove` runs VACUUM after deleting (auto_vacuum alone cannot
//! compact the half-empty pages a whole-track delete leaves in the
//! (hash, track, time) B-tree, and the caller measures the
//! cap from the file size).

use std::path::Path;

use rusqlite::{params, Connection};

pub const SCHEMA_VERSION: i64 = 1;

/// Seconds since the Unix epoch, for `added_at`.
fn now_unix() -> Result<i64, String> {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| format!("cannot read clock: {e}"))
        .map(|d| d.as_secs() as i64)
}

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tracks (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    hashes INTEGER NOT NULL,
    added_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS hashes (
    hash INTEGER NOT NULL,
    track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    time INTEGER NOT NULL,
    PRIMARY KEY (hash, track_id, time)
) WITHOUT ROWID;
";

/// One stored (track, time) hit for a query hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hit {
    pub track_id: i64,
    /// Stored frame time minus the query frame time.
    pub skew: i32,
    /// The query frame time.
    pub query_time: i32,
}

/// One row of the tracks table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackInfo {
    pub id: i64,
    pub name: String,
    pub hashes: i64,
}

pub struct Store {
    conn: Connection,
}

impl Store {
    fn open_with_pragmas(path: &Path) -> Result<Connection, String> {
        let conn =
            Connection::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        conn.execute_batch(
            "PRAGMA foreign_keys = ON;
             PRAGMA synchronous = NORMAL;",
        )
        .map_err(|e| format!("cannot set pragmas on {}: {e}", path.display()))?;
        Ok(conn)
    }

    /// Create a fresh database, overwriting an existing file the way
    /// Python's `new` overwrites the pickle on save.
    pub fn create(path: &Path, samplerate: i64) -> Result<Store, String> {
        if path.exists() {
            std::fs::remove_file(path)
                .map_err(|e| format!("cannot remove existing {}: {e}", path.display()))?;
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
            }
        }
        let conn = Self::open_with_pragmas(path)?;
        conn.execute_batch("PRAGMA auto_vacuum = FULL;")
            .map_err(|e| format!("cannot set auto_vacuum on {}: {e}", path.display()))?;
        conn.execute_batch(SCHEMA)
            .map_err(|e| format!("cannot create schema in {}: {e}", path.display()))?;
        conn.execute(
            "INSERT INTO meta (key, value) VALUES ('version', ?1)",
            params![SCHEMA_VERSION.to_string()],
        )
        .map_err(|e| format!("cannot write meta in {}: {e}", path.display()))?;
        conn.execute(
            "INSERT INTO meta (key, value) VALUES ('samplerate', ?1)",
            params![samplerate.to_string()],
        )
        .map_err(|e| format!("cannot write meta in {}: {e}", path.display()))?;
        Ok(Store { conn })
    }

    /// Open an existing database. Errors if the file is missing or
    /// the schema version is not one this code writes.
    pub fn open(path: &Path) -> Result<Store, String> {
        if !path.exists() {
            return Err(format!("no such fingerprint database: {}", path.display()));
        }
        let conn = Self::open_with_pragmas(path)?;
        let version: String = conn
            .query_row("SELECT value FROM meta WHERE key = 'version'", [], |row| {
                row.get(0)
            })
            .map_err(|e| format!("{}: cannot read schema version ({e})", path.display()))?;
        if version != SCHEMA_VERSION.to_string() {
            return Err(format!(
                "{}: schema version {version} (expected {})",
                path.display(),
                SCHEMA_VERSION
            ));
        }
        Ok(Store { conn })
    }

    /// Add a track's hashes, by the name passed to `add`. Adding the
    /// same name twice is idempotent: the (hash, track, time) rows
    /// already stored are kept, and the hash count is the number of
    /// rows stored for the track.
    pub fn add_track(&mut self, name: &str, hashes: &[(i32, i32)]) -> Result<TrackInfo, String> {
        let tx = self
            .conn
            .transaction()
            .map_err(|e| format!("cannot start transaction: {e}"))?;
        let added_at = now_unix()?;
        tx.execute(
            "INSERT OR IGNORE INTO tracks (name, hashes, added_at) VALUES (?1, 0, ?2)",
            params![name, added_at],
        )
        .map_err(|e| format!("cannot insert track {name}: {e}"))?;
        let id: i64 = tx
            .query_row(
                "SELECT id FROM tracks WHERE name = ?1",
                params![name],
                |row| row.get(0),
            )
            .map_err(|e| format!("cannot look up track {name}: {e}"))?;
        {
            let mut stmt = tx
                .prepare("INSERT OR IGNORE INTO hashes (hash, track_id, time) VALUES (?1, ?2, ?3)")
                .map_err(|e| format!("cannot prepare hash insert: {e}"))?;
            for &(time, hash) in hashes {
                stmt.execute(params![hash, id, time])
                    .map_err(|e| format!("cannot insert hash for {name}: {e}"))?;
            }
        }
        tx.execute(
            "UPDATE tracks SET hashes = (SELECT COUNT(*) FROM hashes WHERE track_id = ?1) WHERE id = ?1",
            params![id],
        )
        .map_err(|e| format!("cannot update hash count for {name}: {e}"))?;
        let info = tx
            .query_row(
                "SELECT id, name, hashes FROM tracks WHERE id = ?1",
                params![id],
                |row| {
                    Ok(TrackInfo {
                        id: row.get(0)?,
                        name: row.get(1)?,
                        hashes: row.get(2)?,
                    })
                },
            )
            .map_err(|e| format!("cannot read back track {name}: {e}"))?;
        tx.commit()
            .map_err(|e| format!("cannot commit add of {name}: {e}"))?;
        Ok(info)
    }

    /// Refresh `added_at` for the given tracks to now, so a track
    /// that keeps matching does not expire. `added_at` is a
    /// historical name: it records when the track was last seen
    /// (added, or matched since), not when it was first added.
    /// The caller prunes by `added_at`, so this is what keeps a
    /// still-airing clip in the database.
    pub fn touch_tracks(&mut self, ids: &[i64]) -> Result<(), String> {
        if ids.is_empty() {
            return Ok(());
        }
        let now = now_unix()?;
        let tx = self
            .conn
            .transaction()
            .map_err(|e| format!("cannot start touch transaction: {e}"))?;
        {
            let mut stmt = tx
                .prepare("UPDATE tracks SET added_at = ?1 WHERE id = ?2")
                .map_err(|e| format!("cannot prepare touch: {e}"))?;
            for &id in ids {
                stmt.execute(params![now, id])
                    .map_err(|e| format!("cannot touch track {id}: {e}"))?;
            }
        }
        tx.commit()
            .map_err(|e| format!("cannot commit touch: {e}"))?;
        Ok(())
    }

    /// All stored tracks, in insertion order, as Python's `list`
    /// prints them.
    pub fn list_tracks(&self) -> Result<Vec<TrackInfo>, String> {
        let mut stmt = self
            .conn
            .prepare("SELECT id, name, hashes FROM tracks ORDER BY id")
            .map_err(|e| format!("cannot prepare track list: {e}"))?;
        let rows = stmt
            .query_map([], |row| {
                Ok(TrackInfo {
                    id: row.get(0)?,
                    name: row.get(1)?,
                    hashes: row.get(2)?,
                })
            })
            .map_err(|e| format!("cannot list tracks: {e}"))?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("cannot list tracks: {e}"))
    }

    /// Remove tracks by stored name, returning the removed tracks
    /// with their hash counts (for the "Removed ..." message).
    /// Errors if a name is not stored, as Python's `remove` does.
    /// The hashes go with the track (ON DELETE CASCADE).
    pub fn remove_tracks(&mut self, names: &[String]) -> Result<Vec<TrackInfo>, String> {
        let tx = self
            .conn
            .transaction()
            .map_err(|e| format!("cannot start transaction: {e}"))?;
        let mut removed = vec![];
        for name in names {
            let info = tx
                .query_row(
                    "SELECT id, name, hashes FROM tracks WHERE name = ?1",
                    params![name],
                    |row| {
                        Ok(TrackInfo {
                            id: row.get(0)?,
                            name: row.get(1)?,
                            hashes: row.get(2)?,
                        })
                    },
                )
                .map_err(|_| format!("track not in database: {name}"))?;
            tx.execute("DELETE FROM tracks WHERE name = ?1", params![name])
                .map_err(|e| format!("cannot remove {name}: {e}"))?;
            removed.push(info);
        }
        tx.commit()
            .map_err(|e| format!("cannot commit removal: {e}"))?;
        // Rebuild the file so its size reflects the live data.
        // Removing a track deletes rows spread through the
        // (hash, track, time) B-tree, leaving half-empty pages that
        // auto_vacuum cannot compact; the caller measures the
        // cap from the file size, so a sparse file would prune
        // tracks early. VACUUM runs once per remove call, which is
        // once per prune batch at most.
        self.conn
            .execute_batch("VACUUM")
            .map_err(|e| format!("cannot vacuum after removal: {e}"))?;
        Ok(removed)
    }

    /// All (track, skew, query_time) hits for the query hashes: every
    /// stored (track, time) whose hash equals a query hash, with the
    /// skew being the stored time minus the query time. This is
    /// Python's `get_hits`, streamed out of one join instead of a
    /// per-hash lookup.
    pub fn hits_for_query(&mut self, query: &[(i32, i32)]) -> Result<Vec<Hit>, String> {
        // A failed earlier call can leave the temp table behind; drop
        // it first so this call always starts clean.
        self.conn
            .execute_batch("DROP TABLE IF EXISTS query_tmp")
            .map_err(|e| format!("cannot drop stale query temp table: {e}"))?;
        self.conn
            .execute_batch(
                "CREATE TEMP TABLE query_tmp (time INTEGER NOT NULL, hash INTEGER NOT NULL)",
            )
            .map_err(|e| format!("cannot create query temp table: {e}"))?;
        {
            let tx = self
                .conn
                .transaction()
                .map_err(|e| format!("cannot start query transaction: {e}"))?;
            {
                let mut stmt = tx
                    .prepare("INSERT INTO query_tmp (time, hash) VALUES (?1, ?2)")
                    .map_err(|e| format!("cannot prepare query insert: {e}"))?;
                for &(time, hash) in query {
                    stmt.execute(params![time, hash])
                        .map_err(|e| format!("cannot insert query hash: {e}"))?;
                }
            }
            tx.commit()
                .map_err(|e| format!("cannot commit query insert: {e}"))?;
        }
        let mut stmt = self
            .conn
            .prepare(
                "SELECT h.track_id, h.time, q.time FROM hashes h \
                 JOIN query_tmp q ON h.hash = q.hash",
            )
            .map_err(|e| format!("cannot prepare hit query: {e}"))?;
        let rows = stmt
            .query_map([], |row| {
                let track_id: i64 = row.get(0)?;
                let stored_time: i32 = row.get(1)?;
                let query_time: i32 = row.get(2)?;
                Ok(Hit {
                    track_id,
                    skew: stored_time - query_time,
                    query_time,
                })
            })
            .map_err(|e| format!("cannot run hit query: {e}"))?;
        let hits = rows
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("cannot read hits: {e}"))?;
        self.conn
            .execute_batch("DROP TABLE query_tmp")
            .map_err(|e| format!("cannot drop query temp table: {e}"))?;
        Ok(hits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn tmp_db(tag: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "audfprint-rs-store-test-{tag}-{}.db",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&p);
        p
    }

    #[test]
    fn create_add_list_remove_round_trip() {
        let path = tmp_db("roundtrip");
        let mut store = Store::create(&path, 11025).unwrap();
        let hashes = vec![(0, 11), (5, 22), (9, 33)];
        let info = store.add_track("track-a.mp3", &hashes).unwrap();
        assert_eq!(info.name, "track-a.mp3");
        assert_eq!(info.hashes, 3);
        let listed = store.list_tracks().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "track-a.mp3");
        assert_eq!(listed[0].hashes, 3);
        let removed = store.remove_tracks(&["track-a.mp3".to_string()]).unwrap();
        assert_eq!(removed.len(), 1);
        assert_eq!(removed[0].name, "track-a.mp3");
        assert_eq!(removed[0].hashes, 3);
        assert!(store.list_tracks().unwrap().is_empty());
        // The hashes went with the track: no hits remain.
        assert!(store.hits_for_query(&hashes).unwrap().is_empty());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn touch_refreshes_added_at() {
        let path = tmp_db("touch");
        let mut store = Store::create(&path, 11025).unwrap();
        store.add_track("a.mp3", &[(0, 11)]).unwrap();
        let id = store.list_tracks().unwrap()[0].id;
        // Backdate the track, then touch it: `added_at` must come
        // forward to about now.
        store
            .conn
            .execute("UPDATE tracks SET added_at = 1000 WHERE id = ?1", [id])
            .unwrap();
        store.touch_tracks(&[id]).unwrap();
        let added_at: i64 = store
            .conn
            .query_row(
                "SELECT added_at FROM tracks WHERE id = ?1",
                [id],
                |row| row.get(0),
            )
            .unwrap();
        assert!(added_at > 1000);
        assert!(now_unix().unwrap() - added_at < 60);
        // Touching nothing is a no-op.
        assert!(store.touch_tracks(&[]).is_ok());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn add_same_name_twice_is_idempotent() {
        let path = tmp_db("idempotent");
        let mut store = Store::create(&path, 11025).unwrap();
        let hashes = vec![(0, 11), (5, 22)];
        store.add_track("same.mp3", &hashes).unwrap();
        let info = store.add_track("same.mp3", &hashes).unwrap();
        assert_eq!(info.hashes, 2);
        assert_eq!(store.list_tracks().unwrap().len(), 1);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn remove_unknown_name_errors() {
        let path = tmp_db("unknown");
        let mut store = Store::create(&path, 11025).unwrap();
        assert!(store.remove_tracks(&["nope.mp3".to_string()]).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn open_missing_db_errors() {
        let path = tmp_db("missing");
        assert!(Store::open(&path).is_err());
    }

    #[test]
    fn hits_carry_skew_and_query_time() {
        let path = tmp_db("hits");
        let mut store = Store::create(&path, 11025).unwrap();
        // Track stored at times 100, 105 with hashes 11, 22.
        store.add_track("a.mp3", &[(100, 11), (105, 22)]).unwrap();
        // Query with the same hashes at times 10, 15: skew +90.
        let hits = store.hits_for_query(&[(10, 11), (15, 22)]).unwrap();
        assert_eq!(hits.len(), 2);
        assert!(hits.iter().all(|h| h.skew == 90));
        assert_eq!(
            hits.iter().map(|h| h.query_time).collect::<Vec<_>>(),
            vec![10, 15]
        );
        let _ = std::fs::remove_file(&path);
    }
}
