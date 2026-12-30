//! SQLite + FTS5 persistent storage layer for `graft-core`.
//!
//! All state is stored centrally under `~/.graft/graft.db` (or a caller-supplied path /
//! in-memory database for tests), keeping target repositories completely untouched.

use std::cell::Cell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;
use std::time::{Duration, Instant};

use rusqlite::{params, params_from_iter, Connection, ErrorCode, OptionalExtension, Row};
use uuid::Uuid;

use crate::error::{GraftError, Result};
use crate::models::{
    compute_translation_source_hash, normalize_lang_code, now_rfc3339, ClearAutoNodesOutcome,
    CreateNodeInput, Edge, EdgeKind, Node, NodeKind, NodeStatus, NodeTranslation, Session,
    ToolKind, Topic, TopicGraph, TopicStatus, UpdateNodeInput, UpsertNodeTranslationInput,
    UpsertSessionInput, VerdictBy, Workspace,
};
use crate::{DEFAULT_DB_FILENAME, GRAFT_HOME_DIR};

const CURRENT_SCHEMA_VERSION: i64 = 2;

const SCHEMA_V1: &str = r#"
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS workspaces (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    root_path TEXT NOT NULL UNIQUE,
    active_topic_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS topics (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active',
    revision INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_topics_workspace
    ON topics(workspace_id, status, updated_at DESC);

CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    topic_id TEXT NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'proposed',
    verdict_reason TEXT,
    verdict_by TEXT,
    is_global_redline INTEGER NOT NULL DEFAULT 0,
    human_locked INTEGER NOT NULL DEFAULT 0,
    source_tool TEXT,
    source_session_id TEXT,
    file_anchors_json TEXT NOT NULL DEFAULT '[]',
    confidence REAL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_nodes_topic
    ON nodes(topic_id, kind, status);

CREATE INDEX IF NOT EXISTS idx_nodes_workspace_redline
    ON nodes(workspace_id, is_global_redline, status);

CREATE TABLE IF NOT EXISTS edges (
    id TEXT PRIMARY KEY,
    topic_id TEXT NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
    from_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    to_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(from_id, to_id, kind)
);

CREATE INDEX IF NOT EXISTS idx_edges_from ON edges(from_id, kind);
CREATE INDEX IF NOT EXISTS idx_edges_to ON edges(to_id, kind);
CREATE INDEX IF NOT EXISTS idx_edges_topic ON edges(topic_id);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    workspace_id TEXT REFERENCES workspaces(id) ON DELETE SET NULL,
    topic_id TEXT REFERENCES topics(id) ON DELETE SET NULL,
    tool TEXT NOT NULL,
    external_session_id TEXT,
    log_path TEXT NOT NULL UNIQUE,
    cwd TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    byte_offset INTEGER NOT NULL DEFAULT 0,
    line_cursor INTEGER NOT NULL DEFAULT 0,
    epoch INTEGER NOT NULL DEFAULT 0,
    is_active INTEGER NOT NULL DEFAULT 1,
    last_event_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sessions_workspace_active
    ON sessions(workspace_id, is_active, last_event_at DESC);

CREATE INDEX IF NOT EXISTS idx_sessions_recent
    ON sessions(last_event_at DESC);

CREATE TABLE IF NOT EXISTS kv_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
    title,
    detail,
    verdict_reason,
    content='nodes',
    content_rowid='rowid',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS nodes_ai AFTER INSERT ON nodes BEGIN
    INSERT INTO nodes_fts(rowid, title, detail, verdict_reason)
    VALUES (new.rowid, new.title, new.detail, COALESCE(new.verdict_reason, ''));
END;

CREATE TRIGGER IF NOT EXISTS nodes_ad AFTER DELETE ON nodes BEGIN
    INSERT INTO nodes_fts(nodes_fts, rowid, title, detail, verdict_reason)
    VALUES ('delete', old.rowid, old.title, old.detail, COALESCE(old.verdict_reason, ''));
END;

CREATE TRIGGER IF NOT EXISTS nodes_au AFTER UPDATE ON nodes BEGIN
    INSERT INTO nodes_fts(nodes_fts, rowid, title, detail, verdict_reason)
    VALUES ('delete', old.rowid, old.title, old.detail, COALESCE(old.verdict_reason, ''));
    INSERT INTO nodes_fts(rowid, title, detail, verdict_reason)
    VALUES (new.rowid, new.title, new.detail, COALESCE(new.verdict_reason, ''));
END;
"#;

const SCHEMA_V2: &str = r#"
CREATE TABLE IF NOT EXISTS node_translations (
    node_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    lang TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    title TEXT NOT NULL,
    detail TEXT NOT NULL,
    verdict_reason TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (node_id, lang)
);

CREATE INDEX IF NOT EXISTS idx_node_translations_lang
    ON node_translations(lang);
"#;

/// Returns the default Graft SQLite database path: `~/.graft/graft.db`.
pub fn default_db_path() -> Result<PathBuf> {
    let home = dirs::home_dir()
        .ok_or_else(|| GraftError::Config("could not resolve user home directory".to_string()))?;
    Ok(home.join(GRAFT_HOME_DIR).join(DEFAULT_DB_FILENAME))
}

fn is_empty_path(path: &Path) -> bool {
    path.as_os_str().to_string_lossy().trim().is_empty()
}

fn clamp_sql_limit(limit: usize) -> i64 {
    limit.min(i64::MAX as usize) as i64
}

fn is_sqlite_busy_or_locked(err: &GraftError) -> bool {
    matches!(
        err,
        GraftError::Db(rusqlite::Error::SqliteFailure(sql_err, _))
            if matches!(sql_err.code, ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked)
    )
}

fn retry_on_sqlite_busy<T, F>(mut op: F) -> Result<T>
where
    F: FnMut() -> Result<T>,
{
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut backoff_ms: u64 = 5;
    loop {
        match op() {
            Ok(val) => return Ok(val),
            Err(err) if is_sqlite_busy_or_locked(&err) && Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(backoff_ms));
                backoff_ms = (backoff_ms * 2).min(50);
            }
            Err(err) => return Err(err),
        }
    }
}

/// Canonicalizes a workspace path reliably whether or not it currently exists on disk.
///
/// - Existing paths are canonicalized via `std::fs::canonicalize`.
/// - Non-existent paths walk up to their deepest existing ancestor while preserving
///   `ParentDir` (`..`) segments, canonicalize that ancestor, re-append the tail,
///   lexically normalize, and re-canonicalize if the resulting path exists.
pub fn canonicalize_workspace_path(path: impl AsRef<Path>) -> PathBuf {
    let input = path.as_ref();
    if let Ok(canon) = std::fs::canonicalize(input) {
        return canon;
    }

    let abs = if input.is_absolute() {
        input.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(input)
    } else {
        input.to_path_buf()
    };

    enum TailComponent {
        Normal(std::ffi::OsString),
        ParentDir,
        CurDir,
    }

    // Walk up component-by-component so `..` (`ParentDir`) is preserved instead of dropped.
    let mut prefix = abs;
    let mut tail: Vec<TailComponent> = Vec::new();
    while !prefix.exists() {
        let Some(last) = prefix.components().next_back() else {
            break;
        };
        match last {
            Component::Normal(seg) => tail.push(TailComponent::Normal(seg.to_os_string())),
            Component::ParentDir => tail.push(TailComponent::ParentDir),
            Component::CurDir => tail.push(TailComponent::CurDir),
            Component::RootDir | Component::Prefix(_) => break,
        }
        if !prefix.pop() {
            break;
        }
    }

    let mut base = if prefix.exists() {
        std::fs::canonicalize(&prefix).unwrap_or(prefix)
    } else {
        prefix
    };

    for seg in tail.into_iter().rev() {
        match seg {
            TailComponent::Normal(s) => base.push(s),
            TailComponent::ParentDir => base.push(".."),
            TailComponent::CurDir => base.push("."),
        }
    }

    let normalized = normalize_lexical_path(&base);
    if normalized.exists() {
        std::fs::canonicalize(&normalized).unwrap_or(normalized)
    } else {
        normalized
    }
}

fn normalize_lexical_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

enum TxKind {
    TopLevel,
    Savepoint(String),
}

/// Panic-safe RAII transaction guard:
/// - At depth 0, uses `BEGIN IMMEDIATE` (for writers, honoring `busy_timeout` under WAL contention)
///   or `BEGIN DEFERRED` (for consistent multi-query read snapshots).
/// - At depth > 0, uses nested `SAVEPOINT` for writers or reuses the active snapshot for readers.
struct TxGuard<'a> {
    conn: &'a Connection,
    depth: &'a Cell<u32>,
    kind: TxKind,
    committed: bool,
}

impl<'a> TxGuard<'a> {
    fn begin_immediate(conn: &'a Connection, depth: &'a Cell<u32>, sp_seq: &'a Cell<u64>) -> Result<Self> {
        let cur = depth.get();
        let kind = if cur == 0 {
            conn.execute_batch("BEGIN IMMEDIATE;")?;
            TxKind::TopLevel
        } else {
            let seq = sp_seq.get().wrapping_add(1);
            sp_seq.set(seq);
            let name = format!("graft_sp_{seq}");
            conn.execute_batch(&format!("SAVEPOINT {name};"))?;
            TxKind::Savepoint(name)
        };
        depth.set(cur + 1);
        Ok(Self {
            conn,
            depth,
            kind,
            committed: false,
        })
    }

    fn begin_deferred(conn: &'a Connection, depth: &'a Cell<u32>) -> Result<Self> {
        debug_assert_eq!(depth.get(), 0);
        conn.execute_batch("BEGIN DEFERRED;")?;
        depth.set(1);
        Ok(Self {
            conn,
            depth,
            kind: TxKind::TopLevel,
            committed: false,
        })
    }

    fn commit(mut self) -> Result<()> {
        match &self.kind {
            TxKind::TopLevel => self.conn.execute_batch("COMMIT;")?,
            TxKind::Savepoint(name) => {
                self.conn
                    .execute_batch(&format!("RELEASE SAVEPOINT {name};"))?;
            }
        }
        self.committed = true;
        self.depth.set(self.depth.get().saturating_sub(1));
        Ok(())
    }
}

impl Drop for TxGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            match &self.kind {
                TxKind::TopLevel => {
                    let _ = self.conn.execute_batch("ROLLBACK;");
                }
                TxKind::Savepoint(name) => {
                    let _ = self.conn.execute_batch(&format!(
                        "ROLLBACK TO SAVEPOINT {name}; RELEASE SAVEPOINT {name};"
                    ));
                }
            }
            self.depth.set(self.depth.get().saturating_sub(1));
        }
    }
}

/// Primary handle to Graft's SQLite + FTS5 reasoning store.
pub struct GraftStore {
    conn: Connection,
    tx_depth: Cell<u32>,
    sp_seq: Cell<u64>,
}

impl GraftStore {
    /// Open the default store at `~/.graft/graft.db`, creating parent directories and running migrations.
    pub fn open_default() -> Result<Self> {
        let path = default_db_path()?;
        Self::open(path)
    }

    /// Open (or create) a Graft SQLite store at an explicit filesystem path.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let conn = Connection::open(path)?;
        Self::init_connection(conn)
    }

    /// Open an isolated in-memory Graft SQLite store (ideal for unit & integration tests).
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::init_connection(conn)
    }

    fn init_connection(conn: Connection) -> Result<Self> {
        // Set busy_timeout FIRST before any lock-acquiring PRAGMAs or migrations.
        conn.execute_batch(
            "PRAGMA busy_timeout = 5000;
             PRAGMA foreign_keys = ON;",
        )?;

        // Switching a fresh/non-WAL database into WAL mode can return immediate SQLITE_BUSY
        // on concurrent open (SQLite skips busy_timeout on shared->exclusive upgrade deadlocks).
        // Query first and retry transient busy/locked errors with short backoff up to 5s.
        retry_on_sqlite_busy(|| {
            let current_mode: String =
                conn.query_row("PRAGMA journal_mode;", [], |row| row.get(0))?;
            if !current_mode.eq_ignore_ascii_case("wal")
                && !current_mode.eq_ignore_ascii_case("memory")
            {
                let _: String =
                    conn.query_row("PRAGMA journal_mode = WAL;", [], |row| row.get(0))?;
            }
            conn.execute_batch("PRAGMA synchronous = NORMAL;")?;
            Ok(())
        })?;

        let store = Self {
            conn,
            tx_depth: Cell::new(0),
            sp_seq: Cell::new(0),
        };
        store.run_migrations()?;
        Ok(store)
    }

    /// Expose the raw SQLite connection inside the crate for `graph.rs` and `compiler.rs`.
    pub(crate) fn conn(&self) -> &Connection {
        &self.conn
    }

    /// Execute `f` inside an immediate write transaction (`BEGIN IMMEDIATE` at depth 0,
    /// nested `SAVEPOINT` at depth > 0), rolling back automatically on error or panic.
    pub(crate) fn with_write_tx<T, F>(&self, f: F) -> Result<T>
    where
        F: FnOnce() -> Result<T>,
    {
        let guard = TxGuard::begin_immediate(&self.conn, &self.tx_depth, &self.sp_seq)?;
        let out = f()?;
        guard.commit()?;
        Ok(out)
    }

    /// Execute `f` inside a consistent read snapshot (`BEGIN DEFERRED` at depth 0,
    /// or participating in the already-open transaction at depth > 0).
    pub(crate) fn with_read_tx<T, F>(&self, f: F) -> Result<T>
    where
        F: FnOnce() -> Result<T>,
    {
        if self.tx_depth.get() > 0 {
            return f();
        }
        let guard = TxGuard::begin_deferred(&self.conn, &self.tx_depth)?;
        let out = f()?;
        guard.commit()?;
        Ok(out)
    }

    fn run_migrations(&self) -> Result<()> {
        // Fast-path read check: avoid acquiring a write lock on open when already migrated.
        let already_migrated = retry_on_sqlite_busy(|| {
            let has_table: bool = self.conn.query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_migrations')",
                [],
                |row| row.get(0),
            )?;
            if !has_table {
                return Ok(false);
            }
            let applied: i64 = self.conn.query_row(
                "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
                [],
                |row| row.get(0),
            )?;
            Ok(applied >= CURRENT_SCHEMA_VERSION)
        })?;
        if already_migrated {
            return Ok(());
        }

        retry_on_sqlite_busy(|| {
            self.with_write_tx(|| {
                self.conn.execute_batch(
                    "CREATE TABLE IF NOT EXISTS schema_migrations (
                        version INTEGER PRIMARY KEY,
                        applied_at TEXT NOT NULL
                    );",
                )?;

                let applied: i64 = self.conn.query_row(
                    "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
                    [],
                    |row| row.get(0),
                )?;

                if applied < 1 {
                    self.conn.execute_batch(SCHEMA_V1)?;
                    self.conn.execute(
                        "INSERT OR REPLACE INTO schema_migrations (version, applied_at) VALUES (1, ?1)",
                        params![now_rfc3339()],
                    )?;
                }
                if applied < 2 {
                    self.conn.execute_batch(SCHEMA_V2)?;
                    self.conn.execute(
                        "INSERT OR REPLACE INTO schema_migrations (version, applied_at) VALUES (2, ?1)",
                        params![now_rfc3339()],
                    )?;
                }
                Ok(())
            })
        })
    }

    // =========================================================================
    // Workspaces CRUD
    // =========================================================================

    /// Look up a workspace by its canonicalized `root_path`, creating it if it does not yet exist.
    pub fn get_or_create_workspace(
        &self,
        root_path: impl AsRef<Path>,
        name: Option<&str>,
    ) -> Result<Workspace> {
        let root_ref = root_path.as_ref();
        if is_empty_path(root_ref) {
            return Err(GraftError::InvalidInput(
                "workspace root_path cannot be empty".to_string(),
            ));
        }
        let canon = canonicalize_workspace_path(root_ref);
        let canon_str = canon.to_string_lossy().to_string();

        self.with_write_tx(|| {
            if let Some(existing) = self.find_workspace_by_canonical_path(&canon_str)? {
                return Ok(existing);
            }

            let display_name = name
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    canon
                        .file_name()
                        .and_then(|n| n.to_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or("workspace")
                        .to_string()
                });

            let id = Uuid::new_v4().to_string();
            let now = now_rfc3339();
            self.conn.execute(
                "INSERT OR IGNORE INTO workspaces (id, name, root_path, active_topic_id, created_at, updated_at)
                 VALUES (?1, ?2, ?3, NULL, ?4, ?4)",
                params![id, display_name, canon_str, now],
            )?;

            self.find_workspace_by_canonical_path(&canon_str)?
                .ok_or_else(|| GraftError::NotFound {
                    entity: "workspace",
                    id: canon_str,
                })
        })
    }

    /// Fetch a workspace by ID.
    pub fn get_workspace(&self, workspace_id: &str) -> Result<Workspace> {
        self.conn
            .query_row(
                "SELECT id, name, root_path, active_topic_id, created_at, updated_at
                 FROM workspaces WHERE id = ?1",
                params![workspace_id],
                row_to_workspace,
            )
            .optional()?
            .ok_or_else(|| GraftError::NotFound {
                entity: "workspace",
                id: workspace_id.to_string(),
            })
    }

    /// Find a workspace matching the canonicalized `root_path` exactly.
    pub fn find_workspace_by_path(&self, root_path: impl AsRef<Path>) -> Result<Option<Workspace>> {
        let root_ref = root_path.as_ref();
        if is_empty_path(root_ref) {
            return Ok(None);
        }
        let canon = canonicalize_workspace_path(root_ref);
        self.find_workspace_by_canonical_path(&canon.to_string_lossy())
    }

    /// Find the deepest registered workspace containing `path` (exact match or ancestor directory).
    pub fn find_workspace_for_path(&self, path: impl AsRef<Path>) -> Result<Option<Workspace>> {
        let path_ref = path.as_ref();
        if is_empty_path(path_ref) {
            return Ok(None);
        }
        let canon = canonicalize_workspace_path(path_ref);
        let workspaces = self.list_workspaces()?;
        let mut best: Option<(usize, Workspace)> = None;
        for ws in workspaces {
            let ws_path = Path::new(&ws.root_path);
            if canon.starts_with(ws_path) {
                let len = ws.root_path.len();
                if best.as_ref().is_none_or(|(best_len, _)| len > *best_len) {
                    best = Some((len, ws));
                }
            }
        }
        Ok(best.map(|(_, ws)| ws))
    }

    fn find_workspace_by_canonical_path(&self, canon: &str) -> Result<Option<Workspace>> {
        self.conn
            .query_row(
                "SELECT id, name, root_path, active_topic_id, created_at, updated_at
                 FROM workspaces WHERE root_path = ?1",
                params![canon],
                row_to_workspace,
            )
            .optional()
            .map_err(GraftError::from)
    }

    /// List all workspaces ordered by most recently updated first.
    pub fn list_workspaces(&self) -> Result<Vec<Workspace>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, name, root_path, active_topic_id, created_at, updated_at
             FROM workspaces ORDER BY updated_at DESC, name ASC",
        )?;
        let rows = stmt.query_map([], row_to_workspace)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Update a workspace's display name.
    pub fn rename_workspace(&self, workspace_id: &str, name: &str) -> Result<Workspace> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(GraftError::InvalidInput(
                "workspace name cannot be empty".to_string(),
            ));
        }
        self.with_write_tx(|| {
            let now = now_rfc3339();
            let affected = self.conn.execute(
                "UPDATE workspaces SET name = ?1, updated_at = ?2 WHERE id = ?3",
                params![trimmed, now, workspace_id],
            )?;
            if affected == 0 {
                return Err(GraftError::NotFound {
                    entity: "workspace",
                    id: workspace_id.to_string(),
                });
            }
            self.get_workspace(workspace_id)
        })
    }

    /// Delete a workspace and all cascaded topics, nodes, and edges.
    pub fn delete_workspace(&self, workspace_id: &str) -> Result<bool> {
        self.with_write_tx(|| {
            let affected = self
                .conn
                .execute("DELETE FROM workspaces WHERE id = ?1", params![workspace_id])?;
            Ok(affected > 0)
        })
    }

    // =========================================================================
    // Topics CRUD
    // =========================================================================

    /// Create a new Topic inside `workspace_id`. Sets it as active if `set_active` is `true`
    /// or if the workspace has no active topic yet.
    pub fn create_topic(
        &self,
        workspace_id: &str,
        title: &str,
        summary: &str,
        set_active: bool,
    ) -> Result<Topic> {
        let trimmed_title = title.trim();
        if trimmed_title.is_empty() {
            return Err(GraftError::InvalidInput(
                "topic title cannot be empty".to_string(),
            ));
        }

        self.with_write_tx(|| {
            let ws = self.get_workspace(workspace_id)?;
            let id = Uuid::new_v4().to_string();
            let now = now_rfc3339();
            self.conn.execute(
                "INSERT INTO topics (id, workspace_id, title, summary, status, revision, created_at, updated_at)
                 VALUES (?1, ?2, ?3, ?4, 'active', 1, ?5, ?5)",
                params![id, workspace_id, trimmed_title, summary.trim(), now],
            )?;

            if set_active || ws.active_topic_id.is_none() {
                self.conn.execute(
                    "UPDATE workspaces SET active_topic_id = ?1, updated_at = ?2 WHERE id = ?3",
                    params![id, now, workspace_id],
                )?;
            }

            self.get_topic(&id)
        })
    }

    /// Fetch a Topic by ID.
    pub fn get_topic(&self, topic_id: &str) -> Result<Topic> {
        self.conn
            .query_row(
                "SELECT id, workspace_id, title, summary, status, revision, created_at, updated_at
                 FROM topics WHERE id = ?1",
                params![topic_id],
                row_to_topic,
            )
            .optional()?
            .ok_or_else(|| GraftError::NotFound {
                entity: "topic",
                id: topic_id.to_string(),
            })
    }

    /// List Topics in a workspace, optionally including archived topics.
    pub fn list_topics(&self, workspace_id: &str, include_archived: bool) -> Result<Vec<Topic>> {
        let sql = if include_archived {
            "SELECT id, workspace_id, title, summary, status, revision, created_at, updated_at
             FROM topics WHERE workspace_id = ?1
             ORDER BY updated_at DESC, created_at DESC"
        } else {
            "SELECT id, workspace_id, title, summary, status, revision, created_at, updated_at
             FROM topics WHERE workspace_id = ?1 AND status != 'archived'
             ORDER BY updated_at DESC, created_at DESC"
        };
        let mut stmt = self.conn.prepare(sql)?;
        let rows = stmt.query_map(params![workspace_id], row_to_topic)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Return the workspace's active Topic, if set.
    pub fn get_active_topic(&self, workspace_id: &str) -> Result<Option<Topic>> {
        self.with_read_tx(|| {
            let ws = self.get_workspace(workspace_id)?;
            match ws.active_topic_id {
                Some(ref tid) => match self.get_topic(tid) {
                    Ok(t) => Ok(Some(t)),
                    Err(GraftError::NotFound { .. }) => Ok(None),
                    Err(e) => Err(e),
                },
                None => Ok(None),
            }
        })
    }

    /// Ensure the workspace has an active Topic, creating a default one if necessary.
    pub fn ensure_active_topic(&self, workspace_id: &str, default_title: &str) -> Result<Topic> {
        self.with_write_tx(|| {
            if let Some(topic) = self.get_active_topic(workspace_id)? {
                if topic.status != TopicStatus::Archived {
                    return Ok(topic);
                }
            }
            let existing_active = self.list_topics(workspace_id, false)?;
            if let Some(first) = existing_active
                .into_iter()
                .find(|t| t.status == TopicStatus::Active)
            {
                self.set_active_topic(workspace_id, &first.id)?;
                return Ok(first);
            }
            self.create_topic(workspace_id, default_title, "", true)
        })
    }

    /// Switch the active Topic for a workspace (validating workspace ownership and non-archived status).
    pub fn set_active_topic(&self, workspace_id: &str, topic_id: &str) -> Result<Workspace> {
        self.with_write_tx(|| {
            let topic = self.get_topic(topic_id)?;
            if topic.workspace_id != workspace_id {
                return Err(GraftError::InvalidInput(format!(
                    "topic `{topic_id}` does not belong to workspace `{workspace_id}`"
                )));
            }
            if topic.status == TopicStatus::Archived {
                return Err(GraftError::InvalidInput(format!(
                    "cannot activate archived topic `{topic_id}`"
                )));
            }
            let now = now_rfc3339();
            self.conn.execute(
                "UPDATE workspaces SET active_topic_id = ?1, updated_at = ?2 WHERE id = ?3",
                params![topic_id, now, workspace_id],
            )?;
            self.get_workspace(workspace_id)
        })
    }

    /// Update a Topic's title and/or summary and monotonically bump its revision.
    pub fn update_topic(
        &self,
        topic_id: &str,
        title: Option<&str>,
        summary: Option<&str>,
    ) -> Result<Topic> {
        self.with_write_tx(|| {
            let existing = self.get_topic(topic_id)?;
            let new_title = match title {
                Some(t) => {
                    let trimmed = t.trim();
                    if trimmed.is_empty() {
                        return Err(GraftError::InvalidInput(
                            "topic title cannot be empty".to_string(),
                        ));
                    }
                    trimmed.to_string()
                }
                None => existing.title,
            };
            let new_summary = summary
                .map(|s| s.trim().to_string())
                .unwrap_or(existing.summary);
            let now = now_rfc3339();

            self.conn.execute(
                "UPDATE topics
                 SET title = ?1, summary = ?2, revision = revision + 1, updated_at = ?3
                 WHERE id = ?4",
                params![new_title, new_summary, now, topic_id],
            )?;
            self.get_topic(topic_id)
        })
    }

    /// Rename a Topic's display title, monotonically bumping `revision` so compiled briefs
    /// and `graft-proxy` revision caches stay consistent with the new header title.
    ///
    /// Trims surrounding spaces, rejects empty strings, control characters (including
    /// `\u{2028}`/`\u{2029}` line separators), and titles exceeding 256 characters.
    /// A no-op rename to the identical title returns the existing topic unchanged without
    /// bumping `revision`. Returns `GraftError::NotFound` if the topic does not exist.
    pub fn rename_topic(&self, topic_id: &str, title: &str) -> Result<Topic> {
        const MAX_TOPIC_TITLE_CHARS: usize = 256;

        if title
            .chars()
            .any(|ch| ch.is_control() || matches!(ch, '\u{2028}' | '\u{2029}'))
        {
            return Err(GraftError::InvalidInput(
                "topic title cannot contain control or line-separator characters".to_string(),
            ));
        }
        let trimmed_title = title.trim();
        if trimmed_title.is_empty() {
            return Err(GraftError::InvalidInput(
                "topic title cannot be empty".to_string(),
            ));
        }
        if trimmed_title.chars().count() > MAX_TOPIC_TITLE_CHARS {
            return Err(GraftError::InvalidInput(format!(
                "topic title cannot exceed {MAX_TOPIC_TITLE_CHARS} characters"
            )));
        }

        self.with_write_tx(|| {
            let existing = self.get_topic(topic_id)?;
            if existing.title == trimmed_title {
                return Ok(existing);
            }

            let now = now_rfc3339();
            self.conn.execute(
                "UPDATE topics SET title = ?1, revision = revision + 1, updated_at = ?2 WHERE id = ?3",
                params![trimmed_title, now, topic_id],
            )?;
            self.get_topic(topic_id)
        })
    }

    /// Update a Topic's lifecycle status (`Active`, `Completed`, or `Archived`).
    ///
    /// If the currently active topic is archived, automatically promotes the most recent
    /// remaining active topic in the workspace (or sets `active_topic_id = NULL`).
    pub fn set_topic_status(&self, topic_id: &str, status: TopicStatus) -> Result<Topic> {
        self.with_write_tx(|| {
            let topic = self.get_topic(topic_id)?;
            let now = now_rfc3339();
            self.conn.execute(
                "UPDATE topics SET status = ?1, revision = revision + 1, updated_at = ?2 WHERE id = ?3",
                params![status.as_str(), now, topic_id],
            )?;

            if status == TopicStatus::Archived {
                let ws = self.get_workspace(&topic.workspace_id)?;
                if ws.active_topic_id.as_deref() == Some(topic_id) {
                    let replacement: Option<String> = self
                        .conn
                        .query_row(
                            "SELECT id FROM topics
                             WHERE workspace_id = ?1 AND status = 'active' AND id != ?2
                             ORDER BY updated_at DESC LIMIT 1",
                            params![topic.workspace_id, topic_id],
                            |row| row.get(0),
                        )
                        .optional()?;
                    self.conn.execute(
                        "UPDATE workspaces SET active_topic_id = ?1, updated_at = ?2 WHERE id = ?3",
                        params![replacement, now, topic.workspace_id],
                    )?;
                }
            }

            self.get_topic(topic_id)
        })
    }

    /// Archive a Topic (convenience wrapper over `set_topic_status`).
    pub fn archive_topic(&self, topic_id: &str) -> Result<Topic> {
        self.set_topic_status(topic_id, TopicStatus::Archived)
    }

    /// Monotonically increment a Topic's revision number and return the new revision.
    pub fn bump_topic_revision(&self, topic_id: &str) -> Result<i64> {
        self.with_write_tx(|| {
            let now = now_rfc3339();
            let rev: Option<i64> = self
                .conn
                .query_row(
                    "UPDATE topics SET revision = revision + 1, updated_at = ?1
                     WHERE id = ?2 RETURNING revision",
                    params![now, topic_id],
                    |row| row.get(0),
                )
                .optional()?;
            rev.ok_or_else(|| GraftError::NotFound {
                entity: "topic",
                id: topic_id.to_string(),
            })
        })
    }

    /// Monotonically increment the revision of all active Topics in a Workspace
    /// (plus `always_include_topic_id` if provided and not already active).
    pub fn bump_active_topics_revision(
        &self,
        workspace_id: &str,
        always_include_topic_id: Option<&str>,
    ) -> Result<Vec<(String, i64)>> {
        self.with_write_tx(|| {
            if let Some(tid) = always_include_topic_id {
                let extra = self.get_topic(tid)?;
                if extra.workspace_id != workspace_id {
                    return Err(GraftError::InvalidInput(format!(
                        "topic `{tid}` does not belong to workspace `{workspace_id}`"
                    )));
                }
            }

            let now = now_rfc3339();
            let mut stmt = self.conn.prepare(
                "SELECT id FROM topics
                 WHERE workspace_id = ?1 AND status = 'active'
                 ORDER BY id ASC",
            )?;
            let mut ids: Vec<String> = stmt
                .query_map(params![workspace_id], |row| row.get(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?;

            if let Some(tid) = always_include_topic_id {
                if !ids.iter().any(|existing| existing == tid) {
                    ids.push(tid.to_string());
                }
            }

            let mut results = Vec::with_capacity(ids.len());
            for tid in ids {
                let rev: i64 = self.conn.query_row(
                    "UPDATE topics SET revision = revision + 1, updated_at = ?1
                     WHERE id = ?2 RETURNING revision",
                    params![now, tid],
                    |row| row.get(0),
                )?;
                results.push((tid, rev));
            }
            Ok(results)
        })
    }

    // =========================================================================
    // Nodes CRUD
    // =========================================================================

    /// Create a new reasoning Node and bump its Topic revision
    /// (and all active workspace topics if `is_global_redline` is `true`).
    pub fn create_node(&self, input: CreateNodeInput) -> Result<Node> {
        let title = input.title.trim();
        if title.is_empty() {
            return Err(GraftError::InvalidInput(
                "node title cannot be empty".to_string(),
            ));
        }
        if input.is_global_redline && input.kind != NodeKind::RedLine {
            return Err(GraftError::InvalidInput(
                "only RedLine nodes can be marked `is_global_redline`".to_string(),
            ));
        }

        self.with_write_tx(|| {
            let topic = self.get_topic(&input.topic_id)?;
            if topic.workspace_id != input.workspace_id {
                return Err(GraftError::InvalidInput(format!(
                    "topic `{}` does not belong to workspace `{}`",
                    input.topic_id, input.workspace_id
                )));
            }

            let id = match input.id {
                Some(raw) => {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() {
                        return Err(GraftError::InvalidInput(
                            "explicit node id cannot be empty or whitespace".to_string(),
                        ));
                    }
                    trimmed.to_string()
                }
                None => Uuid::new_v4().to_string(),
            };
            let now = now_rfc3339();
            let file_anchors_json = serde_json::to_string(&input.file_anchors)?;
            let human_locked = input.human_locked || input.verdict_by == Some(VerdictBy::Human);

            self.conn.execute(
                "INSERT INTO nodes (
                    id, workspace_id, topic_id, kind, title, detail, status,
                    verdict_reason, verdict_by, is_global_redline, human_locked,
                    source_tool, source_session_id, file_anchors_json, confidence,
                    created_at, updated_at
                 ) VALUES (
                    ?1, ?2, ?3, ?4, ?5, ?6, ?7,
                    ?8, ?9, ?10, ?11,
                    ?12, ?13, ?14, ?15,
                    ?16, ?16
                 )",
                params![
                    id,
                    input.workspace_id,
                    input.topic_id,
                    input.kind.as_str(),
                    title,
                    input.detail.trim(),
                    input.status.as_str(),
                    input.verdict_reason.as_deref().map(str::trim),
                    input.verdict_by.map(VerdictBy::as_str),
                    bool_to_int(input.is_global_redline),
                    bool_to_int(human_locked),
                    input.source_tool.map(ToolKind::as_str),
                    input.source_session_id,
                    file_anchors_json,
                    input.confidence,
                    now,
                ],
            )?;

            if input.is_global_redline {
                self.bump_active_topics_revision(&input.workspace_id, Some(&input.topic_id))?;
            } else {
                self.bump_topic_revision(&input.topic_id)?;
            }

            self.get_node(&id)
        })
    }

    /// Fetch a Node by ID.
    pub fn get_node(&self, node_id: &str) -> Result<Node> {
        self.conn
            .query_row(
                "SELECT id, workspace_id, topic_id, kind, title, detail, status,
                        verdict_reason, verdict_by, is_global_redline, human_locked,
                        source_tool, source_session_id, file_anchors_json, confidence,
                        created_at, updated_at
                 FROM nodes WHERE id = ?1",
                params![node_id],
                row_to_node,
            )
            .optional()?
            .ok_or_else(|| GraftError::NotFound {
                entity: "node",
                id: node_id.to_string(),
            })
    }

    /// List all Nodes belonging to a Topic ordered deterministically by creation time then ID.
    pub fn list_nodes(&self, topic_id: &str) -> Result<Vec<Node>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, workspace_id, topic_id, kind, title, detail, status,
                    verdict_reason, verdict_by, is_global_redline, human_locked,
                    source_tool, source_session_id, file_anchors_json, confidence,
                    created_at, updated_at
             FROM nodes WHERE topic_id = ?1
             ORDER BY created_at ASC, id ASC",
        )?;
        let rows = stmt.query_map(params![topic_id], row_to_node)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// List all active workspace-level global `RedLine` nodes across all Topics in a Workspace.
    pub fn list_global_redlines(&self, workspace_id: &str) -> Result<Vec<Node>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, workspace_id, topic_id, kind, title, detail, status,
                    verdict_reason, verdict_by, is_global_redline, human_locked,
                    source_tool, source_session_id, file_anchors_json, confidence,
                    created_at, updated_at
             FROM nodes
             WHERE workspace_id = ?1
               AND is_global_redline = 1
               AND kind = 'red_line'
               AND status NOT IN ('rejected', 'superseded')
             ORDER BY human_locked DESC, updated_at DESC, id ASC",
        )?;
        let rows = stmt.query_map(params![workspace_id], row_to_node)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Update a Node's fields. Enforces the Human Authority Lock whenever `input.actor != Some(VerdictBy::Human)`,
    /// prevents non-human actors from spoofing `human_locked` / `VerdictBy::Human`, and cascades `Stale`
    /// along reverse `BasedOn` edges whenever transitioning a node to `Rejected`.
    pub fn update_node(&self, node_id: &str, input: UpdateNodeInput) -> Result<Node> {
        self.with_write_tx(|| {
            let existing = self.get_node(node_id)?;
            let is_human = input.actor == Some(VerdictBy::Human);
            if existing.human_locked && !is_human {
                return Err(GraftError::HumanLocked {
                    node_id: node_id.to_string(),
                });
            }
            if !is_human {
                if input.human_locked == Some(true) {
                    return Err(GraftError::InvalidInput(
                        "non-human actor cannot set `human_locked = true`".to_string(),
                    ));
                }
                if input.verdict_by == Some(Some(VerdictBy::Human)) {
                    return Err(GraftError::InvalidInput(
                        "non-human actor cannot spoof `VerdictBy::Human`".to_string(),
                    ));
                }
            }

            let is_global_redline = input.is_global_redline.unwrap_or(existing.is_global_redline);
            if is_global_redline && existing.kind != NodeKind::RedLine {
                return Err(GraftError::InvalidInput(
                    "only RedLine nodes can be marked `is_global_redline`".to_string(),
                ));
            }

            let title = match input.title {
                Some(t) => {
                    let trimmed = t.trim();
                    if trimmed.is_empty() {
                        return Err(GraftError::InvalidInput(
                            "node title cannot be empty".to_string(),
                        ));
                    }
                    trimmed.to_string()
                }
                None => existing.title,
            };
            let detail = input
                .detail
                .map(|d| d.trim().to_string())
                .unwrap_or(existing.detail);
            let status = input.status.unwrap_or(existing.status);
            let verdict_reason = match input.verdict_reason {
                Some(opt) => opt.map(|s| s.trim().to_string()),
                None => existing.verdict_reason,
            };
            let verdict_by = match input.verdict_by {
                Some(opt) => opt,
                None => existing.verdict_by,
            };
            let human_locked = match input.human_locked {
                Some(v) => v,
                None => existing.human_locked || is_human,
            };
            let file_anchors = input.file_anchors.unwrap_or(existing.file_anchors);
            let file_anchors_json = serde_json::to_string(&file_anchors)?;
            let confidence = match input.confidence {
                Some(opt) => opt,
                None => existing.confidence,
            };
            let now = now_rfc3339();

            self.conn.execute(
                "UPDATE nodes
                 SET title = ?1, detail = ?2, status = ?3,
                     verdict_reason = ?4, verdict_by = ?5,
                     is_global_redline = ?6, human_locked = ?7,
                     file_anchors_json = ?8, confidence = ?9,
                     updated_at = ?10
                 WHERE id = ?11",
                params![
                    title,
                    detail,
                    status.as_str(),
                    verdict_reason,
                    verdict_by.map(VerdictBy::as_str),
                    bool_to_int(is_global_redline),
                    bool_to_int(human_locked),
                    file_anchors_json,
                    confidence,
                    now,
                    node_id,
                ],
            )?;

            // Enforce BasedOn stale-cascade invariant whenever transitioning to Rejected.
            if status == NodeStatus::Rejected && existing.status != NodeStatus::Rejected {
                let cascade_actor = input.actor.unwrap_or(VerdictBy::Agent);
                self.cascade_stale_dependents_in_tx(node_id, cascade_actor, &now)?;
            }

            if existing.is_global_redline || is_global_redline {
                self.bump_active_topics_revision(&existing.workspace_id, Some(&existing.topic_id))?;
            } else {
                self.bump_topic_revision(&existing.topic_id)?;
            }

            self.get_node(node_id)
        })
    }

    /// Delete a Node and its incident edges, enforcing the Human Authority Lock when
    /// `actor != VerdictBy::Human` and bumping the topic revision.
    pub fn delete_node(&self, node_id: &str, actor: VerdictBy) -> Result<bool> {
        self.with_write_tx(|| {
            let existing = match self.get_node(node_id) {
                Ok(n) => n,
                Err(GraftError::NotFound { .. }) => return Ok(false),
                Err(e) => return Err(e),
            };
            if existing.human_locked && actor != VerdictBy::Human {
                return Err(GraftError::HumanLocked {
                    node_id: node_id.to_string(),
                });
            }
            let affected = self
                .conn
                .execute("DELETE FROM nodes WHERE id = ?1", params![node_id])?;
            if affected > 0 {
                if existing.is_global_redline {
                    self.bump_active_topics_revision(
                        &existing.workspace_id,
                        Some(&existing.topic_id),
                    )?;
                } else {
                    self.bump_topic_revision(&existing.topic_id)?;
                }
            }
            Ok(affected > 0)
        })
    }

    /// Safely clear unlocked auto-extracted nodes from `topic_id` while preserving ALL
    /// `human_locked == true` nodes and ALL workspace global `RedLine` nodes
    /// (`is_global_redline == true`).
    ///
    /// Bumps `topic.revision` only when `deleted_count > 0`. Incident edges and
    /// `node_translations` for deleted nodes cascade-delete automatically via SQLite FKs.
    pub fn clear_topic_auto_nodes(&self, topic_id: &str) -> Result<ClearAutoNodesOutcome> {
        self.with_write_tx(|| {
            let topic = self.get_topic(topic_id)?;
            let deleted_count = self.conn.execute(
                "DELETE FROM nodes
                 WHERE topic_id = ?1
                   AND human_locked = 0
                   AND is_global_redline = 0",
                params![topic_id],
            )?;

            let preserved_human_locked_count: i64 = self.conn.query_row(
                "SELECT COUNT(*) FROM nodes WHERE topic_id = ?1 AND human_locked = 1",
                params![topic_id],
                |row| row.get(0),
            )?;

            let new_revision = if deleted_count > 0 {
                self.bump_topic_revision(topic_id)?
            } else {
                topic.revision
            };

            Ok(ClearAutoNodesOutcome {
                topic_id: topic.id,
                deleted_count,
                preserved_human_locked_count: preserved_human_locked_count.max(0) as usize,
                new_revision,
            })
        })
    }

    // =========================================================================
    // Display Translation Layer (`node_translations`) CRUD
    // =========================================================================

    /// Upsert a cached display-layer translation for a single existing node.
    ///
    /// Does not modify the canonical node or bump `topic.revision`.
    /// Guards against out-of-order stale writes: if a hash-fresh translation already exists
    /// for `(node_id, lang)` and `input.source_hash` does not match the live node's current
    /// hash, the existing fresh translation is preserved and returned unchanged.
    pub fn upsert_node_translation(
        &self,
        input: UpsertNodeTranslationInput,
    ) -> Result<NodeTranslation> {
        let validated = validate_translation_input(input)?;

        self.with_write_tx(|| {
            // Verify target node exists inside the write transaction and compute its live hash.
            let node = self.get_node(&validated.node_id)?;
            let expected_hash = node.translation_source_hash();
            let now = now_rfc3339();

            self.conn.execute(
                "INSERT INTO node_translations (
                    node_id, lang, source_hash, title, detail, verdict_reason, updated_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                 ON CONFLICT(node_id, lang) DO UPDATE SET
                    source_hash = excluded.source_hash,
                    title = excluded.title,
                    detail = excluded.detail,
                    verdict_reason = excluded.verdict_reason,
                    updated_at = excluded.updated_at
                 WHERE node_translations.source_hash != ?8 OR excluded.source_hash = ?8",
                params![
                    validated.node_id,
                    validated.lang,
                    validated.source_hash,
                    validated.title,
                    validated.detail,
                    validated.verdict_reason,
                    now,
                    expected_hash,
                ],
            )?;

            self.conn
                .query_row(
                    "SELECT node_id, lang, source_hash, title, detail, verdict_reason, updated_at
                     FROM node_translations
                     WHERE node_id = ?1 AND lang = ?2",
                    params![validated.node_id, validated.lang],
                    row_to_node_translation,
                )
                .map_err(GraftError::from)
        })
    }

    /// Atomically upsert a batch of node translations inside a single write transaction.
    ///
    /// Validates all inputs up front so malformed entries fail the entire batch cleanly.
    /// Entries targeting nodes that no longer exist are skipped gracefully without failing
    /// the batch, and stale out-of-order writes never overwrite an already-fresh cached row.
    /// Returns the exact count of distinct `(node_id, lang)` rows actually inserted or updated.
    pub fn upsert_node_translations_batch(
        &self,
        inputs: Vec<UpsertNodeTranslationInput>,
    ) -> Result<usize> {
        if inputs.is_empty() {
            return Ok(0);
        }

        let validated: Vec<ValidatedTranslationInput> = inputs
            .into_iter()
            .map(validate_translation_input)
            .collect::<Result<Vec<_>>>()?;

        self.with_write_tx(|| {
            let now = now_rfc3339();
            let mut node_stmt = self
                .conn
                .prepare("SELECT title, detail, verdict_reason FROM nodes WHERE id = ?1")?;
            let mut upsert_stmt = self.conn.prepare(
                "INSERT INTO node_translations (
                    node_id, lang, source_hash, title, detail, verdict_reason, updated_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                 ON CONFLICT(node_id, lang) DO UPDATE SET
                    source_hash = excluded.source_hash,
                    title = excluded.title,
                    detail = excluded.detail,
                    verdict_reason = excluded.verdict_reason,
                    updated_at = excluded.updated_at
                 WHERE node_translations.source_hash != ?8 OR excluded.source_hash = ?8",
            )?;

            let mut upserted_keys: HashSet<(String, String)> = HashSet::new();
            for item in validated {
                let Some((node_title, node_detail, node_verdict_reason)) = node_stmt
                    .query_row(params![item.node_id], |row| {
                        Ok((
                            row.get::<_, String>(0)?,
                            row.get::<_, String>(1)?,
                            row.get::<_, Option<String>>(2)?,
                        ))
                    })
                    .optional()?
                else {
                    continue;
                };
                let expected_hash = compute_translation_source_hash(
                    &node_title,
                    &node_detail,
                    node_verdict_reason.as_deref(),
                );
                let affected = upsert_stmt.execute(params![
                    item.node_id,
                    item.lang,
                    item.source_hash,
                    item.title,
                    item.detail,
                    item.verdict_reason,
                    now,
                    expected_hash,
                ])?;
                if affected > 0 {
                    upserted_keys.insert((item.node_id, item.lang));
                }
            }

            Ok(upserted_keys.len())
        })
    }

    /// Return all hash-fresh display translations in `lang` for every node visible in
    /// `topic_id` (nodes belonging to `topic_id` plus active workspace global `RedLine` nodes).
    ///
    /// Cached translations whose `source_hash` no longer matches
    /// `compute_translation_source_hash(node)` are automatically excluded.
    pub fn list_translations_for_topic(
        &self,
        topic_id: &str,
        lang: &str,
    ) -> Result<HashMap<String, NodeTranslation>> {
        let norm_lang = normalize_lang_code(lang);
        if norm_lang.is_empty() {
            return Err(GraftError::InvalidInput(format!(
                "invalid translation language code: `{lang}`"
            )));
        }

        self.with_read_tx(|| {
            let topic = self.get_topic(topic_id)?;
            let mut stmt = self.conn.prepare(
                "SELECT t.node_id, t.lang, t.source_hash, t.title, t.detail, t.verdict_reason,
                        t.updated_at, n.title, n.detail, n.verdict_reason
                 FROM node_translations t
                 JOIN nodes n ON n.id = t.node_id
                 WHERE t.lang = ?1
                   AND (
                       n.topic_id = ?2
                       OR (
                           n.workspace_id = ?3
                           AND n.is_global_redline = 1
                           AND n.kind = 'red_line'
                           AND n.status NOT IN ('rejected', 'superseded')
                       )
                   )",
            )?;

            let rows = stmt.query_map(
                params![norm_lang, topic_id, topic.workspace_id],
                |row| {
                    let translation = row_to_node_translation(row)?;
                    let node_title: String = row.get(7)?;
                    let node_detail: String = row.get(8)?;
                    let node_verdict_reason: Option<String> = row.get(9)?;
                    Ok((translation, node_title, node_detail, node_verdict_reason))
                },
            )?;

            let mut fresh = HashMap::new();
            for row in rows {
                let (translation, node_title, node_detail, node_verdict_reason) = row?;
                let expected_hash = compute_translation_source_hash(
                    &node_title,
                    &node_detail,
                    node_verdict_reason.as_deref(),
                );
                if translation.source_hash == expected_hash {
                    fresh.insert(translation.node_id.clone(), translation);
                }
            }

            Ok(fresh)
        })
    }

    /// Return all nodes visible in `topic_id` (topic nodes plus active workspace global
    /// `RedLine` nodes, deduplicated in deterministic order) that do not currently have a
    /// hash-fresh translation in `lang`.
    pub fn list_untranslated_nodes_for_topic(
        &self,
        topic_id: &str,
        lang: &str,
    ) -> Result<Vec<Node>> {
        let norm_lang = normalize_lang_code(lang);
        if norm_lang.is_empty() {
            return Err(GraftError::InvalidInput(format!(
                "invalid translation language code: `{lang}`"
            )));
        }

        self.with_read_tx(|| {
            let topic = self.get_topic(topic_id)?;
            let topic_nodes = self.list_nodes(topic_id)?;
            let global_redlines = self.list_global_redlines(&topic.workspace_id)?;
            let fresh = self.list_translations_for_topic(topic_id, &norm_lang)?;

            let mut seen = HashSet::new();
            let mut untranslated = Vec::new();
            for node in topic_nodes.into_iter().chain(global_redlines) {
                if seen.insert(node.id.clone()) && !fresh.contains_key(&node.id) {
                    untranslated.push(node);
                }
            }
            Ok(untranslated)
        })
    }

    /// Full-text search across nodes in a workspace (optionally scoped to a topic) using
    /// safe FTS5 query escaping plus CJK-friendly substring fallback.
    pub fn search_nodes(
        &self,
        workspace_id: &str,
        topic_id: Option<&str>,
        query: &str,
        limit: usize,
    ) -> Result<Vec<Node>> {
        let trimmed = query.trim();
        if trimmed.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }

        self.with_read_tx(|| {
            let mut seen = HashSet::new();
            let mut results = Vec::new();

            // 1. Safe FTS5 search for tokenized terms.
            if let Some(fts_query) = build_safe_fts5_query(trimmed) {
                let sql = match topic_id {
                    Some(_) => {
                        "SELECT n.id, n.workspace_id, n.topic_id, n.kind, n.title, n.detail, n.status,
                                n.verdict_reason, n.verdict_by, n.is_global_redline, n.human_locked,
                                n.source_tool, n.source_session_id, n.file_anchors_json, n.confidence,
                                n.created_at, n.updated_at
                         FROM nodes_fts f
                         JOIN nodes n ON n.rowid = f.rowid
                         WHERE nodes_fts MATCH ?1
                           AND n.workspace_id = ?2
                           AND (n.topic_id = ?3 OR (n.is_global_redline = 1 AND n.status NOT IN ('rejected', 'superseded')))
                         ORDER BY bm25(nodes_fts) ASC
                         LIMIT ?4"
                    }
                    None => {
                        "SELECT n.id, n.workspace_id, n.topic_id, n.kind, n.title, n.detail, n.status,
                                n.verdict_reason, n.verdict_by, n.is_global_redline, n.human_locked,
                                n.source_tool, n.source_session_id, n.file_anchors_json, n.confidence,
                                n.created_at, n.updated_at
                         FROM nodes_fts f
                         JOIN nodes n ON n.rowid = f.rowid
                         WHERE nodes_fts MATCH ?1
                           AND n.workspace_id = ?2
                         ORDER BY bm25(nodes_fts) ASC
                         LIMIT ?3"
                    }
                };

                if let Ok(mut stmt) = self.conn.prepare(sql) {
                    let sql_limit = clamp_sql_limit(limit);
                    let rows_res = match topic_id {
                        Some(tid) => stmt.query_map(
                            params![fts_query, workspace_id, tid, sql_limit],
                            row_to_node,
                        ),
                        None => stmt.query_map(
                            params![fts_query, workspace_id, sql_limit],
                            row_to_node,
                        ),
                    };
                    if let Ok(rows) = rows_res {
                        for node in rows.flatten() {
                            if seen.insert(node.id.clone()) {
                                results.push(node);
                            }
                        }
                    }
                }
            }

            // 2. CJK-friendly / substring fallback if FTS5 returned fewer than `limit`.
            if results.len() < limit {
                let remaining = limit - results.len();
                let like_pattern = format!("%{}%", escape_like(trimmed));
                let sql = match topic_id {
                    Some(_) => {
                        "SELECT id, workspace_id, topic_id, kind, title, detail, status,
                                verdict_reason, verdict_by, is_global_redline, human_locked,
                                source_tool, source_session_id, file_anchors_json, confidence,
                                created_at, updated_at
                         FROM nodes
                         WHERE workspace_id = ?1
                           AND (topic_id = ?2 OR (is_global_redline = 1 AND status NOT IN ('rejected', 'superseded')))
                           AND (title LIKE ?3 ESCAPE '\\' OR detail LIKE ?3 ESCAPE '\\'
                                OR COALESCE(verdict_reason, '') LIKE ?3 ESCAPE '\\')
                         ORDER BY updated_at DESC
                         LIMIT ?4"
                    }
                    None => {
                        "SELECT id, workspace_id, topic_id, kind, title, detail, status,
                                verdict_reason, verdict_by, is_global_redline, human_locked,
                                source_tool, source_session_id, file_anchors_json, confidence,
                                created_at, updated_at
                         FROM nodes
                         WHERE workspace_id = ?1
                           AND (title LIKE ?2 ESCAPE '\\' OR detail LIKE ?2 ESCAPE '\\'
                                OR COALESCE(verdict_reason, '') LIKE ?2 ESCAPE '\\')
                         ORDER BY updated_at DESC
                         LIMIT ?3"
                    }
                };

                let mut stmt = self.conn.prepare(sql)?;
                let fallback_limit = clamp_sql_limit(remaining.saturating_add(seen.len()));
                let fallback_nodes: Vec<Node> = match topic_id {
                    Some(tid) => stmt
                        .query_map(
                            params![workspace_id, tid, like_pattern, fallback_limit],
                            row_to_node,
                        )?
                        .collect::<std::result::Result<Vec<_>, _>>()?,
                    None => stmt
                        .query_map(
                            params![workspace_id, like_pattern, fallback_limit],
                            row_to_node,
                        )?
                        .collect::<std::result::Result<Vec<_>, _>>()?,
                };

                for node in fallback_nodes {
                    if results.len() >= limit {
                        break;
                    }
                    if seen.insert(node.id.clone()) {
                        results.push(node);
                    }
                }
            }

            Ok(results)
        })
    }

    /// Fetch the full reasoning graph snapshot for a Topic (including workspace global red-lines)
    /// inside a consistent read transaction.
    pub fn get_topic_graph(&self, workspace_id: &str, topic_id: &str) -> Result<TopicGraph> {
        self.with_read_tx(|| {
            let workspace = self.get_workspace(workspace_id)?;
            let topic = self.get_topic(topic_id)?;
            if topic.workspace_id != workspace.id {
                return Err(GraftError::InvalidInput(format!(
                    "topic `{topic_id}` does not belong to workspace `{workspace_id}`"
                )));
            }
            let nodes = self.list_nodes(topic_id)?;
            let global_redlines = self.list_global_redlines(workspace_id)?;
            let edges = self.list_edges(topic_id)?;

            Ok(TopicGraph {
                workspace,
                topic,
                nodes,
                global_redlines,
                edges,
            })
        })
    }

    // =========================================================================
    // Edges CRUD (with Cross-Topic/Workspace Validation + DAG Cycle Check)
    // =========================================================================

    /// Create a directed edge `from_id --kind--> to_id`.
    ///
    /// Enforces:
    /// - Both endpoints belong to `topic.workspace_id`.
    /// - For `BasedOn`, `PartOf`, and `Supersedes`, both endpoints belong to `topic_id`.
    /// - For `Refutes` and `Blocks`, at least one endpoint belongs to `topic_id`, and any
    ///   cross-topic endpoint from the same workspace must be a workspace global red-line
    ///   (`is_global_redline == true`).
    /// - DAG acyclicity across `BasedOn` and `PartOf` edges.
    /// - Idempotent return if an identical `(topic_id, from_id, to_id, kind)` edge already exists.
    pub fn create_edge(
        &self,
        topic_id: &str,
        from_id: &str,
        to_id: &str,
        kind: EdgeKind,
    ) -> Result<Edge> {
        self.with_write_tx(|| {
            let topic = self.get_topic(topic_id)?;
            let from_node = self.get_node(from_id)?;
            let to_node = self.get_node(to_id)?;

            // Enforce workspace ownership.
            if from_node.workspace_id != topic.workspace_id
                || to_node.workspace_id != topic.workspace_id
            {
                return Err(GraftError::InvalidInput(format!(
                    "edge endpoints `{from_id}` and `{to_id}` must belong to workspace `{}`",
                    topic.workspace_id
                )));
            }

            // Enforce topic scoping rules by edge kind.
            match kind {
                EdgeKind::BasedOn | EdgeKind::PartOf | EdgeKind::Supersedes => {
                    if from_node.topic_id != topic_id || to_node.topic_id != topic_id {
                        return Err(GraftError::InvalidInput(format!(
                            "`{kind}` edge endpoints must both belong to topic `{topic_id}`"
                        )));
                    }
                }
                EdgeKind::Refutes | EdgeKind::Blocks => {
                    let from_in_topic = from_node.topic_id == topic_id;
                    let to_in_topic = to_node.topic_id == topic_id;
                    if !from_in_topic && !to_in_topic {
                        return Err(GraftError::InvalidInput(format!(
                            "`{kind}` edge must attach to at least one node in topic `{topic_id}`"
                        )));
                    }
                    if !from_in_topic && !from_node.is_global_redline {
                        return Err(GraftError::InvalidInput(format!(
                            "cross-topic `{kind}` source `{from_id}` must be a workspace global red-line"
                        )));
                    }
                    if !to_in_topic && !to_node.is_global_redline {
                        return Err(GraftError::InvalidInput(format!(
                            "cross-topic `{kind}` target `{to_id}` must be a workspace global red-line"
                        )));
                    }
                }
            }

            // Idempotent return if exact edge already exists in this topic.
            if let Some(existing) = self
                .conn
                .query_row(
                    "SELECT id, topic_id, from_id, to_id, kind, created_at
                     FROM edges WHERE from_id = ?1 AND to_id = ?2 AND kind = ?3",
                    params![from_id, to_id, kind.as_str()],
                    row_to_edge,
                )
                .optional()?
            {
                if existing.topic_id == topic_id {
                    return Ok(existing);
                }
                return Err(GraftError::InvalidInput(format!(
                    "edge `{from_id} --{kind}--> {to_id}` already exists in topic `{}`",
                    existing.topic_id
                )));
            }

            // Reject self-loops for ALL edge kinds (`CycleDetected` for DAG kinds, `InvalidInput` otherwise).
            if from_id == to_id {
                if kind.is_dag_constrained() {
                    return Err(GraftError::CycleDetected {
                        kind: kind.to_string(),
                        from_id: from_id.to_string(),
                        to_id: to_id.to_string(),
                    });
                }
                return Err(GraftError::InvalidInput(format!(
                    "self-loop `{kind}` edge on node `{from_id}` is not allowed"
                )));
            }

            // DAG cycle detection on `BasedOn` and `PartOf`.
            if kind.is_dag_constrained() && self.would_create_dag_cycle(from_id, to_id)? {
                return Err(GraftError::CycleDetected {
                    kind: kind.to_string(),
                    from_id: from_id.to_string(),
                    to_id: to_id.to_string(),
                });
            }

            let id = Uuid::new_v4().to_string();
            let now = now_rfc3339();
            self.conn.execute(
                "INSERT INTO edges (id, topic_id, from_id, to_id, kind, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![id, topic_id, from_id, to_id, kind.as_str(), now],
            )?;

            self.bump_topic_revision(topic_id)?;
            self.get_edge(&id)
        })
    }

    /// Returns `true` if `from_id` is already reachable from `to_id` by following
    /// existing `BasedOn` / `PartOf` edges (`cur -> next`).
    fn would_create_dag_cycle(&self, from_id: &str, to_id: &str) -> Result<bool> {
        let mut queue = VecDeque::new();
        let mut visited = HashSet::new();
        queue.push_back(to_id.to_string());
        visited.insert(to_id.to_string());

        let mut stmt = self.conn.prepare(
            "SELECT to_id FROM edges
             WHERE from_id = ?1 AND kind IN ('based_on', 'part_of')",
        )?;

        while let Some(curr) = queue.pop_front() {
            let nexts: Vec<String> = stmt
                .query_map(params![curr], |row| row.get(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?;

            for next in nexts {
                if next == from_id {
                    return Ok(true);
                }
                if visited.insert(next.clone()) {
                    queue.push_back(next);
                }
            }
        }
        Ok(false)
    }

    /// Fetch an Edge by ID.
    pub fn get_edge(&self, edge_id: &str) -> Result<Edge> {
        self.conn
            .query_row(
                "SELECT id, topic_id, from_id, to_id, kind, created_at
                 FROM edges WHERE id = ?1",
                params![edge_id],
                row_to_edge,
            )
            .optional()?
            .ok_or_else(|| GraftError::NotFound {
                entity: "edge",
                id: edge_id.to_string(),
            })
    }

    /// List all Edges scoped to a Topic ordered deterministically.
    pub fn list_edges(&self, topic_id: &str) -> Result<Vec<Edge>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, topic_id, from_id, to_id, kind, created_at
             FROM edges WHERE topic_id = ?1
             ORDER BY created_at ASC, id ASC",
        )?;
        let rows = stmt.query_map(params![topic_id], row_to_edge)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// List all Edges whose `from_id` AND `to_id` both belong to `node_ids`.
    pub fn list_edges_between(&self, node_ids: &[String]) -> Result<Vec<Edge>> {
        if node_ids.is_empty() {
            return Ok(Vec::new());
        }
        let placeholders = vec!["?"; node_ids.len()].join(", ");
        let sql = format!(
            "SELECT id, topic_id, from_id, to_id, kind, created_at
             FROM edges
             WHERE from_id IN ({placeholders}) AND to_id IN ({placeholders})
             ORDER BY created_at ASC, id ASC"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let params_vec: Vec<&str> = node_ids
            .iter()
            .chain(node_ids.iter())
            .map(String::as_str)
            .collect();
        let rows = stmt.query_map(params_from_iter(params_vec), row_to_edge)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Delete an Edge by ID and bump its Topic revision.
    pub fn delete_edge(&self, edge_id: &str) -> Result<bool> {
        self.with_write_tx(|| {
            let existing = match self.get_edge(edge_id) {
                Ok(e) => e,
                Err(GraftError::NotFound { .. }) => return Ok(false),
                Err(err) => return Err(err),
            };
            let affected = self
                .conn
                .execute("DELETE FROM edges WHERE id = ?1", params![edge_id])?;
            if affected > 0 {
                self.bump_topic_revision(&existing.topic_id)?;
            }
            Ok(affected > 0)
        })
    }

    // =========================================================================
    // Sessions CRUD (upsert by log_path, token/cursor updates, list active/recent)
    // =========================================================================

    /// Insert or update a tracked transcript session keyed by unique `log_path`.
    pub fn upsert_session(&self, input: UpsertSessionInput) -> Result<Session> {
        let log_path = input.log_path.trim();
        if log_path.is_empty() {
            return Err(GraftError::InvalidInput(
                "session log_path cannot be empty".to_string(),
            ));
        }

        self.with_write_tx(|| {
            let id = Uuid::new_v4().to_string();
            let now = now_rfc3339();
            let last_event_at = input.last_event_at.unwrap_or_else(|| now.clone());

            self.conn.execute(
                "INSERT INTO sessions (
                    id, workspace_id, topic_id, tool, external_session_id,
                    log_path, cwd, input_tokens, output_tokens, cached_tokens, total_tokens,
                    byte_offset, line_cursor, epoch, is_active,
                    last_event_at, created_at, updated_at
                 ) VALUES (
                    ?1, ?2, ?3, ?4, ?5,
                    ?6, ?7, ?8, ?9, ?10, ?11,
                    ?12, ?13, ?14, ?15,
                    ?16, ?17, ?17
                 )
                 ON CONFLICT(log_path) DO UPDATE SET
                    workspace_id = COALESCE(excluded.workspace_id, sessions.workspace_id),
                    topic_id = COALESCE(excluded.topic_id, sessions.topic_id),
                    tool = excluded.tool,
                    external_session_id = COALESCE(excluded.external_session_id, sessions.external_session_id),
                    cwd = COALESCE(excluded.cwd, sessions.cwd),
                    input_tokens = excluded.input_tokens,
                    output_tokens = excluded.output_tokens,
                    cached_tokens = excluded.cached_tokens,
                    total_tokens = excluded.total_tokens,
                    byte_offset = excluded.byte_offset,
                    line_cursor = excluded.line_cursor,
                    epoch = excluded.epoch,
                    is_active = excluded.is_active,
                    last_event_at = excluded.last_event_at,
                    updated_at = excluded.updated_at",
                params![
                    id,
                    input.workspace_id,
                    input.topic_id,
                    input.tool.as_str(),
                    input.external_session_id,
                    log_path,
                    input.cwd,
                    input.input_tokens,
                    input.output_tokens,
                    input.cached_tokens,
                    input.total_tokens,
                    input.byte_offset,
                    input.line_cursor,
                    input.epoch,
                    bool_to_int(input.is_active),
                    last_event_at,
                    now,
                ],
            )?;

            self.get_session_by_log_path(log_path)?
                .ok_or_else(|| GraftError::NotFound {
                    entity: "session",
                    id: log_path.to_string(),
                })
        })
    }

    /// Update exact token counters and incremental JSONL read cursors for an existing session.
    #[allow(clippy::too_many_arguments)]
    pub fn update_session_usage(
        &self,
        log_path: &str,
        input_tokens: i64,
        output_tokens: i64,
        cached_tokens: i64,
        total_tokens: i64,
        byte_offset: i64,
        line_cursor: i64,
    ) -> Result<Session> {
        self.with_write_tx(|| {
            let now = now_rfc3339();
            let affected = self.conn.execute(
                "UPDATE sessions
                 SET input_tokens = ?1, output_tokens = ?2, cached_tokens = ?3,
                     total_tokens = ?4, byte_offset = ?5, line_cursor = ?6,
                     last_event_at = ?7, updated_at = ?7
                 WHERE log_path = ?8",
                params![
                    input_tokens,
                    output_tokens,
                    cached_tokens,
                    total_tokens,
                    byte_offset,
                    line_cursor,
                    now,
                    log_path,
                ],
            )?;
            if affected == 0 {
                return Err(GraftError::NotFound {
                    entity: "session",
                    id: log_path.to_string(),
                });
            }
            self.get_session_by_log_path(log_path)?
                .ok_or_else(|| GraftError::NotFound {
                    entity: "session",
                    id: log_path.to_string(),
                })
        })
    }

    /// Update a session's sawtooth fold epoch.
    pub fn set_session_epoch(&self, log_path: &str, epoch: i64) -> Result<Session> {
        self.with_write_tx(|| {
            let now = now_rfc3339();
            let affected = self.conn.execute(
                "UPDATE sessions SET epoch = ?1, updated_at = ?2 WHERE log_path = ?3",
                params![epoch, now, log_path],
            )?;
            if affected == 0 {
                return Err(GraftError::NotFound {
                    entity: "session",
                    id: log_path.to_string(),
                });
            }
            self.get_session_by_log_path(log_path)?
                .ok_or_else(|| GraftError::NotFound {
                    entity: "session",
                    id: log_path.to_string(),
                })
        })
    }

    /// Mark a session active or inactive.
    pub fn set_session_active(&self, log_path: &str, is_active: bool) -> Result<Session> {
        self.with_write_tx(|| {
            let now = now_rfc3339();
            let affected = self.conn.execute(
                "UPDATE sessions SET is_active = ?1, updated_at = ?2 WHERE log_path = ?3",
                params![bool_to_int(is_active), now, log_path],
            )?;
            if affected == 0 {
                return Err(GraftError::NotFound {
                    entity: "session",
                    id: log_path.to_string(),
                });
            }
            self.get_session_by_log_path(log_path)?
                .ok_or_else(|| GraftError::NotFound {
                    entity: "session",
                    id: log_path.to_string(),
                })
        })
    }

    /// Rebind an existing session (keyed by `log_path`, falling back to its canonicalized
    /// filesystem path on macOS/symlinked paths) to another non-archived Topic belonging to
    /// `workspace_id`.
    pub fn rebind_session_topic(
        &self,
        log_path: &str,
        workspace_id: &str,
        topic_id: &str,
    ) -> Result<Session> {
        let trimmed_path = log_path.trim();
        if trimmed_path.is_empty() {
            return Err(GraftError::InvalidInput(
                "session log_path cannot be empty".to_string(),
            ));
        }

        self.with_write_tx(|| {
            let topic = self.get_topic(topic_id)?;
            if topic.workspace_id != workspace_id {
                return Err(GraftError::InvalidInput(format!(
                    "topic `{topic_id}` does not belong to workspace `{workspace_id}`"
                )));
            }
            if topic.status == TopicStatus::Archived {
                return Err(GraftError::InvalidInput(format!(
                    "cannot rebind session to archived topic `{topic_id}`"
                )));
            }

            let now = now_rfc3339();
            let mut matched_path = trimmed_path.to_string();
            let mut affected = self.conn.execute(
                "UPDATE sessions
                 SET workspace_id = ?1, topic_id = ?2, updated_at = ?3
                 WHERE log_path = ?4",
                params![workspace_id, topic_id, now, &matched_path],
            )?;

            if affected == 0 {
                let canon_path = canonicalize_workspace_path(trimmed_path)
                    .to_string_lossy()
                    .to_string();
                if canon_path != matched_path {
                    affected = self.conn.execute(
                        "UPDATE sessions
                         SET workspace_id = ?1, topic_id = ?2, updated_at = ?3
                         WHERE log_path = ?4",
                        params![workspace_id, topic_id, now, &canon_path],
                    )?;
                    if affected > 0 {
                        matched_path = canon_path;
                    }
                }
            }

            if affected == 0 {
                return Err(GraftError::NotFound {
                    entity: "session",
                    id: trimmed_path.to_string(),
                });
            }

            self.get_session_by_log_path(&matched_path)?
                .ok_or_else(|| GraftError::NotFound {
                    entity: "session",
                    id: matched_path,
                })
        })
    }

    /// Look up a session by its unique `log_path`.
    pub fn get_session_by_log_path(&self, log_path: &str) -> Result<Option<Session>> {
        self.conn
            .query_row(
                "SELECT id, workspace_id, topic_id, tool, external_session_id,
                        log_path, cwd, input_tokens, output_tokens, cached_tokens, total_tokens,
                        byte_offset, line_cursor, epoch, is_active,
                        last_event_at, created_at, updated_at
                 FROM sessions WHERE log_path = ?1",
                params![log_path],
                row_to_session,
            )
            .optional()
            .map_err(GraftError::from)
    }

    /// List active or recent sessions, optionally filtered to a single workspace.
    pub fn list_sessions(
        &self,
        workspace_id: Option<&str>,
        active_only: bool,
        limit: usize,
    ) -> Result<Vec<Session>> {
        if limit == 0 {
            return Ok(Vec::new());
        }

        let sql_limit = clamp_sql_limit(limit);
        let mut out = Vec::new();
        match (workspace_id, active_only) {
            (Some(ws_id), true) => {
                let mut stmt = self.conn.prepare(
                    "SELECT id, workspace_id, topic_id, tool, external_session_id,
                            log_path, cwd, input_tokens, output_tokens, cached_tokens, total_tokens,
                            byte_offset, line_cursor, epoch, is_active,
                            last_event_at, created_at, updated_at
                     FROM sessions
                     WHERE workspace_id = ?1 AND is_active = 1
                     ORDER BY last_event_at DESC LIMIT ?2",
                )?;
                for row in stmt.query_map(params![ws_id, sql_limit], row_to_session)? {
                    out.push(row?);
                }
            }
            (Some(ws_id), false) => {
                let mut stmt = self.conn.prepare(
                    "SELECT id, workspace_id, topic_id, tool, external_session_id,
                            log_path, cwd, input_tokens, output_tokens, cached_tokens, total_tokens,
                            byte_offset, line_cursor, epoch, is_active,
                            last_event_at, created_at, updated_at
                     FROM sessions
                     WHERE workspace_id = ?1
                     ORDER BY last_event_at DESC LIMIT ?2",
                )?;
                for row in stmt.query_map(params![ws_id, sql_limit], row_to_session)? {
                    out.push(row?);
                }
            }
            (None, true) => {
                let mut stmt = self.conn.prepare(
                    "SELECT id, workspace_id, topic_id, tool, external_session_id,
                            log_path, cwd, input_tokens, output_tokens, cached_tokens, total_tokens,
                            byte_offset, line_cursor, epoch, is_active,
                            last_event_at, created_at, updated_at
                     FROM sessions
                     WHERE is_active = 1
                     ORDER BY last_event_at DESC LIMIT ?1",
                )?;
                for row in stmt.query_map(params![sql_limit], row_to_session)? {
                    out.push(row?);
                }
            }
            (None, false) => {
                let mut stmt = self.conn.prepare(
                    "SELECT id, workspace_id, topic_id, tool, external_session_id,
                            log_path, cwd, input_tokens, output_tokens, cached_tokens, total_tokens,
                            byte_offset, line_cursor, epoch, is_active,
                            last_event_at, created_at, updated_at
                     FROM sessions
                     ORDER BY last_event_at DESC LIMIT ?1",
                )?;
                for row in stmt.query_map(params![sql_limit], row_to_session)? {
                    out.push(row?);
                }
            }
        }
        Ok(out)
    }

    // =========================================================================
    // kv_settings CRUD
    // =========================================================================

    /// Read a setting value by key.
    pub fn get_setting(&self, key: &str) -> Result<Option<String>> {
        self.conn
            .query_row(
                "SELECT value FROM kv_settings WHERE key = ?1",
                params![key],
                |row| row.get(0),
            )
            .optional()
            .map_err(GraftError::from)
    }

    /// Upsert a setting key/value pair.
    pub fn set_setting(&self, key: &str, value: &str) -> Result<()> {
        if key.trim().is_empty() {
            return Err(GraftError::InvalidInput(
                "setting key cannot be empty".to_string(),
            ));
        }
        self.with_write_tx(|| {
            let now = now_rfc3339();
            self.conn.execute(
                "INSERT INTO kv_settings (key, value, updated_at)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                params![key, value, now],
            )?;
            Ok(())
        })
    }

    /// Delete a setting key.
    pub fn delete_setting(&self, key: &str) -> Result<bool> {
        self.with_write_tx(|| {
            let affected = self
                .conn
                .execute("DELETE FROM kv_settings WHERE key = ?1", params![key])?;
            Ok(affected > 0)
        })
    }

    /// List all stored settings ordered by key.
    pub fn list_settings(&self) -> Result<Vec<(String, String)>> {
        let mut stmt = self
            .conn
            .prepare("SELECT key, value FROM kv_settings ORDER BY key ASC")?;
        let rows =
            stmt.query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Read and deserialize a JSON-encoded setting value.
    pub fn get_setting_json<T: serde::de::DeserializeOwned>(&self, key: &str) -> Result<Option<T>> {
        match self.get_setting(key)? {
            Some(raw) => Ok(Some(serde_json::from_str(&raw)?)),
            None => Ok(None),
        }
    }

    /// Serialize and upsert a JSON-encoded setting value.
    pub fn set_setting_json<T: serde::Serialize>(&self, key: &str, value: &T) -> Result<()> {
        let serialized = serde_json::to_string(value)?;
        self.set_setting(key, &serialized)
    }
}

// =============================================================================
// Internal Row Mapping & FTS5 Query Helpers
// =============================================================================

pub(crate) fn bool_to_int(b: bool) -> i64 {
    if b {
        1
    } else {
        0
    }
}

pub(crate) fn row_to_workspace(row: &Row<'_>) -> rusqlite::Result<Workspace> {
    Ok(Workspace {
        id: row.get(0)?,
        name: row.get(1)?,
        root_path: row.get(2)?,
        active_topic_id: row.get(3)?,
        created_at: row.get(4)?,
        updated_at: row.get(5)?,
    })
}

pub(crate) fn row_to_topic(row: &Row<'_>) -> rusqlite::Result<Topic> {
    let status_str: String = row.get(4)?;
    let status = TopicStatus::from_str(&status_str).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(4, rusqlite::types::Type::Text, Box::new(e))
    })?;
    Ok(Topic {
        id: row.get(0)?,
        workspace_id: row.get(1)?,
        title: row.get(2)?,
        summary: row.get(3)?,
        status,
        revision: row.get(5)?,
        created_at: row.get(6)?,
        updated_at: row.get(7)?,
    })
}

pub(crate) fn row_to_node(row: &Row<'_>) -> rusqlite::Result<Node> {
    let kind_str: String = row.get(3)?;
    let kind = NodeKind::from_str(&kind_str).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(3, rusqlite::types::Type::Text, Box::new(e))
    })?;

    let status_str: String = row.get(6)?;
    let status = NodeStatus::from_str(&status_str).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(6, rusqlite::types::Type::Text, Box::new(e))
    })?;

    let verdict_by_opt: Option<String> = row.get(8)?;
    let verdict_by = match verdict_by_opt {
        Some(ref s) if !s.is_empty() => Some(VerdictBy::from_str(s).map_err(|e| {
            rusqlite::Error::FromSqlConversionFailure(8, rusqlite::types::Type::Text, Box::new(e))
        })?),
        _ => None,
    };

    let source_tool_opt: Option<String> = row.get(11)?;
    let source_tool = match source_tool_opt {
        Some(ref s) if !s.is_empty() => Some(ToolKind::from_str(s).map_err(|e| {
            rusqlite::Error::FromSqlConversionFailure(11, rusqlite::types::Type::Text, Box::new(e))
        })?),
        _ => None,
    };

    let anchors_raw: String = row.get(13)?;
    let file_anchors: Vec<String> = serde_json::from_str(&anchors_raw).unwrap_or_default();

    Ok(Node {
        id: row.get(0)?,
        workspace_id: row.get(1)?,
        topic_id: row.get(2)?,
        kind,
        title: row.get(4)?,
        detail: row.get(5)?,
        status,
        verdict_reason: row.get(7)?,
        verdict_by,
        is_global_redline: row.get::<_, i64>(9)? != 0,
        human_locked: row.get::<_, i64>(10)? != 0,
        source_tool,
        source_session_id: row.get(12)?,
        file_anchors,
        confidence: row.get(14)?,
        created_at: row.get(15)?,
        updated_at: row.get(16)?,
    })
}

pub(crate) fn row_to_edge(row: &Row<'_>) -> rusqlite::Result<Edge> {
    let kind_str: String = row.get(4)?;
    let kind = EdgeKind::from_str(&kind_str).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(4, rusqlite::types::Type::Text, Box::new(e))
    })?;
    Ok(Edge {
        id: row.get(0)?,
        topic_id: row.get(1)?,
        from_id: row.get(2)?,
        to_id: row.get(3)?,
        kind,
        created_at: row.get(5)?,
    })
}

pub(crate) fn row_to_session(row: &Row<'_>) -> rusqlite::Result<Session> {
    let tool_str: String = row.get(3)?;
    let tool = ToolKind::from_str(&tool_str).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(3, rusqlite::types::Type::Text, Box::new(e))
    })?;
    Ok(Session {
        id: row.get(0)?,
        workspace_id: row.get(1)?,
        topic_id: row.get(2)?,
        tool,
        external_session_id: row.get(4)?,
        log_path: row.get(5)?,
        cwd: row.get(6)?,
        input_tokens: row.get(7)?,
        output_tokens: row.get(8)?,
        cached_tokens: row.get(9)?,
        total_tokens: row.get(10)?,
        byte_offset: row.get(11)?,
        line_cursor: row.get(12)?,
        epoch: row.get(13)?,
        is_active: row.get::<_, i64>(14)? != 0,
        last_event_at: row.get(15)?,
        created_at: row.get(16)?,
        updated_at: row.get(17)?,
    })
}

struct ValidatedTranslationInput {
    node_id: String,
    lang: String,
    source_hash: String,
    title: String,
    detail: String,
    verdict_reason: Option<String>,
}

fn validate_translation_input(
    input: UpsertNodeTranslationInput,
) -> Result<ValidatedTranslationInput> {
    let node_id = input.node_id.trim();
    if node_id.is_empty() {
        return Err(GraftError::InvalidInput(
            "translation node_id cannot be empty".to_string(),
        ));
    }
    let lang = normalize_lang_code(&input.lang);
    if lang.is_empty() {
        return Err(GraftError::InvalidInput(format!(
            "invalid translation language code: `{}`",
            input.lang
        )));
    }
    let source_hash = input.source_hash.trim();
    if source_hash.is_empty() || source_hash.chars().any(char::is_control) {
        return Err(GraftError::InvalidInput(
            "translation source_hash cannot be empty or contain control characters".to_string(),
        ));
    }
    let title = input.title.trim();
    if title.is_empty() {
        return Err(GraftError::InvalidInput(
            "translation title cannot be empty".to_string(),
        ));
    }
    let detail = input.detail.trim().to_string();
    let verdict_reason = input
        .verdict_reason
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);

    Ok(ValidatedTranslationInput {
        node_id: node_id.to_string(),
        lang,
        source_hash: source_hash.to_string(),
        title: title.to_string(),
        detail,
        verdict_reason,
    })
}

pub(crate) fn row_to_node_translation(row: &Row<'_>) -> rusqlite::Result<NodeTranslation> {
    Ok(NodeTranslation {
        node_id: row.get(0)?,
        lang: row.get(1)?,
        source_hash: row.get(2)?,
        title: row.get(3)?,
        detail: row.get(4)?,
        verdict_reason: row.get(5)?,
        updated_at: row.get(6)?,
    })
}

/// Safely escapes arbitrary user/agent text into an FTS5 `MATCH` expression where every
/// extracted token is double-quoted (`"tok1" OR "tok2"`), eliminating FTS5 syntax errors
/// from quotes, colons, operators (`OR`/`AND`/`NOT`/`NEAR`), hyphens, or punctuation.
pub(crate) fn build_safe_fts5_query(input: &str) -> Option<String> {
    let mut tokens = Vec::new();
    let mut seen = HashSet::new();
    let mut current = String::new();
    let mut current_is_cjk: Option<bool> = None;

    for ch in input.chars() {
        let ch_cjk = is_cjk_letter(ch);
        let ch_latin = ch.is_alphanumeric() && !ch_cjk;

        if ch_cjk || ch_latin {
            if let Some(prev_cjk) = current_is_cjk {
                if prev_cjk != ch_cjk && !current.is_empty() {
                    push_fts_token(&mut tokens, &mut seen, &mut current);
                }
            }
            current_is_cjk = Some(ch_cjk);
            for lc in ch.to_lowercase() {
                current.push(lc);
            }
        } else if !current.is_empty() {
            push_fts_token(&mut tokens, &mut seen, &mut current);
            current_is_cjk = None;
        }
    }
    if !current.is_empty() {
        push_fts_token(&mut tokens, &mut seen, &mut current);
    }

    if tokens.is_empty() {
        return None;
    }

    tokens.truncate(32);

    let expr = tokens
        .into_iter()
        .map(|tok| format!("\"{}\"", tok.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(" OR ");
    Some(expr)
}

fn push_fts_token(tokens: &mut Vec<String>, seen: &mut HashSet<String>, current: &mut String) {
    let tok = std::mem::take(current);
    let char_count = tok.chars().count();
    let is_cjk = tok.chars().any(is_cjk_char);
    if ((is_cjk && char_count >= 1 && !is_cjk_prohibition_token(&tok))
        || (!is_cjk && char_count >= 2 && !is_english_stopword(&tok)))
        && seen.insert(tok.clone())
    {
        tokens.push(tok);
    }
}

pub(crate) fn is_cjk_prohibition_token(tok: &str) -> bool {
    matches!(
        tok,
        "禁止" | "严禁" | "不要" | "不得" | "切勿" | "不可" | "不能" | "必须" | "避免"
    )
}

pub(crate) fn escape_like(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' | '%' | '_' => {
                out.push('\\');
                out.push(ch);
            }
            other => out.push(other),
        }
    }
    out
}

/// Returns `true` if `ch` is a CJK ideograph, Hiragana/Katakana, Hangul syllable,
/// or CJK fullwidth punctuation character.
pub(crate) fn is_cjk_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3400..=0x4DBF   // CJK Unified Ideographs Extension A
        | 0x4E00..=0x9FFF // CJK Unified Ideographs
        | 0xF900..=0xFAFF // CJK Compatibility Ideographs
        | 0x3040..=0x30FF // Hiragana & Katakana
        | 0xAC00..=0xD7AF // Hangul Syllables
        | 0x3000..=0x303F // CJK Symbols and Punctuation
        | 0xFF00..=0xFFEF // Halfwidth and Fullwidth Forms
    )
}

/// Returns `true` for CJK ideograph/kana/hangul letter characters (excluding punctuation).
pub(crate) fn is_cjk_letter(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3400..=0x4DBF
        | 0x4E00..=0x9FFF
        | 0xF900..=0xFAFF
        | 0x3040..=0x30FF
        | 0xAC00..=0xD7AF
    )
}

pub(crate) fn is_english_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "a" | "an"
            | "the"
            | "and"
            | "or"
            | "but"
            | "if"
            | "in"
            | "on"
            | "at"
            | "to"
            | "for"
            | "of"
            | "by"
            | "with"
            | "from"
            | "as"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "it"
            | "its"
            | "this"
            | "that"
            | "these"
            | "those"
            | "we"
            | "our"
            | "you"
            | "your"
            | "will"
            | "would"
            | "should"
            | "could"
            | "can"
            | "may"
            | "into"
            | "over"
            | "under"
            | "do"
            | "does"
            | "did"
            | "done"
            | "not"
            | "no"
            | "never"
            | "avoid"
            | "must"
            | "have"
            | "has"
            | "had"
            | "so"
            | "don"
            | "dont"
            | "cannot"
            | "cant"
    )
}
