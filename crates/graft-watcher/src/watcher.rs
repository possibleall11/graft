//! Background incremental session transcript watcher (`notify 9.0` + periodic
//! fallback scan for newly created dated directories such as
//! `~/.codex/sessions/YYYY/MM/DD`).
//!
//! Persists exact `cursor_offset` (`byte_offset`), `line_cursor`, `last_input_tokens`,
//! `last_output_tokens`, `cached_tokens`, `total_tokens`, `context_limit`, and session
//! health `status` (`active` vs `bloated`) into `GraftStore`, emits real-time
//! `WatcherEvent`s over a `tokio::sync::broadcast` channel, and forwards post-startup
//! turn deltas to the debounced async [`DebouncedDistiller`].

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use graft_core::{
    canonicalize_workspace_path, GraftError, GraftStore, Session, ToolKind, TopicStatus,
    UpsertSessionInput,
};
use notify::event::ModifyKind;
use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use serde::{Deserialize, Serialize};
use tokio::sync::{broadcast, mpsc, watch};
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};

pub use crate::distiller::distill_session_backfill;
use crate::distiller::{DebouncedDistiller, DistillApplyStats, DistillBatch, DistillerConfig};
use crate::error::{Result, WatcherError};
use crate::parsers::{
    compute_session_status, infer_context_limit, is_antigravity_subagent_file,
    is_disallowed_workspace_path, is_transcript_file, parse_transcript_incremental,
    scan_antigravity_range_for_explicit_user, CwdProvenance, IncrementalCursor,
    SessionHealthStatus, TurnRecord, DEFAULT_BLOAT_THRESHOLD,
};
use crate::AgentSource;

/// Default periodic fallback scan interval (milliseconds) to catch newly created
/// dated directories (e.g. `~/.codex/sessions/YYYY/MM/DD`) or coalesced events.
pub const DEFAULT_FALLBACK_SCAN_MS: u64 = 2_000;

/// Default broadcast channel capacity for real-time `WatcherEvent` subscribers.
pub const DEFAULT_EVENT_CHANNEL_CAPACITY: usize = 256;

const CODEX_MAX_SCAN_DEPTH: usize = 4;
const CLAUDE_MAX_SCAN_DEPTH: usize = 2;
const SESSION_META_KEY_PREFIX: &str = "watcher.session_meta.";

/// A single root directory monitored for a specific coding agent's JSONL transcripts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchRoot {
    pub source: AgentSource,
    pub path: PathBuf,
}

impl WatchRoot {
    pub fn new(source: AgentSource, path: impl Into<PathBuf>) -> Self {
        Self {
            source,
            path: path.into(),
        }
    }
}

/// Returns the default local transcript root directories for Antigravity, Codex,
/// and Claude Code (resolved relative to the user's home directory).
pub fn default_watch_roots() -> Vec<WatchRoot> {
    let Some(home) = dirs::home_dir() else {
        return Vec::new();
    };
    vec![
        WatchRoot::new(
            AgentSource::Antigravity,
            home.join(".gemini").join("antigravity").join("brain"),
        ),
        WatchRoot::new(AgentSource::Codex, home.join(".codex").join("sessions")),
        WatchRoot::new(AgentSource::ClaudeCode, home.join(".claude").join("projects")),
    ]
}

/// Configuration for [`SessionWatcher`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WatcherConfig {
    /// Root directories to watch; missing directories are safely skipped without error.
    pub roots: Vec<WatchRoot>,
    /// Context usage ratio (`input_tokens / context_limit`) above which a session is
    /// marked `bloated` (default `0.45`).
    pub bloat_threshold: f64,
    /// Periodic fallback scan interval in milliseconds (default `2000`).
    pub fallback_scan_ms: u64,
    /// Broadcast channel buffer capacity for `WatcherEvent`s.
    pub event_channel_capacity: usize,
    /// Whether to perform an initial scan of existing files on startup (default `true`).
    pub scan_on_start: bool,
    /// Optional age limit (seconds) for pre-existing files at startup.
    /// Pre-existing files older than this threshold are skipped across BOTH initial and
    /// fallback scans until modified after startup. `None` scans all pre-existing files.
    pub initial_scan_max_age_secs: Option<u64>,
    /// Whether turns already present on disk before startup should be sent to the LLM
    /// distiller (default `false` so startup never burns API quota on historical logs).
    pub distill_on_initial_scan: bool,
    /// Automatically create a `Workspace` and active `Topic` in `GraftStore` when a
    /// transcript reports a `cwd` that is not yet registered (default `true`).
    pub auto_create_workspace: bool,
    /// Default title used when auto-creating a workspace's first active Topic.
    pub default_topic_title: String,
    /// Optional explicit mapping from external session ID (e.g. Antigravity `<conv-id>`)
    /// or canonical `log_path` to a workspace directory path.
    pub session_workspace_map: HashMap<String, PathBuf>,
    /// Optional fallback workspace path when a transcript does not yet contain a `cwd`.
    pub fallback_workspace_path: Option<PathBuf>,
    /// Optional override for per-source default context window limits.
    pub default_context_limits: HashMap<AgentSource, u64>,
    /// Debounced async graph distiller configuration.
    pub distiller: DistillerConfig,
}

impl Default for WatcherConfig {
    fn default() -> Self {
        Self {
            roots: default_watch_roots(),
            bloat_threshold: DEFAULT_BLOAT_THRESHOLD,
            fallback_scan_ms: DEFAULT_FALLBACK_SCAN_MS,
            event_channel_capacity: DEFAULT_EVENT_CHANNEL_CAPACITY,
            scan_on_start: true,
            initial_scan_max_age_secs: Some(14 * 24 * 3600),
            distill_on_initial_scan: false,
            auto_create_workspace: true,
            default_topic_title: "Active Session".to_string(),
            session_workspace_map: HashMap::new(),
            fallback_workspace_path: None,
            default_context_limits: HashMap::new(),
            distiller: DistillerConfig::default(),
        }
    }
}

/// Persisted telemetry sidecar stored under `kv_settings` (`watcher.session_meta.<session_id>`)
/// so `context_limit`, `status`, `model`, and `usage_ratio` survive restarts cleanly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersistedSessionMeta {
    pub context_limit: u64,
    #[serde(default)]
    pub context_limit_explicit: bool,
    pub status: SessionHealthStatus,
    pub usage_ratio: f64,
    pub model: Option<String>,
    pub uncached_input_tokens: u64,
    #[serde(default)]
    pub cwd_provenance: Option<CwdProvenance>,
}

/// Real-time snapshot of a tracked session emitted in [`WatcherEvent::SessionUpdated`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionSnapshot {
    pub session_id: String,
    pub external_session_id: Option<String>,
    pub workspace_id: Option<String>,
    pub topic_id: Option<String>,
    pub source: AgentSource,
    pub tool: ToolKind,
    pub log_path: String,
    pub cwd: Option<String>,
    pub model: Option<String>,
    pub cursor_offset: u64,
    pub line_cursor: u64,
    pub last_input_tokens: u64,
    pub uncached_input_tokens: u64,
    pub cached_tokens: u64,
    pub last_output_tokens: u64,
    pub total_tokens: u64,
    pub context_limit: u64,
    pub usage_ratio: f64,
    pub status: SessionHealthStatus,
    pub last_event_at: String,
}

/// Real-time incremental turn delta emitted in [`WatcherEvent::TurnDelta`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnDeltaEvent {
    pub session_id: String,
    pub external_session_id: Option<String>,
    pub workspace_id: Option<String>,
    pub topic_id: Option<String>,
    pub source: AgentSource,
    pub log_path: String,
    pub turns: Vec<TurnRecord>,
}

/// Real-time distillation completion payload emitted in [`WatcherEvent::DistillCompleted`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistillCompletedEvent {
    pub workspace_id: String,
    pub topic_id: String,
    pub source: AgentSource,
    pub log_path: String,
    pub external_session_id: Option<String>,
    pub stats: DistillApplyStats,
}

/// Non-fatal distillation failure payload emitted in [`WatcherEvent::DistillError`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistillErrorEvent {
    pub workspace_id: Option<String>,
    pub topic_id: Option<String>,
    pub source: AgentSource,
    pub log_path: String,
    pub message: String,
}

/// Real-time events broadcast by [`SessionWatcher`] for `src-tauri` UI push updates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", content = "data", rename_all = "snake_case")]
pub enum WatcherEvent {
    SessionUpdated(SessionSnapshot),
    TurnDelta(TurnDeltaEvent),
    DistillCompleted(DistillCompletedEvent),
    DistillError(DistillErrorEvent),
}

/// Load persisted extended session metadata (`context_limit`, `status`, `model`)
/// for a `Session` from `GraftStore::kv_settings`.
pub fn load_session_meta(
    store: &GraftStore,
    session_id: &str,
) -> Result<Option<PersistedSessionMeta>> {
    let key = format!("{SESSION_META_KEY_PREFIX}{session_id}");
    Ok(store.get_setting_json(&key)?)
}

/// Save extended session metadata (`context_limit`, `status`, `model`) into `GraftStore::kv_settings`.
pub fn save_session_meta(
    store: &GraftStore,
    session_id: &str,
    meta: &PersistedSessionMeta,
) -> Result<()> {
    let key = format!("{SESSION_META_KEY_PREFIX}{session_id}");
    store.set_setting_json(&key, meta)?;
    Ok(())
}

/// Handle to a running background [`SessionWatcher`].
pub struct SessionWatcher {
    events_tx: broadcast::Sender<WatcherEvent>,
    shutdown_tx: watch::Sender<bool>,
    distill_cfg_tx: mpsc::UnboundedSender<DistillerConfig>,
    task: Option<JoinHandle<()>>,
}

impl SessionWatcher {
    /// Start a background watcher using a dedicated SQLite connection to `db_path`.
    pub fn start_with_db_path(db_path: impl AsRef<Path>, config: WatcherConfig) -> Result<Self> {
        let store = GraftStore::open(db_path)?;
        Self::start_with_store(Arc::new(Mutex::new(store)), config)
    }

    /// Start a background watcher backed by a caller-supplied `Arc<Mutex<GraftStore>>`
    /// (supports both file-backed and in-memory SQLite stores for tests and Tauri integration).
    pub fn start_with_store(
        store: Arc<Mutex<GraftStore>>,
        config: WatcherConfig,
    ) -> Result<Self> {
        let cap = config.event_channel_capacity.max(16);
        let (events_tx, _) = broadcast::channel(cap);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        let distiller = DebouncedDistiller::spawn(
            config.distiller.clone(),
            Arc::clone(&store),
            events_tx.clone(),
        )?;

        // Build `notify 9.0` watcher bridging FS events into an async unbounded channel.
        let (fs_tx, fs_rx) = mpsc::unbounded_channel::<notify::Result<Event>>();
        let mut fs_watcher = notify::recommended_watcher(move |res| {
            let _ = fs_tx.send(res);
        })?;

        let startup_now = SystemTime::now();
        let mut root_states = Vec::with_capacity(config.roots.len());
        let mut preexisting_files: HashMap<PathBuf, PreexistingFileInfo> = HashMap::new();

        for root in &config.roots {
            let canon = canonicalize_workspace_path(&root.path);
            let mut watched = false;
            if root.path.is_dir() {
                // Fast targeted snapshot of pre-existing transcript files before returning so:
                // 1. Files created after startup are NEVER misclassified as pre-existing.
                // 2. Untouched historical files stay skipped across BOTH initial and fallback
                //    scans and pre-existing bytes `<= initial_len` are NEVER distilled when
                //    `distill_on_initial_scan == false`.
                let mut existing = Vec::new();
                collect_transcript_files(root.source, &canon, &mut existing);
                for f in existing {
                    if let Ok(meta) = std::fs::metadata(&f) {
                        let modified = meta.modified().ok();
                        let skipped_as_stale = config.initial_scan_max_age_secs.is_some_and(
                            |max_age| {
                                modified
                                    .and_then(|m| startup_now.duration_since(m).ok())
                                    .is_some_and(|age| age.as_secs() > max_age)
                            },
                        );
                        preexisting_files.insert(
                            f,
                            PreexistingFileInfo {
                                len: meta.len(),
                                modified,
                                skipped_as_stale,
                            },
                        );
                    }
                }

                match fs_watcher.watch(&root.path, RecursiveMode::Recursive) {
                    Ok(()) => {
                        watched = true;
                        info!(
                            source = %root.source,
                            path = %root.path.display(),
                            "watching transcript root directory"
                        );
                    }
                    Err(err) => {
                        warn!(
                            source = %root.source,
                            path = %root.path.display(),
                            error = %err,
                            "failed to register watch on root directory; periodic fallback scan will still monitor it"
                        );
                    }
                }
            } else {
                debug!(
                    source = %root.source,
                    path = %root.path.display(),
                    "transcript root directory does not exist yet; skipping watch until created"
                );
            }
            root_states.push(RootWatchState {
                source: root.source,
                raw_path: root.path.clone(),
                canonical_path: canon,
                watched,
            });
        }

        let (distill_cfg_tx, distill_cfg_rx) = mpsc::unbounded_channel::<DistillerConfig>();
        let events_for_task = events_tx.clone();
        let store_for_task = Arc::clone(&store);
        let task = tokio::spawn(async move {
            let mut runtime = WatcherRuntime::new(
                store_for_task,
                config,
                root_states,
                preexisting_files,
                fs_watcher,
                events_for_task,
                distiller,
            );
            runtime.run(fs_rx, shutdown_rx, distill_cfg_rx).await;
            runtime.shutdown_distiller().await;
        });

        Ok(Self {
            events_tx,
            shutdown_tx,
            distill_cfg_tx,
            task: Some(task),
        })
    }

    /// Subscribe to real-time [`WatcherEvent`] notifications (`SessionUpdated`,
    /// `TurnDelta`, `DistillCompleted`, `DistillError`).
    pub fn subscribe(&self) -> broadcast::Receiver<WatcherEvent> {
        self.events_tx.subscribe()
    }

    /// Access the underlying broadcast sender (useful for wiring into Tauri managed state).
    pub fn event_sender(&self) -> broadcast::Sender<WatcherEvent> {
        self.events_tx.clone()
    }

    /// Dynamically update the background distiller configuration without restarting the watcher.
    pub fn update_distiller_config(&self, config: DistillerConfig) {
        let _ = self.distill_cfg_tx.send(config);
    }

    /// Gracefully shut down the watcher, filesystem listener, and debounced distiller.
    pub async fn shutdown(mut self) {
        let _ = self.shutdown_tx.send(true);
        if let Some(handle) = self.task.take() {
            let _ = handle.await;
        }
    }
}

impl Drop for SessionWatcher {
    fn drop(&mut self) {
        let _ = self.shutdown_tx.send(true);
    }
}

// =============================================================================
// Internal Watcher Runtime
// =============================================================================

#[derive(Clone)]
struct RootWatchState {
    source: AgentSource,
    raw_path: PathBuf,
    canonical_path: PathBuf,
    watched: bool,
}

#[derive(Debug, Clone)]
struct PreexistingFileInfo {
    len: u64,
    modified: Option<SystemTime>,
    skipped_as_stale: bool,
}

#[derive(Debug, Clone)]
struct DiscoveredFile {
    source: AgentSource,
    canon_path: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
}

#[derive(Debug, Clone)]
struct SessionRuntimeState {
    session_id: Option<String>,
    external_session_id: Option<String>,
    workspace_id: Option<String>,
    topic_id: Option<String>,
    cwd: Option<String>,
    cwd_provenance: Option<CwdProvenance>,
    model: Option<String>,
    cursor: IncrementalCursor,
    last_observed_file_len: u64,
    last_input_tokens: u64,
    uncached_input_tokens: u64,
    cached_tokens: u64,
    last_output_tokens: u64,
    total_tokens: u64,
    context_limit: u64,
    context_limit_explicit: bool,
    epoch: i64,
    last_event_at: Option<String>,
}

#[derive(Debug, Clone, Copy)]
struct IgnoredSubagentState {
    cursor: IncrementalCursor,
    last_observed_file_len: u64,
}

struct WatcherRuntime {
    store: Arc<Mutex<GraftStore>>,
    config: WatcherConfig,
    roots: Vec<RootWatchState>,
    preexisting_files: HashMap<PathBuf, PreexistingFileInfo>,
    fs_watcher: RecommendedWatcher,
    events_tx: broadcast::Sender<WatcherEvent>,
    distiller: Option<DebouncedDistiller>,
    sessions: HashMap<String, SessionRuntimeState>,
    /// Transcript paths flagged as internal Graft distillation conversations
    /// (`INTERNAL_DISTILL_SENTINEL`), mapped to their last observed byte length so
    /// subsequent scans skip them in O(1) unless truncated/recreated.
    ignored_internal_files: HashMap<PathBuf, u64>,
    /// Antigravity background subagent / Swarm worker transcripts skipped cleanly
    /// (O(1) when unchanged, O(delta) when growing so a later `USER_EXPLICIT` turn
    /// can still un-ignore the file).
    ignored_subagent_files: HashMap<PathBuf, IgnoredSubagentState>,
}

impl WatcherRuntime {
    fn new(
        store: Arc<Mutex<GraftStore>>,
        config: WatcherConfig,
        roots: Vec<RootWatchState>,
        preexisting_files: HashMap<PathBuf, PreexistingFileInfo>,
        fs_watcher: RecommendedWatcher,
        events_tx: broadcast::Sender<WatcherEvent>,
        distiller: DebouncedDistiller,
    ) -> Self {
        Self {
            store,
            config,
            roots,
            preexisting_files,
            fs_watcher,
            events_tx,
            distiller: Some(distiller),
            sessions: HashMap::new(),
            ignored_internal_files: HashMap::new(),
            ignored_subagent_files: HashMap::new(),
        }
    }

    async fn shutdown_distiller(&mut self) {
        if let Some(d) = self.distiller.take() {
            d.shutdown().await;
        }
    }

    async fn run(
        &mut self,
        mut fs_rx: mpsc::UnboundedReceiver<notify::Result<Event>>,
        mut shutdown_rx: watch::Receiver<bool>,
        mut distill_cfg_rx: mpsc::UnboundedReceiver<DistillerConfig>,
    ) {
        // Hydrate ALL known cursors from `GraftStore` so restarts resume at exact byte offsets.
        if let Err(err) = self.hydrate_existing_sessions().await {
            warn!(error = %err, "failed to hydrate prior session cursors from GraftStore");
        }

        if self.config.scan_on_start && !*shutdown_rx.borrow() {
            self.try_watch_newly_appeared_roots().await;
            self.scan_all_roots(&shutdown_rx).await;
        }

        let scan_interval = Duration::from_millis(self.config.fallback_scan_ms.max(100));
        let mut fallback_tick = tokio::time::interval(scan_interval);
        fallback_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        // Consume the immediate first tick.
        fallback_tick.tick().await;

        let mut cfg_channel_open = true;

        loop {
            tokio::select! {
                biased;

                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                }

                maybe_cfg = distill_cfg_rx.recv(), if cfg_channel_open => {
                    match maybe_cfg {
                        Some(new_cfg) => {
                            if let Some(ref d) = self.distiller {
                                d.update_config(new_cfg);
                            }
                        }
                        None => {
                            cfg_channel_open = false;
                        }
                    }
                }

                maybe_event = fs_rx.recv() => {
                    let Some(first_res) = maybe_event else {
                        break;
                    };
                    // Coalesce any queued burst of `notify` events into a single deduplicated batch.
                    let mut raw_paths = Vec::new();
                    collect_relevant_event_paths(first_res, &mut raw_paths);
                    while let Ok(next_res) = fs_rx.try_recv() {
                        collect_relevant_event_paths(next_res, &mut raw_paths);
                    }
                    if !raw_paths.is_empty() {
                        self.handle_coalesced_fs_paths(raw_paths, &shutdown_rx).await;
                    }
                }

                _ = fallback_tick.tick() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                    self.try_watch_newly_appeared_roots().await;
                    self.scan_all_roots(&shutdown_rx).await;
                }
            }
        }
    }

    async fn hydrate_existing_sessions(&mut self) -> Result<()> {
        let store = Arc::clone(&self.store);
        let default_limits = self.config.default_context_limits.clone();

        let (loaded, deactivated_subagents) = tokio::task::spawn_blocking(move || {
            // Phase 1: briefly lock SQLite to snapshot all stored sessions and metadata,
            // then release the mutex before performing any disk I/O scans.
            let rows_with_meta = {
                let guard = store
                    .lock()
                    .map_err(|e| WatcherError::Sync(format!("store mutex poisoned: {e}")))?;
                // Load all stored sessions (no arbitrary 1,000-session truncation).
                let rows = guard.list_sessions(None, false, usize::MAX)?;
                let mut pairs = Vec::with_capacity(rows.len());
                for row in rows {
                    let meta = load_session_meta(&guard, &row.id).ok().flatten();
                    pairs.push((row, meta));
                }
                pairs
            };

            // Phase 2: unlocked filesystem check for legacy Antigravity subagent transcripts.
            let mut out = Vec::with_capacity(rows_with_meta.len());
            let mut subagents = Vec::new();
            let mut paths_to_deactivate = Vec::new();
            for (row, meta) in rows_with_meta {
                if row.tool == ToolKind::Antigravity {
                    let path = PathBuf::from(&row.log_path);
                    if path.is_file() && is_antigravity_subagent_file(&path).unwrap_or(false) {
                        if row.is_active {
                            paths_to_deactivate.push(row.log_path.clone());
                        }
                        let file_len = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                        let row_off = u64::try_from(row.byte_offset).unwrap_or(0);
                        let cursor = if row_off <= file_len {
                            IncrementalCursor {
                                byte_offset: row_off,
                                line_cursor: u64::try_from(row.line_cursor).unwrap_or(0),
                            }
                        } else {
                            IncrementalCursor::default()
                        };
                        subagents.push((
                            canonicalize_existing_or_lexical(&path),
                            IgnoredSubagentState {
                                cursor,
                                last_observed_file_len: file_len,
                            },
                        ));
                        continue;
                    }
                }
                out.push((row, meta));
            }

            // Phase 3: briefly re-acquire SQLite mutex ONLY to deactivate confirmed subagents.
            if !paths_to_deactivate.is_empty() {
                let guard = store
                    .lock()
                    .map_err(|e| WatcherError::Sync(format!("store mutex poisoned: {e}")))?;
                for log_path in paths_to_deactivate {
                    let _ = guard.set_session_active(&log_path, false);
                }
            }

            Ok::<_, WatcherError>((out, subagents))
        })
        .await
        .map_err(|e| WatcherError::Sync(format!("hydrate join error: {e}")))??;

        for (canon_path, ignored_state) in deactivated_subagents {
            self.ignored_subagent_files
                .insert(canon_path, ignored_state);
        }
        for (sess, meta) in loaded {
            let state = build_runtime_state_from_db(sess, meta, &default_limits);
            let log_path = state.0;
            self.sessions.insert(log_path, state.1);
        }
        Ok(())
    }

    async fn try_watch_newly_appeared_roots(&mut self) {
        let unwatched_indices: Vec<(usize, PathBuf)> = self
            .roots
            .iter()
            .enumerate()
            .filter(|(_, r)| !r.watched)
            .map(|(idx, r)| (idx, r.raw_path.clone()))
            .collect();

        if unwatched_indices.is_empty() {
            return;
        }

        let appeared = tokio::task::spawn_blocking(move || {
            let mut ready = Vec::new();
            for (idx, raw) in unwatched_indices {
                if raw.is_dir() {
                    let canon = canonicalize_workspace_path(&raw);
                    ready.push((idx, canon));
                }
            }
            ready
        })
        .await
        .unwrap_or_default();

        for (idx, canon) in appeared {
            if let Some(root) = self.roots.get_mut(idx) {
                root.canonical_path = canon;
                match self
                    .fs_watcher
                    .watch(&root.raw_path, RecursiveMode::Recursive)
                {
                    Ok(()) => {
                        root.watched = true;
                        info!(
                            source = %root.source,
                            path = %root.raw_path.display(),
                            "registered watch on newly created transcript root"
                        );
                    }
                    Err(err) => {
                        warn!(
                            source = %root.source,
                            path = %root.raw_path.display(),
                            error = %err,
                            "could not watch newly created root; continuing with fallback scan"
                        );
                    }
                }
            }
        }
    }

    async fn handle_coalesced_fs_paths(
        &mut self,
        raw_paths: Vec<PathBuf>,
        shutdown_rx: &watch::Receiver<bool>,
    ) {
        let roots_snapshot = self.roots.clone();
        let discovered = tokio::task::spawn_blocking(move || {
            let mut seen_paths = HashSet::new();
            let mut results = Vec::new();
            for raw_path in raw_paths {
                let canon = canonicalize_existing_or_lexical(&raw_path);
                if !seen_paths.insert(canon.clone()) {
                    continue;
                }
                let Some(source) = detect_source_for_path(&roots_snapshot, &canon, &raw_path)
                else {
                    continue;
                };

                if canon.is_dir() {
                    let mut files = Vec::new();
                    collect_transcript_files_under_dir(source, &canon, &mut files);
                    for f in files {
                        if let Ok(meta) = std::fs::metadata(&f) {
                            results.push(DiscoveredFile {
                                source,
                                canon_path: f,
                                len: meta.len(),
                                modified: meta.modified().ok(),
                            });
                        }
                    }
                } else if canon.is_file() && is_transcript_file(source, &canon) {
                    if let Ok(meta) = std::fs::metadata(&canon) {
                        results.push(DiscoveredFile {
                            source,
                            canon_path: canon,
                            len: meta.len(),
                            modified: meta.modified().ok(),
                        });
                    }
                }
            }
            results
        })
        .await
        .unwrap_or_default();

        let mut seen_files = HashSet::new();
        for item in discovered {
            if *shutdown_rx.borrow() {
                return;
            }
            if !seen_files.insert(item.canon_path.clone()) {
                continue;
            }
            self.process_discovered_file(item, true).await;
        }
    }

    async fn scan_all_roots(&mut self, shutdown_rx: &watch::Receiver<bool>) {
        let roots_snapshot = self.roots.clone();
        let discovered = tokio::task::spawn_blocking(move || {
            let mut out = Vec::new();
            for root in &roots_snapshot {
                let base = if root.canonical_path.is_dir() {
                    &root.canonical_path
                } else if root.raw_path.is_dir() {
                    &root.raw_path
                } else {
                    continue;
                };
                let mut files = Vec::new();
                collect_transcript_files(root.source, base, &mut files);
                for f in files {
                    if let Ok(meta) = std::fs::metadata(&f) {
                        out.push(DiscoveredFile {
                            source: root.source,
                            canon_path: f,
                            len: meta.len(),
                            modified: meta.modified().ok(),
                        });
                    }
                }
            }
            out
        })
        .await
        .unwrap_or_default();

        for item in discovered {
            if *shutdown_rx.borrow() {
                return;
            }
            self.process_discovered_file(item, false).await;
        }
    }

    async fn process_discovered_file(&mut self, item: DiscoveredFile, from_fs_event: bool) {
        let DiscoveredFile {
            source,
            canon_path,
            len: current_len,
            modified: current_modified,
        } = item;

        // Fast O(1) skip for transcripts already identified as internal Graft distill runs
        // (re-inspect only if the file shrank/rotated).
        if let Some(&ignored_len) = self.ignored_internal_files.get(&canon_path) {
            if current_len >= ignored_len {
                if current_len > ignored_len {
                    self.ignored_internal_files.insert(canon_path, current_len);
                }
                return;
            }
            self.ignored_internal_files.remove(&canon_path);
        }

        // Fast skip for Antigravity background subagent / Swarm worker transcripts:
        // O(1) when unchanged, O(delta) when growing (un-ignoring cleanly if a real
        // `USER_EXPLICIT` turn ever arrives later or if the file truncates/rotates).
        if let Some(ignored) = self.ignored_subagent_files.get(&canon_path).copied() {
            if current_len == ignored.last_observed_file_len {
                return;
            }
            if current_len < ignored.last_observed_file_len
                || current_len < ignored.cursor.byte_offset
            {
                self.ignored_subagent_files.remove(&canon_path);
            } else {
                let check_path = canon_path.clone();
                let check_res = tokio::task::spawn_blocking(move || {
                    scan_antigravity_range_for_explicit_user(&check_path, ignored.cursor)
                })
                .await;
                match check_res {
                    Ok(Ok((false, new_cursor, observed_len))) => {
                        self.ignored_subagent_files.insert(
                            canon_path,
                            IgnoredSubagentState {
                                cursor: new_cursor,
                                last_observed_file_len: observed_len.max(current_len),
                            },
                        );
                        return;
                    }
                    Ok(Ok((true, _, _))) => {
                        self.ignored_subagent_files.remove(&canon_path);
                    }
                    Ok(Err(_)) | Err(_) => {
                        return;
                    }
                }
            }
        }

        // Protect against cold-start historical storms across BOTH initial and fallback scans:
        // Inspect pre-existing state READ-ONLY here; do not mutate `self.preexisting_files`
        // until SQLite persistence succeeds!
        let mut rotated_below_startup_len = false;
        let mut clear_stale_flag = false;
        let preexisting_len = if let Some(pre) = self.preexisting_files.get(&canon_path) {
            if current_len < pre.len {
                // File shrank below its startup length (rotated/truncated after startup).
                rotated_below_startup_len = true;
                0
            } else if pre.skipped_as_stale {
                if current_len == pre.len && current_modified == pre.modified {
                    return;
                }
                // File actually changed after startup -> resume tracking!
                clear_stale_flag = true;
                pre.len
            } else {
                pre.len
            }
        } else {
            0
        };

        let log_path_str = canon_path.to_string_lossy().to_string();

        // Defense-in-depth: if session is not in memory cache yet, check SQLite before assuming cursor 0.
        if !self.sessions.contains_key(&log_path_str) {
            if let Ok(Some(hydrated)) = self.load_single_session_from_db(&log_path_str).await {
                self.sessions.insert(log_path_str.clone(), hydrated);
            }
        }

        // Fast skip if file length has not changed since last observation.
        if let Some(existing) = self.sessions.get(&log_path_str) {
            if !from_fs_event && current_len == existing.last_observed_file_len {
                return;
            }
            if from_fs_event
                && current_len == existing.last_observed_file_len
                && current_len == existing.cursor.byte_offset
            {
                return;
            }
        }

        let prev_cursor = self
            .sessions
            .get(&log_path_str)
            .map(|s| s.cursor)
            .unwrap_or_default();

        let parse_path = canon_path.clone();
        let parse_res = tokio::task::spawn_blocking(move || {
            parse_transcript_incremental(source, &parse_path, prev_cursor)
        })
        .await;

        let delta = match parse_res {
            Ok(Ok(d)) => d,
            Ok(Err(err)) => {
                warn!(
                    path = %canon_path.display(),
                    error = %err,
                    "failed to parse transcript delta (non-fatal)"
                );
                return;
            }
            Err(err) => {
                warn!(
                    path = %canon_path.display(),
                    error = %err,
                    "parse task join error (non-fatal)"
                );
                return;
            }
        };

        // Infinite-loop immunity: completely ignore any transcript containing
        // `INTERNAL_DISTILL_SENTINEL` (never persist, never emit events, never re-distill).
        if delta.is_internal_distill {
            self.ignored_internal_files
                .insert(canon_path.clone(), delta.file_len);
            let had_session = self.sessions.remove(&log_path_str).is_some();
            self.preexisting_files.remove(&canon_path);
            if had_session {
                let store_for_cleanup = Arc::clone(&self.store);
                let path_for_cleanup = log_path_str.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    if let Ok(guard) = store_for_cleanup.lock() {
                        let _ = guard.set_session_active(&path_for_cleanup, false);
                    }
                })
                .await;
            }
            debug!(
                path = %canon_path.display(),
                "ignoring internal Graft distillation transcript"
            );
            return;
        }

        // Subagent / Swarm worker filtering: completely ignore Antigravity background
        // worker transcripts (0 DB session rows, 0 events, 0 distill calls; deactivate
        // any pre-existing DB row left over from an earlier version cleanly).
        if delta.is_subagent {
            self.ignored_subagent_files.insert(
                canon_path.clone(),
                IgnoredSubagentState {
                    cursor: IncrementalCursor {
                        byte_offset: delta.new_byte_offset,
                        line_cursor: delta.new_line_cursor,
                    },
                    last_observed_file_len: delta.file_len,
                },
            );
            let _ = self.sessions.remove(&log_path_str);
            let store_for_cleanup = Arc::clone(&self.store);
            let path_for_cleanup = log_path_str.clone();
            let _ = tokio::task::spawn_blocking(move || {
                if let Ok(guard) = store_for_cleanup.lock() {
                    if let Ok(Some(existing)) = guard.get_session_by_log_path(&path_for_cleanup) {
                        if existing.is_active {
                            let _ = guard.set_session_active(&path_for_cleanup, false);
                        }
                    }
                }
            })
            .await;
            debug!(
                path = %canon_path.display(),
                "ignoring Antigravity background subagent / Swarm worker transcript"
            );
            return;
        }

        let evict_preexisting = rotated_below_startup_len || delta.was_truncated;
        let is_new_session = !self.sessions.contains_key(&log_path_str);
        let has_source_override = self.config.default_context_limits.contains_key(&source);
        let default_limit = self
            .config
            .default_context_limits
            .get(&source)
            .copied()
            .unwrap_or_else(|| infer_context_limit(source, delta.model.as_deref()));

        // Work on a local candidate copy and commit into `self.sessions` ONLY after
        // SQLite persistence succeeds, preventing cursor/data loss on transient DB errors.
        let mut candidate = self
            .sessions
            .get(&log_path_str)
            .cloned()
            .unwrap_or_else(|| SessionRuntimeState {
                session_id: None,
                external_session_id: None,
                workspace_id: None,
                topic_id: None,
                cwd: None,
                cwd_provenance: None,
                model: None,
                cursor: IncrementalCursor::default(),
                last_observed_file_len: 0,
                last_input_tokens: 0,
                uncached_input_tokens: 0,
                cached_tokens: 0,
                last_output_tokens: 0,
                total_tokens: 0,
                context_limit: default_limit,
                context_limit_explicit: false,
                epoch: 0,
                last_event_at: None,
            });

        let prev_byte_offset = candidate.cursor.byte_offset;
        let prev_line_cursor = candidate.cursor.line_cursor;
        candidate.last_observed_file_len = delta.file_len;

        let cursor_changed = delta.was_truncated
            || delta.new_byte_offset != prev_byte_offset
            || delta.new_line_cursor != prev_line_cursor;
        if !cursor_changed && !is_new_session {
            // Only partial trailing bytes observed on an already-tracked file; record
            // observed file length so periodic scans do not repeatedly re-read it.
            if let Some(existing) = self.sessions.get_mut(&log_path_str) {
                existing.last_observed_file_len = delta.file_len;
            }
            return;
        }
        if is_new_session
            && delta.turns.is_empty()
            && delta.latest_telemetry.is_none()
            && !delta.was_truncated
        {
            return;
        }

        if delta.was_truncated {
            candidate.last_input_tokens = 0;
            candidate.uncached_input_tokens = 0;
            candidate.cached_tokens = 0;
            candidate.last_output_tokens = 0;
            candidate.total_tokens = 0;
        }

        candidate.cursor = IncrementalCursor {
            byte_offset: delta.new_byte_offset,
            line_cursor: delta.new_line_cursor,
        };

        if let Some(ext_id) = delta.external_session_id.clone() {
            candidate.external_session_id = Some(ext_id);
        }

        // Apply workspace (`cwd`) with strict provenance precedence:
        // `Mapped` > `Explicit` > `ToolCall` > `Prose` > `Fallback`.
        if let Some(mapped) = lookup_mapped_workspace(
            &self.config,
            &log_path_str,
            candidate.external_session_id.as_deref(),
        ) {
            candidate.cwd = Some(mapped.to_string_lossy().to_string());
            candidate.cwd_provenance = Some(CwdProvenance::Mapped);
        } else {
            if let Some(new_cwd) = delta.cwd.clone() {
                let new_prov = delta.cwd_provenance.unwrap_or(CwdProvenance::Explicit);
                let should_update_cwd = match candidate.cwd_provenance {
                    None => true,
                    Some(existing_prov) => {
                        new_prov > existing_prov
                            || (new_prov == CwdProvenance::Explicit
                                && existing_prov == CwdProvenance::Explicit)
                    }
                };
                if should_update_cwd {
                    candidate.cwd = Some(new_cwd);
                    candidate.cwd_provenance = Some(new_prov);
                }
            }
            if candidate.cwd.is_none() {
                if let Some(ref fb) = self.config.fallback_workspace_path {
                    candidate.cwd = Some(fb.to_string_lossy().to_string());
                    candidate.cwd_provenance = Some(CwdProvenance::Fallback);
                }
            }
        }

        let mut model_updated = false;
        if let Some(model) = delta.model.clone() {
            if !model.eq_ignore_ascii_case("<synthetic>")
                && candidate.model.as_deref() != Some(model.as_str())
            {
                candidate.model = Some(model);
                model_updated = true;
            }
        }
        if let Some(ts) = delta.last_event_at.clone() {
            candidate.last_event_at = Some(ts);
        }

        // Guard against zero-token error/synthetic records clobbering non-zero session
        // telemetry across incremental reads (when not truncated).
        if let Some(ref tel) = delta.latest_telemetry {
            let is_zero_sample = tel.input_tokens == 0 && tel.output_tokens == 0;
            let has_prior_nonzero =
                candidate.last_input_tokens > 0 || candidate.last_output_tokens > 0;
            if delta.was_truncated || !is_zero_sample || !has_prior_nonzero {
                candidate.last_input_tokens = tel.input_tokens;
                candidate.uncached_input_tokens = tel.uncached_input_tokens;
                candidate.cached_tokens = tel.cached_tokens;
                candidate.last_output_tokens = tel.output_tokens;
                candidate.total_tokens = tel.total_tokens;
                if let Some(ref m) = tel.model {
                    if !m.eq_ignore_ascii_case("<synthetic>")
                        && candidate.model.as_deref() != Some(m.as_str())
                    {
                        candidate.model = Some(m.clone());
                        model_updated = true;
                    }
                }
            }
        }

        // Update context limit: explicit `model_context_window` always wins; otherwise
        // recompute inferred limit whenever a real model name (e.g. `1m`/`128k`) arrives.
        if let Some(limit) = delta
            .latest_telemetry
            .as_ref()
            .and_then(|t| t.context_limit)
            .or(delta.context_limit_hint)
        {
            if limit > 0 {
                candidate.context_limit = limit;
                candidate.context_limit_explicit = true;
            }
        } else if !candidate.context_limit_explicit
            && (model_updated || candidate.context_limit == 0)
        {
            candidate.context_limit = if has_source_override {
                self.config.default_context_limits[&source]
            } else {
                infer_context_limit(source, candidate.model.as_deref())
            };
        }

        let context_limit = candidate.context_limit.max(1);
        let context_limit_explicit = candidate.context_limit_explicit;
        let usage_ratio = (candidate.last_input_tokens as f64) / (context_limit as f64);
        let status = compute_session_status(
            candidate.last_input_tokens,
            context_limit,
            self.config.bloat_threshold,
        );

        let cwd_for_db = candidate.cwd.clone();
        let cwd_prov_for_db = candidate.cwd_provenance;
        let ext_id_for_db = candidate.external_session_id.clone();
        let model_for_db = candidate.model.clone();
        let existing_ws_id = candidate.workspace_id.clone();
        let existing_topic_id = candidate.topic_id.clone();
        let auto_create_ws = self.config.auto_create_workspace;
        let default_topic_title = self.config.default_topic_title.clone();
        let log_path_for_db = log_path_str.clone();
        let input_tokens_val = candidate.last_input_tokens;
        let uncached_val = candidate.uncached_input_tokens;
        let cached_val = candidate.cached_tokens;
        let output_tokens_val = candidate.last_output_tokens;
        let total_tokens_val = candidate.total_tokens;
        let byte_offset_val = candidate.cursor.byte_offset;
        let line_cursor_val = candidate.cursor.line_cursor;
        let epoch_val = candidate.epoch;
        let last_event_for_db = candidate.last_event_at.clone();
        let store_for_db = Arc::clone(&self.store);

        let persist_res = tokio::task::spawn_blocking(move || {
            let guard = store_for_db
                .lock()
                .map_err(|e| WatcherError::Sync(format!("store mutex poisoned: {e}")))?;

            let (workspace_id, topic_id) = resolve_workspace_and_topic(
                &guard,
                cwd_for_db.as_deref(),
                existing_ws_id,
                existing_topic_id,
                auto_create_ws,
                &default_topic_title,
            )?;

            // Preserve any sawtooth fold `epoch` concurrently updated in SQLite by `graft-proxy`.
            let preserved_epoch = guard
                .get_session_by_log_path(&log_path_for_db)?
                .map(|existing| existing.epoch)
                .unwrap_or(epoch_val);

            let session = guard.upsert_session(UpsertSessionInput {
                workspace_id: workspace_id.clone(),
                topic_id: topic_id.clone(),
                tool: source.into(),
                external_session_id: ext_id_for_db,
                log_path: log_path_for_db,
                cwd: cwd_for_db,
                input_tokens: clamp_u64_to_i64(input_tokens_val),
                output_tokens: clamp_u64_to_i64(output_tokens_val),
                cached_tokens: clamp_u64_to_i64(cached_val),
                total_tokens: clamp_u64_to_i64(total_tokens_val),
                byte_offset: clamp_u64_to_i64(byte_offset_val),
                line_cursor: clamp_u64_to_i64(line_cursor_val),
                epoch: preserved_epoch,
                is_active: true,
                last_event_at: last_event_for_db,
            })?;

            save_session_meta(
                &guard,
                &session.id,
                &PersistedSessionMeta {
                    context_limit,
                    context_limit_explicit,
                    status,
                    usage_ratio,
                    model: model_for_db,
                    uncached_input_tokens: uncached_val,
                    cwd_provenance: cwd_prov_for_db,
                },
            )?;

            Ok::<(Session, Option<String>, Option<String>), WatcherError>((
                session,
                workspace_id,
                topic_id,
            ))
        })
        .await;

        let (persisted, resolved_ws_id, resolved_topic_id) = match persist_res {
            Ok(Ok(tuple)) => tuple,
            Ok(Err(err)) => {
                warn!(
                    path = %log_path_str,
                    error = %err,
                    "failed to persist session telemetry into GraftStore (will retry on next scan)"
                );
                return;
            }
            Err(err) => {
                warn!(
                    path = %log_path_str,
                    error = %err,
                    "session persist task join error (will retry on next scan)"
                );
                return;
            }
        };

        // Commit state into memory and update pre-existing tracking ONLY after persist succeeds!
        // Always use the freshly resolved `(resolved_ws_id, resolved_topic_id)` (NOT `COALESCE`-
        // stale `persisted.workspace_id` / `persisted.topic_id` from `upsert_session`).
        candidate.session_id = Some(persisted.id.clone());
        candidate.workspace_id = resolved_ws_id.clone();
        candidate.topic_id = resolved_topic_id.clone();
        candidate.epoch = persisted.epoch;
        let snapshot_model = candidate.model.clone();
        self.sessions.insert(log_path_str.clone(), candidate);

        if evict_preexisting {
            self.preexisting_files.remove(&canon_path);
        } else if clear_stale_flag {
            if let Some(pre) = self.preexisting_files.get_mut(&canon_path) {
                pre.skipped_as_stale = false;
            }
        }

        let snapshot = SessionSnapshot {
            session_id: persisted.id.clone(),
            external_session_id: persisted.external_session_id.clone(),
            workspace_id: resolved_ws_id.clone(),
            topic_id: resolved_topic_id.clone(),
            source,
            tool: persisted.tool,
            log_path: persisted.log_path.clone(),
            cwd: persisted.cwd.clone(),
            model: snapshot_model,
            cursor_offset: byte_offset_val,
            line_cursor: line_cursor_val,
            last_input_tokens: input_tokens_val,
            uncached_input_tokens: uncached_val,
            cached_tokens: cached_val,
            last_output_tokens: output_tokens_val,
            total_tokens: total_tokens_val,
            context_limit,
            usage_ratio,
            status,
            last_event_at: persisted.last_event_at.clone(),
        };

        let _ = self.events_tx.send(WatcherEvent::SessionUpdated(snapshot));

        if !delta.turns.is_empty() {
            let _ = self.events_tx.send(WatcherEvent::TurnDelta(TurnDeltaEvent {
                session_id: persisted.id.clone(),
                external_session_id: persisted.external_session_id.clone(),
                workspace_id: resolved_ws_id.clone(),
                topic_id: resolved_topic_id.clone(),
                source,
                log_path: persisted.log_path.clone(),
                turns: delta.turns.clone(),
            }));

            // Strictly filter out pre-existing startup bytes when `!distill_on_initial_scan`
            // regardless of whether read via initial scan, fallback scan, or `notify`.
            let distill_turns = if self.config.distill_on_initial_scan
                || delta.was_truncated
                || preexisting_len == 0
            {
                delta.turns
            } else {
                delta.turns_after_offset(preexisting_len)
            };

            if !distill_turns.is_empty() {
                if let (Some(ws_id), Some(topic_id), Some(distiller)) =
                    (resolved_ws_id, resolved_topic_id, self.distiller.as_ref())
                {
                    distiller.enqueue(DistillBatch {
                        session_key: log_path_str,
                        workspace_id: ws_id,
                        topic_id,
                        source,
                        log_path: canon_path,
                        external_session_id: persisted.external_session_id,
                        turns: distill_turns,
                    });
                }
            }
        }
    }

    async fn load_single_session_from_db(
        &self,
        log_path: &str,
    ) -> Result<Option<SessionRuntimeState>> {
        let store = Arc::clone(&self.store);
        let default_limits = self.config.default_context_limits.clone();
        let path_owned = log_path.to_string();

        tokio::task::spawn_blocking(move || {
            let guard = store
                .lock()
                .map_err(|e| WatcherError::Sync(format!("store mutex poisoned: {e}")))?;
            let Some(sess) = guard.get_session_by_log_path(&path_owned)? else {
                return Ok(None);
            };
            let meta = load_session_meta(&guard, &sess.id).ok().flatten();
            let (_, state) = build_runtime_state_from_db(sess, meta, &default_limits);
            Ok(Some(state))
        })
        .await
        .map_err(|e| WatcherError::Sync(format!("session db lookup join error: {e}")))?
    }
}

fn build_runtime_state_from_db(
    sess: Session,
    meta: Option<PersistedSessionMeta>,
    default_limits: &HashMap<AgentSource, u64>,
) -> (String, SessionRuntimeState) {
    let source = AgentSource::from_tool_kind(sess.tool).unwrap_or(AgentSource::Antigravity);
    let default_limit = default_limits
        .get(&source)
        .copied()
        .unwrap_or_else(|| {
            infer_context_limit(source, meta.as_ref().and_then(|m| m.model.as_deref()))
        });
    let byte_offset = u64::try_from(sess.byte_offset).unwrap_or(0);
    let line_cursor = u64::try_from(sess.line_cursor).unwrap_or(0);
    let log_path = sess.log_path;

    let default_cwd_prov = sess.cwd.as_ref().map(|_| match source {
        AgentSource::Antigravity => CwdProvenance::ToolCall,
        AgentSource::Codex | AgentSource::ClaudeCode => CwdProvenance::Explicit,
    });

    let state = SessionRuntimeState {
        session_id: Some(sess.id),
        external_session_id: sess.external_session_id,
        workspace_id: sess.workspace_id,
        topic_id: sess.topic_id,
        cwd: sess.cwd,
        cwd_provenance: meta
            .as_ref()
            .and_then(|m| m.cwd_provenance)
            .or(default_cwd_prov),
        model: meta.as_ref().and_then(|m| m.model.clone()),
        cursor: IncrementalCursor {
            byte_offset,
            line_cursor,
        },
        last_observed_file_len: byte_offset,
        last_input_tokens: u64::try_from(sess.input_tokens).unwrap_or(0),
        uncached_input_tokens: meta.as_ref().map(|m| m.uncached_input_tokens).unwrap_or(0),
        cached_tokens: u64::try_from(sess.cached_tokens).unwrap_or(0),
        last_output_tokens: u64::try_from(sess.output_tokens).unwrap_or(0),
        total_tokens: u64::try_from(sess.total_tokens).unwrap_or(0),
        context_limit: meta
            .as_ref()
            .map(|m| m.context_limit)
            .filter(|&v| v > 0)
            .unwrap_or(default_limit),
        context_limit_explicit: meta
            .as_ref()
            .map(|m| m.context_limit_explicit)
            .unwrap_or(false),
        epoch: sess.epoch,
        last_event_at: Some(sess.last_event_at),
    };
    (log_path, state)
}

fn collect_relevant_event_paths(event_res: notify::Result<Event>, out: &mut Vec<PathBuf>) {
    match event_res {
        Ok(event) => match event.kind {
            EventKind::Access(_)
            | EventKind::Remove(_)
            | EventKind::Modify(ModifyKind::Metadata(_)) => {}
            _ => {
                out.extend(event.paths);
            }
        },
        Err(err) => {
            warn!(error = %err, "notify filesystem event error (non-fatal)");
        }
    }
}

fn detect_source_for_path(
    roots: &[RootWatchState],
    canon: &Path,
    raw: &Path,
) -> Option<AgentSource> {
    for root in roots {
        if canon.starts_with(&root.canonical_path) || raw.starts_with(&root.raw_path) {
            return Some(root.source);
        }
    }
    None
}

fn lookup_mapped_workspace<'a>(
    config: &'a WatcherConfig,
    log_path: &str,
    external_session_id: Option<&str>,
) -> Option<&'a PathBuf> {
    if let Some(p) = config.session_workspace_map.get(log_path) {
        return Some(p);
    }
    if let Some(ext) = external_session_id {
        if let Some(p) = config.session_workspace_map.get(ext) {
            return Some(p);
        }
    }
    None
}

fn resolve_workspace_and_topic(
    store: &GraftStore,
    cwd: Option<&str>,
    existing_ws_id: Option<String>,
    existing_topic_id: Option<String>,
    auto_create_workspace: bool,
    default_topic_title: &str,
) -> Result<(Option<String>, Option<String>)> {
    if let Some(cwd_str) = cwd.map(str::trim).filter(|s| !s.is_empty()) {
        // Never bind or auto-create a workspace for disallowed container/system/internal roots
        // (`/`, `$HOME`, `/Users`, `/home`, `/etc`, `~/.graft`, etc.) across ANY agent source.
        if is_disallowed_workspace_path(cwd_str) {
            return Ok((None, None));
        }
        if let Some(ws) = store.find_workspace_for_path(cwd_str)? {
            let topic = store.ensure_active_topic(&ws.id, default_topic_title)?;
            return Ok((Some(ws.id), Some(topic.id)));
        }
        if auto_create_workspace {
            let ws = store.get_or_create_workspace(cwd_str, None)?;
            let topic = store.ensure_active_topic(&ws.id, default_topic_title)?;
            return Ok((Some(ws.id), Some(topic.id)));
        }
        // `cwd` explicitly points to an unregistered path with `auto_create_workspace == false`:
        // return `(None, None)` immediately so turns never leak into a stale `existing_ws_id`.
        return Ok((None, None));
    }

    if let Some(ref ws_id) = existing_ws_id {
        match store.get_workspace(ws_id) {
            Ok(_) => {
                // Workspace still exists; resolve ONLY a non-archived active topic
                // (never returning a deleted or archived topic ID).
                if let Some(topic) = store.get_active_topic(ws_id)? {
                    if topic.status != TopicStatus::Archived {
                        return Ok((Some(ws_id.clone()), Some(topic.id)));
                    }
                }
                if let Some(ref tid) = existing_topic_id {
                    if let Ok(topic) = store.get_topic(tid) {
                        if topic.workspace_id == *ws_id && topic.status != TopicStatus::Archived {
                            return Ok((Some(ws_id.clone()), Some(topic.id)));
                        }
                    }
                }
                let topic = store.ensure_active_topic(ws_id, default_topic_title)?;
                return Ok((Some(ws_id.clone()), Some(topic.id)));
            }
            Err(GraftError::NotFound { .. }) => {
                // Workspace was deleted; return `(None, None)` to avoid FK violations.
                return Ok((None, None));
            }
            Err(err) => return Err(err.into()),
        }
    }

    Ok((None, None))
}

/// Fast, source-aware transcript file discovery from a configured root directory.
///
/// - **Antigravity**: probes `<root>/<conv-id>/.system_generated/logs/transcript.jsonl`
///   directly without walking `scratch/` or artifact subtrees.
/// - **Codex**: walks `<root>/YYYY/MM/DD/rollout-*.jsonl` (depth <= 4).
/// - **Claude Code**: walks `<root>/<encoded-proj>/*.jsonl` (depth <= 2), explicitly
///   skipping `subagents/` sidechain directories.
fn collect_transcript_files(source: AgentSource, root: &Path, out: &mut Vec<PathBuf>) {
    match source {
        AgentSource::Antigravity => {
            let Ok(entries) = std::fs::read_dir(root) else {
                return;
            };
            for entry in entries.flatten() {
                let Ok(ft) = entry.file_type() else {
                    continue;
                };
                if ft.is_symlink() || !ft.is_dir() {
                    continue;
                }
                let candidate = entry
                    .path()
                    .join(".system_generated")
                    .join("logs")
                    .join("transcript.jsonl");
                if candidate.is_file() {
                    out.push(canonicalize_existing_or_lexical(&candidate));
                }
            }
        }
        AgentSource::Codex => {
            walk_bounded(source, root, 0, CODEX_MAX_SCAN_DEPTH, out);
        }
        AgentSource::ClaudeCode => {
            walk_bounded(source, root, 0, CLAUDE_MAX_SCAN_DEPTH, out);
        }
    }
}

/// Probe a newly created directory from a `notify` event without walking Antigravity
/// scratch trees or Claude `subagents/` directories.
fn collect_transcript_files_under_dir(source: AgentSource, dir: &Path, out: &mut Vec<PathBuf>) {
    match source {
        AgentSource::Antigravity => {
            // Event could target `<root>`, `<root>/<conv-id>`, `<conv-id>/.system_generated`,
            // or `<conv-id>/.system_generated/logs`.
            let direct_candidates = [
                dir.join("transcript.jsonl"),
                dir.join("logs").join("transcript.jsonl"),
                dir.join(".system_generated")
                    .join("logs")
                    .join("transcript.jsonl"),
            ];
            for candidate in direct_candidates {
                if candidate.is_file() && is_transcript_file(source, &candidate) {
                    out.push(canonicalize_existing_or_lexical(&candidate));
                }
            }
            // Also check one level down in case `dir` is the brain root itself.
            collect_transcript_files(source, dir, out);
        }
        AgentSource::Codex => walk_bounded(source, dir, 0, CODEX_MAX_SCAN_DEPTH, out),
        AgentSource::ClaudeCode => {
            if dir
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n == "subagents")
            {
                return;
            }
            walk_bounded(source, dir, 0, CLAUDE_MAX_SCAN_DEPTH, out);
        }
    }
}

fn walk_bounded(
    source: AgentSource,
    dir: &Path,
    depth: usize,
    max_depth: usize,
    out: &mut Vec<PathBuf>,
) {
    if depth > max_depth {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            if source == AgentSource::ClaudeCode
                && entry
                    .file_name()
                    .to_str()
                    .is_some_and(|n| n == "subagents" || n.starts_with('.'))
            {
                continue;
            }
            walk_bounded(source, &path, depth + 1, max_depth, out);
        } else if ft.is_file() && is_transcript_file(source, &path) {
            out.push(canonicalize_existing_or_lexical(&path));
        }
    }
}

fn canonicalize_existing_or_lexical(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| canonicalize_workspace_path(path))
}

fn clamp_u64_to_i64(v: u64) -> i64 {
    v.min(i64::MAX as u64) as i64
}
