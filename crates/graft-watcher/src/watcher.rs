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
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, SystemTime};

use graft_core::{
    canonicalize_workspace_path, BriefRoutingRef, GraftError, GraftStore, Session, ToolKind,
    TopicStatus, UpsertSessionInput, Workspace,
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
    is_disallowed_workspace_path, is_ephemeral_codex_cwd, is_transcript_file,
    parse_transcript_incremental, scan_antigravity_range_for_explicit_user, CwdProvenance,
    IncrementalCursor, SessionHealthStatus, TurnRecord, TurnRole, DEFAULT_BLOAT_THRESHOLD,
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
    #[serde(default)]
    pub topic_routed: bool,
    #[serde(default)]
    pub manual_workspace_pinned: bool,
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
    /// `true` ONLY for genuine post-startup live updates (bytes appended after startup
    /// or brand-new transcript files created after startup); `false` for initial startup
    /// scan / catch-up of pre-existing bytes.
    #[serde(default)]
    pub is_live_event: bool,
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

/// Load extended session metadata along with whether the persisted JSON explicitly
/// recorded the `"topic_routed"` field (distinguishing an explicit `false` from
/// legacy pre-Feature-7B rows that never wrote the field).
fn load_session_meta_with_routed_presence(
    store: &GraftStore,
    session_id: &str,
) -> Result<(Option<PersistedSessionMeta>, bool)> {
    let key = format!("{SESSION_META_KEY_PREFIX}{session_id}");
    let Some(val) = store.get_setting_json::<serde_json::Value>(&key)? else {
        return Ok((None, false));
    };
    let has_explicit_topic_routed = val
        .as_object()
        .is_some_and(|obj| obj.contains_key("topic_routed"));
    let meta = serde_json::from_value::<PersistedSessionMeta>(val).ok();
    Ok((meta, has_explicit_topic_routed))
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

/// Internal synchronization message used by [`SessionWatcher::rebind_session_binding`]
/// and [`DebouncedDistiller`] topic-routing callbacks to pin a session's in-memory
/// sticky `(workspace_id, topic_id)` immediately.
#[derive(Debug, Clone)]
pub(crate) struct SessionRebindCommand {
    pub log_path: PathBuf,
    pub workspace_id: String,
    pub topic_id: String,
    pub manual_override: bool,
    pub expected_workspace_id: Option<String>,
    pub expected_topic_id: Option<String>,
}

/// Handle to a running background [`SessionWatcher`].
pub struct SessionWatcher {
    events_tx: broadcast::Sender<WatcherEvent>,
    shutdown_tx: watch::Sender<bool>,
    distill_cfg_tx: mpsc::UnboundedSender<DistillerConfig>,
    rebind_tx: mpsc::UnboundedSender<SessionRebindCommand>,
    fallback_workspace_path: Arc<RwLock<Option<PathBuf>>>,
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
        let (rebind_tx, rebind_rx) = mpsc::unbounded_channel::<SessionRebindCommand>();
        let fallback_workspace_path = Arc::new(RwLock::new(config.fallback_workspace_path.clone()));

        let distiller = DebouncedDistiller::spawn_with_rebind_tx(
            config.distiller.clone(),
            Arc::clone(&store),
            events_tx.clone(),
            Some(rebind_tx.clone()),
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
        let fallback_for_task = Arc::clone(&fallback_workspace_path);
        let task = tokio::spawn(async move {
            let mut runtime = WatcherRuntime::new(
                store_for_task,
                config,
                fallback_for_task,
                root_states,
                preexisting_files,
                fs_watcher,
                events_for_task,
                distiller,
            );
            runtime
                .run(fs_rx, shutdown_rx, distill_cfg_rx, rebind_rx)
                .await;
            runtime.shutdown_distiller().await;
        });

        Ok(Self {
            events_tx,
            shutdown_tx,
            distill_cfg_tx,
            rebind_tx,
            fallback_workspace_path,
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

    /// Dynamically update the live fallback workspace path used when a session has no
    /// stronger workspace signal (`BriefHeader`, `Mapped`, `Explicit`, `ToolCall`, `Prose`).
    pub fn set_fallback_workspace_path(&self, path: Option<PathBuf>) {
        if let Ok(mut guard) = self.fallback_workspace_path.write() {
            *guard = path;
        }
    }

    /// Synchronize a session's in-memory sticky `(workspace_id, topic_id)` binding when
    /// manually rebound by the user or routed to another topic.
    pub fn rebind_session_binding(
        &self,
        log_path: &Path,
        workspace_id: String,
        topic_id: String,
    ) {
        let _ = self.rebind_tx.send(SessionRebindCommand {
            log_path: log_path.to_path_buf(),
            workspace_id,
            topic_id,
            manual_override: true,
            expected_workspace_id: None,
            expected_topic_id: None,
        });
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
    /// `true` once routed via `BriefHeader`, manual rebind, distiller `topic_route`,
    /// or hydrated from an existing session whose topic already has nodes.
    topic_routed: bool,
    /// Set by manual `rebind_session_binding` when the workspace changed so the next
    /// DB persistence pass syncs `cwd` to the target workspace's `root_path`.
    manual_workspace_sync: bool,
    /// `true` once the user explicitly rebound this session via `rebind_session_binding`,
    /// preventing static `session_workspace_map` entries from clobbering the manual binding.
    manual_workspace_pinned: bool,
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
    fallback_workspace_path: Arc<RwLock<Option<PathBuf>>>,
    roots: Vec<RootWatchState>,
    preexisting_files: HashMap<PathBuf, PreexistingFileInfo>,
    fs_watcher: RecommendedWatcher,
    events_tx: broadcast::Sender<WatcherEvent>,
    distiller: Option<DebouncedDistiller>,
    sessions: HashMap<String, SessionRuntimeState>,
    /// Rebind commands received before the target session was tracked in `self.sessions`.
    pending_rebinds: HashMap<String, SessionRebindCommand>,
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
    #[allow(clippy::too_many_arguments)]
    fn new(
        store: Arc<Mutex<GraftStore>>,
        config: WatcherConfig,
        fallback_workspace_path: Arc<RwLock<Option<PathBuf>>>,
        roots: Vec<RootWatchState>,
        preexisting_files: HashMap<PathBuf, PreexistingFileInfo>,
        fs_watcher: RecommendedWatcher,
        events_tx: broadcast::Sender<WatcherEvent>,
        distiller: DebouncedDistiller,
    ) -> Self {
        Self {
            store,
            config,
            fallback_workspace_path,
            roots,
            preexisting_files,
            fs_watcher,
            events_tx,
            distiller: Some(distiller),
            sessions: HashMap::new(),
            pending_rebinds: HashMap::new(),
            ignored_internal_files: HashMap::new(),
            ignored_subagent_files: HashMap::new(),
        }
    }

    async fn shutdown_distiller(&mut self) {
        if let Some(d) = self.distiller.take() {
            d.shutdown().await;
        }
    }

    async fn apply_rebind_command(&mut self, cmd: SessionRebindCommand) {
        let canon_key = canonicalize_existing_or_lexical(&cmd.log_path)
            .to_string_lossy()
            .to_string();
        let raw_key = cmd.log_path.to_string_lossy().to_string();

        // For manual rebinds (`manual_override == true`), persist immediately to SQLite
        // off the async runtime so `sessions.cwd` and `PersistedSessionMeta`
        // (`cwd_provenance = Mapped`, `manual_workspace_pinned = true`, `topic_routed = true`)
        // are durable across immediate restarts and visible to any queued/in-flight distiller batch.
        let persisted_ws_root = if cmd.manual_override {
            let store = Arc::clone(&self.store);
            let default_limits = self.config.default_context_limits.clone();
            let bloat_threshold = self.config.bloat_threshold;
            let raw_for_db = raw_key.clone();
            let canon_for_db = canon_key.clone();
            let ws_id = cmd.workspace_id.clone();
            let topic_id = cmd.topic_id.clone();
            match tokio::task::spawn_blocking(move || {
                persist_manual_rebind_to_db(
                    &store,
                    &raw_for_db,
                    &canon_for_db,
                    &ws_id,
                    &topic_id,
                    &default_limits,
                    bloat_threshold,
                )
            })
            .await
            {
                Ok(ManualRebindPersistResult::InvalidTarget) => {
                    // Do not mutate in-memory state or queue a pending rebind for an invalid/archived target.
                    return;
                }
                Ok(ManualRebindPersistResult::Persisted(root_path)) => Some(root_path),
                Ok(ManualRebindPersistResult::SessionNotInDb) | Err(_) => None,
            }
        } else {
            None
        };

        let target_key = if self.sessions.contains_key(&canon_key) {
            Some(canon_key.clone())
        } else if self.sessions.contains_key(&raw_key) {
            Some(raw_key.clone())
        } else {
            self.sessions
                .keys()
                .find(|k| {
                    canonicalize_existing_or_lexical(Path::new(k)).to_string_lossy()
                        == canon_key.as_str()
                })
                .cloned()
        };

        if let Some(key) = target_key {
            // Clear any obsolete pending rebind so a stale entry can never overwrite this update.
            self.pending_rebinds.remove(&canon_key);
            self.pending_rebinds.remove(&raw_key);
            self.pending_rebinds.remove(&key);
            if let Some(state) = self.sessions.get_mut(&key) {
                apply_rebind_to_state(state, cmd);
                if let Some(root_path) = persisted_ws_root {
                    state.cwd = Some(root_path);
                    state.manual_workspace_sync = false;
                }
            }
        } else if cmd.manual_override
            || !self
                .pending_rebinds
                .get(&canon_key)
                .is_some_and(|existing| existing.manual_override)
        {
            self.pending_rebinds.insert(canon_key, cmd);
        }
    }

    async fn drain_rebind_commands(
        &mut self,
        rebind_rx: &mut mpsc::UnboundedReceiver<SessionRebindCommand>,
    ) {
        while let Ok(cmd) = rebind_rx.try_recv() {
            self.apply_rebind_command(cmd).await;
        }
    }

    async fn run(
        &mut self,
        mut fs_rx: mpsc::UnboundedReceiver<notify::Result<Event>>,
        mut shutdown_rx: watch::Receiver<bool>,
        mut distill_cfg_rx: mpsc::UnboundedReceiver<DistillerConfig>,
        mut rebind_rx: mpsc::UnboundedReceiver<SessionRebindCommand>,
    ) {
        // Hydrate ALL known cursors from `GraftStore` so restarts resume at exact byte offsets.
        if let Err(err) = self.hydrate_existing_sessions().await {
            warn!(error = %err, "failed to hydrate prior session cursors from GraftStore");
        }
        self.drain_rebind_commands(&mut rebind_rx).await;

        if self.config.scan_on_start && !*shutdown_rx.borrow() {
            self.try_watch_newly_appeared_roots().await;
            self.scan_all_roots(&shutdown_rx, &mut rebind_rx).await;
        }

        let scan_interval = Duration::from_millis(self.config.fallback_scan_ms.max(100));
        let mut fallback_tick = tokio::time::interval(scan_interval);
        fallback_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        // Consume the immediate first tick.
        fallback_tick.tick().await;

        let mut cfg_channel_open = true;
        let mut rebind_channel_open = true;

        loop {
            tokio::select! {
                biased;

                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                }

                maybe_rebind = rebind_rx.recv(), if rebind_channel_open => {
                    match maybe_rebind {
                        Some(cmd) => {
                            self.apply_rebind_command(cmd).await;
                            self.drain_rebind_commands(&mut rebind_rx).await;
                        }
                        None => {
                            rebind_channel_open = false;
                        }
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
                        self.drain_rebind_commands(&mut rebind_rx).await;
                        self.handle_coalesced_fs_paths(raw_paths, &shutdown_rx, &mut rebind_rx)
                            .await;
                    }
                }

                _ = fallback_tick.tick() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                    self.drain_rebind_commands(&mut rebind_rx).await;
                    self.try_watch_newly_appeared_roots().await;
                    self.scan_all_roots(&shutdown_rx, &mut rebind_rx).await;
                }
            }
        }

        // Flush any queued manual rebinds before exiting so shutdown right after
        // `rebind_session_binding` never drops durability.
        self.drain_rebind_commands(&mut rebind_rx).await;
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
                    let (meta, has_explicit_topic_routed) =
                        load_session_meta_with_routed_presence(&guard, &row.id)
                            .unwrap_or((None, false));
                    let topic_has_nodes = row.topic_id.as_deref().is_some_and(|tid| {
                        guard
                            .list_nodes(tid)
                            .map(|nodes| !nodes.is_empty())
                            .unwrap_or(false)
                    });
                    pairs.push((row, meta, has_explicit_topic_routed, topic_has_nodes));
                }
                pairs
            };

            // Phase 2: unlocked filesystem check for legacy Antigravity subagent transcripts.
            let mut out = Vec::with_capacity(rows_with_meta.len());
            let mut subagents = Vec::new();
            let mut paths_to_deactivate = Vec::new();
            for (row, meta, has_explicit_topic_routed, topic_has_nodes) in rows_with_meta {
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
                out.push((row, meta, has_explicit_topic_routed, topic_has_nodes));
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
        for (sess, meta, has_explicit_topic_routed, topic_has_nodes) in loaded {
            let (log_path, mut state) = build_runtime_state_from_db(
                sess,
                meta,
                has_explicit_topic_routed,
                topic_has_nodes,
                &default_limits,
            );
            let canon_log_path = canonicalize_existing_or_lexical(Path::new(&log_path))
                .to_string_lossy()
                .to_string();
            if let Some(cmd) = self
                .pending_rebinds
                .remove(&log_path)
                .or_else(|| self.pending_rebinds.remove(&canon_log_path))
            {
                apply_rebind_to_state(&mut state, cmd);
            }
            self.sessions.insert(log_path, state);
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
        rebind_rx: &mut mpsc::UnboundedReceiver<SessionRebindCommand>,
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
            self.drain_rebind_commands(rebind_rx).await;
            self.process_discovered_file(item, true).await;
        }
    }

    async fn scan_all_roots(
        &mut self,
        shutdown_rx: &watch::Receiver<bool>,
        rebind_rx: &mut mpsc::UnboundedReceiver<SessionRebindCommand>,
    ) {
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
            self.drain_rebind_commands(rebind_rx).await;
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
            if let Ok(Some(mut hydrated)) = self.load_single_session_from_db(&log_path_str).await {
                if let Some(pending) = self.pending_rebinds.get(&log_path_str).cloned() {
                    if pending.manual_override {
                        let store = Arc::clone(&self.store);
                        let default_limits = self.config.default_context_limits.clone();
                        let bloat_threshold = self.config.bloat_threshold;
                        let raw_for_db = pending.log_path.to_string_lossy().to_string();
                        let canon_for_db = log_path_str.clone();
                        let ws_id = pending.workspace_id.clone();
                        let topic_id = pending.topic_id.clone();
                        match tokio::task::spawn_blocking(move || {
                            persist_manual_rebind_to_db(
                                &store,
                                &raw_for_db,
                                &canon_for_db,
                                &ws_id,
                                &topic_id,
                                &default_limits,
                                bloat_threshold,
                            )
                        })
                        .await
                        {
                            Ok(ManualRebindPersistResult::Persisted(root_path)) => {
                                self.pending_rebinds.remove(&log_path_str);
                                apply_rebind_to_state(&mut hydrated, pending);
                                hydrated.cwd = Some(root_path);
                                hydrated.manual_workspace_sync = false;
                            }
                            Ok(ManualRebindPersistResult::InvalidTarget) => {
                                // Pending target workspace/topic was deleted or archived.
                                self.pending_rebinds.remove(&log_path_str);
                            }
                            Ok(ManualRebindPersistResult::SessionNotInDb) | Err(_) => {
                                // Retain in `pending_rebinds` so the normal persist path retries it.
                            }
                        }
                    } else {
                        self.pending_rebinds.remove(&log_path_str);
                        apply_rebind_to_state(&mut hydrated, pending);
                    }
                }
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

        let is_preexisting = self.preexisting_files.contains_key(&canon_path);
        let evict_preexisting = rotated_below_startup_len || delta.was_truncated;
        let is_live_event = !is_preexisting
            || rotated_below_startup_len
            || delta.was_truncated
            || delta.new_byte_offset > preexisting_len;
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
                topic_routed: false,
                manual_workspace_sync: false,
                manual_workspace_pinned: false,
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

        // Peek (clone) any pending rebind onto `candidate` and remove it ONLY after
        // SQLite persistence succeeds, so early returns (`!cursor_changed`, header-only
        // initial writes, or transient DB errors) never permanently lose a pending rebind.
        let has_pending_rebind = if let Some(pending_rebind) =
            self.pending_rebinds.get(&log_path_str).cloned()
        {
            apply_rebind_to_state(&mut candidate, pending_rebind);
            true
        } else {
            false
        };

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

        let mapped_workspace = lookup_mapped_workspace(
            &self.config,
            &log_path_str,
            candidate.external_session_id.as_deref(),
        )
        .cloned();
        let live_fallback = self
            .fallback_workspace_path
            .read()
            .ok()
            .and_then(|g| g.clone());
        let user_turn_text: String = delta
            .turns
            .iter()
            .filter(|t| t.role == TurnRole::User)
            .map(|t| t.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");

        let prev_cwd = candidate.cwd.clone();
        let prev_cwd_prov = candidate.cwd_provenance;
        let delta_cwd = delta.cwd.clone();
        let delta_cwd_prov = delta.cwd_provenance;
        let delta_brief_routing = delta.brief_routing.clone();
        let ext_id_for_db = candidate.external_session_id.clone();
        let model_for_db = candidate.model.clone();
        let existing_ws_id = candidate.workspace_id.clone();
        let existing_topic_id = candidate.topic_id.clone();
        let existing_topic_routed = candidate.topic_routed;
        let manual_ws_sync = candidate.manual_workspace_sync;
        let manual_ws_pinned = candidate.manual_workspace_pinned;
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

            let existing_db_session = guard.get_session_by_log_path(&log_path_for_db)?;
            let preserved_epoch = existing_db_session
                .as_ref()
                .map(|existing| existing.epoch)
                .unwrap_or(epoch_val);

            let mut resolved = resolve_session_routing(
                &guard,
                SessionRoutingInput {
                    prev_cwd,
                    prev_cwd_prov,
                    prev_ws_id: existing_ws_id,
                    prev_topic_id: existing_topic_id,
                    prev_topic_routed: existing_topic_routed,
                    manual_ws_sync,
                    manual_ws_pinned,
                    brief_routing: delta_brief_routing,
                    mapped_workspace,
                    delta_cwd,
                    delta_cwd_prov,
                    user_turn_text: &user_turn_text,
                    live_fallback,
                    auto_create_workspace: auto_create_ws,
                    default_topic_title: &default_topic_title,
                    existing_db_session: existing_db_session.as_ref(),
                },
            )?;

            // Monotonically preserve `db_meta.topic_routed == true` when SQLite already
            // reflects a completed distiller routing on this same `(workspace_id, topic_id)`
            // so a concurrent Turn-2 persist before `rebind_rx` drains can never reset it.
            if let Some(ref db_sess) = existing_db_session {
                if db_sess.workspace_id == resolved.workspace_id
                    && db_sess.topic_id == resolved.topic_id
                {
                    if let Ok(Some(db_meta)) = load_session_meta(&guard, &db_sess.id) {
                        resolved.topic_routed |= db_meta.topic_routed;
                    }
                }
            }

            let session = guard.upsert_session(UpsertSessionInput {
                workspace_id: resolved.workspace_id.clone(),
                topic_id: resolved.topic_id.clone(),
                tool: source.into(),
                external_session_id: ext_id_for_db,
                log_path: log_path_for_db,
                cwd: resolved.cwd.clone(),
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
                    cwd_provenance: resolved.cwd_provenance,
                    topic_routed: resolved.topic_routed,
                    manual_workspace_pinned: resolved.manual_workspace_pinned,
                },
            )?;

            Ok::<(Session, SessionRoutingOutput), WatcherError>((session, resolved))
        })
        .await;

        let (persisted, resolved) = match persist_res {
            Ok(Ok(pair)) => pair,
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
        // Always use the freshly resolved `(workspace_id, topic_id)` (NOT `COALESCE`-stale
        // `persisted.workspace_id` / `persisted.topic_id` from `upsert_session`).
        let resolved_ws_id = resolved.workspace_id;
        let resolved_topic_id = resolved.topic_id;
        let resolved_topic_routed = resolved.topic_routed;
        candidate.session_id = Some(persisted.id.clone());
        candidate.workspace_id = resolved_ws_id.clone();
        candidate.topic_id = resolved_topic_id.clone();
        candidate.topic_routed = resolved_topic_routed;
        candidate.manual_workspace_sync = false;
        candidate.manual_workspace_pinned = resolved.manual_workspace_pinned;
        candidate.cwd = resolved.cwd;
        candidate.cwd_provenance = resolved.cwd_provenance;
        candidate.epoch = persisted.epoch;
        let snapshot_model = candidate.model.clone();
        self.sessions.insert(log_path_str.clone(), candidate);
        if has_pending_rebind {
            self.pending_rebinds.remove(&log_path_str);
        }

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
            is_live_event,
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
                        allow_topic_routing: !resolved_topic_routed,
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
            let (meta, has_explicit_topic_routed) =
                load_session_meta_with_routed_presence(&guard, &sess.id).unwrap_or((None, false));
            let topic_has_nodes = sess.topic_id.as_deref().is_some_and(|tid| {
                guard
                    .list_nodes(tid)
                    .map(|nodes| !nodes.is_empty())
                    .unwrap_or(false)
            });
            let (_, state) = build_runtime_state_from_db(
                sess,
                meta,
                has_explicit_topic_routed,
                topic_has_nodes,
                &default_limits,
            );
            Ok(Some(state))
        })
        .await
        .map_err(|e| WatcherError::Sync(format!("session db lookup join error: {e}")))?
    }
}

enum ManualRebindPersistResult {
    Persisted(String),
    SessionNotInDb,
    InvalidTarget,
}

fn persist_manual_rebind_to_db(
    store: &Arc<Mutex<GraftStore>>,
    raw_log_path: &str,
    canon_log_path: &str,
    workspace_id: &str,
    topic_id: &str,
    default_limits: &HashMap<AgentSource, u64>,
    bloat_threshold: f64,
) -> ManualRebindPersistResult {
    let Ok(guard) = store.lock() else {
        return ManualRebindPersistResult::SessionNotInDb;
    };
    let Ok(ws) = guard.get_workspace(workspace_id) else {
        return ManualRebindPersistResult::InvalidTarget;
    };
    let Ok(topic) = guard.get_topic(topic_id) else {
        return ManualRebindPersistResult::InvalidTarget;
    };
    if topic.workspace_id != ws.id || topic.status == TopicStatus::Archived {
        return ManualRebindPersistResult::InvalidTarget;
    }

    let Some(existing_sess) = guard
        .get_session_by_log_path(raw_log_path)
        .ok()
        .flatten()
        .or_else(|| {
            if canon_log_path != raw_log_path {
                guard.get_session_by_log_path(canon_log_path).ok().flatten()
            } else {
                None
            }
        })
    else {
        return ManualRebindPersistResult::SessionNotInDb;
    };

    if guard
        .rebind_session_topic(&existing_sess.log_path, &ws.id, &topic.id)
        .is_err()
    {
        return ManualRebindPersistResult::SessionNotInDb;
    }

    // Sync `sessions.cwd` to the target workspace's `root_path` so restarts never
    // re-resolve the session back into its old `cwd` workspace!
    let _ = guard.upsert_session(UpsertSessionInput {
        workspace_id: Some(ws.id.clone()),
        topic_id: Some(topic.id.clone()),
        tool: existing_sess.tool,
        external_session_id: existing_sess.external_session_id.clone(),
        log_path: existing_sess.log_path.clone(),
        cwd: Some(ws.root_path.clone()),
        input_tokens: existing_sess.input_tokens,
        output_tokens: existing_sess.output_tokens,
        cached_tokens: existing_sess.cached_tokens,
        total_tokens: existing_sess.total_tokens,
        byte_offset: existing_sess.byte_offset,
        line_cursor: existing_sess.line_cursor,
        epoch: existing_sess.epoch,
        is_active: existing_sess.is_active,
        last_event_at: Some(existing_sess.last_event_at.clone()),
    });

    let mut meta = load_session_meta(&guard, &existing_sess.id)
        .ok()
        .flatten()
        .unwrap_or_else(|| {
            let source =
                AgentSource::from_tool_kind(existing_sess.tool).unwrap_or(AgentSource::Antigravity);
            let input_tokens = u64::try_from(existing_sess.input_tokens).unwrap_or(0);
            let cached_tokens = u64::try_from(existing_sess.cached_tokens).unwrap_or(0);
            let context_limit = default_limits
                .get(&source)
                .copied()
                .unwrap_or_else(|| infer_context_limit(source, None))
                .max(1);
            let usage_ratio = (input_tokens as f64) / (context_limit as f64);
            let status = compute_session_status(input_tokens, context_limit, bloat_threshold);
            PersistedSessionMeta {
                context_limit,
                context_limit_explicit: false,
                status,
                usage_ratio,
                model: None,
                uncached_input_tokens: input_tokens.saturating_sub(cached_tokens),
                cwd_provenance: Some(CwdProvenance::Mapped),
                topic_routed: true,
                manual_workspace_pinned: true,
            }
        });
    meta.cwd_provenance = Some(CwdProvenance::Mapped);
    meta.topic_routed = true;
    meta.manual_workspace_pinned = true;
    let _ = save_session_meta(&guard, &existing_sess.id, &meta);

    ManualRebindPersistResult::Persisted(ws.root_path)
}

fn apply_rebind_to_state(state: &mut SessionRuntimeState, cmd: SessionRebindCommand) {
    if !cmd.manual_override {
        // Non-manual distiller callback: apply ONLY if the session has NOT already been
        // routed/rebound elsewhere while the distill batch was in flight.
        if state.topic_routed
            || cmd.expected_workspace_id.as_deref() != state.workspace_id.as_deref()
            || cmd.expected_topic_id.as_deref() != state.topic_id.as_deref()
        {
            return;
        }
        state.workspace_id = Some(cmd.workspace_id);
        state.topic_id = Some(cmd.topic_id);
        state.topic_routed = true;
        return;
    }

    let ws_changed = state.workspace_id.as_deref() != Some(cmd.workspace_id.as_str());
    state.workspace_id = Some(cmd.workspace_id);
    state.topic_id = Some(cmd.topic_id);
    state.topic_routed = true;
    state.manual_workspace_sync = true;
    if ws_changed || state.cwd_provenance.is_none_or(|p| p <= CwdProvenance::Mapped) {
        state.cwd_provenance = Some(CwdProvenance::Mapped);
        state.manual_workspace_pinned = true;
    }
}

fn build_runtime_state_from_db(
    sess: Session,
    meta: Option<PersistedSessionMeta>,
    has_explicit_topic_routed: bool,
    topic_has_nodes: bool,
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

    let default_cwd_prov = sess.cwd.as_deref().map(|cwd| match source {
        AgentSource::Antigravity => {
            if is_disallowed_workspace_path(cwd) {
                CwdProvenance::Fallback
            } else {
                CwdProvenance::ToolCall
            }
        }
        AgentSource::Codex => {
            if is_ephemeral_codex_cwd(cwd) {
                CwdProvenance::EphemeralCwd
            } else if is_disallowed_workspace_path(cwd) {
                CwdProvenance::Fallback
            } else {
                CwdProvenance::Explicit
            }
        }
        AgentSource::ClaudeCode => {
            if is_disallowed_workspace_path(cwd) {
                CwdProvenance::Fallback
            } else {
                CwdProvenance::Explicit
            }
        }
    });

    let cwd_provenance = meta
        .as_ref()
        .and_then(|m| m.cwd_provenance)
        .or(default_cwd_prov);
    // Honor explicit `"topic_routed"` when persisted in `PersistedSessionMeta` (so an
    // explicit `false` from a transiently failed Turn-1 distill or legacy brief on a
    // populated topic survives restarts); fall back to `topic_has_nodes` ONLY for
    // pre-Feature-7B rows lacking the `"topic_routed"` key.
    let topic_routed = if has_explicit_topic_routed {
        meta.as_ref().is_some_and(|m| m.topic_routed)
    } else {
        meta.as_ref().is_some_and(|m| m.topic_routed) || topic_has_nodes
    };

    let state = SessionRuntimeState {
        session_id: Some(sess.id),
        external_session_id: sess.external_session_id,
        workspace_id: sess.workspace_id,
        topic_id: sess.topic_id,
        topic_routed,
        manual_workspace_sync: false,
        manual_workspace_pinned: meta.as_ref().is_some_and(|m| m.manual_workspace_pinned),
        cwd: sess.cwd,
        cwd_provenance,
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

struct SessionRoutingInput<'a> {
    prev_cwd: Option<String>,
    prev_cwd_prov: Option<CwdProvenance>,
    prev_ws_id: Option<String>,
    prev_topic_id: Option<String>,
    prev_topic_routed: bool,
    manual_ws_sync: bool,
    manual_ws_pinned: bool,
    brief_routing: Option<BriefRoutingRef>,
    mapped_workspace: Option<PathBuf>,
    delta_cwd: Option<String>,
    delta_cwd_prov: Option<CwdProvenance>,
    user_turn_text: &'a str,
    live_fallback: Option<PathBuf>,
    auto_create_workspace: bool,
    default_topic_title: &'a str,
    existing_db_session: Option<&'a Session>,
}

struct SessionRoutingOutput {
    workspace_id: Option<String>,
    topic_id: Option<String>,
    cwd: Option<String>,
    cwd_provenance: Option<CwdProvenance>,
    topic_routed: bool,
    manual_workspace_pinned: bool,
}

/// Resolve workspace & sticky topic binding with strict provenance ranking:
/// `BriefHeader > Mapped > Explicit > ToolCall > Prose > EphemeralCwd > Fallback`.
fn resolve_session_routing(
    store: &GraftStore,
    input: SessionRoutingInput<'_>,
) -> Result<SessionRoutingOutput> {
    let mut prev_ws_id = input.prev_ws_id;
    let mut prev_topic_id = input.prev_topic_id;
    let mut cwd = input.prev_cwd;
    let mut cwd_prov = input.prev_cwd_prov;
    let mut topic_routed = input.prev_topic_routed;
    let mut manual_ws_sync = input.manual_ws_sync;
    let mut manual_ws_pinned = input.manual_ws_pinned;

    // Synchronize `cwd` after a manual `rebind_session_binding`. If a pending manual
    // target workspace was deleted before this turn ran, reset stale `Mapped` / manual
    // state so this turn's workspace signals (`delta_cwd`, `Prose`, fallback) resolve cleanly.
    if manual_ws_sync {
        if let Some(ref ws_id) = prev_ws_id {
            match store.get_workspace(ws_id) {
                Ok(ws) => {
                    cwd = Some(ws.root_path);
                }
                Err(GraftError::NotFound { .. }) => {
                    prev_ws_id = None;
                    prev_topic_id = None;
                    topic_routed = false;
                    manual_ws_pinned = false;
                    manual_ws_sync = false;
                    if cwd.is_none() || cwd_prov == Some(CwdProvenance::Mapped) {
                        cwd_prov = None;
                    }
                }
                Err(err) => return Err(err.into()),
            }
        }
    }

    // 1. Highest priority: Graft Brief routing header (`BriefHeader`).
    let brief_bound = match input.brief_routing.as_ref() {
        Some(brief_ref) => resolve_brief_routing(store, brief_ref)?,
        None => None,
    };

    if let Some((b_ws_id, b_topic_opt, b_root)) = brief_bound {
        cwd = Some(b_root);
        cwd_prov = Some(CwdProvenance::BriefHeader);
        manual_ws_pinned = false;
        let (topic_id, routed) = if let Some(explicit_tid) = b_topic_opt {
            (Some(explicit_tid), true)
        } else {
            let (tid, adopted_or_kept_routed) = resolve_sticky_topic(
                store,
                &b_ws_id,
                prev_ws_id.as_deref(),
                prev_topic_id.as_deref(),
                topic_routed,
                manual_ws_sync,
                input.existing_db_session,
                input.default_topic_title,
            )?;
            (Some(tid), adopted_or_kept_routed)
        };
        return Ok(SessionRoutingOutput {
            workspace_id: Some(b_ws_id),
            topic_id,
            cwd,
            cwd_provenance: cwd_prov,
            topic_routed: routed,
            manual_workspace_pinned: manual_ws_pinned,
        });
    }

    // 1b. Adopt concurrent out-of-band cross-workspace DB rebinds (`rebind_session_topic`)
    //     that landed in SQLite while this turn was in flight before `rebind_rx` drained.
    if !manual_ws_sync {
        if let Some(db_sess) = input.existing_db_session {
            if let (Some(db_ws_id), Some(db_tid)) = (
                db_sess.workspace_id.as_deref(),
                db_sess.topic_id.as_deref(),
            ) {
                let is_cross_ws_db_rebind = match prev_ws_id.as_deref() {
                    Some(prev_ws) => prev_ws != db_ws_id,
                    None => cwd_prov.is_none_or(|p| {
                        matches!(p, CwdProvenance::Fallback | CwdProvenance::EphemeralCwd)
                    }),
                };
                if is_cross_ws_db_rebind {
                    if let (Ok(db_ws), Ok(db_topic)) =
                        (store.get_workspace(db_ws_id), store.get_topic(db_tid))
                    {
                        if db_topic.workspace_id == db_ws.id
                            && db_topic.status != TopicStatus::Archived
                        {
                            return Ok(SessionRoutingOutput {
                                workspace_id: Some(db_ws.id),
                                topic_id: Some(db_topic.id),
                                cwd: Some(db_ws.root_path),
                                cwd_provenance: Some(CwdProvenance::Mapped),
                                topic_routed: true,
                                manual_workspace_pinned: true,
                            });
                        }
                    }
                }
            }
        }
    }

    // 2. Explicit `session_workspace_map` binding (`Mapped`), never overriding `BriefHeader`
    //    or an explicit manual `rebind_session_binding`.
    if let Some(mapped) = input.mapped_workspace {
        if !manual_ws_pinned && cwd_prov.is_none_or(|p| p <= CwdProvenance::Mapped) {
            cwd = Some(mapped.to_string_lossy().to_string());
            cwd_prov = Some(CwdProvenance::Mapped);
        }
    } else if let Some(new_cwd) = input.delta_cwd {
        // 3. Parsed transcript `cwd` (`Explicit`, `ToolCall`, `Prose`, `EphemeralCwd`).
        let new_prov = input.delta_cwd_prov.unwrap_or(CwdProvenance::Explicit);
        let should_update = match cwd_prov {
            None => true,
            Some(existing_prov) => {
                new_prov > existing_prov
                    || (new_prov == CwdProvenance::Explicit
                        && existing_prov == CwdProvenance::Explicit)
            }
        };
        if should_update {
            cwd = Some(new_cwd);
            cwd_prov = Some(new_prov);
        }
    }

    // 4. Turn-1 registered workspace name match (`Prose`) when no `BriefHeader` / `Mapped` /
    //    `Explicit` / `ToolCall` / `Prose` signal has been established yet.
    if !input.user_turn_text.trim().is_empty()
        && cwd_prov.is_none_or(|p| p < CwdProvenance::Prose)
    {
        let workspaces = store.list_workspaces()?;
        if let Some(matched_ws) =
            match_registered_workspace_in_text(&workspaces, input.user_turn_text)
        {
            cwd = Some(matched_ws.root_path.clone());
            cwd_prov = Some(CwdProvenance::Prose);
        }
    }

    let sanitized_fallback = input
        .live_fallback
        .map(|p| p.to_string_lossy().to_string())
        .filter(|s| {
            let trimmed = s.trim();
            !trimmed.is_empty()
                && !is_disallowed_workspace_path(trimmed)
                && !is_ephemeral_codex_cwd(trimmed)
        });

    // 5. Ephemeral Codex Desktop scratch directories (`EphemeralCwd`) NEVER auto-create a
    //    workspace; fall back to an existing bound workspace or live `fallback_workspace_path`,
    //    or wait until a real repo / Brief / workspace name mention appears.
    let is_ephemeral = cwd_prov == Some(CwdProvenance::EphemeralCwd)
        || cwd.as_deref().is_some_and(is_ephemeral_codex_cwd);

    if !is_ephemeral && cwd.is_none() {
        if let Some(ref fb) = sanitized_fallback {
            cwd = Some(fb.clone());
            cwd_prov = Some(CwdProvenance::Fallback);
        }
    }

    let resolution_cwd = if is_ephemeral {
        None
    } else {
        cwd.as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
    };

    if let Some(cwd_str) = resolution_cwd {
        if is_disallowed_workspace_path(&cwd_str) || is_ephemeral_codex_cwd(&cwd_str) {
            return Ok(SessionRoutingOutput {
                workspace_id: None,
                topic_id: None,
                cwd,
                cwd_provenance: cwd_prov,
                topic_routed: false,
                manual_workspace_pinned: manual_ws_pinned,
            });
        }

        let maybe_ws = if let Some(ws) = store.find_workspace_for_path(&cwd_str)? {
            Some(ws)
        } else if input.auto_create_workspace {
            Some(store.get_or_create_workspace(&cwd_str, None)?)
        } else {
            // `cwd` explicitly points to an unregistered path with `auto_create_workspace == false`:
            // return `(None, None)` immediately so turns never leak into a stale `prev_ws_id`.
            None
        };

        if let Some(ws) = maybe_ws {
            let (tid, routed) = resolve_sticky_topic(
                store,
                &ws.id,
                prev_ws_id.as_deref(),
                prev_topic_id.as_deref(),
                topic_routed,
                manual_ws_sync,
                input.existing_db_session,
                input.default_topic_title,
            )?;
            return Ok(SessionRoutingOutput {
                workspace_id: Some(ws.id),
                topic_id: Some(tid),
                cwd,
                cwd_provenance: cwd_prov,
                topic_routed: routed,
                manual_workspace_pinned: manual_ws_pinned,
            });
        }

        return Ok(SessionRoutingOutput {
            workspace_id: None,
            topic_id: None,
            cwd,
            cwd_provenance: cwd_prov,
            topic_routed: false,
            manual_workspace_pinned: manual_ws_pinned,
        });
    }

    // No non-ephemeral `cwd`: keep an already-bound existing workspace if it still exists,
    // otherwise try the live `fallback_workspace_path` (e.g. for `EphemeralCwd` sessions).
    if let Some(ref ws_id) = prev_ws_id {
        match store.get_workspace(ws_id) {
            Ok(_) => {
                let (tid, routed) = resolve_sticky_topic(
                    store,
                    ws_id,
                    prev_ws_id.as_deref(),
                    prev_topic_id.as_deref(),
                    topic_routed,
                    manual_ws_sync,
                    input.existing_db_session,
                    input.default_topic_title,
                )?;
                return Ok(SessionRoutingOutput {
                    workspace_id: Some(ws_id.clone()),
                    topic_id: Some(tid),
                    cwd,
                    cwd_provenance: cwd_prov,
                    topic_routed: routed,
                    manual_workspace_pinned: manual_ws_pinned,
                });
            }
            Err(GraftError::NotFound { .. }) => {
                topic_routed = false;
                manual_ws_pinned = false;
                if cwd.is_none() {
                    cwd_prov = None;
                }
            }
            Err(err) => return Err(err.into()),
        }
    }

    if let Some(fb_str) = sanitized_fallback {
        let maybe_ws = if let Some(ws) = store.find_workspace_for_path(&fb_str)? {
            Some(ws)
        } else if input.auto_create_workspace {
            Some(store.get_or_create_workspace(&fb_str, None)?)
        } else {
            None
        };
        if let Some(ws) = maybe_ws {
            let (tid, routed) = resolve_sticky_topic(
                store,
                &ws.id,
                prev_ws_id.as_deref(),
                prev_topic_id.as_deref(),
                topic_routed,
                manual_ws_sync,
                input.existing_db_session,
                input.default_topic_title,
            )?;
            return Ok(SessionRoutingOutput {
                workspace_id: Some(ws.id),
                topic_id: Some(tid),
                cwd,
                cwd_provenance: cwd_prov,
                topic_routed: routed,
                manual_workspace_pinned: manual_ws_pinned,
            });
        }
    }

    Ok(SessionRoutingOutput {
        workspace_id: None,
        topic_id: None,
        cwd,
        cwd_provenance: cwd_prov,
        topic_routed: false,
        manual_workspace_pinned: manual_ws_pinned,
    })
}

/// Resolve a sticky Topic inside `ws_id` without silently overwriting an existing valid
/// session-topic binding when another window switches `workspace.active_topic_id`.
///
/// Also adopts any concurrent SQLite `rebind_session_topic` update (e.g. from the async
/// distiller or manual UI rebind) atomically under the store lock so an in-flight turn can
/// never clobber a newer binding.
#[allow(clippy::too_many_arguments)]
fn resolve_sticky_topic(
    store: &GraftStore,
    ws_id: &str,
    prev_ws_id: Option<&str>,
    prev_topic_id: Option<&str>,
    prev_topic_routed: bool,
    manual_ws_sync: bool,
    existing_db_session: Option<&Session>,
    default_topic_title: &str,
) -> Result<(String, bool)> {
    let same_workspace = prev_ws_id == Some(ws_id);

    // 1. Adopt a concurrent DB-level rebind (`rebind_session_topic`) for this workspace if
    //    SQLite already points at a newer valid non-archived topic than our in-memory snapshot.
    //    Skip when `manual_ws_sync == true`, because our in-memory binding IS the newer
    //    pending manual rebind that has not yet been written to SQLite.
    if !manual_ws_sync {
        if let Some(db_sess) = existing_db_session {
            if db_sess.workspace_id.as_deref() == Some(ws_id) {
                if let Some(db_tid) = db_sess.topic_id.as_deref() {
                    if !same_workspace || prev_topic_id != Some(db_tid) {
                        if let Ok(topic) = store.get_topic(db_tid) {
                            if topic.workspace_id == ws_id && topic.status != TopicStatus::Archived
                            {
                                return Ok((topic.id, true));
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Sticky binding: if already bound to a valid non-archived topic in `ws_id`, KEEP it!
    if same_workspace {
        if let Some(tid) = prev_topic_id {
            if let Ok(topic) = store.get_topic(tid) {
                if topic.workspace_id == ws_id && topic.status != TopicStatus::Archived {
                    return Ok((topic.id, prev_topic_routed));
                }
            }
        }
    }

    // 3. New workspace, workspace changed, or prior bound topic was archived/deleted:
    //    resolve a fresh active topic (and allow distiller routing on it).
    let topic = store.ensure_active_topic(ws_id, default_topic_title)?;
    Ok((topic.id, false))
}

/// Resolve a `BriefRoutingRef` against existing workspaces/topics in `GraftStore`.
/// Returns `Some((workspace_id, optional_verified_topic_id, workspace_root_path))`.
fn resolve_brief_routing(
    store: &GraftStore,
    brief_ref: &BriefRoutingRef,
) -> Result<Option<(String, Option<String>, String)>> {
    if let (Some(ws_id), Some(topic_id)) = (
        brief_ref.workspace_id.as_deref().map(str::trim),
        brief_ref.topic_id.as_deref().map(str::trim),
    ) {
        if !ws_id.is_empty() && !topic_id.is_empty() {
            match store.get_workspace(ws_id) {
                Ok(ws) => {
                    let verified_topic = match store.get_topic(topic_id) {
                        Ok(topic)
                            if topic.workspace_id == ws.id
                                && topic.status != TopicStatus::Archived =>
                        {
                            Some(topic.id)
                        }
                        Ok(_) | Err(GraftError::NotFound { .. }) => None,
                        Err(err) => return Err(err.into()),
                    };
                    return Ok(Some((ws.id, verified_topic, ws.root_path)));
                }
                Err(GraftError::NotFound { .. }) => {}
                Err(err) => return Err(err.into()),
            }
        }
    }

    // Legacy brief fallback: match `workspace_name` against registered workspaces
    // (unique case-insensitive exact `ws.name` first; fail closed on ambiguity without
    // falling through to `file_name`; only when `ws.name` has 0 matches, check unique
    // final path component).
    if let Some(raw_name) = brief_ref
        .workspace_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let workspaces = store.list_workspaces()?;
        let name_matches: Vec<&Workspace> = workspaces
            .iter()
            .filter(|w| w.name.trim().eq_ignore_ascii_case(raw_name))
            .collect();
        if name_matches.len() == 1 {
            let ws = name_matches[0];
            return Ok(Some((ws.id.clone(), None, ws.root_path.clone())));
        }
        if name_matches.len() > 1 {
            return Ok(None);
        }

        let seg_matches: Vec<&Workspace> = workspaces
            .iter()
            .filter(|w| {
                Path::new(&w.root_path)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|seg| seg.eq_ignore_ascii_case(raw_name))
            })
            .collect();
        if seg_matches.len() == 1 {
            let ws = seg_matches[0];
            return Ok(Some((ws.id.clone(), None, ws.root_path.clone())));
        }
    }

    Ok(None)
}

const GENERIC_WORKSPACE_NAMES: &[&str] = &[
    "code",
    "src",
    "app",
    "test",
    "tests",
    "docs",
    "doc",
    "styles",
    "rules",
    "main",
    "web",
    "api",
    "cli",
    "tmp",
    "temp",
    "workspace",
    "project",
    "repo",
    "home",
    "dev",
    "bin",
    "lib",
    "dist",
    "build",
];

fn is_generic_workspace_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    GENERIC_WORKSPACE_NAMES.contains(&lower.as_str())
}

/// Match user turn prose against registered workspaces (`ws.name` or final path segment,
/// length >= 3, case-insensitive boundary match, ignoring generic ambiguous names unless the
/// full `root_path` appears). Returns `Some(ws)` ONLY when uniquely matched to 1 workspace.
fn match_registered_workspace_in_text<'a>(
    workspaces: &'a [Workspace],
    text: &str,
) -> Option<&'a Workspace> {
    if workspaces.is_empty() || text.trim().is_empty() {
        return None;
    }

    // 1. Check full-path mentions first (works even for generic directory names like `app`).
    let full_path_matches: Vec<&Workspace> = workspaces
        .iter()
        .filter(|ws| contains_workspace_full_path(text, &ws.root_path))
        .collect();
    if !full_path_matches.is_empty() {
        // Keep only the deepest matching workspaces (filtering out ancestors of a deeper match).
        let deepest: Vec<&Workspace> = full_path_matches
            .iter()
            .copied()
            .filter(|ws| {
                let p = Path::new(&ws.root_path);
                !full_path_matches.iter().any(|other| {
                    other.id != ws.id && Path::new(&other.root_path).starts_with(p)
                })
            })
            .collect();
        if deepest.len() == 1 {
            return Some(deepest[0]);
        }
        return None;
    }

    // 2. Scan for unique registered workspace name or final path segment mentions.
    let text_lower = text.to_lowercase();
    let mut matched: Vec<&Workspace> = Vec::new();
    for ws in workspaces {
        let mut candidates: Vec<&str> = Vec::with_capacity(2);
        let ws_name = ws.name.trim();
        if !ws_name.is_empty() {
            candidates.push(ws_name);
        }
        if let Some(seg) = Path::new(&ws.root_path)
            .file_name()
            .and_then(|s| s.to_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if !candidates.iter().any(|c| c.eq_ignore_ascii_case(seg)) {
                candidates.push(seg);
            }
        }

        let is_match = candidates.into_iter().any(|cand| {
            cand.chars().count() >= 3
                && !is_generic_workspace_name(cand)
                && contains_case_insensitive_boundary_match(&text_lower, &cand.to_lowercase())
        });

        if is_match {
            matched.push(ws);
        }
    }

    if matched.len() == 1 {
        Some(matched[0])
    } else {
        None
    }
}

fn contains_workspace_full_path(text: &str, root_path: &str) -> bool {
    let needle = root_path.trim().trim_end_matches('/');
    if needle.len() < 2 || !needle.starts_with('/') {
        return false;
    }
    let mut search_start = 0usize;
    while let Some(rel) = text[search_start..].find(needle) {
        let start = search_start + rel;
        let end = start + needle.len();
        let left_ok = match text[..start].chars().next_back() {
            None => true,
            Some(ch) => !ch.is_ascii_alphanumeric() && !matches!(ch, '/' | '_' | '-' | '.'),
        };
        let right_ok = match text[end..].chars().next() {
            None => true,
            Some('/') => true,
            Some(ch) => !ch.is_ascii_alphanumeric() && !matches!(ch, '_' | '-' | '.'),
        };
        if left_ok && right_ok {
            return true;
        }
        search_start = start + 1;
        while search_start < text.len() && !text.is_char_boundary(search_start) {
            search_start += 1;
        }
    }
    false
}

fn contains_case_insensitive_boundary_match(haystack_lower: &str, needle_lower: &str) -> bool {
    if needle_lower.is_empty() {
        return false;
    }
    let first_is_ascii_word = needle_lower
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphanumeric());
    let last_is_ascii_word = needle_lower
        .chars()
        .next_back()
        .is_some_and(|c| c.is_ascii_alphanumeric());

    let mut search_start = 0usize;
    while let Some(rel) = haystack_lower[search_start..].find(needle_lower) {
        let start = search_start + rel;
        let end = start + needle_lower.len();
        let left_ok = if first_is_ascii_word {
            match haystack_lower[..start].chars().next_back() {
                None => true,
                Some(ch) => !ch.is_ascii_alphanumeric() && ch != '_' && ch != '-',
            }
        } else {
            true
        };
        let right_ok = if last_is_ascii_word {
            match haystack_lower[end..].chars().next() {
                None => true,
                Some(ch) => !ch.is_ascii_alphanumeric() && ch != '_' && ch != '-',
            }
        } else {
            true
        };
        if left_ok && right_ok {
            return true;
        }
        search_start = start + 1;
        while search_start < haystack_lower.len() && !haystack_lower.is_char_boundary(search_start) {
            search_start += 1;
        }
    }
    false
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
