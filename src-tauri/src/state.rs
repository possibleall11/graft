//! Application state, persisted `AppSettings` (with redacted secret `Debug` & IPC),
//! and live background orchestration for `SessionWatcher` and `ProxyServer`.
//!
//! Lock ordering invariant (strictly observed across all methods to prevent deadlocks):
//! 1. `settings_update_lock` (`tokio::sync::Mutex`)
//! 2. `proxy_handle` (`tokio::sync::Mutex`)
//! 3. `watcher` (`tokio::sync::Mutex`)
//! 4. Short non-blocking `std::sync::RwLock`s (`settings`, `active_workspace_id`, `last_workspace_sync_at`)
//! 5. `store` (`std::sync::Mutex<GraftStore>`) — NEVER held across `.await`; always accessed
//!    via `with_store_blocking` (`tokio::task::spawn_blocking`) from async/UI paths.

use std::fmt;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use chrono::{DateTime, Utc};
use graft_core::config_bridge::{detect_default_codex_upstream, CodexUpstreamInfo};
use graft_core::{
    GraftStore, Node, Session, Topic, TopicGraph, TopicStatus, Workspace,
    DEFAULT_BRIEF_TOKEN_BUDGET,
};
use graft_proxy::{
    build_upstream_url, is_self_loop_url, GraftStoreBriefProvider, ProxyEvent, ProxyHandle,
    ProxyServer, ProxyServerConfig, ProxyTelemetry, ProxyTelemetryState, SawtoothConfig,
    DEFAULT_ANTHROPIC_UPSTREAM_BASE_URL, DEFAULT_OPENAI_UPSTREAM_BASE_URL, MAX_REQUEST_BODY_BYTES,
};
use graft_watcher::{
    compute_session_status, default_watch_roots, infer_context_limit, load_session_meta,
    AgentSource, DistillerConfig, SessionHealthStatus, SessionSnapshot, SessionWatcher,
    WatcherConfig, WatcherEvent, DEFAULT_BLOAT_THRESHOLD,
};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager};
use tokio::net::TcpListener;
use tokio::sync::{broadcast, Mutex as AsyncMutex};
use tokio::task::JoinHandle;
use tracing::{info, warn};

use crate::handoff::{is_accessibility_trusted, validate_allowlisted_app_name};

/// Tauri event emitted when `SessionWatcher` detects updated token usage or a new session.
pub const EVENT_SESSION_UPDATED: &str = "graft://session-updated";

/// Tauri event emitted when `SessionWatcher` captures incremental turn deltas.
pub const EVENT_TURN_DELTA: &str = "graft://turn-delta";

/// Tauri event emitted when async distillation updates the reasoning graph.
pub const EVENT_DISTILL_COMPLETED: &str = "graft://distill-completed";

/// Tauri event emitted on non-fatal distillation errors.
pub const EVENT_DISTILL_ERROR: &str = "graft://distill-error";

/// Tauri event emitted whenever workspaces, topics, nodes, edges, or red-lines change.
pub const EVENT_GRAPH_UPDATED: &str = "graft://graph-updated";

/// Tauri event emitted on real-time `graft-proxy` lifecycle and sawtooth request updates.
pub const EVENT_PROXY_TELEMETRY: &str = "graft://proxy-telemetry";

/// Tauri event emitted after a lossless handoff runs (from Pill, Sidebar, or Tray).
pub const EVENT_HANDOFF_RESULT: &str = "graft://handoff-result";

/// Tauri event emitted whenever `AppSettings` is saved (always redacted).
pub const EVENT_SETTINGS_UPDATED: &str = "graft://settings-updated";

/// Default local loopback port for `graft-proxy`.
pub const DEFAULT_PROXY_PORT: u16 = 7788;

/// Redacted sentinel returned over IPC & events instead of raw `distiller.api_key`.
pub const REDACTED_SECRET_SENTINEL: &str = "[REDACTED]";

const KV_SETTINGS_KEY: &str = "app.settings";
const KV_SAWTOOTH_KEY: &str = "app.sawtooth_config";
const KV_ACTIVE_WORKSPACE_KEY: &str = "app.active_workspace_id";

const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(3);

/// Persisted desktop application settings stored in `kv_settings` (`"app.settings"`).
///
/// Implements a custom redacted `Debug` AND [`AppSettings::redacted_for_ipc`] so raw
/// `distiller.api_key` values are NEVER printed to logs or sent over IPC/events.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct AppSettings {
    #[serde(default = "default_proxy_auto_start")]
    pub proxy_auto_start: bool,
    #[serde(default = "default_proxy_port")]
    pub proxy_port: u16,
    /// When `false` (default), Antigravity handoff pastes into the input box and pauses.
    /// When `true`, sends Return (`key code 36`) automatically after pasting.
    #[serde(default)]
    pub auto_send_enter: bool,
    /// Optional explicit Antigravity macOS app name (strictly validated against allowlist).
    #[serde(default)]
    pub antigravity_app_name: Option<String>,
    /// Default token budget used for deterministic `<50ms` brief compilation & handoff.
    #[serde(default = "default_brief_token_budget")]
    pub default_brief_token_budget: usize,
    /// Context usage ratio (`0.05..=0.98`, default `0.45`) above which sessions turn amber.
    #[serde(default = "default_bloat_threshold")]
    pub bloat_threshold: f64,
    /// Optional custom OpenAI upstream base URL overriding `~/.codex/config.toml` detection.
    #[serde(default)]
    pub custom_openai_upstream_url: Option<String>,
    /// Optional custom Anthropic upstream base URL overriding `https://api.anthropic.com`.
    #[serde(default)]
    pub custom_anthropic_upstream_url: Option<String>,
    /// Background debounced incremental graph distiller configuration.
    #[serde(default)]
    pub distiller: DistillerConfig,
}

fn default_proxy_auto_start() -> bool {
    true
}

fn default_proxy_port() -> u16 {
    DEFAULT_PROXY_PORT
}

fn default_brief_token_budget() -> usize {
    DEFAULT_BRIEF_TOKEN_BUDGET
}

fn default_bloat_threshold() -> f64 {
    DEFAULT_BLOAT_THRESHOLD
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            proxy_auto_start: true,
            proxy_port: DEFAULT_PROXY_PORT,
            auto_send_enter: false,
            antigravity_app_name: None,
            default_brief_token_budget: DEFAULT_BRIEF_TOKEN_BUDGET,
            bloat_threshold: DEFAULT_BLOAT_THRESHOLD,
            custom_openai_upstream_url: None,
            custom_anthropic_upstream_url: None,
            distiller: DistillerConfig::default(),
        }
    }
}

impl fmt::Debug for AppSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AppSettings")
            .field("proxy_auto_start", &self.proxy_auto_start)
            .field("proxy_port", &self.proxy_port)
            .field("auto_send_enter", &self.auto_send_enter)
            .field("antigravity_app_name", &self.antigravity_app_name)
            .field(
                "default_brief_token_budget",
                &self.default_brief_token_budget,
            )
            .field("bloat_threshold", &self.bloat_threshold)
            .field(
                "custom_openai_upstream_url",
                &self.custom_openai_upstream_url,
            )
            .field(
                "custom_anthropic_upstream_url",
                &self.custom_anthropic_upstream_url,
            )
            // `DistillerConfig::fmt` strictly redacts `api_key` to `Some("[REDACTED]")`.
            .field("distiller", &self.distiller)
            .finish()
    }
}

impl AppSettings {
    /// Validate and normalize settings before persisting or applying at runtime.
    pub fn validate_and_normalize(mut self) -> Result<Self, String> {
        if self.proxy_port == 0 {
            return Err("proxy_port must be between 1 and 65535".to_string());
        }

        if let Some(ref raw_app) = self.antigravity_app_name {
            let trimmed = raw_app.trim();
            if trimmed.is_empty() {
                self.antigravity_app_name = None;
            } else {
                let allowed = validate_allowlisted_app_name(trimmed).ok_or_else(|| {
                    format!(
                        "antigravity_app_name `{trimmed}` is not in the allowlist (`Antigravity`, `Antigravity IDE`)"
                    )
                })?;
                self.antigravity_app_name = Some(allowed.to_string());
            }
        }

        self.default_brief_token_budget = self.default_brief_token_budget.clamp(100, 32_000);
        if !self.bloat_threshold.is_finite() {
            self.bloat_threshold = DEFAULT_BLOAT_THRESHOLD;
        } else {
            self.bloat_threshold = self.bloat_threshold.clamp(0.05, 0.98);
        }

        self.custom_openai_upstream_url =
            normalize_optional_upstream_url(self.custom_openai_upstream_url, self.proxy_port)?;
        self.custom_anthropic_upstream_url =
            normalize_optional_upstream_url(self.custom_anthropic_upstream_url, self.proxy_port)?;

        // Normalize distiller secret & URL fields cleanly.
        self.distiller.base_url = self.distiller.base_url.trim().to_string();
        self.distiller.model = self.distiller.model.trim().to_string();
        self.distiller.api_key = self
            .distiller
            .api_key
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty());

        Ok(self)
    }

    /// Returns `true` when a non-empty distiller API key is configured.
    pub fn has_distiller_api_key(&self) -> bool {
        self.distiller
            .api_key
            .as_deref()
            .map(str::trim)
            .is_some_and(|k| !k.is_empty())
    }

    /// Return a clone safe for IPC responses and Tauri events: any non-empty
    /// `distiller.api_key` is replaced with `Some("[REDACTED]")`, while `None` stays `None`.
    pub fn redacted_for_ipc(&self) -> Self {
        let mut copy = self.clone();
        copy.distiller.api_key = if self.has_distiller_api_key() {
            Some(REDACTED_SECRET_SENTINEL.to_string())
        } else {
            None
        };
        copy
    }
}

/// Session row enriched with persisted/inferred context window health metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionView {
    #[serde(flatten)]
    pub session: Session,
    pub context_limit: u64,
    pub usage_ratio: f64,
    pub status: SessionHealthStatus,
    pub model: Option<String>,
    pub uncached_input_tokens: u64,
}

/// Unified dashboard hydration payload returned by `get_dashboard_state()`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DashboardState {
    pub workspaces: Vec<Workspace>,
    pub active_workspace_id: Option<String>,
    pub topics: Vec<Topic>,
    pub active_topic_id: Option<String>,
    pub graph: Option<TopicGraph>,
    pub global_redlines: Vec<Node>,
    pub sessions: Vec<SessionView>,
    pub proxy_telemetry: ProxyTelemetry,
    pub sawtooth_config: SawtoothConfig,
    pub settings: AppSettings,
    pub accessibility_granted: bool,
}

/// Payload emitted over `graft://graph-updated` so both `"main"` and `"pill"` refresh cleanly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphUpdatedEvent {
    pub workspace_id: Option<String>,
    pub topic_id: Option<String>,
    pub revision: Option<i64>,
    pub reason: String,
}

/// Live proxy status payload returned by `get_proxy_status()` and `toggle_proxy()`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProxyStatus {
    pub telemetry: ProxyTelemetry,
    pub config: SawtoothConfig,
    pub manual_fold_pending: bool,
    pub detected_codex_upstream: Option<CodexUpstreamInfo>,
}

/// Open `GraftStore` honoring optional `GRAFT_DB_PATH` env var (for isolated testing),
/// otherwise opening the default `~/.graft/graft.db`.
pub fn open_store_from_env() -> anyhow::Result<GraftStore> {
    let override_path = std::env::var("GRAFT_DB_PATH").ok();
    open_store_with_override(override_path.as_deref())
}

pub(crate) fn open_store_with_override(override_path: Option<&str>) -> anyhow::Result<GraftStore> {
    if let Some(trimmed) = override_path.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok(GraftStore::open(trimmed)?);
    }
    Ok(GraftStore::open_default()?)
}

/// Validate a non-empty upstream HTTP/HTTPS base URL and verify it does NOT loop back to
/// `127.0.0.1:<proxy_port>`.
pub fn validate_upstream_url(raw_url: &str, proxy_port: u16) -> Result<String, String> {
    let trimmed = raw_url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err("upstream URL cannot be empty".to_string());
    }
    build_upstream_url(trimmed, "/v1/responses").map_err(|e| e.to_string())?;
    let bind_addr = loopback_addr(proxy_port);
    if is_self_loop_url(trimmed, bind_addr) {
        return Err(format!(
            "upstream URL `{trimmed}` points back to local graft-proxy (`{bind_addr}`)"
        ));
    }
    Ok(trimmed.to_string())
}

/// Validate a detected Codex upstream base URL (HTTP/HTTPS, valid URL, non-self-loop).
pub fn resolve_safe_codex_fallback_url(
    detected: Option<&CodexUpstreamInfo>,
    proxy_port: u16,
) -> String {
    let bind_addr = loopback_addr(proxy_port);
    detected
        .and_then(|info| info.base_url.as_deref())
        .map(str::trim)
        .filter(|u| !u.is_empty())
        .filter(|u| build_upstream_url(u, "/v1/responses").is_ok() && !is_self_loop_url(u, bind_addr))
        .map(|u| u.trim_end_matches('/').to_string())
        .unwrap_or_else(|| DEFAULT_OPENAI_UPSTREAM_BASE_URL.to_string())
}

fn normalize_optional_upstream_url(
    raw: Option<String>,
    proxy_port: u16,
) -> Result<Option<String>, String> {
    match raw {
        Some(val) => {
            let trimmed = val.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                Ok(Some(validate_upstream_url(trimmed, proxy_port)?))
            }
        }
        None => Ok(None),
    }
}

pub(crate) fn parse_rfc3339_utc(raw: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(raw.trim())
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

fn loopback_addr(port: u16) -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], port))
}

/// Recompute a live `SessionSnapshot`'s `usage_ratio` and `status` using the current
/// runtime `bloat_threshold` so settings changes take effect immediately without restarting
/// `SessionWatcher`.
pub fn apply_bloat_threshold_to_snapshot(snapshot: &mut SessionSnapshot, bloat_threshold: f64) {
    snapshot.usage_ratio = if snapshot.context_limit > 0 {
        snapshot.last_input_tokens as f64 / snapshot.context_limit as f64
    } else {
        0.0
    };
    snapshot.status =
        compute_session_status(snapshot.last_input_tokens, snapshot.context_limit, bloat_threshold);
}

/// Resolve the initial `SawtoothConfig` by merging persisted config, `AppSettings`,
/// and safe `~/.codex/config.toml` upstream detection (guarding against self-loops).
pub fn resolve_initial_sawtooth_config(
    saved: Option<SawtoothConfig>,
    settings: &AppSettings,
    detected_codex: Option<&CodexUpstreamInfo>,
    initial_workspace_path: Option<String>,
) -> SawtoothConfig {
    let mut cfg = saved.unwrap_or_default();
    let bind_addr = loopback_addr(settings.proxy_port);

    if let Some(ref custom_openai) = settings.custom_openai_upstream_url {
        cfg.openai_upstream_base_url = custom_openai.clone();
    } else if cfg.openai_upstream_base_url.trim().is_empty()
        || cfg.openai_upstream_base_url == DEFAULT_OPENAI_UPSTREAM_BASE_URL
    {
        cfg.openai_upstream_base_url =
            resolve_safe_codex_fallback_url(detected_codex, settings.proxy_port);
    }

    if is_self_loop_url(&cfg.openai_upstream_base_url, bind_addr) {
        cfg.openai_upstream_base_url = DEFAULT_OPENAI_UPSTREAM_BASE_URL.to_string();
    }

    if let Some(ref custom_anthropic) = settings.custom_anthropic_upstream_url {
        cfg.anthropic_upstream_base_url = custom_anthropic.clone();
    }
    if is_self_loop_url(&cfg.anthropic_upstream_base_url, bind_addr) {
        cfg.anthropic_upstream_base_url = DEFAULT_ANTHROPIC_UPSTREAM_BASE_URL.to_string();
    }

    if let Some(ws_path) = initial_workspace_path {
        cfg.active_workspace_path = Some(ws_path);
    }

    cfg.sanitized()
}

/// Shared Tauri-managed application state coordinating SQLite storage, persisted settings,
/// `SessionWatcher`, `ProxyServer`, and graceful lifecycle shutdown.
pub struct AppState {
    store: Arc<Mutex<GraftStore>>,
    settings_update_lock: AsyncMutex<()>,
    settings: RwLock<AppSettings>,
    active_workspace_id: RwLock<Option<String>>,
    last_workspace_sync_at: RwLock<Option<DateTime<Utc>>>,
    watcher: AsyncMutex<Option<SessionWatcher>>,
    proxy_handle: AsyncMutex<Option<ProxyHandle>>,
    proxy_telemetry: Arc<ProxyTelemetryState>,
    forwarder_tasks: AsyncMutex<Vec<JoinHandle<()>>>,
    quitting: AtomicBool,
    shutdown_complete: AtomicBool,
}

impl AppState {
    /// Initialize `AppState` using `open_store_from_env()` and real Codex upstream detection.
    pub fn new() -> anyhow::Result<Self> {
        let store = open_store_from_env()?;
        let detected_codex = detect_default_codex_upstream().ok();
        Ok(Self::from_store_with_codex(store, detected_codex))
    }

    /// Initialize `AppState` over a caller-supplied `GraftStore` (ideal for in-memory tests).
    pub fn from_store(store: GraftStore) -> Self {
        Self::from_store_with_codex(store, None)
    }

    fn from_store_with_codex(
        store: GraftStore,
        detected_codex: Option<CodexUpstreamInfo>,
    ) -> Self {
        let settings = store
            .get_setting_json::<AppSettings>(KV_SETTINGS_KEY)
            .ok()
            .flatten()
            .and_then(|s| s.validate_and_normalize().ok())
            .unwrap_or_default();

        let saved_sawtooth = store
            .get_setting_json::<SawtoothConfig>(KV_SAWTOOTH_KEY)
            .ok()
            .flatten();

        let active_workspace_id = resolve_initial_active_workspace_id(&store);
        let initial_ws_path = active_workspace_id
            .as_deref()
            .and_then(|id| store.get_workspace(id).ok())
            .map(|ws| ws.root_path);

        let sawtooth_cfg = resolve_initial_sawtooth_config(
            saved_sawtooth,
            &settings,
            detected_codex.as_ref(),
            initial_ws_path,
        );

        let bind_addr = loopback_addr(settings.proxy_port).to_string();
        let proxy_telemetry = Arc::new(ProxyTelemetryState::new(bind_addr, sawtooth_cfg));

        Self {
            store: Arc::new(Mutex::new(store)),
            settings_update_lock: AsyncMutex::new(()),
            settings: RwLock::new(settings),
            active_workspace_id: RwLock::new(active_workspace_id),
            last_workspace_sync_at: RwLock::new(None),
            watcher: AsyncMutex::new(None),
            proxy_handle: AsyncMutex::new(None),
            proxy_telemetry,
            forwarder_tasks: AsyncMutex::new(Vec::new()),
            quitting: AtomicBool::new(false),
            shutdown_complete: AtomicBool::new(false),
        }
    }

    /// Execute a short synchronous closure against `GraftStore` (for sync unit tests).
    pub fn with_store<T, F>(&self, f: F) -> Result<T, String>
    where
        F: FnOnce(&GraftStore) -> Result<T, String>,
    {
        let guard = self.store.lock().unwrap_or_else(|e| e.into_inner());
        f(&guard)
    }

    /// Execute a SQLite closure off the AppKit main thread and Tokio async worker pool
    /// using `tokio::task::spawn_blocking`.
    pub async fn with_store_blocking<T, F>(&self, f: F) -> Result<T, String>
    where
        T: Send + 'static,
        F: FnOnce(&GraftStore) -> Result<T, String> + Send + 'static,
    {
        let store = Arc::clone(&self.store);
        tokio::task::spawn_blocking(move || {
            let guard = store.lock().unwrap_or_else(|e| e.into_inner());
            f(&guard)
        })
        .await
        .map_err(|e| format!("database worker join error: {e}"))?
    }

    /// Return a clone of the shared `Arc<Mutex<GraftStore>>`.
    pub fn store_arc(&self) -> Arc<Mutex<GraftStore>> {
        Arc::clone(&self.store)
    }

    /// Snapshot current unredacted `AppSettings` (internal backend use ONLY; never return
    /// directly over IPC or events—use `settings_for_ipc()`!).
    pub fn settings(&self) -> AppSettings {
        self.settings
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Snapshot current `AppSettings` redacted for IPC and Tauri events.
    pub fn settings_for_ipc(&self) -> AppSettings {
        self.settings().redacted_for_ipc()
    }

    /// Snapshot the currently selected workspace ID, if any.
    pub fn active_workspace_id(&self) -> Option<String> {
        self.active_workspace_id
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Access the shared `ProxyTelemetryState`.
    pub fn proxy_telemetry(&self) -> &Arc<ProxyTelemetryState> {
        &self.proxy_telemetry
    }

    /// Explicitly switch the active workspace, persist it in `kv_settings` via
    /// `spawn_blocking`, and sync `active_workspace_path` into `ProxyTelemetryState`.
    pub async fn set_active_workspace_async(&self, workspace_id: String) -> Result<Workspace, String> {
        let ws = self
            .with_store_blocking(move |store| {
                let ws = store
                    .get_workspace(&workspace_id)
                    .map_err(|e| e.to_string())?;
                store
                    .set_setting(KV_ACTIVE_WORKSPACE_KEY, &ws.id)
                    .map_err(|e| e.to_string())?;
                Ok(ws)
            })
            .await?;

        self.apply_active_workspace_memory(&ws);
        Ok(ws)
    }

    /// Synchronous helper for unit tests.
    #[cfg(test)]
    pub fn set_active_workspace(&self, workspace_id: &str) -> Result<Workspace, String> {
        let ws = self.with_store(|store| {
            let ws = store
                .get_workspace(workspace_id)
                .map_err(|e| e.to_string())?;
            store
                .set_setting(KV_ACTIVE_WORKSPACE_KEY, &ws.id)
                .map_err(|e| e.to_string())?;
            Ok(ws)
        })?;
        self.apply_active_workspace_memory(&ws);
        Ok(ws)
    }

    fn apply_active_workspace_memory(&self, ws: &Workspace) {
        {
            let mut active = self
                .active_workspace_id
                .write()
                .unwrap_or_else(|e| e.into_inner());
            *active = Some(ws.id.clone());
        }
        {
            let mut ts = self
                .last_workspace_sync_at
                .write()
                .unwrap_or_else(|e| e.into_inner());
            *ts = Some(Utc::now());
        }
        self.sync_proxy_workspace_path(Some(ws.root_path.clone()));
    }

    /// Async-safe watcher sync: resolves workspace root path & persists default active
    /// workspace via `spawn_blocking` without ever blocking Tokio worker threads.
    /// Compares parsed `DateTime<Utc>` chronologically so mixed RFC 3339 formats (`Z`,
    /// `.100Z`, `.500000Z`, `+08:00`) stay strictly monotonic.
    pub async fn sync_active_workspace_from_watcher_async(&self, snapshot: &SessionSnapshot) {
        let event_ts = parse_rfc3339_utc(&snapshot.last_event_at);
        let should_sync = {
            let last_ts = self
                .last_workspace_sync_at
                .read()
                .unwrap_or_else(|e| e.into_inner());
            match (*last_ts, event_ts) {
                (None, _) => true,
                (Some(prev), Some(curr)) => curr >= prev,
                (Some(_), None) => false,
            }
        };

        if !should_sync {
            return;
        }

        let ws_id_opt = snapshot.workspace_id.clone();
        let fallback_cwd = snapshot.cwd.clone();
        let resolved_ws_path = if let Some(ws_id) = ws_id_opt.clone() {
            self.with_store_blocking(move |store| {
                store
                    .get_workspace(&ws_id)
                    .map(|ws| ws.root_path)
                    .map_err(|e| e.to_string())
            })
            .await
            .ok()
            .or(fallback_cwd)
        } else {
            fallback_cwd
        };

        // Re-check chronological monotonicity after `.await` so a concurrent explicit user switch wins.
        if let Some(ws_path) = resolved_ws_path {
            let still_fresh = {
                let mut ts = self
                    .last_workspace_sync_at
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                let ok = match (*ts, event_ts) {
                    (None, _) => true,
                    (Some(prev), Some(curr)) => curr >= prev,
                    (Some(_), None) => false,
                };
                if ok {
                    if let Some(curr) = event_ts {
                        *ts = Some(curr);
                    }
                }
                ok
            };
            if still_fresh {
                self.sync_proxy_workspace_path(Some(ws_path));
            }
        }

        if let Some(ws_id) = ws_id_opt {
            let claimed_default = {
                let mut active = self
                    .active_workspace_id
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                if active.is_none() {
                    *active = Some(ws_id.clone());
                    true
                } else {
                    false
                }
            };
            if claimed_default {
                let _ = self
                    .with_store_blocking(move |store| {
                        store
                            .set_setting(KV_ACTIVE_WORKSPACE_KEY, &ws_id)
                            .map_err(|e| e.to_string())
                    })
                    .await;
            }
        }
    }

    fn sync_proxy_workspace_path(&self, root_path: Option<String>) {
        let cleaned = root_path
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty());
        let mut cfg = self.proxy_telemetry.config();
        if cfg.active_workspace_path != cleaned {
            cfg.active_workspace_path = cleaned;
            self.proxy_telemetry.update_config(cfg);
        }
    }

    /// Resolve `(workspace_id, topic_id)` off-thread using caller-supplied IDs when provided,
    /// or falling back to the active workspace and its active topic.
    pub async fn resolve_active_workspace_and_topic_async(
        &self,
        workspace_id: Option<String>,
        topic_id: Option<String>,
    ) -> Result<(String, String), String> {
        let current_ws = self.active_workspace_id();
        self.with_store_blocking(move |store| {
            resolve_workspace_and_topic_in_store(
                store,
                current_ws,
                workspace_id.as_deref(),
                topic_id.as_deref(),
            )
        })
        .await
    }

    /// Build the full hydrated `DashboardState` (with redacted `settings`) off the main thread.
    pub async fn build_dashboard_state_async(&self) -> Result<DashboardState, String> {
        let settings = self.settings();
        let bloat_threshold = settings.bloat_threshold;
        let redacted_settings = settings.redacted_for_ipc();
        let preferred_ws_id = self.active_workspace_id();
        let proxy_telemetry = self.proxy_telemetry.snapshot();
        let sawtooth_config = self.proxy_telemetry.config();
        let accessibility_granted = is_accessibility_trusted();

        let (workspaces, active_workspace_id, topics, active_topic_id, graph, global_redlines, sessions) =
            self.with_store_blocking(move |store| {
                load_dashboard_from_store(store, preferred_ws_id, bloat_threshold)
            })
            .await?;

        Ok(DashboardState {
            workspaces,
            active_workspace_id,
            topics,
            active_topic_id,
            graph,
            global_redlines,
            sessions,
            proxy_telemetry,
            sawtooth_config,
            settings: redacted_settings,
            accessibility_granted,
        })
    }

    /// Snapshot live proxy status off-thread (detecting Codex upstream via `spawn_blocking`).
    pub async fn proxy_status_async(&self) -> ProxyStatus {
        let telemetry = self.proxy_telemetry.snapshot();
        let config = self.proxy_telemetry.config();
        let manual_fold_pending = self.proxy_telemetry.is_manual_fold_pending();
        let detected_codex_upstream =
            tokio::task::spawn_blocking(|| detect_default_codex_upstream().ok())
                .await
                .unwrap_or(None);

        ProxyStatus {
            telemetry,
            config,
            manual_fold_pending,
            detected_codex_upstream,
        }
    }

    /// Validate, persist via `spawn_blocking`, and apply `SawtoothConfig` without racing
    /// `update_settings`, clobbering concurrent `active_workspace_path`, or reverting upstream
    /// overrides on restart.
    ///
    /// Returns `(sanitized_config, settings_changed)` so IPC callers can emit a redacted
    /// `graft://settings-updated` event whenever `AppSettings.custom_*_upstream_url` changed.
    pub async fn update_sawtooth_config_async(
        &self,
        mut incoming: SawtoothConfig,
    ) -> Result<(SawtoothConfig, bool), String> {
        let _settings_lock = self.settings_update_lock.lock().await;

        let mut cur_settings = self.settings();
        let port = cur_settings.proxy_port;
        incoming.openai_upstream_base_url =
            validate_upstream_url(&incoming.openai_upstream_base_url, port)?;
        incoming.anthropic_upstream_base_url =
            validate_upstream_url(&incoming.anthropic_upstream_base_url, port)?;

        let caller_supplied_workspace = incoming
            .active_workspace_path
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());

        let live_before = self.proxy_telemetry.config();
        if !caller_supplied_workspace {
            incoming.active_workspace_path = live_before.active_workspace_path.clone();
        }

        let mut sanitized = incoming.sanitized();

        // Keep `AppSettings.custom_*_upstream_url` consistent with SawtoothConfig edits so
        // `resolve_initial_sawtooth_config` never silently reverts upstream URLs on restart.
        let mut settings_changed = false;
        if sanitized.openai_upstream_base_url != live_before.openai_upstream_base_url
            || cur_settings
                .custom_openai_upstream_url
                .as_deref()
                .is_some_and(|prev_u| prev_u != sanitized.openai_upstream_base_url)
        {
            cur_settings.custom_openai_upstream_url =
                Some(sanitized.openai_upstream_base_url.clone());
            settings_changed = true;
        }
        if sanitized.anthropic_upstream_base_url != live_before.anthropic_upstream_base_url
            || cur_settings
                .custom_anthropic_upstream_url
                .as_deref()
                .is_some_and(|prev_u| prev_u != sanitized.anthropic_upstream_base_url)
        {
            cur_settings.custom_anthropic_upstream_url =
                Some(sanitized.anthropic_upstream_base_url.clone());
            settings_changed = true;
        }

        let to_store = sanitized.clone();
        let settings_to_store = if settings_changed {
            Some(cur_settings.clone())
        } else {
            None
        };
        self.with_store_blocking(move |store| {
            store
                .set_setting_json(KV_SAWTOOTH_KEY, &to_store)
                .map_err(|e| e.to_string())?;
            if let Some(ref s) = settings_to_store {
                store
                    .set_setting_json(KV_SETTINGS_KEY, s)
                    .map_err(|e| e.to_string())?;
            }
            Ok(())
        })
        .await?;

        if settings_changed {
            let mut guard = self.settings.write().unwrap_or_else(|e| e.into_inner());
            *guard = cur_settings;
        }

        // Refresh live `active_workspace_path` right before publishing so any concurrent
        // workspace switch or watcher sync that landed during `.await` is preserved.
        if !caller_supplied_workspace {
            sanitized.active_workspace_path = self.proxy_telemetry.config().active_workspace_path;
        }

        self.proxy_telemetry.update_config(sanitized.clone());
        Ok((sanitized, settings_changed))
    }

    /// Start the local loopback `ProxyServer` if it is not already running.
    pub async fn start_proxy(&self) -> Result<ProxyStatus, String> {
        {
            let mut guard = self.proxy_handle.lock().await;
            if guard.is_none() {
                let port = self.settings().proxy_port;
                let sawtooth = self.proxy_telemetry.config();
                let handle = self.spawn_proxy_on_port(port, sawtooth).await?;
                *guard = Some(handle);
            }
        }
        Ok(self.proxy_status_async().await)
    }

    /// Gracefully stop the running `ProxyServer` if active, holding `proxy_handle` across
    /// `shutdown().await` so concurrent `start_proxy()` / `update_settings()` calls never
    /// observe `EADDRINUSE` or race with the stopping server's `set_running(false, None)`.
    pub async fn stop_proxy(&self) -> Result<ProxyStatus, String> {
        {
            let mut guard = self.proxy_handle.lock().await;
            if let Some(h) = guard.take() {
                if let Err(err) = h.shutdown().await {
                    warn!(error = %err, "error during proxy shutdown");
                }
            }
        }

        Ok(self.proxy_status_async().await)
    }

    async fn spawn_proxy_on_port(
        &self,
        port: u16,
        sawtooth: SawtoothConfig,
    ) -> Result<ProxyHandle, String> {
        let bind_addr = loopback_addr(port);
        if is_self_loop_url(&sawtooth.openai_upstream_base_url, bind_addr)
            || is_self_loop_url(&sawtooth.anthropic_upstream_base_url, bind_addr)
        {
            return Err(format!(
                "refusing to start proxy on `{bind_addr}`: configured upstream URL loops back to proxy"
            ));
        }

        let config = ProxyServerConfig {
            bind_addr,
            sawtooth,
            max_request_body_bytes: MAX_REQUEST_BODY_BYTES,
        };
        let provider = Arc::new(GraftStoreBriefProvider::new(Arc::clone(&self.store)));

        ProxyServer::start(config, provider, Some((*self.proxy_telemetry).clone()))
            .await
            .map_err(|e| format!("failed to start local proxy on `{bind_addr}`: {e}"))
    }

    /// Atomically validate, persist, and live-apply updated `AppSettings`:
    /// - Serialized by `settings_update_lock` so concurrent saves never race.
    /// - Preserves real `distiller.api_key` when incoming carries `"[REDACTED]"`.
    /// - When `proxy_port` changes while running, holds `proxy_handle`, probes the new port
    ///   BEFORE stopping the healthy proxy, and rolls back cleanly if bind or DB persist fails.
    /// - When `proxy_port` changes while stopped, updates `proxy_telemetry`'s `bind_addr`.
    /// - Validates Codex fallback URL via `build_upstream_url` when custom URL is cleared.
    /// - Live-updates `SessionWatcher` distiller config.
    pub async fn update_settings(&self, mut incoming: AppSettings) -> Result<AppSettings, String> {
        let _settings_lock = self.settings_update_lock.lock().await;

        let prev = self.settings();
        if incoming.distiller.api_key.as_deref().map(str::trim) == Some(REDACTED_SECRET_SENTINEL) {
            incoming.distiller.api_key = prev.distiller.api_key.clone();
        }
        let clean = incoming.validate_and_normalize()?;

        // Compute effective SawtoothConfig before mutating anything on disk or in memory.
        let mut next_sawtooth = self.proxy_telemetry.config();
        let mut sawtooth_changed = false;
        if clean.custom_openai_upstream_url != prev.custom_openai_upstream_url {
            sawtooth_changed = true;
            if let Some(ref url) = clean.custom_openai_upstream_url {
                next_sawtooth.openai_upstream_base_url = url.clone();
            } else {
                let detected =
                    tokio::task::spawn_blocking(|| detect_default_codex_upstream().ok())
                        .await
                        .unwrap_or(None);
                next_sawtooth.openai_upstream_base_url =
                    resolve_safe_codex_fallback_url(detected.as_ref(), clean.proxy_port);
            }
        }
        if clean.custom_anthropic_upstream_url != prev.custom_anthropic_upstream_url {
            sawtooth_changed = true;
            if let Some(ref url) = clean.custom_anthropic_upstream_url {
                next_sawtooth.anthropic_upstream_base_url = url.clone();
            } else {
                next_sawtooth.anthropic_upstream_base_url =
                    DEFAULT_ANTHROPIC_UPSTREAM_BASE_URL.to_string();
            }
        }

        let next_sawtooth = next_sawtooth.sanitized();
        let next_bind = loopback_addr(clean.proxy_port);
        if is_self_loop_url(&next_sawtooth.openai_upstream_base_url, next_bind)
            || is_self_loop_url(&next_sawtooth.anthropic_upstream_base_url, next_bind)
        {
            return Err(format!(
                "proxy_port {} conflicts with configured upstream URL (would self-loop)",
                clean.proxy_port
            ));
        }

        let port_changed = clean.proxy_port != prev.proxy_port;

        // Lock `proxy_handle` across the entire port transition + persistence step so
        // `toggle_proxy` or another settings update cannot interleave.
        let mut proxy_guard = self.proxy_handle.lock().await;
        let was_running = proxy_guard.is_some();

        // Fast fail-safe probe BEFORE stopping the healthy running proxy.
        if port_changed && was_running {
            let probe = TcpListener::bind(next_bind).await.map_err(|e| {
                format!(
                    "cannot switch proxy to `{next_bind}` (port unavailable: {e}); keeping `{}` active",
                    loopback_addr(prev.proxy_port)
                )
            })?;
            drop(probe);
        }

        let mut moved_proxy = false;
        if port_changed && was_running {
            if let Some(old_handle) = proxy_guard.take() {
                let _ = old_handle.shutdown().await;
            }
            match self
                .spawn_proxy_on_port(clean.proxy_port, next_sawtooth.clone())
                .await
            {
                Ok(new_handle) => {
                    *proxy_guard = Some(new_handle);
                    moved_proxy = true;
                }
                Err(start_err) => {
                    // Roll back by restarting the previous healthy proxy port without mutating state.
                    let prev_sawtooth = self.proxy_telemetry.config();
                    if let Ok(restored) = self
                        .spawn_proxy_on_port(prev.proxy_port, prev_sawtooth)
                        .await
                    {
                        *proxy_guard = Some(restored);
                    }
                    return Err(start_err);
                }
            }
        }

        // Persist settings (and updated SawtoothConfig if changed) atomically via spawn_blocking.
        let clean_to_save = clean.clone();
        let sawtooth_to_save = if sawtooth_changed {
            Some(next_sawtooth.clone())
        } else {
            None
        };
        let persist_res = self
            .with_store_blocking(move |store| {
                store
                    .set_setting_json(KV_SETTINGS_KEY, &clean_to_save)
                    .map_err(|e| e.to_string())?;
                if let Some(ref sc) = sawtooth_to_save {
                    store
                        .set_setting_json(KV_SAWTOOTH_KEY, sc)
                        .map_err(|e| e.to_string())?;
                }
                Ok(())
            })
            .await;

        if let Err(db_err) = persist_res {
            if moved_proxy {
                if let Some(new_handle) = proxy_guard.take() {
                    let _ = new_handle.shutdown().await;
                }
                let prev_sawtooth = self.proxy_telemetry.config();
                if let Ok(restored) = self
                    .spawn_proxy_on_port(prev.proxy_port, prev_sawtooth)
                    .await
                {
                    *proxy_guard = Some(restored);
                }
            }
            return Err(db_err);
        }

        // Keep `proxy_guard` held while updating `self.settings` and `self.proxy_telemetry`
        // so any concurrent `start_proxy()` parked on `proxy_handle` ALWAYS observes the new
        // `proxy_port` and `SawtoothConfig` instead of binding a stale port.
        if port_changed && !was_running {
            self.proxy_telemetry
                .set_running(false, Some(next_bind.to_string()));
        }

        {
            let mut guard = self.settings.write().unwrap_or_else(|e| e.into_inner());
            *guard = clean.clone();
        }

        if sawtooth_changed {
            // Refresh live `active_workspace_path` so concurrent workspace switches/watcher
            // syncs that ran during `.await` are never reverted.
            let mut latest_sawtooth = next_sawtooth;
            latest_sawtooth.active_workspace_path =
                self.proxy_telemetry.config().active_workspace_path;
            self.proxy_telemetry.update_config(latest_sawtooth);
        }

        drop(proxy_guard);

        // Never log `distiller.api_key` — log only redacted metadata.
        info!(
            proxy_port = clean.proxy_port,
            proxy_auto_start = clean.proxy_auto_start,
            auto_send_enter = clean.auto_send_enter,
            bloat_threshold = clean.bloat_threshold,
            distiller_enabled = clean.distiller.enabled,
            distiller_provider = ?clean.distiller.provider,
            has_distiller_api_key = clean.has_distiller_api_key(),
            "updated Graft AppSettings"
        );

        // Live-update SessionWatcher distiller configuration without restarting the watcher.
        {
            let watcher_guard = self.watcher.lock().await;
            if let Some(ref watcher) = *watcher_guard {
                watcher.update_distiller_config(clean.distiller.clone());
            }
        }

        Ok(clean)
    }

    /// Emit `graft://graph-updated` to all Tauri windows (`"main"` and `"pill"`).
    pub fn emit_graph_updated(
        &self,
        app: &AppHandle,
        workspace_id: Option<String>,
        topic_id: Option<String>,
        revision: Option<i64>,
        reason: &str,
    ) {
        let payload = GraphUpdatedEvent {
            workspace_id,
            topic_id,
            revision,
            reason: reason.to_string(),
        };
        if let Err(err) = app.emit(EVENT_GRAPH_UPDATED, &payload) {
            warn!(error = %err, "failed to emit graft://graph-updated");
        }
    }

    /// Begin application shutdown. Returns `true` for the first caller that owns teardown.
    pub fn begin_shutdown(&self) -> bool {
        !self.quitting.swap(true, Ordering::AcqRel)
    }

    pub fn is_quitting(&self) -> bool {
        self.quitting.load(Ordering::Acquire)
    }

    pub fn is_shutdown_complete(&self) -> bool {
        self.shutdown_complete.load(Ordering::Acquire)
    }

    pub fn mark_shutdown_complete(&self) {
        self.shutdown_complete.store(true, Ordering::Release);
    }

    /// Gracefully shut down event forwarders, `SessionWatcher`, and `ProxyServer` within a
    /// bounded timeout so quitting never hangs or leaks background tasks.
    pub async fn shutdown_services(&self) {
        {
            let mut tasks = self.forwarder_tasks.lock().await;
            for handle in tasks.drain(..) {
                handle.abort();
            }
        }

        let watcher = { self.watcher.lock().await.take() };
        let proxy = { self.proxy_handle.lock().await.take() };

        let teardown = async {
            let watcher_fut = async {
                if let Some(w) = watcher {
                    w.shutdown().await;
                }
            };
            let proxy_fut = async {
                if let Some(p) = proxy {
                    if let Err(err) = p.shutdown().await {
                        warn!(error = %err, "proxy shutdown returned error");
                    }
                }
            };
            tokio::join!(watcher_fut, proxy_fut);
        };

        if tokio::time::timeout(SHUTDOWN_TIMEOUT, teardown)
            .await
            .is_err()
        {
            warn!("timed out waiting for background services to shut down; proceeding with exit");
        }
    }
}

/// Spawn `SessionWatcher`, `ProxyServer` (if `proxy_auto_start == true`), and Tauri event
/// forwarders on Tauri's Tokio async runtime after desktop setup completes.
pub fn start_background_services(app: AppHandle) {
    tauri::async_runtime::spawn(async move {
        let state = app.state::<AppState>();
        if state.is_quitting() {
            return;
        }
        let settings = state.settings();

        // 1. Subscribe and spawn ProxyEvent -> `graft://proxy-telemetry` forwarder.
        if let Some(proxy_rx) = state.proxy_telemetry().subscribe() {
            let app_for_proxy = app.clone();
            let task = tokio::spawn(async move {
                forward_proxy_events(app_for_proxy, proxy_rx).await;
            });
            state.forwarder_tasks.lock().await.push(task);
        }

        if state.is_quitting() {
            return;
        }

        // 2. Auto-start SessionWatcher inside `spawn_blocking` (offloading directory scans &
        // notify registration from Tokio async workers) and attach event forwarder.
        let fallback_ws_path = if let Some(ws_id) = state.active_workspace_id() {
            state
                .with_store_blocking(move |store| {
                    store
                        .get_workspace(&ws_id)
                        .map(|ws| PathBuf::from(ws.root_path))
                        .map_err(|e| e.to_string())
                })
                .await
                .ok()
        } else {
            None
        };

        let watcher_cfg = WatcherConfig {
            roots: default_watch_roots(),
            bloat_threshold: settings.bloat_threshold,
            fallback_workspace_path: fallback_ws_path,
            distiller: settings.distiller.clone(),
            ..WatcherConfig::default()
        };

        let store_arc = state.store_arc();
        let start_res = tokio::task::spawn_blocking(move || {
            SessionWatcher::start_with_store(store_arc, watcher_cfg)
        })
        .await;

        match start_res {
            Ok(Ok(watcher)) => {
                if state.is_quitting() {
                    watcher.shutdown().await;
                    return;
                }
                let watcher_rx = watcher.subscribe();
                {
                    let mut watcher_guard = state.watcher.lock().await;
                    if state.is_quitting() {
                        drop(watcher_guard);
                        watcher.shutdown().await;
                        return;
                    }
                    // Synchronize with any `update_settings` that arrived during watcher startup.
                    watcher.update_distiller_config(state.settings().distiller);
                    *watcher_guard = Some(watcher);
                }

                let app_for_watcher = app.clone();
                let task = tokio::spawn(async move {
                    forward_watcher_events(app_for_watcher, watcher_rx).await;
                });
                state.forwarder_tasks.lock().await.push(task);
                info!("SessionWatcher started and event forwarder attached");
            }
            Ok(Err(err)) => {
                warn!(error = %err, "failed to auto-start SessionWatcher");
            }
            Err(join_err) => {
                warn!(error = %join_err, "SessionWatcher startup task join failed");
            }
        }

        // 3. Auto-start local loopback ProxyServer if `settings.proxy_auto_start == true`.
        if !state.is_quitting() && state.settings().proxy_auto_start {
            if let Err(err) = state.start_proxy().await {
                warn!(error = %err, "failed to auto-start local ProxyServer");
            } else if state.is_quitting() {
                let _ = state.stop_proxy().await;
            }
        }
    });
}

async fn forward_proxy_events(app: AppHandle, mut rx: broadcast::Receiver<ProxyEvent>) {
    loop {
        match rx.recv().await {
            Ok(event) => {
                if let Err(err) = app.emit(EVENT_PROXY_TELEMETRY, &event) {
                    warn!(error = %err, "failed to emit graft://proxy-telemetry");
                }
            }
            Err(broadcast::error::RecvError::Lagged(skipped)) => {
                warn!(skipped, "proxy event forwarder lagged; continuing");
            }
            Err(broadcast::error::RecvError::Closed) => break,
        }
    }
}

async fn forward_watcher_events(app: AppHandle, mut rx: broadcast::Receiver<WatcherEvent>) {
    loop {
        match rx.recv().await {
            Ok(WatcherEvent::SessionUpdated(mut snapshot)) => {
                let state = app.state::<AppState>();
                state.sync_active_workspace_from_watcher_async(&snapshot).await;
                apply_bloat_threshold_to_snapshot(&mut snapshot, state.settings().bloat_threshold);
                if let Err(err) = app.emit(EVENT_SESSION_UPDATED, &snapshot) {
                    warn!(error = %err, "failed to emit graft://session-updated");
                }
            }
            Ok(WatcherEvent::TurnDelta(delta)) => {
                if let Err(err) = app.emit(EVENT_TURN_DELTA, &delta) {
                    warn!(error = %err, "failed to emit graft://turn-delta");
                }
            }
            Ok(WatcherEvent::DistillCompleted(ev)) => {
                if let Err(err) = app.emit(EVENT_DISTILL_COMPLETED, &ev) {
                    warn!(error = %err, "failed to emit graft://distill-completed");
                }
                let state = app.state::<AppState>();
                let tid_for_lookup = ev.topic_id.clone();
                let revision = state
                    .with_store_blocking(move |store| {
                        store
                            .get_topic(&tid_for_lookup)
                            .map(|t| t.revision)
                            .map_err(|e| e.to_string())
                    })
                    .await
                    .ok();
                state.emit_graph_updated(
                    &app,
                    Some(ev.workspace_id),
                    Some(ev.topic_id),
                    revision,
                    "distill_completed",
                );
            }
            Ok(WatcherEvent::DistillError(ev)) => {
                if let Err(err) = app.emit(EVENT_DISTILL_ERROR, &ev) {
                    warn!(error = %err, "failed to emit graft://distill-error");
                }
            }
            Err(broadcast::error::RecvError::Lagged(skipped)) => {
                warn!(skipped, "watcher event forwarder lagged; continuing");
            }
            Err(broadcast::error::RecvError::Closed) => break,
        }
    }
}

type DashboardDbSnapshot = (
    Vec<Workspace>,
    Option<String>,
    Vec<Topic>,
    Option<String>,
    Option<TopicGraph>,
    Vec<Node>,
    Vec<SessionView>,
);

fn load_dashboard_from_store(
    store: &GraftStore,
    preferred_ws_id: Option<String>,
    bloat_threshold: f64,
) -> Result<DashboardDbSnapshot, String> {
    let workspaces = store.list_workspaces().map_err(|e| e.to_string())?;
    let resolved_ws_id = preferred_ws_id
        .filter(|id| workspaces.iter().any(|w| &w.id == id))
        .or_else(|| resolve_initial_active_workspace_id(store))
        .or_else(|| workspaces.first().map(|w| w.id.clone()));

    let (topics, active_topic_id, graph, global_redlines) =
        if let Some(ref ws_id) = resolved_ws_id {
            let topics = store
                .list_topics(ws_id, false)
                .map_err(|e| e.to_string())?;
            let ws = workspaces.iter().find(|w| &w.id == ws_id);
            let active_tid = ws
                .and_then(|w| w.active_topic_id.clone())
                .filter(|tid| topics.iter().any(|t| &t.id == tid))
                .or_else(|| {
                    topics
                        .iter()
                        .find(|t| t.status == TopicStatus::Active)
                        .map(|t| t.id.clone())
                })
                .or_else(|| topics.first().map(|t| t.id.clone()));

            let graph = active_tid
                .as_deref()
                .and_then(|tid| store.get_topic_graph(ws_id, tid).ok());
            let global_redlines = store
                .list_global_redlines(ws_id)
                .map_err(|e| e.to_string())?;
            (topics, active_tid, graph, global_redlines)
        } else {
            (Vec::new(), None, None, Vec::new())
        };

    let raw_sessions = store
        .list_sessions(None, false, 20)
        .map_err(|e| e.to_string())?;
    let sessions = raw_sessions
        .into_iter()
        .map(|sess| enrich_session(store, sess, bloat_threshold))
        .collect();

    Ok((
        workspaces,
        resolved_ws_id,
        topics,
        active_topic_id,
        graph,
        global_redlines,
        sessions,
    ))
}

fn resolve_workspace_and_topic_in_store(
    store: &GraftStore,
    current_ws: Option<String>,
    workspace_id: Option<&str>,
    topic_id: Option<&str>,
) -> Result<(String, String), String> {
    if let Some(tid) = topic_id.map(str::trim).filter(|s| !s.is_empty()) {
        let topic = store.get_topic(tid).map_err(|e| e.to_string())?;
        if let Some(wid) = workspace_id.map(str::trim).filter(|s| !s.is_empty()) {
            if topic.workspace_id != wid {
                return Err(format!(
                    "topic `{tid}` does not belong to workspace `{wid}`"
                ));
            }
        }
        return Ok((topic.workspace_id, topic.id));
    }

    let ws_id = workspace_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or(current_ws)
        .or_else(|| resolve_initial_active_workspace_id(store))
        .ok_or_else(|| {
            "no active workspace found; create or select a workspace first".to_string()
        })?;

    let topic = match store.get_active_topic(&ws_id).map_err(|e| e.to_string())? {
        Some(t) if t.status != TopicStatus::Archived => t,
        _ => store
            .list_topics(&ws_id, false)
            .map_err(|e| e.to_string())?
            .into_iter()
            .find(|t| t.status == TopicStatus::Active)
            .ok_or_else(|| {
                format!("workspace `{ws_id}` has no active topic; create a topic first")
            })?,
    };

    Ok((ws_id, topic.id))
}

fn resolve_initial_active_workspace_id(store: &GraftStore) -> Option<String> {
    if let Ok(Some(saved_id)) = store.get_setting(KV_ACTIVE_WORKSPACE_KEY) {
        if store.get_workspace(&saved_id).is_ok() {
            return Some(saved_id);
        }
    }
    if let Ok(sessions) = store.list_sessions(None, true, 5) {
        for sess in sessions {
            if let Some(ws_id) = sess.workspace_id {
                if store.get_workspace(&ws_id).is_ok() {
                    return Some(ws_id);
                }
            }
        }
    }
    store
        .list_workspaces()
        .ok()
        .and_then(|ws| ws.into_iter().next().map(|w| w.id))
}

/// Enrich a stored `Session` with `PersistedSessionMeta` (when available), ALWAYS recomputing
/// `usage_ratio` and `status` against the current runtime `bloat_threshold`.
fn enrich_session(store: &GraftStore, session: Session, bloat_threshold: f64) -> SessionView {
    let input_tokens = session.input_tokens.max(0) as u64;
    let cached_tokens = session.cached_tokens.max(0) as u64;

    let (context_limit, model, uncached_input_tokens) =
        if let Ok(Some(meta)) = load_session_meta(store, &session.id) {
            (
                meta.context_limit,
                meta.model,
                meta.uncached_input_tokens,
            )
        } else {
            let source =
                AgentSource::from_tool_kind(session.tool).unwrap_or(AgentSource::Antigravity);
            (
                infer_context_limit(source, None),
                None,
                input_tokens.saturating_sub(cached_tokens),
            )
        };

    let usage_ratio = if context_limit > 0 {
        input_tokens as f64 / context_limit as f64
    } else {
        0.0
    };
    let status = compute_session_status(input_tokens, context_limit, bloat_threshold);

    SessionView {
        session,
        context_limit,
        usage_ratio,
        status,
        model,
        uncached_input_tokens,
    }
}

#[cfg(test)]
mod tests {
    use graft_core::{ToolKind, UpsertSessionInput};
    use graft_watcher::{save_session_meta, PersistedSessionMeta};

    use super::*;

    #[test]
    fn app_settings_debug_strictly_redacts_distiller_api_key() {
        let mut settings = AppSettings::default();
        settings.distiller.enabled = true;
        settings.distiller.api_key = Some("sk-super-secret-token-123456".to_string());

        let debug_str = format!("{settings:?}");
        assert!(
            debug_str.contains("[REDACTED]"),
            "expected [REDACTED] in Debug output, got: {debug_str}"
        );
        assert!(
            !debug_str.contains("sk-super-secret-token-123456"),
            "secret API key leaked into Debug output!"
        );
    }

    #[test]
    fn app_settings_redacted_for_ipc_hides_secret_and_keeps_none_as_none() {
        let empty = AppSettings::default();
        assert_eq!(empty.redacted_for_ipc().distiller.api_key, None);

        let mut with_key = AppSettings::default();
        with_key.distiller.api_key = Some("sk-top-secret-42".to_string());
        let ipc = with_key.redacted_for_ipc();
        assert_eq!(
            ipc.distiller.api_key.as_deref(),
            Some(REDACTED_SECRET_SENTINEL)
        );
        let serialized = serde_json::to_string(&ipc).unwrap();
        assert!(!serialized.contains("sk-top-secret-42"));
    }

    #[test]
    fn app_settings_serialization_round_trip_and_validation() {
        let mut settings = AppSettings {
            proxy_port: 7799,
            auto_send_enter: true,
            antigravity_app_name: Some("  Antigravity IDE ".to_string()),
            bloat_threshold: 0.6,
            ..Default::default()
        };
        settings.distiller.api_key = Some("   ".to_string());

        let normalized = settings.validate_and_normalize().unwrap();
        assert_eq!(normalized.proxy_port, 7799);
        assert!(normalized.auto_send_enter);
        assert_eq!(
            normalized.antigravity_app_name.as_deref(),
            Some("Antigravity IDE")
        );
        assert_eq!(normalized.distiller.api_key, None);
        assert!(!normalized.has_distiller_api_key());

        let json = serde_json::to_string(&normalized).unwrap();
        let decoded: AppSettings = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, normalized);

        // Partial JSON from older versions deserializes cleanly with defaults.
        let minimal: AppSettings = serde_json::from_str("{}").unwrap();
        assert!(minimal.proxy_auto_start);
        assert_eq!(minimal.proxy_port, 7788);
        assert!(!minimal.auto_send_enter);
    }

    #[test]
    fn app_settings_rejects_port_zero_invalid_app_and_self_loop_upstream() {
        let zero_port = AppSettings {
            proxy_port: 0,
            ..Default::default()
        };
        assert!(zero_port.validate_and_normalize().is_err());

        let bad_app = AppSettings {
            antigravity_app_name: Some("Terminal".to_string()),
            ..Default::default()
        };
        assert!(bad_app.validate_and_normalize().is_err());

        let self_loop = AppSettings {
            proxy_port: 7788,
            custom_openai_upstream_url: Some("http://127.0.0.1:7788/v1".to_string()),
            ..Default::default()
        };
        assert!(self_loop.validate_and_normalize().is_err());

        let valid_custom = AppSettings {
            proxy_port: 7788,
            custom_openai_upstream_url: Some("https://relay.example.com/v1/".to_string()),
            ..Default::default()
        };
        let clean = valid_custom.validate_and_normalize().unwrap();
        assert_eq!(
            clean.custom_openai_upstream_url.as_deref(),
            Some("https://relay.example.com/v1")
        );
    }

    #[test]
    fn initial_sawtooth_config_adopts_codex_upstream_and_blocks_self_loop_or_invalid_url() {
        let settings = AppSettings::default();
        let custom_codex = CodexUpstreamInfo {
            active_provider: "custom".to_string(),
            base_url: Some("https://gateway.example.com/v1".to_string()),
            wire_api: "responses".to_string(),
            env_key: Some("CUSTOM_KEY".to_string()),
            model: Some("gpt-5".to_string()),
            is_custom: true,
        };
        let resolved = resolve_initial_sawtooth_config(
            None,
            &settings,
            Some(&custom_codex),
            Some("/tmp/ws".to_string()),
        );
        assert_eq!(
            resolved.openai_upstream_base_url,
            "https://gateway.example.com/v1"
        );
        assert_eq!(resolved.active_workspace_path.as_deref(), Some("/tmp/ws"));

        // Self-loop detected URL must fall back safely to official OpenAI base URL.
        let looping_codex = CodexUpstreamInfo {
            active_provider: "broken".to_string(),
            base_url: Some("http://127.0.0.1:7788/v1".to_string()),
            wire_api: "responses".to_string(),
            env_key: None,
            model: None,
            is_custom: true,
        };
        let safe = resolve_initial_sawtooth_config(None, &settings, Some(&looping_codex), None);
        assert_eq!(
            safe.openai_upstream_base_url,
            DEFAULT_OPENAI_UPSTREAM_BASE_URL
        );

        // Malformed URL falls back safely too.
        let bad_url_codex = CodexUpstreamInfo {
            active_provider: "bad".to_string(),
            base_url: Some("ftp://invalid-scheme.example/v1".to_string()),
            wire_api: "responses".to_string(),
            env_key: None,
            model: None,
            is_custom: true,
        };
        assert_eq!(
            resolve_safe_codex_fallback_url(Some(&bad_url_codex), 7788),
            DEFAULT_OPENAI_UPSTREAM_BASE_URL
        );
    }

    #[test]
    fn open_store_with_override_creates_isolated_db_file() {
        let tmp = std::env::temp_dir().join(format!("graft-db-test-{}", uuid::Uuid::new_v4()));
        let db_file = tmp.join("custom.db");
        let store = open_store_with_override(Some(db_file.to_str().unwrap())).unwrap();
        store.set_setting("probe", "ok").unwrap();
        assert_eq!(store.get_setting("probe").unwrap().as_deref(), Some("ok"));
        assert!(db_file.is_file());
        drop(store);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn active_workspace_sync_updates_proxy_telemetry_on_switch_and_watcher_event() {
        let store = GraftStore::open_in_memory().unwrap();
        let ws_a = store
            .get_or_create_workspace("/tmp/graft-ws-a", Some("ws-a"))
            .unwrap();
        let ws_b = store
            .get_or_create_workspace("/tmp/graft-ws-b", Some("ws-b"))
            .unwrap();

        let state = AppState::from_store(store);
        state.set_active_workspace(&ws_a.id).unwrap();
        assert_eq!(
            state
                .proxy_telemetry()
                .config()
                .active_workspace_path
                .as_deref(),
            Some(ws_a.root_path.as_str())
        );

        // Older startup scan event must NOT override a newer user selection.
        let old_snapshot = SessionSnapshot {
            session_id: "s-old".to_string(),
            external_session_id: None,
            workspace_id: Some(ws_b.id.clone()),
            topic_id: None,
            source: AgentSource::Codex,
            tool: ToolKind::Codex,
            log_path: "/tmp/old.jsonl".to_string(),
            cwd: Some(ws_b.root_path.clone()),
            model: None,
            cursor_offset: 10,
            line_cursor: 1,
            last_input_tokens: 1_000,
            uncached_input_tokens: 1_000,
            cached_tokens: 0,
            last_output_tokens: 100,
            total_tokens: 1_100,
            context_limit: 200_000,
            usage_ratio: 0.005,
            status: SessionHealthStatus::Active,
            last_event_at: "2020-01-01T00:00:00.000000Z".to_string(),
        };
        state
            .sync_active_workspace_from_watcher_async(&old_snapshot)
            .await;
        assert_eq!(
            state
                .proxy_telemetry()
                .config()
                .active_workspace_path
                .as_deref(),
            Some(ws_a.root_path.as_str())
        );

        // Live newer session event syncs active_workspace_path to ws_b.
        let live_snapshot = SessionSnapshot {
            last_event_at: "2099-01-01T00:00:00.000000Z".to_string(),
            ..old_snapshot
        };
        state
            .sync_active_workspace_from_watcher_async(&live_snapshot)
            .await;
        assert_eq!(
            state
                .proxy_telemetry()
                .config()
                .active_workspace_path
                .as_deref(),
            Some(ws_b.root_path.as_str())
        );
    }

    #[tokio::test]
    async fn ipc_redaction_never_leaks_api_key_and_round_trip_preserves_secret_in_sqlite() {
        let store = GraftStore::open_in_memory().unwrap();
        let state = AppState::from_store(store);

        let mut initial = state.settings();
        initial.distiller.enabled = true;
        initial.distiller.api_key = Some("sk-secret-key-999".to_string());
        state.update_settings(initial).await.unwrap();

        // Dashboard state and `settings_for_ipc()` MUST return "[REDACTED]", NEVER raw secret.
        let dash = state.build_dashboard_state_async().await.unwrap();
        assert_eq!(
            dash.settings.distiller.api_key.as_deref(),
            Some(REDACTED_SECRET_SENTINEL)
        );
        let dash_json = serde_json::to_string(&dash).unwrap();
        assert!(!dash_json.contains("sk-secret-key-999"));

        // Round-tripping the redacted IPC payload back into `update_settings` preserves the real
        // key in both in-memory `AppState` AND persisted SQLite `kv_settings`.
        let mut edited = state.settings_for_ipc();
        edited.auto_send_enter = true;
        state.update_settings(edited).await.unwrap();

        assert_eq!(
            state.settings().distiller.api_key.as_deref(),
            Some("sk-secret-key-999")
        );
        let persisted: AppSettings = state
            .with_store(|s| {
                s.get_setting_json(KV_SETTINGS_KEY)
                    .map_err(|e| e.to_string())?
                    .ok_or_else(|| "missing settings".to_string())
            })
            .unwrap();
        assert_eq!(
            persisted.distiller.api_key.as_deref(),
            Some("sk-secret-key-999")
        );
        assert!(persisted.auto_send_enter);

        // Explicitly clearing (`None`) removes the secret from memory and SQLite.
        let mut cleared = state.settings_for_ipc();
        cleared.distiller.api_key = None;
        state.update_settings(cleared).await.unwrap();
        assert_eq!(state.settings().distiller.api_key, None);
        assert_eq!(state.settings_for_ipc().distiller.api_key, None);
    }

    #[tokio::test]
    async fn bloat_threshold_update_recomputes_persisted_session_and_live_snapshot_status() {
        let store = GraftStore::open_in_memory().unwrap();
        let ws = store
            .get_or_create_workspace("/tmp/graft-bloat-test", Some("bloat"))
            .unwrap();
        let sess = store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws.id.clone()),
                topic_id: None,
                tool: ToolKind::Antigravity,
                external_session_id: Some("conv-bloat".to_string()),
                log_path: "/tmp/bloat/transcript.jsonl".to_string(),
                cwd: Some(ws.root_path.clone()),
                input_tokens: 90_000,
                output_tokens: 1_000,
                cached_tokens: 10_000,
                total_tokens: 91_000,
                byte_offset: 500,
                line_cursor: 5,
                epoch: 0,
                is_active: true,
                last_event_at: None,
            })
            .unwrap();

        // Persist sidecar metadata with stale `Active` status (ratio = 90k / 200k = 0.45).
        save_session_meta(
            &store,
            &sess.id,
            &PersistedSessionMeta {
                context_limit: 200_000,
                context_limit_explicit: true,
                status: SessionHealthStatus::Active,
                usage_ratio: 0.45,
                model: Some("claude-sonnet-4".to_string()),
                uncached_input_tokens: 80_000,
                cwd_provenance: None,
            },
        )
        .unwrap();

        let state = AppState::from_store(store);

        // Lower bloat_threshold to 0.40 -> 0.45 >= 0.40 MUST report Bloated immediately!
        let mut s1 = state.settings_for_ipc();
        s1.bloat_threshold = 0.40;
        state.update_settings(s1).await.unwrap();
        let dash1 = state.build_dashboard_state_async().await.unwrap();
        assert_eq!(dash1.sessions[0].status, SessionHealthStatus::Bloated);
        assert_eq!(dash1.sessions[0].context_limit, 200_000);

        // Raise bloat_threshold to 0.60 -> 0.45 < 0.60 MUST report Active immediately!
        let mut s2 = state.settings_for_ipc();
        s2.bloat_threshold = 0.60;
        state.update_settings(s2).await.unwrap();
        let dash2 = state.build_dashboard_state_async().await.unwrap();
        assert_eq!(dash2.sessions[0].status, SessionHealthStatus::Active);

        // Live SessionSnapshot helper also recomputes status dynamically.
        let mut live = SessionSnapshot {
            session_id: sess.id,
            external_session_id: None,
            workspace_id: Some(ws.id),
            topic_id: None,
            source: AgentSource::Antigravity,
            tool: ToolKind::Antigravity,
            log_path: "/tmp/bloat/transcript.jsonl".to_string(),
            cwd: None,
            model: None,
            cursor_offset: 500,
            line_cursor: 5,
            last_input_tokens: 90_000,
            uncached_input_tokens: 80_000,
            cached_tokens: 10_000,
            last_output_tokens: 1_000,
            total_tokens: 91_000,
            context_limit: 200_000,
            usage_ratio: 0.45,
            status: SessionHealthStatus::Active,
            last_event_at: "2026-12-29T20:00:00.000000Z".to_string(),
        };
        apply_bloat_threshold_to_snapshot(&mut live, 0.40);
        assert_eq!(live.status, SessionHealthStatus::Bloated);
        apply_bloat_threshold_to_snapshot(&mut live, 0.60);
        assert_eq!(live.status, SessionHealthStatus::Active);
    }

    #[tokio::test]
    async fn proxy_port_change_while_stopped_updates_bind_addr_and_occupied_port_rolls_back() {
        let store = GraftStore::open_in_memory().unwrap();
        let state = AppState::from_store(store);

        let free_listener_1 = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let free_port_1 = free_listener_1.local_addr().unwrap().port();
        drop(free_listener_1);

        // (a) Changing proxy_port while proxy is STOPPED must immediately update bind_addr.
        let mut stopped_cfg = state.settings_for_ipc();
        stopped_cfg.proxy_port = free_port_1;
        state.update_settings(stopped_cfg).await.unwrap();
        let status_stopped = state.proxy_status_async().await;
        assert!(!status_stopped.telemetry.running);
        assert_eq!(
            status_stopped.telemetry.bind_addr,
            format!("127.0.0.1:{free_port_1}")
        );

        // Start proxy cleanly on free_port_1.
        let started = state.start_proxy().await.unwrap();
        assert!(started.telemetry.running);
        assert_eq!(
            started.telemetry.bind_addr,
            format!("127.0.0.1:{free_port_1}")
        );

        // Hold an occupied loopback port to simulate port conflict.
        let occupied = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let occupied_port = occupied.local_addr().unwrap().port();

        // (b) Changing proxy_port to an occupied port MUST fail cleanly without killing the
        // healthy running proxy OR corrupting AppState / SQLite settings.
        let mut conflict_cfg = state.settings_for_ipc();
        conflict_cfg.proxy_port = occupied_port;
        let err = state.update_settings(conflict_cfg).await.unwrap_err();
        assert!(err.contains("unavailable") || err.contains("failed"));

        let after_fail = state.proxy_status_async().await;
        assert!(after_fail.telemetry.running, "previous proxy must remain running");
        assert_eq!(
            after_fail.telemetry.bind_addr,
            format!("127.0.0.1:{free_port_1}")
        );
        assert_eq!(state.settings().proxy_port, free_port_1);
        let db_settings: AppSettings = state
            .with_store(|s| {
                s.get_setting_json(KV_SETTINGS_KEY)
                    .map_err(|e| e.to_string())?
                    .ok_or_else(|| "missing".to_string())
            })
            .unwrap();
        assert_eq!(db_settings.proxy_port, free_port_1);

        drop(occupied);

        // Manual fold & clean shutdown verify end-to-end health.
        state.proxy_telemetry().trigger_manual_fold();
        assert!(state.proxy_status_async().await.manual_fold_pending);
        let stopped = state.stop_proxy().await.unwrap();
        assert!(!stopped.telemetry.running);
    }

    #[tokio::test]
    async fn session_watcher_starts_cleanly_inside_spawn_blocking() {
        let store = GraftStore::open_in_memory().unwrap();
        let state = AppState::from_store(store);
        let store_arc = state.store_arc();
        let cfg = WatcherConfig {
            roots: Vec::new(),
            scan_on_start: false,
            ..WatcherConfig::default()
        };
        let watcher = tokio::task::spawn_blocking(move || {
            SessionWatcher::start_with_store(store_arc, cfg)
        })
        .await
        .unwrap()
        .unwrap();
        watcher.shutdown().await;
    }

    #[tokio::test]
    async fn concurrent_stop_and_start_proxy_never_eaddrinuse_or_corrupts_running_flag() {
        let store = GraftStore::open_in_memory().unwrap();
        let state = Arc::new(AppState::from_store(store));

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let mut cfg = state.settings_for_ipc();
        cfg.proxy_port = port;
        state.update_settings(cfg).await.unwrap();

        for _ in 0..5 {
            state.start_proxy().await.unwrap();

            let s1 = Arc::clone(&state);
            let s2 = Arc::clone(&state);
            let stop_task = tokio::spawn(async move { s1.stop_proxy().await });
            tokio::task::yield_now().await;
            let start_task = tokio::spawn(async move { s2.start_proxy().await });

            let (stop_res, start_res) = tokio::join!(stop_task, start_task);
            stop_res.unwrap().unwrap();
            start_res.unwrap().unwrap();

            // Guarantee final desired state is consistently running after start.
            let ensured = state.start_proxy().await.unwrap();
            assert!(
                ensured.telemetry.running,
                "telemetry.running must remain true after serialized stop/start"
            );
            assert_eq!(ensured.telemetry.bind_addr, format!("127.0.0.1:{port}"));
        }

        state.stop_proxy().await.unwrap();
    }

    #[tokio::test]
    async fn sawtooth_config_persists_across_restart_preserves_workspace_and_serializes_with_settings() {
        let tmp = std::env::temp_dir().join(format!("graft-sawtooth-sync-{}", uuid::Uuid::new_v4()));
        let db_path = tmp.join("graft.db");

        {
            let store = GraftStore::open(&db_path).unwrap();
            let ws = store
                .get_or_create_workspace("/tmp/graft-sawtooth-ws", Some("ws"))
                .unwrap();
            let state = AppState::from_store(store);
            state.set_active_workspace_async(ws.id.clone()).await.unwrap();

            // 1. Set an initial custom upstream via update_settings.
            let mut s = state.settings_for_ipc();
            s.custom_openai_upstream_url = Some("https://old-relay.example.com/v1".to_string());
            state.update_settings(s).await.unwrap();
            assert_eq!(
                state.proxy_telemetry().config().openai_upstream_base_url,
                "https://old-relay.example.com/v1"
            );

            // 2. Override upstream via update_sawtooth_config_async with active_workspace_path: None.
            let mut sc = state.proxy_telemetry().config();
            sc.openai_upstream_base_url = "https://new-relay.example.com/v1".to_string();
            sc.active_workspace_path = None;
            let (updated, settings_changed) = state.update_sawtooth_config_async(sc).await.unwrap();
            assert!(
                settings_changed,
                "changing openai_upstream_base_url must signal settings_changed=true"
            );
            assert_eq!(
                updated.openai_upstream_base_url,
                "https://new-relay.example.com/v1"
            );
            assert_eq!(
                updated.active_workspace_path.as_deref(),
                Some(ws.root_path.as_str()),
                "active_workspace_path must stay preserved when caller omits it"
            );

            // Editing a non-upstream SawtoothConfig field must NOT report settings_changed.
            let mut threshold_only = updated.clone();
            threshold_only.fold_threshold_tokens = 60_000;
            let (updated2, settings_changed2) = state
                .update_sawtooth_config_async(threshold_only)
                .await
                .unwrap();
            assert!(!settings_changed2);
            assert_eq!(updated2.fold_threshold_tokens, 60_000);

            // 3. Concurrent update_sawtooth_config + update_settings trying to create a self-loop
            // on port 7791 MUST be serialized so a self-looping (port, upstream) pair never lands.
            let state_arc = Arc::new(state);
            let s_a = Arc::clone(&state_arc);
            let s_b = Arc::clone(&state_arc);

            let t_port = tokio::spawn(async move {
                let mut settings = s_a.settings_for_ipc();
                settings.proxy_port = 7791;
                s_a.update_settings(settings).await
            });
            let t_upstream = tokio::spawn(async move {
                let mut saw = s_b.proxy_telemetry().config();
                saw.openai_upstream_base_url = "http://127.0.0.1:7791/v1".to_string();
                s_b.update_sawtooth_config_async(saw).await
            });

            let (r_port, r_up) = tokio::join!(t_port, t_upstream);
            let _ = r_port.unwrap();
            let _ = r_up.unwrap();
            // Whichever ran second MUST have rejected the conflicting self-loop!
            let final_port = state_arc.settings().proxy_port;
            let final_upstream = state_arc.proxy_telemetry().config().openai_upstream_base_url;
            assert!(
                !is_self_loop_url(&final_upstream, loopback_addr(final_port)),
                "serialized settings & sawtooth updates must NEVER leave a self-loop: port={final_port}, upstream={final_upstream}"
            );

            // Restore clean non-looping URL for restart persistence check.
            let mut restore_sc = state_arc.proxy_telemetry().config();
            restore_sc.openai_upstream_base_url = "https://final-relay.example.com/v1".to_string();
            let (_, changed) = state_arc
                .update_sawtooth_config_async(restore_sc)
                .await
                .unwrap();
            assert!(changed);
        }

        // 4. Reopen AppState from the same SQLite DB file: MUST retain `final-relay.example.com`,
        // NOT revert to `old-relay.example.com`!
        let reopened_store = GraftStore::open(&db_path).unwrap();
        let reopened = AppState::from_store(reopened_store);
        assert_eq!(
            reopened.proxy_telemetry().config().openai_upstream_base_url,
            "https://final-relay.example.com/v1"
        );
        assert_eq!(
            reopened.settings().custom_openai_upstream_url.as_deref(),
            Some("https://final-relay.example.com/v1")
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn watcher_timestamp_sync_compares_rfc3339_chronologically_across_precisions_and_offsets() {
        let store = GraftStore::open_in_memory().unwrap();
        let ws_a = store
            .get_or_create_workspace("/tmp/graft-ts-a", Some("ts-a"))
            .unwrap();
        let ws_b = store
            .get_or_create_workspace("/tmp/graft-ts-b", Some("ts-b"))
            .unwrap();
        let ws_c = store
            .get_or_create_workspace("/tmp/graft-ts-c", Some("ts-c"))
            .unwrap();
        let state = AppState::from_store(store);

        let make_snap = |ws: &Workspace, ts: &str| SessionSnapshot {
            session_id: format!("s-{}", ws.name),
            external_session_id: None,
            workspace_id: Some(ws.id.clone()),
            topic_id: None,
            source: AgentSource::Antigravity,
            tool: ToolKind::Antigravity,
            log_path: format!("/tmp/{}.jsonl", ws.name),
            cwd: Some(ws.root_path.clone()),
            model: None,
            cursor_offset: 10,
            line_cursor: 1,
            last_input_tokens: 1_000,
            uncached_input_tokens: 1_000,
            cached_tokens: 0,
            last_output_tokens: 100,
            total_tokens: 1_100,
            context_limit: 200_000,
            usage_ratio: 0.005,
            status: SessionHealthStatus::Active,
            last_event_at: ts.to_string(),
        };

        // Start at 10:00:00.500000Z (microseconds).
        state
            .sync_active_workspace_from_watcher_async(&make_snap(
                &ws_a,
                "2026-12-29T10:00:00.500000Z",
            ))
            .await;
        assert_eq!(
            state.proxy_telemetry().config().active_workspace_path.as_deref(),
            Some(ws_a.root_path.as_str())
        );

        // Older whole-second "10:00:00Z" (ASCII 'Z' > '.'!) MUST NOT override 10:00:00.500000Z!
        state
            .sync_active_workspace_from_watcher_async(&make_snap(&ws_b, "2026-12-29T10:00:00Z"))
            .await;
        assert_eq!(
            state.proxy_telemetry().config().active_workspace_path.as_deref(),
            Some(ws_a.root_path.as_str())
        );

        // Older +08:00 timestamp (18:00:00+08:00 == 10:00:00Z < 10:00:00.500000Z) MUST NOT override!
        state
            .sync_active_workspace_from_watcher_async(&make_snap(
                &ws_b,
                "2026-12-29T18:00:00+08:00",
            ))
            .await;
        assert_eq!(
            state.proxy_telemetry().config().active_workspace_path.as_deref(),
            Some(ws_a.root_path.as_str())
        );

        // Newer millisecond timestamp "10:00:00.900Z" MUST update workspace to ws_b!
        state
            .sync_active_workspace_from_watcher_async(&make_snap(
                &ws_b,
                "2026-12-29T10:00:00.900Z",
            ))
            .await;
        assert_eq!(
            state.proxy_telemetry().config().active_workspace_path.as_deref(),
            Some(ws_b.root_path.as_str())
        );

        // Newer +08:00 timestamp (18:00:01+08:00 == 10:00:01Z > 10:00:00.900Z) MUST update to ws_c!
        state
            .sync_active_workspace_from_watcher_async(&make_snap(
                &ws_c,
                "2026-12-29T18:00:01+08:00",
            ))
            .await;
        assert_eq!(
            state.proxy_telemetry().config().active_workspace_path.as_deref(),
            Some(ws_c.root_path.as_str())
        );
    }

    #[tokio::test]
    async fn concurrent_port_change_while_stopped_and_start_proxy_never_binds_stale_port() {
        let store = GraftStore::open_in_memory().unwrap();
        let state = Arc::new(AppState::from_store(store));

        for _ in 0..8 {
            let l_a = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let port_a = l_a.local_addr().unwrap().port();
            let l_b = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let port_b = l_b.local_addr().unwrap().port();
            drop(l_a);
            drop(l_b);

            // Park proxy stopped on port_a.
            let mut cfg_a = state.settings_for_ipc();
            cfg_a.proxy_port = port_a;
            state.update_settings(cfg_a).await.unwrap();
            assert!(!state.proxy_telemetry().snapshot().running);

            // Concurrently change port_a -> port_b AND call start_proxy().
            let s1 = Arc::clone(&state);
            let s2 = Arc::clone(&state);
            let t_update = tokio::spawn(async move {
                let mut cfg_b = s1.settings_for_ipc();
                cfg_b.proxy_port = port_b;
                s1.update_settings(cfg_b).await
            });
            let t_start = tokio::spawn(async move { s2.start_proxy().await });

            let (res_update, res_start) = tokio::join!(t_update, t_start);
            res_update.unwrap().unwrap();
            res_start.unwrap().unwrap();

            // Regardless of which task acquired `proxy_handle` first, once both finish the
            // running proxy MUST be bound on `port_b`, matching `settings.proxy_port`.
            let status = state.proxy_status_async().await;
            assert!(status.telemetry.running);
            assert_eq!(state.settings().proxy_port, port_b);
            assert_eq!(
                status.telemetry.bind_addr,
                format!("127.0.0.1:{port_b}"),
                "running proxy bind_addr must NEVER remain stuck on stale port {port_a}"
            );

            state.stop_proxy().await.unwrap();
        }
    }

    #[tokio::test]
    async fn sawtooth_upstream_change_updates_redacted_ipc_settings_without_leaking_secret() {
        let store = GraftStore::open_in_memory().unwrap();
        let state = AppState::from_store(store);

        let mut init = state.settings_for_ipc();
        init.distiller.api_key = Some("sk-keep-secret-777".to_string());
        state.update_settings(init).await.unwrap();

        let mut sc = state.proxy_telemetry().config();
        sc.openai_upstream_base_url = "https://sawtooth-relay.example.com/v1".to_string();
        let (_, settings_changed) = state.update_sawtooth_config_async(sc).await.unwrap();
        assert!(settings_changed);

        // Redacted IPC settings payload (emitted over graft://settings-updated) reflects the
        // synced upstream URL while keeping distiller.api_key strictly "[REDACTED]".
        let ipc_settings = state.settings_for_ipc();
        assert_eq!(
            ipc_settings.custom_openai_upstream_url.as_deref(),
            Some("https://sawtooth-relay.example.com/v1")
        );
        assert_eq!(
            ipc_settings.distiller.api_key.as_deref(),
            Some(REDACTED_SECRET_SENTINEL)
        );

        // Saving an unrelated toggle with that hydrated IPC settings preserves BOTH the
        // upstream URL and the real stored distiller secret.
        let mut toggle = ipc_settings;
        toggle.auto_send_enter = true;
        state.update_settings(toggle).await.unwrap();
        assert_eq!(
            state.proxy_telemetry().config().openai_upstream_base_url,
            "https://sawtooth-relay.example.com/v1"
        );
        assert_eq!(
            state.settings().distiller.api_key.as_deref(),
            Some("sk-keep-secret-777")
        );
    }
}
