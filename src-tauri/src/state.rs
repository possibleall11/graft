//! Application state, persisted `AppSettings` (with redacted secret `Debug` & IPC),
//! and live background orchestration for `SessionWatcher` and `ProxyServer`.
//!
//! Lock ordering invariant (strictly observed across all methods to prevent deadlocks):
//! 1. `settings_update_lock` (`tokio::sync::Mutex`)
//! 2. `proxy_handle` (`tokio::sync::Mutex`)
//! 3. `routing_lock` (`tokio::sync::Mutex`)
//! 4. Short non-blocking `std::sync::Mutex` / `RwLock` leaf locks (`watcher` before `settings`;
//!    `active_workspace_id`, `auto_follow`, `in_flight_backfills`, `in_flight_translations`,
//!    `in_flight_bg_keys`, `background_tasks`, `manual_translation_gate`) — NEVER held across
//!    `.await` or nested with `store`
//! 5. `store` (`std::sync::Mutex<GraftStore>`) — NEVER held across `.await`; always accessed
//!    via `with_store_blocking` (`tokio::task::spawn_blocking`) from async/UI paths.

use std::cmp::Ordering as CmpOrdering;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::net::SocketAddr;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use chrono::{DateTime, Utc};
use graft_core::config_bridge::{detect_default_codex_upstream, CodexUpstreamInfo};
use graft_core::{
    canonicalize_workspace_path, normalize_lang_code, ClearAutoNodesOutcome, GraftStore, Node,
    NodeTranslation, Session, ToolKind, Topic, TopicGraph, TopicStatus, UpsertSessionInput,
    Workspace, DEFAULT_BRIEF_TOKEN_BUDGET,
};
use graft_proxy::{
    build_upstream_url, is_self_loop_url, GraftStoreBriefProvider, ProxyEvent, ProxyHandle,
    ProxyServer, ProxyServerConfig, ProxyTelemetry, ProxyTelemetryState, SawtoothConfig,
    DEFAULT_ANTHROPIC_UPSTREAM_BASE_URL, DEFAULT_OPENAI_UPSTREAM_BASE_URL, MAX_REQUEST_BODY_BYTES,
};
use graft_watcher::{
    compute_session_status, default_watch_roots, detect_local_cli_distillers,
    distill_session_backfill, infer_context_limit, load_session_meta, resolve_display_language,
    save_session_meta, translate_topic_nodes, AgentSource, CliDistillerStatus, CwdProvenance,
    DistillApplyStats, DistillCompletedEvent, Distiller, DistillerConfig, DistillerProvider,
    PersistedSessionMeta, SessionHealthStatus, SessionSnapshot, SessionWatcher, TranslateStats,
    WatcherConfig, WatcherEvent, DEFAULT_BLOAT_THRESHOLD,
};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager};
use tokio::net::TcpListener;
use tokio::sync::{broadcast, watch, Mutex as AsyncMutex, Notify, OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinHandle;
use tracing::{info, warn};

use crate::handoff::{is_accessibility_trusted, validate_allowlisted_app_name};
use crate::office::{
    build_office_rooms, classify_session_liveness, compare_active_session_views,
    extract_topic_office_summary, SubagentDiscoveryCache, TopicOfficeSummary,
};
pub use crate::office::{OfficeRoomView, SessionLiveness, SubagentActivityView, SubagentStatus};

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

/// Default maximum recent turns distilled by 1-click session backfill (`distill_session_now`).
pub const DEFAULT_BACKFILL_MAX_TURNS: usize = 24;

/// Maximum concurrent background auto-translation tasks permitted globally across all topics.
pub const MAX_CONCURRENT_BACKGROUND_TRANSLATIONS: usize = 2;

/// Redacted sentinel returned over IPC & events instead of raw `distiller.api_key`.
pub const REDACTED_SECRET_SENTINEL: &str = "[REDACTED]";

const KV_SETTINGS_KEY: &str = "app.settings";
const KV_SAWTOOTH_KEY: &str = "app.sawtooth_config";
const KV_ACTIVE_WORKSPACE_KEY: &str = "app.active_workspace_id";

/// Generous cap on active/recent sessions hydrated into `DashboardState` so simultaneous
/// multi-window Antigravity, Codex, and Claude Code sessions remain visible across workspaces.
pub const MAX_DASHBOARD_SESSIONS: usize = 50;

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
    /// When `true` (default), live coding-agent turns automatically switch the active
    /// workspace & topic in Graft's sidebar/pill; when `false`, pin mode keeps the user's
    /// current selection untouched.
    #[serde(default = "default_true")]
    pub auto_follow_active_session: bool,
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
    /// Preferred display language for UI & reasoning graph display translations.
    /// `None` (or `"auto"` on input) follows the host system locale; explicit codes
    /// (e.g. `"zh-CN"`, `"zh-TW"`, `"en"`, `"ja-JP"`) are normalized via `normalize_lang_code`.
    #[serde(default)]
    pub display_language: Option<String>,
    /// Background debounced incremental graph distiller configuration.
    #[serde(default)]
    pub distiller: DistillerConfig,
}

fn default_true() -> bool {
    true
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
            auto_follow_active_session: true,
            antigravity_app_name: None,
            default_brief_token_budget: DEFAULT_BRIEF_TOKEN_BUDGET,
            bloat_threshold: DEFAULT_BLOAT_THRESHOLD,
            custom_openai_upstream_url: None,
            custom_anthropic_upstream_url: None,
            display_language: None,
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
            .field(
                "auto_follow_active_session",
                &self.auto_follow_active_session,
            )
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
            .field("display_language", &self.display_language)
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

        self.display_language =
            normalize_optional_display_language("display_language", self.display_language)?;

        // Normalize distiller secret, CLI binary path, model, & URL fields cleanly.
        if self.distiller.base_url.contains('\0') {
            return Err("distiller.base_url must not contain NUL bytes".to_string());
        }
        if self.distiller.base_url.chars().any(|c| c.is_control()) {
            return Err("distiller.base_url must not contain control characters".to_string());
        }
        self.distiller.base_url = self.distiller.base_url.trim().to_string();
        if !self.distiller.base_url.is_empty() && !is_http_or_https_url(&self.distiller.base_url) {
            return Err(
                "distiller.base_url must be empty or start with `http://` or `https://`"
                    .to_string(),
            );
        }
        if self.distiller.model.contains('\0') {
            return Err("distiller.model must not contain NUL bytes".to_string());
        }
        if self.distiller.model.chars().any(|c| c.is_control()) {
            return Err("distiller.model must not contain control characters".to_string());
        }
        self.distiller.model = self.distiller.model.trim().to_string();
        if self.distiller.provider.is_cli()
            && !self.distiller.model.is_empty()
            && (self.distiller.model.starts_with('-')
                || self.distiller.model.chars().any(|c| c.is_whitespace()))
        {
            return Err(
                "distiller.model for CLI providers must not start with '-' or contain whitespace"
                    .to_string(),
            );
        }
        self.distiller.cli_path = match self.distiller.cli_path {
            Some(raw) => normalize_distiller_cli_path_syntax(&raw)?,
            None => None,
        };
        self.distiller.api_key = self
            .distiller
            .api_key
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty());
        // Always synchronize `distiller.display_language` with `AppSettings.display_language`
        // so live distillation and UI display language never diverge.
        self.distiller.display_language = self.display_language.clone();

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

/// Multi-workspace active session view enriched with resolved workspace/topic labels,
/// shared-topic collaborator counts, context window telemetry, liveness tier, and
/// read-only discovered subagents.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActiveSessionView {
    pub session: Session,
    pub workspace_name: Option<String>,
    pub topic_title: Option<String>,
    pub topic_archived: bool,
    pub shared_topic_session_count: usize,
    pub context_limit: u64,
    pub usage_ratio: f64,
    pub status: SessionHealthStatus,
    pub model: Option<String>,
    pub uncached_input_tokens: u64,
    pub liveness: SessionLiveness,
    pub live_shared_topic_session_count: usize,
    pub subagents: Vec<SubagentActivityView>,
}

/// Unified dashboard hydration payload returned by `get_dashboard_state()`.
#[derive(Debug, Clone, Serialize)]
pub struct DashboardState {
    pub workspaces: Vec<Workspace>,
    pub active_workspace_id: Option<String>,
    pub topics: Vec<Topic>,
    pub active_topic_id: Option<String>,
    pub graph: Option<TopicGraph>,
    pub global_redlines: Vec<Node>,
    pub sessions: Vec<SessionView>,
    pub active_session_views: Vec<ActiveSessionView>,
    pub office_rooms: Vec<OfficeRoomView>,
    pub proxy_telemetry: ProxyTelemetry,
    pub sawtooth_config: SawtoothConfig,
    pub settings: AppSettings,
    pub accessibility_granted: bool,
    pub cli_distillers: Vec<CliDistillerStatus>,
    /// Resolved concrete display language (e.g. `"zh-CN"`, `"zh-TW"`, `"en"`, `"ja-JP"`).
    pub display_language: String,
    /// Hash-fresh cached display translations for the active topic + active workspace global redlines.
    pub translations: HashMap<String, NodeTranslation>,
}

/// Complete outcome of executing a topic display-translation run, including metadata
/// needed to emit `graft://graph-updated` when `stats.translated > 0`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranslateTopicOutcome {
    pub workspace_id: String,
    pub topic_id: String,
    pub topic_revision: Option<i64>,
    pub stats: TranslateStats,
}

/// Result of `AppState::update_settings_with_meta`, atomically reporting whether
/// `display_language` changed under `settings_update_lock`.
#[derive(Debug, Clone)]
pub struct SettingsUpdateOutcome {
    pub settings: AppSettings,
    pub display_language_changed: bool,
}

/// Result payload returned by the `distill_session_now` 1-click backfill IPC command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistillBackfillResult {
    pub workspace_id: String,
    pub topic_id: String,
    pub log_path: String,
    pub applied: bool,
    pub stats: DistillApplyStats,
    pub message: String,
}

/// Complete outcome of executing a 1-click session backfill, including event payloads
/// ready for Tauri broadcast to both `"main"` and `"pill"` windows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackfillExecutionOutcome {
    pub result: DistillBackfillResult,
    pub completed_event: Option<DistillCompletedEvent>,
    pub topic_revision: Option<i64>,
}

/// Construct smart first-run default `AppSettings` when no settings exist yet in SQLite.
///
/// Selection priority:
/// 1. `DistillerProvider::GeminiCli` when installed (`enabled = true`, `model = ""`, `cli_path = binary_path`)
/// 2. `DistillerProvider::AgyCli` when installed (`enabled = true`, `model = ""`, `cli_path = binary_path`)
/// 3. Safe zero-error fallback (`enabled = false`) when neither CLI is installed.
pub fn resolve_first_run_settings(detected_clis: &[CliDistillerStatus]) -> AppSettings {
    let mut settings = AppSettings::default();
    let preferred = detected_clis
        .iter()
        .find(|cli| cli.provider == DistillerProvider::GeminiCli && cli.installed)
        .or_else(|| {
            detected_clis
                .iter()
                .find(|cli| cli.provider == DistillerProvider::AgyCli && cli.installed)
        });

    if let Some(cli) = preferred {
        settings.distiller.enabled = true;
        settings.distiller.provider = cli.provider;
        settings.distiller.model.clear();
        settings.distiller.cli_path = cli
            .binary_path
            .as_deref()
            .and_then(|p| normalize_distiller_cli_path_syntax(p).ok().flatten());
    }

    // Fresh starts default to following the host system locale (`None` = auto),
    // synchronized into `distiller.display_language` so first-run distillation immediately
    // resolves to the system language via `resolve_display_language(None)`.
    settings.display_language = None;
    settings.distiller.display_language = settings.display_language.clone();

    settings
}

/// Payload emitted over `graft://graph-updated` so both `"main"` and `"pill"` refresh cleanly.
///
/// Auto-follow switches (`reason == "auto_follow_session"`) populate the optional previous/target
/// routing metadata so the UI can show a subtle switch toast with a 1-click "切回" action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphUpdatedEvent {
    pub workspace_id: Option<String>,
    pub topic_id: Option<String>,
    pub revision: Option<i64>,
    pub reason: String,
    #[serde(default)]
    pub previous_workspace_id: Option<String>,
    #[serde(default)]
    pub previous_topic_id: Option<String>,
    #[serde(default)]
    pub workspace_name: Option<String>,
    #[serde(default)]
    pub topic_title: Option<String>,
    #[serde(default)]
    pub source_tool: Option<ToolKind>,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub log_path: Option<String>,
}

impl GraphUpdatedEvent {
    pub fn basic(
        workspace_id: Option<String>,
        topic_id: Option<String>,
        revision: Option<i64>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            workspace_id,
            topic_id,
            revision,
            reason: reason.into(),
            previous_workspace_id: None,
            previous_topic_id: None,
            workspace_name: None,
            topic_title: None,
            source_tool: None,
            session_id: None,
            log_path: None,
        }
    }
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

/// Returns `true` when `raw` is a valid RFC 3339 timestamp with whole-second precision
/// (no fractional `.` digits in its time component, e.g. `"2026-12-30T04:05:22Z"` or
/// `"2026-12-30T12:05:22+08:00"` as written by Antigravity transcripts).
pub(crate) fn is_whole_second_rfc3339(raw: &str) -> bool {
    let trimmed = raw.trim();
    if parse_rfc3339_utc(trimmed).is_none() {
        return false;
    }
    trimmed
        .find(['T', 't', ' '])
        .is_some_and(|t_idx| !trimmed[t_idx..].contains('.'))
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

/// RAII guard tracking an in-flight `(canonical_log_path, topic_id)` backfill distillation
/// so rapid double-clicks never spawn duplicate CLI processes for the same session/topic.
pub(crate) struct BackfillFlightGuard {
    in_flight: Arc<Mutex<HashSet<(String, String)>>>,
    key: (String, String),
}

impl Drop for BackfillFlightGuard {
    fn drop(&mut self) {
        let mut guard = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        guard.remove(&self.key);
    }
}

/// RAII guard tracking an in-flight `(topic_id, normalized_lang)` display translation run
/// so rapid duplicate clicks or overlapping background triggers never spawn duplicate
/// concurrent CLI/LLM translation processes for the same topic and target language.
pub(crate) struct TranslationFlightGuard {
    in_flight: Arc<Mutex<HashSet<(String, String)>>>,
    key: (String, String),
}

impl Drop for TranslationFlightGuard {
    fn drop(&mut self) {
        let mut guard = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        guard.remove(&self.key);
    }
}

type BgFlightKey = (String, Option<String>);
type BgFlightKeySet = Arc<Mutex<HashSet<BgFlightKey>>>;

/// Synchronous pre-flight RAII guard tracking an active background translation trigger keyed
/// by `(topic_id, configured_display_language)` so rapid same-topic bursts are deduplicated
/// synchronously BEFORE acquiring a semaphore permit, spawning a Tokio task, or probing disk.
pub(crate) struct BgTopicFlightGuard {
    in_flight: BgFlightKeySet,
    key: BgFlightKey,
}

impl Drop for BgTopicFlightGuard {
    fn drop(&mut self) {
        let mut guard = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        guard.remove(&self.key);
    }
}

struct ManualTranslationGate {
    shutting_down: bool,
    active_count: usize,
}

/// RAII guard tracking an in-flight manual `translate_topic_async` execution so
/// `shutdown_services()` can block until every active manual translation future has
/// dropped (killing live CLI children via `kill_on_drop`, cleaning sandboxes, and
/// releasing `TranslationFlightGuard`).
struct ManualTranslationActivityGuard {
    gate: Arc<Mutex<ManualTranslationGate>>,
    drained: Arc<Notify>,
}

impl Drop for ManualTranslationActivityGuard {
    fn drop(&mut self) {
        let now_zero = {
            let mut g = self.gate.lock().unwrap_or_else(|e| e.into_inner());
            g.active_count = g.active_count.saturating_sub(1);
            g.active_count == 0
        };
        if now_zero {
            self.drained.notify_waiters();
        }
    }
}

const MAX_OBSERVED_LIVE_SESSIONS: usize = 512;

#[derive(Debug, Clone)]
struct ForegroundLiveSession {
    raw_log_path: String,
    session_id: String,
    workspace_id: String,
    topic_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ObservedLiveProgress {
    cursor_offset: u64,
    line_cursor: u64,
    event_ts: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Default)]
struct AutoFollowState {
    /// Timestamp of the latest live auto-follow event observed since startup or the
    /// latest manual switch (reset to `None` on manual switch so an earlier skewed
    /// future timestamp never poisons real-clock events after a manual switch).
    last_live_event_at: Option<DateTime<Utc>>,
    /// Wall-clock timestamp of the latest explicit manual workspace/topic switch.
    last_manual_switch_at: Option<DateTime<Utc>>,
    /// Per-session live progress watermark (`log_path -> (cursor_offset, line_cursor, event_ts)`)
    /// so exact/stale replayed snapshots (including pre-`切回` snapshots) are always rejected
    /// while unseen new progress (including same-second Antigravity turns) is accepted.
    observed_sessions: HashMap<String, ObservedLiveProgress>,
    /// Most-recently-followed live session (cleared on manual switch or pin mode so
    /// delayed `DistillCompleted` events from prior/background sessions never hijack).
    foreground_session: Option<ForegroundLiveSession>,
}

impl AutoFollowState {
    /// Returns `true` when `snapshot` represents unseen live progress for its session
    /// (new session, advanced `(cursor_offset, line_cursor)`, or strictly newer `event_ts`
    /// covering truncation/rotation).
    fn has_new_session_progress(
        &self,
        snapshot: &SessionSnapshot,
        event_ts: Option<DateTime<Utc>>,
    ) -> bool {
        let Some(prev) = self.observed_sessions.get(&snapshot.log_path) else {
            return true;
        };
        if snapshot.cursor_offset > prev.cursor_offset || snapshot.line_cursor > prev.line_cursor {
            return true;
        }
        match (prev.event_ts, event_ts) {
            (Some(p), Some(c)) => c > p,
            (None, Some(_)) => true,
            _ => false,
        }
    }

    /// Evaluate whether a live `SessionSnapshot` passes both manual-switch gating and
    /// chronological live-event ordering (accounting for whole-second Antigravity timestamps
    /// and per-session progress watermarks).
    fn should_accept_live_event(
        &self,
        snapshot: &SessionSnapshot,
        event_ts: Option<DateTime<Utc>>,
        is_whole_second: bool,
    ) -> bool {
        // 1. Always reject exact/stale replayed snapshots for an already-observed session.
        let has_new_progress = self.has_new_session_progress(snapshot, event_ts);
        if !has_new_progress {
            return false;
        }

        // 2. Gate against explicit manual switches (`last_manual_switch_at`).
        if let Some(manual_ts) = self.last_manual_switch_at {
            let Some(curr) = event_ts else {
                return false;
            };
            if is_whole_second {
                // Reject whole-second timestamps strictly in an earlier second; allow unseen
                // new progress within the exact same second (`curr <= manual_ts < curr + 1s`).
                if curr + chrono::Duration::seconds(1) <= manual_ts {
                    return false;
                }
            } else if curr <= manual_ts {
                return false;
            }
        }

        // 3. Enforce chronological ordering against prior live events since the last manual
        //    switch (`last_live_event_at`): reject `curr < prev`, allow `curr == prev` when
        //    genuine unseen progress occurred (different session or advanced cursor).
        if let Some(prev_live) = self.last_live_event_at {
            let Some(curr) = event_ts else {
                return false;
            };
            if curr < prev_live {
                return false;
            }
        }

        true
    }

    fn record_observed_session(
        &mut self,
        snapshot: &SessionSnapshot,
        event_ts: Option<DateTime<Utc>>,
    ) {
        if !self.observed_sessions.contains_key(&snapshot.log_path)
            && self.observed_sessions.len() >= MAX_OBSERVED_LIVE_SESSIONS
        {
            if let Some(oldest_key) = self
                .observed_sessions
                .iter()
                .min_by_key(|(_, obs)| obs.event_ts)
                .map(|(k, _)| k.clone())
            {
                self.observed_sessions.remove(&oldest_key);
            }
        }
        self.observed_sessions.insert(
            snapshot.log_path.clone(),
            ObservedLiveProgress {
                cursor_offset: snapshot.cursor_offset,
                line_cursor: snapshot.line_cursor,
                event_ts,
            },
        );
    }

    /// Monotonically advance a session's observed live watermark (e.g. on manual
    /// `rebind_session_topic`) so pre-rebind or ABA snapshots at or below the rebound
    /// cursor/timestamp are always rejected.
    fn advance_observed_session_watermark(
        &mut self,
        log_path: &str,
        cursor_offset: u64,
        line_cursor: u64,
        event_ts: Option<DateTime<Utc>>,
    ) {
        if let Some(existing) = self.observed_sessions.get_mut(log_path) {
            existing.cursor_offset = existing.cursor_offset.max(cursor_offset);
            existing.line_cursor = existing.line_cursor.max(line_cursor);
            existing.event_ts = match (existing.event_ts, event_ts) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            return;
        }
        if self.observed_sessions.len() >= MAX_OBSERVED_LIVE_SESSIONS {
            if let Some(oldest_key) = self
                .observed_sessions
                .iter()
                .min_by_key(|(_, obs)| obs.event_ts)
                .map(|(k, _)| k.clone())
            {
                self.observed_sessions.remove(&oldest_key);
            }
        }
        self.observed_sessions.insert(
            log_path.to_string(),
            ObservedLiveProgress {
                cursor_offset,
                line_cursor,
                event_ts,
            },
        );
    }
}

#[derive(Debug, Clone)]
struct PendingSessionRebind {
    /// Canonical path deduplication key (resolved off-thread before acquiring `self.watcher`)
    /// so repeated pre-startup rebinds across symlink/raw aliases collapse to the latest binding.
    dedup_key: String,
    log_path: PathBuf,
    workspace_id: String,
    topic_id: String,
}

struct WatcherSlot {
    watcher: Option<SessionWatcher>,
    fallback_workspace_path: Option<PathBuf>,
    pending_rebinds: Vec<PendingSessionRebind>,
}

/// Shared Tauri-managed application state coordinating SQLite storage, persisted settings,
/// `SessionWatcher`, `ProxyServer`, and graceful lifecycle shutdown.
pub struct AppState {
    store: Arc<Mutex<GraftStore>>,
    settings_update_lock: AsyncMutex<()>,
    routing_lock: AsyncMutex<()>,
    settings: RwLock<AppSettings>,
    active_workspace_id: RwLock<Option<String>>,
    auto_follow: RwLock<AutoFollowState>,
    in_flight_backfills: Arc<Mutex<HashSet<(String, String)>>>,
    in_flight_translations: Arc<Mutex<HashSet<(String, String)>>>,
    in_flight_bg_keys: BgFlightKeySet,
    background_translation_semaphore: Arc<Semaphore>,
    shutdown_tx: watch::Sender<bool>,
    background_tasks: Mutex<Vec<tauri::async_runtime::JoinHandle<()>>>,
    manual_translation_gate: Arc<Mutex<ManualTranslationGate>>,
    manual_translation_drained: Arc<Notify>,
    watcher: Mutex<WatcherSlot>,
    proxy_handle: AsyncMutex<Option<ProxyHandle>>,
    proxy_telemetry: Arc<ProxyTelemetryState>,
    subagent_cache: Arc<Mutex<SubagentDiscoveryCache>>,
    forwarder_tasks: AsyncMutex<Vec<JoinHandle<()>>>,
    quitting: AtomicBool,
    shutdown_complete: AtomicBool,
}

impl AppState {
    /// Initialize `AppState` using `open_store_from_env()`, real Codex upstream detection,
    /// and smart first-run local CLI distiller detection when no saved settings exist yet.
    pub fn new() -> anyhow::Result<Self> {
        let store = open_store_from_env()?;
        let detected_codex = detect_default_codex_upstream().ok();
        Ok(Self::from_store_with_detectors(
            store,
            detected_codex,
            detect_local_cli_distillers,
        ))
    }

    /// Initialize `AppState` over a caller-supplied `GraftStore` (hermetic for in-memory tests).
    pub fn from_store(store: GraftStore) -> Self {
        Self::from_store_with_detectors(store, None, Vec::new)
    }

    /// Initialize `AppState` over a caller-supplied `GraftStore` with a custom CLI detector
    /// closure (invoked ONLY on first run when `KV_SETTINGS_KEY` is absent in SQLite).
    pub fn from_store_with_cli_detector<F>(store: GraftStore, detect_clis: F) -> Self
    where
        F: FnOnce() -> Vec<CliDistillerStatus>,
    {
        Self::from_store_with_detectors(store, None, detect_clis)
    }

    fn from_store_with_detectors<F>(
        store: GraftStore,
        detected_codex: Option<CodexUpstreamInfo>,
        detect_clis: F,
    ) -> Self
    where
        F: FnOnce() -> Vec<CliDistillerStatus>,
    {
        let settings = match store.get_setting(KV_SETTINGS_KEY) {
            Ok(None) => {
                let detected_clis = detect_clis();
                resolve_first_run_settings(&detected_clis)
            }
            Ok(Some(raw)) => serde_json::from_str::<AppSettings>(&raw)
                .ok()
                .and_then(|s| s.validate_and_normalize().ok())
                .unwrap_or_default(),
            Err(err) => {
                warn!(
                    error = %err,
                    "failed to read persisted AppSettings from SQLite; falling back to defaults"
                );
                AppSettings::default()
            }
        };

        let saved_sawtooth = store
            .get_setting_json::<SawtoothConfig>(KV_SAWTOOTH_KEY)
            .ok()
            .flatten();

        let active_workspace_id = resolve_initial_active_workspace_id(&store);
        let initial_ws_path = active_workspace_id
            .as_deref()
            .and_then(|id| store.get_workspace(id).ok())
            .map(|ws| ws.root_path);
        let initial_fallback_ws_path = initial_ws_path
            .as_deref()
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .map(PathBuf::from);

        let sawtooth_cfg = resolve_initial_sawtooth_config(
            saved_sawtooth,
            &settings,
            detected_codex.as_ref(),
            initial_ws_path,
        );

        let bind_addr = loopback_addr(settings.proxy_port).to_string();
        let proxy_telemetry = Arc::new(ProxyTelemetryState::new(bind_addr, sawtooth_cfg));
        let (shutdown_tx, _) = watch::channel(false);

        Self {
            store: Arc::new(Mutex::new(store)),
            settings_update_lock: AsyncMutex::new(()),
            routing_lock: AsyncMutex::new(()),
            settings: RwLock::new(settings),
            active_workspace_id: RwLock::new(active_workspace_id),
            auto_follow: RwLock::new(AutoFollowState::default()),
            in_flight_backfills: Arc::new(Mutex::new(HashSet::new())),
            in_flight_translations: Arc::new(Mutex::new(HashSet::new())),
            in_flight_bg_keys: Arc::new(Mutex::new(HashSet::new())),
            background_translation_semaphore: Arc::new(Semaphore::new(
                MAX_CONCURRENT_BACKGROUND_TRANSLATIONS,
            )),
            shutdown_tx,
            background_tasks: Mutex::new(Vec::new()),
            manual_translation_gate: Arc::new(Mutex::new(ManualTranslationGate {
                shutting_down: false,
                active_count: 0,
            })),
            manual_translation_drained: Arc::new(Notify::new()),
            watcher: Mutex::new(WatcherSlot {
                watcher: None,
                fallback_workspace_path: initial_fallback_ws_path,
                pending_rebinds: Vec::new(),
            }),
            proxy_handle: AsyncMutex::new(None),
            proxy_telemetry,
            subagent_cache: Arc::new(Mutex::new(SubagentDiscoveryCache::new())),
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

    /// Update the live `SessionWatcher`'s fallback workspace path cleanly without holding
    /// locks across `.await`. Also records the desired path if the watcher has not finished
    /// starting yet so startup installs it without a race window.
    pub fn sync_watcher_fallback_workspace(&self, root_path: Option<PathBuf>) {
        let normalized = root_path.filter(|p| !p.to_string_lossy().trim().is_empty());
        let mut slot = self.watcher.lock().unwrap_or_else(|e| e.into_inner());
        slot.fallback_workspace_path = normalized.clone();
        if let Some(ref watcher) = slot.watcher {
            watcher.set_fallback_workspace_path(normalized);
        }
    }

    /// Synchronize a session's sticky `(workspace_id, topic_id)` binding with the running
    /// `SessionWatcher` without holding locks across `.await`. Queues the rebind deduplicated
    /// by canonical path if called before `SessionWatcher` finishes starting.
    pub fn rebind_watcher_session_binding(
        &self,
        log_path: &Path,
        workspace_id: String,
        topic_id: String,
    ) {
        // Resolve canonical dedup key BEFORE acquiring `self.watcher` so no disk I/O runs under lock.
        let dedup_key = canonicalize_workspace_path(log_path)
            .to_string_lossy()
            .to_string();
        self.rebind_watcher_session_binding_with_key(dedup_key, log_path, workspace_id, topic_id);
    }

    fn rebind_watcher_session_binding_with_key(
        &self,
        dedup_key: String,
        log_path: &Path,
        workspace_id: String,
        topic_id: String,
    ) {
        let mut slot = self.watcher.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref watcher) = slot.watcher {
            watcher.rebind_session_binding(log_path, workspace_id, topic_id);
        } else {
            // Collapse any prior raw/symlink/canonical aliases for the same session so
            // pre-startup drain never replays an obsolete binding ahead of the latest one.
            slot.pending_rebinds.retain(|e| e.dedup_key != dedup_key);
            slot.pending_rebinds.push(PendingSessionRebind {
                dedup_key,
                log_path: log_path.to_path_buf(),
                workspace_id,
                topic_id,
            });
        }
    }

    /// Snapshot the currently desired watcher fallback workspace path from `WatcherSlot`.
    pub(crate) fn current_watcher_fallback_workspace(&self) -> Option<PathBuf> {
        self.watcher
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .fallback_workspace_path
            .clone()
    }

    /// Install a started `SessionWatcher` into `AppState`, synchronizing the latest
    /// distiller config, fallback workspace path, and any pending manual rebinds.
    /// Reads `self.settings()` AFTER acquiring `self.watcher` (consistent with lock order
    /// `watcher` -> `settings`; `update_settings_with_meta` drops `settings` before locking
    /// `watcher`) to prevent a startup TOCTOU from applying a stale distiller config.
    /// Returns `Err(watcher)` if shutdown already began so the caller can await
    /// `watcher.shutdown().await` without holding any lock across `.await`.
    pub(crate) fn install_watcher(&self, watcher: SessionWatcher) -> Result<(), SessionWatcher> {
        let mut slot = self.watcher.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_quitting() {
            return Err(watcher);
        }
        let distiller_cfg = self.settings().distiller;
        watcher.update_distiller_config(distiller_cfg);
        watcher.set_fallback_workspace_path(slot.fallback_workspace_path.clone());
        for pending in slot.pending_rebinds.drain(..) {
            watcher.rebind_session_binding(
                &pending.log_path,
                pending.workspace_id,
                pending.topic_id,
            );
        }
        slot.watcher = Some(watcher);
        Ok(())
    }

    /// Stamp a manual workspace/topic selection so older or replayed watcher events and
    /// delayed `DistillCompleted` callbacks cannot hijack the user's explicit selection,
    /// without letting an earlier skewed future timestamp poison subsequent real-clock turns.
    fn record_manual_routing_switch(&self) {
        let now = Utc::now();
        let mut af = self.auto_follow.write().unwrap_or_else(|e| e.into_inner());
        af.last_manual_switch_at = Some(
            af.last_manual_switch_at
                .map_or(now, |prev| prev.max(now)),
        );
        af.last_live_event_at = None;
        af.foreground_session = None;
    }

    /// Explicitly switch the active workspace, persist it in `kv_settings` via
    /// `spawn_blocking`, and sync `active_workspace_path` into `ProxyTelemetryState`
    /// and the live `SessionWatcher`.
    pub async fn set_active_workspace_async(&self, workspace_id: String) -> Result<Workspace, String> {
        let _routing_guard = self.routing_lock.lock().await;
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

    /// Explicitly switch the active topic for `workspace_id` and stamp manual-switch
    /// monotonicity so pre-click live turns or delayed distill completions never revert it.
    pub async fn set_active_topic_async(
        &self,
        workspace_id: String,
        topic_id: String,
    ) -> Result<Workspace, String> {
        let _routing_guard = self.routing_lock.lock().await;
        let ws = self
            .with_store_blocking(move |store| {
                store
                    .set_active_topic(&workspace_id, &topic_id)
                    .map_err(|e| e.to_string())
            })
            .await?;

        self.record_manual_routing_switch();
        Ok(ws)
    }

    /// Explicitly create and activate a new topic in `workspace_id`, stamping manual-switch
    /// monotonicity so a concurrent stale watcher event cannot immediately bounce away.
    pub async fn create_topic_async(
        &self,
        workspace_id: String,
        title: String,
        summary: Option<String>,
    ) -> Result<Topic, String> {
        let _routing_guard = self.routing_lock.lock().await;
        let topic = self
            .with_store_blocking(move |store| {
                store
                    .create_topic(&workspace_id, &title, summary.as_deref().unwrap_or(""), true)
                    .map_err(|e| e.to_string())
            })
            .await?;

        self.record_manual_routing_switch();
        Ok(topic)
    }

    /// Manually rebind a tracked session (`log_path`) to another non-archived topic in
    /// `workspace_id`, persist sticky pin metadata across restarts, and immediately sync
    /// the live `SessionWatcher`.
    pub async fn rebind_session_topic_async(
        &self,
        log_path: String,
        workspace_id: String,
        topic_id: String,
    ) -> Result<(Session, Option<i64>), String> {
        let clean_log_path = validate_explicit_log_path(&log_path)?;
        let clean_workspace_id = normalize_optional_id_arg("workspace_id", Some(workspace_id))?
            .ok_or_else(|| "workspace_id cannot be empty".to_string())?;
        let clean_topic_id = normalize_optional_id_arg("topic_id", Some(topic_id))?
            .ok_or_else(|| "topic_id cannot be empty".to_string())?;

        let _routing_guard = self.routing_lock.lock().await;
        let bloat_threshold = self.settings().bloat_threshold;
        let log_for_db = clean_log_path.clone();
        let ws_for_db = clean_workspace_id.clone();
        let tid_for_db = clean_topic_id.clone();

        let (updated, topic_revision, canonical_dedup_key) = self
            .with_store_blocking(move |store| {
                // Capture prior workspace before rebinding so cross-workspace rebinds
                // cleanly sync `sessions.cwd` and downgrade stale `BriefHeader` provenance.
                let prev_workspace_id = lookup_session_by_path_flexible(store, &log_for_db)
                    .and_then(|s| s.workspace_id);

                let mut updated = store
                    .rebind_session_topic(&log_for_db, &ws_for_db, &tid_for_db)
                    .map_err(|e| e.to_string())?;
                let target_ws = store.get_workspace(&ws_for_db).map_err(|e| e.to_string())?;

                let ws_changed = prev_workspace_id.as_deref() != Some(ws_for_db.as_str());
                let cwd_resolves_to_target = updated
                    .cwd
                    .as_deref()
                    .map(str::trim)
                    .filter(|c| !c.is_empty())
                    .and_then(|c| store.find_workspace_for_path(c).ok().flatten())
                    .is_some_and(|w| w.id == target_ws.id);

                if ws_changed || !cwd_resolves_to_target {
                    updated = store
                        .upsert_session(UpsertSessionInput {
                            workspace_id: Some(ws_for_db.clone()),
                            topic_id: Some(tid_for_db.clone()),
                            tool: updated.tool,
                            external_session_id: updated.external_session_id.clone(),
                            log_path: updated.log_path.clone(),
                            cwd: Some(target_ws.root_path.clone()),
                            input_tokens: updated.input_tokens,
                            output_tokens: updated.output_tokens,
                            cached_tokens: updated.cached_tokens,
                            total_tokens: updated.total_tokens,
                            byte_offset: updated.byte_offset,
                            line_cursor: updated.line_cursor,
                            epoch: updated.epoch,
                            is_active: updated.is_active,
                            last_event_at: Some(updated.last_event_at.clone()),
                        })
                        .map_err(|e| e.to_string())?;
                }

                // Persist sticky manual-override flags in sidecar metadata so an app restart
                // before the session's next turn preserves the manual rebind (and downgrades
                // stale `BriefHeader` provenance on cross-workspace rebinds to match watcher).
                let updated_meta = if let Ok(Some(mut meta)) = load_session_meta(store, &updated.id)
                {
                    meta.topic_routed = true;
                    meta.manual_workspace_pinned = true;
                    if ws_changed
                        || !cwd_resolves_to_target
                        || meta
                            .cwd_provenance
                            .is_none_or(|p| p <= CwdProvenance::Mapped)
                    {
                        meta.cwd_provenance = Some(CwdProvenance::Mapped);
                    }
                    meta
                } else {
                    let source = AgentSource::from_tool_kind(updated.tool)
                        .unwrap_or(AgentSource::Antigravity);
                    let context_limit = infer_context_limit(source, None);
                    let input_tokens = updated.input_tokens.max(0) as u64;
                    let cached_tokens = updated.cached_tokens.max(0) as u64;
                    let usage_ratio = if context_limit > 0 {
                        input_tokens as f64 / context_limit as f64
                    } else {
                        0.0
                    };
                    PersistedSessionMeta {
                        context_limit,
                        context_limit_explicit: false,
                        status: compute_session_status(
                            input_tokens,
                            context_limit,
                            bloat_threshold,
                        ),
                        usage_ratio,
                        model: None,
                        uncached_input_tokens: input_tokens.saturating_sub(cached_tokens),
                        cwd_provenance: Some(CwdProvenance::Mapped),
                        topic_routed: true,
                        manual_workspace_pinned: true,
                    }
                };
                if let Err(err) = save_session_meta(store, &updated.id, &updated_meta) {
                    warn!(
                        session_id = %updated.id,
                        error = %err,
                        "failed to persist manual rebind sidecar metadata"
                    );
                }

                let rev = store.get_topic(&tid_for_db).ok().map(|t| t.revision);
                let canon_key = canonicalize_workspace_path(&updated.log_path)
                    .to_string_lossy()
                    .to_string();
                Ok((updated, rev, canon_key))
            })
            .await?;

        // Sync watcher using the off-thread canonical dedup key so pre-startup symlink/raw
        // aliases collapse to a single entry (zero disk I/O under `self.watcher` mutex).
        {
            let mut slot = self.watcher.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref watcher) = slot.watcher {
                watcher.rebind_session_binding(
                    Path::new(&updated.log_path),
                    clean_workspace_id.clone(),
                    clean_topic_id.clone(),
                );
                if clean_log_path != updated.log_path {
                    watcher.rebind_session_binding(
                        Path::new(&clean_log_path),
                        clean_workspace_id.clone(),
                        clean_topic_id.clone(),
                    );
                }
            } else {
                slot.pending_rebinds
                    .retain(|e| e.dedup_key != canonical_dedup_key);
                slot.pending_rebinds.push(PendingSessionRebind {
                    dedup_key: canonical_dedup_key,
                    log_path: PathBuf::from(&updated.log_path),
                    workspace_id: clean_workspace_id.clone(),
                    topic_id: clean_topic_id.clone(),
                });
            }
        }

        // Advance per-session watermark monotonically (preventing stale pre-rebind / ABA
        // snapshots from hijacking) and keep foreground session tracker consistent.
        let active_ws = self.active_workspace_id();
        let rebound_offset = u64::try_from(updated.byte_offset).unwrap_or(0);
        let rebound_line = u64::try_from(updated.line_cursor).unwrap_or(0);
        let rebound_ts = parse_rfc3339_utc(&updated.last_event_at);
        {
            let mut af = self.auto_follow.write().unwrap_or_else(|e| e.into_inner());
            af.advance_observed_session_watermark(
                &updated.log_path,
                rebound_offset,
                rebound_line,
                rebound_ts,
            );
            if clean_log_path != updated.log_path {
                af.advance_observed_session_watermark(
                    &clean_log_path,
                    rebound_offset,
                    rebound_line,
                    rebound_ts,
                );
            }
            if let Some(ref mut fg) = af.foreground_session {
                let matches = fg.raw_log_path == updated.log_path
                    || fg.raw_log_path == clean_log_path
                    || fg.session_id == updated.id;
                if matches {
                    if active_ws.as_deref() == Some(clean_workspace_id.as_str()) {
                        fg.workspace_id = clean_workspace_id;
                        fg.topic_id = Some(clean_topic_id);
                    } else {
                        af.foreground_session = None;
                    }
                }
            }
        }

        Ok((updated, topic_revision))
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
        self.record_manual_routing_switch();
        self.sync_proxy_workspace_path(Some(ws.root_path.clone()));
        self.sync_watcher_fallback_workspace(Some(PathBuf::from(&ws.root_path)));
    }

    /// Async-safe live auto-follow & bootstrap handler for `WatcherEvent::SessionUpdated`:
    ///
    /// - **Bootstrap (`active_workspace_id == None`)**: initializes from the first available
    ///   valid snapshot (setting active workspace + proxy/watcher fallback path).
    /// - **Startup catch-up (`is_live_event == false`)** when an active workspace is already
    ///   selected: never hijacks the user's selected workspace or topic.
    /// - **Pin mode (`auto_follow_active_session == false`)**: never auto-switches workspace
    ///   or topic once an active workspace is selected.
    /// - **Live auto-follow (`auto_follow_active_session == true && is_live_event == true`)**:
    ///   enforces strict chronological monotonicity against `AutoFollowState::last_sync_at`
    ///   (stamped on manual workspace/topic switches and prior auto-follow events), validates
    ///   workspace & non-archived topic ownership in `GraftStore`, switches active workspace
    ///   and/or active topic when changed, syncs `ProxyTelemetryState` + watcher fallback
    ///   workspace, tracks the foreground live session for `DistillCompleted`, and returns a
    ///   structured `GraphUpdatedEvent` (`reason: "auto_follow_session"`) when switched.
    pub async fn sync_active_workspace_from_watcher_async(
        &self,
        snapshot: &SessionSnapshot,
    ) -> Option<GraphUpdatedEvent> {
        let _routing_guard = self.routing_lock.lock().await;

        let auto_follow = self.settings().auto_follow_active_session;
        let current_ws_id = self.active_workspace_id();
        let event_ts = parse_rfc3339_utc(&snapshot.last_event_at);
        let is_whole_second = is_whole_second_rfc3339(&snapshot.last_event_at);

        // 1. Bootstrap path when no active workspace is selected yet.
        if current_ws_id.is_none() {
            let target_ws_id = snapshot.workspace_id.clone()?;
            let target_tid = snapshot.topic_id.clone();
            let log_path_for_db = snapshot.log_path.clone();
            let prefer_snapshot_topic = snapshot.is_live_event && auto_follow;

            let bootstrap_res = self
                .with_store_blocking(move |store| {
                    // Reject stale pre-rebind / pre-distill-route snapshots whose binding
                    // disagrees with SQLite's current `sessions` row.
                    if snapshot_binding_is_stale_in_db(
                        store,
                        &log_path_for_db,
                        &target_ws_id,
                        target_tid.as_deref(),
                    ) {
                        return Ok(None);
                    }

                    let ws = match store.get_workspace(&target_ws_id) {
                        Ok(w) => w,
                        Err(_) => return Ok(None),
                    };

                    let validated_topic = target_tid
                        .as_deref()
                        .and_then(|tid| store.get_topic(tid).ok())
                        .filter(|t| {
                            t.workspace_id == ws.id && t.status != TopicStatus::Archived
                        });

                    let existing_active_topic = ws
                        .active_topic_id
                        .as_deref()
                        .and_then(|tid| store.get_topic(tid).ok())
                        .filter(|t| {
                            t.workspace_id == ws.id && t.status != TopicStatus::Archived
                        });

                    let mut final_topic = existing_active_topic;
                    if let Some(ref candidate) = validated_topic {
                        let should_set_topic = final_topic.is_none()
                            || (prefer_snapshot_topic
                                && final_topic
                                    .as_ref()
                                    .is_none_or(|cur| cur.id != candidate.id));
                        if should_set_topic {
                            store
                                .set_active_topic(&ws.id, &candidate.id)
                                .map_err(|e| e.to_string())?;
                            final_topic = Some(candidate.clone());
                        }
                    }

                    store
                        .set_setting(KV_ACTIVE_WORKSPACE_KEY, &ws.id)
                        .map_err(|e| e.to_string())?;

                    Ok(Some((ws, final_topic)))
                })
                .await
                .ok()
                .flatten();

            let (ws, final_topic) = bootstrap_res?;
            {
                let mut active = self
                    .active_workspace_id
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                *active = Some(ws.id.clone());
            }
            self.sync_proxy_workspace_path(Some(ws.root_path.clone()));
            self.sync_watcher_fallback_workspace(Some(PathBuf::from(&ws.root_path)));

            let final_tid = final_topic.as_ref().map(|t| t.id.clone());
            let final_title = final_topic.as_ref().map(|t| t.title.clone());
            let final_rev = final_topic.as_ref().map(|t| t.revision);

            if snapshot.is_live_event && auto_follow {
                let mut af = self.auto_follow.write().unwrap_or_else(|e| e.into_inner());
                if let Some(curr) = event_ts {
                    af.last_live_event_at =
                        Some(af.last_live_event_at.map_or(curr, |prev| prev.max(curr)));
                }
                af.record_observed_session(snapshot, event_ts);
                af.foreground_session = Some(ForegroundLiveSession {
                    raw_log_path: snapshot.log_path.clone(),
                    session_id: snapshot.session_id.clone(),
                    workspace_id: ws.id.clone(),
                    topic_id: final_tid.clone(),
                });
                return Some(GraphUpdatedEvent {
                    workspace_id: Some(ws.id),
                    topic_id: final_tid,
                    revision: final_rev,
                    reason: "auto_follow_session".to_string(),
                    previous_workspace_id: None,
                    previous_topic_id: None,
                    workspace_name: Some(ws.name),
                    topic_title: final_title,
                    source_tool: Some(snapshot.tool),
                    session_id: Some(snapshot.session_id.clone()),
                    log_path: Some(snapshot.log_path.clone()),
                });
            }

            return Some(GraphUpdatedEvent::basic(
                Some(ws.id),
                final_tid,
                final_rev,
                "workspace_bootstrapped",
            ));
        }

        // 2. When an active workspace is already selected:
        //    - Startup catch-up (`!snapshot.is_live_event`) NEVER hijacks.
        //    - Pin mode (`!auto_follow`) NEVER auto-switches.
        if !auto_follow || !snapshot.is_live_event {
            return None;
        }

        // 3. Enforce manual-switch gating, per-session replay deduplication, and
        //    chronological live-event ordering (accounting for whole-second Antigravity
        //    timestamps and rapid same-second turns / provenance upgrades).
        let should_accept = {
            let af = self.auto_follow.read().unwrap_or_else(|e| e.into_inner());
            af.should_accept_live_event(snapshot, event_ts, is_whole_second)
        };
        if !should_accept {
            return None;
        }

        let target_ws_id = snapshot.workspace_id.clone()?;
        let target_tid = snapshot.topic_id.clone();
        let log_path_for_db = snapshot.log_path.clone();
        let prev_ws_id = current_ws_id?;

        struct AutoFollowDbResult {
            target_ws: Workspace,
            previous_workspace_id: Option<String>,
            previous_topic_id: Option<String>,
            switched: bool,
            final_topic: Option<Topic>,
        }

        let db_res = self
            .with_store_blocking(move |store| {
                // Reject stale pre-rebind / pre-distill-route snapshots whose binding
                // disagrees with SQLite's current `sessions` row (while still permitting
                // synthetic snapshots with no persisted DB row).
                if snapshot_binding_is_stale_in_db(
                    store,
                    &log_path_for_db,
                    &target_ws_id,
                    target_tid.as_deref(),
                ) {
                    return Ok(None);
                }

                let target_ws = match store.get_workspace(&target_ws_id) {
                    Ok(ws) => ws,
                    Err(_) => return Ok(None),
                };

                // Record `(previous_workspace_id, previous_topic_id)` BEFORE any DB mutation.
                let previous_topic_id = if prev_ws_id == target_ws.id {
                    target_ws.active_topic_id.clone()
                } else {
                    store
                        .get_workspace(&prev_ws_id)
                        .ok()
                        .and_then(|w| w.active_topic_id)
                };

                // Validate target topic exists, belongs to target workspace, and is NOT archived.
                let validated_topic = target_tid
                    .as_deref()
                    .and_then(|tid| store.get_topic(tid).ok())
                    .filter(|t| {
                        t.workspace_id == target_ws.id && t.status != TopicStatus::Archived
                    });

                let ws_changed = prev_ws_id != target_ws.id;
                let topic_needs_switch = validated_topic
                    .as_ref()
                    .is_some_and(|t| target_ws.active_topic_id.as_deref() != Some(t.id.as_str()));

                if ws_changed {
                    store
                        .set_setting(KV_ACTIVE_WORKSPACE_KEY, &target_ws.id)
                        .map_err(|e| e.to_string())?;
                }
                if topic_needs_switch {
                    if let Some(ref t) = validated_topic {
                        store
                            .set_active_topic(&target_ws.id, &t.id)
                            .map_err(|e| e.to_string())?;
                    }
                }

                let final_topic = if let Some(t) = validated_topic {
                    Some(t)
                } else {
                    target_ws
                        .active_topic_id
                        .as_deref()
                        .and_then(|tid| store.get_topic(tid).ok())
                        .filter(|t| {
                            t.workspace_id == target_ws.id && t.status != TopicStatus::Archived
                        })
                };

                Ok(Some(AutoFollowDbResult {
                    target_ws,
                    previous_workspace_id: Some(prev_ws_id),
                    previous_topic_id,
                    switched: ws_changed || topic_needs_switch,
                    final_topic,
                }))
            })
            .await
            .ok()
            .flatten()?;

        {
            let mut active = self
                .active_workspace_id
                .write()
                .unwrap_or_else(|e| e.into_inner());
            *active = Some(db_res.target_ws.id.clone());
        }
        self.sync_proxy_workspace_path(Some(db_res.target_ws.root_path.clone()));
        self.sync_watcher_fallback_workspace(Some(PathBuf::from(&db_res.target_ws.root_path)));

        let final_topic_id = db_res.final_topic.as_ref().map(|t| t.id.clone());
        let final_topic_title = db_res.final_topic.as_ref().map(|t| t.title.clone());
        let final_topic_rev = db_res.final_topic.as_ref().map(|t| t.revision);

        {
            let mut af = self.auto_follow.write().unwrap_or_else(|e| e.into_inner());
            if let Some(curr) = event_ts {
                af.last_live_event_at =
                    Some(af.last_live_event_at.map_or(curr, |prev| prev.max(curr)));
            }
            af.record_observed_session(snapshot, event_ts);
            af.foreground_session = Some(ForegroundLiveSession {
                raw_log_path: snapshot.log_path.clone(),
                session_id: snapshot.session_id.clone(),
                workspace_id: db_res.target_ws.id.clone(),
                topic_id: final_topic_id.clone(),
            });
        }

        if db_res.switched {
            Some(GraphUpdatedEvent {
                workspace_id: Some(db_res.target_ws.id),
                topic_id: final_topic_id,
                revision: final_topic_rev,
                reason: "auto_follow_session".to_string(),
                previous_workspace_id: db_res.previous_workspace_id,
                previous_topic_id: db_res.previous_topic_id,
                workspace_name: Some(db_res.target_ws.name),
                topic_title: final_topic_title,
                source_tool: Some(snapshot.tool),
                session_id: Some(snapshot.session_id.clone()),
                log_path: Some(snapshot.log_path.clone()),
            })
        } else {
            None
        }
    }

    /// Handle `WatcherEvent::DistillCompleted` topic-routing follow:
    ///
    /// When `auto_follow_active_session == true` AND this completion belongs to the current
    /// foreground live session (not an unrelated background session and not superseded by a
    /// manual workspace/topic switch), automatically switches `active_topic_id` if the
    /// distiller's `topic_route` created/reused a different valid non-archived topic, returning
    /// a structured `GraphUpdatedEvent` (`reason: "auto_follow_session"` when switched, or
    /// `"distill_completed"` otherwise).
    pub async fn handle_distill_completed_auto_follow_async(
        &self,
        ev: &DistillCompletedEvent,
    ) -> GraphUpdatedEvent {
        let _routing_guard = self.routing_lock.lock().await;

        let auto_follow = self.settings().auto_follow_active_session;
        let active_ws_id = self.active_workspace_id();
        let fg_snapshot = {
            let af = self.auto_follow.read().unwrap_or_else(|e| e.into_inner());
            af.foreground_session.clone()
        };

        let ws_id_for_db = ev.workspace_id.clone();
        let tid_for_db = ev.topic_id.clone();
        let log_path_for_db = ev.log_path.clone();
        let source_tool = ToolKind::from(ev.source);

        // Candidate is foreground-eligible only when pin mode is off, active workspace matches,
        // and we have a non-overridden foreground live session in this workspace.
        let fg_candidate = if auto_follow
            && active_ws_id.as_deref() == Some(ev.workspace_id.as_str())
        {
            fg_snapshot.filter(|fg| fg.workspace_id == ev.workspace_id)
        } else {
            None
        };

        let outcome = self
            .with_store_blocking(move |store| {
                let target_topic = store.get_topic(&tid_for_db).ok();
                let topic_rev = target_topic.as_ref().map(|t| t.revision);

                let Some(fg) = fg_candidate else {
                    return Ok((
                        false,
                        GraphUpdatedEvent::basic(
                            Some(ws_id_for_db),
                            Some(tid_for_db),
                            topic_rev,
                            "distill_completed",
                        ),
                    ));
                };

                // Match foreground session path (fast exact compare, then canonical compare off-thread).
                let path_matches = fg.raw_log_path == log_path_for_db
                    || canonicalize_workspace_path(&fg.raw_log_path)
                        == canonicalize_workspace_path(&log_path_for_db);
                if !path_matches {
                    return Ok((
                        false,
                        GraphUpdatedEvent::basic(
                            Some(ws_id_for_db),
                            Some(tid_for_db),
                            topic_rev,
                            "distill_completed",
                        ),
                    ));
                }

                // If the session row exists in SQLite, ensure it was not manually rebound away
                // from `(ws_id_for_db, tid_for_db)` while distillation was finishing.
                let db_session = lookup_session_by_path_flexible(store, &log_path_for_db);
                if let Some(ref sess) = db_session {
                    if sess.workspace_id.as_deref() != Some(ws_id_for_db.as_str())
                        || sess.topic_id.as_deref() != Some(tid_for_db.as_str())
                    {
                        return Ok((
                            false,
                            GraphUpdatedEvent::basic(
                                Some(ws_id_for_db),
                                Some(tid_for_db),
                                topic_rev,
                                "distill_completed",
                            ),
                        ));
                    }
                }

                let valid_topic = target_topic.filter(|t| {
                    t.workspace_id == ws_id_for_db && t.status != TopicStatus::Archived
                });
                let ws = store.get_workspace(&ws_id_for_db).ok();

                if let (Some(topic), Some(ws)) = (valid_topic, ws) {
                    if ws.active_topic_id.as_deref() != Some(topic.id.as_str()) {
                        let prev_topic_id = ws.active_topic_id.clone();
                        store
                            .set_active_topic(&ws.id, &topic.id)
                            .map_err(|e| e.to_string())?;
                        let session_id = db_session
                            .map(|s| s.id)
                            .unwrap_or_else(|| fg.session_id.clone());
                        return Ok((
                            true,
                            GraphUpdatedEvent {
                                workspace_id: Some(ws.id.clone()),
                                topic_id: Some(topic.id),
                                revision: Some(topic.revision),
                                reason: "auto_follow_session".to_string(),
                                previous_workspace_id: Some(ws.id),
                                previous_topic_id: prev_topic_id,
                                workspace_name: Some(ws.name),
                                topic_title: Some(topic.title),
                                source_tool: Some(source_tool),
                                session_id: Some(session_id),
                                log_path: Some(log_path_for_db),
                            },
                        ));
                    }
                }

                Ok((
                    false,
                    GraphUpdatedEvent::basic(
                        Some(ws_id_for_db),
                        Some(tid_for_db),
                        topic_rev,
                        "distill_completed",
                    ),
                ))
            })
            .await
            .unwrap_or_else(|_| {
                (
                    false,
                    GraphUpdatedEvent::basic(
                        Some(ev.workspace_id.clone()),
                        Some(ev.topic_id.clone()),
                        None,
                        "distill_completed",
                    ),
                )
            });

        let (switched, event) = outcome;
        if switched {
            let mut af = self.auto_follow.write().unwrap_or_else(|e| e.into_inner());
            if let Some(ref mut fg) = af.foreground_session {
                if fg.workspace_id == ev.workspace_id {
                    fg.topic_id = Some(ev.topic_id.clone());
                }
            }
        }
        event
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

    /// Build the full hydrated `DashboardState` (with redacted `settings`, resolved
    /// `display_language`, hash-fresh `translations`, and off-thread local CLI distiller
    /// detection) without blocking the AppKit main thread or Tokio workers.
    pub async fn build_dashboard_state_async(&self) -> Result<DashboardState, String> {
        let settings = self.settings();
        let bloat_threshold = settings.bloat_threshold;
        let configured_display_language = settings.display_language.clone();
        let redacted_settings = settings.redacted_for_ipc();
        let preferred_ws_id = self.active_workspace_id();
        let proxy_telemetry = self.proxy_telemetry.snapshot();
        let sawtooth_config = self.proxy_telemetry.config();
        let accessibility_granted = is_accessibility_trusted();

        // Resolve display language inside `spawn_blocking` BEFORE acquiring the SQLite
        // mutex so any one-time OS locale probe never blocks async workers or DB locks.
        // Release the SQLite mutex BEFORE running read-only bounded subagent discovery so
        // filesystem reads never contend with SQLite writes.
        let store_arc = self.store_arc();
        let subagent_cache = Arc::clone(&self.subagent_cache);
        let db_fut = tokio::task::spawn_blocking(move || {
            let resolved_display_language =
                resolve_display_language(configured_display_language.as_deref());
            let mut snapshot = {
                let guard = store_arc.lock().unwrap_or_else(|e| e.into_inner());
                load_dashboard_from_store(
                    &guard,
                    preferred_ws_id,
                    bloat_threshold,
                    &resolved_display_language,
                )?
            };

            let now = Utc::now();
            {
                let mut cache = subagent_cache.lock().unwrap_or_else(|e| e.into_inner());
                for view in &mut snapshot.active_session_views {
                    view.subagents = cache.discover_or_get(&view.session, now);
                    view.liveness =
                        classify_session_liveness(&view.session.last_event_at, &view.subagents, now);
                }
            }

            // Compute `live_shared_topic_session_count`: count of non-idle (`Running | Recent`)
            // sessions sharing the same valid resolved `(workspace_id, topic_id)`.
            let mut live_shared_counts: HashMap<(String, String), usize> = HashMap::new();
            for view in &snapshot.active_session_views {
                let valid_resolved = view.workspace_name.is_some() && view.topic_title.is_some();
                if valid_resolved && view.liveness != SessionLiveness::Idle {
                    if let (Some(ref ws_id), Some(ref tid)) =
                        (&view.session.workspace_id, &view.session.topic_id)
                    {
                        *live_shared_counts
                            .entry((ws_id.clone(), tid.clone()))
                            .or_insert(0) += 1;
                    }
                }
            }
            for view in &mut snapshot.active_session_views {
                let valid_resolved = view.workspace_name.is_some() && view.topic_title.is_some();
                view.live_shared_topic_session_count =
                    if valid_resolved && view.liveness != SessionLiveness::Idle {
                        match (&view.session.workspace_id, &view.session.topic_id) {
                            (Some(ws_id), Some(tid)) => *live_shared_counts
                                .get(&(ws_id.clone(), tid.clone()))
                                .unwrap_or(&0),
                            _ => 0,
                        }
                    } else {
                        0
                    };
            }

            // Active-first ordering: Running < Recent < Idle, then last_event_at DESC, then id ASC.
            snapshot
                .active_session_views
                .sort_by(compare_active_session_views);

            let office_rooms = build_office_rooms(
                &snapshot.active_session_views,
                snapshot.active_workspace_id.as_deref(),
                snapshot.active_topic_id.as_deref(),
                &snapshot.topic_summaries,
            );

            Ok::<_, String>((resolved_display_language, snapshot, office_rooms))
        });
        let cli_fut = tokio::task::spawn_blocking(detect_local_cli_distillers);
        let (db_res, cli_res) = tokio::join!(db_fut, cli_fut);

        let (display_language, snap, office_rooms) =
            db_res.map_err(|e| format!("database worker join error: {e}"))??;
        let cli_distillers = cli_res.unwrap_or_default();

        Ok(DashboardState {
            workspaces: snap.workspaces,
            active_workspace_id: snap.active_workspace_id,
            topics: snap.topics,
            active_topic_id: snap.active_topic_id,
            graph: snap.graph,
            global_redlines: snap.global_redlines,
            sessions: snap.sessions,
            active_session_views: snap.active_session_views,
            office_rooms,
            proxy_telemetry,
            sawtooth_config,
            settings: redacted_settings,
            accessibility_granted,
            cli_distillers,
            display_language,
            translations: snap.translations,
        })
    }

    /// Acquire a per-`(topic_id, normalized_lang)` in-flight guard so concurrent rapid
    /// clicks or overlapping background triggers never spawn duplicate translation runs
    /// for the exact same topic and target language.
    pub(crate) fn try_acquire_translation_guard(
        &self,
        topic_id: String,
        normalized_lang: String,
    ) -> Result<TranslationFlightGuard, String> {
        let key = (topic_id, normalized_lang);
        let mut guard = self
            .in_flight_translations
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !guard.insert(key.clone()) {
            return Err(
                "a translation is already in progress for this topic and language".to_string(),
            );
        }
        Ok(TranslationFlightGuard {
            in_flight: Arc::clone(&self.in_flight_translations),
            key,
        })
    }

    fn try_enter_manual_translation(&self) -> Result<ManualTranslationActivityGuard, String> {
        let mut gate = self
            .manual_translation_gate
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if gate.shutting_down || self.is_quitting() {
            return Err("cannot translate topic: Graft is shutting down".to_string());
        }
        gate.active_count = gate.active_count.saturating_add(1);
        Ok(ManualTranslationActivityGuard {
            gate: Arc::clone(&self.manual_translation_gate),
            drained: Arc::clone(&self.manual_translation_drained),
        })
    }

    /// Translate all untranslated or content-hash-stale nodes visible in `topic_id`
    /// (falling back to the active workspace's active topic) into `target_lang` (falling
    /// back to `resolve_display_language(settings.display_language.as_deref())`).
    ///
    /// Synchronizes with shutdown teardown (rejecting calls after shutdown and cancelling
    /// in-flight work cleanly during `shutdown_services()`), rejects archived/nonexistent
    /// topics BEFORE acquiring the flight guard or building `Distiller`, strictly deduplicates
    /// concurrent calls via a per-`(topic_id, normalized_lang)` RAII flight guard, and
    /// offloads locale resolution, CLI binary probing, and SQLite reads to `spawn_blocking`.
    pub async fn translate_topic_async(
        &self,
        topic_id: Option<String>,
        target_lang: Option<String>,
    ) -> Result<TranslateTopicOutcome, String> {
        // 0. Register active manual translation with the shutdown barrier FIRST so dropping
        //    on return/cancel/panic always drops `translate_topic_nodes` and `_flight_guard`
        //    BEFORE notifying `shutdown_services()`.
        let _activity_guard = self.try_enter_manual_translation()?;
        let mut shutdown_rx = self.shutdown_tx.subscribe();
        if self.is_quitting() || *shutdown_rx.borrow() {
            return Err("translation cancelled: Graft is shutting down".to_string());
        }

        // 1. Validate caller input arguments before touching SQLite or spawning anything.
        let explicit_topic = normalize_optional_id_arg("topic_id", topic_id)?;
        let target_lang_mode = parse_target_lang_mode("target_lang", target_lang)?;

        // 2. Fail fast when distiller is disabled.
        let settings = self.settings();
        let distiller_cfg = settings.distiller.clone();
        if !distiller_cfg.enabled {
            return Err(
                "Distiller is disabled. Enable Gemini CLI, Antigravity CLI, or an API provider in Settings first."
                    .to_string(),
            );
        }

        // 3. Resolve target language and validate target topic existence & non-archived status
        //    inside `spawn_blocking` BEFORE acquiring the flight guard or constructing `Distiller`.
        let settings_lang = settings.display_language.clone();
        let current_ws = self.active_workspace_id();
        let store_arc = self.store_arc();
        let (workspace_id, resolved_topic_id, resolved_lang) = tokio::select! {
            biased;
            _ = wait_for_shutdown(&mut shutdown_rx) => {
                return Err("translation cancelled: Graft is shutting down".to_string());
            }
            res = tokio::task::spawn_blocking(move || {
                let resolved_lang = match target_lang_mode {
                    TargetLangMode::FromSettings => {
                        resolve_display_language(settings_lang.as_deref())
                    }
                    TargetLangMode::SystemAuto => resolve_display_language(None),
                    TargetLangMode::Explicit(norm) => norm,
                };
                let guard = store_arc.lock().unwrap_or_else(|e| e.into_inner());
                let (ws_id, tid) = resolve_workspace_and_topic_in_store(
                    &guard,
                    current_ws,
                    None,
                    explicit_topic.as_deref(),
                )?;
                let topic = guard.get_topic(&tid).map_err(|e| e.to_string())?;
                if topic.status == TopicStatus::Archived {
                    return Err(format!(
                        "cannot translate archived topic `{tid}`; switch to an active topic first"
                    ));
                }
                Ok::<_, String>((ws_id, tid, resolved_lang))
            }) => {
                res.map_err(|e| format!("failed to resolve translation target: {e}"))??
            }
        };

        if self.is_quitting() || *shutdown_rx.borrow() {
            return Err("translation cancelled: Graft is shutting down".to_string());
        }

        // 4. Deduplicate concurrent translation runs targeting `(resolved_topic_id, resolved_lang)`
        //    BEFORE running disk `is_active()` probes or `Distiller::new()` TLS initialization.
        let _flight_guard =
            self.try_acquire_translation_guard(resolved_topic_id.clone(), resolved_lang.clone())?;

        // 5. Validate active distiller/CLI binary and initialize `Distiller` off Tokio workers.
        let cfg_for_init = distiller_cfg.clone();
        let distiller = tokio::select! {
            biased;
            _ = wait_for_shutdown(&mut shutdown_rx) => {
                return Err("translation cancelled: Graft is shutting down".to_string());
            }
            res = tokio::task::spawn_blocking(move || {
                if !cfg_for_init.is_active() {
                    return Err(describe_inactive_distiller_error(&cfg_for_init));
                }
                Distiller::new(cfg_for_init)
                    .map_err(|e| format!("failed to initialize distiller client: {e}"))
            }) => {
                res.map_err(|e| format!("failed to initialize distiller client: {e}"))??
            }
        };

        if self.is_quitting() || *shutdown_rx.borrow() {
            return Err("translation cancelled: Graft is shutting down".to_string());
        }

        // 6. Execute batch display-layer translation (writes ONLY to `node_translations`),
        //    racing against shutdown so dropping the future immediately kills live CLI
        //    children (`kill_on_drop`) and cleans per-invocation sandbox directories.
        let stats = tokio::select! {
            biased;
            _ = wait_for_shutdown(&mut shutdown_rx) => {
                return Err("translation cancelled: Graft is shutting down".to_string());
            }
            res = translate_topic_nodes(
                self.store_arc(),
                &distiller,
                &resolved_topic_id,
                &resolved_lang,
            ) => res.map_err(|e| e.to_string())?,
        };

        if self.is_quitting() || *shutdown_rx.borrow() {
            return Err("translation cancelled: Graft is shutting down".to_string());
        }

        let topic_revision = if stats.translated > 0 {
            let tid_for_rev = resolved_topic_id.clone();
            tokio::select! {
                biased;
                _ = wait_for_shutdown(&mut shutdown_rx) => {
                    return Err("translation cancelled: Graft is shutting down".to_string());
                }
                res = self.with_store_blocking(move |store| {
                    store
                        .get_topic(&tid_for_rev)
                        .map(|t| t.revision)
                        .map_err(|e| e.to_string())
                }) => res.ok(),
            }
        } else {
            None
        };

        Ok(TranslateTopicOutcome {
            workspace_id,
            topic_id: resolved_topic_id,
            topic_revision,
            stats,
        })
    }

    /// Read-only lookup of hash-fresh display translations for `topic_id` (plus active
    /// workspace global redlines) in `target_lang` (falling back to the configured/system
    /// display language). Offloads locale resolution and SQLite read to `spawn_blocking`.
    pub async fn list_topic_translations_async(
        &self,
        topic_id: String,
        target_lang: Option<String>,
    ) -> Result<HashMap<String, NodeTranslation>, String> {
        let Some(clean_topic_id) = normalize_optional_id_arg("topic_id", Some(topic_id))? else {
            return Err("topic_id cannot be empty".to_string());
        };
        let target_lang_mode = parse_target_lang_mode("target_lang", target_lang)?;
        let settings_lang = self.settings().display_language;
        let store_arc = self.store_arc();

        tokio::task::spawn_blocking(move || {
            let resolved_lang = match target_lang_mode {
                TargetLangMode::FromSettings => resolve_display_language(settings_lang.as_deref()),
                TargetLangMode::SystemAuto => resolve_display_language(None),
                TargetLangMode::Explicit(norm) => norm,
            };
            let guard = store_arc.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .list_translations_for_topic(&clean_topic_id, &resolved_lang)
                .map_err(|e| e.to_string())
        })
        .await
        .map_err(|e| format!("failed to list topic translations: {e}"))?
    }

    /// Safely clear unlocked auto-extracted nodes from `topic_id` (falling back to the
    /// active workspace's active topic) while strictly preserving ALL `human_locked` nodes
    /// and ALL workspace global `RedLine` nodes. Rejects archived topics cleanly.
    pub async fn clear_topic_auto_nodes_async(
        &self,
        topic_id: Option<String>,
    ) -> Result<(String, ClearAutoNodesOutcome), String> {
        let explicit_topic = normalize_optional_id_arg("topic_id", topic_id)?;
        let current_ws = self.active_workspace_id();
        self.with_store_blocking(move |store| {
            let (ws_id, tid) = resolve_workspace_and_topic_in_store(
                store,
                current_ws,
                None,
                explicit_topic.as_deref(),
            )?;
            let topic = store.get_topic(&tid).map_err(|e| e.to_string())?;
            if topic.status == TopicStatus::Archived {
                return Err(format!(
                    "cannot clear auto nodes in archived topic `{tid}`; switch to an active topic first"
                ));
            }
            let outcome = store
                .clear_topic_auto_nodes(&tid)
                .map_err(|e| e.to_string())?;
            Ok((ws_id, outcome))
        })
        .await
    }

    /// Synchronously validate, deduplicate per `(topic_id, configured_lang)`, and acquire a
    /// bounded global concurrency permit BEFORE spawning a background translation task.
    fn try_acquire_bg_translation_slot(
        &self,
        topic_id: &str,
    ) -> Option<(String, AppSettings, BgTopicFlightGuard, OwnedSemaphorePermit)> {
        if self.is_quitting() {
            return None;
        }
        let clean_topic_id = normalize_optional_id_arg("topic_id", Some(topic_id.to_string()))
            .ok()
            .flatten()?;
        let settings = self.settings();
        if !settings.distiller.enabled {
            return None;
        }

        let bg_guard =
            self.try_acquire_bg_topic_guard(&clean_topic_id, settings.display_language.clone())?;

        // Enforce a global bounded concurrency cap synchronously so burst storms never spawn
        // unbounded Tokio tasks or simultaneous CLI subprocesses.
        let permit = Arc::clone(&self.background_translation_semaphore)
            .try_acquire_owned()
            .ok()?;

        Some((clean_topic_id, settings, bg_guard, permit))
    }

    fn try_acquire_bg_topic_guard(
        &self,
        clean_topic_id: &str,
        configured_display_language: Option<String>,
    ) -> Option<BgTopicFlightGuard> {
        let key = (clean_topic_id.to_string(), configured_display_language);
        let mut guard = self
            .in_flight_bg_keys
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !guard.insert(key.clone()) {
            return None;
        }
        Some(BgTopicFlightGuard {
            in_flight: Arc::clone(&self.in_flight_bg_keys),
            key,
        })
    }

    /// Atomically prune finished handles, verify `!self.is_quitting()`, spawn `fut` on
    /// Tauri's async runtime, and push its `JoinHandle` under the `background_tasks` leaf
    /// mutex so `shutdown_services()` can NEVER miss an in-flight background task.
    ///
    /// Preserves lock ordering: `tauri::async_runtime::spawn` is strictly non-blocking and
    /// acquires no `AppState` locks, while `fut` never locks `background_tasks`.
    fn spawn_tracked_background_task<F>(&self, fut: F) -> bool
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        let mut tasks = self
            .background_tasks
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        tasks.retain(|h| !h.inner().is_finished());
        if self.is_quitting() {
            return false;
        }
        let handle = tauri::async_runtime::spawn(fut);
        tasks.push(handle);
        true
    }

    async fn run_background_topic_translation_with_slot(
        &self,
        clean_topic_id: String,
        settings: AppSettings,
        _bg_guard: BgTopicFlightGuard,
        _permit: OwnedSemaphorePermit,
    ) -> Option<TranslateTopicOutcome> {
        let mut shutdown_rx = self.shutdown_tx.subscribe();
        if self.is_quitting() || *shutdown_rx.borrow() {
            return None;
        }

        // 1. Resolve display language (zero spawn_blocking when explicit; off-thread when None).
        let resolved_lang = match settings.display_language.clone() {
            Some(explicit) => explicit,
            None => {
                tokio::select! {
                    biased;
                    _ = wait_for_shutdown(&mut shutdown_rx) => return None,
                    res = tokio::task::spawn_blocking(|| resolve_display_language(None)) => {
                        res.ok()?
                    }
                }
            }
        };

        if self.is_quitting() || *shutdown_rx.borrow() {
            return None;
        }

        // 2. Acquire the shared per-`(topic_id, normalized_lang)` RAII flight guard BEFORE
        //    touching SQLite, probing disk `is_active()`, or calling `Distiller::new()`!
        let _flight_guard = self
            .try_acquire_translation_guard(clean_topic_id.clone(), resolved_lang.clone())
            .ok()?;

        // 3. Check topic existence (non-archived) & untranslated nodes BEFORE probing disk
        //    `is_active()` or constructing `Distiller` so already-cached topics cost zero TLS/IO.
        let tid_check = clean_topic_id.clone();
        let lang_check = resolved_lang.clone();
        let maybe_ws_id = tokio::select! {
            biased;
            _ = wait_for_shutdown(&mut shutdown_rx) => return None,
            res = self.with_store_blocking(move |store| {
                let topic = match store.get_topic(&tid_check) {
                    Ok(t) if t.status != TopicStatus::Archived => t,
                    _ => return Ok(None),
                };
                let untranslated = store
                    .list_untranslated_nodes_for_topic(&tid_check, &lang_check)
                    .map_err(|e| e.to_string())?;
                if untranslated.is_empty() {
                    return Ok(None);
                }
                Ok(Some(topic.workspace_id))
            }) => res.ok().flatten(),
        };
        let workspace_id = maybe_ws_id?;

        if self.is_quitting() || *shutdown_rx.borrow() {
            return None;
        }

        // 4. Only when untranslated nodes exist, verify `is_active()` and initialize `Distiller`
        //    off Tokio async workers.
        let distiller_cfg = settings.distiller;
        let distiller = tokio::select! {
            biased;
            _ = wait_for_shutdown(&mut shutdown_rx) => return None,
            res = tokio::task::spawn_blocking(move || {
                if !distiller_cfg.is_active() {
                    return None;
                }
                match Distiller::new(distiller_cfg) {
                    Ok(d) => Some(d),
                    Err(err) => {
                        warn!(error = %err, "background topic translation skipped: distiller init failed");
                        None
                    }
                }
            }) => res.ok().flatten()?,
        };

        if self.is_quitting() || *shutdown_rx.borrow() {
            return None;
        }

        // 5. Run batch translation while listening for shutdown cancellation so dropping the
        //    future immediately kills any live CLI child (`kill_on_drop`) and cleans sandboxes.
        let translate_res = tokio::select! {
            biased;
            _ = wait_for_shutdown(&mut shutdown_rx) => return None,
            res = translate_topic_nodes(
                self.store_arc(),
                &distiller,
                &clean_topic_id,
                &resolved_lang,
            ) => res,
        };

        match translate_res {
            Ok(stats) if stats.translated > 0 => {
                if self.is_quitting() || *shutdown_rx.borrow() {
                    return None;
                }
                let tid_for_rev = clean_topic_id.clone();
                let topic_revision = tokio::select! {
                    biased;
                    _ = wait_for_shutdown(&mut shutdown_rx) => return None,
                    res = self.with_store_blocking(move |store| {
                        store
                            .get_topic(&tid_for_rev)
                            .map(|t| t.revision)
                            .map_err(|e| e.to_string())
                    }) => res.ok(),
                };
                Some(TranslateTopicOutcome {
                    workspace_id,
                    topic_id: clean_topic_id,
                    topic_revision,
                    stats,
                })
            }
            Ok(_) => None,
            Err(err) => {
                warn!(
                    topic_id = %clean_topic_id,
                    lang = %resolved_lang,
                    error = %err,
                    "background topic translation failed (best-effort)"
                );
                None
            }
        }
    }

    /// Execute one best-effort background topic translation pass without ever failing or
    /// panicking. Silently returns `None` when quitting, when the distiller is disabled or
    /// inactive, when `(topic_id, lang)` is already in-flight, when the global background
    /// concurrency cap is full, when the topic has no untranslated nodes, or on error.
    #[cfg(test)]
    pub(crate) async fn run_background_topic_translation_once(
        &self,
        topic_id: &str,
    ) -> Option<TranslateTopicOutcome> {
        let (clean_topic_id, settings, bg_guard, permit) =
            self.try_acquire_bg_translation_slot(topic_id)?;
        self.run_background_topic_translation_with_slot(clean_topic_id, settings, bg_guard, permit)
            .await
    }

    /// Spawn a bounded, shutdown-cancellable, non-blocking best-effort background translation
    /// task for `topic_id`.
    ///
    /// Deduplicates synchronously per `(topic_id, configured_lang)` and enforces a global
    /// concurrency cap (`MAX_CONCURRENT_BACKGROUND_TRANSLATIONS`) BEFORE spawning any task.
    /// Emits `EVENT_GRAPH_UPDATED` (`reason: "translated"`) to all windows when `translated > 0`.
    pub fn spawn_background_topic_translation(&self, app: AppHandle, topic_id: String) {
        let Some((clean_topic_id, settings, bg_guard, permit)) =
            self.try_acquire_bg_translation_slot(&topic_id)
        else {
            return;
        };

        let _ = self.spawn_tracked_background_task(async move {
            let state = app.state::<AppState>();
            if let Some(outcome) = state
                .run_background_topic_translation_with_slot(
                    clean_topic_id,
                    settings,
                    bg_guard,
                    permit,
                )
                .await
            {
                if outcome.stats.translated > 0 && !state.is_quitting() {
                    state.emit_graph_updated(
                        &app,
                        Some(outcome.workspace_id),
                        Some(outcome.topic_id),
                        outcome.topic_revision,
                        "translated",
                    );
                }
            }
        });
    }

    /// Spawn a bounded, shutdown-cancellable background translation for the active workspace's
    /// active topic (used by `update_settings` when the effective `display_language` changes).
    pub fn spawn_background_active_topic_translation(&self, app: AppHandle) {
        if self.is_quitting() || !self.settings().distiller.enabled {
            return;
        }
        let Ok(permit) = Arc::clone(&self.background_translation_semaphore).try_acquire_owned()
        else {
            return;
        };

        let _ = self.spawn_tracked_background_task(async move {
            let state = app.state::<AppState>();
            let mut shutdown_rx = state.shutdown_tx.subscribe();
            if state.is_quitting() || *shutdown_rx.borrow() {
                return;
            }

            let active_topic_id = tokio::select! {
                biased;
                _ = wait_for_shutdown(&mut shutdown_rx) => return,
                res = state.resolve_active_workspace_and_topic_async(None, None) => {
                    match res {
                        Ok((_, tid)) => tid,
                        Err(_) => return,
                    }
                }
            };

            let settings = state.settings();
            if state.is_quitting() || !settings.distiller.enabled {
                return;
            }
            let Some(bg_guard) = state
                .try_acquire_bg_topic_guard(&active_topic_id, settings.display_language.clone())
            else {
                return;
            };

            if let Some(outcome) = state
                .run_background_topic_translation_with_slot(
                    active_topic_id,
                    settings,
                    bg_guard,
                    permit,
                )
                .await
            {
                if outcome.stats.translated > 0 && !state.is_quitting() {
                    state.emit_graph_updated(
                        &app,
                        Some(outcome.workspace_id),
                        Some(outcome.topic_id),
                        outcome.topic_revision,
                        "translated",
                    );
                }
            }
        });
    }

    #[cfg(test)]
    pub(crate) fn spawn_background_topic_translation_detached(
        self: &Arc<Self>,
        topic_id: String,
    ) -> bool {
        let Some((clean_topic_id, settings, bg_guard, permit)) =
            self.try_acquire_bg_translation_slot(&topic_id)
        else {
            return false;
        };

        let state = Arc::clone(self);
        self.spawn_tracked_background_task(async move {
            let _ = state
                .run_background_topic_translation_with_slot(
                    clean_topic_id,
                    settings,
                    bg_guard,
                    permit,
                )
                .await;
        })
    }

    /// Acquire a per-`(canonical_log_path, topic_id)` in-flight guard so concurrent rapid
    /// clicks cannot spawn duplicate CLI processes for the exact same session and topic.
    pub(crate) fn try_acquire_backfill_guard(
        &self,
        canonical_log_path: String,
        topic_id: String,
    ) -> Result<BackfillFlightGuard, String> {
        let key = (canonical_log_path, topic_id);
        let mut guard = self
            .in_flight_backfills
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !guard.insert(key.clone()) {
            return Err(
                "a distillation backfill is already in progress for this session and topic"
                    .to_string(),
            );
        }
        Ok(BackfillFlightGuard {
            in_flight: Arc::clone(&self.in_flight_backfills),
            key,
        })
    }

    /// Execute a 1-click session backfill distillation against the active distiller backend
    /// (headless CLI or configured HTTP provider), with per-`(log_path, topic_id)` in-flight
    /// deduplication and strict workspace/topic/Human-Authority-Lock enforcement.
    pub async fn distill_session_backfill_async(
        &self,
        log_path: Option<String>,
        workspace_id: Option<String>,
        topic_id: Option<String>,
        max_turns: Option<usize>,
    ) -> Result<BackfillExecutionOutcome, String> {
        // 1. Validate distiller configuration BEFORE touching SQLite or spawning anything.
        let distiller_cfg = self.settings().distiller;
        if !distiller_cfg.enabled {
            return Err(
                "Distiller is disabled. Enable Gemini CLI, Antigravity CLI, or an API provider in Settings first."
                    .to_string(),
            );
        }

        let cfg_for_init = distiller_cfg.clone();
        let (is_active, maybe_distiller) = tokio::task::spawn_blocking(move || {
            if !cfg_for_init.is_active() {
                return (false, None);
            }
            (true, Some(Distiller::new(cfg_for_init)))
        })
        .await
        .map_err(|e| format!("failed to validate distiller configuration: {e}"))?;
        if !is_active {
            return Err(describe_inactive_distiller_error(&distiller_cfg));
        }
        let distiller = maybe_distiller
            .ok_or_else(|| "distiller client was not initialized".to_string())?
            .map_err(|e| format!("failed to initialize distiller client: {e}"))?;

        // 2. Validate caller input strings before hitting SQLite or filesystem.
        let validated_log_path = match log_path {
            Some(raw) => Some(validate_explicit_log_path(&raw)?),
            None => None,
        };
        let explicit_ws = normalize_optional_id_arg("workspace_id", workspace_id)?;
        let explicit_topic = normalize_optional_id_arg("topic_id", topic_id)?;

        // 3. Resolve target session, AgentSource, canonical transcript path, and (workspace_id, topic_id).
        let current_active_ws = self.active_workspace_id();
        let target = self
            .with_store_blocking(move |store| {
                resolve_backfill_target_in_store(
                    store,
                    current_active_ws,
                    validated_log_path.as_deref(),
                    explicit_ws.as_deref(),
                    explicit_topic.as_deref(),
                )
            })
            .await?;

        // 4. Deduplicate concurrent calls targeting the exact same `(canonical_log_path, topic_id)`.
        let _flight_guard = self.try_acquire_backfill_guard(
            target.canonical_log_path.clone(),
            target.topic_id.clone(),
        )?;

        // 5. Run backfill distillation using `graft_watcher::distill_session_backfill`.
        let turns_limit = max_turns.unwrap_or(DEFAULT_BACKFILL_MAX_TURNS);

        let maybe_stats = distill_session_backfill(
            self.store_arc(),
            &distiller,
            Path::new(&target.canonical_log_path),
            target.source,
            &target.workspace_id,
            &target.topic_id,
            turns_limit,
        )
        .await
        .map_err(|e| e.to_string())?;

        match maybe_stats {
            Some(stats) => {
                let tid_for_rev = target.topic_id.clone();
                let topic_revision = self
                    .with_store_blocking(move |store| {
                        store
                            .get_topic(&tid_for_rev)
                            .map(|t| t.revision)
                            .map_err(|e| e.to_string())
                    })
                    .await
                    .ok();

                let message = format_backfill_success_message(&stats);
                let completed_event = DistillCompletedEvent {
                    workspace_id: target.workspace_id.clone(),
                    topic_id: target.topic_id.clone(),
                    source: target.source,
                    log_path: target.display_log_path.clone(),
                    external_session_id: target.external_session_id,
                    stats: stats.clone(),
                };
                Ok(BackfillExecutionOutcome {
                    result: DistillBackfillResult {
                        workspace_id: target.workspace_id,
                        topic_id: target.topic_id,
                        log_path: target.display_log_path,
                        applied: true,
                        stats,
                        message,
                    },
                    completed_event: Some(completed_event),
                    topic_revision,
                })
            }
            None => {
                let tid_for_status = target.topic_id.clone();
                let is_archived = self
                    .with_store_blocking(move |store| {
                        Ok(store
                            .get_topic(&tid_for_status)
                            .ok()
                            .is_some_and(|t| t.status == TopicStatus::Archived))
                    })
                    .await
                    .unwrap_or(false);

                let message = if is_archived {
                    "Target topic is archived; switch to an active topic before distilling."
                        .to_string()
                } else {
                    "Skipped backfill: transcript is an internal Graft distillation log or its target topic is no longer active."
                        .to_string()
                };

                Ok(BackfillExecutionOutcome {
                    result: DistillBackfillResult {
                        workspace_id: target.workspace_id,
                        topic_id: target.topic_id,
                        log_path: target.display_log_path,
                        applied: false,
                        stats: DistillApplyStats::default(),
                        message,
                    },
                    completed_event: None,
                    topic_revision: None,
                })
            }
        }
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

        // Serialize settings & `ProxyTelemetryState` commit under `routing_lock` (order:
        // `settings_update_lock` -> `routing_lock` -> leaf locks; zero `.await` while held)
        // so concurrent `sync_proxy_workspace_path` calls never race RMW updates.
        {
            let _routing_guard = self.routing_lock.lock().await;
            if settings_changed {
                let mut guard = self.settings.write().unwrap_or_else(|e| e.into_inner());
                *guard = cur_settings;
            }

            // Refresh live `active_workspace_path` right before publishing so any concurrent
            // workspace switch or watcher sync that landed during `.await` is preserved.
            if !caller_supplied_workspace {
                sanitized.active_workspace_path =
                    self.proxy_telemetry.config().active_workspace_path;
            }

            self.proxy_telemetry.update_config(sanitized.clone());
        }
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
    pub async fn update_settings(&self, incoming: AppSettings) -> Result<AppSettings, String> {
        self.update_settings_with_meta(incoming)
            .await
            .map(|outcome| outcome.settings)
    }

    /// Atomically validate, persist, and live-apply updated `AppSettings`, returning both
    /// the saved settings and whether `display_language` changed under `settings_update_lock`.
    pub async fn update_settings_with_meta(
        &self,
        mut incoming: AppSettings,
    ) -> Result<SettingsUpdateOutcome, String> {
        let _settings_lock = self.settings_update_lock.lock().await;

        let prev = self.settings();
        if incoming.distiller.api_key.as_deref().map(str::trim) == Some(REDACTED_SECRET_SENTINEL) {
            incoming.distiller.api_key = prev.distiller.api_key.clone();
        }
        let clean = incoming.validate_and_normalize()?;
        let display_language_changed = effective_display_language_changed(
            prev.display_language.as_deref(),
            clean.display_language.as_deref(),
        )
        .await;

        // Validate newly configured or activated effective CLI path on disk off-thread
        // (checking `effective_cli_path()` as defense-in-depth, following valid symlinks and
        // verifying regular executable file), while keeping unrelated setting saves graceful
        // if a previously saved binary was later removed.
        if let Some(effective_cli) = clean.distiller.effective_cli_path() {
            let cli_path_changed =
                clean.distiller.effective_cli_path() != prev.distiller.effective_cli_path();
            let activating_cli_provider = clean.distiller.enabled
                && clean.distiller.provider.is_cli()
                && (!prev.distiller.enabled || prev.distiller.provider != clean.distiller.provider);
            if cli_path_changed || activating_cli_provider {
                let path_to_check = effective_cli.to_string();
                tokio::task::spawn_blocking(move || validate_cli_binary_on_disk(&path_to_check))
                    .await
                    .map_err(|e| format!("failed to validate distiller.cli_path: {e}"))??;
            }
        }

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

        // Keep `proxy_guard` and `routing_lock` held while committing `self.settings`,
        // `self.proxy_telemetry`, and `af.foreground_session = None` (lock order:
        // `settings_update_lock` -> `proxy_handle` -> `routing_lock` -> leaf locks; zero
        // `.await` while holding `routing_lock`) so neither Pin Mode nor `SawtoothConfig`
        // can race with concurrent workspace switches or watcher auto-follow.
        {
            let _routing_guard = self.routing_lock.lock().await;
            if port_changed && !was_running {
                self.proxy_telemetry
                    .set_running(false, Some(next_bind.to_string()));
            }

            {
                let mut guard = self.settings.write().unwrap_or_else(|e| e.into_inner());
                *guard = clean.clone();
            }

            if prev.auto_follow_active_session && !clean.auto_follow_active_session {
                let mut af = self.auto_follow.write().unwrap_or_else(|e| e.into_inner());
                af.foreground_session = None;
            }

            if sawtooth_changed {
                // Refresh live `active_workspace_path` so concurrent workspace switches/watcher
                // syncs that ran during `.await` are never reverted.
                let mut latest_sawtooth = next_sawtooth;
                latest_sawtooth.active_workspace_path =
                    self.proxy_telemetry.config().active_workspace_path;
                self.proxy_telemetry.update_config(latest_sawtooth);
            }
        }

        drop(proxy_guard);

        // Never log `distiller.api_key` — log only redacted metadata.
        info!(
            proxy_port = clean.proxy_port,
            proxy_auto_start = clean.proxy_auto_start,
            auto_send_enter = clean.auto_send_enter,
            auto_follow_active_session = clean.auto_follow_active_session,
            bloat_threshold = clean.bloat_threshold,
            display_language = clean.display_language.as_deref(),
            distiller_enabled = clean.distiller.enabled,
            distiller_provider = ?clean.distiller.provider,
            distiller_cli_path = clean.distiller.cli_path.as_deref(),
            has_distiller_api_key = clean.has_distiller_api_key(),
            "updated Graft AppSettings"
        );

        // Live-update SessionWatcher distiller configuration without restarting the watcher.
        {
            let slot = self.watcher.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref watcher) = slot.watcher {
                watcher.update_distiller_config(clean.distiller.clone());
            }
        }

        Ok(SettingsUpdateOutcome {
            settings: clean,
            display_language_changed,
        })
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
        let payload = GraphUpdatedEvent::basic(workspace_id, topic_id, revision, reason);
        self.emit_graph_updated_event(app, &payload);
    }

    /// Emit a rich `GraphUpdatedEvent` payload over `graft://graph-updated`.
    pub fn emit_graph_updated_event(&self, app: &AppHandle, payload: &GraphUpdatedEvent) {
        if let Err(err) = app.emit(EVENT_GRAPH_UPDATED, payload) {
            warn!(error = %err, "failed to emit graft://graph-updated");
        }
    }

    /// Begin application shutdown. Returns `true` for the first caller that owns teardown.
    pub fn begin_shutdown(&self) -> bool {
        let first = !self.quitting.swap(true, Ordering::AcqRel);
        if first {
            {
                let mut gate = self
                    .manual_translation_gate
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                gate.shutting_down = true;
            }
            let _ = self.shutdown_tx.send(true);
        }
        first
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

    /// Gracefully shut down event forwarders, tracked background translation tasks,
    /// in-flight manual translation runs, `SessionWatcher`, and `ProxyServer` within a
    /// bounded timeout so quitting never hangs, leaks tasks, or orphans CLI subprocesses.
    pub async fn shutdown_services(&self) {
        self.quitting.store(true, Ordering::Release);
        {
            let mut gate = self
                .manual_translation_gate
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            gate.shutting_down = true;
        }
        let _ = self.shutdown_tx.send(true);

        let forwarders: Vec<JoinHandle<()>> = {
            let mut tasks = self.forwarder_tasks.lock().await;
            tasks.drain(..).collect()
        };
        for handle in &forwarders {
            handle.abort();
        }

        let bg_tasks: Vec<tauri::async_runtime::JoinHandle<()>> = {
            let mut tasks = self
                .background_tasks
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            tasks.drain(..).collect()
        };

        let watcher = {
            let mut slot = self.watcher.lock().unwrap_or_else(|e| e.into_inner());
            slot.pending_rebinds.clear();
            slot.watcher.take()
        };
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
            let bg_fut = async {
                for handle in bg_tasks {
                    let _ = handle.await;
                }
                for handle in forwarders {
                    let _ = handle.await;
                }
            };
            let manual_tr_fut = async {
                loop {
                    let notified = self.manual_translation_drained.notified();
                    tokio::pin!(notified);
                    notified.as_mut().enable();
                    let active = {
                        let gate = self
                            .manual_translation_gate
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        gate.active_count
                    };
                    if active == 0 {
                        break;
                    }
                    notified.await;
                }
            };
            tokio::join!(watcher_fut, proxy_fut, bg_fut, manual_tr_fut);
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
        // Read the current fallback workspace directly from `WatcherSlot` (already initialized
        // in `AppState::from_store_with_detectors` and kept current by any concurrent manual
        // switches; `install_watcher` re-applies the latest value atomically under lock).
        let fallback_ws_path = state.current_watcher_fallback_workspace();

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
                if let Err(watcher) = state.install_watcher(watcher) {
                    watcher.shutdown().await;
                    return;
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
                if let Some(graph_ev) = state
                    .sync_active_workspace_from_watcher_async(&snapshot)
                    .await
                {
                    state.emit_graph_updated_event(&app, &graph_ev);
                }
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
                let graph_ev = state.handle_distill_completed_auto_follow_async(&ev).await;
                let tid_for_bg = ev.topic_id.clone();
                state.emit_graph_updated_event(&app, &graph_ev);
                state.spawn_background_topic_translation(app.clone(), tid_for_bg);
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

struct DashboardDbSnapshot {
    workspaces: Vec<Workspace>,
    active_workspace_id: Option<String>,
    topics: Vec<Topic>,
    active_topic_id: Option<String>,
    graph: Option<TopicGraph>,
    global_redlines: Vec<Node>,
    sessions: Vec<SessionView>,
    active_session_views: Vec<ActiveSessionView>,
    translations: HashMap<String, NodeTranslation>,
    topic_summaries: HashMap<String, TopicOfficeSummary>,
}

fn lookup_session_by_path_flexible(store: &GraftStore, log_path: &str) -> Option<Session> {
    store
        .get_session_by_log_path(log_path)
        .ok()
        .flatten()
        .or_else(|| {
            let canon = canonicalize_workspace_path(log_path)
                .to_string_lossy()
                .to_string();
            if canon != log_path {
                store.get_session_by_log_path(&canon).ok().flatten()
            } else {
                None
            }
        })
}

fn snapshot_binding_is_stale_in_db(
    store: &GraftStore,
    log_path: &str,
    target_ws_id: &str,
    target_tid: Option<&str>,
) -> bool {
    let Some(db_sess) = lookup_session_by_path_flexible(store, log_path) else {
        return false;
    };
    if let Some(ref db_ws) = db_sess.workspace_id {
        if db_ws != target_ws_id {
            return true;
        }
    }
    if let (Some(snap_tid), Some(ref db_tid)) = (target_tid, &db_sess.topic_id) {
        if db_tid != snap_tid {
            return true;
        }
    }
    false
}

fn compare_sessions_by_recency_desc(a: &Session, b: &Session) -> CmpOrdering {
    crate::office::compare_timestamp_desc(&a.last_event_at, &b.last_event_at)
        .then_with(|| b.updated_at.cmp(&a.updated_at))
        .then_with(|| a.id.cmp(&b.id))
}

fn load_dashboard_from_store(
    store: &GraftStore,
    preferred_ws_id: Option<String>,
    bloat_threshold: f64,
    resolved_display_language: &str,
) -> Result<DashboardDbSnapshot, String> {
    let workspaces = store.list_workspaces().map_err(|e| e.to_string())?;
    let resolved_ws_id = preferred_ws_id
        .filter(|id| workspaces.iter().any(|w| &w.id == id))
        .or_else(|| resolve_initial_active_workspace_id(store))
        .or_else(|| workspaces.first().map(|w| w.id.clone()));

    let (topics, active_topic_id, graph, global_redlines, translations) =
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
            let translations = active_tid
                .as_deref()
                .and_then(|tid| {
                    store
                        .list_translations_for_topic(tid, resolved_display_language)
                        .ok()
                })
                .unwrap_or_default();
            (topics, active_tid, graph, global_redlines, translations)
        } else {
            (Vec::new(), None, None, Vec::new(), HashMap::new())
        };

    // Fetch active sessions across ALL workspaces (over-fetching slightly before exact
    // chronological sort & truncation so mixed RFC 3339 offsets or non-agent rows never
    // crowd out genuine active coding-agent sessions at the 50-item boundary).
    let mut active_raw = store
        .list_sessions(None, true, MAX_DASHBOARD_SESSIONS * 2)
        .map_err(|e| e.to_string())?;
    active_raw.retain(|s| s.tool != ToolKind::Human);
    active_raw.sort_by(compare_sessions_by_recency_desc);
    active_raw.truncate(MAX_DASHBOARD_SESSIONS);

    // Enrich each active session ONCE and reuse across both `sessions` and `active_session_views`.
    let enriched_active: Vec<SessionView> = active_raw
        .into_iter()
        .map(|sess| enrich_session(store, sess, bloat_threshold))
        .collect();

    // Build backward-compatible `sessions: Vec<SessionView>` (prioritizing active sessions
    // and only enriching additional non-active rows from `recent_raw` when under the 50 cap).
    let mut sessions: Vec<SessionView> = Vec::with_capacity(MAX_DASHBOARD_SESSIONS);
    let mut seen_ids: HashSet<String> = HashSet::with_capacity(MAX_DASHBOARD_SESSIONS);
    for view in &enriched_active {
        if seen_ids.insert(view.session.id.clone()) {
            sessions.push(view.clone());
        }
    }
    if sessions.len() < MAX_DASHBOARD_SESSIONS {
        let recent_raw = store
            .list_sessions(None, false, MAX_DASHBOARD_SESSIONS * 2)
            .map_err(|e| e.to_string())?;
        for sess in recent_raw {
            if sessions.len() >= MAX_DASHBOARD_SESSIONS {
                break;
            }
            if seen_ids.insert(sess.id.clone()) {
                sessions.push(enrich_session(store, sess, bloat_threshold));
            }
        }
    }
    sessions.sort_by(|a, b| compare_sessions_by_recency_desc(&a.session, &b.session));

    // Build enriched `active_session_views` across all workspaces, only counting sessions
    // whose workspace AND topic both resolve validly in `shared_topic_session_count`.
    let workspace_names: HashMap<&str, &str> = workspaces
        .iter()
        .map(|w| (w.id.as_str(), w.name.as_str()))
        .collect();
    let mut topic_cache: HashMap<String, Option<Topic>> = HashMap::new();
    for view in &enriched_active {
        if let Some(ref tid) = view.session.topic_id {
            topic_cache
                .entry(tid.clone())
                .or_insert_with(|| store.get_topic(tid).ok());
        }
    }

    let mut shared_topic_counts: HashMap<(String, String), usize> = HashMap::new();
    let resolved_meta: Vec<(Option<String>, Option<String>, bool, bool)> = enriched_active
        .iter()
        .map(|view| {
            let sess = &view.session;
            let workspace_name = sess
                .workspace_id
                .as_deref()
                .and_then(|wid| workspace_names.get(wid).copied())
                .map(String::from);
            let resolved_topic = sess
                .topic_id
                .as_deref()
                .and_then(|tid| topic_cache.get(tid).and_then(|t| t.as_ref()))
                .filter(|t| {
                    sess.workspace_id
                        .as_deref()
                        .is_none_or(|wid| wid == t.workspace_id)
                });
            let topic_title = resolved_topic.map(|t| t.title.clone());
            let topic_archived =
                resolved_topic.is_some_and(|t| t.status == TopicStatus::Archived);
            let valid_shared_key = workspace_name.is_some() && resolved_topic.is_some();
            if valid_shared_key {
                if let (Some(ref ws_id), Some(ref tid)) = (&sess.workspace_id, &sess.topic_id) {
                    *shared_topic_counts
                        .entry((ws_id.clone(), tid.clone()))
                        .or_insert(0) += 1;
                }
            }
            (workspace_name, topic_title, topic_archived, valid_shared_key)
        })
        .collect();

    let mut resolved_topic_ids: HashSet<String> = HashSet::new();
    let active_session_views: Vec<ActiveSessionView> = enriched_active
        .into_iter()
        .zip(resolved_meta)
        .map(
            |(enriched, (workspace_name, topic_title, topic_archived, valid_shared_key))| {
                let shared_topic_session_count = if valid_shared_key {
                    match (&enriched.session.workspace_id, &enriched.session.topic_id) {
                        (Some(ws_id), Some(tid)) => {
                            resolved_topic_ids.insert(tid.clone());
                            *shared_topic_counts
                                .get(&(ws_id.clone(), tid.clone()))
                                .unwrap_or(&0)
                        }
                        _ => 0,
                    }
                } else {
                    0
                };
                ActiveSessionView {
                    session: enriched.session,
                    workspace_name,
                    topic_title,
                    topic_archived,
                    shared_topic_session_count,
                    context_limit: enriched.context_limit,
                    usage_ratio: enriched.usage_ratio,
                    status: enriched.status,
                    model: enriched.model,
                    uncached_input_tokens: enriched.uncached_input_tokens,
                    liveness: SessionLiveness::Idle,
                    live_shared_topic_session_count: 0,
                    subagents: Vec::new(),
                }
            },
        )
        .collect();

    // Resolve cached read-only Goal & Proposal summaries for every resolved topic represented
    // in `active_session_views` (reusing active topic's graph + translations when already loaded).
    let mut topic_summaries: HashMap<String, TopicOfficeSummary> =
        HashMap::with_capacity(resolved_topic_ids.len());
    for tid in resolved_topic_ids {
        let summary = if active_topic_id.as_deref() == Some(tid.as_str()) {
            if let Some(ref g) = graph {
                extract_topic_office_summary(&g.nodes, &translations)
            } else {
                let nodes = store.list_nodes(&tid).unwrap_or_default();
                extract_topic_office_summary(&nodes, &translations)
            }
        } else {
            let nodes = store.list_nodes(&tid).unwrap_or_default();
            let topic_tr = store
                .list_translations_for_topic(&tid, resolved_display_language)
                .unwrap_or_default();
            extract_topic_office_summary(&nodes, &topic_tr)
        };
        topic_summaries.insert(tid, summary);
    }

    Ok(DashboardDbSnapshot {
        workspaces,
        active_workspace_id: resolved_ws_id,
        topics,
        active_topic_id,
        graph,
        global_redlines,
        sessions,
        active_session_views,
        translations,
        topic_summaries,
    })
}

struct ResolvedBackfillTarget {
    workspace_id: String,
    topic_id: String,
    display_log_path: String,
    canonical_log_path: String,
    source: AgentSource,
    external_session_id: Option<String>,
}

fn is_http_or_https_url(raw: &str) -> bool {
    raw.get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("http://"))
        || raw
            .get(..8)
            .is_some_and(|p| p.eq_ignore_ascii_case("https://"))
}

/// Purely syntactic validation & normalization for `distiller.cli_path` (no disk I/O so
/// startup never wipes persisted settings if a previously valid binary is later moved/deleted).
fn normalize_distiller_cli_path_syntax(raw: &str) -> Result<Option<String>, String> {
    if raw.contains('\0') {
        return Err("distiller.cli_path must not contain NUL bytes".to_string());
    }
    if raw.chars().any(|c| c.is_control()) {
        return Err("distiller.cli_path must not contain control characters".to_string());
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if is_http_or_https_url(trimmed) {
        return Err(
            "distiller.cli_path must be a local executable path, not an HTTP(S) URL".to_string(),
        );
    }

    if let Some(rest) = trimmed.strip_prefix("~/") {
        let rest_path = Path::new(rest);
        if rest.is_empty()
            || rest_path.is_absolute()
            || rest_path.components().next().is_none()
            || rest_path.components().any(|c| {
                matches!(
                    c,
                    Component::RootDir | Component::Prefix(_) | Component::ParentDir
                )
            })
        {
            return Err(
                "distiller.cli_path must be an absolute path or clean `~/` home-relative path without `..`"
                    .to_string(),
            );
        }
        return Ok(Some(trimmed.to_string()));
    }

    let path = Path::new(trimmed);
    if !path.is_absolute() {
        return Err(
            "distiller.cli_path must be an absolute path or `~/` home-relative path".to_string(),
        );
    }
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(
            "distiller.cli_path must not contain parent directory (`..`) components".to_string(),
        );
    }

    Ok(Some(trimmed.to_string()))
}

fn expand_home_relative_cli_path(path_str: &str) -> Result<PathBuf, String> {
    if let Some(rest) = path_str.strip_prefix("~/") {
        let home = dirs::home_dir().ok_or_else(|| {
            "cannot expand `~/` in distiller.cli_path: home directory unavailable".to_string()
        })?;
        Ok(home.join(rest))
    } else {
        Ok(PathBuf::from(path_str))
    }
}

/// On-disk validation for a newly set or activated `distiller.cli_path`:
/// follows valid symlinks (Homebrew / npm / pnpm), rejects missing files, broken symlinks,
/// directories, and non-executable files on Unix.
fn validate_cli_binary_on_disk(path_str: &str) -> Result<(), String> {
    let expanded = expand_home_relative_cli_path(path_str)?;
    let meta = std::fs::metadata(&expanded).map_err(|err| {
        format!("distiller.cli_path `{path_str}` does not exist or cannot be accessed: {err}")
    })?;
    if !meta.is_file() {
        return Err(format!(
            "distiller.cli_path `{path_str}` must point to a regular executable file, not a directory"
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o111 == 0 {
            return Err(format!(
                "distiller.cli_path `{path_str}` is not executable (missing execute permission)"
            ));
        }
    }
    Ok(())
}

/// Validate an explicit `log_path` argument before hitting SQLite or filesystem:
/// rejects NUL/control characters on raw input, empty strings, relative paths, and `..` traversal.
fn validate_explicit_log_path(raw: &str) -> Result<String, String> {
    if raw.contains('\0') {
        return Err("log_path must not contain NUL bytes".to_string());
    }
    if raw.chars().any(|c| c.is_control()) {
        return Err("log_path must not contain control characters".to_string());
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("log_path cannot be empty".to_string());
    }
    let path = Path::new(trimmed);
    if !path.is_absolute() {
        return Err("log_path must be an absolute path".to_string());
    }
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err("log_path must not contain parent directory (`..`) components".to_string());
    }
    Ok(trimmed.to_string())
}

async fn wait_for_shutdown(shutdown_rx: &mut watch::Receiver<bool>) {
    let _ = shutdown_rx.wait_for(|&quitting| quitting).await;
}

/// Compare two normalized optional `display_language` settings by their **resolved effective**
/// language (`resolve_display_language`), resolving the system locale inside `spawn_blocking`
/// only when exactly one side is `None` (`"auto"`).
async fn effective_display_language_changed(prev: Option<&str>, clean: Option<&str>) -> bool {
    match (prev, clean) {
        (None, None) => false,
        (Some(a), Some(b)) => a != b,
        (None, Some(explicit)) | (Some(explicit), None) => {
            let explicit_owned = explicit.to_string();
            tokio::task::spawn_blocking(move || resolve_display_language(None) != explicit_owned)
                .await
                .unwrap_or(true)
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TargetLangMode {
    FromSettings,
    SystemAuto,
    Explicit(String),
}

fn validate_no_control_chars(field: &str, raw: &str) -> Result<(), String> {
    if raw.contains('\0') {
        return Err(format!("{field} must not contain NUL bytes"));
    }
    if raw.chars().any(char::is_control) {
        return Err(format!("{field} must not contain control characters"));
    }
    Ok(())
}

/// Validate and normalize an optional `display_language` setting (`None`, empty/spaces,
/// or `"auto"` normalize to `None`; explicit tags normalize via `normalize_lang_code`;
/// NUL/control chars and invalid non-auto codes are rejected).
fn normalize_optional_display_language(
    field: &str,
    raw: Option<String>,
) -> Result<Option<String>, String> {
    let Some(val) = raw else {
        return Ok(None);
    };
    validate_no_control_chars(field, &val)?;
    let trimmed = val.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let normalized = normalize_lang_code(trimmed);
    if normalized.is_empty() {
        return Err(format!(
            "invalid {field} `{trimmed}`: use `auto` or a valid BCP-47/locale code (e.g. `zh-CN`, `zh-TW`, `en`, `ja-JP`)"
        ));
    }
    Ok(Some(normalized))
}

/// Parse an optional `target_lang` IPC argument:
/// - `None` or whitespace-only -> `FromSettings` (falls back to `settings.display_language`)
/// - `"auto"` (case-insensitive) -> `SystemAuto` (resolves host system locale)
/// - valid BCP-47 / POSIX locale -> `Explicit(normalized)`
/// - NUL/control chars or invalid non-auto tag -> `Err(...)`
fn parse_target_lang_mode(
    field: &str,
    raw: Option<String>,
) -> Result<TargetLangMode, String> {
    let Some(val) = raw else {
        return Ok(TargetLangMode::FromSettings);
    };
    validate_no_control_chars(field, &val)?;
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return Ok(TargetLangMode::FromSettings);
    }
    if trimmed.eq_ignore_ascii_case("auto") {
        return Ok(TargetLangMode::SystemAuto);
    }
    let normalized = normalize_lang_code(trimmed);
    if normalized.is_empty() {
        return Err(format!(
            "invalid {field} `{trimmed}`: use `auto` or a valid BCP-47/locale code (e.g. `zh-CN`, `zh-TW`, `en`, `ja-JP`)"
        ));
    }
    Ok(TargetLangMode::Explicit(normalized))
}

fn normalize_optional_id_arg(field: &str, raw: Option<String>) -> Result<Option<String>, String> {
    match raw {
        Some(val) => {
            if val.contains('\0') {
                return Err(format!("{field} must not contain NUL bytes"));
            }
            if val.chars().any(|c| c.is_control()) {
                return Err(format!("{field} must not contain control characters"));
            }
            let trimmed = val.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                Ok(Some(trimmed.to_string()))
            }
        }
        None => Ok(None),
    }
}

fn describe_inactive_distiller_error(cfg: &DistillerConfig) -> String {
    match cfg.provider {
        DistillerProvider::GeminiCli => {
            if let Some(path) = cfg.effective_cli_path() {
                format!(
                    "Gemini CLI binary at `{path}` was not found or is not executable. Verify cli_path or clear it to auto-detect."
                )
            } else {
                "Gemini CLI binary (`gemini`) was not found on PATH. Install via `npm i -g @google/gemini-cli` or configure another distiller provider."
                    .to_string()
            }
        }
        DistillerProvider::AgyCli => {
            if let Some(path) = cfg.effective_cli_path() {
                format!(
                    "Antigravity CLI binary at `{path}` was not found or is not executable. Verify cli_path or clear it to auto-detect."
                )
            } else {
                "Antigravity CLI binary (`agy`) was not found. Install `~/.gemini/bin/agy` or configure another distiller provider."
                    .to_string()
            }
        }
        DistillerProvider::Ollama => {
            "Ollama distiller is incomplete: configure both base_url and model in Settings."
                .to_string()
        }
        DistillerProvider::OpenAiCompatible | DistillerProvider::Gemini => format!(
            "Distiller ({:?}) is incomplete: configure base_url, model, and api_key in Settings.",
            cfg.provider
        ),
    }
}

fn verify_regular_transcript_file(path: &Path) -> Result<String, String> {
    let meta = std::fs::metadata(path).map_err(|err| {
        format!(
            "session transcript file `{}` does not exist or cannot be read: {err}",
            path.display()
        )
    })?;
    if !meta.is_file() {
        return Err(format!(
            "session transcript path `{}` is not a regular file",
            path.display()
        ));
    }
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    Ok(canon.to_string_lossy().to_string())
}

fn pick_first_usable_session(
    sessions: Vec<Session>,
    unassigned_only: bool,
    first_missing_path: &mut Option<String>,
) -> Option<(Session, AgentSource, String)> {
    for sess in sessions {
        if unassigned_only && sess.workspace_id.is_some() {
            continue;
        }
        let Some(source) = AgentSource::from_tool_kind(sess.tool) else {
            continue;
        };
        match verify_regular_transcript_file(Path::new(&sess.log_path)) {
            Ok(canon) => return Some((sess, source, canon)),
            Err(_) => {
                if first_missing_path.is_none() {
                    *first_missing_path = Some(sess.log_path.clone());
                }
            }
        }
    }
    None
}

fn resolve_backfill_target_in_store(
    store: &GraftStore,
    current_active_ws: Option<String>,
    explicit_log_path: Option<&str>,
    explicit_ws: Option<&str>,
    explicit_topic: Option<&str>,
) -> Result<ResolvedBackfillTarget, String> {
    // Pre-validate explicit `(workspace_id, topic_id)` ownership before resolving session.
    let validated_explicit_topic = if let Some(tid) = explicit_topic {
        let topic = store.get_topic(tid).map_err(|e| e.to_string())?;
        if let Some(wid) = explicit_ws {
            if topic.workspace_id != wid {
                return Err(format!(
                    "topic `{tid}` does not belong to workspace `{wid}`"
                ));
            }
        }
        Some(topic)
    } else {
        if let Some(wid) = explicit_ws {
            store.get_workspace(wid).map_err(|e| e.to_string())?;
        }
        None
    };

    // Resolve target session + AgentSource + canonical transcript path.
    let (session, source, canonical_log_path) = if let Some(raw_path) = explicit_log_path {
        let mut found = store
            .get_session_by_log_path(raw_path)
            .map_err(|e| e.to_string())?;
        if found.is_none() {
            if let Ok(canon) = std::fs::canonicalize(raw_path) {
                let canon_str = canon.to_string_lossy().to_string();
                if canon_str != raw_path {
                    found = store
                        .get_session_by_log_path(&canon_str)
                        .map_err(|e| e.to_string())?;
                }
            }
        }

        let Some(sess) = found else {
            // Uniform error without probing filesystem existence on untracked paths
            // (prevents local file existence oracle over IPC).
            return Err(format!(
                "no tracked coding agent session found for log_path `{raw_path}`"
            ));
        };

        let source = AgentSource::from_tool_kind(sess.tool).ok_or_else(|| {
            format!(
                "session `{}` uses unsupported tool `{}` for transcript distillation",
                sess.id, sess.tool
            )
        })?;
        let canon_path = verify_regular_transcript_file(Path::new(&sess.log_path))?;
        (sess, source, canon_path)
    } else {
        let candidate_ws = validated_explicit_topic
            .as_ref()
            .map(|t| t.workspace_id.clone())
            .or_else(|| explicit_ws.map(String::from))
            .or_else(|| {
                current_active_ws
                    .as_deref()
                    .filter(|id| store.get_workspace(id).is_ok())
                    .map(String::from)
            })
            .or_else(|| resolve_initial_active_workspace_id(store));

        let mut first_missing: Option<String> = None;
        let picked = if let Some(ref ws_id) = candidate_ws {
            let active_rows = store
                .list_sessions(Some(ws_id), true, usize::MAX)
                .map_err(|e| e.to_string())?;
            let found_active = pick_first_usable_session(active_rows, false, &mut first_missing);
            if found_active.is_some() {
                found_active
            } else {
                let recent_rows = store
                    .list_sessions(Some(ws_id), false, usize::MAX)
                    .map_err(|e| e.to_string())?;
                let found_recent =
                    pick_first_usable_session(recent_rows, false, &mut first_missing);
                if found_recent.is_some() {
                    found_recent
                } else {
                    // Preserve strict workspace isolation while still allowing unmapped
                    // Antigravity sessions (`workspace_id == None`) to bind to the target
                    // workspace, scanning without `LIMIT 10` occlusion by other workspaces.
                    let unassigned_active = store
                        .list_sessions(None, true, usize::MAX)
                        .map_err(|e| e.to_string())?;
                    pick_first_usable_session(unassigned_active, true, &mut first_missing).or_else(
                        || {
                            store
                                .list_sessions(None, false, usize::MAX)
                                .ok()
                                .and_then(|rows| {
                                    pick_first_usable_session(rows, true, &mut first_missing)
                                })
                        },
                    )
                }
            }
        } else {
            let active_rows = store
                .list_sessions(None, true, usize::MAX)
                .map_err(|e| e.to_string())?;
            pick_first_usable_session(active_rows, false, &mut first_missing).or_else(|| {
                store
                    .list_sessions(None, false, usize::MAX)
                    .ok()
                    .and_then(|rows| pick_first_usable_session(rows, false, &mut first_missing))
            })
        };

        picked.ok_or_else(|| {
            if let Some(missing_path) = first_missing {
                format!(
                    "most recent session transcript file no longer exists on disk: `{missing_path}`"
                )
            } else {
                "no tracked coding agent session found for the active workspace; send a turn in Antigravity, Codex, or Claude Code first"
                    .to_string()
            }
        })?
    };

    // Resolve target `workspace_id` first and enforce strict cross-workspace isolation
    // BEFORE calling `ensure_active_topic` (so rejected calls never mutate SQLite):
    // 1. Explicit args (ownership already validated above)
    // 2. Session's `workspace_id` (if valid)
    // 3. Current active workspace / initial workspace fallback
    let workspace_id = if let Some(ref topic) = validated_explicit_topic {
        topic.workspace_id.clone()
    } else if let Some(wid) = explicit_ws {
        wid.to_string()
    } else {
        session
            .workspace_id
            .as_deref()
            .filter(|id| store.get_workspace(id).is_ok())
            .map(String::from)
            .or_else(|| {
                current_active_ws
                    .as_deref()
                    .filter(|id| store.get_workspace(id).is_ok())
                    .map(String::from)
            })
            .or_else(|| resolve_initial_active_workspace_id(store))
            .ok_or_else(|| {
                "no active workspace found; create or select a workspace first".to_string()
            })?
    };

    // Enforce cross-workspace isolation: reject distilling a session bound to another
    // existing workspace into `workspace_id` (while permitting unmapped `workspace_id == None`
    // or orphaned sessions whose prior workspace was deleted).
    if let Some(ref sess_ws) = session.workspace_id {
        if sess_ws != &workspace_id && store.get_workspace(sess_ws).is_ok() {
            return Err(format!(
                "session `{}` belongs to workspace `{sess_ws}` and cannot be distilled into workspace `{workspace_id}`",
                session.id
            ));
        }
    }

    let topic_id = if let Some(topic) = validated_explicit_topic {
        topic.id
    } else {
        resolve_topic_for_workspace(store, &workspace_id, &session)?
    };

    Ok(ResolvedBackfillTarget {
        workspace_id,
        topic_id,
        display_log_path: session.log_path,
        canonical_log_path,
        source,
        external_session_id: session.external_session_id,
    })
}

fn resolve_topic_for_workspace(
    store: &GraftStore,
    workspace_id: &str,
    session: &Session,
) -> Result<String, String> {
    // 1. Prefer the workspace's current non-archived active topic (consistent with
    //    `SessionWatcher` and `resolve_workspace_and_topic_in_store`) so switching active
    //    topics or completing an older topic never routes backfill into a stale session topic.
    if let Some(active) = store
        .get_active_topic(workspace_id)
        .map_err(|e| e.to_string())?
    {
        if active.status != TopicStatus::Archived {
            return Ok(active.id);
        }
    }

    // 2. Fallback to `session.topic_id` only when the workspace has no non-archived active
    //    topic AND the session's topic belongs to `workspace_id` and is still `Active`.
    if session.workspace_id.as_deref() == Some(workspace_id) {
        if let Some(ref sess_tid) = session.topic_id {
            if let Ok(topic) = store.get_topic(sess_tid) {
                if topic.workspace_id == workspace_id && topic.status == TopicStatus::Active {
                    return Ok(topic.id);
                }
            }
        }
    }

    // 3. Otherwise ensure an active topic exists for the workspace.
    let active = store
        .ensure_active_topic(workspace_id, "Active Session")
        .map_err(|e| e.to_string())?;
    Ok(active.id)
}

fn format_backfill_success_message(stats: &DistillApplyStats) -> String {
    let mut parts = Vec::new();
    if stats.nodes_created > 0 {
        parts.push(format!("+{} created", stats.nodes_created));
    }
    if stats.nodes_updated > 0 {
        parts.push(format!("~{} updated", stats.nodes_updated));
    }
    if stats.nodes_accepted > 0 {
        parts.push(format!("{} accepted", stats.nodes_accepted));
    }
    if stats.nodes_rejected > 0 {
        parts.push(format!("{} rejected", stats.nodes_rejected));
    }
    if stats.edges_created > 0 {
        parts.push(format!("+{} edges", stats.edges_created));
    }

    if parts.is_empty() {
        if stats.skipped_human_locked > 0 {
            format!(
                "Distillation completed; {} human-locked node(s) preserved unchanged.",
                stats.skipped_human_locked
            )
        } else {
            "Distillation completed; no new reasoning nodes extracted from recent turns."
                .to_string()
        }
    } else if stats.skipped_human_locked > 0 {
        format!(
            "Distilled session ({}; {} human-locked preserved).",
            parts.join(", "),
            stats.skipped_human_locked
        )
    } else {
        format!("Distilled session ({}).", parts.join(", "))
    }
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
    use graft_core::{
        AutoNodeInput, CreateNodeInput, EdgeKind, NodeKind, NodeStatus, ToolKind, UpdateNodeInput,
        UpsertNodeTranslationInput, UpsertSessionInput, VerdictBy,
    };
    use graft_watcher::{save_session_meta, PersistedSessionMeta, INTERNAL_DISTILL_SENTINEL};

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
            is_live_event: false,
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
            is_live_event: true,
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
                topic_routed: false,
                manual_workspace_pinned: false,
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
            is_live_event: true,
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
            is_live_event: true,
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

    #[test]
    fn first_run_cli_auto_enable_prefers_gemini_then_agy_and_never_overrides_saved_settings() {
        let agy_installed = CliDistillerStatus {
            provider: DistillerProvider::AgyCli,
            installed: true,
            binary_path: Some("/Users/dev/.gemini/bin/agy".to_string()),
            install_hint: "Install Antigravity CLI",
        };
        let gemini_installed = CliDistillerStatus {
            provider: DistillerProvider::GeminiCli,
            installed: true,
            binary_path: Some("/opt/homebrew/bin/gemini".to_string()),
            install_hint: "npm i -g @google/gemini-cli",
        };
        let gemini_missing = CliDistillerStatus {
            provider: DistillerProvider::GeminiCli,
            installed: false,
            binary_path: None,
            install_hint: "npm i -g @google/gemini-cli",
        };
        let agy_missing = CliDistillerStatus {
            provider: DistillerProvider::AgyCli,
            installed: false,
            binary_path: None,
            install_hint: "Install Antigravity CLI",
        };

        // 1. Both installed (even when AgyCli appears first) -> GeminiCli preferred!
        let store1 = GraftStore::open_in_memory().unwrap();
        let state1 = AppState::from_store_with_cli_detector(store1, || {
            vec![agy_installed.clone(), gemini_installed.clone()]
        });
        let s1 = state1.settings();
        assert!(s1.distiller.enabled);
        assert_eq!(s1.distiller.provider, DistillerProvider::GeminiCli);
        assert_eq!(s1.distiller.model, "");
        assert_eq!(
            s1.distiller.cli_path.as_deref(),
            Some("/opt/homebrew/bin/gemini")
        );

        // 2. Only AgyCli installed -> AgyCli fallback!
        let store2 = GraftStore::open_in_memory().unwrap();
        let state2 = AppState::from_store_with_cli_detector(store2, || {
            vec![gemini_missing.clone(), agy_installed.clone()]
        });
        let s2 = state2.settings();
        assert!(s2.distiller.enabled);
        assert_eq!(s2.distiller.provider, DistillerProvider::AgyCli);
        assert_eq!(s2.distiller.model, "");
        assert_eq!(
            s2.distiller.cli_path.as_deref(),
            Some("/Users/dev/.gemini/bin/agy")
        );

        // 3. Neither installed -> safe zero-error fallback (`enabled = false`).
        let store3 = GraftStore::open_in_memory().unwrap();
        let state3 = AppState::from_store_with_cli_detector(store3, || {
            vec![gemini_missing.clone(), agy_missing.clone()]
        });
        let s3 = state3.settings();
        assert!(!s3.distiller.enabled);
        assert_eq!(s3.distiller.cli_path, None);

        // 4. Saved user preference (`enabled: false`) in KV_SETTINGS_KEY MUST NEVER be overridden
        //    and detector MUST NOT even run!
        let store4 = GraftStore::open_in_memory().unwrap();
        let mut user_saved = AppSettings::default();
        user_saved.distiller.enabled = false;
        user_saved.distiller.provider = DistillerProvider::OpenAiCompatible;
        store4.set_setting_json(KV_SETTINGS_KEY, &user_saved).unwrap();

        let detector_called = Arc::new(AtomicBool::new(false));
        let called_flag = Arc::clone(&detector_called);
        let gemini_for_state4 = gemini_installed.clone();
        let agy_for_state4 = agy_installed.clone();
        let state4 = AppState::from_store_with_cli_detector(store4, move || {
            called_flag.store(true, Ordering::SeqCst);
            vec![gemini_for_state4, agy_for_state4]
        });
        assert!(
            !detector_called.load(Ordering::SeqCst),
            "CLI detector should not run when KV_SETTINGS_KEY already exists"
        );
        let s4 = state4.settings();
        assert!(
            !s4.distiller.enabled,
            "user-saved distiller.enabled=false must never be overridden"
        );
        assert_eq!(s4.distiller.provider, DistillerProvider::OpenAiCompatible);

        // 5. Legacy saved settings JSON (pre-cli_path field) with `enabled: false` stays respected.
        let store5 = GraftStore::open_in_memory().unwrap();
        store5
            .set_setting(
                KV_SETTINGS_KEY,
                r#"{"distiller":{"enabled":false,"provider":"open_ai_compatible","base_url":"https://api.openai.com/v1","api_key":null,"model":"gpt-4o-mini"}}"#,
            )
            .unwrap();
        let state5 = AppState::from_store_with_cli_detector(store5, || {
            vec![gemini_installed.clone()]
        });
        assert!(!state5.settings().distiller.enabled);
        assert_eq!(state5.settings().distiller.cli_path, None);

        // 6. Existing users with `app.active_workspace_id` / `app.sawtooth_config` already in
        //    `kv_settings` (but NO `app.settings` yet) STILL receive smart first-run auto-enable!
        let store6 = GraftStore::open_in_memory().unwrap();
        let existing_ws = store6
            .get_or_create_workspace("/tmp/graft-existing-user-ws", Some("existing"))
            .unwrap();
        store6
            .set_setting(KV_ACTIVE_WORKSPACE_KEY, &existing_ws.id)
            .unwrap();
        store6
            .set_setting_json(KV_SAWTOOTH_KEY, &SawtoothConfig::default())
            .unwrap();
        let state6 = AppState::from_store_with_cli_detector(store6, || {
            vec![gemini_installed.clone(), agy_installed.clone()]
        });
        let s6 = state6.settings();
        assert!(s6.distiller.enabled);
        assert_eq!(s6.distiller.provider, DistillerProvider::GeminiCli);
        assert_eq!(
            s6.distiller.cli_path.as_deref(),
            Some("/opt/homebrew/bin/gemini")
        );
    }

    #[test]
    fn app_settings_normalizes_distiller_cli_path_rejects_nul_and_preserves_in_ipc_redaction() {
        // Trims surrounding spaces and preserves provider + cli_path through redacted_for_ipc.
        let mut settings = AppSettings::default();
        settings.distiller.enabled = true;
        settings.distiller.provider = DistillerProvider::GeminiCli;
        settings.distiller.model = "  gemini-2.5-flash  ".to_string();
        settings.distiller.cli_path = Some("  /opt/homebrew/bin/gemini  ".to_string());
        settings.distiller.api_key = Some("sk-leftover-key".to_string());

        let clean = settings.validate_and_normalize().unwrap();
        assert_eq!(clean.distiller.model, "gemini-2.5-flash");
        assert_eq!(
            clean.distiller.cli_path.as_deref(),
            Some("/opt/homebrew/bin/gemini")
        );

        let ipc = clean.redacted_for_ipc();
        assert_eq!(ipc.distiller.provider, DistillerProvider::GeminiCli);
        assert_eq!(
            ipc.distiller.cli_path.as_deref(),
            Some("/opt/homebrew/bin/gemini")
        );
        assert_eq!(
            ipc.distiller.api_key.as_deref(),
            Some(REDACTED_SECRET_SENTINEL)
        );

        // Spaces-only cli_path normalizes to None; clean `~/` home-relative paths are accepted.
        let mut empty_cli = AppSettings::default();
        empty_cli.distiller.provider = DistillerProvider::AgyCli;
        empty_cli.distiller.model = "".to_string();
        empty_cli.distiller.cli_path = Some("    ".to_string());
        let clean_empty = empty_cli.validate_and_normalize().unwrap();
        assert_eq!(clean_empty.distiller.cli_path, None);
        assert_eq!(
            clean_empty.redacted_for_ipc().distiller.provider,
            DistillerProvider::AgyCli
        );

        let mut tilde_cli = AppSettings::default();
        tilde_cli.distiller.provider = DistillerProvider::AgyCli;
        tilde_cli.distiller.cli_path = Some("  ~/.gemini/bin/agy  ".to_string());
        assert_eq!(
            tilde_cli
                .validate_and_normalize()
                .unwrap()
                .distiller
                .cli_path
                .as_deref(),
            Some("~/.gemini/bin/agy")
        );

        // Rejects NUL bytes anywhere in cli_path (including bare "\0").
        for bad_nul in ["/opt/bin/gemini\0bad", " \0 "] {
            let mut s = AppSettings::default();
            s.distiller.cli_path = Some(bad_nul.to_string());
            assert!(
                s.validate_and_normalize().unwrap_err().contains("NUL"),
                "expected NUL error for `{bad_nul:?}`"
            );
        }

        // Rejects leading, trailing, and embedded control characters BEFORE trim().
        for bad_ctrl in [
            "/opt/bin/gemini\n--evil",
            "\n/opt/bin/gemini",
            "/opt/bin/gemini\r",
            "   \t ",
        ] {
            let mut s = AppSettings::default();
            s.distiller.cli_path = Some(bad_ctrl.to_string());
            assert!(
                s.validate_and_normalize().unwrap_err().contains("control"),
                "expected control char error for `{bad_ctrl:?}`"
            );
        }

        // Rejects HTTP(S) URLs, relative paths, bare `~`, `~user/`, and `..` traversal.
        for bad_path in [
            "http://127.0.0.1:8080/gemini",
            "HTTPS://example.com/gemini",
            "gemini",
            "./gemini",
            "../bin/gemini",
            "bin/gemini",
            "~",
            "~/",
            "~root/bin/gemini",
            "~//etc/passwd",
            "~/../bin/gemini",
            "/opt/bin/../../bin/sh",
            "/opt/bin/..",
        ] {
            let mut s = AppSettings::default();
            s.distiller.cli_path = Some(bad_path.to_string());
            assert!(
                s.validate_and_normalize().is_err(),
                "expected syntax rejection for `{bad_path}`"
            );
        }

        // Rejects flag-like, control-char, or whitespace-containing CLI model identifiers.
        for bad_model in ["--yolo", "gemini 2.5", "\ngemini", "gemini\0x"] {
            let mut s = AppSettings::default();
            s.distiller.provider = DistillerProvider::GeminiCli;
            s.distiller.model = bad_model.to_string();
            assert!(
                s.validate_and_normalize().is_err(),
                "expected CLI model rejection for `{bad_model:?}`"
            );
        }

        // Rejects non-HTTP(S) paths/schemeless hosts and NUL/control chars in `distiller.base_url`
        // so `base_url` can NEVER shadow `cli_path` via `effective_cli_path()`.
        for bad_base_url in [
            "/opt/bin/../../bin/sh",
            "/bin/sh",
            "127.0.0.1:11434",
            "localhost:11434",
            "file:///bin/sh",
            "https://api.openai.com/v1\n",
            "\rhttp://127.0.0.1:11434",
            "https://api.openai.com\0/v1",
        ] {
            let mut s = AppSettings::default();
            s.distiller.provider = DistillerProvider::GeminiCli;
            s.distiller.cli_path = None;
            s.distiller.base_url = bad_base_url.to_string();
            assert!(
                s.validate_and_normalize().is_err(),
                "expected distiller.base_url rejection for `{bad_base_url:?}`"
            );
        }

        // Empty (or spaces-only) and valid http(s):// base_url values are accepted.
        for ok_base_url in [
            "",
            "   ",
            "http://127.0.0.1:11434",
            "  HTTPS://api.openai.com/v1  ",
        ] {
            let mut s = AppSettings::default();
            s.distiller.base_url = ok_base_url.to_string();
            let clean_url = s.validate_and_normalize().unwrap();
            assert_eq!(clean_url.distiller.base_url, ok_base_url.trim());
            assert_eq!(clean_url.distiller.effective_cli_path(), None);
        }
    }

    #[cfg(unix)]
    fn write_mock_cli_script(dir: &Path, name: &str, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join(name);
        std::fs::write(&path, body).unwrap();
        let mut perms = std::fs::metadata(&path).unwrap().permissions();
        perms.set_mode(0o700);
        std::fs::set_permissions(&path, perms).unwrap();
        path
    }

    fn write_antigravity_transcript(path: &Path, turns: usize, include_sentinel: bool) {
        let mut out = String::new();
        for i in 1..=turns {
            let user_text = if include_sentinel && i == 1 {
                format!("{INTERNAL_DISTILL_SENTINEL}\nInternal distill prompt")
            } else {
                format!("<USER_REQUEST>Design turn #{i}: evaluate SQLite WAL strategy</USER_REQUEST>")
            };
            out.push_str(
                &serde_json::json!({
                    "type": "USER_INPUT",
                    "created_at": format!("2026-12-29T20:0{i}:00Z"),
                    "content": user_text
                })
                .to_string(),
            );
            out.push('\n');
            out.push_str(
                &serde_json::json!({
                    "type": "PLANNER_RESPONSE",
                    "created_at": format!("2026-12-29T20:0{i}:10Z"),
                    "model": "gemini-2.5-pro",
                    "input_tokens": 1200 * i,
                    "cache_read_tokens": 400 * i,
                    "output_tokens": 180,
                    "content": format!("Assistant analysis #{i}: WAL mode is required for concurrent readers.")
                })
                .to_string(),
            );
            out.push('\n');
        }
        std::fs::write(path, out).unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn distill_session_backfill_validation_and_inflight_dedup_guard() {
        let tmp = std::env::temp_dir().join(format!("graft-bf-guard-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();

        let store = GraftStore::open_in_memory().unwrap();
        let ws_a = store
            .get_or_create_workspace("/tmp/graft-bf-ws-a", Some("ws-a"))
            .unwrap();
        let topic_a = store.create_topic(&ws_a.id, "Topic A", "", true).unwrap();
        let archived_a = store
            .create_topic(&ws_a.id, "Archived A", "", false)
            .unwrap();
        store.archive_topic(&archived_a.id).unwrap();

        let ws_b = store
            .get_or_create_workspace("/tmp/graft-bf-ws-b", Some("ws-b"))
            .unwrap();
        let topic_b = store.create_topic(&ws_b.id, "Topic B", "", true).unwrap();

        let log_a = tmp.join("session-a.jsonl");
        let log_b = tmp.join("session-b.jsonl");
        let log_internal = tmp.join("session-internal.jsonl");
        let untracked_file = tmp.join("untracked.jsonl");
        write_antigravity_transcript(&log_a, 2, false);
        write_antigravity_transcript(&log_b, 2, false);
        write_antigravity_transcript(&log_internal, 1, true);
        write_antigravity_transcript(&untracked_file, 1, false);

        for (ws_id, tid, path, sid) in [
            (&ws_a.id, Some(topic_a.id.clone()), &log_a, "conv-a"),
            (&ws_b.id, Some(topic_b.id.clone()), &log_b, "conv-b"),
            (
                &ws_a.id,
                Some(topic_a.id.clone()),
                &log_internal,
                "conv-internal",
            ),
        ] {
            store
                .upsert_session(UpsertSessionInput {
                    workspace_id: Some(ws_id.clone()),
                    topic_id: tid,
                    tool: ToolKind::Antigravity,
                    external_session_id: Some(sid.to_string()),
                    log_path: path.to_string_lossy().to_string(),
                    cwd: Some(ws_a.root_path.clone()),
                    input_tokens: 2_000,
                    output_tokens: 200,
                    cached_tokens: 0,
                    total_tokens: 2_200,
                    byte_offset: 100,
                    line_cursor: 2,
                    epoch: 0,
                    is_active: true,
                    last_event_at: None,
                })
                .unwrap();
        }

        let state = Arc::new(AppState::from_store(store));
        state.set_active_workspace_async(ws_a.id.clone()).await.unwrap();

        // 1. Disabled distiller fails fast with actionable error.
        let err_disabled = state
            .distill_session_backfill_async(
                Some(log_a.to_string_lossy().to_string()),
                None,
                None,
                None,
            )
            .await
            .unwrap_err();
        assert!(err_disabled.to_ascii_lowercase().contains("disabled"));

        // 2. Setting a missing cli_path is rejected immediately by `update_settings`;
        //    if a previously valid binary is later deleted on disk, backfill fails cleanly.
        let mut bad_cfg = state.settings_for_ipc();
        bad_cfg.distiller.enabled = true;
        bad_cfg.distiller.provider = DistillerProvider::GeminiCli;
        bad_cfg.distiller.model.clear();
        bad_cfg.distiller.cli_path =
            Some(tmp.join("does-not-exist").to_string_lossy().to_string());
        assert!(state.update_settings(bad_cfg).await.is_err());

        let transient_cli = write_mock_cli_script(&tmp, "transient-gemini", "#!/bin/sh\nexit 0\n");
        let mut transient_cfg = state.settings_for_ipc();
        transient_cfg.distiller.enabled = true;
        transient_cfg.distiller.provider = DistillerProvider::GeminiCli;
        transient_cfg.distiller.model.clear();
        transient_cfg.distiller.cli_path = Some(transient_cli.to_string_lossy().to_string());
        state.update_settings(transient_cfg).await.unwrap();
        std::fs::remove_file(&transient_cli).unwrap();
        let err_missing_bin = state
            .distill_session_backfill_async(
                Some(log_a.to_string_lossy().to_string()),
                None,
                None,
                None,
            )
            .await
            .unwrap_err();
        assert!(err_missing_bin.contains("not found") || err_missing_bin.contains("executable"));

        // Configure a slow executable mock CLI script that logs every invocation to `hits.log`.
        let hits_file = tmp.join("hits.log");
        let slow_cli = write_mock_cli_script(
            &tmp,
            "mock-slow-gemini",
            &format!(
                "#!/bin/sh\ncat >/dev/null\necho hit >> \"{}\"\nsleep 0.35\necho '{{\"status\":\"SUCCESS\",\"response\":\"{{\\\"nodes_to_upsert\\\":[{{\\\"kind\\\":\\\"premise\\\",\\\"title\\\":\\\"Concurrent check ok\\\",\\\"detail\\\":\\\"Dedup worked\\\"}}]}}\"}}'\n",
                hits_file.display()
            ),
        );
        let mut live_cfg = state.settings_for_ipc();
        live_cfg.distiller.enabled = true;
        live_cfg.distiller.provider = DistillerProvider::GeminiCli;
        live_cfg.distiller.model.clear();
        live_cfg.distiller.cli_path = Some(slow_cli.to_string_lossy().to_string());
        state.update_settings(live_cfg).await.unwrap();

        // 3. Reject empty, NUL, control chars, relative/traversal log_path, uniform untracked error,
        //    and cross-workspace topic mismatch.
        assert!(state
            .distill_session_backfill_async(Some("   ".to_string()), None, None, None)
            .await
            .unwrap_err()
            .contains("empty"));
        assert!(state
            .distill_session_backfill_async(Some("/tmp/a\0b.jsonl".to_string()), None, None, None)
            .await
            .unwrap_err()
            .contains("NUL"));
        assert!(state
            .distill_session_backfill_async(
                Some("\n/tmp/leading-newline.jsonl".to_string()),
                None,
                None,
                None,
            )
            .await
            .unwrap_err()
            .contains("control"));
        assert!(state
            .distill_session_backfill_async(Some("relative.jsonl".to_string()), None, None, None)
            .await
            .unwrap_err()
            .contains("absolute"));
        assert!(state
            .distill_session_backfill_async(
                Some("/tmp/dir/../escape.jsonl".to_string()),
                None,
                None,
                None,
            )
            .await
            .unwrap_err()
            .contains(".."));

        // Nonexistent path AND existing untracked file MUST produce the exact same uniform error
        // (no local filesystem existence oracle).
        let missing_path = tmp.join("missing.jsonl").to_string_lossy().to_string();
        let err_missing = state
            .distill_session_backfill_async(Some(missing_path.clone()), None, None, None)
            .await
            .unwrap_err();
        let untracked_path_str = untracked_file.to_string_lossy().to_string();
        let err_untracked = state
            .distill_session_backfill_async(Some(untracked_path_str.clone()), None, None, None)
            .await
            .unwrap_err();
        assert_eq!(
            err_missing,
            format!("no tracked coding agent session found for log_path `{missing_path}`")
        );
        assert_eq!(
            err_untracked,
            format!("no tracked coding agent session found for log_path `{untracked_path_str}`")
        );

        assert!(state
            .distill_session_backfill_async(
                Some(log_a.to_string_lossy().to_string()),
                Some(ws_a.id.clone()),
                Some(topic_b.id.clone()),
                None,
            )
            .await
            .unwrap_err()
            .contains("does not belong"));

        // 4. Archived explicit topic & internal sentinel return applied=false without spawning CLI!
        let archived_res = state
            .distill_session_backfill_async(
                Some(log_a.to_string_lossy().to_string()),
                Some(ws_a.id.clone()),
                Some(archived_a.id.clone()),
                None,
            )
            .await
            .unwrap();
        assert!(!archived_res.result.applied);
        assert!(archived_res.completed_event.is_none());
        assert!(archived_res.result.message.to_ascii_lowercase().contains("archived"));

        let internal_res = state
            .distill_session_backfill_async(
                Some(log_internal.to_string_lossy().to_string()),
                Some(ws_a.id.clone()),
                Some(topic_a.id.clone()),
                None,
            )
            .await
            .unwrap();
        assert!(!internal_res.result.applied);
        assert!(internal_res.completed_event.is_none());
        assert!(
            !hits_file.exists(),
            "archived topic and internal sentinel must not spawn CLI"
        );

        // 5. Direct RAII guard verification + concurrent double-click dedup vs non-overlapping concurrency.
        {
            let _g1 = state
                .try_acquire_backfill_guard("/tmp/k.jsonl".to_string(), "t1".to_string())
                .unwrap();
            assert!(state
                .try_acquire_backfill_guard("/tmp/k.jsonl".to_string(), "t1".to_string())
                .is_err());
            // Distinct topic or path succeeds concurrently.
            let _g2 = state
                .try_acquire_backfill_guard("/tmp/k.jsonl".to_string(), "t2".to_string())
                .unwrap();
        }
        // Re-acquiring succeeds immediately after drop.
        drop(
            state
                .try_acquire_backfill_guard("/tmp/k.jsonl".to_string(), "t1".to_string())
                .unwrap(),
        );

        // Fire two concurrent calls for the EXACT same `(log_a, topic_a)` plus one for `(log_b, topic_b)`.
        let s1 = Arc::clone(&state);
        let s2 = Arc::clone(&state);
        let s3 = Arc::clone(&state);
        let p_a1 = log_a.to_string_lossy().to_string();
        let p_a2 = log_a.to_string_lossy().to_string();
        let p_b = log_b.to_string_lossy().to_string();
        let t_a1 = topic_a.id.clone();
        let t_a2 = topic_a.id.clone();
        let t_b = topic_b.id.clone();

        let f1 = tokio::spawn(async move {
            s1.distill_session_backfill_async(Some(p_a1), None, Some(t_a1), Some(10))
                .await
        });
        // Give f1 a brief moment to enter the flight guard, then fire duplicate f2 + independent f3.
        tokio::time::sleep(Duration::from_millis(60)).await;
        let f2 = tokio::spawn(async move {
            s2.distill_session_backfill_async(Some(p_a2), None, Some(t_a2), Some(10))
                .await
        });
        let f3 = tokio::spawn(async move {
            s3.distill_session_backfill_async(Some(p_b), None, Some(t_b), Some(10))
                .await
        });

        let (r1, r2, r3) = tokio::join!(f1, f2, f3);
        let r1 = r1.unwrap();
        let r2 = r2.unwrap();
        let r3 = r3.unwrap();

        assert!(r1.is_ok(), "first backfill call should succeed: {r1:?}");
        assert!(
            r2.as_ref()
                .unwrap_err()
                .contains("already in progress"),
            "duplicate concurrent call must be rejected by in-flight guard: {r2:?}"
        );
        assert!(
            r3.is_ok(),
            "non-overlapping session backfill should proceed concurrently: {r3:?}"
        );

        // CLI was invoked exactly twice (once for log_a, once for log_b — never twice for log_a).
        let hit_lines = std::fs::read_to_string(&hits_file)
            .unwrap()
            .lines()
            .count();
        assert_eq!(hit_lines, 2, "expected exactly 2 CLI invocations, got {hit_lines}");

        // After completion, a subsequent call for `(log_a, topic_a)` succeeds cleanly again.
        let retry = state
            .distill_session_backfill_async(
                Some(log_a.to_string_lossy().to_string()),
                None,
                Some(topic_a.id.clone()),
                Some(10),
            )
            .await
            .unwrap();
        assert!(retry.result.applied);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn distill_session_backfill_end_to_end_with_mock_cli_preserves_human_locked_nodes() {
        let tmp = std::env::temp_dir().join(format!("graft-bf-e2e-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();

        let store = GraftStore::open_in_memory().unwrap();
        let ws = store
            .get_or_create_workspace("/tmp/graft-bf-e2e-ws", Some("e2e-ws"))
            .unwrap();
        let topic = store.create_topic(&ws.id, "SQLite Hardening", "", true).unwrap();

        // Create a human-locked RedLine node that auto-distillation MUST NEVER overwrite or reject.
        let mut locked_input = CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::RedLine,
            "Never disable SQLite WAL mode",
        );
        locked_input.detail = "Verified human architectural constraint".to_string();
        locked_input.status = NodeStatus::Accepted;
        locked_input.verdict_by = Some(VerdictBy::Human);
        locked_input.human_locked = true;
        let locked_node = store.create_node(locked_input).unwrap();

        // Create an unlocked auto Proposal node that backfill CAN legitimately update.
        let mut unlocked_auto = AutoNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Proposal,
            "Initial draft proposal",
            "Pending verification",
        );
        unlocked_auto.source_tool = Some(ToolKind::Antigravity);
        let unlocked_id = match store.upsert_auto_node(unlocked_auto).unwrap() {
            graft_core::AutoUpsertResult::Created { node, .. } => node.id,
            other => panic!("expected Created, got {other:?}"),
        };

        // Write a real Antigravity transcript on disk and register it as the workspace's recent
        // session (with `is_active: false` and `topic_id: None` to also test fallback session &
        // `ensure_active_topic` resolution when `log_path` / `workspace_id` / `topic_id` are None!).
        let transcript_path = tmp.join("antigravity-e2e.jsonl");
        write_antigravity_transcript(&transcript_path, 3, false);

        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws.id.clone()),
                topic_id: None,
                tool: ToolKind::Antigravity,
                external_session_id: Some("conv-e2e-1".to_string()),
                log_path: transcript_path.to_string_lossy().to_string(),
                cwd: Some(ws.root_path.clone()),
                input_tokens: 4_500,
                output_tokens: 540,
                cached_tokens: 1_200,
                total_tokens: 5_040,
                byte_offset: 600,
                line_cursor: 6,
                epoch: 0,
                is_active: false,
                last_event_at: None,
            })
            .unwrap();

        let delta_payload = serde_json::json!({
            "nodes_to_upsert": [
                {
                    "id": locked_node.id,
                    "kind": "red_line",
                    "title": "HACKED BY AUTO DISTILLER",
                    "detail": "Should never land!",
                    "status": "rejected"
                },
                {
                    "id": unlocked_id,
                    "kind": "proposal",
                    "title": "Refined WAL pool proposal",
                    "detail": "Updated from backfilled conversation turns",
                    "status": "proposed"
                },
                {
                    "temp_id": "new_goal",
                    "kind": "goal",
                    "title": "Backfill reasoning graph via headless Gemini CLI",
                    "detail": "Extracted end-to-end from existing session transcript",
                    "file_anchors": ["src-tauri/src/state.rs"]
                }
            ],
            "rejections": [
                {
                    "node_id": locked_node.id,
                    "reason": "Model wrongly tried to reject human lock"
                }
            ],
            "edges": [
                {
                    "from_id": unlocked_id,
                    "to_id": "new_goal",
                    "kind": "based_on"
                }
            ]
        });
        let envelope_json = serde_json::json!({
            "status": "SUCCESS",
            "response": delta_payload.to_string()
        });
        let envelope_file = tmp.join("mock-response.json");
        std::fs::write(&envelope_file, envelope_json.to_string()).unwrap();

        let mock_cli = write_mock_cli_script(
            &tmp,
            "mock-gemini-e2e",
            &format!(
                "#!/bin/sh\ncat >/dev/null\ncat \"{}\"\n",
                envelope_file.display()
            ),
        );

        let state = AppState::from_store(store);
        state.set_active_workspace_async(ws.id.clone()).await.unwrap();

        let mut cfg = state.settings_for_ipc();
        cfg.distiller.enabled = true;
        cfg.distiller.provider = DistillerProvider::GeminiCli;
        cfg.distiller.model.clear();
        cfg.distiller.cli_path = Some(mock_cli.to_string_lossy().to_string());
        state.update_settings(cfg).await.unwrap();

        // Invoke with all-None args -> auto-resolves active workspace's recent session & topic!
        let outcome = state
            .distill_session_backfill_async(None, None, None, None)
            .await
            .unwrap();

        assert!(outcome.result.applied);
        assert_eq!(outcome.result.workspace_id, ws.id);
        assert_eq!(outcome.result.topic_id, topic.id);
        assert_eq!(
            outcome.result.log_path,
            transcript_path.to_string_lossy().to_string()
        );
        assert_eq!(outcome.result.stats.nodes_created, 1);
        assert_eq!(outcome.result.stats.nodes_updated, 1);
        assert_eq!(outcome.result.stats.edges_created, 1);
        assert!(
            outcome.result.stats.skipped_human_locked >= 1,
            "expected human_locked node skips >= 1, got {:?}",
            outcome.result.stats
        );
        assert!(outcome.result.message.contains("human-locked"));
        assert!(outcome.topic_revision.is_some());

        let completed_ev = outcome
            .completed_event
            .expect("completed_event must be populated when applied=true");
        assert_eq!(completed_ev.workspace_id, ws.id);
        assert_eq!(completed_ev.topic_id, topic.id);
        assert_eq!(completed_ev.source, AgentSource::Antigravity);
        assert_eq!(
            completed_ev.external_session_id.as_deref(),
            Some("conv-e2e-1")
        );
        assert_eq!(completed_ev.stats, outcome.result.stats);

        // Verify GraftStore state directly: human_locked node is 100% intact, new node & edge landed!
        let graph = state
            .with_store_blocking({
                let ws_id = ws.id.clone();
                let tid = topic.id.clone();
                move |s| s.get_topic_graph(&ws_id, &tid).map_err(|e| e.to_string())
            })
            .await
            .unwrap();

        let stored_locked = graph
            .nodes
            .iter()
            .find(|n| n.id == locked_node.id)
            .expect("locked node must still exist");
        assert_eq!(stored_locked.title, "Never disable SQLite WAL mode");
        assert_eq!(
            stored_locked.detail,
            "Verified human architectural constraint"
        );
        assert_eq!(stored_locked.status, NodeStatus::Accepted);
        assert!(stored_locked.human_locked);

        let stored_updated = graph
            .nodes
            .iter()
            .find(|n| n.id == unlocked_id)
            .expect("unlocked auto node must exist");
        assert_eq!(stored_updated.title, "Initial draft proposal");
        assert_eq!(
            stored_updated.detail,
            "Updated from backfilled conversation turns"
        );

        assert!(graph
            .nodes
            .iter()
            .any(|n| n.title == "Backfill reasoning graph via headless Gemini CLI"));
        assert_eq!(graph.edges.len(), 1);

        // Verify DashboardState exposes cli_distillers cleanly via spawn_blocking.
        let dashboard = state.build_dashboard_state_async().await.unwrap();
        assert_eq!(dashboard.cli_distillers.len(), 2);
        assert!(dashboard
            .cli_distillers
            .iter()
            .any(|c| c.provider == DistillerProvider::GeminiCli));
        assert!(dashboard
            .cli_distillers
            .iter()
            .any(|c| c.provider == DistillerProvider::AgyCli));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cross_workspace_session_isolation_unmapped_antigravity_binding_and_past_limit_10() {
        let tmp = std::env::temp_dir().join(format!("graft-bf-iso-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();

        let mock_cli = write_mock_cli_script(
            &tmp,
            "mock-iso-cli",
            r#"#!/bin/sh
cat >/dev/null
echo '{"status":"SUCCESS","response":"{\"nodes_to_upsert\":[{\"kind\":\"premise\",\"title\":\"Isolated backfill ok\",\"detail\":\"Verified workspace isolation\"}]}"}'
"#,
        );

        let store = GraftStore::open_in_memory().unwrap();
        let ws_a = store
            .get_or_create_workspace("/tmp/graft-iso-ws-a", Some("ws-a"))
            .unwrap();
        let topic_a = store.create_topic(&ws_a.id, "Topic A", "", true).unwrap();
        let ws_a_no_topics = store
            .get_or_create_workspace("/tmp/graft-iso-ws-empty", Some("ws-empty"))
            .unwrap();

        let ws_b = store
            .get_or_create_workspace("/tmp/graft-iso-ws-b", Some("ws-b"))
            .unwrap();
        let topic_b = store.create_topic(&ws_b.id, "Topic B", "", true).unwrap();

        let ws_deleted = store
            .get_or_create_workspace("/tmp/graft-iso-ws-del", Some("ws-del"))
            .unwrap();

        let log_b = tmp.join("ws-b-session.jsonl");
        let log_unmapped = tmp.join("unmapped-ag.jsonl");
        let log_orphaned = tmp.join("orphaned-ag.jsonl");
        write_antigravity_transcript(&log_b, 2, false);
        write_antigravity_transcript(&log_unmapped, 2, false);
        write_antigravity_transcript(&log_orphaned, 2, false);

        // Insert ws_b session (explicitly owned by ws_b).
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws_b.id.clone()),
                topic_id: Some(topic_b.id.clone()),
                tool: ToolKind::Antigravity,
                external_session_id: Some("conv-b".to_string()),
                log_path: log_b.to_string_lossy().to_string(),
                cwd: Some(ws_b.root_path.clone()),
                input_tokens: 1_500,
                output_tokens: 100,
                cached_tokens: 0,
                total_tokens: 1_600,
                byte_offset: 100,
                line_cursor: 2,
                epoch: 0,
                is_active: true,
                last_event_at: Some("2026-12-29T21:00:00.000000Z".to_string()),
            })
            .unwrap();

        // Insert 12 newer active sessions in ws_b so `LIMIT 10` would occlude older unmapped sessions.
        for i in 1..=12_usize {
            let extra_log = tmp.join(format!("ws-b-extra-{i:02}.jsonl"));
            write_antigravity_transcript(&extra_log, 1, false);
            store
                .upsert_session(UpsertSessionInput {
                    workspace_id: Some(ws_b.id.clone()),
                    topic_id: Some(topic_b.id.clone()),
                    tool: ToolKind::Codex,
                    external_session_id: Some(format!("conv-b-extra-{i}")),
                    log_path: extra_log.to_string_lossy().to_string(),
                    cwd: Some(ws_b.root_path.clone()),
                    input_tokens: 1_000,
                    output_tokens: 100,
                    cached_tokens: 0,
                    total_tokens: 1_100,
                    byte_offset: 50,
                    line_cursor: 1,
                    epoch: 0,
                    is_active: true,
                    last_event_at: Some(format!("2026-12-29T22:{i:02}:00.000000Z")),
                })
                .unwrap();
        }

        let state = AppState::from_store(store);
        state.set_active_workspace_async(ws_a.id.clone()).await.unwrap();

        let mut cfg = state.settings_for_ipc();
        cfg.distiller.enabled = true;
        cfg.distiller.provider = DistillerProvider::GeminiCli;
        cfg.distiller.model.clear();
        cfg.distiller.cli_path = Some(mock_cli.to_string_lossy().to_string());
        state.update_settings(cfg).await.unwrap();

        // 1. Cross-workspace leak prevention (ALL 3 call shapes MUST reject without mutating DB!).
        let log_b_str = log_b.to_string_lossy().to_string();
        for (ws_arg, topic_arg) in [
            (Some(ws_a.id.clone()), Some(topic_a.id.clone())),
            (Some(ws_a_no_topics.id.clone()), None),
            (None, Some(topic_a.id.clone())),
        ] {
            let err = state
                .distill_session_backfill_async(Some(log_b_str.clone()), ws_arg, topic_arg, None)
                .await
                .unwrap_err();
            assert!(
                err.contains("belongs to workspace"),
                "expected cross-workspace rejection, got: {err}"
            );
        }
        // Verify rejected `(Some(log_b), Some(ws_a_no_topics), None)` did NOT create a stray topic!
        let ws_empty_topics = state
            .with_store_blocking({
                let wid = ws_a_no_topics.id.clone();
                move |s| s.list_topics(&wid, true).map_err(|e| e.to_string())
            })
            .await
            .unwrap();
        assert!(
            ws_empty_topics.is_empty(),
            "rejected cross-workspace backfill must not create a topic"
        );

        // 2. When ws_a has NO sessions and NO unmapped sessions exist (only ws_b's 13 sessions),
        //    calling with explicit `(None, Some(ws_a), Some(topic_a))` MUST NOT steal ws_b's sessions!
        let no_steal_err = state
            .distill_session_backfill_async(None, Some(ws_a.id.clone()), Some(topic_a.id.clone()), None)
            .await
            .unwrap_err();
        assert!(
            no_steal_err.contains("no tracked coding agent session"),
            "must never fall back to another workspace's sessions: {no_steal_err}"
        );

        // 3. Insert an orphaned session whose workspace is deleted (`ON DELETE SET NULL`),
        //    and verify it CAN bind explicitly into ws_a/topic_a.
        let deleted_ws_id = ws_deleted.id.clone();
        let log_orphaned_str = log_orphaned.to_string_lossy().to_string();
        state
            .with_store_blocking({
                let dws = deleted_ws_id.clone();
                let p = log_orphaned_str.clone();
                move |s| {
                    s.upsert_session(UpsertSessionInput {
                        workspace_id: Some(dws.clone()),
                        topic_id: None,
                        tool: ToolKind::Antigravity,
                        external_session_id: Some("conv-orphan".to_string()),
                        log_path: p,
                        cwd: None,
                        input_tokens: 1_000,
                        output_tokens: 100,
                        cached_tokens: 0,
                        total_tokens: 1_100,
                        byte_offset: 50,
                        line_cursor: 1,
                        epoch: 0,
                        is_active: false,
                        last_event_at: Some("2026-12-29T19:00:00.000000Z".to_string()),
                    })
                    .map_err(|e| e.to_string())?;
                    s.delete_workspace(&dws).map_err(|e| e.to_string())?;
                    Ok(())
                }
            })
            .await
            .unwrap();

        let orphan_ok = state
            .distill_session_backfill_async(
                Some(log_orphaned_str),
                Some(ws_a.id.clone()),
                Some(topic_a.id.clone()),
                None,
            )
            .await
            .unwrap();
        assert!(orphan_ok.result.applied);
        assert_eq!(orphan_ok.result.workspace_id, ws_a.id);
        assert_eq!(orphan_ok.result.topic_id, topic_a.id);

        // 4. Insert an older unmapped Antigravity session (`workspace_id == None`) occluded behind
        //    12+ newer ws_b sessions: calling with EXPLICIT `(None, Some(ws_a), Some(topic_a))`
        //    MUST find and distill it into `(ws_a, topic_a)`!
        let log_unmapped_str = log_unmapped.to_string_lossy().to_string();
        state
            .with_store_blocking({
                let p = log_unmapped_str.clone();
                move |s| {
                    s.upsert_session(UpsertSessionInput {
                        workspace_id: None,
                        topic_id: None,
                        tool: ToolKind::Antigravity,
                        external_session_id: Some("conv-unmapped".to_string()),
                        log_path: p,
                        cwd: None,
                        input_tokens: 2_000,
                        output_tokens: 150,
                        cached_tokens: 0,
                        total_tokens: 2_150,
                        byte_offset: 120,
                        line_cursor: 2,
                        epoch: 0,
                        is_active: true,
                        last_event_at: Some("2026-12-29T20:00:00.000000Z".to_string()),
                    })
                    .map_err(|e| e.to_string())?;
                    Ok(())
                }
            })
            .await
            .unwrap();

        let unmapped_auto = state
            .distill_session_backfill_async(None, Some(ws_a.id.clone()), Some(topic_a.id.clone()), None)
            .await
            .unwrap();
        assert!(unmapped_auto.result.applied);
        assert_eq!(unmapped_auto.result.workspace_id, ws_a.id);
        assert_eq!(unmapped_auto.result.topic_id, topic_a.id);
        assert_eq!(unmapped_auto.result.log_path, log_unmapped_str);

        // Explicit `log_path` for unmapped session also binds cleanly into ws_a/topic_a.
        let unmapped_explicit = state
            .distill_session_backfill_async(
                Some(log_unmapped_str),
                Some(ws_a.id.clone()),
                Some(topic_a.id.clone()),
                None,
            )
            .await
            .unwrap();
        assert!(unmapped_explicit.result.applied);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn update_settings_validates_cli_path_on_disk_handles_symlinks_deleted_binary_and_http_cli_secret_roundtrip() {
        use std::os::unix::fs::{symlink, PermissionsExt};

        let tmp = std::env::temp_dir().join(format!("graft-cli-disk-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let db_path = tmp.join("settings.db");

        // Prepare test filesystem fixtures: directory, non-executable file, valid executable,
        // valid symlink to executable, and broken symlink.
        let sub_dir = tmp.join("a-directory");
        std::fs::create_dir_all(&sub_dir).unwrap();

        let non_exec = tmp.join("not-executable");
        std::fs::write(&non_exec, "#!/bin/sh\necho hi\n").unwrap();
        let mut non_exec_perms = std::fs::metadata(&non_exec).unwrap().permissions();
        non_exec_perms.set_mode(0o644);
        std::fs::set_permissions(&non_exec, non_exec_perms).unwrap();

        let real_exec = write_mock_cli_script(&tmp, "real-gemini", "#!/bin/sh\nexit 0\n");
        let valid_link = tmp.join("homebrew-gemini-link");
        symlink(&real_exec, &valid_link).unwrap();

        let broken_link = tmp.join("broken-gemini-link");
        symlink(tmp.join("missing-target"), &broken_link).unwrap();

        {
            let store = GraftStore::open(&db_path).unwrap();
            let state = AppState::from_store(store);

            // 1. Save OpenAI-compatible provider with a real API key first.
            let mut http_cfg = state.settings_for_ipc();
            http_cfg.distiller.enabled = true;
            http_cfg.distiller.provider = DistillerProvider::OpenAiCompatible;
            http_cfg.distiller.api_key = Some("sk-keep-across-cli-switch".to_string());
            state.update_settings(http_cfg).await.unwrap();

            // 2. Reject directory, non-executable file, broken symlink, and missing file on save.
            for invalid_path in [
                sub_dir.to_string_lossy().to_string(),
                non_exec.to_string_lossy().to_string(),
                broken_link.to_string_lossy().to_string(),
                tmp.join("nonexistent-cli").to_string_lossy().to_string(),
            ] {
                let mut bad = state.settings_for_ipc();
                bad.distiller.provider = DistillerProvider::GeminiCli;
                bad.distiller.model.clear();
                bad.distiller.cli_path = Some(invalid_path.clone());
                assert!(
                    state.update_settings(bad).await.is_err(),
                    "expected update_settings to reject `{invalid_path}`"
                );
            }

            // 3. Valid symlink pointing to an executable succeeds, AND preserves `[REDACTED]`
            //    API key across HTTP -> CLI -> HTTP provider switches without ever leaking it!
            let mut cli_cfg = state.settings_for_ipc();
            assert_eq!(
                cli_cfg.distiller.api_key.as_deref(),
                Some(REDACTED_SECRET_SENTINEL)
            );
            cli_cfg.distiller.provider = DistillerProvider::GeminiCli;
            cli_cfg.distiller.model.clear();
            cli_cfg.distiller.cli_path = Some(valid_link.to_string_lossy().to_string());
            state.update_settings(cli_cfg).await.unwrap();

            assert_eq!(
                state.settings().distiller.api_key.as_deref(),
                Some("sk-keep-across-cli-switch")
            );
            assert_eq!(
                state.settings_for_ipc().distiller.api_key.as_deref(),
                Some(REDACTED_SECRET_SENTINEL)
            );
            assert!(!format!("{:?}", state.settings()).contains("sk-keep-across-cli-switch"));

            // Switch back to OpenAiCompatible carrying `[REDACTED]` -> real key stays intact!
            let mut back_to_http = state.settings_for_ipc();
            back_to_http.distiller.provider = DistillerProvider::OpenAiCompatible;
            back_to_http.distiller.model = "gpt-4o-mini".to_string();
            state.update_settings(back_to_http).await.unwrap();
            assert_eq!(
                state.settings().distiller.api_key.as_deref(),
                Some("sk-keep-across-cli-switch")
            );

            // Switch to GeminiCli with real_exec, then delete `real_exec` on disk.
            let mut active_cli = state.settings_for_ipc();
            active_cli.distiller.enabled = true;
            active_cli.distiller.provider = DistillerProvider::GeminiCli;
            active_cli.distiller.model.clear();
            active_cli.distiller.cli_path = Some(real_exec.to_string_lossy().to_string());
            state.update_settings(active_cli).await.unwrap();

            std::fs::remove_file(&real_exec).unwrap();

            // Unrelated setting save (auto_send_enter) MUST STILL SUCCEED gracefully even though
            // the previously saved `cli_path` was later deleted on disk!
            let mut unrelated = state.settings_for_ipc();
            unrelated.auto_send_enter = true;
            state.update_settings(unrelated).await.unwrap();
            assert!(state.settings().auto_send_enter);

            // Switching to AgyCli (activating another CLI provider) with the now-deleted cli_path
            // MUST be rejected cleanly!
            let mut switch_broken = state.settings_for_ipc();
            switch_broken.distiller.provider = DistillerProvider::AgyCli;
            assert!(state.update_settings(switch_broken).await.is_err());
        }

        // 4. Reopening AppState from SQLite after binary deletion loads persisted settings cleanly
        //    (does NOT wipe settings or crash startup) and reports `is_active() == false` safely!
        let reopened_store = GraftStore::open(&db_path).unwrap();
        let reopened = AppState::from_store(reopened_store);
        assert!(reopened.settings().auto_send_enter);
        assert!(reopened.settings().distiller.enabled);
        assert_eq!(
            reopened.settings().distiller.provider,
            DistillerProvider::GeminiCli
        );
        assert_eq!(
            reopened.settings().distiller.cli_path.as_deref(),
            Some(real_exec.to_string_lossy().as_ref())
        );
        assert!(!reopened.settings().distiller.is_active());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn r2_base_url_cannot_bypass_cli_path_validation_and_backfill_follows_active_topic_over_stale_session_topic() {
        let tmp = std::env::temp_dir().join(format!("graft-r2-reg-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();

        let mock_cli = write_mock_cli_script(
            &tmp,
            "mock-r2-gemini",
            r#"#!/bin/sh
cat >/dev/null
echo '{"status":"SUCCESS","response":"{\"nodes_to_upsert\":[{\"kind\":\"premise\",\"title\":\"Routed to active topic\",\"detail\":\"R2 regression verified\"}]}"}'
"#,
        );

        let store = GraftStore::open_in_memory().unwrap();
        let ws = store
            .get_or_create_workspace("/tmp/graft-r2-topic-ws", Some("r2-ws"))
            .unwrap();
        let topic_1 = store.create_topic(&ws.id, "Topic 1 (Old)", "", true).unwrap();
        let topic_2 = store.create_topic(&ws.id, "Topic 2 (New)", "", false).unwrap();

        let log_path = tmp.join("session-switched-topic.jsonl");
        write_antigravity_transcript(&log_path, 2, false);

        // Session S was originally recorded on `topic_1`.
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws.id.clone()),
                topic_id: Some(topic_1.id.clone()),
                tool: ToolKind::Antigravity,
                external_session_id: Some("conv-r2-switch".to_string()),
                log_path: log_path.to_string_lossy().to_string(),
                cwd: Some(ws.root_path.clone()),
                input_tokens: 2_000,
                output_tokens: 150,
                cached_tokens: 0,
                total_tokens: 2_150,
                byte_offset: 100,
                line_cursor: 2,
                epoch: 0,
                is_active: true,
                last_event_at: None,
            })
            .unwrap();

        // User marks `topic_1` Completed and switches workspace active topic to `topic_2`.
        store
            .set_topic_status(&topic_1.id, TopicStatus::Completed)
            .unwrap();
        store.set_active_topic(&ws.id, &topic_2.id).unwrap();

        let state = AppState::from_store(store);
        state.set_active_workspace_async(ws.id.clone()).await.unwrap();

        // 1. Attempting to smuggle a CLI binary path or schemeless host via `distiller.base_url`
        //    with `cli_path: None` MUST be rejected by `update_settings`!
        for smuggled_base in ["/opt/bin/../../bin/sh", "127.0.0.1:11434", "/bin/sh"] {
            let mut smuggle = state.settings_for_ipc();
            smuggle.distiller.enabled = true;
            smuggle.distiller.provider = DistillerProvider::GeminiCli;
            smuggle.distiller.cli_path = None;
            smuggle.distiller.model.clear();
            smuggle.distiller.base_url = smuggled_base.to_string();
            assert!(
                state.update_settings(smuggle).await.is_err(),
                "update_settings must reject smuggled base_url `{smuggled_base}`"
            );
        }

        // Configure valid mock CLI distiller with empty base_url (clean CLI config).
        let mut valid_cfg = state.settings_for_ipc();
        valid_cfg.distiller.enabled = true;
        valid_cfg.distiller.provider = DistillerProvider::GeminiCli;
        valid_cfg.distiller.model.clear();
        valid_cfg.distiller.base_url.clear();
        valid_cfg.distiller.cli_path = Some(mock_cli.to_string_lossy().to_string());
        state.update_settings(valid_cfg).await.unwrap();

        // 2. Backfill with `topic_id: None` MUST target workspace's active `topic_2`, NOT stale
        //    / completed `topic_1` stored on session S!
        let outcome = state
            .distill_session_backfill_async(
                Some(log_path.to_string_lossy().to_string()),
                None,
                None,
                None,
            )
            .await
            .unwrap();
        assert!(outcome.result.applied);
        assert_eq!(outcome.result.workspace_id, ws.id);
        assert_eq!(
            outcome.result.topic_id, topic_2.id,
            "backfill must route to workspace active_topic_id (`topic_2`), not stale session.topic_id (`topic_1`)"
        );

        let (t1_nodes, t2_nodes) = state
            .with_store_blocking({
                let t1 = topic_1.id.clone();
                let t2 = topic_2.id.clone();
                move |s| {
                    Ok((
                        s.list_nodes(&t1).map_err(|e| e.to_string())?,
                        s.list_nodes(&t2).map_err(|e| e.to_string())?,
                    ))
                }
            })
            .await
            .unwrap();
        assert!(t1_nodes.is_empty(), "stale/completed topic_1 must remain untouched");
        assert_eq!(t2_nodes.len(), 1, "active topic_2 must receive distilled node");

        // 3. When workspace has NO active topic (e.g. `topic_2` archived, so `active_topic_id`
        //    becomes None) and `session.topic_id` (`topic_1`) is `Completed` (not `Active`),
        //    backfill MUST NOT write into Completed `topic_1` — it creates a fresh active topic!
        state
            .with_store_blocking({
                let t2 = topic_2.id.clone();
                move |s| {
                    s.archive_topic(&t2).map_err(|e| e.to_string())?;
                    Ok(())
                }
            })
            .await
            .unwrap();

        let outcome_after_archive = state
            .distill_session_backfill_async(
                Some(log_path.to_string_lossy().to_string()),
                None,
                None,
                None,
            )
            .await
            .unwrap();
        assert!(outcome_after_archive.result.applied);
        assert_ne!(
            outcome_after_archive.result.topic_id, topic_1.id,
            "must never fall back to Completed session.topic_id"
        );
        assert_ne!(outcome_after_archive.result.topic_id, topic_2.id);

        let t1_nodes_after = state
            .with_store_blocking({
                let t1 = topic_1.id.clone();
                move |s| s.list_nodes(&t1).map_err(|e| e.to_string())
            })
            .await
            .unwrap();
        assert!(
            t1_nodes_after.is_empty(),
            "Completed topic_1 must still remain completely untouched"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn display_language_validation_normalization_and_distiller_sync() {
        // 1. None, empty/spaces, and "auto" (any case) normalize to None and sync into distiller.
        for auto_input in [
            None,
            Some("".to_string()),
            Some("   ".to_string()),
            Some("auto".to_string()),
            Some("AUTO".to_string()),
            Some("  Auto  ".to_string()),
        ] {
            let mut settings = AppSettings {
                display_language: auto_input.clone(),
                ..Default::default()
            };
            // Even if distiller had a stale value, validate_and_normalize syncs it to None.
            settings.distiller.display_language = Some("en".to_string());
            let clean = settings.validate_and_normalize().unwrap();
            assert_eq!(
                clean.display_language, None,
                "expected None for `{auto_input:?}`"
            );
            assert_eq!(
                clean.distiller.display_language, None,
                "distiller.display_language must sync to None for `{auto_input:?}`"
            );
        }

        // 2. Valid BCP-47 / POSIX locale inputs normalize via `normalize_lang_code` and sync.
        for (raw, expected) in [
            ("zh-CN", "zh-CN"),
            ("  zh_CN.UTF-8  ", "zh-CN"),
            ("zh-Hans-CN", "zh-CN"),
            ("zh-TW", "zh-TW"),
            ("zh-Hant", "zh-TW"),
            ("zh_TW.UTF-8", "zh-TW"),
            ("en", "en"),
            ("en_US.UTF-8", "en"),
            ("ja_JP.UTF-8", "ja-JP"),
        ] {
            let mut settings = AppSettings {
                display_language: Some(raw.to_string()),
                ..Default::default()
            };
            settings.distiller.display_language = None;
            let clean = settings.validate_and_normalize().unwrap();
            assert_eq!(clean.display_language.as_deref(), Some(expected));
            assert_eq!(clean.distiller.display_language.as_deref(), Some(expected));
        }

        // 3. Reject invalid non-auto codes, NUL bytes, and control chars (before trim).
        for bad in [
            "UTF-8",
            "ja-1",
            "C",
            "POSIX",
            "invalid!!locale",
            "123",
            "a",
            "zh-CN\0",
            " \0 ",
            "zh-CN\n",
            "\nzh-CN",
            "zh-CN\r",
            "   \t ",
        ] {
            let settings = AppSettings {
                display_language: Some(bad.to_string()),
                ..Default::default()
            };
            assert!(
                settings.validate_and_normalize().is_err(),
                "expected rejection for invalid display_language `{bad:?}`"
            );
        }

        // 4. First-run default settings leave display_language synchronized as None (auto/system).
        let first_run = resolve_first_run_settings(&[CliDistillerStatus {
            provider: DistillerProvider::GeminiCli,
            installed: true,
            binary_path: Some("/opt/homebrew/bin/gemini".to_string()),
            install_hint: "npm i -g @google/gemini-cli",
        }]);
        assert_eq!(first_run.display_language, None);
        assert_eq!(first_run.distiller.display_language, None);

        // 5. `update_settings_with_meta` persists, syncs, reports exact resolved
        //    `display_language_changed` across `None`/`auto`/explicit transitions on ANY host
        //    OS locale, and preserves redacted `distiller.api_key`.
        let sys_lang = resolve_display_language(None);
        let (other_lang, other_raw, third_lang) = if sys_lang == "zh-CN" {
            ("en", "en_US.UTF-8", "zh-TW")
        } else {
            ("zh-CN", "zh_CN.UTF-8", "zh-TW")
        };

        let tmp = std::env::temp_dir().join(format!("graft-i18n-cfg-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let db_path = tmp.join("settings.db");

        {
            let store = GraftStore::open(&db_path).unwrap();
            let state = AppState::from_store(store);

            // (a) `None` (auto -> sys_lang) -> `Some(sys_lang)`: resolved effective language is
            //     UNCHANGED -> `display_language_changed == false`!
            let mut to_sys = state.settings_for_ipc();
            to_sys.distiller.api_key = Some("sk-i18n-secret-42".to_string());
            to_sys.display_language = Some(sys_lang.clone());
            let out_sys = state.update_settings_with_meta(to_sys).await.unwrap();
            assert!(
                !out_sys.display_language_changed,
                "None -> Some({sys_lang}) has same resolved language and must report false"
            );
            assert_eq!(
                out_sys.settings.display_language.as_deref(),
                Some(sys_lang.as_str())
            );
            assert_eq!(
                out_sys.settings.distiller.display_language.as_deref(),
                Some(sys_lang.as_str())
            );

            // (b) `Some(sys_lang)` -> `Some("auto")` (`None`): resolved effective language is
            //     still `sys_lang` -> `display_language_changed == false`!
            let mut sys_to_auto = state.settings_for_ipc();
            sys_to_auto.display_language = Some("auto".to_string());
            let out_sys_auto = state.update_settings_with_meta(sys_to_auto).await.unwrap();
            assert!(
                !out_sys_auto.display_language_changed,
                "Some({sys_lang}) -> auto has same resolved language and must report false"
            );
            assert_eq!(out_sys_auto.settings.display_language, None);
            assert_eq!(out_sys_auto.settings.distiller.display_language, None);

            // (c) `None` (auto -> sys_lang) -> `Some(other_raw)` (`other_lang != sys_lang`):
            //     resolved effective language CHANGED -> `display_language_changed == true`!
            let mut to_other = state.settings_for_ipc();
            to_other.display_language = Some(other_raw.to_string());
            let out_other = state.update_settings_with_meta(to_other).await.unwrap();
            assert!(
                out_other.display_language_changed,
                "None ({sys_lang}) -> Some({other_lang}) must report true"
            );
            assert_eq!(
                out_other.settings.display_language.as_deref(),
                Some(other_lang)
            );
            assert_eq!(
                out_other.settings.distiller.display_language.as_deref(),
                Some(other_lang)
            );

            // (d) Saving another representation of the same normalized language reports unchanged
            //     and preserves the redacted API key!
            let mut same_lang = state.settings_for_ipc();
            same_lang.display_language = Some(other_lang.to_string());
            same_lang.auto_send_enter = true;
            let out_same = state.update_settings_with_meta(same_lang).await.unwrap();
            assert!(
                !out_same.display_language_changed,
                "equivalent normalized language must not trigger display_language_changed"
            );
            assert_eq!(
                state.settings().distiller.api_key.as_deref(),
                Some("sk-i18n-secret-42"),
                "redacted API key must remain intact across display_language saves"
            );

            // (e) `Some(other_lang)` -> `Some("auto")` (`None`): resolved language changes back
            //     from `other_lang` to `sys_lang` -> `display_language_changed == true`!
            let mut back_auto = state.settings_for_ipc();
            back_auto.display_language = Some("auto".to_string());
            let out_back = state.update_settings_with_meta(back_auto).await.unwrap();
            assert!(
                out_back.display_language_changed,
                "Some({other_lang}) -> auto ({sys_lang}) must report true"
            );
            assert_eq!(out_back.settings.display_language, None);
            assert_eq!(out_back.settings.distiller.display_language, None);

            // (f) Switch to explicit third_lang ("zh-TW" via "zh-Hant") and verify SQLite reload.
            let mut tw = state.settings_for_ipc();
            tw.display_language = Some("zh-Hant".to_string());
            let out_tw = state.update_settings_with_meta(tw).await.unwrap();
            assert_eq!(out_tw.display_language_changed, sys_lang != third_lang);
            assert_eq!(out_tw.settings.display_language.as_deref(), Some(third_lang));
        }

        let reopened = AppState::from_store(GraftStore::open(&db_path).unwrap());
        assert_eq!(
            reopened.settings().display_language.as_deref(),
            Some(third_lang)
        );
        assert_eq!(
            reopened.settings().distiller.display_language.as_deref(),
            Some(third_lang)
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn dashboard_state_exposes_resolved_display_language_and_hash_fresh_translations() {
        let store = GraftStore::open_in_memory().unwrap();
        let ws = store
            .get_or_create_workspace("/tmp/graft-dash-i18n", Some("dash-i18n"))
            .unwrap();
        let topic_1 = store.create_topic(&ws.id, "Topic 1", "", true).unwrap();
        let topic_2 = store.create_topic(&ws.id, "Topic 2", "", false).unwrap();

        let fresh_node = store
            .create_node(CreateNodeInput::new(
                &ws.id,
                &topic_1.id,
                NodeKind::Goal,
                "Ship display translation layer",
            ))
            .unwrap();
        let stale_node = store
            .create_node(CreateNodeInput::new(
                &ws.id,
                &topic_1.id,
                NodeKind::Proposal,
                "Initial proposal text",
            ))
            .unwrap();
        let mut global_rl_input = CreateNodeInput::new(
            &ws.id,
            &topic_2.id,
            NodeKind::RedLine,
            "Never mutate canonical node text during translation",
        );
        global_rl_input.is_global_redline = true;
        global_rl_input.status = NodeStatus::Accepted;
        let global_rl = store.create_node(global_rl_input).unwrap();

        // Persist zh-CN translations for fresh_node, stale_node, and cross-topic global_rl,
        // plus a ja-JP translation for fresh_node.
        store
            .upsert_node_translations_batch(vec![
                UpsertNodeTranslationInput {
                    node_id: fresh_node.id.clone(),
                    lang: "zh-CN".to_string(),
                    source_hash: fresh_node.translation_source_hash(),
                    title: "上线展示翻译层".to_string(),
                    detail: String::new(),
                    verdict_reason: None,
                },
                UpsertNodeTranslationInput {
                    node_id: stale_node.id.clone(),
                    lang: "zh-CN".to_string(),
                    source_hash: stale_node.translation_source_hash(),
                    title: "旧版方案翻译".to_string(),
                    detail: String::new(),
                    verdict_reason: None,
                },
                UpsertNodeTranslationInput {
                    node_id: global_rl.id.clone(),
                    lang: "zh-CN".to_string(),
                    source_hash: global_rl.translation_source_hash(),
                    title: "翻译阶段绝不修改规范节点原文".to_string(),
                    detail: String::new(),
                    verdict_reason: None,
                },
                UpsertNodeTranslationInput {
                    node_id: fresh_node.id.clone(),
                    lang: "ja-JP".to_string(),
                    source_hash: fresh_node.translation_source_hash(),
                    title: "表示翻訳レイヤーをリリース".to_string(),
                    detail: String::new(),
                    verdict_reason: None,
                },
            ])
            .unwrap();

        // Mutate stale_node's canonical title so its cached translation hash becomes stale.
        store
            .update_node(
                &stale_node.id,
                UpdateNodeInput {
                    title: Some("Updated proposal text invalidating hash".to_string()),
                    actor: Some(VerdictBy::Human),
                    ..Default::default()
                },
            )
            .unwrap();

        let state = AppState::from_store(store);
        state.set_active_workspace_async(ws.id.clone()).await.unwrap();

        let mut cfg = state.settings_for_ipc();
        cfg.display_language = Some("zh_CN.UTF-8".to_string());
        state.update_settings(cfg).await.unwrap();

        let dash = state.build_dashboard_state_async().await.unwrap();
        assert_eq!(dash.display_language, "zh-CN");
        assert_eq!(dash.translations.len(), 2);
        assert_eq!(
            dash.translations
                .get(&fresh_node.id)
                .map(|t| t.title.as_str()),
            Some("上线展示翻译层")
        );
        assert_eq!(
            dash.translations
                .get(&global_rl.id)
                .map(|t| t.title.as_str()),
            Some("翻译阶段绝不修改规范节点原文")
        );
        assert!(
            !dash.translations.contains_key(&stale_node.id),
            "hash-stale translation must be automatically excluded from DashboardState"
        );

        // `list_topic_translations_async` supports default settings lang, explicit target_lang,
        // and rejects empty topic_id or invalid target_lang.
        let zh_map = state
            .list_topic_translations_async(topic_1.id.clone(), None)
            .await
            .unwrap();
        assert_eq!(zh_map, dash.translations);

        let ja_map = state
            .list_topic_translations_async(topic_1.id.clone(), Some("ja_JP.UTF-8".to_string()))
            .await
            .unwrap();
        assert_eq!(ja_map.len(), 1);
        assert_eq!(
            ja_map.get(&fresh_node.id).map(|t| t.title.as_str()),
            Some("表示翻訳レイヤーをリリース")
        );

        assert!(state
            .list_topic_translations_async("   ".to_string(), None)
            .await
            .is_err());
        assert!(state
            .list_topic_translations_async(topic_1.id.clone(), Some("UTF-8".to_string()))
            .await
            .is_err());
        assert!(state
            .list_topic_translations_async(topic_1.id.clone(), Some("ja-1".to_string()))
            .await
            .is_err());

        // Switching display_language back to None resolves to system locale cleanly.
        let mut auto_cfg = state.settings_for_ipc();
        auto_cfg.display_language = None;
        state.update_settings(auto_cfg).await.unwrap();
        let auto_dash = state.build_dashboard_state_async().await.unwrap();
        assert_eq!(auto_dash.display_language, resolve_display_language(None));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn translate_topic_end_to_end_with_mock_cli_and_concurrent_raii_dedup_guard() {
        let tmp = std::env::temp_dir().join(format!("graft-i18n-tr-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();

        let store = GraftStore::open_in_memory().unwrap();
        let ws_1 = store
            .get_or_create_workspace("/tmp/graft-tr-ws-1", Some("tr-ws-1"))
            .unwrap();
        let topic_1 = store.create_topic(&ws_1.id, "Topic 1", "", true).unwrap();
        let topic_1_aux = store.create_topic(&ws_1.id, "Topic 1 Aux", "", false).unwrap();

        let ws_2 = store
            .get_or_create_workspace("/tmp/graft-tr-ws-2", Some("tr-ws-2"))
            .unwrap();
        let topic_2 = store.create_topic(&ws_2.id, "Topic 2", "", true).unwrap();

        // Topic 1 has:
        // - an unlocked English proposal
        // - a human-locked English node with verdict_reason (canonical text must remain untouched!)
        // - an already-Chinese node (should be recorded as identity without LLM translation)
        // Plus a workspace global RedLine in topic_1_aux (visible in topic_1!).
        let mut en_prop_in = AutoNodeInput::new(
            &ws_1.id,
            &topic_1.id,
            NodeKind::Proposal,
            "Use SQLite WAL mode for concurrent reads",
            "Avoids reader/writer contention across Tauri commands.",
        );
        en_prop_in.source_tool = Some(ToolKind::Antigravity);
        let en_prop = match store.upsert_auto_node(en_prop_in).unwrap() {
            graft_core::AutoUpsertResult::Created { node, .. } => node,
            other => panic!("expected Created, got {other:?}"),
        };

        let mut locked_in = CreateNodeInput::new(
            &ws_1.id,
            &topic_1.id,
            NodeKind::Premise,
            "Human Authority Lock overrides automated agents",
        );
        locked_in.detail = "Locked nodes are immutable to background distillers.".to_string();
        locked_in.status = NodeStatus::Accepted;
        locked_in.verdict_by = Some(VerdictBy::Human);
        locked_in.verdict_reason = Some("Confirmed by architecture review".to_string());
        locked_in.human_locked = true;
        let locked_node = store.create_node(locked_in).unwrap();

        let zh_node = store
            .create_node(CreateNodeInput::new(
                &ws_1.id,
                &topic_1.id,
                NodeKind::Goal,
                "构建低延迟本地推理图谱底座",
            ))
            .unwrap();

        let mut global_rl_in = CreateNodeInput::new(
            &ws_1.id,
            &topic_1_aux.id,
            NodeKind::RedLine,
            "Never leak raw API keys over IPC",
        );
        global_rl_in.detail = "Always replace secrets with [REDACTED].".to_string();
        global_rl_in.status = NodeStatus::Accepted;
        global_rl_in.is_global_redline = true;
        global_rl_in.human_locked = true;
        let global_rl = store.create_node(global_rl_in).unwrap();

        // Topic 2 (separate workspace) has 1 English node for concurrent non-overlapping run.
        let ws2_node = store
            .create_node(CreateNodeInput::new(
                &ws_2.id,
                &topic_2.id,
                NodeKind::Goal,
                "Add dual window synchronization",
            ))
            .unwrap();

        let state = Arc::new(AppState::from_store(store));
        state.set_active_workspace_async(ws_1.id.clone()).await.unwrap();

        // 1. Disabled distiller & invalid target_lang fail fast cleanly.
        assert!(state
            .translate_topic_async(None, Some("zh-CN".to_string()))
            .await
            .unwrap_err()
            .to_ascii_lowercase()
            .contains("disabled"));
        for bad_lang in ["UTF-8", "ja-1", "zh-CN\0", "\nzh-CN"] {
            assert!(
                state
                    .translate_topic_async(None, Some(bad_lang.to_string()))
                    .await
                    .is_err(),
                "expected invalid target_lang `{bad_lang:?}` to be rejected"
            );
        }

        // 2. Direct RAII guard checks (dedup, non-overlapping concurrency, drop, & panic unwind).
        {
            let _g1 = state
                .try_acquire_translation_guard("t-a".to_string(), "zh-CN".to_string())
                .unwrap();
            assert!(state
                .try_acquire_translation_guard("t-a".to_string(), "zh-CN".to_string())
                .is_err());
            let _g2 = state
                .try_acquire_translation_guard("t-a".to_string(), "ja-JP".to_string())
                .unwrap();
            let _g3 = state
                .try_acquire_translation_guard("t-b".to_string(), "zh-CN".to_string())
                .unwrap();
        }
        // Panic unwind releases guard cleanly!
        let state_for_panic = Arc::clone(&state);
        let unwind_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _guard = state_for_panic
                .try_acquire_translation_guard("t-panic".to_string(), "zh-CN".to_string())
                .unwrap();
            panic!("simulated panic while holding TranslationFlightGuard");
        }));
        assert!(unwind_res.is_err());
        drop(
            state
                .try_acquire_translation_guard("t-panic".to_string(), "zh-CN".to_string())
                .unwrap(),
        );

        // 3. Configure a hermetic slow mock CLI script that records invocations to `hits.log`
        //    and returns strict JSON translations matching our exact node IDs.
        let hits_file = tmp.join("translate-hits.log");
        let resp_t1_file = tmp.join("resp-t1.json");
        let resp_t2_file = tmp.join("resp-t2.json");

        let t1_payload = serde_json::json!({
            "translations": [
                {
                    "id": en_prop.id,
                    "title": "使用 SQLite WAL 模式支持并发读取",
                    "detail": "避免 Tauri 命令之间的读写锁竞争。",
                    "verdict_reason": null
                },
                {
                    "id": locked_node.id,
                    "title": "人类权威锁优先于自动 Agent",
                    "detail": "锁定节点对后台提炼器不可变。",
                    "verdict_reason": "经架构评审确认"
                },
                {
                    "id": global_rl.id,
                    "title": "绝不通过 IPC 泄露原始 API 密钥",
                    "detail": "始终将密钥替换为 [REDACTED]。",
                    "verdict_reason": null
                }
            ]
        });
        let t2_payload = serde_json::json!({
            "translations": [
                {
                    "id": ws2_node.id,
                    "title": "新增双窗口状态同步",
                    "detail": "",
                    "verdict_reason": null
                }
            ]
        });
        std::fs::write(
            &resp_t1_file,
            serde_json::json!({
                "status": "SUCCESS",
                "response": t1_payload.to_string()
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            &resp_t2_file,
            serde_json::json!({
                "status": "SUCCESS",
                "response": t2_payload.to_string()
            })
            .to_string(),
        )
        .unwrap();

        let mock_cli = write_mock_cli_script(
            &tmp,
            "mock-translate-gemini",
            &format!(
                "#!/bin/sh\nINPUT=$(cat)\necho hit >> \"{}\"\nsleep 0.30\ncase \"$INPUT\" in\n  *\"{}\"*)\n    cat \"{}\"\n    ;;\n  *)\n    cat \"{}\"\n    ;;\nesac\n",
                hits_file.display(),
                ws2_node.id,
                resp_t2_file.display(),
                resp_t1_file.display()
            ),
        );

        let mut cfg = state.settings_for_ipc();
        cfg.display_language = Some("zh-CN".to_string());
        cfg.distiller.enabled = true;
        cfg.distiller.provider = DistillerProvider::GeminiCli;
        cfg.distiller.model.clear();
        cfg.distiller.cli_path = Some(mock_cli.to_string_lossy().to_string());
        state.update_settings(cfg).await.unwrap();

        // 4. Fire 3 concurrent calls:
        //    - f1: active topic_1 with target_lang=None (resolves to "zh-CN")
        //    - f2 (60ms later): explicit topic_1 with "zh_CN.UTF-8" (normalizes to SAME "zh-CN" -> deduped!)
        //    - f3 (60ms later): explicit topic_2 with "zh-CN" (different topic -> runs concurrently!)
        let s1 = Arc::clone(&state);
        let s2 = Arc::clone(&state);
        let s3 = Arc::clone(&state);
        let t1_id = topic_1.id.clone();
        let t2_id = topic_2.id.clone();

        let f1 = tokio::spawn(async move { s1.translate_topic_async(None, None).await });
        tokio::time::sleep(Duration::from_millis(60)).await;
        let f2 = tokio::spawn(async move {
            s2.translate_topic_async(Some(t1_id), Some("zh_CN.UTF-8".to_string()))
                .await
        });
        let f3 = tokio::spawn(async move {
            s3.translate_topic_async(Some(t2_id), Some("zh-CN".to_string()))
                .await
        });

        let (r1, r2, r3) = tokio::join!(f1, f2, f3);
        let out1 = r1.unwrap().expect("first translate_topic call should succeed");
        let err2 = r2
            .unwrap()
            .expect_err("duplicate concurrent call on same (topic_1, zh-CN) must be rejected");
        assert!(
            err2.contains("already in progress"),
            "unexpected dedup error: {err2}"
        );
        let out3 = r3
            .unwrap()
            .expect("concurrent translate_topic on distinct topic_2 should succeed");

        assert_eq!(out1.workspace_id, ws_1.id);
        assert_eq!(out1.topic_id, topic_1.id);
        assert_eq!(out1.stats.target_lang, "zh-CN");
        assert_eq!(out1.stats.translated, 3);
        assert_eq!(out1.stats.skipped_already_localized, 1);
        assert_eq!(out1.stats.skipped_errors, 0);
        assert!(out1.topic_revision.is_some());

        assert_eq!(out3.workspace_id, ws_2.id);
        assert_eq!(out3.topic_id, topic_2.id);
        assert_eq!(out3.stats.translated, 1);

        let hit_count = std::fs::read_to_string(&hits_file)
            .unwrap()
            .lines()
            .count();
        assert_eq!(
            hit_count, 2,
            "expected exactly 2 CLI calls (topic_1 + topic_2, never duplicate topic_1)"
        );

        // Verify canonical nodes remain 100% immutable while DashboardState serves fresh translations!
        let dash = state.build_dashboard_state_async().await.unwrap();
        assert_eq!(dash.display_language, "zh-CN");
        let graph = dash.graph.as_ref().unwrap();
        let canonical_locked = graph
            .nodes
            .iter()
            .find(|n| n.id == locked_node.id)
            .unwrap();
        assert_eq!(
            canonical_locked.title,
            "Human Authority Lock overrides automated agents"
        );
        assert_eq!(
            canonical_locked.verdict_reason.as_deref(),
            Some("Confirmed by architecture review")
        );

        assert_eq!(
            dash.translations
                .get(&en_prop.id)
                .map(|t| t.title.as_str()),
            Some("使用 SQLite WAL 模式支持并发读取")
        );
        assert_eq!(
            dash.translations
                .get(&locked_node.id)
                .and_then(|t| t.verdict_reason.as_deref()),
            Some("经架构评审确认")
        );
        assert_eq!(
            dash.translations
                .get(&global_rl.id)
                .map(|t| t.title.as_str()),
            Some("绝不通过 IPC 泄露原始 API 密钥")
        );
        assert_eq!(
            dash.translations
                .get(&zh_node.id)
                .map(|t| t.title.as_str()),
            Some("构建低延迟本地推理图谱底座")
        );

        // 5. Re-running translate_topic_async OR background auto-translation when all nodes are
        //    already cached MUST perform 0 additional CLI invocations!
        let rerun = state.translate_topic_async(None, None).await.unwrap();
        assert_eq!(rerun.stats.translated, 0);
        assert_eq!(rerun.stats.skipped_already_localized, 0);
        assert!(state
            .run_background_topic_translation_once(&topic_1.id)
            .await
            .is_none());
        let hit_count_after_cached = std::fs::read_to_string(&hits_file)
            .unwrap()
            .lines()
            .count();
        assert_eq!(hit_count_after_cached, 2);

        // 6. Add one new English node to topic_1 and verify background auto-translation:
        //    - silently no-ops when the shared flight guard is held;
        //    - translates cleanly once guard is released;
        //    - silently no-ops when distiller is disabled.
        let late_node = state
            .with_store_blocking({
                let wid = ws_1.id.clone();
                let tid = topic_1.id.clone();
                move |s| {
                    s.create_node(CreateNodeInput::new(
                        &wid,
                        &tid,
                        NodeKind::Gap,
                        "Pending benchmark on cold start",
                    ))
                    .map_err(|e| e.to_string())
                }
            })
            .await
            .unwrap();

        let late_payload = serde_json::json!({
            "translations": [
                {
                    "id": late_node.id,
                    "title": "待补充冷启动性能基准测试",
                    "detail": "",
                    "verdict_reason": null
                }
            ]
        });
        std::fs::write(
            &resp_t1_file,
            serde_json::json!({
                "status": "SUCCESS",
                "response": late_payload.to_string()
            })
            .to_string(),
        )
        .unwrap();

        {
            let _held = state
                .try_acquire_translation_guard(topic_1.id.clone(), "zh-CN".to_string())
                .unwrap();
            assert!(
                state
                    .run_background_topic_translation_once(&topic_1.id)
                    .await
                    .is_none(),
                "background auto-translation must silently no-op while flight guard is held"
            );
        }
        assert_eq!(
            std::fs::read_to_string(&hits_file).unwrap().lines().count(),
            2
        );

        let bg_outcome = state
            .run_background_topic_translation_once(&topic_1.id)
            .await
            .expect("background auto-translation should translate new untranslated node");
        assert_eq!(bg_outcome.stats.translated, 1);
        assert_eq!(bg_outcome.workspace_id, ws_1.id);
        assert_eq!(bg_outcome.topic_id, topic_1.id);
        assert_eq!(
            std::fs::read_to_string(&hits_file).unwrap().lines().count(),
            3
        );

        let translations_after_bg = state
            .list_topic_translations_async(topic_1.id.clone(), None)
            .await
            .unwrap();
        assert_eq!(
            translations_after_bg
                .get(&late_node.id)
                .map(|t| t.title.as_str()),
            Some("待补充冷启动性能基准测试")
        );

        // Disabled distiller makes background auto-translation silently return None.
        let mut disabled_cfg = state.settings_for_ipc();
        disabled_cfg.distiller.enabled = false;
        state.update_settings(disabled_cfg).await.unwrap();
        assert!(state
            .run_background_topic_translation_once(&topic_1.id)
            .await
            .is_none());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn clear_topic_auto_nodes_preserves_human_locked_and_global_redlines_while_deleting_auto_nodes() {
        let store = GraftStore::open_in_memory().unwrap();
        let ws = store
            .get_or_create_workspace("/tmp/graft-clear-auto-ws", Some("clear-auto"))
            .unwrap();
        let topic_1 = store.create_topic(&ws.id, "Topic 1", "", true).unwrap();
        let topic_2 = store.create_topic(&ws.id, "Topic 2", "", false).unwrap();

        // 2 unlocked auto nodes in topic_1 + edge + translation (should all be deleted).
        let auto_1 = match store
            .upsert_auto_node(AutoNodeInput::new(
                &ws.id,
                &topic_1.id,
                NodeKind::Proposal,
                "Auto proposal 1",
                "Generated by distiller",
            ))
            .unwrap()
        {
            graft_core::AutoUpsertResult::Created { node, .. } => node,
            other => panic!("expected Created, got {other:?}"),
        };
        let auto_2 = match store
            .upsert_auto_node(AutoNodeInput::new(
                &ws.id,
                &topic_1.id,
                NodeKind::Premise,
                "Auto premise 2",
                "Generated by distiller",
            ))
            .unwrap()
        {
            graft_core::AutoUpsertResult::Created { node, .. } => node,
            other => panic!("expected Created, got {other:?}"),
        };
        store
            .create_edge(&topic_1.id, &auto_1.id, &auto_2.id, EdgeKind::BasedOn)
            .unwrap();
        store
            .upsert_node_translation(UpsertNodeTranslationInput {
                node_id: auto_1.id.clone(),
                lang: "zh-CN".to_string(),
                source_hash: auto_1.translation_source_hash(),
                title: "自动方案 1".to_string(),
                detail: String::new(),
                verdict_reason: None,
            })
            .unwrap();

        // 1 human-locked regular node in topic_1 (MUST be preserved!).
        let mut human_node_in = CreateNodeInput::new(
            &ws.id,
            &topic_1.id,
            NodeKind::Goal,
            "Human-authored primary goal",
        );
        human_node_in.human_locked = true;
        human_node_in.verdict_by = Some(VerdictBy::Human);
        let human_node = store.create_node(human_node_in).unwrap();

        // 1 human-locked global redline in topic_1 (MUST be preserved!).
        let mut locked_rl_in = CreateNodeInput::new(
            &ws.id,
            &topic_1.id,
            NodeKind::RedLine,
            "Locked global redline",
        );
        locked_rl_in.human_locked = true;
        locked_rl_in.is_global_redline = true;
        let locked_rl = store.create_node(locked_rl_in).unwrap();

        // 1 unlocked global redline in topic_1 (MUST ALSO be preserved!).
        let mut unlocked_rl_in = CreateNodeInput::new(
            &ws.id,
            &topic_1.id,
            NodeKind::RedLine,
            "Unlocked global redline",
        );
        unlocked_rl_in.human_locked = false;
        unlocked_rl_in.is_global_redline = true;
        let unlocked_rl = store.create_node(unlocked_rl_in).unwrap();

        // 1 unlocked auto node in topic_2 (different topic -> MUST remain untouched!).
        let topic_2_auto = match store
            .upsert_auto_node(AutoNodeInput::new(
                &ws.id,
                &topic_2.id,
                NodeKind::Proposal,
                "Topic 2 auto proposal",
                "Belongs to topic 2",
            ))
            .unwrap()
        {
            graft_core::AutoUpsertResult::Created { node, .. } => node,
            other => panic!("expected Created, got {other:?}"),
        };

        let rev_before = store.get_topic(&topic_1.id).unwrap().revision;
        let state = AppState::from_store(store);
        state.set_active_workspace_async(ws.id.clone()).await.unwrap();

        // Invalid topic_id inputs rejected cleanly.
        assert!(state
            .clear_topic_auto_nodes_async(Some("bad\0id".to_string()))
            .await
            .is_err());
        assert!(state
            .clear_topic_auto_nodes_async(Some("nonexistent-topic".to_string()))
            .await
            .is_err());

        // Calling with `None` resolves active workspace's active topic (`topic_1`).
        let (resolved_ws_id, outcome) = state.clear_topic_auto_nodes_async(None).await.unwrap();
        assert_eq!(resolved_ws_id, ws.id);
        assert_eq!(outcome.topic_id, topic_1.id);
        assert_eq!(outcome.deleted_count, 2);
        assert_eq!(outcome.preserved_human_locked_count, 2);
        assert!(outcome.new_revision > rev_before);

        // Verify surviving nodes, cascade-deleted edges/translations, and untouched topic_2.
        let (t1_nodes, t1_edges, t1_translations, t2_nodes) = state
            .with_store_blocking({
                let t1 = topic_1.id.clone();
                let t2 = topic_2.id.clone();
                move |s| {
                    Ok((
                        s.list_nodes(&t1).map_err(|e| e.to_string())?,
                        s.list_edges(&t1).map_err(|e| e.to_string())?,
                        s.list_translations_for_topic(&t1, "zh-CN")
                            .map_err(|e| e.to_string())?,
                        s.list_nodes(&t2).map_err(|e| e.to_string())?,
                    ))
                }
            })
            .await
            .unwrap();

        let surviving_ids: HashSet<String> = t1_nodes.iter().map(|n| n.id.clone()).collect();
        assert_eq!(surviving_ids.len(), 3);
        assert!(surviving_ids.contains(&human_node.id));
        assert!(surviving_ids.contains(&locked_rl.id));
        assert!(surviving_ids.contains(&unlocked_rl.id));
        assert!(!surviving_ids.contains(&auto_1.id));
        assert!(!surviving_ids.contains(&auto_2.id));
        assert!(t1_edges.is_empty(), "edges of deleted auto nodes must cascade-delete");
        assert!(
            !t1_translations.contains_key(&auto_1.id),
            "translations of deleted auto nodes must cascade-delete"
        );
        assert_eq!(t2_nodes.len(), 1);
        assert_eq!(t2_nodes[0].id, topic_2_auto.id);

        // Second clear is a safe no-op with deleted_count == 0 and unchanged revision.
        let (_, second) = state
            .clear_topic_auto_nodes_async(Some(topic_1.id.clone()))
            .await
            .unwrap();
        assert_eq!(second.deleted_count, 0);
        assert_eq!(second.preserved_human_locked_count, 2);
        assert_eq!(second.new_revision, outcome.new_revision);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn translate_topic_r1_rejects_archived_nonexistent_missing_active_and_inactive_distiller() {
        let tmp = std::env::temp_dir().join(format!("graft-r1-tr-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();

        let hits_file = tmp.join("should-never-run.log");
        let mock_cli = write_mock_cli_script(
            &tmp,
            "mock-r1-cli",
            &format!(
                "#!/bin/sh\ncat >/dev/null\necho hit >> \"{}\"\necho '{{\"status\":\"SUCCESS\",\"response\":\"{{\\\"translations\\\":[]}}\"}}'\n",
                hits_file.display()
            ),
        );

        let store = GraftStore::open_in_memory().unwrap();
        let ws = store
            .get_or_create_workspace("/tmp/graft-r1-tr-ws", Some("r1-tr"))
            .unwrap();
        let archived_topic = store
            .create_topic(&ws.id, "Archived Topic", "", true)
            .unwrap();
        store
            .create_node(CreateNodeInput::new(
                &ws.id,
                &archived_topic.id,
                NodeKind::Goal,
                "Untranslated archived goal",
            ))
            .unwrap();
        store.archive_topic(&archived_topic.id).unwrap();

        let state = AppState::from_store(store);
        state.set_active_workspace_async(ws.id.clone()).await.unwrap();

        let mut cfg = state.settings_for_ipc();
        cfg.display_language = Some("zh-CN".to_string());
        cfg.distiller.enabled = true;
        cfg.distiller.provider = DistillerProvider::GeminiCli;
        cfg.distiller.model.clear();
        cfg.distiller.cli_path = Some(mock_cli.to_string_lossy().to_string());
        state.update_settings(cfg).await.unwrap();

        // 1. Explicit archived topic MUST be rejected with 0 CLI invocations.
        let err_archived = state
            .translate_topic_async(Some(archived_topic.id.clone()), Some("zh-CN".to_string()))
            .await
            .unwrap_err();
        assert!(
            err_archived.to_ascii_lowercase().contains("archived"),
            "expected archived error, got: {err_archived}"
        );

        // 2. Nonexistent topic ID MUST be rejected cleanly with 0 CLI invocations.
        let err_missing = state
            .translate_topic_async(Some("does-not-exist".to_string()), Some("zh-CN".to_string()))
            .await
            .unwrap_err();
        assert!(
            err_missing.to_ascii_lowercase().contains("not found"),
            "expected not found error, got: {err_missing}"
        );

        // 3. Workspace with NO active topic (`topic_id: None`) MUST fail cleanly with 0 CLI calls.
        let err_no_active = state
            .translate_topic_async(None, Some("zh-CN".to_string()))
            .await
            .unwrap_err();
        assert!(
            err_no_active.to_ascii_lowercase().contains("no active topic"),
            "expected no active topic error, got: {err_no_active}"
        );

        assert!(
            !hits_file.exists(),
            "rejected archived/nonexistent/missing-active calls must invoke CLI 0 times"
        );

        // Now create an active topic so we can verify inactive distiller error paths.
        let active_topic = state
            .with_store_blocking({
                let wid = ws.id.clone();
                move |s| {
                    let t = s
                        .create_topic(&wid, "Active Topic", "", true)
                        .map_err(|e| e.to_string())?;
                    s.create_node(CreateNodeInput::new(
                        &wid,
                        &t.id,
                        NodeKind::Goal,
                        "Active English goal",
                    ))
                    .map_err(|e| e.to_string())?;
                    Ok(t)
                }
            })
            .await
            .unwrap();

        // 4a. Inactive CLI distiller (binary removed on disk after saving settings).
        std::fs::remove_file(&mock_cli).unwrap();
        let err_deleted_bin = state
            .translate_topic_async(Some(active_topic.id.clone()), Some("zh-CN".to_string()))
            .await
            .unwrap_err();
        assert!(
            err_deleted_bin.contains("not found") || err_deleted_bin.contains("executable"),
            "expected inactive CLI error, got: {err_deleted_bin}"
        );

        // 4b. Inactive cloud distiller (OpenAiCompatible enabled with missing api_key).
        let mut cloud_no_key = state.settings_for_ipc();
        cloud_no_key.distiller.enabled = true;
        cloud_no_key.distiller.provider = DistillerProvider::OpenAiCompatible;
        cloud_no_key.distiller.cli_path = None;
        cloud_no_key.distiller.api_key = None;
        cloud_no_key.distiller.model = "gpt-4o-mini".to_string();
        state.update_settings(cloud_no_key).await.unwrap();

        let err_no_key = state
            .translate_topic_async(Some(active_topic.id.clone()), Some("zh-CN".to_string()))
            .await
            .unwrap_err();
        assert!(
            err_no_key.contains("api_key") || err_no_key.contains("incomplete"),
            "expected inactive cloud distiller error, got: {err_no_key}"
        );

        // Verify flight guard was released cleanly after all rejected runs.
        drop(
            state
                .try_acquire_translation_guard(active_topic.id, "zh-CN".to_string())
                .unwrap(),
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn background_translation_r1_burst_concurrency_cap_and_shutdown_cancellation() {
        let tmp = std::env::temp_dir().join(format!("graft-r1-bg-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();

        let hits_file = tmp.join("burst-hits.log");
        let slow_burst_cli = write_mock_cli_script(
            &tmp,
            "mock-bg-burst",
            &format!(
                "#!/bin/sh\ncat >/dev/null\necho hit >> \"{}\"\nsleep 0.35\necho '{{\"status\":\"SUCCESS\",\"response\":\"{{\\\"translations\\\":[]}}\"}}'\n",
                hits_file.display()
            ),
        );

        let store = GraftStore::open_in_memory().unwrap();
        let ws = store
            .get_or_create_workspace("/tmp/graft-r1-bg-ws", Some("r1-bg"))
            .unwrap();
        let mut topic_ids = Vec::new();
        for i in 0..20_usize {
            let t = store
                .create_topic(&ws.id, &format!("Topic {i}"), "", i == 0)
                .unwrap();
            store
                .create_node(CreateNodeInput::new(
                    &ws.id,
                    &t.id,
                    NodeKind::Goal,
                    format!("Untranslated English goal #{i}"),
                ))
                .unwrap();
            topic_ids.push(t.id);
        }

        let state = Arc::new(AppState::from_store(store));
        state.set_active_workspace_async(ws.id.clone()).await.unwrap();

        let mut cfg = state.settings_for_ipc();
        cfg.display_language = Some("zh-CN".to_string());
        cfg.distiller.enabled = true;
        cfg.distiller.provider = DistillerProvider::GeminiCli;
        cfg.distiller.model.clear();
        cfg.distiller.cli_path = Some(slow_burst_cli.to_string_lossy().to_string());
        state.update_settings(cfg).await.unwrap();

        // (a) 20 rapid same-topic triggers (`T0` x 20) MUST synchronously dedup to EXACTLY 1
        //     spawned task (19 rejected in-memory with zero Tokio/blocking tasks spawned)
        //     and leave the 2nd semaphore permit free for `T1`!
        let mut same_topic_spawned = 0_usize;
        for _ in 0..20 {
            if state.spawn_background_topic_translation_detached(topic_ids[0].clone()) {
                same_topic_spawned += 1;
            }
        }
        assert_eq!(
            same_topic_spawned, 1,
            "20 rapid same-topic triggers must synchronously coalesce to 1 task"
        );

        // (b) 19 rapid distinct-topic triggers (`T1..T19`) while `T0` holds 1 permit MUST cap
        //     total concurrent tasks at `MAX_CONCURRENT_BACKGROUND_TRANSLATIONS` (2), allowing
        //     only `T1` and synchronously rejecting `T2..T19` without blocking!
        let mut distinct_spawned = 0_usize;
        for tid in &topic_ids[1..] {
            if state.spawn_background_topic_translation_detached(tid.clone()) {
                distinct_spawned += 1;
            }
        }
        assert_eq!(
            distinct_spawned,
            MAX_CONCURRENT_BACKGROUND_TRANSLATIONS - 1,
            "global concurrency cap must strictly bound concurrent background translations to {MAX_CONCURRENT_BACKGROUND_TRANSLATIONS}"
        );

        // Wait for the 2 in-flight burst tasks to complete naturally and verify at most 2 CLI calls ran.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while state.background_translation_semaphore.available_permits()
            < MAX_CONCURRENT_BACKGROUND_TRANSLATIONS
        {
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for bounded burst tasks to finish"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        let burst_hits = std::fs::read_to_string(&hits_file)
            .unwrap()
            .lines()
            .count();
        assert_eq!(
            burst_hits, MAX_CONCURRENT_BACKGROUND_TRANSLATIONS,
            "expected exactly {MAX_CONCURRENT_BACKGROUND_TRANSLATIONS} CLI invocations for 20-topic burst, got {burst_hits}"
        );

        // (c) Shutdown cancellation test: launch a long-running background translation (`sleep 30`),
        //     wait until the CLI subprocess has started and holds `in_flight_translations`, then
        //     invoke `shutdown_services().await` and assert prompt cancellation + RAII guard release!
        let started_marker = tmp.join("long-cli.started");
        let long_cli = write_mock_cli_script(
            &tmp,
            "mock-bg-long-sleep",
            &format!(
                "#!/bin/sh\ncat >/dev/null\ntouch \"{}\"\nsleep 30\necho '{{\"status\":\"SUCCESS\",\"response\":\"{{\\\"translations\\\":[]}}\"}}'\n",
                started_marker.display()
            ),
        );
        let mut long_cfg = state.settings_for_ipc();
        long_cfg.distiller.cli_path = Some(long_cli.to_string_lossy().to_string());
        state.update_settings(long_cfg).await.unwrap();

        let target_tid = topic_ids[2].clone();
        assert!(state.spawn_background_topic_translation_detached(target_tid.clone()));

        // Wait until the mock CLI subprocess is actually executing (and holding the flight guard).
        let start_wait = tokio::time::Instant::now() + Duration::from_secs(3);
        while !started_marker.exists() {
            assert!(
                tokio::time::Instant::now() < start_wait,
                "long mock CLI did not start in time"
            );
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert!(
            state
                .try_acquire_translation_guard(target_tid.clone(), "zh-CN".to_string())
                .is_err(),
            "in-flight background translation must hold TranslationFlightGuard while CLI is running"
        );

        let shutdown_start = tokio::time::Instant::now();
        state.shutdown_services().await;
        let shutdown_elapsed = shutdown_start.elapsed();
        assert!(
            shutdown_elapsed < Duration::from_secs(2),
            "shutdown_services must promptly cancel in-flight 30s background translation, took {shutdown_elapsed:?}"
        );

        // Flight guard, bg key guard, semaphore permits, and tracked task handles MUST all be released!
        drop(
            state
                .try_acquire_translation_guard(target_tid.clone(), "zh-CN".to_string())
                .unwrap(),
        );
        assert_eq!(
            state.background_translation_semaphore.available_permits(),
            MAX_CONCURRENT_BACKGROUND_TRANSLATIONS
        );
        assert!(
            state
                .background_tasks
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
        );
        // No new background tasks can spawn after shutdown.
        assert!(!state.spawn_background_topic_translation_detached(topic_ids[3].clone()));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn manual_translate_topic_r2_shutdown_cancels_kills_cli_child_releases_guard_and_rejects_after_shutdown() {
        let tmp = std::env::temp_dir().join(format!("graft-r2-manual-sd-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();

        let pid_file = tmp.join("manual-cli.pid");
        let started_marker = tmp.join("manual-cli.started");
        let mock_cli = write_mock_cli_script(
            &tmp,
            "mock-manual-long-cli",
            &format!(
                "#!/bin/sh\ncat >/dev/null\necho $$ > \"{}\"\ntouch \"{}\"\nexec sleep 30\n",
                pid_file.display(),
                started_marker.display()
            ),
        );

        let store = GraftStore::open_in_memory().unwrap();
        let ws = store
            .get_or_create_workspace("/tmp/graft-r2-manual-sd-ws", Some("r2-manual-sd"))
            .unwrap();
        let topic = store.create_topic(&ws.id, "Manual Shutdown Topic", "", true).unwrap();
        store
            .create_node(CreateNodeInput::new(
                &ws.id,
                &topic.id,
                NodeKind::Goal,
                "Translate me before quit",
            ))
            .unwrap();

        let state = Arc::new(AppState::from_store(store));
        state.set_active_workspace_async(ws.id.clone()).await.unwrap();

        let mut cfg = state.settings_for_ipc();
        cfg.display_language = Some("zh-CN".to_string());
        cfg.distiller.enabled = true;
        cfg.distiller.provider = DistillerProvider::GeminiCli;
        cfg.distiller.model.clear();
        cfg.distiller.cli_path = Some(mock_cli.to_string_lossy().to_string());
        state.update_settings(cfg).await.unwrap();

        // 1. Launch manual `translate_topic_async` in a concurrent task.
        let state_for_manual = Arc::clone(&state);
        let tid_for_manual = topic.id.clone();
        let manual_task = tokio::spawn(async move {
            state_for_manual
                .translate_topic_async(Some(tid_for_manual), Some("zh-CN".to_string()))
                .await
        });

        // Wait until the CLI child has started and written its PID.
        let wait_deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        while !started_marker.exists() {
            assert!(
                tokio::time::Instant::now() < wait_deadline,
                "manual mock CLI did not start in time"
            );
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        let pid_str = std::fs::read_to_string(&pid_file)
            .expect("PID file must exist")
            .trim()
            .to_string();
        assert!(!pid_str.is_empty());

        // Confirm child process is alive and flight guard is currently held.
        let alive_before = std::process::Command::new("kill")
            .args(["-0", &pid_str])
            .status()
            .unwrap()
            .success();
        assert!(alive_before, "CLI child PID {pid_str} must be alive before shutdown");
        assert!(
            state
                .try_acquire_translation_guard(topic.id.clone(), "zh-CN".to_string())
                .is_err(),
            "in-flight manual translation must hold TranslationFlightGuard"
        );

        // 2. Call `shutdown_services().await`: MUST promptly cancel manual translation,
        //    kill the CLI child process, and release TranslationFlightGuard before returning!
        let shutdown_start = tokio::time::Instant::now();
        state.shutdown_services().await;
        let shutdown_elapsed = shutdown_start.elapsed();
        assert!(
            shutdown_elapsed < Duration::from_secs(2),
            "shutdown_services must promptly cancel 30s manual translation, took {shutdown_elapsed:?}"
        );

        let manual_err = manual_task
            .await
            .unwrap()
            .expect_err("manual translate_topic_async must return cancellation error on shutdown");
        assert!(
            manual_err.to_ascii_lowercase().contains("shutting down"),
            "expected shutdown error, got: {manual_err}"
        );

        // Flight guard MUST already be released the moment `shutdown_services()` returns.
        drop(
            state
                .try_acquire_translation_guard(topic.id.clone(), "zh-CN".to_string())
                .unwrap(),
        );

        // CLI child PID MUST be dead (reaped after `kill_on_drop(true)`).
        let kill_deadline = tokio::time::Instant::now() + Duration::from_secs(1);
        loop {
            let still_alive = std::process::Command::new("kill")
                .args(["-0", &pid_str])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .unwrap()
                .success();
            if !still_alive {
                break;
            }
            assert!(
                tokio::time::Instant::now() < kill_deadline,
                "CLI child PID {pid_str} remained alive after shutdown_services!"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        // 3. New manual `translate_topic_async` calls AFTER shutdown MUST fail fast without spawning CLI!
        let _ = std::fs::remove_file(&started_marker);
        let post_err = state
            .translate_topic_async(Some(topic.id.clone()), Some("zh-CN".to_string()))
            .await
            .unwrap_err();
        assert!(
            post_err.to_ascii_lowercase().contains("shutting down"),
            "expected post-shutdown rejection, got: {post_err}"
        );
        assert!(
            !started_marker.exists(),
            "post-shutdown translate_topic_async must never spawn CLI"
        );

        // 4. Also verify `begin_shutdown()` alone immediately rejects new manual translations.
        let store2 = GraftStore::open_in_memory().unwrap();
        let state2 = AppState::from_store(store2);
        assert!(state2.begin_shutdown());
        let after_begin_err = state2
            .translate_topic_async(Some("any-topic".to_string()), Some("zh-CN".to_string()))
            .await
            .unwrap_err();
        assert!(after_begin_err.to_ascii_lowercase().contains("shutting down"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn clear_topic_auto_nodes_r2_rejects_archived_topic_without_mutating_graph_or_revision() {
        let store = GraftStore::open_in_memory().unwrap();
        let ws = store
            .get_or_create_workspace("/tmp/graft-r2-clear-arch", Some("r2-clear-arch"))
            .unwrap();
        let topic = store.create_topic(&ws.id, "To Archive", "", true).unwrap();

        let auto_1 = match store
            .upsert_auto_node(AutoNodeInput::new(
                &ws.id,
                &topic.id,
                NodeKind::Proposal,
                "Archived auto proposal",
                "Should stay untouched",
            ))
            .unwrap()
        {
            graft_core::AutoUpsertResult::Created { node, .. } => node,
            other => panic!("expected Created, got {other:?}"),
        };
        let auto_2 = match store
            .upsert_auto_node(AutoNodeInput::new(
                &ws.id,
                &topic.id,
                NodeKind::Premise,
                "Archived auto premise",
                "Should stay untouched",
            ))
            .unwrap()
        {
            graft_core::AutoUpsertResult::Created { node, .. } => node,
            other => panic!("expected Created, got {other:?}"),
        };
        store
            .create_edge(&topic.id, &auto_1.id, &auto_2.id, EdgeKind::BasedOn)
            .unwrap();
        store
            .upsert_node_translation(UpsertNodeTranslationInput {
                node_id: auto_1.id.clone(),
                lang: "zh-CN".to_string(),
                source_hash: auto_1.translation_source_hash(),
                title: "已归档自动方案".to_string(),
                detail: String::new(),
                verdict_reason: None,
            })
            .unwrap();

        let archived = store.archive_topic(&topic.id).unwrap();
        let rev_archived = archived.revision;

        let state = AppState::from_store(store);
        state.set_active_workspace_async(ws.id.clone()).await.unwrap();

        let err = state
            .clear_topic_auto_nodes_async(Some(topic.id.clone()))
            .await
            .unwrap_err();
        assert!(
            err.to_ascii_lowercase().contains("archived"),
            "expected archived topic rejection, got: {err}"
        );

        let (nodes, edges, translations, topic_after) = state
            .with_store_blocking({
                let tid = topic.id.clone();
                move |s| {
                    Ok((
                        s.list_nodes(&tid).map_err(|e| e.to_string())?,
                        s.list_edges(&tid).map_err(|e| e.to_string())?,
                        s.list_translations_for_topic(&tid, "zh-CN")
                            .map_err(|e| e.to_string())?,
                        s.get_topic(&tid).map_err(|e| e.to_string())?,
                    ))
                }
            })
            .await
            .unwrap();

        assert_eq!(nodes.len(), 2, "archived topic nodes must remain untouched");
        assert_eq!(edges.len(), 1, "archived topic edges must remain untouched");
        assert_eq!(
            translations.len(),
            1,
            "archived topic translations must remain untouched"
        );
        assert_eq!(
            topic_after.revision, rev_archived,
            "archived topic revision must remain unchanged"
        );
    }

    // =========================================================================
    // Feature 7C: Auto-Follow, Watcher Sync, Rebind IPC & Multi-Session Views
    // =========================================================================

    #[allow(clippy::too_many_arguments)]
    fn make_test_snapshot(
        session_id: &str,
        ws_id: Option<&str>,
        topic_id: Option<&str>,
        source: AgentSource,
        log_path: &str,
        cwd: Option<&str>,
        last_event_at: &str,
        is_live_event: bool,
    ) -> SessionSnapshot {
        SessionSnapshot {
            session_id: session_id.to_string(),
            external_session_id: Some(format!("ext-{session_id}")),
            workspace_id: ws_id.map(String::from),
            topic_id: topic_id.map(String::from),
            source,
            tool: source.into(),
            log_path: log_path.to_string(),
            cwd: cwd.map(String::from),
            model: Some("claude-sonnet-4".to_string()),
            cursor_offset: 128,
            line_cursor: 4,
            last_input_tokens: 12_000,
            uncached_input_tokens: 10_000,
            cached_tokens: 2_000,
            last_output_tokens: 600,
            total_tokens: 12_600,
            context_limit: 200_000,
            usage_ratio: 0.06,
            status: SessionHealthStatus::Active,
            last_event_at: last_event_at.to_string(),
            is_live_event,
        }
    }

    #[tokio::test]
    async fn app_settings_auto_follow_defaults_true_and_persists_with_redaction() {
        // Legacy persisted JSON lacking `auto_follow_active_session` MUST default to `true`.
        let legacy: AppSettings = serde_json::from_str(r#"{"proxy_port": 7788}"#).unwrap();
        assert!(legacy.auto_follow_active_session);
        assert!(AppSettings::default().auto_follow_active_session);

        let store = GraftStore::open_in_memory().unwrap();
        let state = AppState::from_store(store);
        assert!(state.settings_for_ipc().auto_follow_active_session);

        // Save secret key + disable auto-follow -> secret stays redacted while bool persists.
        let mut s = state.settings_for_ipc();
        s.auto_follow_active_session = false;
        s.distiller.api_key = Some("sk-follow-secret-123".to_string());
        state.update_settings(s).await.unwrap();

        let ipc = state.settings_for_ipc();
        assert!(!ipc.auto_follow_active_session);
        assert_eq!(
            ipc.distiller.api_key.as_deref(),
            Some(REDACTED_SECRET_SENTINEL)
        );
        let dbg_str = format!("{:?}", state.settings());
        assert!(dbg_str.contains("auto_follow_active_session: false"));
        assert!(!dbg_str.contains("sk-follow-secret-123"));

        // Round-tripping redacted IPC settings back to `true` preserves real secret in SQLite.
        let mut s2 = ipc;
        s2.auto_follow_active_session = true;
        state.update_settings(s2).await.unwrap();
        assert!(state.settings().auto_follow_active_session);
        assert_eq!(
            state.settings().distiller.api_key.as_deref(),
            Some("sk-follow-secret-123")
        );
    }

    #[tokio::test]
    async fn live_auto_follow_switches_workspace_and_topic_and_returns_previous_metadata() {
        let store = GraftStore::open_in_memory().unwrap();
        let ws_a = store
            .get_or_create_workspace("/tmp/graft-af-a", Some("Alpha"))
            .unwrap();
        let t_a1 = store.create_topic(&ws_a.id, "Alpha Topic 1", "", true).unwrap();

        let ws_b = store
            .get_or_create_workspace("/tmp/graft-af-b", Some("Beta"))
            .unwrap();
        let t_b1 = store.create_topic(&ws_b.id, "Beta Topic 1", "", true).unwrap();
        let t_b2 = store.create_topic(&ws_b.id, "Beta Topic 2", "", false).unwrap();
        let t_b_arch = store.create_topic(&ws_b.id, "Beta Archived", "", false).unwrap();
        store.archive_topic(&t_b_arch.id).unwrap();

        let state = AppState::from_store(store);
        state.set_active_workspace_async(ws_a.id.clone()).await.unwrap();
        assert_eq!(state.active_workspace_id().as_deref(), Some(ws_a.id.as_str()));

        // 1. Live event on (ws_b, t_b2) switches active workspace AND active topic!
        let snap_b2 = make_test_snapshot(
            "sess-codex-b2",
            Some(&ws_b.id),
            Some(&t_b2.id),
            AgentSource::Codex,
            "/tmp/codex-b2.jsonl",
            Some(&ws_b.root_path),
            "2099-01-01T00:00:10.000000Z",
            true,
        );
        let ev = state
            .sync_active_workspace_from_watcher_async(&snap_b2)
            .await
            .expect("expected auto_follow_session GraphUpdatedEvent");

        assert_eq!(ev.reason, "auto_follow_session");
        assert_eq!(ev.workspace_id.as_deref(), Some(ws_b.id.as_str()));
        assert_eq!(ev.topic_id.as_deref(), Some(t_b2.id.as_str()));
        assert_eq!(ev.previous_workspace_id.as_deref(), Some(ws_a.id.as_str()));
        assert_eq!(ev.previous_topic_id.as_deref(), Some(t_a1.id.as_str()));
        assert_eq!(ev.workspace_name.as_deref(), Some("Beta"));
        assert_eq!(ev.topic_title.as_deref(), Some("Beta Topic 2"));
        assert_eq!(ev.source_tool, Some(ToolKind::Codex));
        assert_eq!(ev.session_id.as_deref(), Some("sess-codex-b2"));
        assert_eq!(ev.log_path.as_deref(), Some("/tmp/codex-b2.jsonl"));

        assert_eq!(state.active_workspace_id().as_deref(), Some(ws_b.id.as_str()));
        assert_eq!(
            state.proxy_telemetry().config().active_workspace_path.as_deref(),
            Some(ws_b.root_path.as_str())
        );
        let (persisted_ws, db_ws_b) = state
            .with_store_blocking({
                let bid = ws_b.id.clone();
                move |s| {
                    Ok((
                        s.get_setting(KV_ACTIVE_WORKSPACE_KEY).map_err(|e| e.to_string())?,
                        s.get_workspace(&bid).map_err(|e| e.to_string())?,
                    ))
                }
            })
            .await
            .unwrap();
        assert_eq!(persisted_ws.as_deref(), Some(ws_b.id.as_str()));
        assert_eq!(db_ws_b.active_topic_id.as_deref(), Some(t_b2.id.as_str()));
        assert_eq!(
            state
                .watcher
                .lock()
                .unwrap()
                .fallback_workspace_path
                .as_deref(),
            Some(Path::new(&ws_b.root_path))
        );

        // 2. Same `(ws_b, t_b2)` live event with newer timestamp MUST NOT emit a duplicate switch toast.
        let snap_b2_same = make_test_snapshot(
            "sess-codex-b2",
            Some(&ws_b.id),
            Some(&t_b2.id),
            AgentSource::Codex,
            "/tmp/codex-b2.jsonl",
            Some(&ws_b.root_path),
            "2099-01-01T00:00:11.000000Z",
            true,
        );
        assert!(
            state
                .sync_active_workspace_from_watcher_async(&snap_b2_same)
                .await
                .is_none(),
            "same active (ws, topic) must not emit redundant auto_follow_session"
        );

        // 3. Same workspace, different topic `(ws_b, t_b1)` switches topic and records previous topic!
        let snap_b1 = make_test_snapshot(
            "sess-claude-b1",
            Some(&ws_b.id),
            Some(&t_b1.id),
            AgentSource::ClaudeCode,
            "/tmp/claude-b1.jsonl",
            Some(&ws_b.root_path),
            "2099-01-01T00:00:12.000000Z",
            true,
        );
        let ev2 = state
            .sync_active_workspace_from_watcher_async(&snap_b1)
            .await
            .expect("expected same-workspace topic switch event");
        assert_eq!(ev2.reason, "auto_follow_session");
        assert_eq!(ev2.workspace_id.as_deref(), Some(ws_b.id.as_str()));
        assert_eq!(ev2.topic_id.as_deref(), Some(t_b1.id.as_str()));
        assert_eq!(ev2.previous_workspace_id.as_deref(), Some(ws_b.id.as_str()));
        assert_eq!(ev2.previous_topic_id.as_deref(), Some(t_b2.id.as_str()));
        assert_eq!(ev2.source_tool, Some(ToolKind::Claude));

        // 4. Archived topic or mismatched workspace topic MUST NOT switch active topic!
        let snap_arch = make_test_snapshot(
            "sess-arch",
            Some(&ws_b.id),
            Some(&t_b_arch.id),
            AgentSource::Antigravity,
            "/tmp/arch.jsonl",
            Some(&ws_b.root_path),
            "2099-01-01T00:00:13.000000Z",
            true,
        );
        assert!(state
            .sync_active_workspace_from_watcher_async(&snap_arch)
            .await
            .is_none());
        let ws_b_after_arch = state
            .with_store_blocking({
                let bid = ws_b.id.clone();
                move |s| s.get_workspace(&bid).map_err(|e| e.to_string())
            })
            .await
            .unwrap();
        assert_eq!(
            ws_b_after_arch.active_topic_id.as_deref(),
            Some(t_b1.id.as_str()),
            "archived topic must never become active"
        );

        let snap_wrong_topic = make_test_snapshot(
            "sess-mismatch",
            Some(&ws_b.id),
            Some(&t_a1.id),
            AgentSource::Antigravity,
            "/tmp/mismatch.jsonl",
            Some(&ws_b.root_path),
            "2099-01-01T00:00:14.000000Z",
            true,
        );
        assert!(state
            .sync_active_workspace_from_watcher_async(&snap_wrong_topic)
            .await
            .is_none());

        // 5. Nonexistent workspace MUST be ignored cleanly.
        let snap_missing_ws = make_test_snapshot(
            "sess-missing",
            Some("ws-does-not-exist"),
            None,
            AgentSource::Antigravity,
            "/tmp/missing.jsonl",
            None,
            "2099-01-01T00:00:15.000000Z",
            true,
        );
        assert!(state
            .sync_active_workspace_from_watcher_async(&snap_missing_ws)
            .await
            .is_none());
        assert_eq!(state.active_workspace_id().as_deref(), Some(ws_b.id.as_str()));
    }

    #[tokio::test]
    async fn startup_non_live_events_never_hijack_selected_workspace_while_bootstrap_works_when_empty() {
        // Part A: Empty state bootstraps from first valid snapshot (even if `is_live_event == false`).
        let empty_store = GraftStore::open_in_memory().unwrap();
        let state = AppState::from_store(empty_store);
        assert!(state.active_workspace_id().is_none());

        let (ws_a, t_a1, ws_b, t_b1) = state
            .with_store_blocking(|s| {
                let wa = s
                    .get_or_create_workspace("/tmp/graft-boot-a", Some("BootA"))
                    .map_err(|e| e.to_string())?;
                let ta = s
                    .create_topic(&wa.id, "BootA Topic", "", true)
                    .map_err(|e| e.to_string())?;
                let wb = s
                    .get_or_create_workspace("/tmp/graft-boot-b", Some("BootB"))
                    .map_err(|e| e.to_string())?;
                let tb = s
                    .create_topic(&wb.id, "BootB Topic", "", true)
                    .map_err(|e| e.to_string())?;
                Ok((wa, ta, wb, tb))
            })
            .await
            .unwrap();

        let startup_snap_a = make_test_snapshot(
            "sess-boot-a",
            Some(&ws_a.id),
            Some(&t_a1.id),
            AgentSource::Antigravity,
            "/tmp/boot-a.jsonl",
            Some(&ws_a.root_path),
            "2026-12-30T01:00:00.000000Z",
            false,
        );
        let boot_ev = state
            .sync_active_workspace_from_watcher_async(&startup_snap_a)
            .await
            .expect("bootstrap from None should emit workspace_bootstrapped");
        assert_eq!(boot_ev.reason, "workspace_bootstrapped");
        assert_eq!(state.active_workspace_id().as_deref(), Some(ws_a.id.as_str()));
        assert_eq!(
            state.proxy_telemetry().config().active_workspace_path.as_deref(),
            Some(ws_a.root_path.as_str())
        );

        // Part B: Once active workspace is selected, a startup catch-up event (`is_live_event == false`)
        // with even a far-future timestamp MUST NOT hijack workspace or topic!
        let startup_snap_b = make_test_snapshot(
            "sess-boot-b",
            Some(&ws_b.id),
            Some(&t_b1.id),
            AgentSource::Codex,
            "/tmp/boot-b.jsonl",
            Some(&ws_b.root_path),
            "2099-12-31T23:59:59.000000Z",
            false,
        );
        assert!(
            state
                .sync_active_workspace_from_watcher_async(&startup_snap_b)
                .await
                .is_none(),
            "startup catch-up (is_live_event=false) must never hijack active workspace/topic"
        );
        assert_eq!(state.active_workspace_id().as_deref(), Some(ws_a.id.as_str()));
        assert_eq!(
            state.proxy_telemetry().config().active_workspace_path.as_deref(),
            Some(ws_a.root_path.as_str())
        );
    }

    #[tokio::test]
    async fn manual_switch_monotonicity_rejects_older_and_duplicate_events_and_follows_newer_turns() {
        let store = GraftStore::open_in_memory().unwrap();
        let ws_a = store
            .get_or_create_workspace("/tmp/graft-mono-a", Some("MonoA"))
            .unwrap();
        let t_a1 = store.create_topic(&ws_a.id, "A1", "", true).unwrap();
        let t_a2 = store.create_topic(&ws_a.id, "A2", "", false).unwrap();

        let ws_b = store
            .get_or_create_workspace("/tmp/graft-mono-b", Some("MonoB"))
            .unwrap();
        let t_b1 = store.create_topic(&ws_b.id, "B1", "", true).unwrap();

        let state = AppState::from_store(store);
        state.set_active_workspace_async(ws_a.id.clone()).await.unwrap();

        let now = Utc::now();
        let before_manual = (now - chrono::Duration::seconds(10))
            .to_rfc3339_opts(chrono::SecondsFormat::Micros, true);
        let after_manual_1 = (now + chrono::Duration::seconds(10))
            .to_rfc3339_opts(chrono::SecondsFormat::Micros, true);
        let after_manual_2 = (now + chrono::Duration::seconds(20))
            .to_rfc3339_opts(chrono::SecondsFormat::Micros, true);

        // 1. Live event written BEFORE the manual switch MUST be ignored!
        let pre_click_snap = make_test_snapshot(
            "sess-b",
            Some(&ws_b.id),
            Some(&t_b1.id),
            AgentSource::Codex,
            "/tmp/mono-b.jsonl",
            Some(&ws_b.root_path),
            &before_manual,
            true,
        );
        assert!(
            state
                .sync_active_workspace_from_watcher_async(&pre_click_snap)
                .await
                .is_none(),
            "event older than manual set_active_workspace must be ignored"
        );
        assert_eq!(state.active_workspace_id().as_deref(), Some(ws_a.id.as_str()));

        // 2. Genuinely newer live event AFTER manual switch MUST auto-follow!
        let newer_snap = make_test_snapshot(
            "sess-b",
            Some(&ws_b.id),
            Some(&t_b1.id),
            AgentSource::Codex,
            "/tmp/mono-b.jsonl",
            Some(&ws_b.root_path),
            &after_manual_1,
            true,
        );
        let ev = state
            .sync_active_workspace_from_watcher_async(&newer_snap)
            .await
            .expect("newer live event should auto-follow");
        assert_eq!(ev.workspace_id.as_deref(), Some(ws_b.id.as_str()));
        assert_eq!(ev.previous_workspace_id.as_deref(), Some(ws_a.id.as_str()));

        // 3. Duplicate snapshot with the exact same timestamp (`after_manual_1`) after a manual
        //    "切回" click back to `(ws_a, t_a2)` MUST NOT hijack back to ws_b!
        state.set_active_workspace_async(ws_a.id.clone()).await.unwrap();
        state
            .set_active_topic_async(ws_a.id.clone(), t_a2.id.clone())
            .await
            .unwrap();
        assert!(
            state
                .sync_active_workspace_from_watcher_async(&newer_snap)
                .await
                .is_none(),
            "replayed pre-click timestamp must not override manual switch-back"
        );
        assert_eq!(state.active_workspace_id().as_deref(), Some(ws_a.id.as_str()));
        let active_tid_a = state
            .with_store_blocking({
                let aid = ws_a.id.clone();
                move |s| Ok(s.get_workspace(&aid).unwrap().active_topic_id)
            })
            .await
            .unwrap();
        assert_eq!(active_tid_a.as_deref(), Some(t_a2.id.as_str()));

        // 4. Strictly newer live event (`after_manual_2`) on `t_a1` IS followed after manual switch!
        let snap_a1_new = make_test_snapshot(
            "sess-a1",
            Some(&ws_a.id),
            Some(&t_a1.id),
            AgentSource::Antigravity,
            "/tmp/mono-a1.jsonl",
            Some(&ws_a.root_path),
            &after_manual_2,
            true,
        );
        let ev2 = state
            .sync_active_workspace_from_watcher_async(&snap_a1_new)
            .await
            .expect("strictly newer live turn after manual switch should follow");
        assert_eq!(ev2.topic_id.as_deref(), Some(t_a1.id.as_str()));
        assert_eq!(ev2.previous_topic_id.as_deref(), Some(t_a2.id.as_str()));
    }

    #[tokio::test]
    async fn pin_mode_prevents_auto_follow_on_live_events_and_distill_completed() {
        let store = GraftStore::open_in_memory().unwrap();
        let ws_a = store
            .get_or_create_workspace("/tmp/graft-pin-a", Some("PinA"))
            .unwrap();
        let t_a1 = store.create_topic(&ws_a.id, "Pinned Topic", "", true).unwrap();
        let t_a2 = store.create_topic(&ws_a.id, "Other Topic", "", false).unwrap();

        let ws_b = store
            .get_or_create_workspace("/tmp/graft-pin-b", Some("PinB"))
            .unwrap();
        let t_b1 = store.create_topic(&ws_b.id, "Beta Topic", "", true).unwrap();

        let state = AppState::from_store(store);
        state.set_active_workspace_async(ws_a.id.clone()).await.unwrap();

        // Turn OFF auto-follow (Pin mode).
        let mut settings = state.settings_for_ipc();
        settings.auto_follow_active_session = false;
        state.update_settings(settings).await.unwrap();

        let live_b = make_test_snapshot(
            "sess-b",
            Some(&ws_b.id),
            Some(&t_b1.id),
            AgentSource::Codex,
            "/tmp/pin-b.jsonl",
            Some(&ws_b.root_path),
            "2099-01-01T00:00:01.000000Z",
            true,
        );
        assert!(
            state
                .sync_active_workspace_from_watcher_async(&live_b)
                .await
                .is_none(),
            "pin mode must not auto-switch workspace"
        );
        assert_eq!(state.active_workspace_id().as_deref(), Some(ws_a.id.as_str()));
        assert_eq!(
            state.proxy_telemetry().config().active_workspace_path.as_deref(),
            Some(ws_a.root_path.as_str())
        );

        let distill_ev = DistillCompletedEvent {
            workspace_id: ws_a.id.clone(),
            topic_id: t_a2.id.clone(),
            source: AgentSource::Antigravity,
            log_path: "/tmp/pin-a.jsonl".to_string(),
            external_session_id: None,
            stats: DistillApplyStats::default(),
        };
        let graph_ev = state
            .handle_distill_completed_auto_follow_async(&distill_ev)
            .await;
        assert_eq!(graph_ev.reason, "distill_completed");
        let ws_a_after = state
            .with_store_blocking({
                let aid = ws_a.id.clone();
                move |s| s.get_workspace(&aid).map_err(|e| e.to_string())
            })
            .await
            .unwrap();
        assert_eq!(
            ws_a_after.active_topic_id.as_deref(),
            Some(t_a1.id.as_str()),
            "pin mode must keep pinned active topic intact on DistillCompleted"
        );
    }

    #[tokio::test]
    async fn distill_completed_follows_foreground_topic_route_but_never_hijacks_from_background_or_manual() {
        let store = GraftStore::open_in_memory().unwrap();
        let ws = store
            .get_or_create_workspace("/tmp/graft-dc-ws", Some("DistillFollow"))
            .unwrap();
        let t_placeholder = store
            .create_topic(&ws.id, "Active Session", "", true)
            .unwrap();
        let t_routed = store
            .create_topic(&ws.id, "Auth Refactor", "", false)
            .unwrap();
        let t_background = store
            .create_topic(&ws.id, "Old Background Task", "", false)
            .unwrap();
        let t_archived = store.create_topic(&ws.id, "Archived", "", false).unwrap();
        store.archive_topic(&t_archived.id).unwrap();
        let t_later = store
            .create_topic(&ws.id, "Later Split", "", false)
            .unwrap();

        let state = AppState::from_store(store);
        state.set_active_workspace_async(ws.id.clone()).await.unwrap();

        // 1. Live turn arrives on foreground session (same `(ws, t_placeholder)` as active ->
        //    no switch toast yet, but registers `/tmp/fg-session.jsonl` as foreground session).
        let fg_snap = make_test_snapshot(
            "sess-fg",
            Some(&ws.id),
            Some(&t_placeholder.id),
            AgentSource::Antigravity,
            "/tmp/fg-session.jsonl",
            Some(&ws.root_path),
            "2099-01-01T00:00:01.000000Z",
            true,
        );
        assert!(state
            .sync_active_workspace_from_watcher_async(&fg_snap)
            .await
            .is_none());

        // 2. Unrelated background session finishes distilling -> MUST NOT hijack active topic!
        let bg_distill = DistillCompletedEvent {
            workspace_id: ws.id.clone(),
            topic_id: t_background.id.clone(),
            source: AgentSource::Codex,
            log_path: "/tmp/old-background-session.jsonl".to_string(),
            external_session_id: None,
            stats: DistillApplyStats::default(),
        };
        let bg_graph_ev = state
            .handle_distill_completed_auto_follow_async(&bg_distill)
            .await;
        assert_eq!(bg_graph_ev.reason, "distill_completed");
        assert_eq!(
            state
                .with_store(|s| Ok(s.get_workspace(&ws.id).unwrap().active_topic_id))
                .unwrap()
                .as_deref(),
            Some(t_placeholder.id.as_str())
        );

        // 3. Foreground session's distiller `topic_route` creates/switches to `t_routed` ->
        //    MUST auto-follow active topic to `t_routed` and report `previous_topic_id`!
        let fg_distill = DistillCompletedEvent {
            workspace_id: ws.id.clone(),
            topic_id: t_routed.id.clone(),
            source: AgentSource::Antigravity,
            log_path: "/tmp/fg-session.jsonl".to_string(),
            external_session_id: Some("conv-fg".to_string()),
            stats: DistillApplyStats {
                nodes_created: 2,
                ..Default::default()
            },
        };
        let fg_graph_ev = state
            .handle_distill_completed_auto_follow_async(&fg_distill)
            .await;
        assert_eq!(fg_graph_ev.reason, "auto_follow_session");
        assert_eq!(fg_graph_ev.workspace_id.as_deref(), Some(ws.id.as_str()));
        assert_eq!(fg_graph_ev.topic_id.as_deref(), Some(t_routed.id.as_str()));
        assert_eq!(
            fg_graph_ev.previous_workspace_id.as_deref(),
            Some(ws.id.as_str())
        );
        assert_eq!(
            fg_graph_ev.previous_topic_id.as_deref(),
            Some(t_placeholder.id.as_str())
        );
        assert_eq!(fg_graph_ev.workspace_name.as_deref(), Some("DistillFollow"));
        assert_eq!(fg_graph_ev.topic_title.as_deref(), Some("Auth Refactor"));
        assert_eq!(fg_graph_ev.source_tool, Some(ToolKind::Antigravity));
        assert_eq!(fg_graph_ev.session_id.as_deref(), Some("sess-fg"));
        assert_eq!(
            fg_graph_ev.log_path.as_deref(),
            Some("/tmp/fg-session.jsonl")
        );
        assert_eq!(
            state
                .with_store(|s| Ok(s.get_workspace(&ws.id).unwrap().active_topic_id))
                .unwrap()
                .as_deref(),
            Some(t_routed.id.as_str())
        );

        // 4. Archived topic in DistillCompleted MUST NOT become active.
        let arch_distill = DistillCompletedEvent {
            workspace_id: ws.id.clone(),
            topic_id: t_archived.id.clone(),
            source: AgentSource::Antigravity,
            log_path: "/tmp/fg-session.jsonl".to_string(),
            external_session_id: None,
            stats: DistillApplyStats::default(),
        };
        let arch_ev = state
            .handle_distill_completed_auto_follow_async(&arch_distill)
            .await;
        assert_eq!(arch_ev.reason, "distill_completed");
        assert_eq!(
            state
                .with_store(|s| Ok(s.get_workspace(&ws.id).unwrap().active_topic_id))
                .unwrap()
                .as_deref(),
            Some(t_routed.id.as_str())
        );

        // 5. Manual topic switch clears foreground session -> delayed DistillCompleted MUST NOT hijack!
        state
            .set_active_topic_async(ws.id.clone(), t_placeholder.id.clone())
            .await
            .unwrap();
        let post_manual_distill = DistillCompletedEvent {
            workspace_id: ws.id.clone(),
            topic_id: t_later.id.clone(),
            source: AgentSource::Antigravity,
            log_path: "/tmp/fg-session.jsonl".to_string(),
            external_session_id: None,
            stats: DistillApplyStats::default(),
        };
        let post_ev = state
            .handle_distill_completed_auto_follow_async(&post_manual_distill)
            .await;
        assert_eq!(post_ev.reason, "distill_completed");
        assert_eq!(
            state
                .with_store(|s| Ok(s.get_workspace(&ws.id).unwrap().active_topic_id))
                .unwrap()
                .as_deref(),
            Some(t_placeholder.id.as_str()),
            "delayed DistillCompleted must not override a manual topic switch"
        );
    }

    #[tokio::test]
    async fn rebind_session_topic_syncs_db_live_watcher_and_rejects_invalid_targets() {
        let tmp = std::env::temp_dir().join(format!("graft-rebind-test-{}", uuid::Uuid::new_v4()));
        let brain_root = tmp.join("brain");
        let conv_dir = brain_root.join("conv-rebind-1").join(".system_generated").join("logs");
        let ws_a_dir = tmp.join("repo-alpha");
        let ws_b_dir = tmp.join("repo-beta");
        std::fs::create_dir_all(&conv_dir).unwrap();
        std::fs::create_dir_all(&ws_a_dir).unwrap();
        std::fs::create_dir_all(&ws_b_dir).unwrap();

        let store = GraftStore::open_in_memory().unwrap();
        let ws_a = store
            .get_or_create_workspace(&ws_a_dir, Some("Alpha"))
            .unwrap();
        let t_a1 = store.create_topic(&ws_a.id, "Alpha Main", "", true).unwrap();
        let ws_b = store
            .get_or_create_workspace(&ws_b_dir, Some("Beta"))
            .unwrap();
        let t_b1 = store.create_topic(&ws_b.id, "Beta Main", "", true).unwrap();
        let t_b_target = store
            .create_topic(&ws_b.id, "Beta Rebound Target", "", false)
            .unwrap();
        let t_b_archived = store
            .create_topic(&ws_b.id, "Beta Archived", "", false)
            .unwrap();
        store.archive_topic(&t_b_archived.id).unwrap();

        let state = AppState::from_store(store);
        state.set_active_workspace_async(ws_a.id.clone()).await.unwrap();

        let watcher_cfg = WatcherConfig {
            roots: vec![graft_watcher::WatchRoot::new(
                AgentSource::Antigravity,
                brain_root.clone(),
            )],
            fallback_scan_ms: 100,
            scan_on_start: true,
            fallback_workspace_path: Some(PathBuf::from(&ws_a.root_path)),
            ..WatcherConfig::default()
        };
        let watcher = SessionWatcher::start_with_store(state.store_arc(), watcher_cfg).unwrap();
        let mut rx = watcher.subscribe();
        state.install_watcher(watcher).ok().unwrap();

        // Switch active workspace to ws_b BEFORE writing an unmapped transcript ->
        // proves `set_active_workspace_async` called `sync_watcher_fallback_workspace` live!
        state.set_active_workspace_async(ws_b.id.clone()).await.unwrap();

        let transcript = conv_dir.join("transcript.jsonl");
        let turn1 = serde_json::json!({
            "step_index": 0,
            "role": "user",
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "content": "Let's inspect the current module layout",
            "created_at": "2099-01-01T00:00:01.000000Z"
        });
        std::fs::write(&transcript, format!("{turn1}\n")).unwrap();

        // Wait for live SessionUpdated bound to fallback workspace ws_b / t_b1.
        let snap1 = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                match rx.recv().await {
                    Ok(WatcherEvent::SessionUpdated(s)) => break s,
                    Ok(_) => continue,
                    Err(e) => panic!("watcher channel error: {e}"),
                }
            }
        })
        .await
        .expect("timed out waiting for initial SessionUpdated");
        assert!(snap1.is_live_event);
        assert_eq!(snap1.workspace_id.as_deref(), Some(ws_b.id.as_str()));
        assert_eq!(snap1.topic_id.as_deref(), Some(t_b1.id.as_str()));

        // Error rejections: archived topic, mismatched workspace, nonexistent session, bad paths.
        assert!(state
            .rebind_session_topic_async(
                snap1.log_path.clone(),
                ws_b.id.clone(),
                t_b_archived.id.clone(),
            )
            .await
            .is_err());
        assert!(state
            .rebind_session_topic_async(
                snap1.log_path.clone(),
                ws_a.id.clone(),
                t_b_target.id.clone(),
            )
            .await
            .is_err());
        assert!(state
            .rebind_session_topic_async(
                "/tmp/nonexistent-session-999.jsonl".to_string(),
                ws_b.id.clone(),
                t_b_target.id.clone(),
            )
            .await
            .is_err());
        assert!(state
            .rebind_session_topic_async(
                "relative/path.jsonl".to_string(),
                ws_b.id.clone(),
                t_b_target.id.clone(),
            )
            .await
            .is_err());
        assert!(state
            .rebind_session_topic_async(
                "/tmp/../etc/passwd".to_string(),
                ws_b.id.clone(),
                t_b_target.id.clone(),
            )
            .await
            .is_err());

        // Valid rebind to `(ws_b, t_b_target)` (and verify DB + sidecar metadata + live watcher).
        let (rebound, rev) = state
            .rebind_session_topic_async(
                snap1.log_path.clone(),
                ws_b.id.clone(),
                t_b_target.id.clone(),
            )
            .await
            .unwrap();
        assert_eq!(rebound.workspace_id.as_deref(), Some(ws_b.id.as_str()));
        assert_eq!(rebound.topic_id.as_deref(), Some(t_b_target.id.as_str()));
        assert_eq!(rev, Some(t_b_target.revision));

        let meta = state
            .with_store(|s| {
                load_session_meta(s, &rebound.id).map_err(|e| e.to_string())
            })
            .unwrap()
            .expect("sidecar meta should be saved on rebind");
        assert!(meta.topic_routed);
        assert!(meta.manual_workspace_pinned);
        assert_eq!(meta.cwd_provenance, Some(CwdProvenance::Mapped));

        // Append Turn 2 -> live watcher MUST keep the rebound `(ws_b, t_b_target)` binding!
        let turn2 = serde_json::json!({
            "step_index": 1,
            "role": "user",
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "content": "Continue working on the rebound topic",
            "created_at": "2099-01-01T00:00:05.000000Z"
        });
        {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(&transcript)
                .unwrap();
            writeln!(f, "{turn2}").unwrap();
        }

        let snap2 = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                match rx.recv().await {
                    Ok(WatcherEvent::SessionUpdated(s)) if s.line_cursor > snap1.line_cursor => {
                        break s
                    }
                    Ok(_) => continue,
                    Err(e) => panic!("watcher channel error: {e}"),
                }
            }
        })
        .await
        .expect("timed out waiting for post-rebind SessionUpdated");
        assert_eq!(
            snap2.workspace_id.as_deref(),
            Some(ws_b.id.as_str()),
            "live watcher must keep rebound workspace"
        );
        assert_eq!(
            snap2.topic_id.as_deref(),
            Some(t_b_target.id.as_str()),
            "live watcher must keep rebound topic after rebind_session_topic"
        );

        // Also rebind across workspaces back to `(ws_a, t_a1)` and verify DB updates cleanly.
        let (rebound_a, _) = state
            .rebind_session_topic_async(
                snap1.log_path.clone(),
                ws_a.id.clone(),
                t_a1.id.clone(),
            )
            .await
            .unwrap();
        assert_eq!(rebound_a.workspace_id.as_deref(), Some(ws_a.id.as_str()));
        assert_eq!(rebound_a.topic_id.as_deref(), Some(t_a1.id.as_str()));

        state.shutdown_services().await;
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn dashboard_active_session_views_resolves_multi_workspace_shared_counts_and_50_cap() {
        let store = GraftStore::open_in_memory().unwrap();
        let ws_1 = store
            .get_or_create_workspace("/tmp/graft-views-1", Some("Workspace One"))
            .unwrap();
        let t_1_auth = store.create_topic(&ws_1.id, "Auth", "", true).unwrap();
        let t_1_ui = store.create_topic(&ws_1.id, "UI Polish", "", false).unwrap();

        let ws_2 = store
            .get_or_create_workspace("/tmp/graft-views-2", Some("Workspace Two"))
            .unwrap();
        let t_2_arch = store.create_topic(&ws_2.id, "Legacy Arch", "", true).unwrap();
        store.archive_topic(&t_2_arch.id).unwrap();

        // Two active sessions sharing (ws_1, t_1_auth): Antigravity + Codex.
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws_1.id.clone()),
                topic_id: Some(t_1_auth.id.clone()),
                tool: ToolKind::Antigravity,
                external_session_id: Some("ag-1".to_string()),
                log_path: "/tmp/views/ag-1.jsonl".to_string(),
                cwd: Some(ws_1.root_path.clone()),
                input_tokens: 15_000,
                output_tokens: 500,
                cached_tokens: 1_000,
                total_tokens: 15_500,
                byte_offset: 100,
                line_cursor: 2,
                epoch: 0,
                is_active: true,
                last_event_at: Some("2026-12-30T10:00:05.000000Z".to_string()),
            })
            .unwrap();
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws_1.id.clone()),
                topic_id: Some(t_1_auth.id.clone()),
                tool: ToolKind::Codex,
                external_session_id: Some("codex-1".to_string()),
                log_path: "/tmp/views/codex-1.jsonl".to_string(),
                cwd: Some(ws_1.root_path.clone()),
                input_tokens: 20_000,
                output_tokens: 800,
                cached_tokens: 0,
                total_tokens: 20_800,
                byte_offset: 200,
                line_cursor: 3,
                epoch: 0,
                is_active: true,
                last_event_at: Some("2026-12-30T18:00:06+08:00".to_string()), // 10:00:06Z (newest!)
            })
            .unwrap();

        // Inactive handed-off session on the SAME (ws_1, t_1_auth) MUST NOT appear in
        // `active_session_views` and MUST NOT inflate `shared_topic_session_count`!
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws_1.id.clone()),
                topic_id: Some(t_1_auth.id.clone()),
                tool: ToolKind::Antigravity,
                external_session_id: Some("ag-old".to_string()),
                log_path: "/tmp/views/ag-old.jsonl".to_string(),
                cwd: Some(ws_1.root_path.clone()),
                input_tokens: 100_000,
                output_tokens: 2_000,
                cached_tokens: 0,
                total_tokens: 102_000,
                byte_offset: 900,
                line_cursor: 20,
                epoch: 0,
                is_active: false,
                last_event_at: Some("2026-12-30T10:00:07.000000Z".to_string()),
            })
            .unwrap();

        // Active second Antigravity window on (ws_1, t_1_ui).
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws_1.id.clone()),
                topic_id: Some(t_1_ui.id.clone()),
                tool: ToolKind::Antigravity,
                external_session_id: Some("ag-2".to_string()),
                log_path: "/tmp/views/ag-2.jsonl".to_string(),
                cwd: Some(ws_1.root_path.clone()),
                input_tokens: 5_000,
                output_tokens: 200,
                cached_tokens: 0,
                total_tokens: 5_200,
                byte_offset: 50,
                line_cursor: 1,
                epoch: 0,
                is_active: true,
                last_event_at: Some("2026-12-30T10:00:04.000000Z".to_string()),
            })
            .unwrap();

        // Active Claude Code session in ws_2 pointing at an archived topic.
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws_2.id.clone()),
                topic_id: Some(t_2_arch.id.clone()),
                tool: ToolKind::Claude,
                external_session_id: Some("claude-1".to_string()),
                log_path: "/tmp/views/claude-1.jsonl".to_string(),
                cwd: Some(ws_2.root_path.clone()),
                input_tokens: 12_000,
                output_tokens: 400,
                cached_tokens: 0,
                total_tokens: 12_400,
                byte_offset: 80,
                line_cursor: 2,
                epoch: 0,
                is_active: true,
                last_event_at: Some("2026-12-30T10:00:03.000000Z".to_string()),
            })
            .unwrap();

        // Active unmapped session (workspace_id = None, topic_id = None).
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: None,
                topic_id: None,
                tool: ToolKind::Antigravity,
                external_session_id: Some("ag-unmapped".to_string()),
                log_path: "/tmp/views/ag-unmapped.jsonl".to_string(),
                cwd: None,
                input_tokens: 1_000,
                output_tokens: 100,
                cached_tokens: 0,
                total_tokens: 1_100,
                byte_offset: 20,
                line_cursor: 1,
                epoch: 0,
                is_active: true,
                last_event_at: Some("2026-12-30T10:00:02.000000Z".to_string()),
            })
            .unwrap();

        let state = AppState::from_store(store);
        let dash = state.build_dashboard_state_async().await.unwrap();

        // Backward-compatible `sessions` still contains all 6 rows (5 active + 1 inactive).
        assert_eq!(dash.sessions.len(), 6);
        // `active_session_views` contains the 5 active sessions ordered chronologically DESC!
        assert_eq!(dash.active_session_views.len(), 5);

        let paths: Vec<&str> = dash
            .active_session_views
            .iter()
            .map(|v| v.session.log_path.as_str())
            .collect();
        assert_eq!(
            paths,
            vec![
                "/tmp/views/codex-1.jsonl",
                "/tmp/views/ag-1.jsonl",
                "/tmp/views/ag-2.jsonl",
                "/tmp/views/claude-1.jsonl",
                "/tmp/views/ag-unmapped.jsonl",
            ]
        );

        let codex_v = &dash.active_session_views[0];
        assert_eq!(codex_v.workspace_name.as_deref(), Some("Workspace One"));
        assert_eq!(codex_v.topic_title.as_deref(), Some("Auth"));
        assert!(!codex_v.topic_archived);
        assert_eq!(codex_v.shared_topic_session_count, 2);

        let ag1_v = &dash.active_session_views[1];
        assert_eq!(ag1_v.workspace_name.as_deref(), Some("Workspace One"));
        assert_eq!(ag1_v.topic_title.as_deref(), Some("Auth"));
        assert!(!ag1_v.topic_archived);
        assert_eq!(ag1_v.shared_topic_session_count, 2);

        let ag2_v = &dash.active_session_views[2];
        assert_eq!(ag2_v.topic_title.as_deref(), Some("UI Polish"));
        assert_eq!(ag2_v.shared_topic_session_count, 1);

        let claude_v = &dash.active_session_views[3];
        assert_eq!(claude_v.workspace_name.as_deref(), Some("Workspace Two"));
        assert_eq!(claude_v.topic_title.as_deref(), Some("Legacy Arch"));
        assert!(claude_v.topic_archived);
        assert_eq!(claude_v.shared_topic_session_count, 1);

        let unmapped_v = &dash.active_session_views[4];
        assert_eq!(unmapped_v.workspace_name, None);
        assert_eq!(unmapped_v.topic_title, None);
        assert!(!unmapped_v.topic_archived);
        assert_eq!(unmapped_v.shared_topic_session_count, 0);

        // Generous 50-session cap test: add 50 more active sessions -> total 55, capped cleanly at 50!
        state
            .with_store(|s| {
                for i in 0..50 {
                    s.upsert_session(UpsertSessionInput {
                        workspace_id: Some(ws_1.id.clone()),
                        topic_id: Some(t_1_ui.id.clone()),
                        tool: ToolKind::Antigravity,
                        external_session_id: Some(format!("bulk-{i}")),
                        log_path: format!("/tmp/views/bulk-{i:02}.jsonl"),
                        cwd: Some(ws_1.root_path.clone()),
                        input_tokens: 1_000,
                        output_tokens: 100,
                        cached_tokens: 0,
                        total_tokens: 1_100,
                        byte_offset: 10,
                        line_cursor: 1,
                        epoch: 0,
                        is_active: true,
                        last_event_at: Some(format!("2026-12-30T11:00:{i:02}.000000Z")),
                    })
                    .map_err(|e| e.to_string())?;
                }
                Ok(())
            })
            .unwrap();

        let dash_capped = state.build_dashboard_state_async().await.unwrap();
        assert_eq!(dash_capped.active_session_views.len(), MAX_DASHBOARD_SESSIONS);
        assert_eq!(dash_capped.sessions.len(), MAX_DASHBOARD_SESSIONS);
        assert_eq!(
            dash_capped.active_session_views[0].session.log_path,
            "/tmp/views/bulk-49.jsonl"
        );
    }

    #[tokio::test]
    async fn r1_whole_second_antigravity_turns_same_second_upgrades_and_skewed_timestamp_recovery() {
        assert!(is_whole_second_rfc3339("2026-12-30T04:05:22Z"));
        assert!(is_whole_second_rfc3339("2026-12-30T12:05:22+08:00"));
        assert!(!is_whole_second_rfc3339("2026-12-30T04:05:22.000000Z"));
        assert!(!is_whole_second_rfc3339("2026-12-30T04:05:22.1Z"));
        assert!(!is_whole_second_rfc3339("not-a-timestamp"));

        let store = GraftStore::open_in_memory().unwrap();
        let ws_a = store
            .get_or_create_workspace("/tmp/graft-r1-sec-a", Some("SecA"))
            .unwrap();
        let t_a1 = store.create_topic(&ws_a.id, "A1", "", true).unwrap();

        let ws_b = store
            .get_or_create_workspace("/tmp/graft-r1-sec-b", Some("SecB"))
            .unwrap();
        let t_b1 = store.create_topic(&ws_b.id, "B1", "", true).unwrap();
        let t_b2 = store.create_topic(&ws_b.id, "B2 Routed", "", false).unwrap();

        let ws_c = store
            .get_or_create_workspace("/tmp/graft-r1-sec-c", Some("SecC"))
            .unwrap();
        let t_c1 = store.create_topic(&ws_c.id, "C1", "", true).unwrap();

        let state = AppState::from_store(store);
        state.set_active_workspace_async(ws_a.id.clone()).await.unwrap();

        let manual_ts = state
            .auto_follow
            .read()
            .unwrap()
            .last_manual_switch_at
            .expect("manual switch should stamp last_manual_switch_at");
        let same_second_whole = manual_ts.format("%Y-%m-%dT%H:%M:%SZ").to_string();
        let older_whole = (manual_ts - chrono::Duration::seconds(2))
            .format("%Y-%m-%dT%H:%M:%SZ")
            .to_string();

        // (b-1) Older whole-second `(T - 2s)Z` after manual switch MUST be rejected!
        let older_snap = make_test_snapshot(
            "sess-old-sec",
            Some(&ws_b.id),
            Some(&t_b1.id),
            AgentSource::Antigravity,
            "/tmp/r1-old-sec.jsonl",
            Some(&ws_b.root_path),
            &older_whole,
            true,
        );
        assert!(
            state
                .sync_active_workspace_from_watcher_async(&older_snap)
                .await
                .is_none(),
            "whole-second event from 2s before manual switch must be rejected"
        );
        assert_eq!(state.active_workspace_id().as_deref(), Some(ws_a.id.as_str()));

        // (a) Unseen whole-second Antigravity turn within the EXACT same second as manual switch
        //     MUST be accepted AND register `foreground_session` so DistillCompleted follows!
        let mut ag_step0 = make_test_snapshot(
            "sess-ag-same-sec",
            Some(&ws_b.id),
            Some(&t_b1.id),
            AgentSource::Antigravity,
            "/tmp/r1-ag-same-sec.jsonl",
            Some(&ws_b.root_path),
            &same_second_whole,
            true,
        );
        ag_step0.cursor_offset = 100;
        ag_step0.line_cursor = 1;
        let ev_a = state
            .sync_active_workspace_from_watcher_async(&ag_step0)
            .await
            .expect("unseen whole-second Antigravity turn in same second must auto-follow");
        assert_eq!(ev_a.reason, "auto_follow_session");
        assert_eq!(ev_a.workspace_id.as_deref(), Some(ws_b.id.as_str()));
        assert_eq!(ev_a.topic_id.as_deref(), Some(t_b1.id.as_str()));

        // Verify `foreground_session` was registered -> DistillCompleted topic_route follows!
        let dc_ev = state
            .handle_distill_completed_auto_follow_async(&DistillCompletedEvent {
                workspace_id: ws_b.id.clone(),
                topic_id: t_b2.id.clone(),
                source: AgentSource::Antigravity,
                log_path: "/tmp/r1-ag-same-sec.jsonl".to_string(),
                external_session_id: None,
                stats: DistillApplyStats::default(),
            })
            .await;
        assert_eq!(dc_ev.reason, "auto_follow_session");
        assert_eq!(dc_ev.topic_id.as_deref(), Some(t_b2.id.as_str()));

        // (b-2) Exact replayed snapshot (same cursor & line) after a manual switch-back
        //       MUST be rejected even within the exact same whole second!
        state.set_active_workspace_async(ws_a.id.clone()).await.unwrap();
        assert!(
            state
                .sync_active_workspace_from_watcher_async(&ag_step0)
                .await
                .is_none(),
            "replayed same-cursor whole-second snapshot must not override manual switch-back"
        );
        assert_eq!(state.active_workspace_id().as_deref(), Some(ws_a.id.as_str()));

        // (c-1) Same-session provenance upgrade within the EXACT same whole second (step 0 -> step 1
        //       with advanced `cursor_offset`/`line_cursor`) MUST be accepted!
        let manual_ts_2 = state
            .auto_follow
            .read()
            .unwrap()
            .last_manual_switch_at
            .unwrap();
        let same_second_2 = manual_ts_2.format("%Y-%m-%dT%H:%M:%SZ").to_string();
        let mut ag_step1_upgrade = SessionSnapshot {
            workspace_id: Some(ws_b.id.clone()),
            topic_id: Some(t_b1.id.clone()),
            cwd: Some(ws_b.root_path.clone()),
            cursor_offset: 320,
            line_cursor: 2,
            last_event_at: same_second_2.clone(),
            ..ag_step0.clone()
        };
        let ev_upgrade = state
            .sync_active_workspace_from_watcher_async(&ag_step1_upgrade)
            .await
            .expect("advanced cursor in same whole second must auto-follow");
        assert_eq!(ev_upgrade.workspace_id.as_deref(), Some(ws_b.id.as_str()));

        // Follow-up provenance upgrade of the SAME session in the SAME whole second (ws_b -> ws_c)!
        ag_step1_upgrade.workspace_id = Some(ws_c.id.clone());
        ag_step1_upgrade.topic_id = Some(t_c1.id.clone());
        ag_step1_upgrade.cwd = Some(ws_c.root_path.clone());
        ag_step1_upgrade.cursor_offset = 540;
        ag_step1_upgrade.line_cursor = 3;
        let ev_upgrade_c = state
            .sync_active_workspace_from_watcher_async(&ag_step1_upgrade)
            .await
            .expect("same-session provenance upgrade in same whole second must switch to ws_c");
        assert_eq!(ev_upgrade_c.workspace_id.as_deref(), Some(ws_c.id.as_str()));

        // (c-2) A DIFFERENT Antigravity window emitting in the SAME whole second MUST also follow!
        let win2_same_sec = make_test_snapshot(
            "sess-ag-win2",
            Some(&ws_a.id),
            Some(&t_a1.id),
            AgentSource::Antigravity,
            "/tmp/r1-ag-win2.jsonl",
            Some(&ws_a.root_path),
            &same_second_2,
            true,
        );
        let ev_win2 = state
            .sync_active_workspace_from_watcher_async(&win2_same_sec)
            .await
            .expect("second Antigravity window in same whole second must auto-follow");
        assert_eq!(ev_win2.workspace_id.as_deref(), Some(ws_a.id.as_str()));

        // (d) Future-skewed event (`now + 5s`) MUST NOT poison real-clock events after a manual switch!
        let skewed_ts = (Utc::now() + chrono::Duration::seconds(5))
            .to_rfc3339_opts(chrono::SecondsFormat::Micros, true);
        let skewed_snap = make_test_snapshot(
            "sess-skewed",
            Some(&ws_b.id),
            Some(&t_b1.id),
            AgentSource::Codex,
            "/tmp/r1-skewed.jsonl",
            Some(&ws_b.root_path),
            &skewed_ts,
            true,
        );
        assert!(state
            .sync_active_workspace_from_watcher_async(&skewed_snap)
            .await
            .is_some());

        // Manual switch resets `last_live_event_at`, while retaining `observed_sessions`.
        state.set_active_workspace_async(ws_a.id.clone()).await.unwrap();
        let post_manual_ts = state
            .auto_follow
            .read()
            .unwrap()
            .last_manual_switch_at
            .unwrap();

        // Replaying the pre-click skewed snapshot MUST still be rejected!
        assert!(
            state
                .sync_active_workspace_from_watcher_async(&skewed_snap)
                .await
                .is_none(),
            "replayed skewed snapshot must not override manual switch"
        );

        // A genuinely new real-clock event (`post_manual_ts + 50ms`, well BEFORE `now + 5s`!)
        // MUST immediately follow without being blocked by the prior skewed event!
        let real_clock_after = (post_manual_ts + chrono::Duration::milliseconds(50))
            .to_rfc3339_opts(chrono::SecondsFormat::Micros, true);
        let real_snap = make_test_snapshot(
            "sess-real-after",
            Some(&ws_c.id),
            Some(&t_c1.id),
            AgentSource::ClaudeCode,
            "/tmp/r1-real-after.jsonl",
            Some(&ws_c.root_path),
            &real_clock_after,
            true,
        );
        let ev_real = state
            .sync_active_workspace_from_watcher_async(&real_snap)
            .await
            .expect("real-clock turn after manual switch must not be poisoned by earlier skewed timestamp");
        assert_eq!(ev_real.workspace_id.as_deref(), Some(ws_c.id.as_str()));
    }

    #[tokio::test]
    async fn r1_cross_workspace_rebind_syncs_cwd_downgrades_brief_header_and_survives_restart() {
        let tmp = std::env::temp_dir().join(format!(
            "graft-r1-rebind-restart-{}",
            uuid::Uuid::new_v4()
        ));
        let brain_root = tmp.join("brain");
        let conv_dir = brain_root
            .join("conv-rebind-restart")
            .join(".system_generated")
            .join("logs");
        let ws_a_dir = tmp.join("repo-alpha");
        let ws_b_dir = tmp.join("repo-beta");
        std::fs::create_dir_all(&conv_dir).unwrap();
        std::fs::create_dir_all(&ws_a_dir).unwrap();
        std::fs::create_dir_all(&ws_b_dir).unwrap();

        let store = GraftStore::open_in_memory().unwrap();
        let ws_a = store
            .get_or_create_workspace(&ws_a_dir, Some("Alpha"))
            .unwrap();
        let t_a1 = store.create_topic(&ws_a.id, "Alpha Target", "", true).unwrap();
        let ws_b = store
            .get_or_create_workspace(&ws_b_dir, Some("Beta"))
            .unwrap();
        let t_b1 = store.create_topic(&ws_b.id, "Beta Initial", "", true).unwrap();

        let state = AppState::from_store(store);
        state.set_active_workspace_async(ws_b.id.clone()).await.unwrap();

        let transcript = conv_dir.join("transcript.jsonl");
        let turn1 = serde_json::json!({
            "step_index": 0,
            "role": "user",
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "cwd": ws_b.root_path,
            "content": "Initial work inside Beta workspace",
            "created_at": "2099-01-01T00:00:01Z"
        });
        std::fs::write(&transcript, format!("{turn1}\n")).unwrap();

        let watcher_cfg_1 = WatcherConfig {
            roots: vec![graft_watcher::WatchRoot::new(
                AgentSource::Antigravity,
                brain_root.clone(),
            )],
            fallback_scan_ms: 100,
            scan_on_start: true,
            fallback_workspace_path: Some(PathBuf::from(&ws_b.root_path)),
            ..WatcherConfig::default()
        };
        let watcher_1 = SessionWatcher::start_with_store(state.store_arc(), watcher_cfg_1).unwrap();
        let mut rx_1 = watcher_1.subscribe();
        state.install_watcher(watcher_1).ok().unwrap();

        let snap1 = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                match rx_1.recv().await {
                    Ok(WatcherEvent::SessionUpdated(s)) => break s,
                    Ok(_) => continue,
                    Err(e) => panic!("watcher_1 channel error: {e}"),
                }
            }
        })
        .await
        .expect("timed out waiting for watcher_1 initial snapshot");
        assert_eq!(snap1.workspace_id.as_deref(), Some(ws_b.id.as_str()));
        assert_eq!(snap1.topic_id.as_deref(), Some(t_b1.id.as_str()));
        assert_eq!(snap1.cwd.as_deref(), Some(ws_b.root_path.as_str()));

        // Force `BriefHeader` provenance in PersistedSessionMeta to test cross-workspace downgrade!
        state
            .with_store(|s| {
                let mut meta = load_session_meta(s, &snap1.session_id)
                    .map_err(|e| e.to_string())?
                    .expect("session meta exists");
                meta.cwd_provenance = Some(CwdProvenance::BriefHeader);
                save_session_meta(s, &snap1.session_id, &meta).map_err(|e| e.to_string())
            })
            .unwrap();

        // Cross-workspace rebind from `ws_b -> (ws_a, t_a1)`.
        let (rebound, _) = state
            .rebind_session_topic_async(
                snap1.log_path.clone(),
                ws_a.id.clone(),
                t_a1.id.clone(),
            )
            .await
            .unwrap();
        assert_eq!(rebound.workspace_id.as_deref(), Some(ws_a.id.as_str()));
        assert_eq!(rebound.topic_id.as_deref(), Some(t_a1.id.as_str()));
        assert_eq!(
            rebound.cwd.as_deref(),
            Some(ws_a.root_path.as_str()),
            "cross-workspace rebind must sync sessions.cwd to target workspace root_path"
        );

        let meta_after = state
            .with_store(|s| {
                load_session_meta(s, &rebound.id).map_err(|e| e.to_string())
            })
            .unwrap()
            .expect("meta persisted");
        assert_eq!(
            meta_after.cwd_provenance,
            Some(CwdProvenance::Mapped),
            "cross-workspace rebind must downgrade stale BriefHeader provenance to Mapped"
        );
        assert!(meta_after.topic_routed);
        assert!(meta_after.manual_workspace_pinned);

        // Simulate full app restart BEFORE Turn 2: stop Watcher #1 and launch a fresh Watcher #2!
        let old_watcher = { state.watcher.lock().unwrap().watcher.take() };
        if let Some(w) = old_watcher {
            w.shutdown().await;
        }

        let watcher_cfg_2 = WatcherConfig {
            roots: vec![graft_watcher::WatchRoot::new(
                AgentSource::Antigravity,
                brain_root.clone(),
            )],
            fallback_scan_ms: 100,
            scan_on_start: true,
            fallback_workspace_path: Some(PathBuf::from(&ws_b.root_path)),
            ..WatcherConfig::default()
        };
        let watcher_2 = SessionWatcher::start_with_store(state.store_arc(), watcher_cfg_2).unwrap();
        let mut rx_2 = watcher_2.subscribe();
        state.install_watcher(watcher_2).ok().unwrap();

        // Append Turn 2 (without a new explicit cwd) -> fresh Watcher #2 MUST keep `(ws_a, t_a1)`!
        let turn2 = serde_json::json!({
            "step_index": 1,
            "role": "user",
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "content": "Follow-up turn after restart",
            "created_at": "2099-01-01T00:00:10Z"
        });
        {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(&transcript)
                .unwrap();
            writeln!(f, "{turn2}").unwrap();
        }

        let snap2 = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                match rx_2.recv().await {
                    Ok(WatcherEvent::SessionUpdated(s)) if s.line_cursor > snap1.line_cursor => {
                        break s
                    }
                    Ok(_) => continue,
                    Err(e) => panic!("watcher_2 channel error: {e}"),
                }
            }
        })
        .await
        .expect("timed out waiting for post-restart SessionUpdated");
        assert_eq!(
            snap2.workspace_id.as_deref(),
            Some(ws_a.id.as_str()),
            "cross-workspace manual rebind must survive restart without reverting to ws_b"
        );
        assert_eq!(
            snap2.topic_id.as_deref(),
            Some(t_a1.id.as_str()),
            "rebound topic must survive restart"
        );
        assert_eq!(snap2.cwd.as_deref(), Some(ws_a.root_path.as_str()));

        state.shutdown_services().await;
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn r1_dashboard_mismatched_workspace_or_topic_returns_zero_shared_topic_count() {
        let store = GraftStore::open_in_memory().unwrap();
        let ws_1 = store
            .get_or_create_workspace("/tmp/graft-r1-mm-1", Some("Ws1"))
            .unwrap();
        let t_1 = store.create_topic(&ws_1.id, "Ws1 Topic", "", true).unwrap();

        let ws_2 = store
            .get_or_create_workspace("/tmp/graft-r1-mm-2", Some("Ws2"))
            .unwrap();
        let t_2 = store.create_topic(&ws_2.id, "Ws2 Topic", "", true).unwrap();

        // Two active sessions referencing mismatched `(ws_1, t_2)` (`t_2` belongs to `ws_2`!).
        for idx in 1..=2 {
            store
                .upsert_session(UpsertSessionInput {
                    workspace_id: Some(ws_1.id.clone()),
                    topic_id: Some(t_2.id.clone()),
                    tool: ToolKind::Antigravity,
                    external_session_id: Some(format!("mismatch-{idx}")),
                    log_path: format!("/tmp/r1-mm/mismatch-{idx}.jsonl"),
                    cwd: Some(ws_1.root_path.clone()),
                    input_tokens: 1_000,
                    output_tokens: 100,
                    cached_tokens: 0,
                    total_tokens: 1_100,
                    byte_offset: 10,
                    line_cursor: 1,
                    epoch: 0,
                    is_active: true,
                    last_event_at: Some(format!("2026-12-30T10:00:0{idx}.000000Z")),
                })
                .unwrap();
        }

        // Two valid active sessions sharing `(ws_1, t_1)`.
        for idx in 3..=4 {
            store
                .upsert_session(UpsertSessionInput {
                    workspace_id: Some(ws_1.id.clone()),
                    topic_id: Some(t_1.id.clone()),
                    tool: ToolKind::Codex,
                    external_session_id: Some(format!("valid-{idx}")),
                    log_path: format!("/tmp/r1-mm/valid-{idx}.jsonl"),
                    cwd: Some(ws_1.root_path.clone()),
                    input_tokens: 2_000,
                    output_tokens: 200,
                    cached_tokens: 0,
                    total_tokens: 2_200,
                    byte_offset: 20,
                    line_cursor: 2,
                    epoch: 0,
                    is_active: true,
                    last_event_at: Some(format!("2026-12-30T10:00:0{idx}.000000Z")),
                })
                .unwrap();
        }

        let state = AppState::from_store(store);
        let dash = state.build_dashboard_state_async().await.unwrap();
        assert_eq!(dash.active_session_views.len(), 4);

        for view in &dash.active_session_views {
            if view.session.log_path.contains("mismatch-") {
                assert_eq!(view.workspace_name.as_deref(), Some("Ws1"));
                assert_eq!(view.topic_title, None);
                assert!(!view.topic_archived);
                assert_eq!(
                    view.shared_topic_session_count, 0,
                    "unresolved/mismatched topic must report shared_topic_session_count == 0"
                );
            } else {
                assert_eq!(view.workspace_name.as_deref(), Some("Ws1"));
                assert_eq!(view.topic_title.as_deref(), Some("Ws1 Topic"));
                assert_eq!(view.shared_topic_session_count, 2);
            }
        }
    }

    #[tokio::test]
    async fn r2_stale_pre_route_and_pre_rebind_session_updated_rejected_without_hijack() {
        // Repro A: Concurrent `DistillCompleted` topic_route switches active topic to `t_a2`;
        // a stale pre-route `SessionUpdated(S1, ws_a, t_a1)` arriving afterwards MUST be rejected!
        let store = GraftStore::open_in_memory().unwrap();
        let ws_a = store
            .get_or_create_workspace("/tmp/graft-r2-stale-a", Some("StaleA"))
            .unwrap();
        let t_a1 = store.create_topic(&ws_a.id, "A1 Initial", "", true).unwrap();
        let t_a2 = store.create_topic(&ws_a.id, "A2 Routed", "", false).unwrap();

        let ws_b = store
            .get_or_create_workspace("/tmp/graft-r2-stale-b", Some("StaleB"))
            .unwrap();
        let t_b1 = store.create_topic(&ws_b.id, "B1 Target", "", true).unwrap();

        let log_s1 = "/tmp/r2-stale/s1.jsonl";
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws_a.id.clone()),
                topic_id: Some(t_a1.id.clone()),
                tool: ToolKind::Antigravity,
                external_session_id: Some("s1".to_string()),
                log_path: log_s1.to_string(),
                cwd: Some(ws_a.root_path.clone()),
                input_tokens: 1_000,
                output_tokens: 100,
                cached_tokens: 0,
                total_tokens: 1_100,
                byte_offset: 100,
                line_cursor: 2,
                epoch: 0,
                is_active: true,
                last_event_at: Some("2099-01-01T00:00:01Z".to_string()),
            })
            .unwrap();

        let state = AppState::from_store(store);
        state.set_active_workspace_async(ws_a.id.clone()).await.unwrap();

        // Register S1 as foreground live session on `(ws_a, t_a1)`.
        let mut snap_t1 = make_test_snapshot(
            "s1",
            Some(&ws_a.id),
            Some(&t_a1.id),
            AgentSource::Antigravity,
            log_s1,
            Some(&ws_a.root_path),
            "2099-01-01T00:00:01Z",
            true,
        );
        snap_t1.cursor_offset = 100;
        snap_t1.line_cursor = 2;
        assert!(state
            .sync_active_workspace_from_watcher_async(&snap_t1)
            .await
            .is_none());

        // Distiller routes S1 -> `t_a2` in SQLite and emits `DistillCompleted`.
        state
            .with_store(|s| {
                s.rebind_session_topic(log_s1, &ws_a.id, &t_a2.id)
                    .map_err(|e| e.to_string())?;
                Ok(())
            })
            .unwrap();
        let dc_ev = state
            .handle_distill_completed_auto_follow_async(&DistillCompletedEvent {
                workspace_id: ws_a.id.clone(),
                topic_id: t_a2.id.clone(),
                source: AgentSource::Antigravity,
                log_path: log_s1.to_string(),
                external_session_id: Some("s1".to_string()),
                stats: DistillApplyStats::default(),
            })
            .await;
        assert_eq!(dc_ev.reason, "auto_follow_session");
        assert_eq!(dc_ev.topic_id.as_deref(), Some(t_a2.id.as_str()));

        // Now a stale pre-route `SessionUpdated(S1, ws_a, t_a1, cursor=250)` arrives -> MUST NOT revert!
        let mut stale_pre_route = snap_t1.clone();
        stale_pre_route.cursor_offset = 250;
        stale_pre_route.line_cursor = 4;
        stale_pre_route.last_event_at = "2099-01-01T00:00:02Z".to_string();
        assert!(
            state
                .sync_active_workspace_from_watcher_async(&stale_pre_route)
                .await
                .is_none(),
            "stale pre-route SessionUpdated must not revert active_topic_id from t_a2 back to t_a1"
        );
        assert_eq!(
            state
                .with_store(|s| Ok(s.get_workspace(&ws_a.id).unwrap().active_topic_id))
                .unwrap()
                .as_deref(),
            Some(t_a2.id.as_str())
        );
        assert_eq!(
            state
                .auto_follow
                .read()
                .unwrap()
                .foreground_session
                .as_ref()
                .and_then(|fg| fg.topic_id.as_deref()),
            Some(t_a2.id.as_str())
        );

        // Repro B: Manual `rebind_session_topic` race + ABA pre-rebind replay.
        // Switch user to ws_b and rebind S1 -> `(ws_b, t_b1)`.
        state.set_active_workspace_async(ws_b.id.clone()).await.unwrap();
        let manual_ts = state
            .auto_follow
            .read()
            .unwrap()
            .last_manual_switch_at
            .unwrap();
        let same_sec = manual_ts.format("%Y-%m-%dT%H:%M:%SZ").to_string();

        // Advance DB row of S1 to `(cursor=200, line=5, ts=same_sec)` on `(ws_a, t_a2)` before rebind.
        state
            .with_store(|s| {
                let cur = s.get_session_by_log_path(log_s1).unwrap().unwrap();
                s.upsert_session(UpsertSessionInput {
                    workspace_id: cur.workspace_id,
                    topic_id: cur.topic_id,
                    tool: cur.tool,
                    external_session_id: cur.external_session_id,
                    log_path: cur.log_path,
                    cwd: cur.cwd,
                    input_tokens: cur.input_tokens,
                    output_tokens: cur.output_tokens,
                    cached_tokens: cur.cached_tokens,
                    total_tokens: cur.total_tokens,
                    byte_offset: 200,
                    line_cursor: 5,
                    epoch: cur.epoch,
                    is_active: true,
                    last_event_at: Some(same_sec.clone()),
                })
                .map_err(|e| e.to_string())?;
                Ok(())
            })
            .unwrap();

        state
            .rebind_session_topic_async(log_s1.to_string(), ws_b.id.clone(), t_b1.id.clone())
            .await
            .unwrap();

        // Queued pre-rebind whole-second snapshot pointing to obsolete `(ws_a, t_a2)` MUST be rejected!
        let mut stale_pre_rebind = make_test_snapshot(
            "s1",
            Some(&ws_a.id),
            Some(&t_a2.id),
            AgentSource::Antigravity,
            log_s1,
            Some(&ws_a.root_path),
            &same_sec,
            true,
        );
        stale_pre_rebind.cursor_offset = 200;
        stale_pre_rebind.line_cursor = 5;
        assert!(
            state
                .sync_active_workspace_from_watcher_async(&stale_pre_rebind)
                .await
                .is_none(),
            "queued pre-rebind snapshot must not hijack back to obsolete ws_a/t_a2"
        );
        assert_eq!(state.active_workspace_id().as_deref(), Some(ws_b.id.as_str()));
        assert_eq!(
            state.proxy_telemetry().config().active_workspace_path.as_deref(),
            Some(ws_b.root_path.as_str())
        );
        assert_eq!(
            state.current_watcher_fallback_workspace().as_deref(),
            Some(Path::new(&ws_b.root_path))
        );

        // ABA replay: rebind S1 back to `(ws_a, t_a2)` while active workspace stays `ws_b`;
        // replaying the old `(cursor=200, line=5, ts=same_sec)` snapshot MUST still be rejected
        // because `rebind_session_topic_async` advanced `observed_sessions` watermark!
        state
            .rebind_session_topic_async(log_s1.to_string(), ws_a.id.clone(), t_a2.id.clone())
            .await
            .unwrap();
        assert!(
            state
                .sync_active_workspace_from_watcher_async(&stale_pre_rebind)
                .await
                .is_none(),
            "ABA pre-rebind replay at already-seen cursor/timestamp must be rejected"
        );
        assert_eq!(state.active_workspace_id().as_deref(), Some(ws_b.id.as_str()));

        // Bootstrap path also rejects stale snapshots disagreeing with DB `sessions` row!
        {
            *state.active_workspace_id.write().unwrap() = None;
        }
        let stale_bootstrap = make_test_snapshot(
            "s1",
            Some(&ws_b.id),
            Some(&t_b1.id),
            AgentSource::Antigravity,
            log_s1,
            Some(&ws_b.root_path),
            &same_sec,
            false,
        );
        assert!(
            state
                .sync_active_workspace_from_watcher_async(&stale_bootstrap)
                .await
                .is_none(),
            "bootstrap path must reject stale snapshot disagreeing with DB sessions row"
        );
        assert!(state.active_workspace_id().is_none());
    }

    #[tokio::test]
    async fn r2_pin_mode_toggle_and_sawtooth_update_serialize_with_routing_lock() {
        let store = GraftStore::open_in_memory().unwrap();
        let ws_a = store
            .get_or_create_workspace("/tmp/graft-r2-lock-a", Some("LockA"))
            .unwrap();
        let t_a1 = store.create_topic(&ws_a.id, "LA1", "", true).unwrap();
        let ws_b = store
            .get_or_create_workspace("/tmp/graft-r2-lock-b", Some("LockB"))
            .unwrap();
        let t_b1 = store.create_topic(&ws_b.id, "LB1", "", true).unwrap();

        let state = Arc::new(AppState::from_store(store));

        // Part A: Race `sync_active_workspace_from_watcher_async` against enabling Pin Mode.
        // Regardless of which acquires `routing_lock` first, once Pin Mode returns `Ok`:
        // - `auto_follow_active_session == false`
        // - `foreground_session` MUST be `None` (no zombie foreground session!)
        // - any subsequent live event is rejected.
        for i in 0..16u64 {
            let mut enable_af = state.settings_for_ipc();
            enable_af.auto_follow_active_session = true;
            state.update_settings(enable_af).await.unwrap();
            state.set_active_workspace_async(ws_a.id.clone()).await.unwrap();

            let mut disable_af = state.settings_for_ipc();
            disable_af.auto_follow_active_session = false;

            let mut snap = make_test_snapshot(
                &format!("race-s-{i}"),
                Some(&ws_b.id),
                Some(&t_b1.id),
                AgentSource::Codex,
                &format!("/tmp/r2-race/s-{i}.jsonl"),
                Some(&ws_b.root_path),
                &format!("2099-01-01T00:01:{i:02}.000000Z"),
                true,
            );
            snap.cursor_offset = 100 + i;

            let s1 = Arc::clone(&state);
            let s2 = Arc::clone(&state);
            let (ev_opt, pin_res) = tokio::join!(
                async move { s1.sync_active_workspace_from_watcher_async(&snap).await },
                async move { s2.update_settings(disable_af).await }
            );
            pin_res.unwrap();
            assert!(!state.settings().auto_follow_active_session);
            assert!(
                state.auto_follow.read().unwrap().foreground_session.is_none(),
                "Pin Mode must never leave a zombie foreground_session (round {i}, ev={ev_opt:?})"
            );

            // Follow-up live event after Pin Mode MUST be rejected.
            let post_pin = make_test_snapshot(
                &format!("post-pin-{i}"),
                Some(&ws_a.id),
                Some(&t_a1.id),
                AgentSource::Antigravity,
                &format!("/tmp/r2-race/post-{i}.jsonl"),
                Some(&ws_a.root_path),
                &format!("2099-01-01T00:02:{i:02}.000000Z"),
                true,
            );
            assert!(state
                .sync_active_workspace_from_watcher_async(&post_pin)
                .await
                .is_none());
        }

        // Part B: Race `set_active_workspace_async` against `update_sawtooth_config_async`
        // (without explicit `active_workspace_path`) -> ZERO RMW clobber!
        for i in 0..16u64 {
            state.set_active_workspace_async(ws_a.id.clone()).await.unwrap();
            let mut next_sc = state.proxy_telemetry().config();
            next_sc.active_workspace_path = None;
            let expected_url = format!("https://relay-{i}.example.com/v1");
            next_sc.openai_upstream_base_url = expected_url.clone();

            let s1 = Arc::clone(&state);
            let s2 = Arc::clone(&state);
            let ws_b_id = ws_b.id.clone();
            let (ws_res, sc_res) = tokio::join!(
                async move { s1.set_active_workspace_async(ws_b_id).await },
                async move { s2.update_sawtooth_config_async(next_sc).await }
            );
            ws_res.unwrap();
            sc_res.unwrap();

            let live_cfg = state.proxy_telemetry().config();
            assert_eq!(
                live_cfg.active_workspace_path.as_deref(),
                Some(ws_b.root_path.as_str()),
                "workspace path must never be reverted by concurrent update_sawtooth_config (round {i})"
            );
            assert_eq!(
                live_cfg.openai_upstream_base_url, expected_url,
                "upstream URL must never be clobbered by concurrent set_active_workspace (round {i})"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn r2_pre_startup_pending_rebinds_deduplicates_symlink_and_canonical_aliases_without_reverting_db() {
        let tmp = std::env::temp_dir().join(format!(
            "graft-r2-pending-alias-{}",
            uuid::Uuid::new_v4()
        ));
        let real_brain = tmp.join("real-brain");
        let sym_brain = tmp.join("sym-brain");
        let conv_rel = Path::new("conv-alias")
            .join(".system_generated")
            .join("logs");
        let real_conv_dir = real_brain.join(&conv_rel);
        let ws1_dir = tmp.join("ws-one");
        let ws2_dir = tmp.join("ws-two");
        std::fs::create_dir_all(&real_conv_dir).unwrap();
        std::fs::create_dir_all(&ws1_dir).unwrap();
        std::fs::create_dir_all(&ws2_dir).unwrap();
        std::os::unix::fs::symlink(&real_brain, &sym_brain).unwrap();

        let real_transcript = real_conv_dir.join("transcript.jsonl");
        let sym_transcript = sym_brain.join(&conv_rel).join("transcript.jsonl");
        let turn1 = serde_json::json!({
            "step_index": 0,
            "role": "user",
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "content": "Alias pending rebind test",
            "created_at": "2099-01-01T00:00:01Z"
        });
        std::fs::write(&real_transcript, format!("{turn1}\n")).unwrap();
        let canon_transcript = std::fs::canonicalize(&real_transcript).unwrap();
        let canon_str = canon_transcript.to_string_lossy().to_string();
        let sym_str = sym_transcript.to_string_lossy().to_string();
        assert_ne!(canon_str, sym_str);

        let store = GraftStore::open_in_memory().unwrap();
        let ws1 = store.get_or_create_workspace(&ws1_dir, Some("WS1")).unwrap();
        let t1 = store.create_topic(&ws1.id, "T1", "", true).unwrap();
        let ws2 = store.get_or_create_workspace(&ws2_dir, Some("WS2")).unwrap();
        let t2 = store.create_topic(&ws2.id, "T2", "", true).unwrap();

        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws1.id.clone()),
                topic_id: Some(t1.id.clone()),
                tool: ToolKind::Antigravity,
                external_session_id: Some("conv-alias".to_string()),
                log_path: canon_str.clone(),
                cwd: Some(ws1.root_path.clone()),
                input_tokens: 1_000,
                output_tokens: 100,
                cached_tokens: 0,
                total_tokens: 1_100,
                byte_offset: std::fs::metadata(&real_transcript).unwrap().len() as i64,
                line_cursor: 1,
                epoch: 0,
                is_active: true,
                last_event_at: Some("2099-01-01T00:00:01Z".to_string()),
            })
            .unwrap();

        let state = AppState::from_store(store);
        // Watcher is NOT installed yet (`slot.watcher` is `None`).
        // 1. Rebind via symlink path to `(ws1, t1)`.
        state
            .rebind_session_topic_async(sym_str, ws1.id.clone(), t1.id.clone())
            .await
            .unwrap();
        // 2. Rebind via canonical path to `(ws2, t2)` -> MUST collapse symlink alias cleanly!
        state
            .rebind_session_topic_async(canon_str.clone(), ws2.id.clone(), t2.id.clone())
            .await
            .unwrap();

        {
            let slot = state.watcher.lock().unwrap();
            assert_eq!(
                slot.pending_rebinds.len(),
                1,
                "symlink and canonical aliases must collapse to a single pending rebind"
            );
            assert_eq!(slot.pending_rebinds[0].workspace_id, ws2.id);
            assert_eq!(slot.pending_rebinds[0].topic_id, t2.id);
        }

        // 3. Archive `t2` BEFORE `install_watcher`: if obsolete `(ws1, t1)` had remained queued,
        //    draining FIFO would permanently revert SQLite backwards to `(ws1, t1)`!
        state
            .with_store(|s| s.archive_topic(&t2.id).map_err(|e| e.to_string()))
            .unwrap();

        let watcher_cfg = WatcherConfig {
            roots: vec![graft_watcher::WatchRoot::new(
                AgentSource::Antigravity,
                real_brain.clone(),
            )],
            fallback_scan_ms: 100,
            scan_on_start: true,
            fallback_workspace_path: Some(PathBuf::from(&ws1.root_path)),
            ..WatcherConfig::default()
        };
        let watcher = SessionWatcher::start_with_store(state.store_arc(), watcher_cfg).unwrap();
        state.install_watcher(watcher).ok().unwrap();

        // Give SessionWatcher time to hydrate and drain `rebind_rx`, then shut down cleanly
        // (which flushes any remaining queued rebinds before exit).
        tokio::time::sleep(Duration::from_millis(250)).await;
        state.shutdown_services().await;

        let persisted = state
            .with_store(|s| {
                s.get_session_by_log_path(&canon_str)
                    .map_err(|e| e.to_string())
            })
            .unwrap()
            .expect("session row exists");
        assert_eq!(
            persisted.workspace_id.as_deref(),
            Some(ws2.id.as_str()),
            "obsolete pre-startup symlink rebind must never revert SQLite back to ws1"
        );
        assert_eq!(
            persisted.topic_id.as_deref(),
            Some(t2.id.as_str()),
            "obsolete pre-startup symlink rebind must never revert SQLite back to t1"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn office_active_first_ordering_rooms_cached_translations_and_zero_sqlite_writes() {
        use chrono::Duration as ChronoDuration;
        use std::io::Write;
        use std::time::SystemTime;

        let tmp = std::env::temp_dir().join(format!(
            "graft-office-state-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&tmp).unwrap();

        let now = Utc::now();
        let fmt_ts = |dt: DateTime<Utc>| dt.to_rfc3339_opts(chrono::SecondsFormat::Micros, true);
        let write_file = |path: &Path, body: &str, mtime: DateTime<Utc>| {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            let mut f = std::fs::File::create(path).unwrap();
            f.write_all(body.as_bytes()).unwrap();
            f.flush().unwrap();
            f.set_modified(SystemTime::from(mtime)).unwrap();
        };

        let store = GraftStore::open_in_memory().unwrap();
        let ws_1 = store
            .get_or_create_workspace("/tmp/graft-office-ws-1", Some("Graft Core"))
            .unwrap();
        let t_shared = store
            .create_topic(&ws_1.id, "Floating Office", "", true)
            .unwrap();
        let t_solo_topic = store
            .create_topic(&ws_1.id, "Parser Cleanup", "", false)
            .unwrap();
        let t_idle_topic = store
            .create_topic(&ws_1.id, "Legacy Archive", "", false)
            .unwrap();

        // Populate canonical nodes on `t_shared` (with cached zh-CN translations!) and `t_solo_topic`.
        let goal_node = store
            .create_node(CreateNodeInput {
                status: NodeStatus::Accepted,
                human_locked: true,
                verdict_by: Some(VerdictBy::Human),
                ..CreateNodeInput::new(
                    &ws_1.id,
                    &t_shared.id,
                    NodeKind::Goal,
                    "Build read-only Floating AI Office",
                )
            })
            .unwrap();
        let _older_proposal = store
            .create_node(CreateNodeInput {
                status: NodeStatus::Accepted,
                ..CreateNodeInput::new(
                    &ws_1.id,
                    &t_shared.id,
                    NodeKind::Proposal,
                    "Initial pill bounds draft",
                )
            })
            .unwrap();
        let latest_proposal = store
            .create_node(CreateNodeInput {
                status: NodeStatus::Proposed,
                ..CreateNodeInput::new(
                    &ws_1.id,
                    &t_shared.id,
                    NodeKind::Proposal,
                    "Stream subagent telemetry without SQLite writes",
                )
            })
            .unwrap();
        let _rejected_proposal = store
            .create_node(CreateNodeInput {
                status: NodeStatus::Rejected,
                ..CreateNodeInput::new(
                    &ws_1.id,
                    &t_shared.id,
                    NodeKind::Proposal,
                    "Persist subagents into SQLite nodes (REJECTED)",
                )
            })
            .unwrap();
        // Ensure `latest_proposal` has strictly newer `updated_at` than `_older_proposal`.
        let latest_proposal = store
            .update_node(
                &latest_proposal.id,
                UpdateNodeInput {
                    detail: Some("verified read-only telemetry".to_string()),
                    actor: Some(VerdictBy::Human),
                    ..UpdateNodeInput::default()
                },
            )
            .unwrap();

        // Insert hash-fresh zh-CN translations in SQLite cache (ZERO LLM calls!).
        store
            .upsert_node_translation(UpsertNodeTranslationInput {
                node_id: goal_node.id.clone(),
                lang: "zh-CN".to_string(),
                source_hash: goal_node.translation_source_hash(),
                title: "打造只读悬浮 AI 办公室".to_string(),
                detail: String::new(),
                verdict_reason: None,
            })
            .unwrap();
        store
            .upsert_node_translation(UpsertNodeTranslationInput {
                node_id: latest_proposal.id.clone(),
                lang: "zh-CN".to_string(),
                source_hash: latest_proposal.translation_source_hash(),
                title: "以零写库方式流式展示子 Agent 遥测".to_string(),
                detail: "已验证只读遥测".to_string(),
                verdict_reason: None,
            })
            .unwrap();

        // Also create an untranslated Goal on `t_solo_topic` to confirm canonical title fallback.
        store
            .create_node(CreateNodeInput {
                status: NodeStatus::Proposed,
                ..CreateNodeInput::new(
                    &ws_1.id,
                    &t_solo_topic.id,
                    NodeKind::Goal,
                    "Keep parser fast",
                )
            })
            .unwrap();

        // Create real Antigravity swarm + worker focus on disk for Session 1 (`last_event_at` = 8 hours ago,
        // BUT promoted to `Running` because it has an active `Working` swarm worker!).
        let ag_brain = tmp.join("brain");
        let ag_parent_log = ag_brain
            .join("coord-live")
            .join(".system_generated")
            .join("logs")
            .join("transcript.jsonl");
        write_file(&ag_parent_log, "{\"step_index\":0}\n", now - ChronoDuration::hours(8));
        write_file(
            &ag_brain
                .join("coord-live")
                .join(".system_generated")
                .join("swarm")
                .join("members.json"),
            &serde_json::json!({
                "members": {
                    "office-backend-dev": {
                        "conversation_id": "w-backend",
                        "role": "worker",
                        "phase": "WORKING",
                        "killed": false
                    },
                    "pill-office-dev": {
                        "conversation_id": "w-pill",
                        "role": "worker",
                        "phase": "WAITING",
                        "killed": false
                    }
                }
            })
            .to_string(),
            now - ChronoDuration::seconds(15),
        );
        write_file(
            &ag_brain
                .join("w-backend")
                .join(".system_generated")
                .join("logs")
                .join("transcript.jsonl"),
            "{\"tool_calls\":[{\"name\":\"update_focus\",\"args\":{\"focus\":\"\\\"Verifying office rooms\\\"\"}}]}\n",
            now - ChronoDuration::seconds(5),
        );

        // Create real Codex sibling subagent on disk for Session 2 (shared on `t_shared`, `Recent` 20m ago).
        let codex_dir = tmp.join("codex").join("2026").join("12").join("30");
        let codex_parent = codex_dir.join("rollout-2026-12-30T10-00-00-p.jsonl");
        write_file(
            &codex_parent,
            "{\"type\":\"session_meta\",\"payload\":{\"id\":\"codex-p1\"}}\n",
            now - ChronoDuration::minutes(20),
        );
        write_file(
            &codex_dir.join("rollout-2026-12-30T10-05-00-sub.jsonl"),
            "{\"type\":\"session_meta\",\"payload\":{\"id\":\"codex-c1\",\"forked_from_id\":\"codex-p1\",\"agent_nickname\":\"cdx-helper\",\"agent_role\":\"Audit types\"}}\n",
            now - ChronoDuration::minutes(18),
        );

        // Create real Claude Code subagent on disk for Session 4 (`t_solo_topic`, `Running` 1m ago).
        let claude_proj = tmp.join("claude-proj");
        let claude_parent = claude_proj.join("cld-parent-1.jsonl");
        write_file(&claude_parent, "{}\n", now - ChronoDuration::minutes(1));
        write_file(
            &claude_proj
                .join("cld-parent-1")
                .join("subagents")
                .join("agent-a999.jsonl"),
            "{\"agentId\":\"a999\",\"slug\":\"swift-owl\",\"type\":\"user\",\"message\":{\"role\":\"user\",\"content\":\"Verify wheel scroll\"}}\n\
             {\"agentId\":\"a999\",\"type\":\"assistant\",\"message\":{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"name\":\"Read\",\"input\":{}}]}}\n",
            now - ChronoDuration::seconds(30),
        );

        // Upsert sessions into SQLite:
        // S1: Antigravity on (ws_1, t_shared), last_event_at = 8h ago -> elevated to Running via Working worker!
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws_1.id.clone()),
                topic_id: Some(t_shared.id.clone()),
                tool: ToolKind::Antigravity,
                external_session_id: Some("coord-live".to_string()),
                log_path: ag_parent_log.to_string_lossy().to_string(),
                cwd: Some(ws_1.root_path.clone()),
                input_tokens: 10_000,
                output_tokens: 500,
                cached_tokens: 0,
                total_tokens: 10_500,
                byte_offset: 100,
                line_cursor: 1,
                epoch: 0,
                is_active: true,
                last_event_at: Some(fmt_ts(now - ChronoDuration::hours(8))),
            })
            .unwrap();

        // S2: Codex on (ws_1, t_shared), last_event_at = 20m ago -> Recent (with Waiting subagent).
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws_1.id.clone()),
                topic_id: Some(t_shared.id.clone()),
                tool: ToolKind::Codex,
                external_session_id: Some("codex-p1".to_string()),
                log_path: codex_parent.to_string_lossy().to_string(),
                cwd: Some(ws_1.root_path.clone()),
                input_tokens: 12_000,
                output_tokens: 400,
                cached_tokens: 0,
                total_tokens: 12_400,
                byte_offset: 100,
                line_cursor: 1,
                epoch: 0,
                is_active: true,
                last_event_at: Some(fmt_ts(now - ChronoDuration::minutes(20))),
            })
            .unwrap();

        // S3: Idle Antigravity on SAME (ws_1, t_shared), last_event_at = 8h ago (>6h window -> Idle)!
        //     Must report `shared_topic_session_count == 3` AND `live_shared_topic_session_count == 0`!
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws_1.id.clone()),
                topic_id: Some(t_shared.id.clone()),
                tool: ToolKind::Antigravity,
                external_session_id: Some("ag-idle-shared".to_string()),
                log_path: tmp.join("idle-shared.jsonl").to_string_lossy().to_string(),
                cwd: Some(ws_1.root_path.clone()),
                input_tokens: 8_000,
                output_tokens: 200,
                cached_tokens: 0,
                total_tokens: 8_200,
                byte_offset: 50,
                line_cursor: 1,
                epoch: 0,
                is_active: true,
                last_event_at: Some(fmt_ts(now - ChronoDuration::hours(8))),
            })
            .unwrap();

        // S4: Running Claude Code on (ws_1, t_solo_topic), last_event_at = 1m ago -> Running!
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws_1.id.clone()),
                topic_id: Some(t_solo_topic.id.clone()),
                tool: ToolKind::Claude,
                external_session_id: Some("cld-parent-1".to_string()),
                log_path: claude_parent.to_string_lossy().to_string(),
                cwd: Some(ws_1.root_path.clone()),
                input_tokens: 5_000,
                output_tokens: 300,
                cached_tokens: 0,
                total_tokens: 5_300,
                byte_offset: 50,
                line_cursor: 1,
                epoch: 0,
                is_active: true,
                last_event_at: Some(fmt_ts(now - ChronoDuration::minutes(1))),
            })
            .unwrap();

        // S5: Idle session on (ws_1, t_idle_topic), last_event_at = 7h ago (NEWER than S1's 8h,
        //     but S1 MUST rank ahead because S1 is promoted to Running by its Working subagent!).
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws_1.id.clone()),
                topic_id: Some(t_idle_topic.id.clone()),
                tool: ToolKind::Codex,
                external_session_id: Some("cdx-idle".to_string()),
                log_path: tmp.join("idle-topic.jsonl").to_string_lossy().to_string(),
                cwd: Some(ws_1.root_path.clone()),
                input_tokens: 4_000,
                output_tokens: 100,
                cached_tokens: 0,
                total_tokens: 4_100,
                byte_offset: 20,
                line_cursor: 1,
                epoch: 0,
                is_active: true,
                last_event_at: Some(fmt_ts(now - ChronoDuration::hours(7))),
            })
            .unwrap();

        // S6: Unresolved solo session (workspace_id = None, topic_id = None), Recent 10m ago.
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: None,
                topic_id: None,
                tool: ToolKind::Antigravity,
                external_session_id: Some("ag-solo".to_string()),
                log_path: tmp.join("solo.jsonl").to_string_lossy().to_string(),
                cwd: Some("/tmp/scratch-lab".to_string()),
                input_tokens: 2_000,
                output_tokens: 50,
                cached_tokens: 0,
                total_tokens: 2_050,
                byte_offset: 10,
                line_cursor: 1,
                epoch: 0,
                is_active: true,
                last_event_at: Some(fmt_ts(now - ChronoDuration::minutes(10))),
            })
            .unwrap();

        // Snapshot SQLite state & compiled brief BEFORE dashboard discovery.
        let nodes_before = store.list_nodes(&t_shared.id).unwrap();
        let edges_before = store.list_edges(&t_shared.id).unwrap();
        let sessions_before = store.list_sessions(None, false, 100).unwrap();
        let topic_before = store.get_topic(&t_shared.id).unwrap();
        let brief_before = store
            .compile_brief(&ws_1.id, &t_shared.id, None, 4_000)
            .unwrap();

        let state = AppState::from_store(store);
        // Set display language to zh-CN so cached translations are applied with zero LLM calls.
        let mut settings = state.settings();
        settings.display_language = Some("zh-CN".to_string());
        state.update_settings(settings).await.unwrap();

        // Run dashboard hydration twice (exercising both cold scan & TTL cache).
        let dash = state.build_dashboard_state_async().await.unwrap();
        let dash_cached = state.build_dashboard_state_async().await.unwrap();
        assert_eq!(dash.office_rooms.len(), dash_cached.office_rooms.len());

        // 1. Verify active-first ordering in `active_session_views`:
        //    Running (S4 1m, S1 8h-via-subagent) > Recent (S6 10m, S2 20m) > Idle (S5 7h, S3 8h).
        let ordered_ext: Vec<Option<&str>> = dash
            .active_session_views
            .iter()
            .map(|v| v.session.external_session_id.as_deref())
            .collect();
        assert_eq!(
            ordered_ext,
            vec![
                Some("cld-parent-1"),
                Some("coord-live"),
                Some("ag-solo"),
                Some("codex-p1"),
                Some("cdx-idle"),
                Some("ag-idle-shared"),
            ]
        );

        let s4 = &dash.active_session_views[0];
        let s1 = &dash.active_session_views[1];
        let s6 = &dash.active_session_views[2];
        let s2 = &dash.active_session_views[3];
        let s5 = &dash.active_session_views[4];
        let s3 = &dash.active_session_views[5];

        assert_eq!(s4.liveness, SessionLiveness::Running);
        assert_eq!(s1.liveness, SessionLiveness::Running);
        assert_eq!(s6.liveness, SessionLiveness::Recent);
        assert_eq!(s2.liveness, SessionLiveness::Recent);
        assert_eq!(s5.liveness, SessionLiveness::Idle);
        assert_eq!(s3.liveness, SessionLiveness::Idle);

        // Verify `live_shared_topic_session_count` vs backward-compatible `shared_topic_session_count`.
        assert_eq!(s1.shared_topic_session_count, 3);
        assert_eq!(s1.live_shared_topic_session_count, 2); // S1 (Running) + S2 (Recent)
        assert_eq!(s2.shared_topic_session_count, 3);
        assert_eq!(s2.live_shared_topic_session_count, 2);
        assert_eq!(s3.shared_topic_session_count, 3);
        assert_eq!(s3.live_shared_topic_session_count, 0); // S3 is Idle!
        assert_eq!(s6.shared_topic_session_count, 0);
        assert_eq!(s6.live_shared_topic_session_count, 0);

        // 2. Verify `office_rooms` grouping, sorting, cached translations, and AI counts!
        //    Rooms:
        //    - Room 0: `t_shared` (Running + is_focused == true!) -> beats `t_solo_topic` (Running + unfocused)!
        //    - Room 1: `t_solo_topic` (Running + unfocused)
        //    - Room 2: `solo::{S6.id}` (Recent)
        //    - Room 3: `t_idle_topic` (Idle)
        assert_eq!(dash.office_rooms.len(), 4);

        let room_shared = &dash.office_rooms[0];
        assert_eq!(room_shared.room_key, format!("{}::{}", ws_1.id, t_shared.id));
        assert_eq!(room_shared.liveness, SessionLiveness::Running);
        assert!(room_shared.is_focused);
        assert_eq!(
            room_shared.goal_summary.as_deref(),
            Some("打造只读悬浮 AI 办公室")
        );
        assert_eq!(
            room_shared.active_work_summary.as_deref(),
            Some("以零写库方式流式展示子 Agent 遥测")
        );
        // 3 sessions in room (S1 Running, S2 Recent, S3 Idle) -> 2 non-idle main AIs!
        assert_eq!(room_shared.sessions.len(), 3);
        assert_eq!(room_shared.main_ai_count, 2);
        // 3 subagents: AGY Working (`office-backend-dev`), AGY Waiting (`pill-office-dev`), Codex Waiting (`cdx-helper`).
        assert_eq!(room_shared.subagents.len(), 3);
        assert_eq!(room_shared.subagents[0].status, SubagentStatus::Working);
        assert_eq!(room_shared.active_subagent_count, 3);
        assert_eq!(room_shared.total_ai_count, 5); // 2 live main AIs + 3 active subagents!

        let room_claude = &dash.office_rooms[1];
        assert_eq!(
            room_claude.room_key,
            format!("{}::{}", ws_1.id, t_solo_topic.id)
        );
        assert_eq!(room_claude.liveness, SessionLiveness::Running);
        assert!(!room_claude.is_focused);
        assert_eq!(room_claude.goal_summary.as_deref(), Some("Keep parser fast"));
        assert_eq!(room_claude.active_work_summary, None);
        assert_eq!(room_claude.main_ai_count, 1);
        assert_eq!(room_claude.active_subagent_count, 1);
        assert_eq!(room_claude.total_ai_count, 2);

        let room_solo = &dash.office_rooms[2];
        assert!(room_solo.room_key.starts_with("solo::"));
        assert_eq!(room_solo.workspace_id, None);
        assert_eq!(room_solo.workspace_name, "scratch-lab");
        assert_eq!(room_solo.topic_id, None);
        assert_eq!(room_solo.liveness, SessionLiveness::Recent);
        assert!(!room_solo.is_focused);
        assert_eq!(room_solo.main_ai_count, 1);
        assert_eq!(room_solo.active_subagent_count, 0);
        assert_eq!(room_solo.total_ai_count, 1);

        let room_idle = &dash.office_rooms[3];
        assert_eq!(room_idle.liveness, SessionLiveness::Idle);
        assert_eq!(room_idle.main_ai_count, 1); // Idle room reports sessions.len()
        assert_eq!(room_idle.active_subagent_count, 0);
        assert_eq!(room_idle.total_ai_count, 1);

        // 3. STRICT ZERO-WRITE INVARIANT: verify SQLite `nodes`, `edges`, `sessions`,
        //    `topic.revision`, and `compile_brief` are 100% untouched by subagent discovery!
        let (nodes_after, edges_after, sessions_after, topic_after, brief_after) = state
            .with_store(|s| {
                Ok((
                    s.list_nodes(&t_shared.id).map_err(|e| e.to_string())?,
                    s.list_edges(&t_shared.id).map_err(|e| e.to_string())?,
                    s.list_sessions(None, false, 100)
                        .map_err(|e| e.to_string())?,
                    s.get_topic(&t_shared.id).map_err(|e| e.to_string())?,
                    s.compile_brief(&ws_1.id, &t_shared.id, None, 4_000)
                        .map_err(|e| e.to_string())?,
                ))
            })
            .unwrap();

        assert_eq!(nodes_after, nodes_before, "subagent discovery must NEVER modify SQLite nodes");
        assert_eq!(edges_after, edges_before, "subagent discovery must NEVER modify SQLite edges");
        assert_eq!(
            sessions_after, sessions_before,
            "subagent discovery must NEVER modify SQLite sessions"
        );
        assert_eq!(
            topic_after.revision, topic_before.revision,
            "subagent discovery must NEVER bump topic revision"
        );
        assert_eq!(
            brief_after.rendered_markdown, brief_before.rendered_markdown,
            "compiled brief must remain 100% isolated from subagent chatter"
        );
        assert_eq!(brief_after.included_node_ids, brief_before.included_node_ids);
        assert!(!brief_after.rendered_markdown.contains("office-backend-dev"));
        assert!(!brief_after.rendered_markdown.contains("swift-owl"));
        assert!(!brief_after.rendered_markdown.contains("cdx-helper"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn invalid_timestamp_sessions_never_outrank_valid_sessions_before_50_cap() {
        let store = GraftStore::open_in_memory().unwrap();
        let ws = store
            .get_or_create_workspace("/tmp/graft-invalid-ts-ws", Some("TsWs"))
            .unwrap();
        let topic = store.create_topic(&ws.id, "TsTopic", "", true).unwrap();

        // Corrupt / empty timestamp session.
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws.id.clone()),
                topic_id: Some(topic.id.clone()),
                tool: ToolKind::Antigravity,
                external_session_id: Some("corrupt-ts".to_string()),
                log_path: "/tmp/ts-order/corrupt.jsonl".to_string(),
                cwd: Some(ws.root_path.clone()),
                input_tokens: 1_000,
                output_tokens: 100,
                cached_tokens: 0,
                total_tokens: 1_100,
                byte_offset: 10,
                line_cursor: 1,
                epoch: 0,
                is_active: true,
                last_event_at: Some("not-a-valid-timestamp".to_string()),
            })
            .unwrap();

        // Valid session.
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws.id.clone()),
                topic_id: Some(topic.id.clone()),
                tool: ToolKind::Codex,
                external_session_id: Some("valid-ts".to_string()),
                log_path: "/tmp/ts-order/valid.jsonl".to_string(),
                cwd: Some(ws.root_path.clone()),
                input_tokens: 1_000,
                output_tokens: 100,
                cached_tokens: 0,
                total_tokens: 1_100,
                byte_offset: 10,
                line_cursor: 1,
                epoch: 0,
                is_active: true,
                last_event_at: Some("2026-12-30T10:00:00.000000Z".to_string()),
            })
            .unwrap();

        let state = AppState::from_store(store);
        let dash = state.build_dashboard_state_async().await.unwrap();
        assert_eq!(dash.active_session_views.len(), 2);
        assert_eq!(
            dash.active_session_views[0]
                .session
                .external_session_id
                .as_deref(),
            Some("valid-ts"),
            "valid timestamp session MUST rank ahead of corrupt timestamp session"
        );
        assert_eq!(
            dash.active_session_views[1]
                .session
                .external_session_id
                .as_deref(),
            Some("corrupt-ts")
        );
    }

    #[tokio::test]
    async fn dashboard_state_6h_recent_window_and_completed_subagents_preserve_invariants() {
        use chrono::Duration as ChronoDuration;
        use std::io::Write;
        use std::time::SystemTime;

        let tmp = std::env::temp_dir().join(format!(
            "graft-state-6h-completed-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&tmp).unwrap();

        let write_file = |path: &Path, content: &str, mtime: DateTime<Utc>| {
            if let Some(p) = path.parent() {
                std::fs::create_dir_all(p).unwrap();
            }
            let mut f = std::fs::File::create(path).unwrap();
            f.write_all(content.as_bytes()).unwrap();
            f.flush().unwrap();
            f.set_modified(SystemTime::from(mtime)).unwrap();
        };

        let now = Utc::now();
        let fmt_ts = |dt: DateTime<Utc>| dt.to_rfc3339_opts(chrono::SecondsFormat::Micros, true);

        let store = GraftStore::open_in_memory().unwrap();
        let ws = store
            .get_or_create_workspace("/tmp/graft-team-pet-ws", Some("TeamPetWs"))
            .unwrap();
        let t_team = store.create_topic(&ws.id, "Collaborative Team", "", true).unwrap();
        let t_idle = store.create_topic(&ws.id, "Finished Earlier", "", false).unwrap();

        let brain = tmp.join("brain");

        // Running coordinator (3m ago) with 1 Working worker + 1 recently killed (8m ago -> Completed)
        // + 1 old killed (45m ago -> excluded) + 1 killed monitor (1m ago -> excluded).
        let run_log = brain
            .join("coord-team")
            .join(".system_generated")
            .join("logs")
            .join("transcript.jsonl");
        write_file(&run_log, "{}\n", now - ChronoDuration::minutes(3));
        write_file(
            &brain
                .join("coord-team")
                .join(".system_generated")
                .join("swarm")
                .join("members.json"),
            &serde_json::json!({
                "members": {
                    "coordinator": { "conversation_id": "coord-team", "role": "coordinator", "phase": "RUNNING", "killed": false },
                    "active-dev": { "conversation_id": "w-active", "role": "worker", "phase": "WORKING", "killed": false },
                    "recent-auditor": { "conversation_id": "w-done-recent", "role": "worker", "phase": "KILLED", "killed": true },
                    "old-auditor": { "conversation_id": "w-done-old", "role": "worker", "phase": "KILLED", "killed": true },
                    "monitor": { "conversation_id": "w-mon", "role": "worker", "phase": "KILLED", "killed": true }
                }
            })
            .to_string(),
            now - ChronoDuration::minutes(1),
        );
        write_file(
            &brain
                .join("w-active")
                .join(".system_generated")
                .join("logs")
                .join("transcript.jsonl"),
            "{\"tool_calls\":[{\"name\":\"update_focus\",\"args\":{\"focus\":\"\\\"Implementing team pet\\\"\"}}]}\n",
            now - ChronoDuration::seconds(20),
        );
        write_file(
            &brain
                .join("w-done-recent")
                .join(".system_generated")
                .join("logs")
                .join("transcript.jsonl"),
            "{\"tool_calls\":[{\"name\":\"update_focus\",\"args\":{\"focus\":\"\\\"Completed cold-start audit\\\"\"}}]}\n",
            now - ChronoDuration::minutes(8),
        );
        write_file(
            &brain
                .join("w-done-old")
                .join(".system_generated")
                .join("logs")
                .join("transcript.jsonl"),
            "{\"step_index\":1}\n",
            now - ChronoDuration::minutes(45),
        );
        write_file(
            &brain
                .join("w-mon")
                .join(".system_generated")
                .join("logs")
                .join("transcript.jsonl"),
            "{\"step_index\":1}\n",
            now - ChronoDuration::minutes(1),
        );

        // Idle coordinator (7h ago) with a recently killed worker (5m ago -> Completed).
        // Completed subagent MUST appear in `subagents` WITHOUT promoting Idle -> Recent/Running!
        let idle_log = brain
            .join("coord-idle")
            .join(".system_generated")
            .join("logs")
            .join("transcript.jsonl");
        write_file(&idle_log, "{}\n", now - ChronoDuration::hours(7));
        write_file(
            &brain
                .join("coord-idle")
                .join(".system_generated")
                .join("swarm")
                .join("members.json"),
            &serde_json::json!({
                "members": {
                    "post-run-cleanup": { "conversation_id": "w-idle-done", "role": "worker", "phase": "KILLED", "killed": true }
                }
            })
            .to_string(),
            now - ChronoDuration::minutes(5),
        );
        write_file(
            &brain
                .join("w-idle-done")
                .join(".system_generated")
                .join("logs")
                .join("transcript.jsonl"),
            "{\"tool_calls\":[{\"name\":\"update_focus\",\"args\":{\"focus\":\"\\\"Cleaned up artifacts\\\"\"}}]}\n",
            now - ChronoDuration::minutes(5),
        );

        // Team sessions on `t_team`: 3m (Running), 90m (Recent), 3h (Recent).
        for (ext_id, tool, log_path, age) in [
            ("ag-3m", ToolKind::Antigravity, run_log.clone(), ChronoDuration::minutes(3)),
            ("cdx-90m", ToolKind::Codex, tmp.join("cdx-90m.jsonl"), ChronoDuration::minutes(90)),
            ("cld-3h", ToolKind::Claude, tmp.join("cld-3h.jsonl"), ChronoDuration::hours(3)),
        ] {
            store
                .upsert_session(UpsertSessionInput {
                    workspace_id: Some(ws.id.clone()),
                    topic_id: Some(t_team.id.clone()),
                    tool,
                    external_session_id: Some(ext_id.to_string()),
                    log_path: log_path.to_string_lossy().to_string(),
                    cwd: Some(ws.root_path.clone()),
                    input_tokens: 4_000,
                    output_tokens: 200,
                    cached_tokens: 0,
                    total_tokens: 4_200,
                    byte_offset: 10,
                    line_cursor: 1,
                    epoch: 0,
                    is_active: true,
                    last_event_at: Some(fmt_ts(now - age)),
                })
                .unwrap();
        }
        // Idle session on `t_idle`: 7h ago (>6h window -> Idle, even with Completed subagent!).
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws.id.clone()),
                topic_id: Some(t_idle.id.clone()),
                tool: ToolKind::Antigravity,
                external_session_id: Some("ag-7h-idle".to_string()),
                log_path: idle_log.to_string_lossy().to_string(),
                cwd: Some(ws.root_path.clone()),
                input_tokens: 3_000,
                output_tokens: 100,
                cached_tokens: 0,
                total_tokens: 3_100,
                byte_offset: 10,
                line_cursor: 1,
                epoch: 0,
                is_active: true,
                last_event_at: Some(fmt_ts(now - ChronoDuration::hours(7))),
            })
            .unwrap();

        let sessions_before = store.list_sessions(None, false, 100).unwrap();
        let brief_before = store.compile_brief(&ws.id, &t_team.id, None, 4_000).unwrap();

        let state = AppState::from_store(store);
        let dash = state.build_dashboard_state_async().await.unwrap();

        // 1. Check 6-hour Recent window across all 4 sessions.
        let find_view = |ext: &str| {
            dash.active_session_views
                .iter()
                .find(|v| v.session.external_session_id.as_deref() == Some(ext))
                .unwrap()
        };
        let v_3m = find_view("ag-3m");
        let v_90m = find_view("cdx-90m");
        let v_3h = find_view("cld-3h");
        let v_7h = find_view("ag-7h-idle");

        assert_eq!(v_3m.liveness, SessionLiveness::Running);
        assert_eq!(v_90m.liveness, SessionLiveness::Recent);
        assert_eq!(v_3h.liveness, SessionLiveness::Recent);
        assert_eq!(v_7h.liveness, SessionLiveness::Idle);

        // All 3 same-evening teammates on `t_team` (3m, 90m, 3h) count as live!
        assert_eq!(v_3m.live_shared_topic_session_count, 3);
        assert_eq!(v_90m.live_shared_topic_session_count, 3);
        assert_eq!(v_3h.live_shared_topic_session_count, 3);
        // Idle 7h session stays Idle -> live_shared_topic_session_count == 0!
        assert_eq!(v_7h.live_shared_topic_session_count, 0);

        // 2. Check rooms: team room has 3 live main AIs + 1 Working + 1 Completed subagent;
        //    only Working counts toward active_subagent_count & total_ai_count!
        assert_eq!(dash.office_rooms.len(), 2);
        let team_room = &dash.office_rooms[0];
        assert_eq!(team_room.topic_id.as_deref(), Some(t_team.id.as_str()));
        assert_eq!(team_room.liveness, SessionLiveness::Running);
        assert_eq!(team_room.main_ai_count, 3);
        assert_eq!(team_room.subagents.len(), 2);
        assert_eq!(team_room.subagents[0].name, "active-dev");
        assert_eq!(team_room.subagents[0].status, SubagentStatus::Working);
        assert_eq!(team_room.subagents[1].name, "recent-auditor");
        assert_eq!(team_room.subagents[1].status, SubagentStatus::Completed);
        assert_eq!(
            team_room.subagents[1].current_focus.as_deref(),
            Some("Completed cold-start audit")
        );
        assert_eq!(team_room.active_subagent_count, 1);
        assert_eq!(team_room.total_ai_count, 4); // 3 main + 1 active (Completed NOT counted!)

        // 3. Idle room has 1 recently Completed subagent, yet MUST remain Idle with 0 active subagents!
        let idle_room = &dash.office_rooms[1];
        assert_eq!(idle_room.topic_id.as_deref(), Some(t_idle.id.as_str()));
        assert_eq!(idle_room.liveness, SessionLiveness::Idle);
        assert_eq!(idle_room.main_ai_count, 1);
        assert_eq!(idle_room.subagents.len(), 1);
        assert_eq!(idle_room.subagents[0].name, "post-run-cleanup");
        assert_eq!(idle_room.subagents[0].status, SubagentStatus::Completed);
        assert_eq!(idle_room.active_subagent_count, 0);
        assert_eq!(idle_room.total_ai_count, 1);

        // 4. Strictly zero SQLite writes & untouched compile_brief.
        let (sessions_after, brief_after) = state
            .with_store(|s| {
                Ok((
                    s.list_sessions(None, false, 100)
                        .map_err(|e| e.to_string())?,
                    s.compile_brief(&ws.id, &t_team.id, None, 4_000)
                        .map_err(|e| e.to_string())?,
                ))
            })
            .unwrap();
        assert_eq!(sessions_after, sessions_before);
        assert_eq!(brief_after.rendered_markdown, brief_before.rendered_markdown);
        assert!(!brief_after.rendered_markdown.contains("recent-auditor"));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
