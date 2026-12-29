//! Thread-safe live proxy telemetry, dynamic runtime configuration, manual fold
//! trigger, and optional broadcast event channel for Tauri UI updates.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};

use chrono::{SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use crate::{DEFAULT_BIND_ADDR, DEFAULT_FOLD_TRIGGER_TOKENS};

/// Default OpenAI upstream API base URL.
pub const DEFAULT_OPENAI_UPSTREAM_BASE_URL: &str = "https://api.openai.com";

/// Default Anthropic upstream API base URL.
pub const DEFAULT_ANTHROPIC_UPSTREAM_BASE_URL: &str = "https://api.anthropic.com";

/// Default number of recent atomic turns kept verbatim after a fold.
pub const DEFAULT_KEEP_RECENT_TURNS: usize = 5;

/// Minimum allowed `keep_recent_turns`.
pub const MIN_KEEP_RECENT_TURNS: usize = 2;

/// Maximum allowed `keep_recent_turns`.
pub const MAX_KEEP_RECENT_TURNS: usize = 12;

/// Default token budget for the deterministic `<50ms` compiled brief.
pub const DEFAULT_BRIEF_TOKEN_BUDGET: usize = graft_core::DEFAULT_BRIEF_TOKEN_BUDGET;

/// Maximum number of recent telemetry samples kept in the sparkline ring buffer.
pub const MAX_TELEMETRY_POINTS: usize = 60;

/// Default broadcast channel capacity for UI telemetry events.
pub const DEFAULT_EVENT_CHANNEL_CAPACITY: usize = 128;

/// Dynamic runtime configuration for the Sawtooth proxy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SawtoothConfig {
    /// When `false`, the proxy acts as a 100% byte-untouched transparent passthrough.
    pub enabled: bool,
    /// Estimated input token threshold that triggers a sawtooth fold (default `45_000`).
    pub fold_threshold_tokens: u64,
    /// Number of recent atomic turns to preserve verbatim (`2..=12`, default `5`).
    pub keep_recent_turns: usize,
    /// Token budget passed to `GraftStore::compile_brief` (default `1_800`).
    pub brief_token_budget: usize,
    /// Active workspace directory path used to look up the active Topic in `GraftStore`.
    pub active_workspace_path: Option<String>,
    /// Upstream base URL for OpenAI endpoints (`/v1/responses`, `/v1/chat/completions`, etc.).
    pub openai_upstream_base_url: String,
    /// Upstream base URL for Anthropic endpoints (`/v1/messages`, etc.).
    pub anthropic_upstream_base_url: String,
}

impl Default for SawtoothConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            fold_threshold_tokens: DEFAULT_FOLD_TRIGGER_TOKENS,
            keep_recent_turns: DEFAULT_KEEP_RECENT_TURNS,
            brief_token_budget: DEFAULT_BRIEF_TOKEN_BUDGET,
            active_workspace_path: None,
            openai_upstream_base_url: DEFAULT_OPENAI_UPSTREAM_BASE_URL.to_string(),
            anthropic_upstream_base_url: DEFAULT_ANTHROPIC_UPSTREAM_BASE_URL.to_string(),
        }
    }
}

impl SawtoothConfig {
    /// Return a sanitized copy with bounds enforced (`keep_recent_turns` clamped to `2..=12`,
    /// `fold_threshold_tokens >= 1`, trimmed URLs and workspace path).
    pub fn sanitized(mut self) -> Self {
        self.keep_recent_turns = self
            .keep_recent_turns
            .clamp(MIN_KEEP_RECENT_TURNS, MAX_KEEP_RECENT_TURNS);
        if self.fold_threshold_tokens == 0 {
            self.fold_threshold_tokens = 1;
        }
        if self.brief_token_budget == 0 {
            self.brief_token_budget = DEFAULT_BRIEF_TOKEN_BUDGET;
        }
        self.active_workspace_path = self
            .active_workspace_path
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty());

        let trimmed_openai = self.openai_upstream_base_url.trim().trim_end_matches('/');
        self.openai_upstream_base_url = if trimmed_openai.is_empty() {
            DEFAULT_OPENAI_UPSTREAM_BASE_URL.to_string()
        } else {
            trimmed_openai.to_string()
        };

        let trimmed_anthropic = self.anthropic_upstream_base_url.trim().trim_end_matches('/');
        self.anthropic_upstream_base_url = if trimmed_anthropic.is_empty() {
            DEFAULT_ANTHROPIC_UPSTREAM_BASE_URL.to_string()
        } else {
            trimmed_anthropic.to_string()
        };

        self
    }
}

/// Single sample in the Sawtooth Wave sparkline ring buffer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelemetryPoint {
    /// UTC RFC 3339 timestamp when the request was processed.
    pub timestamp: String,
    /// Estimated input tokens of the original incoming request.
    pub raw_tokens: u64,
    /// Estimated input tokens forwarded upstream (identical to `raw_tokens` on passthrough).
    pub sent_tokens: u64,
    /// Active sawtooth fold epoch (`0` when unfolded, `1+` when folded).
    pub epoch: u64,
    /// `true` if the request was rewritten using an epoch brief.
    pub folded: bool,
}

/// Live snapshot of proxy health, token savings, and sparkline samples.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProxyTelemetry {
    pub running: bool,
    pub bind_addr: String,
    pub total_requests: u64,
    pub folded_requests: u64,
    pub current_epoch: u64,
    pub last_raw_tokens: u64,
    pub last_sent_tokens: u64,
    pub total_tokens_saved: u64,
    /// Ring buffer of the last 60 `(timestamp, raw_tokens, sent_tokens, epoch, folded)` samples.
    pub recent_points: VecDeque<TelemetryPoint>,
}

impl Default for ProxyTelemetry {
    fn default() -> Self {
        Self::new(DEFAULT_BIND_ADDR)
    }
}

impl ProxyTelemetry {
    /// Construct an empty telemetry snapshot bound to `bind_addr`.
    pub fn new(bind_addr: impl Into<String>) -> Self {
        Self {
            running: false,
            bind_addr: bind_addr.into(),
            total_requests: 0,
            folded_requests: 0,
            current_epoch: 0,
            last_raw_tokens: 0,
            last_sent_tokens: 0,
            total_tokens_saved: 0,
            recent_points: VecDeque::with_capacity(MAX_TELEMETRY_POINTS),
        }
    }
}

/// Real-time events broadcast from `graft-proxy` to Tauri UI listeners.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ProxyEvent {
    Started {
        bind_addr: String,
    },
    Stopped {
        bind_addr: String,
    },
    RequestRecorded {
        point: TelemetryPoint,
        total_requests: u64,
        folded_requests: u64,
        total_tokens_saved: u64,
        brief_refreshed: bool,
    },
    ManualFoldRequested,
    ConfigUpdated {
        config: SawtoothConfig,
    },
}

/// Thread-safe handle holding live telemetry (`Arc<RwLock<ProxyTelemetry>>`),
/// dynamic runtime configuration (`Arc<RwLock<SawtoothConfig>>`), manual fold
/// trigger flag, and an optional broadcast channel for Tauri UI events.
#[derive(Clone)]
pub struct ProxyTelemetryState {
    telemetry: Arc<RwLock<ProxyTelemetry>>,
    config: Arc<RwLock<SawtoothConfig>>,
    event_tx: Option<broadcast::Sender<ProxyEvent>>,
    manual_fold_pending: Arc<AtomicBool>,
}

impl ProxyTelemetryState {
    /// Create a new telemetry state with a broadcast event channel enabled.
    pub fn new(bind_addr: impl Into<String>, config: SawtoothConfig) -> Self {
        let (tx, _rx) = broadcast::channel(DEFAULT_EVENT_CHANNEL_CAPACITY);
        Self::with_event_sender(bind_addr, config, Some(tx))
    }

    /// Create a new telemetry state with an optional caller-supplied broadcast sender.
    pub fn with_event_sender(
        bind_addr: impl Into<String>,
        config: SawtoothConfig,
        event_tx: Option<broadcast::Sender<ProxyEvent>>,
    ) -> Self {
        Self {
            telemetry: Arc::new(RwLock::new(ProxyTelemetry::new(bind_addr))),
            config: Arc::new(RwLock::new(config.sanitized())),
            event_tx,
            manual_fold_pending: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Direct handle to the underlying `Arc<RwLock<ProxyTelemetry>>`.
    pub fn telemetry_arc(&self) -> Arc<RwLock<ProxyTelemetry>> {
        Arc::clone(&self.telemetry)
    }

    /// Direct handle to the underlying `Arc<RwLock<SawtoothConfig>>`.
    pub fn config_arc(&self) -> Arc<RwLock<SawtoothConfig>> {
        Arc::clone(&self.config)
    }

    /// Direct handle to the atomic manual-fold pending flag for race-free atomic consumption
    /// inside `SawtoothRewriter`.
    pub fn manual_fold_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.manual_fold_pending)
    }

    /// Clone a point-in-time snapshot of live proxy telemetry.
    pub fn snapshot(&self) -> ProxyTelemetry {
        self.telemetry
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Clone the current runtime `SawtoothConfig`.
    pub fn config(&self) -> SawtoothConfig {
        self.config
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Replace the dynamic runtime `SawtoothConfig` (automatically sanitized) and notify listeners.
    pub fn update_config(&self, config: SawtoothConfig) {
        let clean = config.sanitized();
        {
            let mut guard = self.config.write().unwrap_or_else(|e| e.into_inner());
            *guard = clean.clone();
        }
        self.emit(ProxyEvent::ConfigUpdated { config: clean });
    }

    /// Subscribe to real-time `ProxyEvent` notifications if a broadcast channel is configured.
    pub fn subscribe(&self) -> Option<broadcast::Receiver<ProxyEvent>> {
        self.event_tx.as_ref().map(broadcast::Sender::subscribe)
    }

    /// Arm an immediate sawtooth fold on the next eligible LLM request (called by UI / Floating Pill).
    pub fn trigger_manual_fold(&self) {
        self.manual_fold_pending.store(true, Ordering::Release);
        self.emit(ProxyEvent::ManualFoldRequested);
    }

    /// Inspect whether a manual fold is currently armed.
    pub fn is_manual_fold_pending(&self) -> bool {
        self.manual_fold_pending.load(Ordering::Acquire)
    }

    /// Atomically take and clear the armed manual fold flag.
    pub fn take_manual_fold_pending(&self) -> bool {
        self.manual_fold_pending.swap(false, Ordering::AcqRel)
    }

    /// Re-arm the manual fold flag without re-emitting an event (used when an ineligible
    /// request such as a `previous_response_id` delta did not consume the manual fold).
    pub fn restore_manual_fold_pending(&self) {
        self.manual_fold_pending.store(true, Ordering::Release);
    }

    /// Mark the proxy running or stopped, updating `bind_addr` if supplied.
    pub fn set_running(&self, running: bool, bind_addr: Option<String>) {
        let current_addr = {
            let mut guard = self.telemetry.write().unwrap_or_else(|e| e.into_inner());
            guard.running = running;
            if let Some(addr) = bind_addr {
                guard.bind_addr = addr;
            }
            guard.bind_addr.clone()
        };

        if running {
            self.emit(ProxyEvent::Started {
                bind_addr: current_addr,
            });
        } else {
            self.emit(ProxyEvent::Stopped {
                bind_addr: current_addr,
            });
        }
    }

    /// Record a processed request into live counters, append to the 60-sample ring buffer,
    /// and emit a `ProxyEvent::RequestRecorded` notification.
    pub fn record_request(
        &self,
        raw_tokens: u64,
        sent_tokens: u64,
        epoch: u64,
        folded: bool,
        brief_refreshed: bool,
    ) -> TelemetryPoint {
        let point = TelemetryPoint {
            timestamp: Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true),
            raw_tokens,
            sent_tokens,
            epoch,
            folded,
        };

        let (total_requests, folded_requests, total_tokens_saved) = {
            let mut guard = self.telemetry.write().unwrap_or_else(|e| e.into_inner());
            guard.total_requests = guard.total_requests.saturating_add(1);
            if folded {
                guard.folded_requests = guard.folded_requests.saturating_add(1);
            }
            guard.current_epoch = epoch;
            guard.last_raw_tokens = raw_tokens;
            guard.last_sent_tokens = sent_tokens;
            guard.total_tokens_saved = guard
                .total_tokens_saved
                .saturating_add(raw_tokens.saturating_sub(sent_tokens));

            if guard.recent_points.len() >= MAX_TELEMETRY_POINTS {
                guard.recent_points.pop_front();
            }
            guard.recent_points.push_back(point.clone());

            (
                guard.total_requests,
                guard.folded_requests,
                guard.total_tokens_saved,
            )
        };

        self.emit(ProxyEvent::RequestRecorded {
            point: point.clone(),
            total_requests,
            folded_requests,
            total_tokens_saved,
            brief_refreshed,
        });

        point
    }

    fn emit(&self, event: ProxyEvent) {
        if let Some(ref tx) = self.event_tx {
            let _ = tx.send(event);
        }
    }
}
