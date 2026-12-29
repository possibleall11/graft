//! Debounced asynchronous incremental graph distiller with strict **Human Authority Lock**.
//!
//! Responsibilities:
//! - Degrades cleanly to zero-error telemetry-only mode when disabled or when a cloud
//!   provider (`OpenAiCompatible` | `Gemini`) has no API key configured.
//! - Debounces per-`(session, topic)` `TurnDelta` bursts (`debounce_ms`, default 3000ms)
//!   with a bounded `max_wait_ms` ceiling so rapid tool-call loops coalesce without ever
//!   starving or mixing turns across topic switches.
//! - Sends only the recent 1–2 turn delta (clamped to `max_delta_chars`) plus a compact
//!   node directory (`id`, `kind`, `status`, `title`) to the configured fast model.
//! - Caps upstream HTTP response reads (`MAX_HTTP_RESPONSE_BYTES = 2 MiB`) and extracts
//!   strict JSON `DistillDelta` robustly (handling markdown code fences, prose wrappers,
//!   unmatched braces, Gemini thought parts, network errors, and timeouts without crashing).
//! - Applies results exclusively via `GraftStore::upsert_auto_node`, `reject_node`, and
//!   `accept_node` with `VerdictBy::Auto`, enforcing workspace/topic isolation, never
//!   promoting global red-lines automatically, and cleanly honoring Human Authority Locks.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use graft_core::{
    AutoNodeInput, AutoUpsertResult, EdgeKind, GraftError, GraftStore, Node, NodeKind, NodeStatus,
    TopicStatus, VerdictBy,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{broadcast, mpsc, watch, Semaphore};
use tokio::task::JoinHandle;
use tokio::time::Instant;
use tracing::{debug, info, warn};

use crate::error::{Result, WatcherError};
use crate::parsers::{TurnRecord, TurnRole};
use crate::watcher::{DistillCompletedEvent, DistillErrorEvent, WatcherEvent};
use crate::AgentSource;

/// Default trailing-edge debounce interval per session (milliseconds).
pub const DEFAULT_DISTILL_DEBOUNCE_MS: u64 = 3_000;

/// Default character cap for the recent turn delta sent to the distiller model.
pub const DEFAULT_MAX_DELTA_CHARS: usize = 6_000;

/// Default HTTP request timeout for distiller API calls (milliseconds).
pub const DEFAULT_DISTILL_TIMEOUT_MS: u64 = 20_000;

/// Default maximum recent turns retained per debounced session batch (1–2 exchanges).
pub const DEFAULT_MAX_TURNS_PER_BATCH: usize = 4;

/// Maximum upstream HTTP response body buffered from a distiller model (2 MiB).
pub const MAX_HTTP_RESPONSE_BYTES: usize = 2 * 1024 * 1024;

const MAX_DIRECTORY_NODES: usize = 64;
const MAX_CONCURRENT_DISTILLS: usize = 4;
const DELTA_SCHEMA_KEYS: &[&str] = &["nodes_to_upsert", "rejections", "acceptances", "edges"];

const SYSTEM_PROMPT: &str = r#"You are Graft's incremental reasoning graph distiller.
Given a compact directory of existing reasoning nodes and a tiny recent 1-2 turn conversation delta, emit ONLY strict JSON matching this exact schema (no commentary outside JSON):
{
  "nodes_to_upsert": [
    {
      "id": null,
      "temp_id": "optional_local_alias",
      "kind": "goal" | "premise" | "proposal" | "red_line" | "gap",
      "title": "concise title",
      "detail": "concise technical detail",
      "status": "proposed" | "accepted" | "rejected" | "stale" | "superseded" | "completed" | null,
      "file_anchors": ["relative/path.rs"],
      "confidence": 0.85
    }
  ],
  "rejections": [
    { "node_id": "existing_id", "reason": "explicit rejection rationale" }
  ],
  "acceptances": [
    { "node_id": "existing_id", "reason": "optional verification note" }
  ],
  "edges": [
    { "from_id": "node_or_temp_id", "to_id": "node_or_temp_id", "kind": "based_on" | "part_of" | "refutes" | "supersedes" | "blocks" }
  ]
}
Rules:
1. Extract only high-signal goals, verified premises, concrete proposals, explicit constraints/red_lines, rejections, acceptances, or unresolved gaps.
2. Never invent speculative nodes when the turn is trivial chatter; return empty arrays instead.
3. Reuse existing node IDs from the directory when updating, accepting, rejecting, or linking edges.
4. Keep titles under 90 characters and details concise."#;

/// Supported fast-model backends for incremental graph distillation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DistillerProvider {
    OpenAiCompatible,
    Gemini,
    Ollama,
}

/// Configuration for the asynchronous incremental graph distiller.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistillerConfig {
    pub enabled: bool,
    pub provider: DistillerProvider,
    pub base_url: String,
    pub api_key: Option<String>,
    pub model: String,
    #[serde(default = "default_debounce_ms")]
    pub debounce_ms: u64,
    /// Optional hard upper bound (milliseconds) from the first queued turn before
    /// forcing a flush even under continuous turn streams (prevents debounce starvation).
    /// Defaults to `debounce_ms * 4` when `None`.
    #[serde(default)]
    pub max_wait_ms: Option<u64>,
    #[serde(default = "default_max_delta_chars")]
    pub max_delta_chars: usize,
    #[serde(default = "default_request_timeout_ms")]
    pub request_timeout_ms: u64,
    #[serde(default = "default_max_turns_per_batch")]
    pub max_turns_per_batch: usize,
}

impl fmt::Debug for DistillerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let redacted_key = self
            .api_key
            .as_deref()
            .filter(|k| !k.trim().is_empty())
            .map(|_| "[REDACTED]");
        f.debug_struct("DistillerConfig")
            .field("enabled", &self.enabled)
            .field("provider", &self.provider)
            .field("base_url", &self.base_url)
            .field("api_key", &redacted_key)
            .field("model", &self.model)
            .field("debounce_ms", &self.debounce_ms)
            .field("max_wait_ms", &self.max_wait_ms)
            .field("max_delta_chars", &self.max_delta_chars)
            .field("request_timeout_ms", &self.request_timeout_ms)
            .field("max_turns_per_batch", &self.max_turns_per_batch)
            .finish()
    }
}

fn default_debounce_ms() -> u64 {
    DEFAULT_DISTILL_DEBOUNCE_MS
}

fn default_max_delta_chars() -> usize {
    DEFAULT_MAX_DELTA_CHARS
}

fn default_request_timeout_ms() -> u64 {
    DEFAULT_DISTILL_TIMEOUT_MS
}

fn default_max_turns_per_batch() -> usize {
    DEFAULT_MAX_TURNS_PER_BATCH
}

impl Default for DistillerConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            provider: DistillerProvider::OpenAiCompatible,
            base_url: "https://api.openai.com/v1".to_string(),
            api_key: None,
            model: "gpt-4o-mini".to_string(),
            debounce_ms: DEFAULT_DISTILL_DEBOUNCE_MS,
            max_wait_ms: None,
            max_delta_chars: DEFAULT_MAX_DELTA_CHARS,
            request_timeout_ms: DEFAULT_DISTILL_TIMEOUT_MS,
            max_turns_per_batch: DEFAULT_MAX_TURNS_PER_BATCH,
        }
    }
}

impl DistillerConfig {
    /// Returns `true` if the distiller is enabled and sufficiently configured to
    /// issue model calls. Cloud providers (`OpenAiCompatible`, `Gemini`) require a
    /// non-empty `api_key`; local `Ollama` works without an `api_key`.
    pub fn is_active(&self) -> bool {
        if !self.enabled {
            return false;
        }
        if self.base_url.trim().is_empty() || self.model.trim().is_empty() {
            return false;
        }
        match self.provider {
            DistillerProvider::OpenAiCompatible | DistillerProvider::Gemini => self
                .api_key
                .as_deref()
                .map(str::trim)
                .is_some_and(|k| !k.is_empty()),
            DistillerProvider::Ollama => true,
        }
    }

    /// Effective anti-starvation max wait bound (milliseconds).
    pub fn effective_max_wait_ms(&self) -> u64 {
        self.max_wait_ms
            .unwrap_or_else(|| self.debounce_ms.saturating_mul(4))
            .max(self.debounce_ms)
    }
}

/// Structured delta returned by the fast distillation model.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DistillDelta {
    #[serde(default)]
    pub nodes_to_upsert: Vec<DistillNodeOp>,
    #[serde(default)]
    pub rejections: Vec<DistillRejectionOp>,
    #[serde(default)]
    pub acceptances: Vec<DistillAcceptanceOp>,
    #[serde(default)]
    pub edges: Vec<DistillEdgeOp>,
}

impl DistillDelta {
    pub fn is_empty(&self) -> bool {
        self.nodes_to_upsert.is_empty()
            && self.rejections.is_empty()
            && self.acceptances.is_empty()
            && self.edges.is_empty()
    }
}

/// A single node upsert operation requested by the distiller model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistillNodeOp {
    #[serde(default)]
    pub id: Option<String>,
    /// Optional local alias referenced by `edges` within the same `DistillDelta`.
    #[serde(default)]
    pub temp_id: Option<String>,
    pub kind: NodeKind,
    pub title: String,
    #[serde(default)]
    pub detail: String,
    #[serde(default)]
    pub status: Option<NodeStatus>,
    #[serde(default)]
    pub file_anchors: Vec<String>,
    #[serde(default)]
    pub confidence: Option<f64>,
}

/// A single node rejection operation requested by the distiller model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistillRejectionOp {
    pub node_id: String,
    #[serde(default)]
    pub reason: String,
    /// Retained for schema compatibility; auto-distiller always forces `false` so
    /// untrusted model output can never unilaterally promote workspace-wide global red-lines.
    #[serde(default)]
    pub promote_global_redline: bool,
}

/// A single node acceptance operation requested by the distiller model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistillAcceptanceOp {
    pub node_id: String,
    #[serde(default)]
    pub reason: Option<String>,
}

/// A single directed edge creation requested by the distiller model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistillEdgeOp {
    pub from_id: String,
    pub to_id: String,
    pub kind: EdgeKind,
}

/// Summary statistics from applying a `DistillDelta` to `GraftStore`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistillApplyStats {
    pub nodes_created: usize,
    pub nodes_updated: usize,
    pub nodes_rejected: usize,
    pub nodes_accepted: usize,
    pub edges_created: usize,
    pub skipped_human_locked: usize,
    pub skipped_errors: usize,
}

/// Input batch describing newly observed turns for a session ready for distillation.
#[derive(Debug, Clone)]
pub struct DistillBatch {
    pub session_key: String,
    pub workspace_id: String,
    pub topic_id: String,
    pub source: AgentSource,
    pub log_path: PathBuf,
    pub external_session_id: Option<String>,
    pub turns: Vec<TurnRecord>,
}

/// Stateless HTTP + `GraftStore` distiller executor (can be called directly via
/// [`Distiller::distill_batch`] or wrapped in [`DebouncedDistiller`] for per-session
/// debouncing).
#[derive(Clone)]
pub struct Distiller {
    config: Arc<RwLock<DistillerConfig>>,
    client: reqwest::Client,
}

impl Distiller {
    /// Construct a new distiller client for `config`.
    pub fn new(config: DistillerConfig) -> Result<Self> {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()?;
        Ok(Self {
            config: Arc::new(RwLock::new(config)),
            client,
        })
    }

    /// Snapshot the active configuration.
    pub fn config(&self) -> DistillerConfig {
        self.config.read().map(|g| g.clone()).unwrap_or_default()
    }

    /// Update configuration dynamically at runtime (e.g. from Settings UI).
    pub fn update_config(&self, new_config: DistillerConfig) {
        if let Ok(mut guard) = self.config.write() {
            *guard = new_config;
        }
    }

    /// Returns `true` if distillation is currently active (enabled + configured).
    pub fn is_active(&self) -> bool {
        self.config().is_active()
    }

    /// Execute a single incremental distillation round for `batch` and apply the resulting
    /// delta into `store`, strictly enforcing workspace/topic isolation and the Human Authority Lock.
    ///
    /// Returns `Ok(None)` when disabled or unconfigured (zero-error telemetry-only mode).
    pub async fn distill_batch(
        &self,
        store: Arc<Mutex<GraftStore>>,
        batch: &DistillBatch,
    ) -> Result<Option<DistillApplyStats>> {
        let cfg = self.config();
        if !cfg.is_active() || batch.turns.is_empty() {
            return Ok(None);
        }

        // 1. Validate target topic is active & belongs to `workspace_id`, then read
        // compact existing node directory from SQLite inside `spawn_blocking`.
        // Skip before calling the LLM if the topic/workspace was deleted or archived.
        let ws_id = batch.workspace_id.clone();
        let topic_id = batch.topic_id.clone();
        let store_for_read = Arc::clone(&store);
        let maybe_context = tokio::task::spawn_blocking(move || {
            let guard = store_for_read
                .lock()
                .map_err(|e| WatcherError::Sync(format!("store mutex poisoned: {e}")))?;
            match guard.get_topic(&topic_id) {
                Ok(topic)
                    if topic.workspace_id == ws_id && topic.status != TopicStatus::Archived => {}
                Ok(_) | Err(GraftError::NotFound { .. }) => return Ok(None),
                Err(err) => return Err(WatcherError::Core(err)),
            }
            let nodes = guard.list_nodes(&topic_id)?;
            let globals = guard.list_global_redlines(&ws_id)?;
            Ok::<_, WatcherError>(Some((nodes, globals)))
        })
        .await
        .map_err(|e| WatcherError::Sync(format!("blocking store read join error: {e}")))??;

        let Some((topic_nodes, global_redlines)) = maybe_context else {
            return Ok(None);
        };

        // 2. Build compact user prompt (tiny recent turns + compact node directory).
        let user_prompt = build_user_prompt(
            &topic_nodes,
            &global_redlines,
            &batch.turns,
            cfg.max_turns_per_batch.max(1),
            cfg.max_delta_chars.max(256),
        );

        // 3. Call configured provider over HTTP with per-request timeout & bounded response read.
        let raw_content = self.invoke_provider(&cfg, &user_prompt).await?;

        // 4. Extract strict JSON `DistillDelta` (handling markdown fences & prose).
        let delta = parse_distill_delta_json(&raw_content)?;

        // 5. Re-verify topic is still active (not archived/deleted while HTTP was in flight),
        // then apply delta to SQLite with strict topic isolation & Human Authority Lock.
        let workspace_id = batch.workspace_id.clone();
        let topic_id = batch.topic_id.clone();
        let source = batch.source;
        let ext_sid = batch.external_session_id.clone();
        let store_for_write = Arc::clone(&store);

        let maybe_stats = tokio::task::spawn_blocking(move || {
            let guard = store_for_write
                .lock()
                .map_err(|e| WatcherError::Sync(format!("store mutex poisoned: {e}")))?;
            match guard.get_topic(&topic_id) {
                Ok(topic)
                    if topic.workspace_id == workspace_id
                        && topic.status != TopicStatus::Archived => {}
                Ok(_) | Err(GraftError::NotFound { .. }) => return Ok(None),
                Err(err) => return Err(WatcherError::Core(err)),
            }
            if delta.is_empty() {
                return Ok(Some(DistillApplyStats::default()));
            }
            Ok::<_, WatcherError>(Some(apply_distill_delta(
                &guard,
                &workspace_id,
                &topic_id,
                source,
                ext_sid.as_deref(),
                &delta,
            )))
        })
        .await
        .map_err(|e| WatcherError::Sync(format!("blocking store write join error: {e}")))??;

        Ok(maybe_stats)
    }

    async fn invoke_provider(&self, cfg: &DistillerConfig, user_prompt: &str) -> Result<String> {
        let timeout = Duration::from_millis(cfg.request_timeout_ms.max(500));
        match cfg.provider {
            DistillerProvider::OpenAiCompatible => {
                let url = build_openai_url(&cfg.base_url);
                let api_key = cfg
                    .api_key
                    .as_deref()
                    .map(str::trim)
                    .filter(|k| !k.is_empty())
                    .ok_or_else(|| {
                        WatcherError::Distill("missing api_key for OpenAiCompatible".to_string())
                    })?;

                let body = json!({
                    "model": cfg.model.trim(),
                    "temperature": 0.0,
                    "response_format": { "type": "json_object" },
                    "messages": [
                        { "role": "system", "content": SYSTEM_PROMPT },
                        { "role": "user", "content": user_prompt }
                    ]
                });

                let resp = self
                    .client
                    .post(&url)
                    .timeout(timeout)
                    .bearer_auth(api_key)
                    .json(&body)
                    .send()
                    .await?;

                let status = resp.status();
                let resp_text = read_bounded_response_text(resp, MAX_HTTP_RESPONSE_BYTES).await?;
                if !status.is_success() {
                    return Err(WatcherError::Distill(format!(
                        "OpenAI-compatible endpoint returned HTTP {}: {}",
                        status.as_u16(),
                        truncate_chars(&resp_text, 240)
                    )));
                }
                extract_openai_response_text(&resp_text)
            }
            DistillerProvider::Gemini => {
                let url = build_gemini_url(&cfg.base_url, &cfg.model);
                let api_key = cfg
                    .api_key
                    .as_deref()
                    .map(str::trim)
                    .filter(|k| !k.is_empty())
                    .ok_or_else(|| {
                        WatcherError::Distill("missing api_key for Gemini".to_string())
                    })?;

                let body = json!({
                    "systemInstruction": {
                        "parts": [{ "text": SYSTEM_PROMPT }]
                    },
                    "contents": [
                        {
                            "role": "user",
                            "parts": [{ "text": user_prompt }]
                        }
                    ],
                    "generationConfig": {
                        "temperature": 0.0,
                        "responseMimeType": "application/json"
                    }
                });

                let resp = self
                    .client
                    .post(&url)
                    .timeout(timeout)
                    .header("x-goog-api-key", api_key)
                    .json(&body)
                    .send()
                    .await?;

                let status = resp.status();
                let resp_text = read_bounded_response_text(resp, MAX_HTTP_RESPONSE_BYTES).await?;
                if !status.is_success() {
                    return Err(WatcherError::Distill(format!(
                        "Gemini endpoint returned HTTP {}: {}",
                        status.as_u16(),
                        truncate_chars(&resp_text, 240)
                    )));
                }
                extract_gemini_response_text(&resp_text)
            }
            DistillerProvider::Ollama => {
                let url = build_ollama_url(&cfg.base_url);
                let body = json!({
                    "model": cfg.model.trim(),
                    "stream": false,
                    "format": "json",
                    "options": { "temperature": 0.0 },
                    "messages": [
                        { "role": "system", "content": SYSTEM_PROMPT },
                        { "role": "user", "content": user_prompt }
                    ]
                });

                let mut req = self.client.post(&url).timeout(timeout).json(&body);
                if let Some(key) = cfg
                    .api_key
                    .as_deref()
                    .map(str::trim)
                    .filter(|k| !k.is_empty())
                {
                    req = req.bearer_auth(key);
                }

                let resp = req.send().await?;
                let status = resp.status();
                let resp_text = read_bounded_response_text(resp, MAX_HTTP_RESPONSE_BYTES).await?;
                if !status.is_success() {
                    return Err(WatcherError::Distill(format!(
                        "Ollama endpoint returned HTTP {}: {}",
                        status.as_u16(),
                        truncate_chars(&resp_text, 240)
                    )));
                }
                extract_ollama_response_text(&resp_text)
            }
        }
    }
}

async fn read_bounded_response_text(mut resp: reqwest::Response, max_bytes: usize) -> Result<String> {
    if let Some(cl) = resp.content_length() {
        if cl > max_bytes as u64 {
            return Err(WatcherError::Distill(format!(
                "provider HTTP response Content-Length ({cl} bytes) exceeded {max_bytes}-byte limit"
            )));
        }
    }
    let mut buf = Vec::new();
    while let Some(chunk) = resp.chunk().await? {
        if buf.len().saturating_add(chunk.len()) > max_bytes {
            return Err(WatcherError::Distill(format!(
                "provider HTTP response body exceeded {max_bytes}-byte limit"
            )));
        }
        buf.extend_from_slice(&chunk);
    }
    String::from_utf8(buf).map_err(|err| {
        WatcherError::Distill(format!("provider HTTP response was not valid UTF-8: {err}"))
    })
}

/// Apply a parsed `DistillDelta` to `GraftStore`, strictly enforcing:
/// - **Human Authority Lock** (`VerdictBy::Auto` on every write; human-locked nodes
///   are never mutated and are counted in `skipped_human_locked`).
/// - **Workspace & Topic isolation** (rejections, acceptances, and explicit-ID upserts
///   cannot mutate nodes belonging to a different workspace or topic).
/// - **No automatic global red-line promotion** (`is_global_redline = false`,
///   `promote_global_redline = false`).
/// - **No hallucinated primary keys** (unknown `op.id` values are treated as local
///   aliases while `graft-core` generates a UUID v4).
pub fn apply_distill_delta(
    store: &GraftStore,
    workspace_id: &str,
    topic_id: &str,
    source: AgentSource,
    external_session_id: Option<&str>,
    delta: &DistillDelta,
) -> DistillApplyStats {
    let mut stats = DistillApplyStats::default();
    let total_ops = delta.nodes_to_upsert.len()
        + delta.rejections.len()
        + delta.acceptances.len()
        + delta.edges.len();

    // Verify up front that `topic_id` exists, belongs to `workspace_id`, and is NOT
    // archived so NO operation (nodes, verdicts, or edges) mutates mismatched/archived topics.
    match store.get_topic(topic_id) {
        Ok(topic)
            if topic.workspace_id == workspace_id && topic.status != TopicStatus::Archived => {}
        Ok(topic) if topic.workspace_id != workspace_id => {
            warn!(
                topic_id = %topic.id,
                topic_workspace = %topic.workspace_id,
                expected_workspace = %workspace_id,
                "distiller rejected delta: topic does not belong to workspace"
            );
            stats.skipped_errors = total_ops;
            return stats;
        }
        Ok(topic) => {
            warn!(
                topic_id = %topic.id,
                "distiller rejected delta: target topic is archived"
            );
            stats.skipped_errors = total_ops;
            return stats;
        }
        Err(err) => {
            warn!(
                topic_id = %topic_id,
                error = %err,
                "distiller rejected delta: target topic lookup failed"
            );
            stats.skipped_errors = total_ops;
            return stats;
        }
    }

    let mut id_aliases: HashMap<String, String> = HashMap::new();

    // 1. Apply node upserts strictly via `upsert_auto_node` with `VerdictBy::Auto`.
    for op in &delta.nodes_to_upsert {
        let title = op.title.trim();
        if title.is_empty() {
            stats.skipped_errors += 1;
            continue;
        }
        let raw_id = op
            .id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);

        // Only forward `id: Some(...)` if that node ALREADY exists in `(workspace_id, topic_id)`.
        // Reject cross-topic/cross-workspace IDs; treat unknown/invented IDs as local aliases.
        let resolved_explicit_id = match raw_id {
            Some(ref cid) => match store.get_node(cid) {
                Ok(existing) => {
                    if existing.workspace_id != workspace_id || existing.topic_id != topic_id {
                        stats.skipped_errors += 1;
                        warn!(
                            node_id = %cid,
                            target_workspace = %workspace_id,
                            target_topic = %topic_id,
                            "distiller blocked cross-topic/cross-workspace node upsert"
                        );
                        continue;
                    }
                    Some(cid.clone())
                }
                Err(GraftError::NotFound { .. }) => None,
                Err(err) => {
                    stats.skipped_errors += 1;
                    warn!(node_id = %cid, error = %err, "distiller failed node lookup");
                    continue;
                }
            },
            None => None,
        };

        let input = AutoNodeInput {
            id: resolved_explicit_id,
            workspace_id: workspace_id.to_string(),
            topic_id: topic_id.to_string(),
            kind: op.kind,
            title: title.to_string(),
            detail: op.detail.trim().to_string(),
            status: op.status,
            verdict_reason: None,
            verdict_by: VerdictBy::Auto,
            is_global_redline: false,
            source_tool: Some(source.into()),
            source_session_id: external_session_id.map(String::from),
            file_anchors: op.file_anchors.clone(),
            confidence: op.confidence,
        };

        match store.upsert_auto_node(input) {
            Ok(AutoUpsertResult::Created { node, .. }) => {
                stats.nodes_created += 1;
                record_aliases(
                    &mut id_aliases,
                    op.temp_id.as_deref(),
                    raw_id.as_deref(),
                    &node.id,
                );
            }
            Ok(AutoUpsertResult::Updated { node, .. }) => {
                stats.nodes_updated += 1;
                record_aliases(
                    &mut id_aliases,
                    op.temp_id.as_deref(),
                    raw_id.as_deref(),
                    &node.id,
                );
            }
            Ok(AutoUpsertResult::BlockedByHumanLock {
                existing_node,
                reason,
            }) => {
                stats.skipped_human_locked += 1;
                info!(
                    node_id = %existing_node.id,
                    reason = %reason,
                    "distiller skipped auto-upsert due to Human Authority Lock"
                );
                // Map alias read-only so edges referencing this locked node can still resolve.
                record_aliases(
                    &mut id_aliases,
                    op.temp_id.as_deref(),
                    raw_id.as_deref(),
                    &existing_node.id,
                );
            }
            Err(GraftError::HumanLocked { node_id }) => {
                stats.skipped_human_locked += 1;
                info!(
                    node_id = %node_id,
                    "distiller skipped node upsert due to Human Authority Lock"
                );
            }
            Err(err) => {
                stats.skipped_errors += 1;
                warn!(error = %err, title = %title, "distiller skipped invalid node upsert");
            }
        }
    }

    // 2. Apply rejections strictly within `(workspace_id, topic_id)`, with `VerdictBy::Auto`
    // and `promote_global_redline = false`.
    for rej in &delta.rejections {
        let raw_id = rej.node_id.trim();
        if raw_id.is_empty() {
            stats.skipped_errors += 1;
            continue;
        }
        let target_id = id_aliases
            .get(raw_id)
            .map(String::as_str)
            .unwrap_or(raw_id);

        match store.get_node(target_id) {
            Ok(node) if node.workspace_id == workspace_id && node.topic_id == topic_id => {}
            Ok(node) => {
                stats.skipped_errors += 1;
                warn!(
                    node_id = %node.id,
                    node_topic = %node.topic_id,
                    target_topic = %topic_id,
                    "distiller blocked cross-topic/cross-workspace rejection"
                );
                continue;
            }
            Err(err) => {
                stats.skipped_errors += 1;
                warn!(node_id = %target_id, error = %err, "distiller skipped rejection for missing node");
                continue;
            }
        }

        match store.reject_node(target_id, rej.reason.trim(), VerdictBy::Auto, false) {
            Ok(_) => {
                stats.nodes_rejected += 1;
            }
            Err(GraftError::HumanLocked { node_id }) => {
                stats.skipped_human_locked += 1;
                info!(
                    node_id = %node_id,
                    "distiller skipped auto-rejection due to Human Authority Lock"
                );
            }
            Err(err) => {
                stats.skipped_errors += 1;
                warn!(
                    node_id = %target_id,
                    error = %err,
                    "distiller skipped invalid auto-rejection"
                );
            }
        }
    }

    // 3. Apply acceptances strictly within `(workspace_id, topic_id)`, with `VerdictBy::Auto`.
    for acc in &delta.acceptances {
        let raw_id = acc.node_id.trim();
        if raw_id.is_empty() {
            stats.skipped_errors += 1;
            continue;
        }
        let target_id = id_aliases
            .get(raw_id)
            .map(String::as_str)
            .unwrap_or(raw_id);

        match store.get_node(target_id) {
            Ok(node) if node.workspace_id == workspace_id && node.topic_id == topic_id => {}
            Ok(node) => {
                stats.skipped_errors += 1;
                warn!(
                    node_id = %node.id,
                    node_topic = %node.topic_id,
                    target_topic = %topic_id,
                    "distiller blocked cross-topic/cross-workspace acceptance"
                );
                continue;
            }
            Err(err) => {
                stats.skipped_errors += 1;
                warn!(node_id = %target_id, error = %err, "distiller skipped acceptance for missing node");
                continue;
            }
        }

        match store.accept_node(target_id, acc.reason.as_deref(), VerdictBy::Auto) {
            Ok(_) => {
                stats.nodes_accepted += 1;
            }
            Err(GraftError::HumanLocked { node_id }) => {
                stats.skipped_human_locked += 1;
                info!(
                    node_id = %node_id,
                    "distiller skipped auto-acceptance due to Human Authority Lock"
                );
            }
            Err(err) => {
                stats.skipped_errors += 1;
                warn!(
                    node_id = %target_id,
                    error = %err,
                    "distiller skipped invalid auto-acceptance"
                );
            }
        }
    }

    // 4. Apply edges (resolving temp_id / invented-id aliases cleanly).
    for edge in &delta.edges {
        let raw_from = edge.from_id.trim();
        let raw_to = edge.to_id.trim();
        if raw_from.is_empty() || raw_to.is_empty() {
            stats.skipped_errors += 1;
            continue;
        }
        let from_id = id_aliases
            .get(raw_from)
            .map(String::as_str)
            .unwrap_or(raw_from);
        let to_id = id_aliases
            .get(raw_to)
            .map(String::as_str)
            .unwrap_or(raw_to);

        match store.create_edge(topic_id, from_id, to_id, edge.kind) {
            Ok(_) => {
                stats.edges_created += 1;
            }
            Err(err) => {
                stats.skipped_errors += 1;
                warn!(
                    from_id = %from_id,
                    to_id = %to_id,
                    kind = %edge.kind,
                    error = %err,
                    "distiller skipped invalid edge"
                );
            }
        }
    }

    stats
}

fn record_aliases(
    map: &mut HashMap<String, String>,
    temp_id: Option<&str>,
    raw_id: Option<&str>,
    actual_id: &str,
) {
    if let Some(tid) = temp_id.map(str::trim).filter(|s| !s.is_empty()) {
        map.insert(tid.to_string(), actual_id.to_string());
    }
    if let Some(eid) = raw_id.map(str::trim).filter(|s| !s.is_empty()) {
        map.insert(eid.to_string(), actual_id.to_string());
    }
}

// =============================================================================
// Per-(Session, Topic) Debounced Async Distiller Worker (Anti-Starvation)
// =============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PendingKey {
    session_key: String,
    topic_id: String,
}

struct PendingEntry {
    batch: DistillBatch,
    first_enqueued_at: Instant,
    deadline: Instant,
}

/// Asynchronous per-`(session, topic)` debounced distiller actor.
///
/// Rapid `TurnDelta` arrivals for the same `(session, topic)` coalesce into a single
/// batch whose deadline slides by `debounce_ms`, capped by `max_wait_ms` from
/// `first_enqueued_at` so continuous turn streams flush deterministically instead of
/// starving forever. Switching the active topic creates a separate key so turns never
/// mix across topics.
pub struct DebouncedDistiller {
    tx: mpsc::UnboundedSender<DistillBatch>,
    shutdown_tx: watch::Sender<bool>,
    distiller: Distiller,
    task: Option<JoinHandle<()>>,
}

impl DebouncedDistiller {
    /// Spawn a background debounced distiller actor writing into `store` and
    /// broadcasting `DistillCompleted` / `DistillError` events on `events_tx`.
    pub fn spawn(
        config: DistillerConfig,
        store: Arc<Mutex<GraftStore>>,
        events_tx: broadcast::Sender<WatcherEvent>,
    ) -> Result<Self> {
        let distiller = Distiller::new(config)?;
        let (tx, rx) = mpsc::unbounded_channel();
        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        let worker_distiller = distiller.clone();
        let task = tokio::spawn(run_debounced_loop(
            worker_distiller,
            store,
            events_tx,
            rx,
            shutdown_rx,
        ));

        Ok(Self {
            tx,
            shutdown_tx,
            distiller,
            task: Some(task),
        })
    }

    /// Enqueue a session turn batch for debounced distillation.
    ///
    /// When the distiller is disabled or unconfigured (e.g. missing cloud API key),
    /// this returns immediately without error (zero-error telemetry-only mode).
    pub fn enqueue(&self, batch: DistillBatch) {
        if batch.turns.is_empty() || !self.distiller.is_active() {
            return;
        }
        let _ = self.tx.send(batch);
    }

    /// Update the distiller configuration live without restarting the actor.
    pub fn update_config(&self, config: DistillerConfig) {
        self.distiller.update_config(config);
    }

    /// Snapshot the current distiller configuration.
    pub fn config(&self) -> DistillerConfig {
        self.distiller.config()
    }

    /// Gracefully stop the background distiller task and wait for it to finish.
    pub async fn shutdown(mut self) {
        let _ = self.shutdown_tx.send(true);
        if let Some(handle) = self.task.take() {
            let _ = handle.await;
        }
    }
}

impl Drop for DebouncedDistiller {
    fn drop(&mut self) {
        let _ = self.shutdown_tx.send(true);
    }
}

async fn run_debounced_loop(
    distiller: Distiller,
    store: Arc<Mutex<GraftStore>>,
    events_tx: broadcast::Sender<WatcherEvent>,
    mut rx: mpsc::UnboundedReceiver<DistillBatch>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let mut pending: HashMap<PendingKey, PendingEntry> = HashMap::new();
    let mut in_flight: HashSet<PendingKey> = HashSet::new();
    let (done_tx, mut done_rx) = mpsc::unbounded_channel::<PendingKey>();
    let semaphore = Arc::new(Semaphore::new(MAX_CONCURRENT_DISTILLS));
    let mut active_tasks: Vec<JoinHandle<()>> = Vec::new();

    loop {
        let next_deadline = pending
            .iter()
            .filter(|(k, _)| !in_flight.contains(*k))
            .map(|(_, entry)| entry.deadline)
            .min();

        let sleep_fut = async {
            match next_deadline {
                Some(dl) => tokio::time::sleep_until(dl).await,
                None => std::future::pending::<()>().await,
            }
        };

        tokio::select! {
            biased;

            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    break;
                }
            }

            maybe_done = done_rx.recv() => {
                if let Some(finished_key) = maybe_done {
                    in_flight.remove(&finished_key);
                    active_tasks.retain(|h| !h.is_finished());
                }
            }

            maybe_batch = rx.recv() => {
                let Some(batch) = maybe_batch else {
                    break;
                };
                let cfg = distiller.config();
                if !cfg.is_active() || batch.turns.is_empty() {
                    continue;
                }
                let now = Instant::now();
                let debounce = Duration::from_millis(cfg.debounce_ms);
                let max_wait = Duration::from_millis(cfg.effective_max_wait_ms());
                let max_turns = cfg.max_turns_per_batch.max(1) * 2;
                let key = PendingKey {
                    session_key: batch.session_key.clone(),
                    topic_id: batch.topic_id.clone(),
                };

                match pending.get_mut(&key) {
                    Some(existing) => {
                        existing.batch.workspace_id = batch.workspace_id;
                        if batch.external_session_id.is_some() {
                            existing.batch.external_session_id = batch.external_session_id;
                        }
                        existing.batch.turns.extend(batch.turns);
                        if existing.batch.turns.len() > max_turns {
                            let drop_count = existing.batch.turns.len() - max_turns;
                            existing.batch.turns.drain(0..drop_count);
                        }
                        // Clamp deadline by `first_enqueued_at + max_wait` to prevent starvation.
                        let hard_deadline = existing.first_enqueued_at + max_wait;
                        existing.deadline = (now + debounce).min(hard_deadline);
                    }
                    None => {
                        let mut b = batch;
                        if b.turns.len() > max_turns {
                            let drop_count = b.turns.len() - max_turns;
                            b.turns.drain(0..drop_count);
                        }
                        pending.insert(
                            key,
                            PendingEntry {
                                batch: b,
                                first_enqueued_at: now,
                                deadline: now + debounce,
                            },
                        );
                    }
                }
            }

            _ = sleep_fut => {
                let now = Instant::now();
                let ready_keys: Vec<PendingKey> = pending
                    .iter()
                    .filter(|(k, entry)| !in_flight.contains(*k) && entry.deadline <= now)
                    .map(|(k, _)| k.clone())
                    .collect();

                for key in ready_keys {
                    let Some(entry) = pending.remove(&key) else {
                        continue;
                    };
                    if !distiller.is_active() {
                        continue;
                    }

                    in_flight.insert(key.clone());
                    let distiller_clone = distiller.clone();
                    let store_clone = Arc::clone(&store);
                    let events_clone = events_tx.clone();
                    let done_clone = done_tx.clone();
                    let sem_clone = Arc::clone(&semaphore);
                    let mut child_shutdown = shutdown_rx.clone();

                    let handle = tokio::spawn(async move {
                        let _permit = match sem_clone.acquire_owned().await {
                            Ok(p) => p,
                            Err(_) => {
                                let _ = done_clone.send(key);
                                return;
                            }
                        };

                        let batch = entry.batch;
                        let result = tokio::select! {
                            biased;
                            _ = child_shutdown.wait_for(|&stopped| stopped) => {
                                let _ = done_clone.send(key);
                                return;
                            }
                            res = distiller_clone.distill_batch(store_clone, &batch) => res,
                        };

                        match result {
                            Ok(Some(stats)) => {
                                debug!(
                                    session = %batch.session_key,
                                    topic = %batch.topic_id,
                                    created = stats.nodes_created,
                                    updated = stats.nodes_updated,
                                    rejected = stats.nodes_rejected,
                                    accepted = stats.nodes_accepted,
                                    edges = stats.edges_created,
                                    locked_skipped = stats.skipped_human_locked,
                                    "incremental distillation completed"
                                );
                                let _ = events_clone.send(WatcherEvent::DistillCompleted(
                                    DistillCompletedEvent {
                                        workspace_id: batch.workspace_id,
                                        topic_id: batch.topic_id,
                                        source: batch.source,
                                        log_path: batch.log_path.to_string_lossy().to_string(),
                                        external_session_id: batch.external_session_id,
                                        stats,
                                    },
                                ));
                            }
                            Ok(None) => {}
                            Err(err) => {
                                warn!(
                                    session = %batch.session_key,
                                    topic = %batch.topic_id,
                                    error = %err,
                                    "incremental distillation failed (non-fatal)"
                                );
                                let _ = events_clone.send(WatcherEvent::DistillError(
                                    DistillErrorEvent {
                                        workspace_id: Some(batch.workspace_id),
                                        topic_id: Some(batch.topic_id),
                                        source: batch.source,
                                        log_path: batch.log_path.to_string_lossy().to_string(),
                                        message: err.to_string(),
                                    },
                                ));
                            }
                        }

                        let _ = done_clone.send(key);
                    });

                    active_tasks.push(handle);
                }
            }
        }
    }

    for handle in active_tasks {
        let _ = handle.await;
    }
}

// =============================================================================
// Prompt Formatting, Provider URLs, & Robust JSON Extraction
// =============================================================================

/// Build the compact user prompt combining the existing node directory and the
/// most recent 1–2 turn delta bounded strictly by `max_delta_chars`.
pub fn build_user_prompt(
    topic_nodes: &[Node],
    global_redlines: &[Node],
    turns: &[TurnRecord],
    max_turns: usize,
    max_delta_chars: usize,
) -> String {
    let mut prompt = String::new();
    prompt.push_str("## Existing Node Directory\n");

    let mut seen_ids = HashSet::new();
    let mut count = 0usize;

    for node in global_redlines.iter().chain(topic_nodes.iter()) {
        if count >= MAX_DIRECTORY_NODES {
            break;
        }
        if !seen_ids.insert(node.id.as_str()) {
            continue;
        }
        let lock_flag = if node.human_locked { "locked" } else { "auto" };
        let scope_flag = if node.is_global_redline {
            "|global"
        } else {
            ""
        };
        prompt.push_str(&format!(
            "- [{}|{}|{}|{}{}] {}\n",
            node.id,
            node.kind.as_str(),
            node.status.as_str(),
            lock_flag,
            scope_flag,
            truncate_chars(&single_line(&node.title), 100)
        ));
        count += 1;
    }
    if count == 0 {
        prompt.push_str("(empty)\n");
    }

    prompt.push_str("\n## Recent Turn Delta\n");
    let recent = if turns.len() > max_turns {
        &turns[turns.len() - max_turns..]
    } else {
        turns
    };

    let mut delta_buf = String::new();
    for turn in recent {
        let role_label = match turn.role {
            TurnRole::User => "USER",
            TurnRole::Assistant => "ASSISTANT",
        };
        delta_buf.push_str(&format!("[{role_label}]: {}\n", turn.text.trim()));
    }

    let bounded_delta = truncate_tail_chars(delta_buf.trim(), max_delta_chars);
    prompt.push_str(&bounded_delta);
    prompt.push('\n');
    prompt
}

/// Robustly extract a `DistillDelta` from raw model output, tolerating:
/// - Plain JSON objects,
/// - Markdown code fences (```` ```json ... ``` ```` or ```` ``` ... ``` ````),
/// - Leading/trailing explanatory prose and unmatched `{` characters before the JSON.
///
/// Requires matched JSON objects to contain at least one `DistillDelta` schema key
/// (`nodes_to_upsert`, `rejections`, `acceptances`, `edges`), allowing bare `{}` only
/// when no keyed candidate exists and rejecting unrelated objects (such as `{"nodes": [...]}`
/// or `{"mode": "strict"}`).
pub fn parse_distill_delta_json(raw: &str) -> Result<DistillDelta> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(WatcherError::Distill(
            "model returned empty response".to_string(),
        ));
    }

    let mut saw_bare_empty_object = false;

    // 1. Direct parse.
    match try_parse_delta_candidate(trimmed) {
        CandidateParse::ValidKeyed(delta) => return Ok(delta),
        CandidateParse::BareEmptyObject => saw_bare_empty_object = true,
        CandidateParse::Invalid => {
            // If the entire response is already a valid non-empty JSON object that failed
            // `DistillDelta` schema validation (e.g. `{"error":{}}`, `{"nodes":[...]}`, or
            // invalid enum values), fail cleanly instead of scanning inner `{}` sub-objects.
            if matches!(
                serde_json::from_str::<Value>(trimmed),
                Ok(Value::Object(ref map)) if !map.is_empty()
            ) {
                return Err(WatcherError::Distill(format!(
                    "model returned non-matching JSON object schema: {}",
                    truncate_chars(trimmed, 200)
                )));
            }
        }
    }

    // 2. Markdown code fence extraction (try all fenced blocks).
    for fenced in extract_markdown_fenced_blocks(trimmed) {
        match try_parse_delta_candidate(fenced.trim()) {
            CandidateParse::ValidKeyed(delta) => return Ok(delta),
            CandidateParse::BareEmptyObject => saw_bare_empty_object = true,
            CandidateParse::Invalid => {}
        }
    }

    // 3. Linear-time O(N) balanced `{ ... }` scan tolerant of unmatched `{`,
    // nested outer prose braces (e.g. `Result { draft: {"nodes_to_upsert": [...]} }`),
    // and adversarial `{` floods.
    let (balanced_spans, found_empty) = extract_balanced_json_candidates(trimmed);
    if found_empty {
        saw_bare_empty_object = true;
    }

    let mut parsed_bytes_budget = MAX_HTTP_RESPONSE_BYTES.saturating_mul(4);
    for (start, end) in balanced_spans {
        let len = end.saturating_sub(start);
        if len > parsed_bytes_budget {
            continue;
        }
        parsed_bytes_budget = parsed_bytes_budget.saturating_sub(len);
        match try_parse_delta_candidate(&trimmed[start..end]) {
            CandidateParse::ValidKeyed(delta) => return Ok(delta),
            CandidateParse::BareEmptyObject => saw_bare_empty_object = true,
            CandidateParse::Invalid => {}
        }
    }

    if saw_bare_empty_object {
        return Ok(DistillDelta::default());
    }

    Err(WatcherError::Distill(format!(
        "failed to extract valid DistillDelta JSON from model response: {}",
        truncate_chars(trimmed, 200)
    )))
}

enum CandidateParse {
    ValidKeyed(DistillDelta),
    BareEmptyObject,
    Invalid,
}

fn try_parse_delta_candidate(candidate: &str) -> CandidateParse {
    let Ok(Value::Object(map)) = serde_json::from_str::<Value>(candidate) else {
        return CandidateParse::Invalid;
    };
    if map.is_empty() {
        return CandidateParse::BareEmptyObject;
    }
    let has_schema_key = DELTA_SCHEMA_KEYS.iter().any(|k| map.contains_key(*k));
    if !has_schema_key {
        return CandidateParse::Invalid;
    }
    match serde_json::from_value::<DistillDelta>(Value::Object(map)) {
        Ok(delta) => CandidateParse::ValidKeyed(delta),
        Err(_) => CandidateParse::Invalid,
    }
}

fn extract_markdown_fenced_blocks(input: &str) -> Vec<&str> {
    let mut blocks = Vec::new();
    let mut rest = input;
    while let Some(open_pos) = rest.find("```") {
        let after_open = &rest[open_pos + 3..];
        let body_start = match after_open.find('\n') {
            Some(nl) => &after_open[nl + 1..],
            None => break,
        };
        match body_start.find("```") {
            Some(close_pos) => {
                blocks.push(&body_start[..close_pos]);
                rest = &body_start[close_pos + 3..];
            }
            None => {
                blocks.push(body_start);
                break;
            }
        }
    }
    blocks
}

const MAX_BRACE_STACK_DEPTH: usize = 4_096;
const MAX_JSON_CANDIDATES: usize = 64;

/// Single-pass `O(N)` extractor for balanced `{ ... }` slices containing at least one
/// `DistillDelta` schema key (plus detection of bare `{}`).
///
/// Handles:
/// - Adversarial `"{" * 2_000_000` floods in linear time and constant `<= 32 KiB` stack memory.
/// - Nested JSON deltas wrapped inside outer prose braces (`Result { draft: {"nodes_to_upsert":[...]} }`).
/// - Unmatched `{` or stray quotes in preceding prose via bounded schema-key anchor fallback.
fn extract_balanced_json_candidates(input: &str) -> (Vec<(usize, usize)>, bool) {
    let mut schema_key_positions = Vec::new();
    for key in DELTA_SCHEMA_KEYS {
        let needle = format!("\"{key}\"");
        for (pos, _) in input.match_indices(&needle) {
            schema_key_positions.push(pos);
        }
    }
    schema_key_positions.sort_unstable();

    let mut stack: Vec<usize> = Vec::new();
    let mut overflow_depth: usize = 0;
    let mut in_string = false;
    let mut escaped = false;
    let mut saw_bare_empty = false;
    let mut candidates: Vec<(usize, usize)> = Vec::new();

    for (idx, ch) in input.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }

        match ch {
            '"' if !stack.is_empty() || overflow_depth > 0 => {
                in_string = true;
            }
            '{' => {
                if stack.len() < MAX_BRACE_STACK_DEPTH {
                    stack.push(idx);
                } else {
                    overflow_depth = overflow_depth.saturating_add(1);
                }
            }
            '}' => {
                if overflow_depth > 0 {
                    overflow_depth -= 1;
                } else if let Some(start) = stack.pop() {
                    let end = idx + ch.len_utf8();
                    let inner_len = idx.saturating_sub(start + 1);
                    if !saw_bare_empty
                        && stack.is_empty()
                        && inner_len <= 64
                        && input[start + 1..idx].trim().is_empty()
                    {
                        saw_bare_empty = true;
                    } else if span_contains_schema_key(&schema_key_positions, start, end)
                        && candidates.len() < MAX_JSON_CANDIDATES
                    {
                        candidates.push((start, end));
                    }
                }
            }
            _ => {}
        }
    }

    // Bounded O(N) fallback when a stray unclosed quote in earlier prose masked the real JSON:
    // anchor from the nearest `{` preceding each of the first few schema keys.
    if candidates.is_empty() && !schema_key_positions.is_empty() {
        let mut tried_starts = HashSet::new();
        for &key_pos in schema_key_positions.iter().take(4) {
            if let Some(start) = input[..key_pos].rfind('{') {
                if tried_starts.insert(start) {
                    if let Some(end) = find_matching_brace_end(input, start) {
                        if end > key_pos {
                            candidates.push((start, end));
                        }
                    }
                }
            }
        }
    }

    // Try inner-to-outer or smallest-valid keyed JSON first? Wait: if an outer prose
    // wrapper `Result { draft: {"nodes_to_upsert": [...]} }` contains the real delta,
    // trying inner (smaller) spans first matches `{"nodes_to_upsert": [...]}` immediately
    // BEFORE trying the non-JSON outer wrapper, while a real delta's nested objects
    // (`{"kind": ...}`) don't contain schema keys so they aren't in `candidates` at all!
    candidates.sort_by_key(|&(s, e)| e.saturating_sub(s));
    (candidates, saw_bare_empty)
}

fn span_contains_schema_key(sorted_positions: &[usize], start: usize, end: usize) -> bool {
    let idx = sorted_positions.partition_point(|&pos| pos < start);
    sorted_positions.get(idx).is_some_and(|&pos| pos < end)
}

fn find_matching_brace_end(input: &str, start: usize) -> Option<usize> {
    let mut depth: usize = 0;
    let mut in_string = false;
    let mut escaped = false;

    for (rel_idx, ch) in input[start..].char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }

        match ch {
            '"' => {
                in_string = true;
            }
            '{' => {
                depth += 1;
            }
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(start + rel_idx + ch.len_utf8());
                }
            }
            _ => {}
        }
    }
    None
}

fn split_url_query(url: &str) -> (&str, Option<&str>) {
    let trimmed = url.trim();
    match trimmed.split_once('?') {
        Some((base, q)) => (base.trim_end_matches('/'), Some(q)),
        None => (trimmed.trim_end_matches('/'), None),
    }
}

fn reattach_query(base: String, query: Option<&str>) -> String {
    match query {
        Some(q) if !q.is_empty() => format!("{base}?{q}"),
        _ => base,
    }
}

/// Normalize an OpenAI-compatible endpoint URL (preserving query parameters such as
/// Azure `api-version`).
pub fn build_openai_url(base_url: &str) -> String {
    let (base, query) = split_url_query(base_url);
    let path = if base.ends_with("/chat/completions") {
        base.to_string()
    } else {
        format!("{base}/chat/completions")
    };
    reattach_query(path, query)
}

/// Normalize a Gemini `:generateContent` endpoint URL (trimming `model`, avoiding
/// `models/models/...` duplication, and preserving query parameters).
pub fn build_gemini_url(base_url: &str, model: &str) -> String {
    let (base, query) = split_url_query(base_url);
    let clean_model = model.trim().trim_start_matches('/');
    let clean_model = clean_model.strip_prefix("models/").unwrap_or(clean_model);

    let path = if base.contains(":generateContent") {
        base.to_string()
    } else if base.ends_with("/models") {
        format!("{base}/{clean_model}:generateContent")
    } else {
        format!("{base}/models/{clean_model}:generateContent")
    };
    reattach_query(path, query)
}

/// Normalize an Ollama `/api/chat` endpoint URL (preventing `/api/api/chat` and
/// rewriting `/api/generate` to `/api/chat` to match the chat `messages` payload).
pub fn build_ollama_url(base_url: &str) -> String {
    let (base, query) = split_url_query(base_url);
    let path = if base.ends_with("/api/chat") {
        base.to_string()
    } else if let Some(prefix) = base.strip_suffix("/api/generate") {
        format!("{prefix}/api/chat")
    } else if base.ends_with("/api") {
        format!("{base}/chat")
    } else {
        format!("{base}/api/chat")
    };
    reattach_query(path, query)
}

fn extract_openai_response_text(resp_body: &str) -> Result<String> {
    let v: Value = serde_json::from_str(resp_body)?;
    let content = v
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .ok_or_else(|| {
            WatcherError::Distill(
                "OpenAI-compatible response missing choices[0].message.content".to_string(),
            )
        })?;

    if let Some(s) = content.as_str() {
        return Ok(s.to_string());
    }
    if let Some(arr) = content.as_array() {
        let joined: String = arr
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        if !joined.is_empty() {
            return Ok(joined);
        }
    }
    Err(WatcherError::Distill(
        "OpenAI-compatible response content was neither string nor text parts".to_string(),
    ))
}

fn extract_gemini_response_text(resp_body: &str) -> Result<String> {
    let v: Value = serde_json::from_str(resp_body)?;
    let parts = v
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("content"))
        .and_then(|content| content.get("parts"))
        .and_then(Value::as_array)
        .ok_or_else(|| {
            WatcherError::Distill(
                "Gemini response missing candidates[0].content.parts".to_string(),
            )
        })?;

    // Strictly extract non-thought text parts (`"thought": true` internal reasoning
    // drafts must never fall through and mutate the reasoning graph).
    let non_thought: Vec<&str> = parts
        .iter()
        .filter(|p| p.get("thought").and_then(Value::as_bool) != Some(true))
        .filter_map(|p| p.get("text").and_then(Value::as_str))
        .filter(|s| !s.trim().is_empty())
        .collect();

    if non_thought.is_empty() {
        return Err(WatcherError::Distill(
            "Gemini response contained no non-thought text parts".to_string(),
        ));
    }
    Ok(non_thought.join("\n"))
}

fn extract_ollama_response_text(resp_body: &str) -> Result<String> {
    let v: Value = serde_json::from_str(resp_body)?;
    if let Some(s) = v
        .get("message")
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
    {
        return Ok(s.to_string());
    }
    if let Some(s) = v.get("response").and_then(Value::as_str) {
        return Ok(s.to_string());
    }
    Err(WatcherError::Distill(
        "Ollama response missing message.content / response".to_string(),
    ))
}

fn single_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => format!("{}…", &s[..idx]),
        None => s.to_string(),
    }
}

/// Keep the trailing `max_chars` characters on valid UTF-8 boundaries so the
/// most recent turn content is always preserved.
fn truncate_tail_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let total_chars = s.chars().count();
    if total_chars <= max_chars {
        return s.to_string();
    }
    let skip = total_chars - max_chars;
    match s.char_indices().nth(skip) {
        Some((idx, _)) => format!("…{}", &s[idx..]),
        None => s.to_string(),
    }
}
