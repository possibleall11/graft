//! `graft-watcher` — Incremental JSONL log tailer and exact `input_tokens`
//! parser across Antigravity, Codex, and Claude Code transcripts, with
//! debounced asynchronous extraction respecting the Human Authority Lock.

use std::fmt;

use graft_core::ToolKind;

pub mod distiller;
pub mod error;
pub mod parsers;
pub mod translator;
pub mod watcher;

/// Supported coding agent transcript sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentSource {
    Antigravity,
    Codex,
    ClaudeCode,
}

impl AgentSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Antigravity => "antigravity",
            Self::Codex => "codex",
            Self::ClaudeCode => "claude_code",
        }
    }

    pub fn from_tool_kind(tool: ToolKind) -> Option<Self> {
        match tool {
            ToolKind::Antigravity => Some(Self::Antigravity),
            ToolKind::Codex => Some(Self::Codex),
            ToolKind::Claude => Some(Self::ClaudeCode),
            ToolKind::Human => None,
        }
    }
}

impl From<AgentSource> for ToolKind {
    fn from(source: AgentSource) -> Self {
        match source {
            AgentSource::Antigravity => ToolKind::Antigravity,
            AgentSource::Codex => ToolKind::Codex,
            AgentSource::ClaudeCode => ToolKind::Claude,
        }
    }
}

impl fmt::Display for AgentSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Crate semantic version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub use distiller::{
    apply_distill_delta, build_gemini_url, build_ollama_url, build_openai_url, build_system_prompt,
    build_system_prompt_with_routing, build_user_prompt, build_user_prompt_with_language,
    build_user_prompt_with_routing, detect_cli_binary, detect_local_cli_distillers,
    detect_system_language, distill_session_backfill, parse_distill_delta_json,
    resolve_display_language, ActiveTopicSummary, CliDistillerStatus, DebouncedDistiller,
    DistillAcceptanceOp, DistillApplyStats, DistillBatch, DistillBatchOutcome, DistillDelta,
    DistillEdgeOp, DistillNodeOp, DistillRejectionOp, Distiller, DistillerConfig,
    DistillerProvider, TopicRouteAction, TopicRouteDecision, DEFAULT_CLI_DISTILL_TIMEOUT_MS,
    DEFAULT_DISTILL_DEBOUNCE_MS, DEFAULT_DISTILL_TIMEOUT_MS, DEFAULT_MAX_DELTA_CHARS,
    DEFAULT_MAX_TURNS_PER_BATCH, INTERNAL_DISTILL_SENTINEL, MAX_CLI_DISTILL_TIMEOUT_MS,
    MAX_HTTP_RESPONSE_BYTES,
};
pub use error::{Result, WatcherError};
pub use parsers::{
    compute_session_status, extract_antigravity_session_id, infer_context_limit,
    is_ephemeral_codex_cwd, is_transcript_file, parse_transcript_incremental,
    parse_transcript_incremental_with_limit, strip_user_request_tags, CwdProvenance,
    IncrementalCursor, ParsedTranscriptDelta, SessionHealthStatus, TokenTelemetry, TurnRecord,
    TurnRole, DEFAULT_ANTIGRAVITY_CONTEXT_LIMIT, DEFAULT_BLOAT_THRESHOLD,
    DEFAULT_CLAUDE_CONTEXT_LIMIT, DEFAULT_CODEX_CONTEXT_LIMIT, MAX_JSONL_LINE_BYTES,
};
pub use translator::{
    is_text_already_in_language, translate_topic_nodes, TranslateStats, MAX_TRANSLATE_BATCH_CHARS,
    MAX_TRANSLATE_BATCH_NODES,
};
pub use watcher::{
    default_watch_roots, load_session_meta, save_session_meta, DistillCompletedEvent,
    DistillErrorEvent, PersistedSessionMeta, SessionSnapshot, SessionWatcher, TurnDeltaEvent,
    WatchRoot, WatcherConfig, WatcherEvent, DEFAULT_EVENT_CHANNEL_CAPACITY,
    DEFAULT_FALLBACK_SCAN_MS,
};
