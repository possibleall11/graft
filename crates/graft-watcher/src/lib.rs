//! `graft-watcher` — Incremental JSONL log tailer and exact `input_tokens`
//! parser across Antigravity, Codex, and Claude Code transcripts, with
//! debounced asynchronous extraction respecting the Human Authority Lock.

/// Supported coding agent transcript sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentSource {
    Antigravity,
    Codex,
    ClaudeCode,
}

/// Crate semantic version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
