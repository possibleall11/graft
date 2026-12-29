//! Real-format incremental JSONL transcript parsers for Antigravity, Codex,
//! and Claude Code.
//!
//! Guarantees across all three formats:
//! - Exact prompt token telemetry (`input_tokens`, `cached_tokens`, `output_tokens`,
//!   `total_tokens`, and `context_limit` when available).
//! - Partial/incomplete trailing line safety: `byte_offset` only advances through
//!   the last complete `\n`, preventing half-written JSON lines from being lost
//!   or misparsed during in-flight writes.
//! - Bounded per-line memory reads (`MAX_JSONL_LINE_BYTES = 4 MiB`): oversized
//!   lines are drained safely in constant memory and counted as malformed without
//!   blowing RAM or losing stream sync.
//! - Malformed individual line resilience: invalid JSON or unexpected records are
//!   logged with `tracing::warn!` and skipped without crashing.
//! - Log rotation / truncation recovery: when `file_len < cursor.byte_offset`,
//!   the cursor resets cleanly to `0` and `was_truncated` is reported.

use std::fs::File;
use std::io::{BufRead, BufReader, ErrorKind, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::warn;

use crate::error::Result;
use crate::AgentSource;

/// Default bloat warning ratio (`input_tokens / context_limit >= 0.45`).
pub const DEFAULT_BLOAT_THRESHOLD: f64 = 0.45;

/// Default context window limit for Antigravity sessions when not reported inline.
pub const DEFAULT_ANTIGRAVITY_CONTEXT_LIMIT: u64 = 200_000;

/// Default context window limit for Codex sessions when `model_context_window` is absent.
pub const DEFAULT_CODEX_CONTEXT_LIMIT: u64 = 258_400;

/// Default context window limit for Claude Code sessions when not reported inline.
pub const DEFAULT_CLAUDE_CONTEXT_LIMIT: u64 = 200_000;

/// Maximum buffered byte length of a single JSONL line before draining safely (4 MiB).
pub const MAX_JSONL_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum prefix byte window scanned when checking an Antigravity transcript
/// at `cursor.byte_offset > 0` for background subagent / Swarm worker origin (16 MiB).
const MAX_SUBAGENT_PREFIX_SCAN_BYTES: u64 = 16 * 1024 * 1024;

/// Sentinel marker prepended to prompts issued by Graft's own CLI-backed distillers
/// so `SessionWatcher` completely ignores those internal transcripts and can never
/// trigger an infinite distillation feedback loop.
pub const INTERNAL_DISTILL_SENTINEL: &str = "[GRAFT_INTERNAL_DISTILL_TURN]";

/// Conversational role extracted from a transcript line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnRole {
    User,
    Assistant,
}

/// A single extracted user or assistant conversational turn delta.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnRecord {
    pub role: TurnRole,
    pub text: String,
    pub thinking: Option<String>,
    pub timestamp: Option<String>,
    pub model: Option<String>,
    pub line_number: u64,
}

/// Exact token telemetry extracted from a transcript line.
///
/// Across all three tools, `input_tokens` represents the **effective full prompt
/// context size** for the latest model turn (so bloat ratios are directly
/// comparable across Antigravity, Codex, and Claude Code):
/// - **Antigravity**: `raw_input_tokens + cache_read_tokens` (because Antigravity
///   logs uncached prompt delta in `input_tokens` and cached prompt prefix in
///   `cache_read_tokens`).
/// - **Codex**: `last_token_usage.input_tokens` (never cumulative `total_token_usage`),
///   which already includes `cached_input_tokens`.
/// - **Claude Code**: `message.usage.input_tokens + cache_read_input_tokens +
///   cache_creation_input_tokens`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenTelemetry {
    /// Effective full prompt input tokens (including cached prefix tokens).
    pub input_tokens: u64,
    /// Uncached input tokens billed/processed fresh on the latest turn.
    pub uncached_input_tokens: u64,
    /// Cached input tokens read from prompt cache.
    pub cached_tokens: u64,
    /// Cache creation/write input tokens (Claude Code / Codex).
    pub cache_creation_tokens: u64,
    /// Output tokens generated on the latest turn.
    pub output_tokens: u64,
    /// Total tokens for the latest turn (`input_tokens + output_tokens` or exact reported total).
    pub total_tokens: u64,
    /// Exact model context window reported by the agent (e.g. Codex `model_context_window`).
    pub context_limit: Option<u64>,
    /// Model identifier reported on this turn, if any.
    pub model: Option<String>,
}

/// Session context health status derived from `input_tokens / context_limit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionHealthStatus {
    Active,
    Bloated,
}

impl SessionHealthStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Bloated => "bloated",
        }
    }
}

/// Compute `active` vs `bloated` health status given `input_tokens`, `context_limit`,
/// and `bloat_threshold` (default `0.45`).
pub fn compute_session_status(
    input_tokens: u64,
    context_limit: u64,
    bloat_threshold: f64,
) -> SessionHealthStatus {
    if context_limit == 0 || !bloat_threshold.is_finite() || bloat_threshold <= 0.0 {
        return SessionHealthStatus::Active;
    }
    let ratio = (input_tokens as f64) / (context_limit as f64);
    if ratio >= bloat_threshold {
        SessionHealthStatus::Bloated
    } else {
        SessionHealthStatus::Active
    }
}

/// Infer a sensible default context window limit when a transcript does not report
/// `model_context_window` explicitly.
pub fn infer_context_limit(source: AgentSource, model: Option<&str>) -> u64 {
    if let Some(m) = model {
        let lower = m.to_ascii_lowercase();
        if lower.contains("1m") {
            return 1_000_000;
        }
        if lower.contains("128k") {
            return 128_000;
        }
    }
    match source {
        AgentSource::Antigravity => DEFAULT_ANTIGRAVITY_CONTEXT_LIMIT,
        AgentSource::Codex => DEFAULT_CODEX_CONTEXT_LIMIT,
        AgentSource::ClaudeCode => DEFAULT_CLAUDE_CONTEXT_LIMIT,
    }
}

/// Persisted incremental cursor for tailing a JSONL transcript file.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IncrementalCursor {
    pub byte_offset: u64,
    pub line_cursor: u64,
}

/// Provenance / confidence strength of a session's resolved workspace (`cwd`).
///
/// Ordered strictly from weakest to strongest so weaker heuristics (such as
/// prose path mentions) can never hijack a workspace established by a stronger
/// signal or an explicit `session_workspace_map` binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CwdProvenance {
    Fallback = 1,
    Prose = 2,
    ToolCall = 3,
    Explicit = 4,
    Mapped = 5,
}

/// Result of incrementally parsing newly completed lines from a transcript file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedTranscriptDelta {
    pub source: AgentSource,
    pub log_path: PathBuf,
    pub external_session_id: Option<String>,
    pub cwd: Option<String>,
    #[serde(default)]
    pub cwd_provenance: Option<CwdProvenance>,
    pub model: Option<String>,
    pub latest_telemetry: Option<TokenTelemetry>,
    pub context_limit_hint: Option<u64>,
    pub turns: Vec<TurnRecord>,
    /// Ending file byte offset of each corresponding entry in `turns`.
    #[serde(default)]
    pub turn_end_offsets: Vec<u64>,
    pub new_byte_offset: u64,
    pub new_line_cursor: u64,
    pub file_len: u64,
    pub was_truncated: bool,
    pub malformed_lines: usize,
    pub partial_trailing_bytes: usize,
    pub last_event_at: Option<String>,
    /// `true` when any record in this delta contains [`INTERNAL_DISTILL_SENTINEL`],
    /// signaling an internal Graft distillation conversation that `SessionWatcher`
    /// must completely ignore.
    #[serde(default)]
    pub is_internal_distill: bool,
    /// `true` when an Antigravity transcript belongs to a background subagent or
    /// Swarm worker (`step_index: 0` is `SYSTEM_MESSAGE` / non-user source and zero
    /// `USER_EXPLICIT` `USER_INPUT` turns exist in the transcript so far).
    #[serde(default)]
    pub is_subagent: bool,
}

impl ParsedTranscriptDelta {
    /// Return only the turns whose line ended strictly after `byte_offset`.
    pub fn turns_after_offset(&self, byte_offset: u64) -> Vec<TurnRecord> {
        self.turns
            .iter()
            .zip(self.turn_end_offsets.iter())
            .filter_map(|(turn, &end_off)| {
                if end_off > byte_offset {
                    Some(turn.clone())
                } else {
                    None
                }
            })
            .collect()
    }

    fn set_cwd(&mut self, cwd: String, provenance: CwdProvenance) {
        let should_replace = match self.cwd_provenance {
            None => true,
            Some(existing) => {
                provenance > existing
                    || (provenance == CwdProvenance::Explicit
                        && existing == CwdProvenance::Explicit)
            }
        };
        if should_replace {
            self.cwd = Some(cwd);
            self.cwd_provenance = Some(provenance);
        }
    }

    fn push_turn(&mut self, turn: TurnRecord, line_end_offset: u64) {
        self.turns.push(turn);
        self.turn_end_offsets.push(line_end_offset);
    }
}

/// Returns `true` if `path` matches the expected transcript path convention
/// for `source`.
///
/// - **Antigravity**: strictly `.../.system_generated/logs/transcript.jsonl`
///   (excluding `transcript_full.jsonl` and stray `scratch/transcript.jsonl`).
/// - **Codex**: `rollout-*.jsonl`.
/// - **Claude Code**: `*.jsonl` excluding `subagents/` sidechain directories and
///   `agent-*.jsonl` sidechain logs.
pub fn is_transcript_file(source: AgentSource, path: &Path) -> bool {
    let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if file_name.starts_with('.') {
        return false;
    }
    match source {
        AgentSource::Antigravity => {
            if file_name != "transcript.jsonl" {
                return false;
            }
            let parent_name = path
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str());
            let grandparent_name = path
                .parent()
                .and_then(|p| p.parent())
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str());
            matches!((grandparent_name, parent_name), (Some(".system_generated"), Some("logs")))
        }
        AgentSource::Codex => file_name.starts_with("rollout-") && file_name.ends_with(".jsonl"),
        AgentSource::ClaudeCode => {
            if !file_name.ends_with(".jsonl") || file_name.starts_with("agent-") {
                return false;
            }
            !path.components().any(|c| {
                matches!(c, Component::Normal(seg) if seg == "subagents")
            })
        }
    }
}

/// Extract the Antigravity conversation ID (`<conv-id>`) from a path of the form
/// `.../<conv-id>/.system_generated/logs/transcript.jsonl` (with clean fallbacks).
pub fn extract_antigravity_session_id(path: &Path) -> Option<String> {
    let components: Vec<String> = path
        .components()
        .filter_map(|c| c.as_os_str().to_str().map(String::from))
        .collect();

    // Primary pattern: `<conv-id>/.system_generated/logs/transcript.jsonl`
    if components.len() >= 4
        && components[components.len() - 1] == "transcript.jsonl"
        && components[components.len() - 2] == "logs"
        && components[components.len() - 3] == ".system_generated"
    {
        let conv_id = &components[components.len() - 4];
        if !conv_id.is_empty() && conv_id != "brain" {
            return Some(conv_id.clone());
        }
    }

    // Secondary pattern: `.../brain/<conv-id>/...`
    if let Some(brain_idx) = components.iter().position(|c| c == "brain") {
        if let Some(conv_id) = components.get(brain_idx + 1) {
            if !conv_id.is_empty() && !conv_id.starts_with('.') && conv_id != "transcript.jsonl" {
                return Some(conv_id.clone());
            }
        }
    }

    // Fallback: immediate non-internal parent directory name.
    path.parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty() && *n != "logs" && *n != ".system_generated")
        .map(String::from)
}

/// Strip `<USER_REQUEST>` / `</USER_REQUEST>` wrapper tags from Antigravity `USER_INPUT` content.
pub fn strip_user_request_tags(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    if let Some(start_idx) = trimmed.find("<USER_REQUEST>") {
        let after_open = &trimmed[start_idx + "<USER_REQUEST>".len()..];
        let before_open = trimmed[..start_idx].trim();

        if let Some(end_rel) = after_open.rfind("</USER_REQUEST>") {
            let inner = after_open[..end_rel].trim();
            let after_close = after_open[end_rel + "</USER_REQUEST>".len()..].trim();
            let mut parts = Vec::new();
            if !before_open.is_empty() {
                parts.push(before_open);
            }
            if !inner.is_empty() {
                parts.push(inner);
            }
            if !after_close.is_empty() {
                parts.push(after_close);
            }
            return parts.join("\n");
        }

        let inner = after_open.trim();
        if before_open.is_empty() {
            return inner.to_string();
        }
        if inner.is_empty() {
            return before_open.to_string();
        }
        return format!("{before_open}\n{inner}");
    }

    trimmed.replace("</USER_REQUEST>", "").trim().to_string()
}

/// Incrementally read and parse all newly completed JSONL lines from `path` starting
/// at `cursor`, using the default [`MAX_JSONL_LINE_BYTES`] per-line memory bound.
pub fn parse_transcript_incremental(
    source: AgentSource,
    path: &Path,
    cursor: IncrementalCursor,
) -> Result<ParsedTranscriptDelta> {
    parse_transcript_incremental_with_limit(source, path, cursor, MAX_JSONL_LINE_BYTES)
}

/// Incrementally read and parse newly completed JSONL lines from `path` starting
/// at `cursor`, capping any single buffered line at `max_line_bytes`.
///
/// - If `file_len < cursor.byte_offset`, resets to `0` (`was_truncated = true`).
/// - Only advances `new_byte_offset` and `new_line_cursor` through lines terminated
///   by `\n` (in-flight partial trailing writes leave `partial_trailing_bytes > 0`
///   and do not advance the cursor).
/// - Oversized lines exceeding `max_line_bytes` are drained safely in fixed memory
///   until `\n` (counted as `malformed_lines`, cursor advances cleanly) or EOF
///   (treated as partial trailing line without advancing cursor).
/// - Malformed lines are logged via `tracing::warn!` and skipped.
pub fn parse_transcript_incremental_with_limit(
    source: AgentSource,
    path: &Path,
    cursor: IncrementalCursor,
    max_line_bytes: usize,
) -> Result<ParsedTranscriptDelta> {
    let mut file = File::open(path)?;
    let initial_file_len = file.metadata()?.len();

    let (start_offset, mut line_cursor, was_truncated) = if initial_file_len < cursor.byte_offset {
        (0_u64, 0_u64, true)
    } else {
        (cursor.byte_offset, cursor.line_cursor, false)
    };
    let mut pos = start_offset;

    let mut delta = ParsedTranscriptDelta {
        source,
        log_path: path.to_path_buf(),
        external_session_id: match source {
            AgentSource::Antigravity => extract_antigravity_session_id(path),
            AgentSource::ClaudeCode => path
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .map(String::from),
            AgentSource::Codex => None,
        },
        cwd: None,
        cwd_provenance: None,
        model: None,
        latest_telemetry: None,
        context_limit_hint: None,
        turns: Vec::new(),
        turn_end_offsets: Vec::new(),
        new_byte_offset: pos,
        new_line_cursor: line_cursor,
        file_len: initial_file_len,
        was_truncated,
        malformed_lines: 0,
        partial_trailing_bytes: 0,
        last_event_at: None,
        is_internal_distill: false,
        is_subagent: false,
    };

    if initial_file_len == pos {
        if source == AgentSource::Antigravity
            && pos > 0
            && is_antigravity_subagent_prefix(path, pos, max_line_bytes)?
        {
            delta.is_subagent = true;
        }
        return Ok(delta);
    }

    file.seek(SeekFrom::Start(pos))?;
    let mut reader = BufReader::new(file);
    let mut buf = Vec::with_capacity(4096.min(max_line_bytes.max(64)));
    let mut saw_ag_explicit_user = false;
    let mut saw_ag_first_valid_record = false;
    let mut saw_ag_step0 = false;
    let mut ag_started_as_subagent = false;

    loop {
        match read_bounded_line(&mut reader, &mut buf, max_line_bytes)? {
            BoundedLineRead::Eof => break,
            BoundedLineRead::Incomplete(bytes_seen) => {
                delta.partial_trailing_bytes = bytes_seen.min(usize::MAX as u64) as usize;
                break;
            }
            BoundedLineRead::TooLongComplete(bytes_consumed) => {
                pos = pos.saturating_add(bytes_consumed);
                line_cursor = line_cursor.saturating_add(1);
                delta.malformed_lines += 1;
                warn!(
                    path = %path.display(),
                    line = line_cursor,
                    bytes = bytes_consumed,
                    limit = max_line_bytes,
                    "skipping oversized JSONL line exceeding memory limit"
                );
                continue;
            }
            BoundedLineRead::Complete(bytes_consumed) => {
                pos = pos.saturating_add(bytes_consumed);
                line_cursor = line_cursor.saturating_add(1);

                let line_text = match std::str::from_utf8(&buf) {
                    Ok(s) => s.trim_end_matches(['\r', '\n']).trim(),
                    Err(err) => {
                        delta.malformed_lines += 1;
                        warn!(
                            path = %path.display(),
                            line = line_cursor,
                            error = %err,
                            "skipping non-UTF-8 JSONL line"
                        );
                        continue;
                    }
                };

                if line_text.is_empty() {
                    continue;
                }

                let value: Value = match serde_json::from_str(line_text) {
                    Ok(v) => v,
                    Err(err) => {
                        delta.malformed_lines += 1;
                        warn!(
                            path = %path.display(),
                            line = line_cursor,
                            error = %err,
                            "skipping malformed JSONL line"
                        );
                        continue;
                    }
                };

                match source {
                    AgentSource::Antigravity => {
                        if let Some(obj) = value.as_object() {
                            if is_antigravity_explicit_user_input(obj) {
                                saw_ag_explicit_user = true;
                            }
                            if start_offset == 0 {
                                let is_step0 =
                                    obj.get("step_index").and_then(Value::as_u64) == Some(0);
                                if !saw_ag_first_valid_record {
                                    saw_ag_first_valid_record = true;
                                    if is_step0 {
                                        saw_ag_step0 = true;
                                    }
                                    ag_started_as_subagent = is_antigravity_subagent_step0(obj);
                                } else if !ag_started_as_subagent && !saw_ag_step0 && is_step0 {
                                    saw_ag_step0 = true;
                                    ag_started_as_subagent = is_antigravity_subagent_step0(obj);
                                }
                            }
                        }
                        parse_antigravity_record(&value, line_cursor, pos, &mut delta)
                    }
                    AgentSource::Codex => parse_codex_record(&value, line_cursor, pos, &mut delta),
                    AgentSource::ClaudeCode => {
                        parse_claude_record(&value, line_cursor, pos, &mut delta)
                    }
                }
            }
        }
    }

    delta.new_byte_offset = pos;
    delta.new_line_cursor = line_cursor;
    delta.file_len = delta
        .file_len
        .max(pos.saturating_add(delta.partial_trailing_bytes as u64));

    // Antigravity background subagent / Swarm worker detection:
    // Real user interactive conversations contain `USER_EXPLICIT` `USER_INPUT` turns,
    // whereas background Swarm workers start at `step_index: 0` with `SYSTEM_MESSAGE` /
    // non-user source and contain zero `USER_EXPLICIT` turns.
    if source == AgentSource::Antigravity && !saw_ag_explicit_user {
        if start_offset == 0 {
            if ag_started_as_subagent {
                delta.is_subagent = true;
            }
        } else if is_antigravity_subagent_prefix(path, start_offset, max_line_bytes)? {
            delta.is_subagent = true;
        }
    }

    // Precise Turn-0 sentinel check: flag `is_internal_distill` ONLY when the
    // transcript's very first non-boilerplate user message starts with
    // `INTERNAL_DISTILL_SENTINEL`. Never trigger on assistant output, thinking,
    // SYSTEM_MESSAGE, or later turns that mention the sentinel in prose.
    if let Some(first_user_turn) = delta.turns.iter().find(|t| t.role == TurnRole::User) {
        if first_user_turn
            .text
            .trim_start()
            .starts_with(INTERNAL_DISTILL_SENTINEL)
            && (start_offset == 0
                || !has_prior_user_turn_before(source, path, start_offset, max_line_bytes)?)
        {
            delta.is_internal_distill = true;
        }
    }

    Ok(delta)
}

/// Inspect `0..prefix_end_offset` of `path` to determine whether any non-boilerplate
/// user turn occurred prior to `prefix_end_offset`. Stops immediately upon finding
/// the first user turn so normal conversations return `true` in O(1) lines.
fn has_prior_user_turn_before(
    source: AgentSource,
    path: &Path,
    prefix_end_offset: u64,
    max_line_bytes: usize,
) -> Result<bool> {
    use std::io::Read;

    if prefix_end_offset == 0 {
        return Ok(false);
    }
    let file = File::open(path)?;
    let limited = file.take(prefix_end_offset);
    let mut reader = BufReader::new(limited);
    let mut buf = Vec::with_capacity(4096.min(max_line_bytes.max(64)));

    let mut probe = ParsedTranscriptDelta {
        source,
        log_path: path.to_path_buf(),
        external_session_id: None,
        cwd: None,
        cwd_provenance: None,
        model: None,
        latest_telemetry: None,
        context_limit_hint: None,
        turns: Vec::new(),
        turn_end_offsets: Vec::new(),
        new_byte_offset: 0,
        new_line_cursor: 0,
        file_len: prefix_end_offset,
        was_truncated: false,
        malformed_lines: 0,
        partial_trailing_bytes: 0,
        last_event_at: None,
        is_internal_distill: false,
        is_subagent: false,
    };

    let mut line_num: u64 = 0;
    let mut offset: u64 = 0;
    loop {
        match read_bounded_line(&mut reader, &mut buf, max_line_bytes)? {
            BoundedLineRead::Eof | BoundedLineRead::Incomplete(_) => break,
            BoundedLineRead::TooLongComplete(bytes) => {
                offset = offset.saturating_add(bytes);
                line_num = line_num.saturating_add(1);
                continue;
            }
            BoundedLineRead::Complete(bytes) => {
                offset = offset.saturating_add(bytes);
                line_num = line_num.saturating_add(1);

                let Ok(line_text) = std::str::from_utf8(&buf) else {
                    continue;
                };
                let trimmed = line_text.trim_end_matches(['\r', '\n']).trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
                    continue;
                };

                probe.turns.clear();
                probe.turn_end_offsets.clear();
                match source {
                    AgentSource::Antigravity => {
                        parse_antigravity_record(&value, line_num, offset, &mut probe)
                    }
                    AgentSource::Codex => parse_codex_record(&value, line_num, offset, &mut probe),
                    AgentSource::ClaudeCode => {
                        parse_claude_record(&value, line_num, offset, &mut probe)
                    }
                }
                if probe.turns.iter().any(|t| t.role == TurnRole::User) {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// Returns `true` when an Antigravity JSON record represents an explicit interactive user turn.
///
/// Real Antigravity logs carry `"source": "USER_EXPLICIT"` + `"type": "USER_INPUT"`.
/// Legacy/synthetic test fixtures that omit `"source"` on `"type": "USER_INPUT"` are also
/// treated as interactive user turns, while explicit non-user sources (e.g. `"SYSTEM"`) are not.
fn is_antigravity_explicit_user_input(obj: &serde_json::Map<String, Value>) -> bool {
    if obj.get("type").and_then(Value::as_str) != Some("USER_INPUT") {
        return false;
    }
    match obj.get("source").and_then(Value::as_str) {
        Some(src) => src == "USER_EXPLICIT",
        None => true,
    }
}

/// Returns `true` when the initial record of an Antigravity transcript indicates a
/// background subagent or Swarm worker origin:
/// - `step_index == 0` and NOT an explicit interactive user turn (covering `SYSTEM_MESSAGE`,
///   non-user `PLANNER_RESPONSE`/`TASK_BOUNDARY`, and non-explicit `USER_INPUT` such as
///   `source: "SYSTEM"` / `"USER_IMPLICIT"` / `"SUBAGENT"`, while preserving legacy
///   `source: None` `USER_INPUT` fixtures), OR
/// - explicit `source == "SYSTEM"` + `type == "SYSTEM_MESSAGE"` when `step_index` is omitted.
fn is_antigravity_subagent_step0(obj: &serde_json::Map<String, Value>) -> bool {
    if obj.get("step_index").and_then(Value::as_u64) == Some(0) {
        return !is_antigravity_explicit_user_input(obj);
    }
    let record_type = obj.get("type").and_then(Value::as_str).unwrap_or("");
    let source = obj.get("source").and_then(Value::as_str);
    source == Some("SYSTEM") && record_type == "SYSTEM_MESSAGE"
}

/// Perform a bounded prefix scan over `0..prefix_end_offset` of an Antigravity transcript
/// to check whether `step_index == 0` (or an initial `SYSTEM`+`SYSTEM_MESSAGE`) is a
/// subagent/system header AND zero `USER_EXPLICIT` `USER_INPUT` turns appear before
/// `prefix_end_offset`.
///
/// Mirrors the `start_offset == 0` state machine (including tolerating a non-`step_index`
/// header line before `step_index == 0`) while exiting in O(1) lines for normal user
/// conversations (`USER_EXPLICIT` or non-subagent `step_index == 0`).
fn is_antigravity_subagent_prefix(
    path: &Path,
    prefix_end_offset: u64,
    max_line_bytes: usize,
) -> Result<bool> {
    use std::io::Read;

    if prefix_end_offset == 0 {
        return Ok(false);
    }
    let scan_limit = prefix_end_offset.min(MAX_SUBAGENT_PREFIX_SCAN_BYTES);
    let file = File::open(path)?;
    let limited = file.take(scan_limit);
    let mut reader = BufReader::new(limited);
    let mut buf = Vec::with_capacity(4096.min(max_line_bytes.max(64)));

    let mut saw_first_valid = false;
    let mut saw_step0 = false;
    let mut started_as_subagent = false;

    loop {
        match read_bounded_line(&mut reader, &mut buf, max_line_bytes)? {
            BoundedLineRead::Eof | BoundedLineRead::Incomplete(_) => break,
            BoundedLineRead::TooLongComplete(_) => continue,
            BoundedLineRead::Complete(_) => {
                let Ok(line_text) = std::str::from_utf8(&buf) else {
                    continue;
                };
                let trimmed = line_text.trim_end_matches(['\r', '\n']).trim();
                if trimmed.is_empty() {
                    continue;
                }

                // Fast substring filters after line 0 so large tool/planner lines skip JSON
                // deserialization while preserving exact parity with `start_offset == 0`.
                if saw_first_valid {
                    if started_as_subagent {
                        if !trimmed.contains("USER_INPUT") {
                            continue;
                        }
                    } else if !trimmed.contains("USER_INPUT") && !trimmed.contains("step_index") {
                        continue;
                    }
                }

                let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(trimmed) else {
                    continue;
                };

                if is_antigravity_explicit_user_input(&obj) {
                    return Ok(false);
                }

                let is_step0 = obj.get("step_index").and_then(Value::as_u64) == Some(0);
                if !saw_first_valid {
                    saw_first_valid = true;
                    started_as_subagent = is_antigravity_subagent_step0(&obj);
                    if is_step0 {
                        saw_step0 = true;
                        if !started_as_subagent {
                            return Ok(false);
                        }
                    }
                } else if !started_as_subagent && !saw_step0 && is_step0 {
                    saw_step0 = true;
                    started_as_subagent = is_antigravity_subagent_step0(&obj);
                    if !started_as_subagent {
                        return Ok(false);
                    }
                }
            }
        }
    }

    Ok(started_as_subagent)
}

/// Check whether an entire Antigravity transcript file on disk is a background subagent
/// or Swarm worker transcript (bounded scan). Used during watcher hydration to clean up
/// pre-existing DB session rows from earlier versions.
pub(crate) fn is_antigravity_subagent_file(path: &Path) -> Result<bool> {
    let file_len = std::fs::metadata(path)?.len();
    if file_len == 0 {
        return Ok(false);
    }
    is_antigravity_subagent_prefix(path, file_len, MAX_JSONL_LINE_BYTES)
}

/// Incrementally scan newly appended bytes of a previously ignored Antigravity subagent
/// transcript starting at `cursor` to check whether any `USER_EXPLICIT` `USER_INPUT` turn
/// has appeared. Returns `(found_explicit_user, new_cursor, file_len)` in O(delta) time.
pub(crate) fn scan_antigravity_range_for_explicit_user(
    path: &Path,
    cursor: IncrementalCursor,
) -> Result<(bool, IncrementalCursor, u64)> {
    let mut file = File::open(path)?;
    let initial_len = file.metadata()?.len();
    if initial_len < cursor.byte_offset {
        // File truncated/rotated -> force re-evaluation from offset 0 by caller.
        return Ok((true, IncrementalCursor::default(), initial_len));
    }
    if initial_len == cursor.byte_offset {
        return Ok((false, cursor, initial_len));
    }

    file.seek(SeekFrom::Start(cursor.byte_offset))?;
    let mut reader = BufReader::new(file);
    let mut buf = Vec::with_capacity(4096);
    let mut pos = cursor.byte_offset;
    let mut line_cursor = cursor.line_cursor;
    let mut trailing_bytes: u64 = 0;

    loop {
        match read_bounded_line(&mut reader, &mut buf, MAX_JSONL_LINE_BYTES)? {
            BoundedLineRead::Eof => break,
            BoundedLineRead::Incomplete(bytes_seen) => {
                trailing_bytes = bytes_seen;
                break;
            }
            BoundedLineRead::TooLongComplete(bytes) => {
                pos = pos.saturating_add(bytes);
                line_cursor = line_cursor.saturating_add(1);
                continue;
            }
            BoundedLineRead::Complete(bytes) => {
                pos = pos.saturating_add(bytes);
                line_cursor = line_cursor.saturating_add(1);

                let Ok(line_text) = std::str::from_utf8(&buf) else {
                    continue;
                };
                let trimmed = line_text.trim_end_matches(['\r', '\n']).trim();
                if trimmed.is_empty() || !trimmed.contains("USER_INPUT") {
                    continue;
                }
                if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(trimmed) {
                    if is_antigravity_explicit_user_input(&obj) {
                        return Ok((
                            true,
                            IncrementalCursor {
                                byte_offset: pos,
                                line_cursor,
                            },
                            initial_len.max(pos),
                        ));
                    }
                }
            }
        }
    }

    Ok((
        false,
        IncrementalCursor {
            byte_offset: pos,
            line_cursor,
        },
        initial_len.max(pos.saturating_add(trailing_bytes)),
    ))
}

enum BoundedLineRead {
    Eof,
    Complete(u64),
    TooLongComplete(u64),
    Incomplete(u64),
}

/// Read up to `\n` from `reader` while strictly bounding in-memory buffering to `max_bytes`.
fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> std::io::Result<BoundedLineRead> {
    buf.clear();
    let mut total_read: u64 = 0;
    let mut overflowed = false;

    loop {
        let available = match reader.fill_buf() {
            Ok(slice) => slice,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        };

        if available.is_empty() {
            return if total_read == 0 {
                Ok(BoundedLineRead::Eof)
            } else {
                Ok(BoundedLineRead::Incomplete(total_read))
            };
        }

        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            let take = nl_pos + 1;
            total_read = total_read.saturating_add(take as u64);
            if !overflowed {
                if buf.len().saturating_add(take) <= max_bytes {
                    buf.extend_from_slice(&available[..take]);
                } else {
                    overflowed = true;
                    buf.clear();
                }
            }
            reader.consume(take);
            return if overflowed {
                Ok(BoundedLineRead::TooLongComplete(total_read))
            } else {
                Ok(BoundedLineRead::Complete(total_read))
            };
        }

        let len = available.len();
        total_read = total_read.saturating_add(len as u64);
        if !overflowed {
            if buf.len().saturating_add(len) <= max_bytes {
                buf.extend_from_slice(available);
            } else {
                overflowed = true;
                buf.clear();
            }
        }
        reader.consume(len);
    }
}

// =============================================================================
// Antigravity Parser (`transcript.jsonl`)
// =============================================================================

fn parse_antigravity_record(
    value: &Value,
    line_number: u64,
    line_end_offset: u64,
    delta: &mut ParsedTranscriptDelta,
) {
    let Some(obj) = value.as_object() else {
        delta.malformed_lines += 1;
        return;
    };

    let timestamp = extract_non_empty_str(obj.get("created_at"))
        .or_else(|| extract_non_empty_str(obj.get("timestamp")));
    if let Some(ref ts) = timestamp {
        delta.last_event_at = Some(ts.clone());
    }

    // Highest priority: explicit cwd/workspace JSON fields.
    for key in ["cwd", "workspace_path", "workspace_root"] {
        if let Some(raw_path) = extract_non_empty_str(obj.get(key)) {
            if let Some(ws) = normalize_candidate_workspace(&raw_path, false, false) {
                delta.set_cwd(ws, CwdProvenance::Explicit);
                break;
            }
        }
    }

    let record_type = obj.get("type").and_then(Value::as_str).unwrap_or("");
    match record_type {
        "USER_INPUT" => {
            let raw_content = extract_content_text(obj.get("content"));
            let cleaned = strip_user_request_tags(&raw_content);
            if delta.cwd.is_none() {
                if let Some(ws) = infer_workspace_from_text(&cleaned) {
                    delta.set_cwd(ws, CwdProvenance::Prose);
                }
            }
            if !cleaned.is_empty() {
                delta.push_turn(
                    TurnRecord {
                        role: TurnRole::User,
                        text: cleaned,
                        thinking: None,
                        timestamp,
                        model: None,
                        line_number,
                    },
                    line_end_offset,
                );
            }
        }
        "PLANNER_RESPONSE" => {
            let status_is_error = obj.get("status").and_then(Value::as_str).is_some_and(|s| {
                matches!(
                    s.to_ascii_uppercase().as_str(),
                    "ERROR" | "CANCELLED" | "CANCELED" | "FAILED"
                )
            });
            let has_error = obj.get("error").is_some_and(|v| !v.is_null())
                || obj.get("error_code").is_some_and(|v| !v.is_null())
                || status_is_error;

            let model = extract_non_empty_str(obj.get("model"))
                .filter(|m| !m.eq_ignore_ascii_case("<synthetic>"));
            if !has_error {
                if let Some(ref m) = model {
                    delta.model = Some(m.clone());
                }
            }

            let raw_input = obj.get("input_tokens").and_then(Value::as_u64);
            let cache_read = obj.get("cache_read_tokens").and_then(Value::as_u64);
            let output = obj.get("output_tokens").and_then(Value::as_u64);
            let context_limit = obj
                .get("model_context_window")
                .or_else(|| obj.get("context_limit"))
                .and_then(Value::as_u64);

            if let Some(limit) = context_limit {
                delta.context_limit_hint = Some(limit);
            }

            if raw_input.is_some() || cache_read.is_some() || output.is_some() {
                let uncached = raw_input.unwrap_or(0);
                let cached = cache_read.unwrap_or(0);
                let effective_input = uncached.saturating_add(cached);
                let out = output.unwrap_or(0);
                let total = effective_input.saturating_add(out);
                let has_nonzero = effective_input > 0 || out > 0;
                if has_nonzero || (!has_error && delta.latest_telemetry.is_none()) {
                    delta.latest_telemetry = Some(TokenTelemetry {
                        input_tokens: effective_input,
                        uncached_input_tokens: uncached,
                        cached_tokens: cached,
                        cache_creation_tokens: 0,
                        output_tokens: out,
                        total_tokens: total,
                        context_limit: context_limit.or(delta.context_limit_hint),
                        model: model.clone().or_else(|| delta.model.clone()),
                    });
                }
            }

            // Strong signal: tool_calls path arguments override Prose/None (but not Explicit/earlier ToolCall).
            if delta
                .cwd_provenance
                .is_none_or(|p| p < CwdProvenance::ToolCall)
            {
                if let Some(ws) = infer_workspace_from_tool_calls(obj.get("tool_calls")) {
                    delta.set_cwd(ws, CwdProvenance::ToolCall);
                }
            }

            // Assistant text: prefer `response`, then `content`, fallback to `thinking`.
            let response_text = extract_non_empty_content(obj.get("response"))
                .or_else(|| extract_non_empty_content(obj.get("content")));
            let thinking_text = extract_non_empty_content(obj.get("thinking"));

            if delta.cwd.is_none() {
                if let Some(ref txt) = response_text {
                    if let Some(ws) = infer_workspace_from_text(txt) {
                        delta.set_cwd(ws, CwdProvenance::Prose);
                    }
                }
            }

            if response_text.is_some() || thinking_text.is_some() {
                let text =
                    response_text.unwrap_or_else(|| thinking_text.clone().unwrap_or_default());
                delta.push_turn(
                    TurnRecord {
                        role: TurnRole::Assistant,
                        text,
                        thinking: thinking_text,
                        timestamp,
                        model,
                        line_number,
                    },
                    line_end_offset,
                );
            }
        }
        "SYSTEM_MESSAGE" if delta.cwd.is_none() => {
            let raw_content = extract_content_text(obj.get("content"));
            if let Some(ws) = infer_workspace_from_text(&raw_content) {
                delta.set_cwd(ws, CwdProvenance::Prose);
            }
        }
        _ => {}
    }
}

// =============================================================================
// Codex Parser (`rollout-*.jsonl`)
// =============================================================================

fn parse_codex_record(
    value: &Value,
    line_number: u64,
    line_end_offset: u64,
    delta: &mut ParsedTranscriptDelta,
) {
    let Some(obj) = value.as_object() else {
        delta.malformed_lines += 1;
        return;
    };

    let timestamp = extract_non_empty_str(obj.get("timestamp"))
        .or_else(|| extract_non_empty_str(obj.get("created_at")));
    if let Some(ref ts) = timestamp {
        delta.last_event_at = Some(ts.clone());
    }

    let record_type = obj.get("type").and_then(Value::as_str).unwrap_or("");
    let payload = obj.get("payload").and_then(Value::as_object);

    match record_type {
        "session_meta" => {
            if let Some(p) = payload {
                if let Some(sid) = extract_non_empty_str(p.get("session_id"))
                    .or_else(|| extract_non_empty_str(p.get("id")))
                {
                    delta.external_session_id = Some(sid);
                }
                if let Some(cwd) = extract_non_empty_str(p.get("cwd")) {
                    delta.set_cwd(cwd, CwdProvenance::Explicit);
                }
                if let Some(model) = extract_non_empty_str(p.get("model")).or_else(|| {
                    p.get("base_instructions")
                        .and_then(|bi| bi.get("provenance"))
                        .and_then(|prov| extract_non_empty_str(prov.get("model")))
                }) {
                    delta.model = Some(model);
                }
            }
        }
        "turn_context" => {
            if let Some(p) = payload {
                if delta.cwd.is_none() {
                    if let Some(cwd) = extract_non_empty_str(p.get("cwd")) {
                        delta.set_cwd(cwd, CwdProvenance::Explicit);
                    }
                }
                if let Some(model) = extract_non_empty_str(p.get("model")) {
                    delta.model = Some(model);
                }
            }
        }
        "event_msg" => {
            let Some(p) = payload else {
                return;
            };
            let subtype = p.get("type").and_then(Value::as_str).unwrap_or("");
            match subtype {
                "task_started" => {
                    if let Some(limit) = p.get("model_context_window").and_then(Value::as_u64) {
                        delta.context_limit_hint = Some(limit);
                    }
                }
                "token_count" => {
                    // Real Codex schema nests token usage under `payload.info`, while
                    // synthetic/older logs may place `last_token_usage` directly on `payload`.
                    let container = match p.get("info") {
                        Some(Value::Null) => return,
                        Some(Value::Object(info_obj)) => info_obj,
                        _ => p,
                    };

                    if let Some(limit) = container
                        .get("model_context_window")
                        .and_then(Value::as_u64)
                    {
                        delta.context_limit_hint = Some(limit);
                    }

                    // Strictly use `last_token_usage` (current context window snapshot).
                    // Never fall back to cumulative `total_token_usage`, which sums across
                    // every turn in the session and would falsely trigger context bloat!
                    if let Some(usage) = container
                        .get("last_token_usage")
                        .and_then(Value::as_object)
                    {
                        let input_tokens = usage
                            .get("input_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(0);
                        let cached_tokens = usage
                            .get("cached_input_tokens")
                            .or_else(|| usage.get("cache_read_input_tokens"))
                            .and_then(Value::as_u64)
                            .unwrap_or(0);
                        let cache_creation_tokens = usage
                            .get("cache_write_input_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(0);
                        let output_tokens = usage
                            .get("output_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(0);
                        let total_tokens = usage
                            .get("total_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or_else(|| input_tokens.saturating_add(output_tokens));
                        let uncached_input_tokens = input_tokens.saturating_sub(cached_tokens);

                        if input_tokens > 0 || output_tokens > 0 || delta.latest_telemetry.is_none()
                        {
                            delta.latest_telemetry = Some(TokenTelemetry {
                                input_tokens,
                                uncached_input_tokens,
                                cached_tokens,
                                cache_creation_tokens,
                                output_tokens,
                                total_tokens,
                                context_limit: delta.context_limit_hint,
                                model: delta.model.clone(),
                            });
                        }
                    }
                }
                _ => {}
            }
        }
        "response_item" => {
            let Some(p) = payload else {
                return;
            };
            if p.get("type").and_then(Value::as_str) != Some("message") {
                return;
            }
            let role_str = p.get("role").and_then(Value::as_str).unwrap_or("");
            let role = match role_str {
                "user" => TurnRole::User,
                "assistant" => TurnRole::Assistant,
                // Explicitly ignore `developer` / `system` prompt messages for turn deltas.
                _ => return,
            };

            let mut env_cwd = None;
            let text = extract_codex_message_text(p.get("content"), role, &mut env_cwd);
            if delta.cwd.is_none() {
                if let Some(cwd) = env_cwd {
                    delta.set_cwd(cwd, CwdProvenance::Explicit);
                }
            }
            if !text.is_empty() {
                delta.push_turn(
                    TurnRecord {
                        role,
                        text,
                        thinking: None,
                        timestamp,
                        model: delta.model.clone(),
                        line_number,
                    },
                    line_end_offset,
                );
            }
        }
        _ => {}
    }
}

fn extract_codex_message_text(
    content: Option<&Value>,
    role: TurnRole,
    cwd_slot: &mut Option<String>,
) -> String {
    let Some(val) = content else {
        return String::new();
    };
    if let Some(s) = val.as_str() {
        return filter_codex_block(s, role, cwd_slot).unwrap_or_default();
    }
    let Some(arr) = val.as_array() else {
        return String::new();
    };

    let mut parts = Vec::new();
    for item in arr {
        let Some(block) = item.as_object() else {
            continue;
        };
        let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
        let matches_role = match role {
            TurnRole::User => matches!(btype, "input_text" | "text"),
            TurnRole::Assistant => matches!(btype, "output_text" | "text"),
        };
        if !matches_role {
            continue;
        }
        if let Some(txt) = block.get("text").and_then(Value::as_str) {
            if let Some(cleaned) = filter_codex_block(txt, role, cwd_slot) {
                parts.push(cleaned);
            }
        }
    }
    parts.join("\n").trim().to_string()
}

/// Filter out Codex harness boilerplate blocks (`<environment_context>`, `# AGENTS.md instructions`)
/// while opportunistically extracting `<cwd>...</cwd>` if `cwd` is not yet known.
fn filter_codex_block(
    raw: &str,
    role: TurnRole,
    cwd_slot: &mut Option<String>,
) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    if role == TurnRole::User {
        if trimmed.starts_with("<environment_context>") {
            if cwd_slot.is_none() {
                if let Some(cwd) = extract_xml_tag_value(trimmed, "cwd") {
                    *cwd_slot = Some(cwd);
                }
            }
            return None;
        }
        if trimmed.starts_with("# AGENTS.md instructions") || trimmed.starts_with("<INSTRUCTIONS>")
        {
            return None;
        }
    }

    Some(trimmed.to_string())
}

// =============================================================================
// Claude Code Parser (`~/.claude/projects/<encoded-proj>/*.jsonl`)
// =============================================================================

fn parse_claude_record(
    value: &Value,
    line_number: u64,
    line_end_offset: u64,
    delta: &mut ParsedTranscriptDelta,
) {
    let Some(obj) = value.as_object() else {
        delta.malformed_lines += 1;
        return;
    };

    // Ignore subagent sidechain records completely so short-lived subagents never
    // hijack main session telemetry or pollute distillation.
    if obj.get("isSidechain").and_then(Value::as_bool) == Some(true) {
        return;
    }

    let timestamp = extract_non_empty_str(obj.get("timestamp"))
        .or_else(|| extract_non_empty_str(obj.get("created_at")));
    if let Some(ref ts) = timestamp {
        delta.last_event_at = Some(ts.clone());
    }

    if let Some(sid) = extract_non_empty_str(obj.get("sessionId"))
        .or_else(|| extract_non_empty_str(obj.get("session_id")))
    {
        delta.external_session_id = Some(sid);
    }

    if let Some(cwd) = extract_non_empty_str(obj.get("cwd")) {
        delta.set_cwd(cwd, CwdProvenance::Explicit);
    }

    let record_type = obj.get("type").and_then(Value::as_str).unwrap_or("");
    let is_meta = obj.get("isMeta").and_then(Value::as_bool).unwrap_or(false);
    let is_api_error = obj
        .get("isApiErrorMessage")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    match record_type {
        "user" => {
            if is_meta {
                return;
            }
            let Some(msg) = obj.get("message").and_then(Value::as_object) else {
                return;
            };
            let text = extract_claude_user_text(msg.get("content"));
            if !text.is_empty() && !text.starts_with("<local-command-caveat>") {
                delta.push_turn(
                    TurnRecord {
                        role: TurnRole::User,
                        text,
                        thinking: None,
                        timestamp,
                        model: None,
                        line_number,
                    },
                    line_end_offset,
                );
            }
        }
        "assistant" => {
            let Some(msg) = obj.get("message").and_then(Value::as_object) else {
                return;
            };
            let raw_model = extract_non_empty_str(msg.get("model"))
                .or_else(|| extract_non_empty_str(obj.get("requestedModel")));
            let is_synthetic_model = raw_model
                .as_deref()
                .is_some_and(|m| m.eq_ignore_ascii_case("<synthetic>"));
            let skip_telemetry_and_model = is_api_error || is_synthetic_model;

            let model = if skip_telemetry_and_model {
                None
            } else {
                raw_model
            };
            if let Some(ref m) = model {
                delta.model = Some(m.clone());
            }

            if !skip_telemetry_and_model {
                if let Some(usage) = msg.get("usage").and_then(Value::as_object) {
                    let raw_input = usage
                        .get("input_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    let cache_read = usage
                        .get("cache_read_input_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    let cache_create = usage
                        .get("cache_creation_input_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    let effective_input = raw_input
                        .saturating_add(cache_read)
                        .saturating_add(cache_create);
                    let output_tokens = usage
                        .get("output_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    let total_tokens = effective_input.saturating_add(output_tokens);

                    if effective_input > 0 || output_tokens > 0 || delta.latest_telemetry.is_none()
                    {
                        delta.latest_telemetry = Some(TokenTelemetry {
                            input_tokens: effective_input,
                            uncached_input_tokens: raw_input,
                            cached_tokens: cache_read,
                            cache_creation_tokens: cache_create,
                            output_tokens,
                            total_tokens,
                            context_limit: delta.context_limit_hint,
                            model: model.clone().or_else(|| delta.model.clone()),
                        });
                    }
                }
            }

            if is_api_error {
                return;
            }

            let (text, thinking) = extract_claude_assistant_text(msg.get("content"));
            if !text.is_empty() || thinking.is_some() {
                let final_text = if text.is_empty() {
                    thinking.clone().unwrap_or_default()
                } else {
                    text
                };
                delta.push_turn(
                    TurnRecord {
                        role: TurnRole::Assistant,
                        text: final_text,
                        thinking,
                        timestamp,
                        model,
                        line_number,
                    },
                    line_end_offset,
                );
            }
        }
        _ => {}
    }
}

fn extract_claude_user_text(content: Option<&Value>) -> String {
    let Some(val) = content else {
        return String::new();
    };
    if let Some(s) = val.as_str() {
        return s.trim().to_string();
    }
    let Some(arr) = val.as_array() else {
        return String::new();
    };

    let mut parts = Vec::new();
    for item in arr {
        let Some(block) = item.as_object() else {
            continue;
        };
        let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
        if matches!(btype, "text" | "input_text") {
            if let Some(txt) = extract_non_empty_str(block.get("text")) {
                parts.push(txt);
            }
        }
    }
    parts.join("\n").trim().to_string()
}

fn extract_claude_assistant_text(content: Option<&Value>) -> (String, Option<String>) {
    let Some(val) = content else {
        return (String::new(), None);
    };
    if let Some(s) = val.as_str() {
        return (s.trim().to_string(), None);
    }
    let Some(arr) = val.as_array() else {
        return (String::new(), None);
    };

    let mut text_parts = Vec::new();
    let mut thinking_parts = Vec::new();

    for item in arr {
        let Some(block) = item.as_object() else {
            continue;
        };
        let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
        match btype {
            "text" | "output_text" => {
                if let Some(txt) = extract_non_empty_str(block.get("text")) {
                    text_parts.push(txt);
                }
            }
            "thinking" => {
                if let Some(th) = extract_non_empty_str(block.get("thinking"))
                    .or_else(|| extract_non_empty_str(block.get("text")))
                {
                    thinking_parts.push(th);
                }
            }
            _ => {}
        }
    }

    let text = text_parts.join("\n").trim().to_string();
    let thinking = if thinking_parts.is_empty() {
        None
    } else {
        Some(thinking_parts.join("\n").trim().to_string())
    };
    (text, thinking)
}

// =============================================================================
// Shared Extraction & Workspace Path Heuristic Helpers
// =============================================================================

fn extract_non_empty_str(val: Option<&Value>) -> Option<String> {
    val.and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
}

fn extract_non_empty_content(content: Option<&Value>) -> Option<String> {
    let text = extract_content_text(content);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn extract_content_text(content: Option<&Value>) -> String {
    let Some(val) = content else {
        return String::new();
    };
    if let Some(s) = val.as_str() {
        return s.to_string();
    }
    if let Some(arr) = val.as_array() {
        let mut parts = Vec::new();
        for item in arr {
            if let Some(s) = item.as_str() {
                if !s.trim().is_empty() {
                    parts.push(s.trim().to_string());
                }
            } else if let Some(obj) = item.as_object() {
                if let Some(txt) = extract_non_empty_str(obj.get("text")) {
                    parts.push(txt);
                }
            }
        }
        return parts.join("\n");
    }
    String::new()
}

fn extract_xml_tag_value(text: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = text.find(&open)? + open.len();
    let rest = &text[start..];
    let end = rest.find(&close)?;
    let val = rest[..end].trim();
    if val.is_empty() {
        None
    } else {
        Some(val.to_string())
    }
}

fn unescape_tool_arg_path(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2 {
        if let Ok(unescaped) = serde_json::from_str::<String>(trimmed) {
            return unescaped.trim().to_string();
        }
    }
    trimmed
        .trim_matches(|c| matches!(c, '"' | '\'' | '`'))
        .to_string()
}

fn infer_workspace_from_tool_calls(tool_calls: Option<&Value>) -> Option<String> {
    let calls = tool_calls?.as_array()?;
    const PATH_KEYS: &[&str] = &[
        "Cwd",
        "cwd",
        "DirectoryPath",
        "SearchPath",
        "Path",
        "TargetFile",
        "FilePath",
        "path",
    ];
    for call in calls {
        let Some(args) = call.get("args").and_then(Value::as_object) else {
            continue;
        };
        for key in PATH_KEYS {
            if let Some(raw) = extract_non_empty_str(args.get(*key)) {
                let unescaped = unescape_tool_arg_path(&raw);
                if let Some(ws) = normalize_candidate_workspace(&unescaped, true, false) {
                    return Some(ws);
                }
            }
        }
    }
    None
}

fn infer_workspace_from_text(text: &str) -> Option<String> {
    for line in text.lines() {
        let trimmed = line.trim();
        for prefix in [
            "Command Working Directory:",
            "Workspace Root:",
            "Workspace Path:",
            "Workspace:",
            "Working Directory:",
        ] {
            if let Some(rest) = trimmed.strip_prefix(prefix) {
                let token = rest
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_matches(|c| matches!(c, '`' | '"' | '\'' | ',' | ';'));
                if let Some(ws) = normalize_candidate_workspace(token, true, false) {
                    return Some(ws);
                }
            }
        }
    }

    // Fallback fuzzy scan: strictly require an EXISTING path inside a real project root
    // (`.git` or project manifest) to avoid false positives like `/v1/chat/completions`,
    // `/etc/hosts`, `/usr/bin/env`, or `//comment/foo`.
    for raw_token in text.split_whitespace() {
        let cleaned = raw_token.trim_matches(|c| {
            matches!(
                c,
                '`' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | ':' | '<' | '>'
            )
        });
        if cleaned.starts_with('/') && !cleaned.starts_with("//") && cleaned.matches('/').count() >= 2
        {
            if let Some(ws) = normalize_candidate_workspace(cleaned, true, true) {
                return Some(ws);
            }
        }
    }

    None
}

/// Returns `true` for container, OS/system, temporary, traversal, or internal
/// agent/Graft paths that must NEVER be auto-created as a `Workspace` root
/// (across Antigravity, Codex, and Claude Code).
pub(crate) fn is_disallowed_workspace_path(path_str: &str) -> bool {
    let trimmed = path_str.trim();
    if trimmed.is_empty() || trimmed.contains('\0') || trimmed.starts_with("//") {
        return true;
    }

    // Reject explicit parent-directory traversal (`..`) in the raw input before normalizing.
    if Path::new(trimmed)
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return true;
    }

    // Collapse redundant `/` and `.` segments, and also check canonical target if it exists.
    let lexical = lexically_normalize_path(trimmed);
    if is_disallowed_normalized_path(&lexical) {
        return true;
    }

    let lex_path = Path::new(&lexical);
    if lex_path.exists() {
        if let Ok(canon) = std::fs::canonicalize(lex_path) {
            let canon_str = canon.to_string_lossy();
            if is_disallowed_normalized_path(&canon_str) {
                return true;
            }
        }
    }

    false
}

fn lexically_normalize_path(raw: &str) -> String {
    let mut out = PathBuf::new();
    for comp in Path::new(raw).components() {
        match comp {
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    let s = out.to_string_lossy().to_string();
    if s.is_empty() {
        raw.to_string()
    } else {
        s
    }
}

fn contains_path_marker(path_str: &str, marker: &str) -> bool {
    path_str.ends_with(marker) || path_str.contains(&format!("{marker}/"))
}

fn is_disallowed_normalized_path(path_str: &str) -> bool {
    let normalized_trimmed = path_str.trim_end_matches('/');

    // Reject root `/`, home-root containers, and the user's `$HOME` directory itself
    // (running in `$HOME` or reading `~/.zshrc` must never auto-create a workspace at
    // `$HOME` that swallows every project beneath `$HOME`).
    if normalized_trimmed.is_empty()
        || matches!(
            normalized_trimmed,
            "/Users" | "/home" | "/root" | "/var" | "/private" | "/private/var"
        )
    {
        return true;
    }

    if let Some(home) = dirs::home_dir() {
        let home_raw = home.to_string_lossy();
        if normalized_trimmed == home_raw.trim_end_matches('/') {
            return true;
        }
        if let Ok(canon_home) = std::fs::canonicalize(&home) {
            let canon_raw = canon_home.to_string_lossy();
            if normalized_trimmed == canon_raw.trim_end_matches('/') {
                return true;
            }
        }
    }

    // Reject internal agent/Graft state directories (both with and without trailing `/`).
    const INTERNAL_MARKERS: &[&str] = &[
        "/.gemini/antigravity/brain",
        "/.gemini/antigravity/builtin",
        "/.system_generated",
        "/.codex/sessions",
        "/.claude/projects",
        "/.agents",
        "/.graft",
    ];
    if INTERNAL_MARKERS
        .iter()
        .any(|m| contains_path_marker(normalized_trimmed, m))
    {
        return true;
    }

    const DISALLOWED_PREFIXES: &[&str] = &[
        "/etc",
        "/private/etc",
        "/usr",
        "/bin",
        "/sbin",
        "/dev",
        "/proc",
        "/sys",
        "/System",
        "/Library",
        "/Applications",
        "/tmp",
        "/private/tmp",
        "/var/log",
        "/var/run",
        "/var/db",
        "/var/tmp",
        "/var/empty",
        "/private/var/log",
        "/private/var/run",
        "/private/var/db",
        "/private/var/tmp",
        "/private/var/empty",
    ];
    DISALLOWED_PREFIXES.iter().any(|prefix| {
        normalized_trimmed == *prefix || normalized_trimmed.starts_with(&format!("{prefix}/"))
    })
}

fn normalize_candidate_workspace(
    raw: &str,
    require_exists: bool,
    require_project_root: bool,
) -> Option<String> {
    let unquoted = unescape_tool_arg_path(raw);
    if unquoted.is_empty() || !unquoted.starts_with('/') || is_disallowed_workspace_path(&unquoted)
    {
        return None;
    }

    let path = Path::new(&unquoted);
    if path.exists() {
        let start_dir = if path.is_dir() {
            path
        } else {
            path.parent()?
        };
        if let Some(root) = find_project_root(start_dir) {
            let root_str = root.to_string_lossy().to_string();
            return (!is_disallowed_workspace_path(&root_str)).then_some(root_str);
        }
        if require_project_root {
            return None;
        }
        let dir_str = start_dir.to_string_lossy().to_string();
        return (!is_disallowed_workspace_path(&dir_str)).then_some(dir_str);
    }

    if require_exists || require_project_root {
        return None;
    }

    if let Some(fname) = path.file_name().and_then(|n| n.to_str()) {
        if fname.contains('.') && !fname.starts_with('.') {
            if let Some(parent) = path.parent() {
                let p_str = parent.to_string_lossy();
                if p_str.len() > 1 && !is_disallowed_workspace_path(&p_str) {
                    return Some(p_str.to_string());
                }
            }
        }
    }

    (unquoted.len() > 1).then_some(unquoted)
}

fn find_project_root(start_dir: &Path) -> Option<PathBuf> {
    // Prefer nearest `.git` root first so workspace sub-crates resolve to the repo root.
    for anc in start_dir.ancestors() {
        if anc.join(".git").exists() {
            return Some(anc.to_path_buf());
        }
    }
    // Otherwise pick the highest project-manifest directory within ancestors.
    let mut best: Option<PathBuf> = None;
    for anc in start_dir.ancestors() {
        if anc.join("Cargo.toml").exists()
            || anc.join("package.json").exists()
            || anc.join("pyproject.toml").exists()
            || anc.join("go.mod").exists()
        {
            best = Some(anc.to_path_buf());
        } else if best.is_some() {
            break;
        }
    }
    best
}
