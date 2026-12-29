//! Core domain models for Graft's Workspace -> Topic reasoning graph,
//! red-line matching, deterministic brief compilation, and project exports.

use std::fmt;
use std::str::FromStr;

use chrono::{SecondsFormat, Utc};
use serde::{Deserialize, Serialize};

use crate::error::{GraftError, Result};

/// Returns the current UTC timestamp formatted as fixed-width RFC 3339
/// (`YYYY-MM-DDTHH:MM:SS.ffffffZ`) so lexicographical ordering in SQLite
/// matches chronological ordering.
pub fn now_rfc3339() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Micros, true)
}

/// A project directory tracked by Graft.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Workspace {
    pub id: String,
    pub name: String,
    /// Canonicalized absolute filesystem path to the workspace root.
    pub root_path: String,
    /// Currently active topic in this workspace, if any.
    pub active_topic_id: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

/// Lifecycle state of a reasoning Topic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TopicStatus {
    Active,
    Completed,
    Archived,
}

impl TopicStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Completed => "completed",
            Self::Archived => "archived",
        }
    }
}

impl fmt::Display for TopicStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TopicStatus {
    type Err = GraftError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "active" => Ok(Self::Active),
            "completed" => Ok(Self::Completed),
            "archived" => Ok(Self::Archived),
            other => Err(GraftError::InvalidInput(format!(
                "unknown topic status: `{other}`"
            ))),
        }
    }
}

/// A reasoning graph scoped to a specific task or design discussion within a Workspace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Topic {
    pub id: String,
    pub workspace_id: String,
    pub title: String,
    pub summary: String,
    pub status: TopicStatus,
    /// Monotonically increasing revision number bumped on every graph or global red-line mutation.
    pub revision: i64,
    pub created_at: String,
    pub updated_at: String,
}

/// Five core node types in Graft's reasoning graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
    Goal,
    Premise,
    Proposal,
    #[serde(alias = "redline", alias = "RedLine")]
    RedLine,
    Gap,
}

impl NodeKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Goal => "goal",
            Self::Premise => "premise",
            Self::Proposal => "proposal",
            Self::RedLine => "red_line",
            Self::Gap => "gap",
        }
    }
}

impl fmt::Display for NodeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for NodeKind {
    type Err = GraftError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "goal" => Ok(Self::Goal),
            "premise" => Ok(Self::Premise),
            "proposal" => Ok(Self::Proposal),
            "red_line" | "redline" | "red-line" => Ok(Self::RedLine),
            "gap" => Ok(Self::Gap),
            other => Err(GraftError::InvalidInput(format!(
                "unknown node kind: `{other}`"
            ))),
        }
    }
}

/// Verdict/lifecycle status of a reasoning node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeStatus {
    Proposed,
    Accepted,
    Rejected,
    Stale,
    Superseded,
    Completed,
}

impl NodeStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Proposed => "proposed",
            Self::Accepted => "accepted",
            Self::Rejected => "rejected",
            Self::Stale => "stale",
            Self::Superseded => "superseded",
            Self::Completed => "completed",
        }
    }
}

impl fmt::Display for NodeStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for NodeStatus {
    type Err = GraftError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "proposed" => Ok(Self::Proposed),
            "accepted" => Ok(Self::Accepted),
            "rejected" => Ok(Self::Rejected),
            "stale" => Ok(Self::Stale),
            "superseded" => Ok(Self::Superseded),
            "completed" => Ok(Self::Completed),
            other => Err(GraftError::InvalidInput(format!(
                "unknown node status: `{other}`"
            ))),
        }
    }
}

/// Actor that issued a verdict or authored a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerdictBy {
    Human,
    Agent,
    Evidence,
    Auto,
}

impl VerdictBy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Human => "human",
            Self::Agent => "agent",
            Self::Evidence => "evidence",
            Self::Auto => "auto",
        }
    }
}

impl fmt::Display for VerdictBy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for VerdictBy {
    type Err = GraftError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "human" => Ok(Self::Human),
            "agent" => Ok(Self::Agent),
            "evidence" => Ok(Self::Evidence),
            "auto" => Ok(Self::Auto),
            other => Err(GraftError::InvalidInput(format!(
                "unknown verdict_by: `{other}`"
            ))),
        }
    }
}

/// Coding agent or human actor associated with a node or session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolKind {
    Antigravity,
    Codex,
    #[serde(alias = "claude_code", alias = "claude-code")]
    Claude,
    Human,
}

impl ToolKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Antigravity => "antigravity",
            Self::Codex => "codex",
            Self::Claude => "claude",
            Self::Human => "human",
        }
    }
}

impl fmt::Display for ToolKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ToolKind {
    type Err = GraftError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "antigravity" => Ok(Self::Antigravity),
            "codex" => Ok(Self::Codex),
            "claude" | "claude_code" | "claude-code" => Ok(Self::Claude),
            "human" => Ok(Self::Human),
            other => Err(GraftError::InvalidInput(format!(
                "unknown tool kind: `{other}`"
            ))),
        }
    }
}

/// A single reasoning node in a Topic graph (or promoted to Workspace global red-line pool).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Node {
    pub id: String,
    pub workspace_id: String,
    pub topic_id: String,
    pub kind: NodeKind,
    pub title: String,
    pub detail: String,
    pub status: NodeStatus,
    pub verdict_reason: Option<String>,
    pub verdict_by: Option<VerdictBy>,
    /// When `true`, this `RedLine` applies across all Topics in `workspace_id`.
    pub is_global_redline: bool,
    /// Human Authority Lock: when `true`, non-human writes (watcher/MCP) cannot overwrite this node.
    pub human_locked: bool,
    pub source_tool: Option<ToolKind>,
    pub source_session_id: Option<String>,
    /// Relative or canonical file paths / symbol anchors referenced by this node.
    pub file_anchors: Vec<String>,
    pub confidence: Option<f64>,
    pub created_at: String,
    pub updated_at: String,
}

/// Input payload for creating a new node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateNodeInput {
    /// Optional explicit ID; a UUID v4 is generated if omitted.
    pub id: Option<String>,
    pub workspace_id: String,
    pub topic_id: String,
    pub kind: NodeKind,
    pub title: String,
    pub detail: String,
    pub status: NodeStatus,
    pub verdict_reason: Option<String>,
    pub verdict_by: Option<VerdictBy>,
    pub is_global_redline: bool,
    pub human_locked: bool,
    pub source_tool: Option<ToolKind>,
    pub source_session_id: Option<String>,
    pub file_anchors: Vec<String>,
    pub confidence: Option<f64>,
}

impl CreateNodeInput {
    /// Construct a minimal node input with sensible defaults (`Proposed`, unlocked).
    pub fn new(
        workspace_id: impl Into<String>,
        topic_id: impl Into<String>,
        kind: NodeKind,
        title: impl Into<String>,
    ) -> Self {
        Self {
            id: None,
            workspace_id: workspace_id.into(),
            topic_id: topic_id.into(),
            kind,
            title: title.into(),
            detail: String::new(),
            status: NodeStatus::Proposed,
            verdict_reason: None,
            verdict_by: None,
            is_global_redline: false,
            human_locked: false,
            source_tool: None,
            source_session_id: None,
            file_anchors: Vec::new(),
            confidence: None,
        }
    }
}

/// Input payload for updating an existing node.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UpdateNodeInput {
    pub title: Option<String>,
    pub detail: Option<String>,
    pub status: Option<NodeStatus>,
    /// `Some(Some(r))` sets reason; `Some(None)` clears reason; `None` leaves unchanged.
    pub verdict_reason: Option<Option<String>>,
    pub verdict_by: Option<Option<VerdictBy>>,
    pub is_global_redline: Option<bool>,
    pub human_locked: Option<bool>,
    pub file_anchors: Option<Vec<String>>,
    pub confidence: Option<Option<f64>>,
    /// Actor performing this update; if not `Some(VerdictBy::Human)`, human-locked nodes reject the write.
    pub actor: Option<VerdictBy>,
}

/// Input payload for automated ingestion (`graft-watcher` / `graft-mcp`),
/// which always enforces the Human Authority Lock.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoNodeInput {
    pub id: Option<String>,
    pub workspace_id: String,
    pub topic_id: String,
    pub kind: NodeKind,
    pub title: String,
    pub detail: String,
    pub status: Option<NodeStatus>,
    pub verdict_reason: Option<String>,
    pub verdict_by: VerdictBy,
    pub is_global_redline: bool,
    pub source_tool: Option<ToolKind>,
    pub source_session_id: Option<String>,
    pub file_anchors: Vec<String>,
    pub confidence: Option<f64>,
}

impl AutoNodeInput {
    /// Construct an auto-extracted node input (`VerdictBy::Auto`).
    pub fn new(
        workspace_id: impl Into<String>,
        topic_id: impl Into<String>,
        kind: NodeKind,
        title: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            id: None,
            workspace_id: workspace_id.into(),
            topic_id: topic_id.into(),
            kind,
            title: title.into(),
            detail: detail.into(),
            status: None,
            verdict_reason: None,
            verdict_by: VerdictBy::Auto,
            is_global_redline: false,
            source_tool: None,
            source_session_id: None,
            file_anchors: Vec::new(),
            confidence: None,
        }
    }
}

/// Directed causal or structural relationship between two nodes.
///
/// Direction convention (`from_id <EdgeKind> to_id`):
/// - `BasedOn`: `from_id` depends on `to_id` (rejecting `to_id` cascades `Stale` to `from_id`).
/// - `PartOf`: `from_id` is a sub-component of `to_id` (siblings sharing `to_id` do not stale each other).
/// - `Refutes`: `from_id` (e.g. a `RedLine`) refutes `to_id` (a rejected node).
/// - `Supersedes`: `from_id` replaces `to_id`.
/// - `Blocks`: `from_id` (e.g. a `Gap` or `RedLine`) blocks `to_id`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeKind {
    BasedOn,
    PartOf,
    Refutes,
    Supersedes,
    Blocks,
}

impl EdgeKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BasedOn => "based_on",
            Self::PartOf => "part_of",
            Self::Refutes => "refutes",
            Self::Supersedes => "supersedes",
            Self::Blocks => "blocks",
        }
    }

    /// Returns `true` for edge kinds that must form a DAG (`BasedOn` and `PartOf`).
    pub fn is_dag_constrained(self) -> bool {
        matches!(self, Self::BasedOn | Self::PartOf)
    }
}

impl fmt::Display for EdgeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EdgeKind {
    type Err = GraftError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "based_on" | "basedon" => Ok(Self::BasedOn),
            "part_of" | "partof" => Ok(Self::PartOf),
            "refutes" => Ok(Self::Refutes),
            "supersedes" => Ok(Self::Supersedes),
            "blocks" => Ok(Self::Blocks),
            other => Err(GraftError::InvalidInput(format!(
                "unknown edge kind: `{other}`"
            ))),
        }
    }
}

/// Directed edge between two nodes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Edge {
    pub id: String,
    pub topic_id: String,
    pub from_id: String,
    pub to_id: String,
    pub kind: EdgeKind,
    pub created_at: String,
}

/// A tracked coding agent transcript session (Antigravity / Codex / Claude Code).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Session {
    pub id: String,
    pub workspace_id: Option<String>,
    pub topic_id: Option<String>,
    pub tool: ToolKind,
    pub external_session_id: Option<String>,
    /// Unique canonical path to the watched transcript/rollout log file.
    pub log_path: String,
    pub cwd: Option<String>,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cached_tokens: i64,
    pub total_tokens: i64,
    /// Last read byte offset for incremental JSONL tailing.
    pub byte_offset: i64,
    /// Last processed line number for incremental JSONL tailing.
    pub line_cursor: i64,
    /// Sawtooth proxy fold epoch for this session.
    pub epoch: i64,
    pub is_active: bool,
    pub last_event_at: String,
    pub created_at: String,
    pub updated_at: String,
}

/// Input payload for creating or updating a tracked session by `log_path`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpsertSessionInput {
    pub workspace_id: Option<String>,
    pub topic_id: Option<String>,
    pub tool: ToolKind,
    pub external_session_id: Option<String>,
    pub log_path: String,
    pub cwd: Option<String>,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cached_tokens: i64,
    pub total_tokens: i64,
    pub byte_offset: i64,
    pub line_cursor: i64,
    pub epoch: i64,
    pub is_active: bool,
    pub last_event_at: Option<String>,
}

/// Result of calling `reject_node`, including cascaded stale nodes and optional global red-line promotion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RejectionOutcome {
    pub rejected_node: Node,
    pub staled_node_ids: Vec<String>,
    pub untouched_sibling_ids: Vec<String>,
    pub global_redline: Option<Node>,
    pub global_redline_created: bool,
    pub topic_revision: i64,
    pub bumped_topic_ids: Vec<String>,
}

/// Result of calling `accept_node`, including any `Stale` direct dependents restored to `Proposed`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcceptOutcome {
    pub accepted_node: Node,
    pub restored_node_ids: Vec<String>,
    pub topic_revision: i64,
}

/// Result of `upsert_auto_node`, enforcing the Human Authority Lock.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum AutoUpsertResult {
    Created {
        node: Node,
        topic_revision: i64,
    },
    Updated {
        node: Node,
        topic_revision: i64,
    },
    BlockedByHumanLock {
        existing_node: Node,
        reason: String,
    },
}

/// A matched red-line or rejected node returned by `check_redlines`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RedlineMatch {
    pub node: Node,
    pub score: f64,
    pub is_global: bool,
    pub matched_terms: Vec<String>,
    pub reason: String,
}

/// Causal neighborhood around a focus node for DAG highlight and impact analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CausalChain {
    pub focus_node: Node,
    /// Upstream nodes reachable via forward `BasedOn` / `PartOf` edges.
    pub ancestors: Vec<Node>,
    /// Downstream nodes reachable via reverse `BasedOn` / `PartOf` edges.
    pub dependents: Vec<Node>,
    /// All edges whose endpoints both belong to `{focus_node} U ancestors U dependents`.
    pub edges: Vec<Edge>,
}

/// Token and inclusion statistics for a single section of a compiled brief.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BriefSectionStats {
    pub name: String,
    pub included_count: usize,
    pub omitted_count: usize,
    pub estimated_tokens: usize,
}

/// Output of the deterministic `<50ms` brief compiler.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledBrief {
    pub workspace_id: String,
    pub workspace_name: String,
    pub topic_id: String,
    pub topic_title: String,
    pub revision: i64,
    pub token_budget: usize,
    pub estimated_tokens: usize,
    pub rendered_markdown: String,
    pub included_node_ids: Vec<String>,
    pub truncated_count: usize,
    pub section_stats: Vec<BriefSectionStats>,
    pub compile_time_ms: u64,
}

/// Result of exporting a Topic's brief and reasoning graph to `<target_dir>/.graft/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportResult {
    pub brief_path: String,
    pub graph_path: String,
    pub topic_revision: i64,
    pub estimated_tokens: usize,
    pub node_count: usize,
    pub edge_count: usize,
}

/// Complete snapshot of a Topic's reasoning graph plus active workspace global red-lines.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopicGraph {
    pub workspace: Workspace,
    pub topic: Topic,
    pub nodes: Vec<Node>,
    pub global_redlines: Vec<Node>,
    pub edges: Vec<Edge>,
}

/// Persistent display-layer translation for a reasoning node in a target language.
///
/// Stored separately from canonical reasoning nodes so graph logic, FTS5 red-line
/// matching, and deterministic brief compilation remain untouched.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeTranslation {
    pub node_id: String,
    pub lang: String,
    pub source_hash: String,
    pub title: String,
    pub detail: String,
    pub verdict_reason: Option<String>,
    pub updated_at: String,
}

/// Input payload for upserting a display-layer translation for a node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpsertNodeTranslationInput {
    pub node_id: String,
    pub lang: String,
    pub source_hash: String,
    pub title: String,
    pub detail: String,
    pub verdict_reason: Option<String>,
}

/// Outcome of safely clearing unlocked auto-extracted nodes from a Topic.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClearAutoNodesOutcome {
    pub topic_id: String,
    pub deleted_count: usize,
    /// Number of `human_locked == true` nodes in `topic_id` preserved by the cleanup
    /// (unlocked workspace global `RedLine` nodes in `topic_id` are also preserved).
    pub preserved_human_locked_count: usize,
    pub new_revision: i64,
}

impl Node {
    /// Compute the deterministic translation source hash for this node's translatable fields
    /// (`title`, `detail`, and `verdict_reason`).
    pub fn translation_source_hash(&self) -> String {
        compute_translation_source_hash(&self.title, &self.detail, self.verdict_reason.as_deref())
    }
}

/// Normalize a BCP-47 or POSIX locale string into a canonical display-translation language code.
///
/// Examples:
/// - `"zh_CN.UTF-8"`, `"zh-Hans-CN"`, `"zh"` -> `"zh-CN"`
/// - `"zh-TW"`, `"zh-Hant"`, `"zh_TW.UTF-8"` -> `"zh-TW"`
/// - `"en_US.UTF-8"`, `"en-US"`, `"en"` -> `"en"`
/// - `"ja_JP.UTF-8"` -> `"ja-JP"`
/// - Empty strings, whitespace-only strings, control characters, or malformed tags -> `""`.
pub fn normalize_lang_code(raw: &str) -> String {
    if raw.chars().any(char::is_control) {
        return String::new();
    }

    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return String::new();
    }

    // Strip optional POSIX `@modifier` suffix (e.g. `@euro`), validating safe characters.
    let without_modifier = match trimmed.split_once('@') {
        Some((before, modifier)) => {
            if modifier.is_empty()
                || !modifier
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
            {
                return String::new();
            }
            before
        }
        None => trimmed,
    };

    // Strip optional POSIX `.codeset` suffix (e.g. `.UTF-8`), validating safe characters.
    let base = match without_modifier.split_once('.') {
        Some((before, codeset)) => {
            if codeset.is_empty()
                || !codeset
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
            {
                return String::new();
            }
            before
        }
        None => without_modifier,
    };

    if base.is_empty()
        || !base
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return String::new();
    }

    let subtags: Vec<&str> = base.split(['-', '_']).collect();
    if subtags.is_empty() {
        return String::new();
    }
    for sub in &subtags {
        if sub.is_empty() || sub.len() > 8 || !sub.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return String::new();
        }
    }

    // Validate RFC 5646 §2.1 BCP-47 subtag grammar:
    //   language (2*3ALPHA)
    //   *0..3("-" extlang (3ALPHA))
    //   ["-" script (4ALPHA)]
    //   ["-" region (2ALPHA / 3DIGIT)]
    //   *("-" variant (5*8alnum / DIGIT 3alnum))
    //   *("-" extension (singleton 1*("-" 2*8alnum)))
    //   ["-" privateuse ("x" 1*("-" 1*8alnum))]
    let primary_raw = subtags[0];
    if !(2..=3).contains(&primary_raw.len())
        || !primary_raw.bytes().all(|b| b.is_ascii_alphabetic())
    {
        return String::new();
    }
    let primary = primary_raw.to_ascii_lowercase();

    let mut idx = 1;

    // Optional extlang subtags: up to 3 `3ALPHA` subtags.
    let mut extlangs: Vec<String> = Vec::new();
    while idx < subtags.len() && extlangs.len() < 3 {
        let sub = subtags[idx];
        if sub.len() == 3 && sub.bytes().all(|b| b.is_ascii_alphabetic()) {
            extlangs.push(sub.to_ascii_lowercase());
            idx += 1;
        } else {
            break;
        }
    }

    // Optional script subtag: `4ALPHA` (Titlecase).
    let mut script: Option<String> = None;
    if idx < subtags.len() {
        let sub = subtags[idx];
        if sub.len() == 4 && sub.bytes().all(|b| b.is_ascii_alphabetic()) {
            let mut bytes = sub.to_ascii_lowercase().into_bytes();
            bytes[0] = bytes[0].to_ascii_uppercase();
            script = Some(String::from_utf8(bytes).unwrap_or_default());
            idx += 1;
        }
    }

    // Optional region subtag: `2ALPHA` or `3DIGIT` (UPPERCASE).
    let mut region: Option<String> = None;
    if idx < subtags.len() {
        let sub = subtags[idx];
        let is_alpha_region = sub.len() == 2 && sub.bytes().all(|b| b.is_ascii_alphabetic());
        let is_digit_region = sub.len() == 3 && sub.bytes().all(|b| b.is_ascii_digit());
        if is_alpha_region || is_digit_region {
            region = Some(sub.to_ascii_uppercase());
            idx += 1;
        }
    }

    // Zero or more unique variant subtags: `5*8alnum` or `DIGIT 3alnum`.
    let mut variants: Vec<String> = Vec::new();
    while idx < subtags.len() {
        let sub = subtags[idx];
        let is_long_variant = (5..=8).contains(&sub.len());
        let is_digit_variant = sub.len() == 4 && sub.as_bytes()[0].is_ascii_digit();
        if is_long_variant || is_digit_variant {
            let lower = sub.to_ascii_lowercase();
            if variants.contains(&lower) {
                return String::new();
            }
            variants.push(lower);
            idx += 1;
        } else {
            break;
        }
    }

    // Zero or more extensions with unique non-'x' 1-char singletons, each followed by >=1 `2..=8alnum`.
    let mut extension_singletons: Vec<u8> = Vec::new();
    let mut extensions: Vec<String> = Vec::new();
    while idx < subtags.len() {
        let singleton_str = subtags[idx];
        if singleton_str.len() == 1 {
            let singleton = singleton_str.as_bytes()[0].to_ascii_lowercase();
            if singleton == b'x' {
                break;
            }
            if extension_singletons.contains(&singleton) {
                return String::new();
            }
            extension_singletons.push(singleton);
            idx += 1;

            let start = idx;
            while idx < subtags.len() && (2..=8).contains(&subtags[idx].len()) {
                idx += 1;
            }
            if idx == start {
                // Dangling extension singleton with zero payload subtags.
                return String::new();
            }
            extensions.push((singleton as char).to_string());
            for payload in &subtags[start..idx] {
                extensions.push(payload.to_ascii_lowercase());
            }
        } else {
            break;
        }
    }

    // Optional privateuse: `x` followed by >=1 `1..=8alnum`.
    let mut privateuse: Vec<String> = Vec::new();
    if idx < subtags.len() && subtags[idx].eq_ignore_ascii_case("x") {
        idx += 1;
        if idx == subtags.len() {
            // Dangling privateuse singleton `x` with zero payload subtags.
            return String::new();
        }
        privateuse.push("x".to_string());
        while idx < subtags.len() {
            privateuse.push(subtags[idx].to_ascii_lowercase());
            idx += 1;
        }
    }

    // Reject if any trailing subtag did not conform to RFC 5646 §2.1 grammar.
    if idx != subtags.len() {
        return String::new();
    }

    if primary == "en" {
        return "en".to_string();
    }

    if primary == "zh" {
        // Inspect ONLY parsed BCP-47 script and region subtags (never extension/privateuse payloads).
        if let Some(ref sc) = script {
            if sc == "Hans" {
                return "zh-CN".to_string();
            }
            if sc == "Hant" {
                return "zh-TW".to_string();
            }
        }
        if let Some(ref reg) = region {
            if matches!(reg.as_str(), "TW" | "HK" | "MO") {
                return "zh-TW".to_string();
            }
        }
        return "zh-CN".to_string();
    }

    let mut normalized = Vec::with_capacity(subtags.len());
    normalized.push(primary);
    normalized.extend(extlangs);
    if let Some(sc) = script {
        normalized.push(sc);
    }
    if let Some(reg) = region {
        normalized.push(reg);
    }
    normalized.extend(variants);
    normalized.extend(extensions);
    normalized.extend(privateuse);

    normalized.join("-")
}

/// Compute a deterministic 32-hex-char (128-bit) digest over length-prefixed
/// `(title, detail, verdict_reason)` using standard 128-bit FNV-1a.
///
/// Any modification to `title`, `detail`, or `verdict_reason` (including `None` vs `Some("")`)
/// produces a different hash, automatically invalidating stale cached translations.
pub fn compute_translation_source_hash(
    title: &str,
    detail: &str,
    verdict_reason: Option<&str>,
) -> String {
    const FNV1A_128_OFFSET_BASIS: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
    const FNV1A_128_PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;

    #[inline]
    fn update(hash: &mut u128, bytes: &[u8]) {
        for &b in bytes {
            *hash ^= u128::from(b);
            *hash = hash.wrapping_mul(FNV1A_128_PRIME);
        }
    }

    let mut hash = FNV1A_128_OFFSET_BASIS;

    update(&mut hash, &(title.len() as u64).to_be_bytes());
    update(&mut hash, title.as_bytes());

    update(&mut hash, &(detail.len() as u64).to_be_bytes());
    update(&mut hash, detail.as_bytes());

    match verdict_reason {
        None => update(&mut hash, &[0u8]),
        Some(reason) => {
            update(&mut hash, &[1u8]);
            update(&mut hash, &(reason.len() as u64).to_be_bytes());
            update(&mut hash, reason.as_bytes());
        }
    }

    // Domain trailer ensures full 128-bit avalanche even on single-bit changes at the final byte.
    update(&mut hash, b"graft-i18n-v1");

    format!("{hash:032x}")
}
