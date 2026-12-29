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
