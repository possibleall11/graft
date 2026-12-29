//! Six focused, low-prompt-overhead MCP tools backed by `graft-core`:
//! - `graft_hydrate`
//! - `graft_propose`
//! - `graft_verdict`
//! - `graft_check_redlines`
//! - `graft_complete`
//! - `graft_status`

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use graft_core::{
    CreateNodeInput, EdgeKind, GraftError, GraftStore, Node, NodeKind, NodeStatus, RedlineMatch,
    ToolKind, Topic, UpdateNodeInput, VerdictBy, Workspace, DEFAULT_BRIEF_TOKEN_BUDGET,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::protocol::{CallToolResult, ToolContent, ToolDefinition};

/// Default topic title auto-created if a workspace has no active topic yet.
pub const DEFAULT_TOPIC_TITLE: &str = "Default Topic";

/// Default match limit for `graft_check_redlines` and automatic redline checks in `graft_propose`.
pub const DEFAULT_REDLINE_LIMIT: usize = 8;

/// Maximum allowed match limit for `graft_check_redlines`.
pub const MAX_REDLINE_LIMIT: usize = 50;

/// Maximum allowed `token_budget` for `graft_hydrate`.
pub const MAX_TOKEN_BUDGET: usize = 100_000;

/// Exact set of six exposed MCP tool names.
pub const TOOL_HYDRATE: &str = "graft_hydrate";
pub const TOOL_PROPOSE: &str = "graft_propose";
pub const TOOL_VERDICT: &str = "graft_verdict";
pub const TOOL_CHECK_REDLINES: &str = "graft_check_redlines";
pub const TOOL_COMPLETE: &str = "graft_complete";
pub const TOOL_STATUS: &str = "graft_status";

/// Result of dispatching a `tools/call` invocation.
#[derive(Debug)]
pub enum ToolDispatchError {
    /// Unknown tool name or invalid tool arguments (maps to JSON-RPC `-32602`).
    InvalidParams(String),
}

/// Return the strict JSON Schema tool definitions for `tools/list`.
pub fn tool_definitions() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition {
            name: TOOL_HYDRATE.to_string(),
            description: "Compile and return the deterministic Graft brief and active redlines for the workspace topic.".to_string(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "workspace_path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Workspace root or subdirectory path (defaults to CWD or matching workspace)."
                    },
                    "topic_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Target topic ID (defaults to active topic)."
                    },
                    "focus_node_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Optional node ID whose causal branch is prioritized in the brief."
                    },
                    "token_budget": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_TOKEN_BUDGET,
                        "default": DEFAULT_BRIEF_TOKEN_BUDGET,
                        "description": "Maximum token budget for the compiled brief (default 1800)."
                    }
                }
            }),
        },
        ToolDefinition {
            name: TOOL_PROPOSE.to_string(),
            description: "Create a proposal (or goal/premise/gap) with optional premises (BasedOn), subparts (PartOf), and automatic redline collision warnings.".to_string(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["title"],
                "properties": {
                    "workspace_path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Workspace root or subdirectory path (defaults to CWD or matching workspace)."
                    },
                    "topic_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Target topic ID (defaults to active topic)."
                    },
                    "title": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Concise title for the node."
                    },
                    "detail": {
                        "type": "string",
                        "description": "Detailed rationale, design, or context."
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["goal", "premise", "proposal", "gap"],
                        "default": "proposal",
                        "description": "Node kind to create (default 'proposal')."
                    },
                    "premises": {
                        "type": "array",
                        "items": { "type": "string", "minLength": 1 },
                        "description": "Existing node IDs in this topic or premise statements to auto-create/reuse and link via BasedOn."
                    },
                    "subparts": {
                        "type": "array",
                        "items": { "type": "string", "minLength": 1 },
                        "description": "Child proposal titles to create and link via PartOf."
                    },
                    "parent_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Optional parent node ID to link via PartOf."
                    },
                    "file_anchors": {
                        "type": "array",
                        "items": { "type": "string", "minLength": 1 },
                        "description": "File paths or symbol anchors referenced by this node."
                    },
                    "source_tool": {
                        "type": "string",
                        "enum": ["antigravity", "codex", "claude"],
                        "description": "Originating coding agent tool."
                    },
                    "source_session_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Originating coding agent session identifier."
                    }
                }
            }),
        },
        ToolDefinition {
            name: TOOL_VERDICT.to_string(),
            description: "Accept or reject a node, cascading stale to BasedOn dependents and enforcing Human Authority Locks.".to_string(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["node_id", "status"],
                "properties": {
                    "workspace_path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Optional workspace path to verify node ownership."
                    },
                    "topic_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Optional topic ID to verify node ownership."
                    },
                    "node_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "ID of the node to accept or reject."
                    },
                    "status": {
                        "type": "string",
                        "enum": ["accept", "reject"],
                        "description": "Verdict status ('accept' or 'reject')."
                    },
                    "reason": {
                        "type": "string",
                        "description": "Verdict rationale (required and non-empty when status is 'reject')."
                    },
                    "verdict_by": {
                        "type": "string",
                        "enum": ["agent", "evidence", "auto"],
                        "default": "agent",
                        "description": "Actor issuing the verdict (default 'agent'; 'human' is reserved for the Graft UI)."
                    },
                    "promote_global_redline": {
                        "type": "boolean",
                        "default": false,
                        "description": "When status is 'reject', also promote rationale into the workspace global RedLine pool."
                    }
                }
            }),
        },
        ToolDefinition {
            name: TOOL_CHECK_REDLINES.to_string(),
            description: "Check proposed idea or action text against topic rejected nodes and workspace global redlines.".to_string(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["text"],
                "properties": {
                    "workspace_path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Workspace root or subdirectory path (defaults to CWD or matching workspace)."
                    },
                    "topic_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Target topic ID (defaults to active topic)."
                    },
                    "text": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Proposed idea, design, or action text to check against redlines."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_REDLINE_LIMIT,
                        "default": DEFAULT_REDLINE_LIMIT,
                        "description": "Maximum ranked matches to return (default 8)."
                    }
                }
            }),
        },
        ToolDefinition {
            name: TOOL_COMPLETE.to_string(),
            description: "Mark a node Completed, attaching optional file anchors and a completion note while respecting Human Authority Locks.".to_string(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["node_id"],
                "properties": {
                    "workspace_path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Optional workspace path to verify node ownership."
                    },
                    "topic_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Optional topic ID to verify node ownership."
                    },
                    "node_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "ID of the node to mark Completed."
                    },
                    "file_anchors": {
                        "type": "array",
                        "items": { "type": "string", "minLength": 1 },
                        "description": "File paths or symbol anchors to attach and merge onto the node."
                    },
                    "note": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Optional completion note or verification summary."
                    }
                }
            }),
        },
        ToolDefinition {
            name: TOOL_STATUS.to_string(),
            description: "Return a concise tree summary of the active workspace/topic: goals, counts by status, active redlines, stale nodes, open gaps, and revision.".to_string(),
            input_schema: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "workspace_path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Workspace root or subdirectory path (defaults to CWD or matching workspace)."
                    },
                    "topic_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Target topic ID (defaults to active topic)."
                    }
                }
            }),
        },
    ]
}

/// Map any `GraftError` into a clean, non-crashing MCP `isError: true` result.
pub fn tool_error_from_graft_error(err: &GraftError) -> CallToolResult {
    match err {
        GraftError::HumanLocked { node_id } => CallToolResult::tool_error(
            "human_locked",
            format!(
                "Node `{node_id}` is locked by a Human Authority Lock and cannot be modified by an agent."
            ),
            Some(json!({ "node_id": node_id })),
        ),
        GraftError::NotFound { entity, id } => CallToolResult::tool_error(
            "not_found",
            format!("{entity} `{id}` was not found."),
            Some(json!({ "entity": entity, "id": id })),
        ),
        GraftError::CycleDetected {
            kind,
            from_id,
            to_id,
        } => CallToolResult::tool_error(
            "cycle_detected",
            format!("Adding `{kind}` edge from `{from_id}` to `{to_id}` would create a cycle."),
            Some(json!({ "kind": kind, "from_id": from_id, "to_id": to_id })),
        ),
        GraftError::InvalidInput(msg) => CallToolResult::tool_error("invalid_input", msg, None),
        GraftError::Db(e) => {
            CallToolResult::tool_error("database_error", format!("database error: {e}"), None)
        }
        GraftError::Io(e) => {
            CallToolResult::tool_error("io_error", format!("filesystem error: {e}"), None)
        }
        GraftError::Json(e) => {
            CallToolResult::tool_error("json_error", format!("serialization error: {e}"), None)
        }
        GraftError::TomlEdit(e) => {
            CallToolResult::tool_error("toml_error", format!("toml error: {e}"), None)
        }
        GraftError::Config(msg) => CallToolResult::tool_error("config_error", msg, None),
    }
}

/// Dispatch a `tools/call` invocation to one of the 6 Graft tools.
pub fn dispatch_tool(
    store: &GraftStore,
    default_workspace_path: Option<&Path>,
    name: &str,
    arguments: Value,
) -> Result<CallToolResult, ToolDispatchError> {
    if !arguments.is_object() {
        return Err(ToolDispatchError::InvalidParams(
            "tool `arguments` must be a JSON object".to_string(),
        ));
    }

    match name {
        TOOL_HYDRATE => {
            let args: HydrateArgs = parse_args(name, arguments)?;
            Ok(match handle_hydrate(store, default_workspace_path, args) {
                Ok(res) => res,
                Err(DispatchOrCore::InvalidParams(msg)) => {
                    return Err(ToolDispatchError::InvalidParams(msg));
                }
                Err(DispatchOrCore::Core(e)) => tool_error_from_graft_error(&e),
            })
        }
        TOOL_PROPOSE => {
            let args: ProposeArgs = parse_args(name, arguments)?;
            Ok(match handle_propose(store, default_workspace_path, args) {
                Ok(res) => res,
                Err(DispatchOrCore::InvalidParams(msg)) => {
                    return Err(ToolDispatchError::InvalidParams(msg));
                }
                Err(DispatchOrCore::Core(e)) => tool_error_from_graft_error(&e),
            })
        }
        TOOL_VERDICT => {
            let args: VerdictArgs = parse_args(name, arguments)?;
            Ok(match handle_verdict(store, args) {
                Ok(res) => res,
                Err(DispatchOrCore::InvalidParams(msg)) => {
                    return Err(ToolDispatchError::InvalidParams(msg));
                }
                Err(DispatchOrCore::Core(e)) => tool_error_from_graft_error(&e),
            })
        }
        TOOL_CHECK_REDLINES => {
            let args: CheckRedlinesArgs = parse_args(name, arguments)?;
            Ok(
                match handle_check_redlines(store, default_workspace_path, args) {
                    Ok(res) => res,
                    Err(DispatchOrCore::InvalidParams(msg)) => {
                        return Err(ToolDispatchError::InvalidParams(msg));
                    }
                    Err(DispatchOrCore::Core(e)) => tool_error_from_graft_error(&e),
                },
            )
        }
        TOOL_COMPLETE => {
            let args: CompleteArgs = parse_args(name, arguments)?;
            Ok(match handle_complete(store, args) {
                Ok(res) => res,
                Err(DispatchOrCore::InvalidParams(msg)) => {
                    return Err(ToolDispatchError::InvalidParams(msg));
                }
                Err(DispatchOrCore::Core(e)) => tool_error_from_graft_error(&e),
            })
        }
        TOOL_STATUS => {
            let args: StatusArgs = parse_args(name, arguments)?;
            Ok(match handle_status(store, default_workspace_path, args) {
                Ok(res) => res,
                Err(DispatchOrCore::InvalidParams(msg)) => {
                    return Err(ToolDispatchError::InvalidParams(msg));
                }
                Err(DispatchOrCore::Core(e)) => tool_error_from_graft_error(&e),
            })
        }
        unknown => Err(ToolDispatchError::InvalidParams(format!(
            "unknown tool: `{unknown}`"
        ))),
    }
}

enum DispatchOrCore {
    InvalidParams(String),
    Core(GraftError),
}

impl From<GraftError> for DispatchOrCore {
    fn from(value: GraftError) -> Self {
        Self::Core(value)
    }
}

fn parse_args<T: for<'de> Deserialize<'de>>(
    tool_name: &str,
    arguments: Value,
) -> Result<T, ToolDispatchError> {
    serde_json::from_value(arguments)
        .map_err(|err| ToolDispatchError::InvalidParams(format!("invalid arguments for `{tool_name}`: {err}")))
}

fn validate_optional_non_empty<'a>(
    field: &str,
    val: &'a Option<String>,
) -> Result<Option<&'a str>, DispatchOrCore> {
    match val {
        None => Ok(None),
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                Err(DispatchOrCore::InvalidParams(format!(
                    "`{field}` cannot be empty"
                )))
            } else {
                Ok(Some(trimmed))
            }
        }
    }
}

fn validate_required_non_empty<'a>(field: &str, raw: &'a str) -> Result<&'a str, DispatchOrCore> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        Err(DispatchOrCore::InvalidParams(format!(
            "`{field}` cannot be empty"
        )))
    } else {
        Ok(trimmed)
    }
}

fn validate_string_list(
    field: &str,
    items: Option<Vec<String>>,
) -> Result<Vec<String>, DispatchOrCore> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    if let Some(list) = items {
        for raw in list {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(DispatchOrCore::InvalidParams(format!(
                    "`{field}` entries cannot be empty"
                )));
            }
            if seen.insert(trimmed.to_string()) {
                out.push(trimmed.to_string());
            }
        }
    }
    Ok(out)
}

fn normalize_key(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Returns `true` for standard hyphenated UUID strings (`8-4-4-4-12` ASCII hex).
fn looks_like_uuid(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    for (idx, &b) in bytes.iter().enumerate() {
        if matches!(idx, 8 | 13 | 18 | 23) {
            if b != b'-' {
                return false;
            }
        } else if !b.is_ascii_hexdigit() {
            return false;
        }
    }
    true
}

/// Validate a workspace path against embedded NUL bytes and existing non-directory files.
fn validate_workspace_path_not_file(path: &Path) -> Result<(), DispatchOrCore> {
    let path_str = path.to_string_lossy();
    if path_str.contains('\0') {
        return Err(DispatchOrCore::Core(GraftError::InvalidInput(
            "workspace_path cannot contain NUL bytes".to_string(),
        )));
    }
    if let Ok(meta) = std::fs::metadata(path) {
        if !meta.is_dir() {
            return Err(DispatchOrCore::Core(GraftError::InvalidInput(format!(
                "workspace_path `{path_str}` is not a directory"
            ))));
        }
    }
    Ok(())
}

struct ResolvedScope {
    target_path: Option<PathBuf>,
    workspace: Option<Workspace>,
    topic: Option<Topic>,
    explicit_topic: bool,
}

/// Read-only lookup of the `(Workspace, Topic)` that a tool call targets WITHOUT creating
/// any workspace or topic rows in SQLite. Validates `workspace_path` and `topic_id` ownership
/// up front so failed calls never leave spurious workspaces or `"Default Topic"` rows behind.
fn peek_workspace_and_topic(
    store: &GraftStore,
    default_workspace_path: Option<&Path>,
    workspace_path: Option<&str>,
    topic_id: Option<&str>,
) -> Result<ResolvedScope, DispatchOrCore> {
    if let Some(wp) = workspace_path {
        validate_workspace_path_not_file(Path::new(wp))?;
    }

    if let Some(tid) = topic_id {
        let topic = store.get_topic(tid)?;
        let workspace = store.get_workspace(&topic.workspace_id)?;
        if let Some(wp) = workspace_path {
            let matched = store.find_workspace_for_path(wp)?;
            match matched {
                Some(ws) if ws.id == workspace.id => {}
                _ => {
                    return Err(DispatchOrCore::Core(GraftError::InvalidInput(format!(
                        "topic `{tid}` does not belong to workspace path `{wp}`"
                    ))));
                }
            }
        }
        return Ok(ResolvedScope {
            target_path: None,
            workspace: Some(workspace),
            topic: Some(topic),
            explicit_topic: true,
        });
    }

    let target_path: PathBuf = match workspace_path {
        Some(wp) => PathBuf::from(wp),
        None => match default_workspace_path {
            Some(p) => p.to_path_buf(),
            None => std::env::current_dir().map_err(GraftError::Io)?,
        },
    };
    validate_workspace_path_not_file(&target_path)?;

    match store.find_workspace_for_path(&target_path)? {
        Some(ws) => {
            let active_topic = match store.get_active_topic(&ws.id)? {
                Some(t) if t.status != graft_core::TopicStatus::Archived => Some(t),
                _ => store
                    .list_topics(&ws.id, false)?
                    .into_iter()
                    .find(|t| t.status == graft_core::TopicStatus::Active),
            };
            Ok(ResolvedScope {
                target_path: Some(target_path),
                workspace: Some(ws),
                topic: active_topic,
                explicit_topic: false,
            })
        }
        None => {
            let is_existing_dir = std::fs::metadata(&target_path)
                .map(|m| m.is_dir())
                .unwrap_or(false);
            if !is_existing_dir {
                return Err(DispatchOrCore::Core(GraftError::InvalidInput(format!(
                    "workspace_path `{}` does not exist or is not a directory",
                    target_path.display()
                ))));
            }
            Ok(ResolvedScope {
                target_path: Some(target_path),
                workspace: None,
                topic: None,
                explicit_topic: false,
            })
        }
    }
}

/// Materialize `(Workspace, Topic)` in SQLite after all read-only pre-validations pass.
fn materialize_workspace_and_topic(
    store: &GraftStore,
    scope: ResolvedScope,
) -> Result<(Workspace, Topic), DispatchOrCore> {
    match (scope.workspace, scope.topic) {
        (Some(mut ws), Some(topic)) => {
            if !scope.explicit_topic
                && ws.active_topic_id.as_deref() != Some(topic.id.as_str())
                && topic.status != graft_core::TopicStatus::Archived
            {
                ws = store.set_active_topic(&ws.id, &topic.id)?;
            }
            Ok((ws, topic))
        }
        (Some(ws), None) => {
            let topic = store.ensure_active_topic(&ws.id, DEFAULT_TOPIC_TITLE)?;
            let ws = store.get_workspace(&ws.id)?;
            Ok((ws, topic))
        }
        (None, _) => {
            let target_path = scope.target_path.ok_or_else(|| {
                DispatchOrCore::Core(GraftError::InvalidInput(
                    "workspace_path could not be resolved".to_string(),
                ))
            })?;
            let ws = store.get_or_create_workspace(&target_path, None)?;
            let topic = store.ensure_active_topic(&ws.id, DEFAULT_TOPIC_TITLE)?;
            let ws = store.get_workspace(&ws.id)?;
            Ok((ws, topic))
        }
    }
}

/// Resolve and materialize `(Workspace, Topic)` without creating spurious workspaces when an
/// invalid `topic_id`, mismatched `(workspace_path, topic_id)`, file path, NUL path, or
/// nonexistent unregistered directory is supplied.
fn resolve_workspace_and_topic(
    store: &GraftStore,
    default_workspace_path: Option<&Path>,
    workspace_path: Option<&str>,
    topic_id: Option<&str>,
) -> Result<(Workspace, Topic), DispatchOrCore> {
    let scope = peek_workspace_and_topic(store, default_workspace_path, workspace_path, topic_id)?;
    materialize_workspace_and_topic(store, scope)
}

/// Validate optional `workspace_path` / `topic_id` ownership checks against an existing node
/// without creating any new workspace or topic records.
fn validate_node_scope(
    store: &GraftStore,
    node: &Node,
    workspace_path: Option<&str>,
    topic_id: Option<&str>,
) -> Result<(), DispatchOrCore> {
    if let Some(tid) = topic_id {
        if node.topic_id != tid {
            return Err(DispatchOrCore::Core(GraftError::InvalidInput(format!(
                "node `{}` does not belong to topic `{tid}`",
                node.id
            ))));
        }
    }
    if let Some(wp) = workspace_path {
        validate_workspace_path_not_file(Path::new(wp))?;
        match store.find_workspace_for_path(wp)? {
            Some(ws) if ws.id == node.workspace_id => {}
            _ => {
                return Err(DispatchOrCore::Core(GraftError::InvalidInput(format!(
                    "node `{}` does not belong to workspace path `{wp}`",
                    node.id
                ))));
            }
        }
    }
    Ok(())
}

// =============================================================================
// Tool 1: graft_hydrate
// =============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HydrateArgs {
    #[serde(default)]
    workspace_path: Option<String>,
    #[serde(default)]
    topic_id: Option<String>,
    #[serde(default)]
    focus_node_id: Option<String>,
    #[serde(default)]
    token_budget: Option<usize>,
}

fn handle_hydrate(
    store: &GraftStore,
    default_workspace_path: Option<&Path>,
    args: HydrateArgs,
) -> Result<CallToolResult, DispatchOrCore> {
    let workspace_path = validate_optional_non_empty("workspace_path", &args.workspace_path)?;
    let topic_id = validate_optional_non_empty("topic_id", &args.topic_id)?;
    let focus_node_id = validate_optional_non_empty("focus_node_id", &args.focus_node_id)?;

    let token_budget = args.token_budget.unwrap_or(DEFAULT_BRIEF_TOKEN_BUDGET);
    if token_budget == 0 || token_budget > MAX_TOKEN_BUDGET {
        return Err(DispatchOrCore::InvalidParams(format!(
            "`token_budget` must be between 1 and {MAX_TOKEN_BUDGET}"
        )));
    }

    // Peek existing workspace/topic read-only and validate `focus_node_id` BEFORE creating
    // any workspace or `"Default Topic"` rows in SQLite.
    let scope = peek_workspace_and_topic(store, default_workspace_path, workspace_path, topic_id)?;

    if let Some(fid) = focus_node_id {
        let focus_node = store.get_node(fid)?;
        match scope.topic {
            Some(ref topic) if focus_node.topic_id == topic.id => {}
            Some(ref topic) => {
                return Err(DispatchOrCore::Core(GraftError::InvalidInput(format!(
                    "focus_node_id `{fid}` does not belong to topic `{}`",
                    topic.id
                ))));
            }
            None => {
                return Err(DispatchOrCore::Core(GraftError::InvalidInput(format!(
                    "focus_node_id `{fid}` does not belong to the active topic for this workspace"
                ))));
            }
        }
    }

    let (workspace, topic) = materialize_workspace_and_topic(store, scope)?;
    let brief = store.compile_brief(&workspace.id, &topic.id, focus_node_id, token_budget)?;

    let metadata_json = json!({
        "workspace_id": brief.workspace_id,
        "workspace_name": brief.workspace_name,
        "topic_id": brief.topic_id,
        "topic_title": brief.topic_title,
        "revision": brief.revision,
        "token_budget": brief.token_budget,
        "estimated_tokens": brief.estimated_tokens,
        "truncated_count": brief.truncated_count,
        "included_node_ids": brief.included_node_ids,
        "compile_time_ms": brief.compile_time_ms,
    });

    let structured = json!({
        "workspace_id": brief.workspace_id,
        "workspace_name": brief.workspace_name,
        "topic_id": brief.topic_id,
        "topic_title": brief.topic_title,
        "revision": brief.revision,
        "token_budget": brief.token_budget,
        "estimated_tokens": brief.estimated_tokens,
        "truncated_count": brief.truncated_count,
        "included_node_ids": brief.included_node_ids,
        "section_stats": brief.section_stats,
        "compile_time_ms": brief.compile_time_ms,
        "rendered_markdown": brief.rendered_markdown,
    });

    let metadata_text = serde_json::to_string(&metadata_json).unwrap_or_else(|_| "{}".to_string());
    Ok(CallToolResult::success_with_content(
        vec![
            ToolContent::text(brief.rendered_markdown),
            ToolContent::text(metadata_text),
        ],
        structured,
    ))
}

// =============================================================================
// Tool 2: graft_propose
// =============================================================================

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ProposeKind {
    Goal,
    Premise,
    Proposal,
    Gap,
}

impl From<ProposeKind> for NodeKind {
    fn from(value: ProposeKind) -> Self {
        match value {
            ProposeKind::Goal => NodeKind::Goal,
            ProposeKind::Premise => NodeKind::Premise,
            ProposeKind::Proposal => NodeKind::Proposal,
            ProposeKind::Gap => NodeKind::Gap,
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum McpSourceTool {
    Antigravity,
    Codex,
    Claude,
}

impl From<McpSourceTool> for ToolKind {
    fn from(value: McpSourceTool) -> Self {
        match value {
            McpSourceTool::Antigravity => ToolKind::Antigravity,
            McpSourceTool::Codex => ToolKind::Codex,
            McpSourceTool::Claude => ToolKind::Claude,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProposeArgs {
    #[serde(default)]
    workspace_path: Option<String>,
    #[serde(default)]
    topic_id: Option<String>,
    title: String,
    #[serde(default)]
    detail: Option<String>,
    #[serde(default)]
    kind: Option<ProposeKind>,
    #[serde(default)]
    premises: Option<Vec<String>>,
    #[serde(default)]
    subparts: Option<Vec<String>>,
    #[serde(default)]
    parent_id: Option<String>,
    #[serde(default)]
    file_anchors: Option<Vec<String>>,
    #[serde(default)]
    source_tool: Option<McpSourceTool>,
    #[serde(default)]
    source_session_id: Option<String>,
}

enum PremisePlan {
    ReuseExisting(Box<Node>),
    CreateNew(String),
}

fn handle_propose(
    store: &GraftStore,
    default_workspace_path: Option<&Path>,
    args: ProposeArgs,
) -> Result<CallToolResult, DispatchOrCore> {
    let workspace_path = validate_optional_non_empty("workspace_path", &args.workspace_path)?;
    let topic_id = validate_optional_non_empty("topic_id", &args.topic_id)?;
    let title = validate_required_non_empty("title", &args.title)?;
    let detail = args.detail.as_deref().map(str::trim).unwrap_or("");
    let parent_id = validate_optional_non_empty("parent_id", &args.parent_id)?;
    let source_session_id =
        validate_optional_non_empty("source_session_id", &args.source_session_id)?;
    let premises = validate_string_list("premises", args.premises)?;
    let subparts = validate_string_list("subparts", args.subparts)?;
    let file_anchors = validate_string_list("file_anchors", args.file_anchors)?;

    let kind: NodeKind = args.kind.unwrap_or(ProposeKind::Proposal).into();
    let source_tool: Option<ToolKind> = args.source_tool.map(Into::into);

    // Peek existing workspace/topic read-only and run ALL pre-validations BEFORE creating
    // any workspace, `"Default Topic"`, or node rows in SQLite.
    let scope = peek_workspace_and_topic(store, default_workspace_path, workspace_path, topic_id)?;

    // Pre-validate `parent_id` BEFORE any DB writes.
    if let Some(pid) = parent_id {
        let parent = store.get_node(pid)?;
        match (&scope.workspace, &scope.topic) {
            (Some(ws), Some(t)) if parent.workspace_id == ws.id && parent.topic_id == t.id => {}
            (_, Some(t)) => {
                return Err(DispatchOrCore::Core(GraftError::InvalidInput(format!(
                    "parent_id `{pid}` does not belong to topic `{}`",
                    t.id
                ))));
            }
            _ => {
                return Err(DispatchOrCore::Core(GraftError::InvalidInput(format!(
                    "parent_id `{pid}` does not belong to the active topic for this workspace"
                ))));
            }
        }
    }

    // Pre-plan & pre-validate premises BEFORE any DB writes so dangling UUIDs, cross-topic IDs,
    // and self-duplicate premises fail atomically with zero DB mutations.
    let existing_topic_nodes = match (&scope.topic, premises.is_empty()) {
        (Some(t), false) => store.list_nodes(&t.id)?,
        _ => Vec::new(),
    };
    let mut existing_premises_by_key: HashMap<String, Node> = HashMap::new();
    for node in &existing_topic_nodes {
        if node.kind == NodeKind::Premise && node.status != NodeStatus::Superseded {
            let key = normalize_key(&node.title);
            existing_premises_by_key
                .entry(key)
                .and_modify(|cur| {
                    if node.human_locked && !cur.human_locked {
                        *cur = node.clone();
                    }
                })
                .or_insert_with(|| node.clone());
        }
    }

    let mut premise_plans = Vec::with_capacity(premises.len());
    let mut planned_existing_ids = HashSet::new();
    let mut planned_new_keys = HashSet::new();
    let main_title_key = normalize_key(title);

    for entry in premises {
        match store.get_node(&entry) {
            Ok(existing) => {
                match (&scope.workspace, &scope.topic) {
                    (Some(ws), Some(t))
                        if existing.workspace_id == ws.id && existing.topic_id == t.id => {}
                    (_, Some(t)) => {
                        return Err(DispatchOrCore::Core(GraftError::InvalidInput(format!(
                            "premise node `{}` does not belong to topic `{}`",
                            existing.id, t.id
                        ))));
                    }
                    _ => {
                        return Err(DispatchOrCore::Core(GraftError::InvalidInput(format!(
                            "premise node `{}` does not belong to the active topic for this workspace",
                            existing.id
                        ))));
                    }
                }
                if kind == NodeKind::Premise
                    && existing.kind == NodeKind::Premise
                    && normalize_key(&existing.title) == main_title_key
                {
                    return Err(DispatchOrCore::Core(GraftError::InvalidInput(format!(
                        "premise `{title}` cannot depend on an identically titled premise"
                    ))));
                }
                if planned_existing_ids.insert(existing.id.clone()) {
                    premise_plans.push(PremisePlan::ReuseExisting(Box::new(existing)));
                }
            }
            Err(GraftError::NotFound { .. }) => {
                if looks_like_uuid(&entry) {
                    return Err(DispatchOrCore::Core(GraftError::NotFound {
                        entity: "node",
                        id: entry,
                    }));
                }
                let key = normalize_key(&entry);
                if kind == NodeKind::Premise && key == main_title_key {
                    return Err(DispatchOrCore::Core(GraftError::InvalidInput(format!(
                        "premise `{title}` cannot list itself in `premises`"
                    ))));
                }
                if let Some(existing) = existing_premises_by_key.get(&key) {
                    if planned_existing_ids.insert(existing.id.clone()) {
                        premise_plans.push(PremisePlan::ReuseExisting(Box::new(existing.clone())));
                    }
                } else if planned_new_keys.insert(key) {
                    premise_plans.push(PremisePlan::CreateNew(entry));
                }
            }
            Err(other) => return Err(DispatchOrCore::Core(other)),
        }
    }

    // All pre-validations succeeded — materialize `(Workspace, Topic)` now.
    let (workspace, topic) = materialize_workspace_and_topic(store, scope)?;

    // Run automatic redline collision check across proposed title, detail, premises, and subparts.
    let mut query_parts = vec![title.to_string()];
    if !detail.is_empty() {
        query_parts.push(detail.to_string());
    }
    for plan in &premise_plans {
        match plan {
            PremisePlan::CreateNew(p) => query_parts.push(p.clone()),
            PremisePlan::ReuseExisting(n) => query_parts.push(n.title.clone()),
        }
    }
    for sub_title in &subparts {
        query_parts.push(sub_title.clone());
    }
    let redline_query = query_parts.join("\n");
    let redline_warnings = store.check_redlines(
        &workspace.id,
        Some(&topic.id),
        &redline_query,
        DEFAULT_REDLINE_LIMIT,
    )?;

    // Execute graph creation with best-effort rollback of freshly created nodes on failure.
    let mut created_node_ids: Vec<String> = Vec::new();
    let write_result = (|| -> graft_core::Result<_> {
        let mut main_input = CreateNodeInput::new(&workspace.id, &topic.id, kind, title);
        main_input.detail = detail.to_string();
        main_input.status = NodeStatus::Proposed;
        main_input.verdict_by = Some(VerdictBy::Agent);
        main_input.human_locked = false;
        main_input.source_tool = source_tool;
        main_input.source_session_id = source_session_id.map(String::from);
        main_input.file_anchors = file_anchors.clone();

        let main_node = store.create_node(main_input)?;
        created_node_ids.push(main_node.id.clone());

        let parent_edge_id = if let Some(pid) = parent_id {
            let edge = store.create_edge(&topic.id, &main_node.id, pid, EdgeKind::PartOf)?;
            Some(edge.id)
        } else {
            None
        };

        let mut linked_premises = Vec::with_capacity(premise_plans.len());
        let mut rejected_premise_warnings = Vec::new();
        for plan in premise_plans {
            let (premise_node, reused) = match plan {
                PremisePlan::ReuseExisting(node) => (*node, true),
                PremisePlan::CreateNew(premise_title) => {
                    let mut p_input = CreateNodeInput::new(
                        &workspace.id,
                        &topic.id,
                        NodeKind::Premise,
                        premise_title,
                    );
                    p_input.status = NodeStatus::Proposed;
                    p_input.verdict_by = Some(VerdictBy::Agent);
                    p_input.human_locked = false;
                    p_input.source_tool = source_tool;
                    p_input.source_session_id = source_session_id.map(String::from);
                    let created = store.create_node(p_input)?;
                    created_node_ids.push(created.id.clone());
                    (created, false)
                }
            };

            let edge =
                store.create_edge(&topic.id, &main_node.id, &premise_node.id, EdgeKind::BasedOn)?;

            if premise_node.status == NodeStatus::Rejected {
                rejected_premise_warnings.push(json!({
                    "node_id": premise_node.id,
                    "title": premise_node.title,
                    "verdict_reason": premise_node.verdict_reason,
                }));
            }

            linked_premises.push(json!({
                "node": premise_node,
                "edge_id": edge.id,
                "reused": reused,
            }));
        }

        let mut created_subparts = Vec::with_capacity(subparts.len());
        for sub_title in &subparts {
            let mut s_input =
                CreateNodeInput::new(&workspace.id, &topic.id, NodeKind::Proposal, sub_title);
            s_input.status = NodeStatus::Proposed;
            s_input.verdict_by = Some(VerdictBy::Agent);
            s_input.human_locked = false;
            s_input.source_tool = source_tool;
            s_input.source_session_id = source_session_id.map(String::from);
            let sub_node = store.create_node(s_input)?;
            created_node_ids.push(sub_node.id.clone());

            let edge =
                store.create_edge(&topic.id, &sub_node.id, &main_node.id, EdgeKind::PartOf)?;
            created_subparts.push(json!({
                "node": sub_node,
                "edge_id": edge.id,
            }));
        }

        let updated_topic = store.get_topic(&topic.id)?;
        Ok((
            main_node,
            parent_edge_id,
            linked_premises,
            created_subparts,
            rejected_premise_warnings,
            updated_topic.revision,
        ))
    })();

    let (
        main_node,
        parent_edge_id,
        linked_premises,
        created_subparts,
        rejected_premise_warnings,
        topic_revision,
    ) = match write_result {
        Ok(res) => res,
        Err(err) => {
            rollback_created_nodes(store, &created_node_ids);
            return Err(DispatchOrCore::Core(err));
        }
    };

    let formatted_warnings: Vec<Value> = redline_warnings.iter().map(format_redline_match_json).collect();

    let mut summary = format!(
        "Created {} `{}` ({}) in topic `{}` (r{}).",
        main_node.kind, main_node.id, main_node.title, topic.id, topic_revision
    );
    if !linked_premises.is_empty() {
        summary.push_str(&format!(
            " Linked {} premise(s) via BasedOn.",
            linked_premises.len()
        ));
    }
    if !created_subparts.is_empty() {
        summary.push_str(&format!(
            " Created {} subpart(s) via PartOf.",
            created_subparts.len()
        ));
    }
    if !redline_warnings.is_empty() {
        summary.push_str(&format!(
            "\nWARNING: {} redline collision(s) detected — review before proceeding:",
            redline_warnings.len()
        ));
        for m in &redline_warnings {
            let scope = if m.is_global { "GLOBAL RED-LINE" } else { "REJECTED/RED-LINE" };
            summary.push_str(&format!(
                "\n- [{scope}] {} (`{}`) — Reason: {}",
                m.node.title, m.node.id, m.reason
            ));
        }
    }
    if !rejected_premise_warnings.is_empty() {
        summary.push_str(&format!(
            "\nWARNING: {} linked premise(s) are already Rejected:",
            rejected_premise_warnings.len()
        ));
        for rp in &rejected_premise_warnings {
            let rp_title = rp["title"].as_str().unwrap_or("");
            let rp_id = rp["node_id"].as_str().unwrap_or("");
            let rp_reason = rp["verdict_reason"].as_str().unwrap_or("(no reason)");
            summary.push_str(&format!(
                "\n- [REJECTED PREMISE] {rp_title} (`{rp_id}`) — Reason: {rp_reason}"
            ));
        }
    }

    let mut payload = json!({
        "workspace_id": workspace.id,
        "topic_id": topic.id,
        "topic_revision": topic_revision,
        "node": main_node,
        "parent_edge_id": parent_edge_id,
        "premises": linked_premises,
        "subparts": created_subparts,
        "redline_warnings": formatted_warnings,
    });
    if !rejected_premise_warnings.is_empty() {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert(
                "rejected_premise_warnings".to_string(),
                Value::Array(rejected_premise_warnings),
            );
        }
    }

    Ok(CallToolResult::success(summary, payload))
}

fn rollback_created_nodes(store: &GraftStore, created_node_ids: &[String]) {
    const MAX_ATTEMPTS: usize = 4;
    for nid in created_node_ids.iter().rev() {
        let mut backoff_ms = 10_u64;
        let mut last_err: Option<GraftError> = None;
        for attempt in 1..=MAX_ATTEMPTS {
            match store.delete_node(nid, VerdictBy::Agent) {
                Ok(_) => {
                    last_err = None;
                    break;
                }
                Err(err @ GraftError::Db(_)) if attempt < MAX_ATTEMPTS => {
                    tracing::warn!(
                        node_id = %nid,
                        attempt = attempt,
                        error = %err,
                        "transient DB error rolling back created node; retrying"
                    );
                    last_err = Some(err);
                    std::thread::sleep(std::time::Duration::from_millis(backoff_ms));
                    backoff_ms = backoff_ms.saturating_mul(2);
                }
                Err(err) => {
                    last_err = Some(err);
                    break;
                }
            }
        }
        if let Some(err) = last_err {
            tracing::error!(
                node_id = %nid,
                error = %err,
                "failed to roll back freshly created node after graft_propose error"
            );
        }
    }
}

// =============================================================================
// Tool 3: graft_verdict
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum VerdictDecision {
    Accept,
    Reject,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum McpVerdictActor {
    Agent,
    Evidence,
    Auto,
}

impl From<McpVerdictActor> for VerdictBy {
    fn from(value: McpVerdictActor) -> Self {
        match value {
            McpVerdictActor::Agent => VerdictBy::Agent,
            McpVerdictActor::Evidence => VerdictBy::Evidence,
            McpVerdictActor::Auto => VerdictBy::Auto,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct VerdictArgs {
    #[serde(default)]
    workspace_path: Option<String>,
    #[serde(default)]
    topic_id: Option<String>,
    node_id: String,
    status: VerdictDecision,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    verdict_by: Option<McpVerdictActor>,
    #[serde(default)]
    promote_global_redline: bool,
}

fn handle_verdict(store: &GraftStore, args: VerdictArgs) -> Result<CallToolResult, DispatchOrCore> {
    let workspace_path = validate_optional_non_empty("workspace_path", &args.workspace_path)?;
    let topic_id = validate_optional_non_empty("topic_id", &args.topic_id)?;
    let node_id = validate_required_non_empty("node_id", &args.node_id)?;
    let verdict_by: VerdictBy = args.verdict_by.unwrap_or(McpVerdictActor::Agent).into();

    let trimmed_reason = args
        .reason
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    match args.status {
        VerdictDecision::Accept => {
            if args.promote_global_redline {
                return Err(DispatchOrCore::InvalidParams(
                    "`promote_global_redline` can only be true when `status` is `reject`"
                        .to_string(),
                ));
            }
        }
        VerdictDecision::Reject => {
            if trimmed_reason.is_none() {
                return Err(DispatchOrCore::InvalidParams(
                    "`reason` is required and must be non-empty when `status` is `reject`"
                        .to_string(),
                ));
            }
        }
    }

    let existing = store.get_node(node_id)?;
    validate_node_scope(store, &existing, workspace_path, topic_id)?;

    match args.status {
        VerdictDecision::Accept => {
            let outcome = store.accept_node(node_id, trimmed_reason, verdict_by)?;
            let mut summary = format!(
                "Accepted node `{}` ({}) by `{}` (r{}).",
                outcome.accepted_node.id,
                outcome.accepted_node.title,
                verdict_by,
                outcome.topic_revision
            );
            if !outcome.restored_node_ids.is_empty() {
                summary.push_str(&format!(
                    " Restored {} previously stale dependent(s) to Proposed: {}.",
                    outcome.restored_node_ids.len(),
                    outcome.restored_node_ids.join(", ")
                ));
            }
            let payload = json!({
                "action": "accept",
                "outcome": outcome,
            });
            Ok(CallToolResult::success(summary, payload))
        }
        VerdictDecision::Reject => {
            let reason = trimmed_reason.unwrap_or("");
            let outcome =
                store.reject_node(node_id, reason, verdict_by, args.promote_global_redline)?;
            let mut summary = format!(
                "Rejected node `{}` ({}) by `{}` (r{}) — Reason: {}.",
                outcome.rejected_node.id,
                outcome.rejected_node.title,
                verdict_by,
                outcome.topic_revision,
                reason
            );
            if !outcome.staled_node_ids.is_empty() {
                summary.push_str(&format!(
                    " Cascade-staled {} dependent(s): {}.",
                    outcome.staled_node_ids.len(),
                    outcome.staled_node_ids.join(", ")
                ));
            }
            if !outcome.untouched_sibling_ids.is_empty() {
                summary.push_str(&format!(
                    " Untouched PartOf sibling(s): {}.",
                    outcome.untouched_sibling_ids.join(", ")
                ));
            }
            if let Some(ref gr) = outcome.global_redline {
                let verb = if outcome.global_redline_created {
                    "Promoted"
                } else {
                    "Matched existing"
                };
                summary.push_str(&format!(
                    " {verb} workspace global redline `{}` ({}).",
                    gr.id, gr.title
                ));
            }
            let payload = json!({
                "action": "reject",
                "outcome": outcome,
            });
            Ok(CallToolResult::success(summary, payload))
        }
    }
}

// =============================================================================
// Tool 4: graft_check_redlines
// =============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckRedlinesArgs {
    #[serde(default)]
    workspace_path: Option<String>,
    #[serde(default)]
    topic_id: Option<String>,
    text: String,
    #[serde(default)]
    limit: Option<usize>,
}

fn format_redline_match_json(m: &RedlineMatch) -> Value {
    json!({
        "node_id": m.node.id,
        "topic_id": m.node.topic_id,
        "kind": m.node.kind,
        "status": m.node.status,
        "title": m.node.title,
        "detail": m.node.detail,
        "verdict_reason": m.node.verdict_reason,
        "reason": m.reason,
        "is_global": m.is_global,
        "human_locked": m.node.human_locked,
        "score": m.score,
        "matched_terms": m.matched_terms,
    })
}

fn handle_check_redlines(
    store: &GraftStore,
    default_workspace_path: Option<&Path>,
    args: CheckRedlinesArgs,
) -> Result<CallToolResult, DispatchOrCore> {
    let workspace_path = validate_optional_non_empty("workspace_path", &args.workspace_path)?;
    let topic_id = validate_optional_non_empty("topic_id", &args.topic_id)?;
    let text = validate_required_non_empty("text", &args.text)?;
    let limit = args.limit.unwrap_or(DEFAULT_REDLINE_LIMIT);
    if limit == 0 || limit > MAX_REDLINE_LIMIT {
        return Err(DispatchOrCore::InvalidParams(format!(
            "`limit` must be between 1 and {MAX_REDLINE_LIMIT}"
        )));
    }

    let (workspace, topic) =
        resolve_workspace_and_topic(store, default_workspace_path, workspace_path, topic_id)?;
    let matches = store.check_redlines(&workspace.id, Some(&topic.id), text, limit)?;

    let summary = if matches.is_empty() {
        format!(
            "No redline collisions found in workspace `{}` / topic `{}`.",
            workspace.name, topic.title
        )
    } else {
        let mut lines = Vec::with_capacity(matches.len() + 1);
        lines.push(format!(
            "Found {} redline collision(s) in workspace `{}` / topic `{}`:",
            matches.len(),
            workspace.name,
            topic.title
        ));
        for m in &matches {
            let scope = if m.is_global {
                "GLOBAL RED-LINE"
            } else if m.node.kind == NodeKind::RedLine {
                "TOPIC RED-LINE"
            } else {
                "REJECTED"
            };
            let lock_tag = if m.node.human_locked { " [HUMAN]" } else { "" };
            lines.push(format!(
                "- [{scope}]{lock_tag} {} (`{}`) — Reason: {} (score: {:.2})",
                m.node.title, m.node.id, m.reason, m.score
            ));
        }
        lines.join("\n")
    };

    let formatted: Vec<Value> = matches.iter().map(format_redline_match_json).collect();
    let payload = json!({
        "workspace_id": workspace.id,
        "topic_id": topic.id,
        "query": text,
        "match_count": formatted.len(),
        "has_collisions": !formatted.is_empty(),
        "matches": formatted,
    });

    Ok(CallToolResult::success(summary, payload))
}

// =============================================================================
// Tool 5: graft_complete
// =============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CompleteArgs {
    #[serde(default)]
    workspace_path: Option<String>,
    #[serde(default)]
    topic_id: Option<String>,
    node_id: String,
    #[serde(default)]
    file_anchors: Option<Vec<String>>,
    #[serde(default)]
    note: Option<String>,
}

fn handle_complete(store: &GraftStore, args: CompleteArgs) -> Result<CallToolResult, DispatchOrCore> {
    let workspace_path = validate_optional_non_empty("workspace_path", &args.workspace_path)?;
    let topic_id = validate_optional_non_empty("topic_id", &args.topic_id)?;
    let node_id = validate_required_non_empty("node_id", &args.node_id)?;
    let note = validate_optional_non_empty("note", &args.note)?;
    let new_anchors = validate_string_list("file_anchors", args.file_anchors)?;

    let existing = store.get_node(node_id)?;
    validate_node_scope(store, &existing, workspace_path, topic_id)?;

    if existing.human_locked {
        return Err(DispatchOrCore::Core(GraftError::HumanLocked {
            node_id: existing.id,
        }));
    }
    if existing.kind == NodeKind::RedLine {
        return Err(DispatchOrCore::Core(GraftError::InvalidInput(format!(
            "cannot mark RedLine constraint `{node_id}` as completed"
        ))));
    }
    if existing.status == NodeStatus::Rejected {
        return Err(DispatchOrCore::Core(GraftError::InvalidInput(format!(
            "cannot mark rejected node `{node_id}` as completed; accept it with `graft_verdict` first"
        ))));
    }
    if existing.status == NodeStatus::Stale {
        return Err(DispatchOrCore::Core(GraftError::InvalidInput(format!(
            "cannot mark stale node `{node_id}` as completed; re-verify its premises and accept it with `graft_verdict` first"
        ))));
    }
    if existing.status == NodeStatus::Superseded {
        return Err(DispatchOrCore::Core(GraftError::InvalidInput(format!(
            "cannot mark superseded node `{node_id}` as completed"
        ))));
    }

    // Merge file anchors preserving existing order and deduplicating.
    let mut merged_anchors = Vec::with_capacity(existing.file_anchors.len() + new_anchors.len());
    let mut seen_anchors = HashSet::new();
    for a in existing.file_anchors.iter().chain(new_anchors.iter()) {
        let trimmed = a.trim();
        if !trimmed.is_empty() && seen_anchors.insert(trimmed.to_string()) {
            merged_anchors.push(trimmed.to_string());
        }
    }

    let updated_detail = note.map(|n| {
        let cur = existing.detail.trim();
        if cur.is_empty() {
            n.to_string()
        } else if cur.contains(n) {
            cur.to_string()
        } else {
            format!("{cur}\nCompletion note: {n}")
        }
    });

    let updated = store.update_node(
        node_id,
        UpdateNodeInput {
            detail: updated_detail,
            status: Some(NodeStatus::Completed),
            verdict_reason: note.map(|n| Some(n.to_string())),
            verdict_by: Some(Some(VerdictBy::Agent)),
            file_anchors: Some(merged_anchors),
            actor: Some(VerdictBy::Agent),
            ..Default::default()
        },
    )?;

    let topic = store.get_topic(&updated.topic_id)?;
    let mut summary = format!(
        "Marked {} `{}` ({}) as Completed (r{}).",
        updated.kind, updated.id, updated.title, topic.revision
    );
    if !updated.file_anchors.is_empty() {
        summary.push_str(&format!(
            " Anchors: {}.",
            updated.file_anchors.join(", ")
        ));
    }
    if let Some(n) = note {
        summary.push_str(&format!(" Note: {n}"));
    }

    let payload = json!({
        "node": updated,
        "topic_revision": topic.revision,
    });
    Ok(CallToolResult::success(summary, payload))
}

// =============================================================================
// Tool 6: graft_status
// =============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StatusArgs {
    #[serde(default)]
    workspace_path: Option<String>,
    #[serde(default)]
    topic_id: Option<String>,
}

fn handle_status(
    store: &GraftStore,
    default_workspace_path: Option<&Path>,
    args: StatusArgs,
) -> Result<CallToolResult, DispatchOrCore> {
    let workspace_path = validate_optional_non_empty("workspace_path", &args.workspace_path)?;
    let topic_id = validate_optional_non_empty("topic_id", &args.topic_id)?;

    let (workspace, topic) =
        resolve_workspace_and_topic(store, default_workspace_path, workspace_path, topic_id)?;
    let graph = store.get_topic_graph(&workspace.id, &topic.id)?;

    let mut counts_by_status: BTreeMap<&'static str, usize> = BTreeMap::from([
        ("proposed", 0),
        ("accepted", 0),
        ("rejected", 0),
        ("stale", 0),
        ("superseded", 0),
        ("completed", 0),
    ]);
    let mut counts_by_kind: BTreeMap<&'static str, usize> = BTreeMap::from([
        ("goal", 0),
        ("premise", 0),
        ("proposal", 0),
        ("red_line", 0),
        ("gap", 0),
    ]);

    let mut goals = Vec::new();
    let mut stale_nodes = Vec::new();
    let mut open_gaps = Vec::new();
    let mut redlines_by_id: BTreeMap<String, &Node> = BTreeMap::new();

    for gr in &graph.global_redlines {
        redlines_by_id.insert(gr.id.clone(), gr);
    }

    for node in &graph.nodes {
        *counts_by_status.entry(node.status.as_str()).or_insert(0) += 1;
        *counts_by_kind.entry(node.kind.as_str()).or_insert(0) += 1;

        if node.kind == NodeKind::Goal && node.status != NodeStatus::Superseded {
            goals.push(json!({
                "id": node.id,
                "title": node.title,
                "status": node.status,
                "human_locked": node.human_locked,
            }));
        }
        if node.status == NodeStatus::Stale {
            stale_nodes.push(json!({
                "id": node.id,
                "kind": node.kind,
                "title": node.title,
                "human_locked": node.human_locked,
            }));
        }
        if node.kind == NodeKind::Gap
            && matches!(node.status, NodeStatus::Proposed | NodeStatus::Accepted)
        {
            open_gaps.push(json!({
                "id": node.id,
                "title": node.title,
                "status": node.status,
                "human_locked": node.human_locked,
            }));
        }
        if (node.kind == NodeKind::RedLine
            && !matches!(node.status, NodeStatus::Rejected | NodeStatus::Superseded))
            || (node.kind != NodeKind::RedLine && node.status == NodeStatus::Rejected)
        {
            redlines_by_id.entry(node.id.clone()).or_insert(node);
        }
    }

    let mut active_redline_nodes: Vec<&Node> = redlines_by_id.into_values().collect();
    active_redline_nodes.sort_by(|a, b| {
        b.is_global_redline
            .cmp(&a.is_global_redline)
            .then_with(|| (b.kind == NodeKind::RedLine).cmp(&(a.kind == NodeKind::RedLine)))
            .then_with(|| b.human_locked.cmp(&a.human_locked))
            .then_with(|| a.created_at.cmp(&b.created_at))
            .then_with(|| a.id.cmp(&b.id))
    });

    let active_redlines: Vec<Value> = active_redline_nodes
        .iter()
        .map(|n| {
            let reason = n
                .verdict_reason
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    let d = n.detail.trim();
                    if d.is_empty() {
                        None
                    } else {
                        Some(d)
                    }
                })
                .unwrap_or("");
            json!({
                "id": n.id,
                "kind": n.kind,
                "status": n.status,
                "title": n.title,
                "reason": reason,
                "is_global": n.is_global_redline && n.kind == NodeKind::RedLine,
                "human_locked": n.human_locked,
            })
        })
        .collect();

    let tree_lines = build_concise_tree(&graph.nodes, &graph.edges);

    let mut summary_lines = vec![
        format!(
            "Workspace: {} (`{}`) | Topic: {} (`{}`) | Revision: r{}",
            graph.workspace.name,
            graph.workspace.id,
            graph.topic.title,
            graph.topic.id,
            graph.topic.revision
        ),
        format!(
            "Counts ({} nodes, {} edges): proposed={}, accepted={}, completed={}, stale={}, rejected={}, superseded={}",
            graph.nodes.len(),
            graph.edges.len(),
            counts_by_status["proposed"],
            counts_by_status["accepted"],
            counts_by_status["completed"],
            counts_by_status["stale"],
            counts_by_status["rejected"],
            counts_by_status["superseded"],
        ),
    ];

    if !goals.is_empty() {
        summary_lines.push(format!("Goals ({}):", goals.len()));
        for g in &goals {
            summary_lines.push(format!(
                "  - [{}] {} (`{}`)",
                g["status"].as_str().unwrap_or(""),
                g["title"].as_str().unwrap_or(""),
                g["id"].as_str().unwrap_or("")
            ));
        }
    }
    if !active_redlines.is_empty() {
        summary_lines.push(format!(
            "Active Redlines & Rejected ({}):",
            active_redlines.len()
        ));
        for r in active_redlines.iter().take(10) {
            let scope = if r["is_global"].as_bool().unwrap_or(false) {
                "GLOBAL"
            } else {
                "TOPIC"
            };
            let reason = r["reason"].as_str().unwrap_or("");
            if reason.is_empty() {
                summary_lines.push(format!(
                    "  - [{scope}] {} (`{}`)",
                    r["title"].as_str().unwrap_or(""),
                    r["id"].as_str().unwrap_or("")
                ));
            } else {
                summary_lines.push(format!(
                    "  - [{scope}] {} (`{}`) — {}",
                    r["title"].as_str().unwrap_or(""),
                    r["id"].as_str().unwrap_or(""),
                    reason
                ));
            }
        }
    }
    if !stale_nodes.is_empty() {
        summary_lines.push(format!("Stale Nodes ({}):", stale_nodes.len()));
        for s in &stale_nodes {
            summary_lines.push(format!(
                "  - [{}] {} (`{}`)",
                s["kind"].as_str().unwrap_or(""),
                s["title"].as_str().unwrap_or(""),
                s["id"].as_str().unwrap_or("")
            ));
        }
    }
    if !open_gaps.is_empty() {
        summary_lines.push(format!("Open Gaps ({}):", open_gaps.len()));
        for g in &open_gaps {
            summary_lines.push(format!(
                "  - {} (`{}`)",
                g["title"].as_str().unwrap_or(""),
                g["id"].as_str().unwrap_or("")
            ));
        }
    }
    if !tree_lines.is_empty() {
        summary_lines.push("Tree:".to_string());
        for line in &tree_lines {
            summary_lines.push(format!("  {line}"));
        }
    }

    let payload = json!({
        "workspace": {
            "id": graph.workspace.id,
            "name": graph.workspace.name,
            "root_path": graph.workspace.root_path,
        },
        "topic": {
            "id": graph.topic.id,
            "title": graph.topic.title,
            "status": graph.topic.status,
            "revision": graph.topic.revision,
        },
        "revision": graph.topic.revision,
        "total_nodes": graph.nodes.len(),
        "total_edges": graph.edges.len(),
        "counts_by_status": counts_by_status,
        "counts_by_kind": counts_by_kind,
        "goals": goals,
        "active_redlines": active_redlines,
        "stale_nodes": stale_nodes,
        "open_gaps": open_gaps,
        "tree": tree_lines,
    });

    Ok(CallToolResult::success(summary_lines.join("\n"), payload))
}

pub fn build_concise_tree(nodes: &[Node], edges: &[graft_core::Edge]) -> Vec<String> {
    if nodes.is_empty() {
        return Vec::new();
    }

    let nodes_by_id: HashMap<&str, &Node> = nodes.iter().map(|n| (n.id.as_str(), n)).collect();
    let mut children_by_parent: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut has_parent: HashSet<&str> = HashSet::new();
    let mut based_on_by_node: HashMap<&str, Vec<&str>> = HashMap::new();

    for edge in edges {
        if !nodes_by_id.contains_key(edge.from_id.as_str())
            || !nodes_by_id.contains_key(edge.to_id.as_str())
        {
            continue;
        }
        match edge.kind {
            EdgeKind::PartOf => {
                children_by_parent
                    .entry(edge.to_id.as_str())
                    .or_default()
                    .push(edge.from_id.as_str());
                has_parent.insert(edge.from_id.as_str());
            }
            EdgeKind::BasedOn => {
                based_on_by_node
                    .entry(edge.from_id.as_str())
                    .or_default()
                    .push(edge.to_id.as_str());
            }
            _ => {}
        }
    }

    let roots: Vec<&str> = nodes
        .iter()
        .filter(|n| !has_parent.contains(n.id.as_str()))
        .map(|n| n.id.as_str())
        .collect();

    struct TreeRenderer<'a> {
        nodes_by_id: HashMap<&'a str, &'a Node>,
        children_by_parent: HashMap<&'a str, Vec<&'a str>>,
        based_on_by_node: HashMap<&'a str, Vec<&'a str>>,
        path: HashSet<&'a str>,
        emitted_global: HashSet<&'a str>,
        lines: Vec<String>,
    }

    impl<'a> TreeRenderer<'a> {
        const MAX_TREE_LINES: usize = 60;

        fn render_node(&mut self, node_id: &'a str, depth: usize) {
            if self.lines.len() >= Self::MAX_TREE_LINES || !self.path.insert(node_id) {
                return;
            }
            let Some(&node) = self.nodes_by_id.get(node_id) else {
                self.path.remove(node_id);
                return;
            };
            self.emitted_global.insert(node_id);

            let indent = "  ".repeat(depth);
            let lock = if node.human_locked { " [HUMAN]" } else { "" };
            let deps = match self.based_on_by_node.get(node_id) {
                Some(ids) if !ids.is_empty() => format!(" -> based_on:[{}]", ids.join(",")),
                _ => String::new(),
            };
            self.lines.push(format!(
                "{indent}- [{}|{}]{lock} {} (`{}`){deps}",
                node.kind, node.status, node.title, node.id
            ));

            if let Some(children) = self.children_by_parent.get(node_id).cloned() {
                for child_id in children {
                    self.render_node(child_id, depth + 1);
                }
            }
            self.path.remove(node_id);
        }
    }

    let mut renderer = TreeRenderer {
        nodes_by_id,
        children_by_parent,
        based_on_by_node,
        path: HashSet::new(),
        emitted_global: HashSet::new(),
        lines: Vec::new(),
    };

    for root_id in roots {
        renderer.render_node(root_id, 0);
    }

    // Render any remaining nodes (e.g., disconnected PartOf cycles alongside existing roots).
    for node in nodes {
        if renderer.lines.len() >= TreeRenderer::MAX_TREE_LINES {
            break;
        }
        if !renderer.emitted_global.contains(node.id.as_str()) {
            renderer.render_node(node.id.as_str(), 0);
        }
    }

    if renderer.emitted_global.len() < nodes.len()
        && renderer.lines.len() >= TreeRenderer::MAX_TREE_LINES
    {
        renderer.lines.push(format!(
            "... ({} more node(s) omitted)",
            nodes.len() - renderer.emitted_global.len()
        ));
    }

    renderer.lines
}
