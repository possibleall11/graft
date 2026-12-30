//! Complete typed Tauri 2 IPC command surface for Graft's `"main"` sidebar and
//! `"pill"` floating Dynamic Micro-Pill.
//!
//! All SQLite, filesystem, and subprocess commands are `async fn` and offload blocking
//! I/O to `tokio::task::spawn_blocking` so neither the macOS AppKit main thread nor
//! Tokio async worker threads ever stall.

use std::collections::HashMap;

use graft_core::config_bridge::ConfigWriteResult;
use graft_core::{
    AcceptOutcome, CausalChain, ClearAutoNodesOutcome, CompiledBrief, CreateNodeInput, Edge,
    EdgeKind, ExportResult, Node, NodeKind, NodeStatus, NodeTranslation, RedlineMatch,
    RejectionOutcome, Session, ToolKind, Topic, TopicGraph, UpdateNodeInput, VerdictBy, Workspace,
};
use graft_proxy::SawtoothConfig;
use graft_watcher::{CliDistillerStatus, TranslateStats};
use serde::{Deserialize, Deserializer, Serialize};
use tauri::{AppHandle, Emitter, State};
use tracing::warn;

use crate::handoff::{
    self, HandoffOptions, HandoffResult, HandoffTarget, SystemHandoffExecutor,
};
use crate::integrations::{self, IntegrationsStatus};
use crate::state::{
    AppSettings, AppState, DashboardState, DistillBackfillResult, GraphUpdatedEvent, ProxyStatus,
    EVENT_DISTILL_COMPLETED, EVENT_HANDOFF_RESULT, EVENT_SETTINGS_UPDATED,
};
use crate::window::{self, WindowGeometry};

/// Basic runtime metadata exposed for diagnostics and version badges.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeInfo {
    pub version: &'static str,
    pub proxy_addr: String,
}

/// Ergonomic IPC payload for `create_node` (compatible with full `CreateNodeInput` while
/// defaulting optional fields cleanly for human-authored desktop UI nodes).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateNodePayload {
    #[serde(default)]
    pub id: Option<String>,
    pub workspace_id: String,
    pub topic_id: String,
    pub kind: NodeKind,
    pub title: String,
    #[serde(default)]
    pub detail: String,
    #[serde(default = "default_node_status")]
    pub status: NodeStatus,
    #[serde(default)]
    pub verdict_reason: Option<String>,
    #[serde(default)]
    pub verdict_by: Option<VerdictBy>,
    #[serde(default)]
    pub is_global_redline: bool,
    #[serde(default = "default_human_locked")]
    pub human_locked: bool,
    #[serde(default)]
    pub source_tool: Option<ToolKind>,
    #[serde(default)]
    pub source_session_id: Option<String>,
    #[serde(default)]
    pub file_anchors: Vec<String>,
    #[serde(default)]
    pub confidence: Option<f64>,
}

fn default_node_status() -> NodeStatus {
    NodeStatus::Proposed
}

fn default_human_locked() -> bool {
    true
}

impl CreateNodePayload {
    /// Convert into `graft_core::CreateNodeInput`, applying human-authority defaults
    /// when invoked from the desktop UI.
    pub fn into_core_input(self) -> CreateNodeInput {
        let verdict_by = self.verdict_by.or(Some(VerdictBy::Human));
        let source_tool = self.source_tool.or(Some(ToolKind::Human));
        CreateNodeInput {
            id: self.id,
            workspace_id: self.workspace_id,
            topic_id: self.topic_id,
            kind: self.kind,
            title: self.title,
            detail: self.detail,
            status: self.status,
            verdict_reason: self.verdict_reason,
            verdict_by,
            is_global_redline: self.is_global_redline,
            human_locked: self.human_locked || verdict_by == Some(VerdictBy::Human),
            source_tool,
            source_session_id: self.source_session_id,
            file_anchors: self.file_anchors,
            confidence: self.confidence,
        }
    }
}

/// Custom deserializer so JSON distinguishes an omitted field (`None` = keep existing)
/// from an explicit `null` (`Some(None)` = clear field) and a concrete value (`Some(Some(v))`).
fn deserialize_double_option<'de, T, D>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    T: Deserialize<'de>,
    D: Deserializer<'de>,
{
    Deserialize::deserialize(deserializer).map(Some)
}

/// Ergonomic IPC payload for `update_node` (always executed with `VerdictBy::Human` actor).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UpdateNodePayload {
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub detail: Option<String>,
    #[serde(default)]
    pub status: Option<NodeStatus>,
    #[serde(default, deserialize_with = "deserialize_double_option")]
    pub verdict_reason: Option<Option<String>>,
    #[serde(default, deserialize_with = "deserialize_double_option")]
    pub verdict_by: Option<Option<VerdictBy>>,
    #[serde(default)]
    pub is_global_redline: Option<bool>,
    #[serde(default)]
    pub human_locked: Option<bool>,
    #[serde(default)]
    pub file_anchors: Option<Vec<String>>,
    #[serde(default, deserialize_with = "deserialize_double_option")]
    pub confidence: Option<Option<f64>>,
}

impl UpdateNodePayload {
    pub fn into_core_input(self) -> UpdateNodeInput {
        UpdateNodeInput {
            title: self.title,
            detail: self.detail,
            status: self.status,
            verdict_reason: self.verdict_reason,
            verdict_by: self.verdict_by,
            is_global_redline: self.is_global_redline,
            human_locked: self.human_locked,
            file_anchors: self.file_anchors,
            confidence: self.confidence,
            actor: Some(VerdictBy::Human),
        }
    }
}

// =============================================================================
// Runtime & Dashboard
// =============================================================================

#[tauri::command]
pub fn get_runtime_info(state: State<'_, AppState>) -> RuntimeInfo {
    RuntimeInfo {
        version: graft_core::VERSION,
        proxy_addr: state.proxy_telemetry().snapshot().bind_addr,
    }
}

#[tauri::command]
pub async fn get_dashboard_state(state: State<'_, AppState>) -> Result<DashboardState, String> {
    state.build_dashboard_state_async().await
}

// =============================================================================
// Workspaces & Topics
// =============================================================================

#[tauri::command]
pub async fn list_workspaces(state: State<'_, AppState>) -> Result<Vec<Workspace>, String> {
    state
        .with_store_blocking(|store| store.list_workspaces().map_err(|e| e.to_string()))
        .await
}

#[tauri::command]
pub async fn create_workspace(
    app: AppHandle,
    state: State<'_, AppState>,
    root_path: String,
    name: Option<String>,
) -> Result<Workspace, String> {
    let ws = state
        .with_store_blocking(move |store| {
            let created = store
                .get_or_create_workspace(&root_path, name.as_deref())
                .map_err(|e| e.to_string())?;
            if created.active_topic_id.is_none() {
                store
                    .ensure_active_topic(&created.id, "General")
                    .map_err(|e| e.to_string())?;
            }
            store
                .get_workspace(&created.id)
                .map_err(|e| e.to_string())
        })
        .await?;

    let ws = state.set_active_workspace_async(ws.id).await?;
    state.emit_graph_updated(
        &app,
        Some(ws.id.clone()),
        ws.active_topic_id.clone(),
        None,
        "workspace_created",
    );
    Ok(ws)
}

#[tauri::command]
pub async fn set_active_workspace(
    app: AppHandle,
    state: State<'_, AppState>,
    workspace_id: String,
) -> Result<Workspace, String> {
    let ws = state.set_active_workspace_async(workspace_id).await?;
    state.emit_graph_updated(
        &app,
        Some(ws.id.clone()),
        ws.active_topic_id.clone(),
        None,
        "workspace_switched",
    );
    Ok(ws)
}

#[tauri::command]
pub async fn list_topics(
    state: State<'_, AppState>,
    workspace_id: String,
    include_archived: Option<bool>,
) -> Result<Vec<Topic>, String> {
    let inc = include_archived.unwrap_or(false);
    state
        .with_store_blocking(move |store| {
            store
                .list_topics(&workspace_id, inc)
                .map_err(|e| e.to_string())
        })
        .await
}

#[tauri::command]
pub async fn create_topic(
    app: AppHandle,
    state: State<'_, AppState>,
    workspace_id: String,
    title: String,
    summary: Option<String>,
) -> Result<Topic, String> {
    let topic = state
        .create_topic_async(workspace_id, title, summary)
        .await?;

    state.emit_graph_updated(
        &app,
        Some(topic.workspace_id.clone()),
        Some(topic.id.clone()),
        Some(topic.revision),
        "topic_created",
    );
    Ok(topic)
}

#[tauri::command]
pub async fn set_active_topic(
    app: AppHandle,
    state: State<'_, AppState>,
    workspace_id: String,
    topic_id: String,
) -> Result<Workspace, String> {
    let ws = state.set_active_topic_async(workspace_id, topic_id).await?;

    state.emit_graph_updated(
        &app,
        Some(ws.id.clone()),
        ws.active_topic_id.clone(),
        None,
        "topic_switched",
    );
    Ok(ws)
}

#[tauri::command]
pub async fn rebind_session_topic(
    app: AppHandle,
    state: State<'_, AppState>,
    log_path: String,
    workspace_id: String,
    topic_id: String,
) -> Result<Session, String> {
    let (updated, revision) = state
        .rebind_session_topic_async(log_path, workspace_id, topic_id)
        .await?;

    let payload = GraphUpdatedEvent {
        workspace_id: updated.workspace_id.clone(),
        topic_id: updated.topic_id.clone(),
        revision,
        reason: "session_rebound".to_string(),
        previous_workspace_id: None,
        previous_topic_id: None,
        workspace_name: None,
        topic_title: None,
        source_tool: Some(updated.tool),
        session_id: Some(updated.id.clone()),
        log_path: Some(updated.log_path.clone()),
    };
    state.emit_graph_updated_event(&app, &payload);
    Ok(updated)
}

#[tauri::command]
pub async fn archive_topic(
    app: AppHandle,
    state: State<'_, AppState>,
    topic_id: String,
) -> Result<Topic, String> {
    let topic = state
        .with_store_blocking(move |store| {
            store
                .archive_topic(&topic_id)
                .map_err(|e| e.to_string())
        })
        .await?;

    state.emit_graph_updated(
        &app,
        Some(topic.workspace_id.clone()),
        Some(topic.id.clone()),
        Some(topic.revision),
        "topic_archived",
    );
    Ok(topic)
}

// =============================================================================
// Reasoning Graph CRUD, Verdicts & Red-Lines
// =============================================================================

#[tauri::command]
pub async fn get_topic_graph(
    state: State<'_, AppState>,
    topic_id: String,
) -> Result<TopicGraph, String> {
    state
        .with_store_blocking(move |store| {
            let topic = store.get_topic(&topic_id).map_err(|e| e.to_string())?;
            store
                .get_topic_graph(&topic.workspace_id, &topic.id)
                .map_err(|e| e.to_string())
        })
        .await
}

#[tauri::command]
pub async fn create_node(
    app: AppHandle,
    state: State<'_, AppState>,
    input: CreateNodePayload,
) -> Result<Node, String> {
    let core_input = input.into_core_input();
    let (node, revision) = state
        .with_store_blocking(move |store| {
            let node = store.create_node(core_input).map_err(|e| e.to_string())?;
            let rev = store.get_topic(&node.topic_id).ok().map(|t| t.revision);
            Ok((node, rev))
        })
        .await?;

    state.emit_graph_updated(
        &app,
        Some(node.workspace_id.clone()),
        Some(node.topic_id.clone()),
        revision,
        "node_created",
    );
    Ok(node)
}

#[tauri::command]
pub async fn update_node(
    app: AppHandle,
    state: State<'_, AppState>,
    node_id: String,
    input: UpdateNodePayload,
) -> Result<Node, String> {
    let core_input = input.into_core_input();
    let (node, revision) = state
        .with_store_blocking(move |store| {
            let node = store
                .update_node(&node_id, core_input)
                .map_err(|e| e.to_string())?;
            let rev = store.get_topic(&node.topic_id).ok().map(|t| t.revision);
            Ok((node, rev))
        })
        .await?;

    state.emit_graph_updated(
        &app,
        Some(node.workspace_id.clone()),
        Some(node.topic_id.clone()),
        revision,
        "node_updated",
    );
    Ok(node)
}

#[tauri::command]
pub async fn delete_node(
    app: AppHandle,
    state: State<'_, AppState>,
    node_id: String,
) -> Result<bool, String> {
    let (deleted, meta) = state
        .with_store_blocking(move |store| {
            let existing = store.get_node(&node_id).ok();
            let deleted = store
                .delete_node(&node_id, VerdictBy::Human)
                .map_err(|e| e.to_string())?;
            let rev = existing
                .as_ref()
                .and_then(|n| store.get_topic(&n.topic_id).ok().map(|t| t.revision));
            Ok((
                deleted,
                existing.map(|n| (n.workspace_id, n.topic_id, rev)),
            ))
        })
        .await?;

    if deleted {
        if let Some((ws_id, tid, rev)) = meta {
            state.emit_graph_updated(&app, Some(ws_id), Some(tid), rev, "node_deleted");
        }
    }
    Ok(deleted)
}

#[tauri::command]
pub async fn create_edge(
    app: AppHandle,
    state: State<'_, AppState>,
    topic_id: String,
    from_id: String,
    to_id: String,
    kind: EdgeKind,
    note: Option<String>,
) -> Result<Edge, String> {
    let _ = note;
    let (edge, ws_id, revision) = state
        .with_store_blocking(move |store| {
            let edge = store
                .create_edge(&topic_id, &from_id, &to_id, kind)
                .map_err(|e| e.to_string())?;
            let topic = store.get_topic(&edge.topic_id).ok();
            Ok((
                edge,
                topic.as_ref().map(|t| t.workspace_id.clone()),
                topic.map(|t| t.revision),
            ))
        })
        .await?;

    state.emit_graph_updated(
        &app,
        ws_id,
        Some(edge.topic_id.clone()),
        revision,
        "edge_created",
    );
    Ok(edge)
}

#[tauri::command]
pub async fn delete_edge(
    app: AppHandle,
    state: State<'_, AppState>,
    edge_id: String,
) -> Result<bool, String> {
    let (deleted, meta) = state
        .with_store_blocking(move |store| {
            let existing = store.get_edge(&edge_id).ok();
            let deleted = store.delete_edge(&edge_id).map_err(|e| e.to_string())?;
            let info = existing.and_then(|e| {
                store
                    .get_topic(&e.topic_id)
                    .ok()
                    .map(|t| (t.workspace_id, t.id, t.revision))
            });
            Ok((deleted, info))
        })
        .await?;

    if deleted {
        if let Some((ws_id, tid, rev)) = meta {
            state.emit_graph_updated(&app, Some(ws_id), Some(tid), Some(rev), "edge_deleted");
        }
    }
    Ok(deleted)
}

#[tauri::command]
pub async fn accept_node(
    app: AppHandle,
    state: State<'_, AppState>,
    node_id: String,
    reason: Option<String>,
) -> Result<AcceptOutcome, String> {
    let outcome = state
        .with_store_blocking(move |store| {
            store
                .accept_node(&node_id, reason.as_deref(), VerdictBy::Human)
                .map_err(|e| e.to_string())
        })
        .await?;

    state.emit_graph_updated(
        &app,
        Some(outcome.accepted_node.workspace_id.clone()),
        Some(outcome.accepted_node.topic_id.clone()),
        Some(outcome.topic_revision),
        "node_accepted",
    );
    Ok(outcome)
}

#[tauri::command]
pub async fn reject_node(
    app: AppHandle,
    state: State<'_, AppState>,
    node_id: String,
    reason: String,
    promote_global_redline: Option<bool>,
) -> Result<RejectionOutcome, String> {
    let promote = promote_global_redline.unwrap_or(false);
    let outcome = state
        .with_store_blocking(move |store| {
            store
                .reject_node(&node_id, &reason, VerdictBy::Human, promote)
                .map_err(|e| e.to_string())
        })
        .await?;

    state.emit_graph_updated(
        &app,
        Some(outcome.rejected_node.workspace_id.clone()),
        Some(outcome.rejected_node.topic_id.clone()),
        Some(outcome.topic_revision),
        "node_rejected",
    );
    Ok(outcome)
}

#[tauri::command]
pub async fn check_redlines(
    state: State<'_, AppState>,
    workspace_id: String,
    topic_id: Option<String>,
    text: String,
    limit: Option<usize>,
) -> Result<Vec<RedlineMatch>, String> {
    let max_results = limit.unwrap_or(10);
    state
        .with_store_blocking(move |store| {
            store
                .check_redlines(&workspace_id, topic_id.as_deref(), &text, max_results)
                .map_err(|e| e.to_string())
        })
        .await
}

#[tauri::command]
pub async fn get_causal_chain(
    state: State<'_, AppState>,
    node_id: String,
) -> Result<CausalChain, String> {
    state
        .with_store_blocking(move |store| {
            store
                .get_causal_chain(&node_id)
                .map_err(|e| e.to_string())
        })
        .await
}

// =============================================================================
// Brief Compilation, Project Export & Lossless Handoff
// =============================================================================

#[tauri::command]
pub async fn compile_brief(
    state: State<'_, AppState>,
    workspace_id: String,
    topic_id: String,
    focus_node_id: Option<String>,
    token_budget: Option<usize>,
) -> Result<CompiledBrief, String> {
    let budget = token_budget.unwrap_or_else(|| state.settings().default_brief_token_budget);
    state
        .with_store_blocking(move |store| {
            store
                .compile_brief(&workspace_id, &topic_id, focus_node_id.as_deref(), budget)
                .map_err(|e| e.to_string())
        })
        .await
}

#[tauri::command]
pub async fn export_topic_to_project(
    state: State<'_, AppState>,
    workspace_id: String,
    topic_id: String,
    target_dir: Option<String>,
) -> Result<ExportResult, String> {
    let budget = state.settings().default_brief_token_budget;
    state
        .with_store_blocking(move |store| {
            let dir = match target_dir
                .map(|d| d.trim().to_string())
                .filter(|d| !d.is_empty())
            {
                Some(explicit) => explicit,
                None => {
                    let ws = store
                        .get_workspace(&workspace_id)
                        .map_err(|e| e.to_string())?;
                    ws.root_path
                }
            };
            store
                .export_to_project_with_budget(&workspace_id, &topic_id, &dir, budget)
                .map_err(|e| e.to_string())
        })
        .await
}

/// Shared async helper invoked by both IPC commands and the system tray menu.
pub async fn perform_handoff(
    app: &AppHandle,
    state: &AppState,
    target: HandoffTarget,
    workspace_id: Option<String>,
    topic_id: Option<String>,
    focus_node_id: Option<String>,
    token_budget: Option<usize>,
) -> Result<HandoffResult, String> {
    let settings = state.settings();
    let budget = token_budget.unwrap_or(settings.default_brief_token_budget);
    let (ws_id, tid) = state
        .resolve_active_workspace_and_topic_async(workspace_id, topic_id)
        .await?;

    // Compile deterministic brief off-thread and release SQLite mutex BEFORE OS automation.
    let ws_for_prep = ws_id.clone();
    let tid_for_prep = tid.clone();
    let prepared = state
        .with_store_blocking(move |store| {
            handoff::prepare_handoff_brief(
                store,
                target,
                &ws_for_prep,
                &tid_for_prep,
                focus_node_id.as_deref(),
                budget,
            )
        })
        .await?;

    let opts = HandoffOptions {
        auto_send_enter: settings.auto_send_enter,
        preferred_antigravity_app: settings.antigravity_app_name,
        token_budget: budget,
    };

    let result = tokio::task::spawn_blocking(move || {
        handoff::run_handoff_action(prepared, &opts, &SystemHandoffExecutor)
    })
    .await
    .map_err(|e| format!("handoff worker join error: {e}"))??;

    // Mark active sessions for `(ws_id, target.to_tool_kind())` inactive after handoff succeeds.
    let ws_for_deact = ws_id.clone();
    if let Err(err) = state
        .with_store_blocking(move |store| {
            handoff::deactivate_handed_off_sessions(store, &ws_for_deact, target)
        })
        .await
    {
        warn!(error = %err, workspace_id = %ws_id, "failed to deactivate handed-off sessions");
    }

    let _ = app.emit(EVENT_HANDOFF_RESULT, &result);
    Ok(result)
}

#[tauri::command]
pub async fn handoff_antigravity(
    app: AppHandle,
    state: State<'_, AppState>,
    workspace_id: Option<String>,
    topic_id: Option<String>,
    focus_node_id: Option<String>,
    token_budget: Option<usize>,
) -> Result<HandoffResult, String> {
    perform_handoff(
        &app,
        &state,
        HandoffTarget::Antigravity,
        workspace_id,
        topic_id,
        focus_node_id,
        token_budget,
    )
    .await
}

#[tauri::command]
pub async fn handoff_to_tool(
    app: AppHandle,
    state: State<'_, AppState>,
    target: String,
    workspace_id: Option<String>,
    topic_id: Option<String>,
    focus_node_id: Option<String>,
    token_budget: Option<usize>,
) -> Result<HandoffResult, String> {
    let parsed_target = HandoffTarget::parse(&target)?;
    perform_handoff(
        &app,
        &state,
        parsed_target,
        workspace_id,
        topic_id,
        focus_node_id,
        token_budget,
    )
    .await
}

#[tauri::command]
pub fn check_accessibility_permission() -> Result<bool, String> {
    Ok(handoff::is_accessibility_trusted())
}

#[tauri::command]
pub async fn open_accessibility_settings() -> Result<(), String> {
    tokio::task::spawn_blocking(handoff::open_accessibility_settings)
        .await
        .map_err(|e| format!("failed to launch settings helper: {e}"))?
}

// =============================================================================
// Dual-Window Controls (pure AppKit main-thread window ops stay sync)
// =============================================================================

#[tauri::command]
pub fn toggle_main_window(app: AppHandle) -> Result<bool, String> {
    window::toggle_main_window(&app)
}

#[tauri::command]
pub fn show_main_window(app: AppHandle) -> Result<(), String> {
    window::show_main_window(&app)
}

#[tauri::command]
pub fn hide_pill_window(app: AppHandle) -> Result<(), String> {
    window::hide_pill_window(&app)
}

#[tauri::command]
pub fn show_pill_window(app: AppHandle) -> Result<(), String> {
    window::show_pill_window(&app)
}

#[tauri::command]
pub async fn set_main_panel_mode(app: AppHandle, mode: String) -> Result<WindowGeometry, String> {
    window::set_main_panel_mode(&app, &mode).await
}

#[tauri::command]
pub async fn resize_pill_window(
    app: AppHandle,
    width: f64,
    height: f64,
    anchor_right: Option<bool>,
) -> Result<WindowGeometry, String> {
    window::resize_pill_window(&app, width, height, anchor_right.unwrap_or(true)).await
}

// =============================================================================
// Sawtooth Proxy Controls
// =============================================================================

#[tauri::command]
pub async fn get_proxy_status(state: State<'_, AppState>) -> Result<ProxyStatus, String> {
    Ok(state.proxy_status_async().await)
}

#[tauri::command]
pub async fn update_sawtooth_config(
    app: AppHandle,
    state: State<'_, AppState>,
    config: SawtoothConfig,
) -> Result<SawtoothConfig, String> {
    let (saved, settings_changed) = state.update_sawtooth_config_async(config).await?;
    if settings_changed {
        let redacted = state.settings_for_ipc();
        let _ = app.emit(EVENT_SETTINGS_UPDATED, &redacted);
    }
    Ok(saved)
}

#[tauri::command]
pub fn trigger_manual_fold(state: State<'_, AppState>) -> Result<bool, String> {
    state.proxy_telemetry().trigger_manual_fold();
    Ok(true)
}

#[tauri::command]
pub async fn toggle_proxy(
    state: State<'_, AppState>,
    enabled: bool,
) -> Result<ProxyStatus, String> {
    if enabled {
        state.start_proxy().await
    } else {
        state.stop_proxy().await
    }
}

// =============================================================================
// Application Settings (always redacted on IPC & events)
// =============================================================================

#[tauri::command]
pub fn get_settings(state: State<'_, AppState>) -> Result<AppSettings, String> {
    Ok(state.settings_for_ipc())
}

#[tauri::command]
pub async fn update_settings(
    app: AppHandle,
    state: State<'_, AppState>,
    settings: AppSettings,
) -> Result<AppSettings, String> {
    let outcome = state.update_settings_with_meta(settings).await?;
    let redacted = outcome.settings.redacted_for_ipc();
    let _ = app.emit(EVENT_SETTINGS_UPDATED, &redacted);

    if outcome.display_language_changed && outcome.settings.distiller.enabled {
        state.spawn_background_active_topic_translation(app.clone());
    }

    Ok(redacted)
}

// =============================================================================
// Display Translation Layer & Safe Auto-Node Cleanup
// =============================================================================

#[tauri::command]
pub async fn translate_topic_now(
    app: AppHandle,
    state: State<'_, AppState>,
    topic_id: Option<String>,
    target_lang: Option<String>,
) -> Result<TranslateStats, String> {
    let outcome = state.translate_topic_async(topic_id, target_lang).await?;
    if outcome.stats.translated > 0 && !state.is_quitting() {
        state.emit_graph_updated(
            &app,
            Some(outcome.workspace_id),
            Some(outcome.topic_id),
            outcome.topic_revision,
            "translated",
        );
    }
    Ok(outcome.stats)
}

#[tauri::command]
pub async fn clear_topic_auto_nodes(
    app: AppHandle,
    state: State<'_, AppState>,
    topic_id: Option<String>,
) -> Result<ClearAutoNodesOutcome, String> {
    let (workspace_id, outcome) = state.clear_topic_auto_nodes_async(topic_id).await?;
    if outcome.deleted_count > 0 && !state.is_quitting() {
        state.emit_graph_updated(
            &app,
            Some(workspace_id),
            Some(outcome.topic_id.clone()),
            Some(outcome.new_revision),
            "cleared_auto_nodes",
        );
    }
    Ok(outcome)
}

#[tauri::command]
pub async fn list_topic_translations(
    state: State<'_, AppState>,
    topic_id: String,
    target_lang: Option<String>,
) -> Result<HashMap<String, NodeTranslation>, String> {
    state
        .list_topic_translations_async(topic_id, target_lang)
        .await
}

// =============================================================================
// Local CLI Distillers & 1-Click Session Backfill
// =============================================================================

#[tauri::command]
pub async fn detect_cli_distillers() -> Result<Vec<CliDistillerStatus>, String> {
    tokio::task::spawn_blocking(graft_watcher::detect_local_cli_distillers)
        .await
        .map_err(|e| format!("failed to detect local CLI distillers: {e}"))
}

#[tauri::command]
pub async fn distill_session_now(
    app: AppHandle,
    state: State<'_, AppState>,
    log_path: Option<String>,
    workspace_id: Option<String>,
    topic_id: Option<String>,
    max_turns: Option<usize>,
) -> Result<DistillBackfillResult, String> {
    let outcome = state
        .distill_session_backfill_async(log_path, workspace_id, topic_id, max_turns)
        .await?;

    if let Some(ev) = outcome.completed_event {
        if let Err(err) = app.emit(EVENT_DISTILL_COMPLETED, &ev) {
            warn!(error = %err, "failed to emit graft://distill-completed");
        }
        let topic_id_for_bg = ev.topic_id.clone();
        state.emit_graph_updated(
            &app,
            Some(ev.workspace_id),
            Some(ev.topic_id),
            outcome.topic_revision,
            "backfill_distill",
        );
        state.spawn_background_topic_translation(app.clone(), topic_id_for_bg);
    }

    Ok(outcome.result)
}

// =============================================================================
// External Tool Integrations (Safe Config Bridge)
// =============================================================================

#[tauri::command]
pub async fn detect_integrations(
    state: State<'_, AppState>,
) -> Result<IntegrationsStatus, String> {
    let settings = state.settings();
    tokio::task::spawn_blocking(move || {
        integrations::detect_integrations(
            settings.proxy_port,
            settings.antigravity_app_name.as_deref(),
        )
    })
    .await
    .map_err(|e| format!("failed to detect integrations: {e}"))
}

#[tauri::command]
pub async fn toggle_mcp_integration(
    tool: String,
    enable: bool,
) -> Result<ConfigWriteResult, String> {
    tokio::task::spawn_blocking(move || integrations::toggle_mcp_integration(&tool, enable))
        .await
        .map_err(|e| format!("failed to toggle MCP integration: {e}"))?
}

#[tauri::command]
pub async fn toggle_codex_graft_profile(
    state: State<'_, AppState>,
    enable: bool,
) -> Result<ConfigWriteResult, String> {
    let proxy_port = state.settings().proxy_port;
    tokio::task::spawn_blocking(move || {
        integrations::toggle_codex_graft_profile(proxy_port, enable)
    })
    .await
    .map_err(|e| format!("failed to toggle Codex [profiles.graft]: {e}"))?
}

#[cfg(test)]
mod tests {
    use graft_core::GraftStore;

    use super::*;

    #[test]
    fn create_node_payload_applies_human_lock_defaults() {
        let json = serde_json::json!({
            "workspace_id": "ws-1",
            "topic_id": "t-1",
            "kind": "proposal",
            "title": "Use SQLite WAL mode"
        });
        let payload: CreateNodePayload = serde_json::from_value(json).unwrap();
        let core = payload.into_core_input();
        assert_eq!(core.status, NodeStatus::Proposed);
        assert!(core.human_locked);
        assert_eq!(core.verdict_by, Some(VerdictBy::Human));
        assert_eq!(core.source_tool, Some(ToolKind::Human));
    }

    #[test]
    fn update_node_payload_distinguishes_omitted_vs_null_vs_value() {
        let omitted: UpdateNodePayload = serde_json::from_str(r#"{"title": "Updated"}"#).unwrap();
        assert_eq!(omitted.title.as_deref(), Some("Updated"));
        assert_eq!(omitted.verdict_reason, None);

        let cleared: UpdateNodePayload =
            serde_json::from_str(r#"{"verdict_reason": null}"#).unwrap();
        assert_eq!(cleared.verdict_reason, Some(None));

        let set: UpdateNodePayload =
            serde_json::from_str(r#"{"verdict_reason": "Verified by benchmark"}"#).unwrap();
        assert_eq!(
            set.verdict_reason,
            Some(Some("Verified by benchmark".to_string()))
        );

        let core = set.into_core_input();
        assert_eq!(core.actor, Some(VerdictBy::Human));
    }

    #[tokio::test]
    async fn dashboard_state_and_human_graph_helpers_work_end_to_end() {
        let store = GraftStore::open_in_memory().unwrap();
        let state = AppState::from_store(store);

        let ws = state
            .with_store_blocking(|s| {
                let ws = s
                    .get_or_create_workspace("/tmp/graft-ipc-test", Some("ipc-test"))
                    .map_err(|e| e.to_string())?;
                s.create_topic(&ws.id, "Reasoning UI", "", true)
                    .map_err(|e| e.to_string())?;
                s.get_workspace(&ws.id).map_err(|e| e.to_string())
            })
            .await
            .unwrap();
        state.set_active_workspace_async(ws.id.clone()).await.unwrap();

        let (resolved_ws, resolved_topic) = state
            .resolve_active_workspace_and_topic_async(None, None)
            .await
            .unwrap();
        assert_eq!(resolved_ws, ws.id);
        assert_eq!(Some(resolved_topic.clone()), ws.active_topic_id);

        let payload: CreateNodePayload = serde_json::from_value(serde_json::json!({
            "workspace_id": resolved_ws,
            "topic_id": resolved_topic,
            "kind": "premise",
            "title": "Keep target repos clean"
        }))
        .unwrap();

        let node = state
            .with_store_blocking(move |s| {
                s.create_node(payload.into_core_input())
                    .map_err(|e| e.to_string())
            })
            .await
            .unwrap();
        assert!(node.human_locked);

        let dashboard = state.build_dashboard_state_async().await.unwrap();
        assert_eq!(dashboard.workspaces.len(), 1);
        assert_eq!(dashboard.active_workspace_id.as_deref(), Some(ws.id.as_str()));
        assert_eq!(dashboard.topics.len(), 1);
        assert_eq!(dashboard.graph.as_ref().unwrap().nodes.len(), 1);
        assert_eq!(dashboard.cli_distillers.len(), 2);
        assert!(!dashboard.display_language.is_empty());
        assert!(dashboard.translations.is_empty());

        let dash_json = serde_json::to_value(&dashboard).unwrap();
        assert!(dash_json["display_language"].is_string());
        assert!(dash_json["translations"].is_object());
        assert!(dash_json["settings"]["display_language"].is_null());
        assert_eq!(dash_json["settings"]["auto_follow_active_session"], true);
        assert!(dash_json["active_session_views"].is_array());
        assert!(dash_json["office_rooms"].is_array());
        assert!(dash_json["sessions"].is_array());

        // Verify TranslateStats and ClearAutoNodesOutcome IPC serialization matches snake_case.
        let sample_translate = TranslateStats {
            translated: 3,
            skipped_already_localized: 1,
            skipped_errors: 0,
            target_lang: "zh-CN".to_string(),
        };
        let tr_json = serde_json::to_value(&sample_translate).unwrap();
        assert_eq!(tr_json["translated"], 3);
        assert_eq!(tr_json["skipped_already_localized"], 1);
        assert_eq!(tr_json["skipped_errors"], 0);
        assert_eq!(tr_json["target_lang"], "zh-CN");

        let sample_clear = ClearAutoNodesOutcome {
            topic_id: resolved_topic.clone(),
            deleted_count: 2,
            preserved_human_locked_count: 1,
            new_revision: 5,
        };
        let clear_json = serde_json::to_value(&sample_clear).unwrap();
        assert_eq!(clear_json["topic_id"], resolved_topic);
        assert_eq!(clear_json["deleted_count"], 2);
        assert_eq!(clear_json["preserved_human_locked_count"], 1);
        assert_eq!(clear_json["new_revision"], 5);

        // Verify DistillBackfillResult IPC serialization matches snake_case contract.
        let sample_result = DistillBackfillResult {
            workspace_id: ws.id.clone(),
            topic_id: resolved_topic.clone(),
            log_path: "/tmp/sample.jsonl".to_string(),
            applied: true,
            stats: graft_watcher::DistillApplyStats::default(),
            message: "Distilled session.".to_string(),
        };
        let serialized = serde_json::to_value(&sample_result).unwrap();
        assert_eq!(serialized["workspace_id"], ws.id);
        assert_eq!(serialized["topic_id"], resolved_topic);
        assert_eq!(serialized["log_path"], "/tmp/sample.jsonl");
        assert_eq!(serialized["applied"], true);
        assert_eq!(serialized["message"], "Distilled session.");
        assert!(serialized["stats"].is_object());

        // Verify human delete succeeds on a human-locked node.
        let nid = node.id.clone();
        let deleted = state
            .with_store_blocking(move |s| {
                s.delete_node(&nid, VerdictBy::Human)
                    .map_err(|e| e.to_string())
            })
            .await
            .unwrap();
        assert!(deleted);
    }
}
