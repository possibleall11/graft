// Exact TypeScript mirror of `crates/*` and `src-tauri` serde models & Tauri 2 IPC payloads.
// All Rust struct fields serialize in snake_case; Tauri 2 command argument keys use camelCase.

export const REDACTED_SECRET_SENTINEL = "[REDACTED]";

// =============================================================================
// graft-core domain models
// =============================================================================

export type TopicStatus = "active" | "completed" | "archived";

export type NodeKind = "goal" | "premise" | "proposal" | "red_line" | "gap";

export type NodeStatus =
  | "proposed"
  | "accepted"
  | "rejected"
  | "stale"
  | "superseded"
  | "completed";

export type VerdictBy = "human" | "agent" | "evidence" | "auto";

export type ToolKind = "antigravity" | "codex" | "claude" | "human";

export type EdgeKind = "based_on" | "part_of" | "refutes" | "supersedes" | "blocks";

export interface Workspace {
  id: string;
  name: string;
  root_path: string;
  active_topic_id: string | null;
  created_at: string;
  updated_at: string;
}

export interface Topic {
  id: string;
  workspace_id: string;
  title: string;
  summary: string;
  status: TopicStatus;
  revision: number;
  created_at: string;
  updated_at: string;
}

export interface Node {
  id: string;
  workspace_id: string;
  topic_id: string;
  kind: NodeKind;
  title: string;
  detail: string;
  status: NodeStatus;
  verdict_reason: string | null;
  verdict_by: VerdictBy | null;
  is_global_redline: boolean;
  human_locked: boolean;
  source_tool: ToolKind | null;
  source_session_id: string | null;
  file_anchors: string[];
  confidence: number | null;
  created_at: string;
  updated_at: string;
}

export interface CreateNodePayload {
  id?: string | null;
  workspace_id: string;
  topic_id: string;
  kind: NodeKind;
  title: string;
  detail?: string;
  status?: NodeStatus;
  verdict_reason?: string | null;
  verdict_by?: VerdictBy | null;
  is_global_redline?: boolean;
  human_locked?: boolean;
  source_tool?: ToolKind | null;
  source_session_id?: string | null;
  file_anchors?: string[];
  confidence?: number | null;
}

export interface UpdateNodePayload {
  title?: string;
  detail?: string;
  status?: NodeStatus;
  verdict_reason?: string | null;
  verdict_by?: VerdictBy | null;
  is_global_redline?: boolean;
  human_locked?: boolean;
  file_anchors?: string[];
  confidence?: number | null;
}

export interface Edge {
  id: string;
  topic_id: string;
  from_id: string;
  to_id: string;
  kind: EdgeKind;
  created_at: string;
}

export interface Session {
  id: string;
  workspace_id: string | null;
  topic_id: string | null;
  tool: ToolKind;
  external_session_id: string | null;
  log_path: string;
  cwd: string | null;
  input_tokens: number;
  output_tokens: number;
  cached_tokens: number;
  total_tokens: number;
  byte_offset: number;
  line_cursor: number;
  epoch: number;
  is_active: boolean;
  last_event_at: string;
  created_at: string;
  updated_at: string;
}

export interface RejectionOutcome {
  rejected_node: Node;
  staled_node_ids: string[];
  untouched_sibling_ids: string[];
  global_redline: Node | null;
  global_redline_created: boolean;
  topic_revision: number;
  bumped_topic_ids: string[];
}

export interface AcceptOutcome {
  accepted_node: Node;
  restored_node_ids: string[];
  topic_revision: number;
}

export interface RedlineMatch {
  node: Node;
  score: number;
  is_global: boolean;
  matched_terms: string[];
  reason: string;
}

export interface CausalChain {
  focus_node: Node;
  ancestors: Node[];
  dependents: Node[];
  edges: Edge[];
}

export interface BriefSectionStats {
  name: string;
  included_count: number;
  omitted_count: number;
  estimated_tokens: number;
}

export interface CompiledBrief {
  workspace_id: string;
  workspace_name: string;
  topic_id: string;
  topic_title: string;
  revision: number;
  token_budget: number;
  estimated_tokens: number;
  rendered_markdown: string;
  included_node_ids: string[];
  truncated_count: number;
  section_stats: BriefSectionStats[];
  compile_time_ms: number;
}

export interface ExportResult {
  brief_path: string;
  graph_path: string;
  topic_revision: number;
  estimated_tokens: number;
  node_count: number;
  edge_count: number;
}

export interface TopicGraph {
  workspace: Workspace;
  topic: Topic;
  nodes: Node[];
  global_redlines: Node[];
  edges: Edge[];
}

export interface NodeTranslation {
  node_id: string;
  lang: string;
  source_hash: string;
  title: string;
  detail: string;
  verdict_reason: string | null;
  updated_at: string;
}

export interface TranslateStats {
  translated: number;
  skipped_already_localized: number;
  skipped_errors: number;
  target_lang: string;
}

export interface ClearAutoNodesOutcome {
  topic_id: string;
  deleted_count: number;
  preserved_human_locked_count: number;
  new_revision: number;
}

// =============================================================================
// graft-core config_bridge & src-tauri integrations
// =============================================================================

export interface ConfigWriteResult {
  config_path: string;
  backup_path: string | null;
  changed: boolean;
  preview: string;
}

export interface CodexUpstreamInfo {
  active_provider: string;
  base_url: string | null;
  wire_api: string;
  env_key: string | null;
  model: string | null;
  is_custom: boolean;
}

export type McpToolTarget = "antigravity" | "codex" | "claude";

export interface IntegrationItem {
  id: string;
  label: string;
  installed: boolean;
  configured: boolean;
  config_path: string;
  preview_snippet: string;
  error: string | null;
}

export interface IntegrationsStatus {
  mcp_binary_path: string;
  mcp_binary_found: boolean;
  antigravity_app_installed: boolean;
  antigravity_app_name: string;
  codex_upstream: CodexUpstreamInfo | null;
  antigravity_mcp: IntegrationItem;
  codex_mcp: IntegrationItem;
  claude_mcp: IntegrationItem;
  codex_profile: IntegrationItem;
  items: IntegrationItem[];
  cli_distillers: CliDistillerStatus[];
}

// =============================================================================
// graft-proxy telemetry & sawtooth config
// =============================================================================

export interface SawtoothConfig {
  enabled: boolean;
  fold_threshold_tokens: number;
  keep_recent_turns: number;
  brief_token_budget: number;
  active_workspace_path: string | null;
  openai_upstream_base_url: string;
  anthropic_upstream_base_url: string;
}

export interface TelemetryPoint {
  timestamp: string;
  raw_tokens: number;
  sent_tokens: number;
  epoch: number;
  folded: boolean;
}

export interface ProxyTelemetry {
  running: boolean;
  bind_addr: string;
  total_requests: number;
  folded_requests: number;
  current_epoch: number;
  last_raw_tokens: number;
  last_sent_tokens: number;
  total_tokens_saved: number;
  recent_points: TelemetryPoint[];
}

export type ProxyEvent =
  | { type: "started"; bind_addr: string }
  | { type: "stopped"; bind_addr: string }
  | {
      type: "request_recorded";
      point: TelemetryPoint;
      total_requests: number;
      folded_requests: number;
      total_tokens_saved: number;
      brief_refreshed: boolean;
    }
  | { type: "manual_fold_requested" }
  | { type: "config_updated"; config: SawtoothConfig };

export interface ProxyStatus {
  telemetry: ProxyTelemetry;
  config: SawtoothConfig;
  manual_fold_pending: boolean;
  detected_codex_upstream: CodexUpstreamInfo | null;
}

// =============================================================================
// graft-watcher events & distiller config
// =============================================================================

export type AgentSource = "antigravity" | "codex" | "claude_code";

export type SessionHealthStatus = "active" | "bloated";

// Note: `DistillerProvider::OpenAiCompatible` with `#[serde(rename_all = "snake_case")]`
// serializes strictly as `"open_ai_compatible"`.
export type DistillerProvider =
  | "open_ai_compatible"
  | "gemini"
  | "ollama"
  | "gemini_cli"
  | "agy_cli";

export interface CliDistillerStatus {
  provider: DistillerProvider;
  installed: boolean;
  binary_path: string | null;
  install_hint: string;
}

export interface DistillerConfig {
  enabled: boolean;
  provider: DistillerProvider;
  base_url: string;
  api_key: string | null;
  model: string;
  cli_path: string | null;
  display_language: string | null;
  debounce_ms: number;
  max_wait_ms: number | null;
  max_delta_chars: number;
  request_timeout_ms: number;
  max_turns_per_batch: number;
}

export interface SessionSnapshot {
  session_id: string;
  external_session_id: string | null;
  workspace_id: string | null;
  topic_id: string | null;
  source: AgentSource;
  tool: ToolKind;
  log_path: string;
  cwd: string | null;
  model: string | null;
  cursor_offset: number;
  line_cursor: number;
  last_input_tokens: number;
  uncached_input_tokens: number;
  cached_tokens: number;
  last_output_tokens: number;
  total_tokens: number;
  context_limit: number;
  usage_ratio: number;
  status: SessionHealthStatus;
  last_event_at: string;
  is_live_event?: boolean;
}

export interface TurnRecord {
  role: "user" | "assistant";
  text: string;
  thinking: string | null;
  timestamp: string | null;
  model: string | null;
  line_number: number;
}

export interface TurnDeltaEvent {
  session_id: string;
  external_session_id: string | null;
  workspace_id: string | null;
  topic_id: string | null;
  source: AgentSource;
  log_path: string;
  turns: TurnRecord[];
}

export interface DistillApplyStats {
  nodes_created: number;
  nodes_updated: number;
  nodes_rejected: number;
  nodes_accepted: number;
  edges_created: number;
  skipped_human_locked: number;
  skipped_errors: number;
}

export interface DistillCompletedEvent {
  workspace_id: string;
  topic_id: string;
  source: AgentSource;
  log_path: string;
  external_session_id: string | null;
  stats: DistillApplyStats;
}

export interface DistillErrorEvent {
  workspace_id: string | null;
  topic_id: string | null;
  source: AgentSource;
  log_path: string;
  message: string;
}

export interface DistillBackfillResult {
  workspace_id: string;
  topic_id: string;
  log_path: string;
  applied: boolean;
  stats: DistillApplyStats;
  message: string;
}

// =============================================================================
// src-tauri state, handoff & window geometry
// =============================================================================

export interface RuntimeInfo {
  version: string;
  proxy_addr: string;
}

export interface AppSettings {
  proxy_auto_start: boolean;
  proxy_port: number;
  auto_send_enter: boolean;
  auto_follow_active_session: boolean;
  antigravity_app_name: string | null;
  default_brief_token_budget: number;
  bloat_threshold: number;
  custom_openai_upstream_url: string | null;
  custom_anthropic_upstream_url: string | null;
  display_language: string | null;
  distiller: DistillerConfig;
}

export type SessionLiveness = "running" | "recent" | "idle";

export type SubagentStatus = "working" | "waiting" | "completed";

export interface SubagentActivityView {
  id: string;
  parent_session_id: string;
  parent_tool: ToolKind;
  name: string;
  role: string;
  status: SubagentStatus;
  current_focus: string | null;
  updated_at: string;
}

export interface SessionView extends Session {
  context_limit: number;
  usage_ratio: number;
  status: SessionHealthStatus;
  model: string | null;
  uncached_input_tokens: number;
}

export interface ActiveSessionView {
  session: Session;
  workspace_name: string | null;
  topic_title: string | null;
  topic_archived: boolean;
  shared_topic_session_count: number;
  live_shared_topic_session_count?: number;
  liveness?: SessionLiveness;
  subagents?: SubagentActivityView[];
  context_limit: number;
  usage_ratio: number;
  status: SessionHealthStatus;
  model: string | null;
  uncached_input_tokens: number;
}

export interface OfficeRoomView {
  room_key: string;
  workspace_id: string | null;
  workspace_name: string;
  topic_id: string | null;
  topic_title: string;
  topic_archived: boolean;
  goal_summary: string | null;
  active_work_summary: string | null;
  liveness: SessionLiveness;
  is_focused: boolean;
  sessions: ActiveSessionView[];
  subagents: SubagentActivityView[];
  main_ai_count: number;
  active_subagent_count: number;
  total_ai_count: number;
}

export interface DashboardState {
  workspaces: Workspace[];
  active_workspace_id: string | null;
  topics: Topic[];
  active_topic_id: string | null;
  graph: TopicGraph | null;
  global_redlines: Node[];
  sessions: SessionView[];
  active_session_views?: ActiveSessionView[];
  office_rooms?: OfficeRoomView[];
  proxy_telemetry: ProxyTelemetry;
  sawtooth_config: SawtoothConfig;
  settings: AppSettings;
  accessibility_granted: boolean;
  cli_distillers: CliDistillerStatus[];
  display_language: string;
  translations: Record<string, NodeTranslation>;
}

export interface GraphUpdatedEvent {
  workspace_id?: string | null;
  topic_id?: string | null;
  revision?: number | null;
  reason?: string;
  previous_workspace_id?: string | null;
  previous_topic_id?: string | null;
  workspace_name?: string | null;
  topic_title?: string | null;
  source_tool?: ToolKind | null;
  session_id?: string | null;
  log_path?: string | null;
}

export type HandoffTarget = "antigravity" | "codex" | "claude";

export type HandoffMode =
  | "automated"
  | "automated_sent"
  | "clipboard_fallback"
  | "clipboard_only";

export interface HandoffResult {
  target: string;
  mode: HandoffMode;
  workspace_id: string;
  topic_id: string;
  topic_title: string;
  revision: number;
  previous_tokens: number;
  compiled_tokens: number;
  saved_percent: number;
  accessibility_granted: boolean;
  clipboard_copied: boolean;
  activated_app: string | null;
  hint: string;
  rendered_markdown: string;
}

export type MainPanelMode = "tree" | "dag";

export interface WindowGeometry {
  x: number;
  y: number;
  width: number;
  height: number;
}

export const GRAFT_EVENTS = {
  SESSION_UPDATED: "graft://session-updated",
  TURN_DELTA: "graft://turn-delta",
  DISTILL_COMPLETED: "graft://distill-completed",
  DISTILL_ERROR: "graft://distill-error",
  GRAPH_UPDATED: "graft://graph-updated",
  PROXY_TELEMETRY: "graft://proxy-telemetry",
  HANDOFF_RESULT: "graft://handoff-result",
  SETTINGS_UPDATED: "graft://settings-updated",
} as const;
