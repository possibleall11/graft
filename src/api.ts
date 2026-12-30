import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { getDisplayNodeText, type DisplayNodeText } from "./lib/format";
import { copyTextToClipboard, formatError } from "./lib/utils";
import {
  GRAFT_EVENTS,
  REDACTED_SECRET_SENTINEL,
  type AcceptOutcome,
  type ActiveSessionView,
  type AgentSource,
  type AppSettings,
  type CausalChain,
  type ClearAutoNodesOutcome,
  type CliDistillerStatus,
  type CompiledBrief,
  type ConfigWriteResult,
  type CreateNodePayload,
  type DashboardState,
  type DistillBackfillResult,
  type DistillCompletedEvent,
  type DistillErrorEvent,
  type Edge,
  type EdgeKind,
  type ExportResult,
  type GraphUpdatedEvent,
  type HandoffResult,
  type HandoffTarget,
  type IntegrationsStatus,
  type MainPanelMode,
  type McpToolTarget,
  type Node,
  type NodeTranslation,
  type OfficeRoomView,
  type ProxyEvent,
  type ProxyStatus,
  type RedlineMatch,
  type RejectionOutcome,
  type RuntimeInfo,
  type SawtoothConfig,
  type Session,
  type SessionLiveness,
  type SessionSnapshot,
  type SubagentActivityView,
  type SubagentStatus,
  type Topic,
  type TopicGraph,
  type TranslateStats,
  type TurnDeltaEvent,
  type UpdateNodePayload,
  type WindowGeometry,
  type Workspace,
} from "./types";

export { getDisplayNodeText, type DisplayNodeText };

/**
 * Returns true when running inside the Tauri 2 desktop WebView runtime.
 * Standalone browser previews (`vite`, `vite preview`, headless UI audits)
 * fall back cleanly to an in-memory interactive mock dataset.
 */
export function isTauriRuntime(): boolean {
  if (typeof window === "undefined") return false;
  return "__TAURI_INTERNALS__" in window || "__TAURI__" in window;
}

if (typeof document !== "undefined") {
  document.documentElement.dataset.runtime = isTauriRuntime() ? "tauri" : "browser";
}

/**
 * Tauri 2 rejects `invoke()` with raw `string` errors for Rust `Result<T, String>`.
 * Normalize every rejection into a standard `Error` instance so callers never discard
 * real backend error diagnostics.
 */
async function invokeCommand<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
  try {
    return await invoke<T>(cmd, args);
  } catch (err) {
    throw new Error(formatError(err, `IPC command \`${cmd}\` failed`));
  }
}

// =============================================================================
// Browser-Only Interactive Mock Backend (zero effect inside Tauri runtime)
// =============================================================================

type MockEventMap = {
  [GRAFT_EVENTS.SESSION_UPDATED]: SessionSnapshot;
  [GRAFT_EVENTS.TURN_DELTA]: TurnDeltaEvent;
  [GRAFT_EVENTS.DISTILL_COMPLETED]: DistillCompletedEvent;
  [GRAFT_EVENTS.DISTILL_ERROR]: DistillErrorEvent;
  [GRAFT_EVENTS.GRAPH_UPDATED]: GraphUpdatedEvent;
  [GRAFT_EVENTS.PROXY_TELEMETRY]: ProxyEvent;
  [GRAFT_EVENTS.HANDOFF_RESULT]: HandoffResult;
  [GRAFT_EVENTS.SETTINGS_UPDATED]: AppSettings;
};

type MockEventName = keyof MockEventMap;
type MockListener<K extends MockEventName> = (payload: MockEventMap[K]) => void;

interface MockStore {
  state: DashboardState;
  allTopics: Topic[];
  graphsByTopic: Record<string, { nodes: Node[]; edges: Edge[] }>;
  redlinesByWorkspace: Record<string, Node[]>;
  subagentsBySession: Record<string, SubagentActivityView[]>;
  manualFoldPending: boolean;
  integrations: IntegrationsStatus;
  realApiKey: string | null;
  translationsByLang: Record<string, Record<string, NodeTranslation>>;
  listeners: Map<MockEventName, Set<MockListener<MockEventName>>>;
}

function nowIso(): string {
  return new Date().toISOString();
}

function agoIso(ms: number): string {
  return new Date(Date.now() - ms).toISOString();
}

const RUNNING_WINDOW_MS = 5 * 60_000;
const RECENT_WINDOW_MS = 60 * 60_000;

function computeMockSessionLiveness(
  lastEventAt: string,
  subagents?: SubagentActivityView[],
): SessionLiveness {
  if (subagents?.some((s) => s.status === "working")) return "running";
  const ts = Date.parse(lastEventAt);
  if (Number.isFinite(ts)) {
    const ageMs = Math.max(0, Date.now() - ts);
    if (ageMs <= RUNNING_WINDOW_MS) return "running";
    if (ageMs <= RECENT_WINDOW_MS) return "recent";
  }
  if (subagents?.some((s) => s.status === "waiting")) return "recent";
  return "idle";
}

function mockToolDisplayName(tool: Session["tool"]): string {
  switch (tool) {
    case "antigravity":
      return "Antigravity";
    case "codex":
      return "Codex";
    case "claude":
      return "Claude Code";
    case "human":
      return "Human";
  }
}

function livenessRank(liveness: SessionLiveness): number {
  switch (liveness) {
    case "running":
      return 0;
    case "recent":
      return 1;
    case "idle":
      return 2;
  }
}

function subagentStatusRank(status: SubagentStatus): number {
  switch (status) {
    case "working":
      return 0;
    case "waiting":
      return 1;
    case "completed":
      return 2;
  }
}

function mockSourceHash(node: Node): string {
  return `${node.title}\u0000${node.detail}\u0000${node.verdict_reason ?? ""}`;
}

function normalizeMockDisplayLangSetting(raw: string | null | undefined): string | null {
  if (raw == null) return null;
  if (raw.includes("\0") || /[\x00-\x1f\x7f]/.test(raw)) {
    throw new Error("display_language must not contain control characters");
  }
  const trimmed = raw.trim();
  if (!trimmed || trimmed.toLowerCase() === "auto") return null;
  const cleaned = trimmed.split(".")[0]?.replace(/_/g, "-") ?? "";
  if (!/^[a-zA-Z]{2,3}(?:-[a-zA-Z0-9]{2,8})*$/.test(cleaned)) {
    throw new Error(`invalid display_language code: \`${trimmed}\``);
  }
  const lower = cleaned.toLowerCase();
  if (lower === "zh" || lower === "zh-cn" || lower === "zh-hans") return "zh-CN";
  if (lower === "zh-tw" || lower === "zh-hk" || lower === "zh-hant") return "zh-TW";
  if (lower === "en" || lower.startsWith("en-")) return "en";
  const parts = cleaned.split("-");
  return parts
    .map((p, idx) =>
      idx === 0
        ? p.toLowerCase()
        : p.length === 2
          ? p.toUpperCase()
          : p.length === 4
            ? p[0].toUpperCase() + p.slice(1).toLowerCase()
            : p.toLowerCase(),
    )
    .join("-");
}

function isMockTextInLang(text: string, lang: string): boolean {
  const trimmed = text.trim();
  if (!trimmed) return true;
  const hasCjk = /[\u4E00-\u9FFF]/.test(trimmed);
  if (lang === "zh-CN" || lang === "zh-TW") {
    return hasCjk;
  }
  if (lang === "en") {
    return !hasCjk;
  }
  return false;
}

function syncMockTranslations(mock: MockStore): void {
  const lang = mock.state.display_language;
  const bucket = mock.translationsByLang[lang] ?? {};
  const visibleNodes = [
    ...(mock.state.graph?.nodes ?? []),
    ...mock.state.global_redlines,
  ];
  const fresh: Record<string, NodeTranslation> = {};
  for (const node of visibleNodes) {
    const tr = bucket[node.id];
    if (tr && tr.source_hash === mockSourceHash(node)) {
      fresh[node.id] = structuredClone(tr);
    }
  }
  mock.state.translations = fresh;
}

function syncMockActiveSessionViews(mock: MockStore): void {
  const wsById = new Map(mock.state.workspaces.map((w) => [w.id, w]));
  const topicById = new Map(mock.allTopics.map((t) => [t.id, t]));
  const langBucket = mock.translationsByLang[mock.state.display_language] ?? {};
  const activeSessions = mock.state.sessions
    .filter((s) => s.is_active && s.tool !== "human")
    .slice(0, 50);

  const livenessBySessionId = new Map<string, SessionLiveness>();
  const sharedCounts = new Map<string, number>();
  const liveSharedCounts = new Map<string, number>();

  for (const sess of activeSessions) {
    const subs = mock.subagentsBySession[sess.id] ?? [];
    const liveness = computeMockSessionLiveness(sess.last_event_at, subs);
    livenessBySessionId.set(sess.id, liveness);
    if (sess.workspace_id && sess.topic_id) {
      const ws = wsById.get(sess.workspace_id);
      const rawTopic = topicById.get(sess.topic_id);
      if (ws && rawTopic && rawTopic.workspace_id === sess.workspace_id) {
        const key = `${sess.workspace_id}::${sess.topic_id}`;
        sharedCounts.set(key, (sharedCounts.get(key) ?? 0) + 1);
        if (liveness !== "idle") {
          liveSharedCounts.set(key, (liveSharedCounts.get(key) ?? 0) + 1);
        }
      }
    }
  }

  const threshold = mock.state.settings.bloat_threshold || 0.45;
  const views: ActiveSessionView[] = activeSessions
    .map((sv) => {
      const {
        context_limit,
        usage_ratio,
        model,
        uncached_input_tokens,
        ...session
      } = sv;
      const ws = session.workspace_id ? wsById.get(session.workspace_id) : undefined;
      const rawTopic = session.topic_id ? topicById.get(session.topic_id) : undefined;
      const resolvedTopic =
        ws && rawTopic && rawTopic.workspace_id === session.workspace_id
          ? rawTopic
          : undefined;
      const pairKey =
        ws && resolvedTopic && session.workspace_id && session.topic_id
          ? `${session.workspace_id}::${session.topic_id}`
          : null;
      const liveness = livenessBySessionId.get(session.id) ?? "idle";
      const sharedCount = pairKey ? (sharedCounts.get(pairKey) ?? 1) : 0;
      const liveSharedCount =
        pairKey && liveness !== "idle" ? (liveSharedCounts.get(pairKey) ?? 0) : 0;
      const subagents = structuredClone(mock.subagentsBySession[session.id] ?? []).sort(
        (a, b) => {
          const rankDiff = subagentStatusRank(a.status) - subagentStatusRank(b.status);
          if (rankDiff !== 0) return rankDiff;
          return b.updated_at.localeCompare(a.updated_at);
        },
      );

      return {
        session: structuredClone(session),
        workspace_name: ws?.name ?? null,
        topic_title: resolvedTopic?.title ?? null,
        topic_archived: resolvedTopic?.status === "archived",
        shared_topic_session_count: sharedCount,
        live_shared_topic_session_count: liveSharedCount,
        liveness,
        subagents,
        context_limit,
        usage_ratio,
        status: (context_limit > 0 && usage_ratio >= threshold ? "bloated" : "active") as
          | "bloated"
          | "active",
        model,
        uncached_input_tokens,
      };
    })
    .sort((a, b) => {
      const lDiff =
        livenessRank(a.liveness ?? "idle") - livenessRank(b.liveness ?? "idle");
      if (lDiff !== 0) return lDiff;
      const evDiff = b.session.last_event_at.localeCompare(a.session.last_event_at);
      if (evDiff !== 0) return evDiff;
      return a.session.id.localeCompare(b.session.id);
    });

  mock.state.active_session_views = views;

  // Derive OfficeRoomView[] matching Rust `src-tauri/src/office.rs` verbatim
  const roomMap = new Map<string, OfficeRoomView>();
  const rooms: OfficeRoomView[] = [];

  const localizedTitle = (node: Node): string => {
    const tr = langBucket[node.id];
    if (tr && tr.source_hash === mockSourceHash(node) && tr.title.trim()) {
      return tr.title.trim();
    }
    return node.title;
  };

  for (const view of views) {
    const wsId = view.session.workspace_id;
    const tid = view.session.topic_id;
    const hasResolvedTarget = Boolean(
      wsId && tid && view.workspace_name && view.topic_title,
    );
    const roomKey = hasResolvedTarget ? `${wsId}::${tid}` : `solo::${view.session.id}`;
    let room = roomMap.get(roomKey);
    if (!room) {
      const resolvedWsId = hasResolvedTarget
        ? wsId
        : view.workspace_name
          ? wsId
          : null;
      const resolvedTid = hasResolvedTarget ? tid : null;
      const cwdBase = view.session.cwd?.split("/").filter(Boolean).pop()?.trim() || "";
      const fallbackWsName = view.workspace_name?.trim() || cwdBase || "Unassigned";
      const fallbackTopicTitle = `${mockToolDisplayName(view.session.tool)} Session`;

      const topicNodes = resolvedTid ? (mock.graphsByTopic[resolvedTid]?.nodes ?? []) : [];
      const topicObj = resolvedTid ? topicById.get(resolvedTid) : undefined;
      const goalNode =
        topicNodes.find(
          (n) => n.kind === "goal" && (n.status === "accepted" || n.status === "proposed"),
        ) ??
        topicNodes.find((n) => n.kind === "goal" && n.status !== "rejected") ??
        null;
      const activeProposal =
        [...topicNodes]
          .filter(
            (n) =>
              n.kind === "proposal" &&
              (n.status === "proposed" || n.status === "accepted"),
          )
          .sort((a, b) => b.updated_at.localeCompare(a.updated_at))[0] ?? null;

      room = {
        room_key: roomKey,
        workspace_id: resolvedWsId,
        workspace_name: hasResolvedTarget ? view.workspace_name! : fallbackWsName,
        topic_id: resolvedTid,
        topic_title: hasResolvedTarget ? view.topic_title! : fallbackTopicTitle,
        topic_archived: hasResolvedTarget ? view.topic_archived : false,
        goal_summary: goalNode
          ? localizedTitle(goalNode)
          : topicObj?.summary?.trim() || null,
        active_work_summary: activeProposal ? localizedTitle(activeProposal) : null,
        liveness: view.liveness ?? "idle",
        is_focused: Boolean(
          resolvedWsId &&
            resolvedTid &&
            mock.state.active_workspace_id &&
            mock.state.active_topic_id &&
            resolvedWsId === mock.state.active_workspace_id &&
            resolvedTid === mock.state.active_topic_id,
        ),
        sessions: [],
        subagents: [],
        main_ai_count: 0,
        active_subagent_count: 0,
        total_ai_count: 0,
      };
      roomMap.set(roomKey, room);
      rooms.push(room);
    }

    room.sessions.push(view);
    if (livenessRank(view.liveness ?? "idle") < livenessRank(room.liveness)) {
      room.liveness = view.liveness ?? "idle";
    }
    if (view.subagents && view.subagents.length > 0) {
      for (const sub of view.subagents) {
        if (!room.subagents.some((existing) => existing.id === sub.id)) {
          room.subagents.push(sub);
        }
      }
    }
  }

  for (const room of rooms) {
    room.sessions.sort((a, b) => {
      const lDiff =
        livenessRank(a.liveness ?? "idle") - livenessRank(b.liveness ?? "idle");
      if (lDiff !== 0) return lDiff;
      const evDiff = b.session.last_event_at.localeCompare(a.session.last_event_at);
      if (evDiff !== 0) return evDiff;
      return a.session.id.localeCompare(b.session.id);
    });
    room.subagents.sort((a, b) => {
      const rDiff = subagentStatusRank(a.status) - subagentStatusRank(b.status);
      if (rDiff !== 0) return rDiff;
      return b.updated_at.localeCompare(a.updated_at);
    });

    const bestSessionLiveness = room.sessions.reduce<SessionLiveness>(
      (best, s) =>
        livenessRank(s.liveness ?? "idle") < livenessRank(best)
          ? (s.liveness ?? "idle")
          : best,
      "idle",
    );
    const subagentLiveness: SessionLiveness = room.subagents.some(
      (s) => s.status === "working",
    )
      ? "running"
      : room.subagents.some((s) => s.status === "waiting")
        ? "recent"
        : "idle";
    room.liveness =
      livenessRank(bestSessionLiveness) <= livenessRank(subagentLiveness)
        ? bestSessionLiveness
        : subagentLiveness;

    if (!room.active_work_summary) {
      const activeSubFocus = room.subagents.find(
        (s) => s.status !== "completed" && s.current_focus,
      )?.current_focus;
      if (activeSubFocus) {
        room.active_work_summary = activeSubFocus;
      }
    }

    const nonIdleSessions = room.sessions.filter(
      (s) => (s.liveness ?? "idle") !== "idle",
    ).length;
    room.main_ai_count =
      room.liveness !== "idle" && nonIdleSessions > 0
        ? nonIdleSessions
        : room.sessions.length;
    room.active_subagent_count = room.subagents.filter(
      (s) => s.status === "working" || s.status === "waiting",
    ).length;
    room.total_ai_count = room.main_ai_count + room.active_subagent_count;
  }

  rooms.sort((a, b) => {
    const lDiff = livenessRank(a.liveness) - livenessRank(b.liveness);
    if (lDiff !== 0) return lDiff;
    const fDiff = (b.is_focused ? 1 : 0) - (a.is_focused ? 1 : 0);
    if (fDiff !== 0) return fDiff;
    const aLatest = a.sessions[0]?.session.last_event_at ?? "";
    const bLatest = b.sessions[0]?.session.last_event_at ?? "";
    return bLatest.localeCompare(aLatest);
  });

  mock.state.office_rooms = rooms;
}

function syncMockActiveWorkspaceProjection(mock: MockStore): void {
  const wsId = mock.state.active_workspace_id;
  const ws = wsId ? mock.state.workspaces.find((w) => w.id === wsId) ?? null : null;
  if (!ws) {
    mock.state.topics = [];
    mock.state.active_topic_id = null;
    mock.state.global_redlines = [];
    mock.state.graph = null;
    syncMockTranslations(mock);
    syncMockActiveSessionViews(mock);
    return;
  }

  const activeTopics = mock.allTopics.filter(
    (t) => t.workspace_id === ws.id && t.status !== "archived",
  );
  mock.state.topics = activeTopics;

  let resolvedTopic =
    activeTopics.find((t) => t.id === ws.active_topic_id) ??
    activeTopics.find((t) => t.id === mock.state.active_topic_id) ??
    activeTopics[0] ??
    null;
  ws.active_topic_id = resolvedTopic?.id ?? null;
  mock.state.active_topic_id = resolvedTopic?.id ?? null;

  const redlines = mock.redlinesByWorkspace[ws.id] ?? [];
  mock.state.global_redlines = redlines;

  if (resolvedTopic) {
    let bucket = mock.graphsByTopic[resolvedTopic.id];
    if (!bucket) {
      bucket = { nodes: [], edges: [] };
      mock.graphsByTopic[resolvedTopic.id] = bucket;
    }
    mock.state.graph = {
      workspace: ws,
      topic: resolvedTopic,
      nodes: bucket.nodes,
      global_redlines: redlines,
      edges: bucket.edges,
    };
  } else {
    mock.state.graph = null;
  }

  syncMockTranslations(mock);
  syncMockActiveSessionViews(mock);
}

function createInitialMockStore(): MockStore {
  const ws1Id = "ws-graft";
  const ws2Id = "ws-compiler";
  const ws3Id = "ws-legacy";
  const topic1Id = "topic-sawtooth";
  const topic2Id = "topic-mcp";
  const topic3Id = "topic-ir";
  const topic4Id = "topic-legacy";
  const topic5Id = "topic-wal-history";

  const workspaces: Workspace[] = [
    {
      id: ws3Id,
      name: "bench-archive",
      root_path: "/Users/demo/projects/bench-archive",
      active_topic_id: topic4Id,
      created_at: agoIso(72 * 3600_000),
      updated_at: agoIso(26 * 3600_000),
    },
    {
      id: ws1Id,
      name: "graft",
      root_path: "/Users/demo/projects/graft",
      active_topic_id: topic1Id,
      created_at: agoIso(30 * 3600_000),
      updated_at: agoIso(18_000),
    },
    {
      id: ws2Id,
      name: "llvm-jit-sandbox",
      root_path: "/Users/demo/projects/llvm-jit-sandbox",
      active_topic_id: topic3Id,
      created_at: agoIso(48 * 3600_000),
      updated_at: agoIso(18 * 60_000),
    },
  ];

  const topics: Topic[] = [
    {
      id: topic5Id,
      workspace_id: ws1Id,
      title: "SQLite WAL 早期吞吐压测归档",
      summary: "历史冷路径压测记录，已完成基线收敛",
      status: "active",
      revision: 4,
      created_at: agoIso(52 * 3600_000),
      updated_at: agoIso(30 * 3600_000),
    },
    {
      id: topic1Id,
      workspace_id: ws1Id,
      title: "锯齿代理与无损交接架构",
      summary: "保持 Codex/Claude 旧窗永不触发平台 compact，Antigravity <50ms 确定性换窗",
      status: "active",
      revision: 14,
      created_at: agoIso(8 * 3600_000),
      updated_at: agoIso(18_000),
    },
    {
      id: topic2Id,
      workspace_id: ws1Id,
      title: "MCP 双轨提炼与人类权威锁",
      summary: "JSONL 增量监听 + 防抖提炼，严禁覆盖人工裁决节点",
      status: "active",
      revision: 6,
      created_at: agoIso(6 * 3600_000),
      updated_at: agoIso(75_000),
    },
    {
      id: topic3Id,
      workspace_id: ws2Id,
      title: "寄存器分配 SSA 降级管线",
      summary: "验证线性扫描与图着色在 ARM64 下的延迟权衡",
      status: "active",
      revision: 3,
      created_at: agoIso(28 * 3600_000),
      updated_at: agoIso(18 * 60_000),
    },
    {
      id: topic4Id,
      workspace_id: ws3Id,
      title: "早期上下文压缩基线回溯",
      summary: "对比 128k 窗口下的手动截断与结构化简报召回率",
      status: "active",
      revision: 2,
      created_at: agoIso(40 * 3600_000),
      updated_at: agoIso(26 * 3600_000),
    },
  ];

  const globalRedlines: Node[] = [
    {
      id: "rl-1",
      workspace_id: ws1Id,
      topic_id: topic1Id,
      kind: "red_line",
      title: "绝不修改用户原有 Codex custom provider 配置",
      detail: "仅允许写入独立隔离的 [profiles.graft] 与 [model_providers.graft_sawtooth]，每次改动必须生成 .bak 备份。",
      status: "accepted",
      verdict_reason: "隔离原则：零侵入既有工作流",
      verdict_by: "human",
      is_global_redline: true,
      human_locked: true,
      source_tool: "human",
      source_session_id: null,
      file_anchors: ["crates/graft-core/src/config_bridge.rs"],
      confidence: 1.0,
      created_at: "2026-12-29T08:10:00.000000Z",
      updated_at: "2026-12-29T08:10:00.000000Z",
    },
    {
      id: "rl-2",
      workspace_id: ws1Id,
      topic_id: topic1Id,
      kind: "red_line",
      title: "禁止在目标业务仓库自动写入 .graft 脏文件",
      detail: "状态集中存于 ~/.graft/graft.db，仅当用户显式触发导出时写入项目 .graft/。",
      status: "accepted",
      verdict_reason: "保持 git status 绝对干净",
      verdict_by: "human",
      is_global_redline: true,
      human_locked: true,
      source_tool: "human",
      source_session_id: null,
      file_anchors: ["crates/graft-core/src/db.rs"],
      confidence: 1.0,
      created_at: "2026-12-29T08:15:00.000000Z",
      updated_at: "2026-12-29T08:15:00.000000Z",
    },
    {
      id: "rl-3",
      workspace_id: ws1Id,
      topic_id: topic1Id,
      kind: "red_line",
      title: "严禁在换窗热路径同步调用外部 LLM 摘要",
      detail: "换窗简报必须由确定性图谱编译器在 <50ms 内完成。",
      status: "accepted",
      verdict_reason: "保证 ⌘N 切换零等待",
      verdict_by: "human",
      is_global_redline: true,
      human_locked: true,
      source_tool: "human",
      source_session_id: null,
      file_anchors: ["crates/graft-core/src/compiler.rs"],
      confidence: 1.0,
      created_at: "2026-12-29T08:25:00.000000Z",
      updated_at: "2026-12-29T08:25:00.000000Z",
    },
  ];

  const nodes: Node[] = [
    {
      id: "n-goal-1",
      workspace_id: ws1Id,
      topic_id: topic1Id,
      kind: "goal",
      title: "实现跨 Antigravity / Codex / Claude 的无损推理上下文流转",
      detail: "将长对话隐式历史提升为结构化推理图谱，换窗与锯齿折回时精准保真。",
      status: "accepted",
      verdict_reason: "核心目标已锁定",
      verdict_by: "human",
      is_global_redline: false,
      human_locked: true,
      source_tool: "human",
      source_session_id: null,
      file_anchors: ["crates/graft-core/src/graph.rs"],
      confidence: 1.0,
      created_at: "2026-12-29T08:12:00.000000Z",
      updated_at: "2026-12-29T08:12:00.000000Z",
    },
    {
      id: "n-prem-1",
      workspace_id: ws1Id,
      topic_id: topic1Id,
      kind: "premise",
      title: "Epoch 固定前缀字节稳定可维持 85%+ Prompt Cache 命中",
      detail: "折叠后仅在下次触及阈值或人工否决节点时递增 Epoch，避免每轮重写前缀。",
      status: "accepted",
      verdict_reason: "已通过 proxy 单元测试验证前缀字节一致",
      verdict_by: "evidence",
      is_global_redline: false,
      human_locked: true,
      source_tool: "codex",
      source_session_id: "sess-cdx-1",
      file_anchors: ["crates/graft-proxy/src/sawtooth.rs"],
      confidence: 0.96,
      created_at: "2026-12-29T08:30:00.000000Z",
      updated_at: "2026-12-29T09:10:00.000000Z",
    },
    {
      id: "n-prem-2",
      workspace_id: ws1Id,
      topic_id: topic1Id,
      kind: "premise",
      title: "用 AppleScript 动态拼接任意应用名称注入键盘事件",
      detail: "尝试读取窗口标题直接插值进 osascript 字符串执行。",
      status: "rejected",
      verdict_reason: "存在 AppleScript 命令注入风险，改为编译期静态白名单",
      verdict_by: "human",
      is_global_redline: false,
      human_locked: true,
      source_tool: "antigravity",
      source_session_id: "sess-agy-1",
      file_anchors: ["src-tauri/src/handoff.rs"],
      confidence: 0.72,
      created_at: "2026-12-29T09:05:00.000000Z",
      updated_at: "2026-12-29T10:12:00.000000Z",
    },
    {
      id: "n-prop-1",
      workspace_id: ws1Id,
      topic_id: topic1Id,
      kind: "proposal",
      title: "本地 127.0.0.1:7788 独立 Profile 锯齿上下文重写代理",
      detail: "默认 45k 触发折回至 ~15k，保留最近 5 轮原子 tool_call / tool_output 成对原话。",
      status: "accepted",
      verdict_reason: "满足零侵入且 SSE 零拷贝透传",
      verdict_by: "human",
      is_global_redline: false,
      human_locked: true,
      source_tool: "codex",
      source_session_id: "sess-cdx-1",
      file_anchors: ["crates/graft-proxy/src/server.rs"],
      confidence: 0.95,
      created_at: "2026-12-29T08:40:00.000000Z",
      updated_at: "2026-12-29T09:30:00.000000Z",
    },
    {
      id: "n-prop-1c",
      workspace_id: ws1Id,
      topic_id: topic1Id,
      kind: "proposal",
      title: "Codex 独立 [profiles.graft] 配置自动备份与原子写入",
      detail: "写入前自动生成时间戳 .bak 备份，不触碰用户原有 custom provider 字段。",
      status: "completed",
      verdict_reason: "已上线并通过配置回归测试",
      verdict_by: "evidence",
      is_global_redline: false,
      human_locked: true,
      source_tool: "codex",
      source_session_id: "sess-cdx-1",
      file_anchors: ["crates/graft-core/src/config_bridge.rs"],
      confidence: 0.98,
      created_at: "2026-12-29T08:48:00.000000Z",
      updated_at: "2026-12-29T09:42:00.000000Z",
    },
    {
      id: "n-prop-1a",
      workspace_id: ws1Id,
      topic_id: topic1Id,
      kind: "proposal",
      title: "Responses API 与 Chat Completions 原子轮次配对切分",
      detail: "确保 function_call 与 function_call_output 永不被折叠边界拆散。",
      status: "completed",
      verdict_reason: null,
      verdict_by: "evidence",
      is_global_redline: false,
      human_locked: false,
      source_tool: "codex",
      source_session_id: "sess-cdx-1",
      file_anchors: ["crates/graft-proxy/src/sawtooth.rs"],
      confidence: 0.94,
      created_at: "2026-12-29T09:00:00.000000Z",
      updated_at: "2026-12-29T10:00:00.000000Z",
    },
    {
      id: "n-prop-1b",
      workspace_id: ws1Id,
      topic_id: topic1Id,
      kind: "proposal",
      title: "Refresh current Epoch prefix cache automatically after human node rejection",
      detail: "Subscribe to topic_revision bumps so new red-lines take effect on the very next turn.",
      status: "proposed",
      verdict_reason: null,
      verdict_by: "auto",
      is_global_redline: false,
      human_locked: false,
      source_tool: "antigravity",
      source_session_id: "sess-agy-1",
      file_anchors: ["crates/graft-proxy/src/sawtooth.rs"],
      confidence: 0.87,
      created_at: "2026-12-29T10:30:00.000000Z",
      updated_at: "2026-12-29T12:45:00.000000Z",
    },
    {
      id: "n-prop-2",
      workspace_id: ws1Id,
      topic_id: topic1Id,
      kind: "proposal",
      title: "基于窗口标题自动匹配并发送 ⌘N + ⌘V 到任意编辑器",
      detail: "尝试同时支持任意第三方编辑器窗口的自动键入交接。",
      status: "stale",
      verdict_reason: null,
      verdict_by: "auto",
      is_global_redline: false,
      human_locked: false,
      source_tool: "antigravity",
      source_session_id: "sess-agy-1",
      file_anchors: ["src-tauri/src/handoff.rs"],
      confidence: 0.61,
      created_at: "2026-12-29T09:18:00.000000Z",
      updated_at: "2026-12-29T10:12:00.000000Z",
    },
    {
      id: "n-gap-1",
      workspace_id: ws1Id,
      topic_id: topic1Id,
      kind: "gap",
      title: "Verify macOS 27 NSGlassEffectView text contrast over dark wallpapers",
      detail: "Benchmark legibility for both 440px tree sidebar and 760px DAG canvas on light and dark desktop backdrops.",
      status: "proposed",
      verdict_reason: null,
      verdict_by: "auto",
      is_global_redline: false,
      human_locked: false,
      source_tool: "antigravity",
      source_session_id: "sess-agy-1",
      file_anchors: ["src-tauri/src/window.rs", "src/index.css"],
      confidence: 0.84,
      created_at: "2026-12-29T11:50:00.000000Z",
      updated_at: "2026-12-29T12:10:00.000000Z",
    },
    {
      id: "n-prem-3",
      workspace_id: ws1Id,
      topic_id: topic1Id,
      kind: "premise",
      title: "SQLite WAL mode allows concurrent MCP reads during UI graph updates",
      detail: "Measured <1ms read latency under sustained proxy telemetry writes.",
      status: "proposed",
      verdict_reason: null,
      verdict_by: "auto",
      is_global_redline: false,
      human_locked: false,
      source_tool: "codex",
      source_session_id: "sess-cdx-1",
      file_anchors: ["crates/graft-core/src/db.rs"],
      confidence: 0.88,
      created_at: "2026-12-29T11:55:00.000000Z",
      updated_at: "2026-12-29T12:05:00.000000Z",
    },
  ];

  const edges: Edge[] = [
    {
      id: "e-1",
      topic_id: topic1Id,
      from_id: "n-prop-1",
      to_id: "n-goal-1",
      kind: "part_of",
      created_at: "2026-12-29T08:40:00.000000Z",
    },
    {
      id: "e-2",
      topic_id: topic1Id,
      from_id: "n-prop-1",
      to_id: "n-prem-1",
      kind: "based_on",
      created_at: "2026-12-29T08:41:00.000000Z",
    },
    {
      id: "e-3c",
      topic_id: topic1Id,
      from_id: "n-prop-1c",
      to_id: "n-prop-1",
      kind: "part_of",
      created_at: "2026-12-29T08:49:00.000000Z",
    },
    {
      id: "e-3",
      topic_id: topic1Id,
      from_id: "n-prop-1a",
      to_id: "n-prop-1",
      kind: "part_of",
      created_at: "2026-12-29T09:00:00.000000Z",
    },
    {
      id: "e-4",
      topic_id: topic1Id,
      from_id: "n-prop-1b",
      to_id: "n-prop-1",
      kind: "part_of",
      created_at: "2026-12-29T10:30:00.000000Z",
    },
    {
      id: "e-5",
      topic_id: topic1Id,
      from_id: "n-prop-2",
      to_id: "n-prem-2",
      kind: "based_on",
      created_at: "2026-12-29T09:18:00.000000Z",
    },
    {
      id: "e-6",
      topic_id: topic1Id,
      from_id: "n-prop-2",
      to_id: "n-goal-1",
      kind: "part_of",
      created_at: "2026-12-29T09:19:00.000000Z",
    },
    {
      id: "e-7",
      topic_id: topic1Id,
      from_id: "n-gap-1",
      to_id: "n-goal-1",
      kind: "blocks",
      created_at: "2026-12-29T11:51:00.000000Z",
    },
  ];

  const sawtoothConfig: SawtoothConfig = {
    enabled: true,
    fold_threshold_tokens: 45_000,
    keep_recent_turns: 5,
    brief_token_budget: 1_800,
    active_workspace_path: workspaces.find((w) => w.id === ws1Id)?.root_path ?? workspaces[0].root_path,
    openai_upstream_base_url: "https://api.openai.com",
    anthropic_upstream_base_url: "https://api.anthropic.com",
  };

  const cliDistillers: CliDistillerStatus[] = [
    {
      provider: "gemini_cli",
      installed: true,
      binary_path: "/opt/homebrew/bin/gemini",
      install_hint: "npm i -g @google/gemini-cli",
    },
    {
      provider: "agy_cli",
      installed: false,
      binary_path: null,
      install_hint: "Install Antigravity CLI (~/.gemini/bin/agy)",
    },
  ];

  const settings: AppSettings = {
    proxy_auto_start: true,
    proxy_port: 7788,
    auto_send_enter: false,
    auto_follow_active_session: true,
    antigravity_app_name: "Antigravity",
    default_brief_token_budget: 1_800,
    bloat_threshold: 0.45,
    custom_openai_upstream_url: null,
    custom_anthropic_upstream_url: null,
    display_language: null,
    distiller: {
      enabled: true,
      provider: "gemini_cli",
      base_url: "https://api.openai.com/v1",
      api_key: null,
      model: "",
      cli_path: "/opt/homebrew/bin/gemini",
      display_language: null,
      debounce_ms: 3_000,
      max_wait_ms: null,
      max_delta_chars: 6_000,
      request_timeout_ms: 20_000,
      max_turns_per_batch: 4,
    },
  };

  const prop1bNode = nodes.find((n) => n.id === "n-prop-1b")!;
  const initialZhTranslations: Record<string, NodeTranslation> = {
    "n-prop-1b": {
      node_id: "n-prop-1b",
      lang: "zh-CN",
      source_hash: mockSourceHash(prop1bNode),
      title: "人工否决节点后自动刷新当前 Epoch 前缀缓存",
      detail: "订阅 topic_revision 变化，使新红线在下一轮请求立即生效。",
      verdict_reason: null,
      updated_at: "2026-12-29T11:46:00.000000Z",
    },
  };

  const graftWs = workspaces.find((w) => w.id === ws1Id)!;
  const compilerWs = workspaces.find((w) => w.id === ws2Id)!;
  const legacyWs = workspaces.find((w) => w.id === ws3Id)!;
  const topic1 = topics.find((t) => t.id === topic1Id)!;

  const subagentsBySession: Record<string, SubagentActivityView[]> = {
    "sess-agy-1": [
      {
        id: "sub-agy-1a",
        parent_session_id: "sess-agy-1",
        parent_tool: "antigravity",
        name: "proxy-auditor",
        role: "audit",
        status: "working",
        current_focus: "审查 Responses API 原子轮次配对与回滚保护",
        updated_at: agoIso(12_000),
      },
      {
        id: "sub-agy-1b",
        parent_session_id: "sess-agy-1",
        parent_tool: "antigravity",
        name: "ui-polish",
        role: "ui",
        status: "working",
        current_focus: "验证树视图与 DAG 滚轮平移可读性",
        updated_at: agoIso(28_000),
      },
    ],
    "sess-agy-2": [
      {
        id: "sub-agy-2a",
        parent_session_id: "sess-agy-2",
        parent_tool: "antigravity",
        name: "schema-research",
        role: "research",
        status: "working",
        current_focus: "核对 JSONL 增量游标断点续读策略",
        updated_at: agoIso(40_000),
      },
    ],
  };

  const state: DashboardState = {
    workspaces,
    active_workspace_id: ws1Id,
    topics: topics.filter((t) => t.workspace_id === ws1Id),
    active_topic_id: topic1Id,
    graph: {
      workspace: graftWs,
      topic: topic1,
      nodes,
      global_redlines: globalRedlines,
      edges,
    },
    global_redlines: globalRedlines,
    sessions: [
      {
        id: "sess-cdx-old",
        workspace_id: ws3Id,
        topic_id: topic4Id,
        tool: "codex",
        external_session_id: "rollout-yesterday-01",
        log_path: "~/.codex/sessions/2026/12/28/rollout-legacy.jsonl",
        cwd: legacyWs.root_path,
        input_tokens: 29_400,
        output_tokens: 1_950,
        cached_tokens: 18_200,
        total_tokens: 31_350,
        byte_offset: 164_000,
        line_cursor: 54,
        epoch: 1,
        is_active: true,
        last_event_at: agoIso(26 * 3600_000),
        created_at: agoIso(30 * 3600_000),
        updated_at: agoIso(26 * 3600_000),
        context_limit: 258_400,
        usage_ratio: 29_400 / 258_400,
        status: "active",
        model: "gpt-5.2-codex",
        uncached_input_tokens: 11_200,
      },
      {
        id: "sess-agy-1",
        workspace_id: ws1Id,
        topic_id: topic1Id,
        tool: "antigravity",
        external_session_id: "b565a000-db6f",
        log_path: "~/.gemini/antigravity/brain/b565a000/transcript.jsonl",
        cwd: graftWs.root_path,
        input_tokens: 128_400,
        output_tokens: 6_420,
        cached_tokens: 96_200,
        total_tokens: 134_820,
        byte_offset: 842_100,
        line_cursor: 184,
        epoch: 0,
        is_active: true,
        last_event_at: agoIso(18_000),
        created_at: agoIso(4 * 3600_000),
        updated_at: agoIso(18_000),
        context_limit: 200_000,
        usage_ratio: 128_400 / 200_000,
        status: "bloated",
        model: "gemini-2.5-pro",
        uncached_input_tokens: 32_200,
      },
      {
        id: "sess-cdx-1",
        workspace_id: ws1Id,
        topic_id: topic1Id,
        tool: "codex",
        external_session_id: "rollout-2026-12-29",
        log_path: "~/.codex/sessions/2026/12/29/rollout.jsonl",
        cwd: graftWs.root_path,
        input_tokens: 42_800,
        output_tokens: 3_190,
        cached_tokens: 31_400,
        total_tokens: 45_990,
        byte_offset: 214_800,
        line_cursor: 72,
        epoch: 2,
        is_active: true,
        last_event_at: agoIso(42_000),
        created_at: agoIso(3 * 3600_000),
        updated_at: agoIso(42_000),
        context_limit: 258_400,
        usage_ratio: 42_800 / 258_400,
        status: "active",
        model: "gpt-5.2-codex",
        uncached_input_tokens: 11_400,
      },
      {
        id: "sess-agy-2",
        workspace_id: ws1Id,
        topic_id: topic2Id,
        tool: "antigravity",
        external_session_id: "89c4f112-aa3e",
        log_path: "~/.gemini/antigravity/brain/89c4f112/transcript.jsonl",
        cwd: graftWs.root_path,
        input_tokens: 58_200,
        output_tokens: 2_840,
        cached_tokens: 41_000,
        total_tokens: 61_040,
        byte_offset: 318_400,
        line_cursor: 96,
        epoch: 0,
        is_active: true,
        last_event_at: agoIso(75_000),
        created_at: agoIso(2 * 3600_000),
        updated_at: agoIso(75_000),
        context_limit: 200_000,
        usage_ratio: 58_200 / 200_000,
        status: "active",
        model: "gemini-2.5-pro",
        uncached_input_tokens: 17_200,
      },
      {
        id: "sess-cld-1",
        workspace_id: ws2Id,
        topic_id: topic3Id,
        tool: "claude",
        external_session_id: "claude-ir-091",
        log_path: "~/.claude/projects/llvm-jit-sandbox/session-091.jsonl",
        cwd: compilerWs.root_path,
        input_tokens: 74_500,
        output_tokens: 4_120,
        cached_tokens: 52_000,
        total_tokens: 78_620,
        byte_offset: 405_200,
        line_cursor: 118,
        epoch: 0,
        is_active: true,
        last_event_at: agoIso(18 * 60_000),
        created_at: agoIso(5 * 3600_000),
        updated_at: agoIso(18 * 60_000),
        context_limit: 200_000,
        usage_ratio: 74_500 / 200_000,
        status: "active",
        model: "claude-sonnet-4-5",
        uncached_input_tokens: 22_500,
      },
    ],
    active_session_views: [],
    office_rooms: [],
    proxy_telemetry: {
      running: true,
      bind_addr: "127.0.0.1:7788",
      total_requests: 28,
      folded_requests: 9,
      current_epoch: 2,
      last_raw_tokens: 61_200,
      last_sent_tokens: 18_400,
      total_tokens_saved: 312_600,
      recent_points: [
        { timestamp: "2026-12-29T12:10:00Z", raw_tokens: 14_000, sent_tokens: 14_000, epoch: 0, folded: false },
        { timestamp: "2026-12-29T12:14:00Z", raw_tokens: 24_800, sent_tokens: 24_800, epoch: 0, folded: false },
        { timestamp: "2026-12-29T12:18:00Z", raw_tokens: 36_500, sent_tokens: 36_500, epoch: 0, folded: false },
        { timestamp: "2026-12-29T12:22:00Z", raw_tokens: 47_200, sent_tokens: 15_100, epoch: 1, folded: true },
        { timestamp: "2026-12-29T12:26:00Z", raw_tokens: 53_400, sent_tokens: 21_300, epoch: 1, folded: true },
        { timestamp: "2026-12-29T12:30:00Z", raw_tokens: 62_900, sent_tokens: 31_800, epoch: 1, folded: true },
        { timestamp: "2026-12-29T12:35:00Z", raw_tokens: 74_100, sent_tokens: 43_200, epoch: 1, folded: true },
        { timestamp: "2026-12-29T12:40:00Z", raw_tokens: 86_400, sent_tokens: 14_800, epoch: 2, folded: true },
        { timestamp: "2026-12-29T12:44:00Z", raw_tokens: 92_100, sent_tokens: 18_400, epoch: 2, folded: true },
      ],
    },
    sawtooth_config: sawtoothConfig,
    settings,
    accessibility_granted: true,
    cli_distillers: structuredClone(cliDistillers),
    display_language: "zh-CN",
    translations: structuredClone(initialZhTranslations),
  };

  const integrations: IntegrationsStatus = {
    mcp_binary_path: "/usr/local/bin/graft-mcp",
    mcp_binary_found: true,
    antigravity_app_installed: true,
    antigravity_app_name: "Antigravity",
    codex_upstream: {
      active_provider: "custom",
      base_url: "https://relay.example.com/v1",
      wire_api: "responses",
      env_key: "OPENAI_API_KEY",
      model: "gpt-5.2-codex",
      is_custom: true,
    },
    antigravity_mcp: {
      id: "antigravity_mcp",
      label: "Antigravity MCP",
      installed: true,
      configured: true,
      config_path: "~/.gemini/antigravity/mcp_config.json",
      preview_snippet: JSON.stringify(
        {
          mcpServers: {
            graft: {
              command: "/usr/local/bin/graft-mcp",
              args: [],
            },
          },
        },
        null,
        2,
      ),
      error: null,
    },
    codex_mcp: {
      id: "codex_mcp",
      label: "Codex MCP",
      installed: true,
      configured: false,
      config_path: "~/.codex/config.toml",
      preview_snippet: `[mcp_servers.graft]\ncommand = "/usr/local/bin/graft-mcp"\nargs = []`,
      error: null,
    },
    claude_mcp: {
      id: "claude_mcp",
      label: "Claude Code MCP",
      installed: true,
      configured: false,
      config_path: "~/.claude.json",
      preview_snippet: JSON.stringify(
        {
          mcpServers: {
            graft: {
              type: "stdio",
              command: "/usr/local/bin/graft-mcp",
              args: [],
            },
          },
        },
        null,
        2,
      ),
      error: null,
    },
    codex_profile: {
      id: "codex_profile",
      label: "Codex Isolated Sawtooth Profile ([profiles.graft])",
      installed: true,
      configured: true,
      config_path: "~/.codex/config.toml",
      preview_snippet: `[profiles.graft]\nmodel_provider = "graft_sawtooth"\n\n[model_providers.graft_sawtooth]\nname = "Graft Sawtooth Proxy"\nbase_url = "http://127.0.0.1:7788/v1"\nwire_api = "responses"`,
      error: null,
    },
    items: [],
    cli_distillers: structuredClone(cliDistillers),
  };
  integrations.items = [
    integrations.antigravity_mcp,
    integrations.codex_mcp,
    integrations.claude_mcp,
    integrations.codex_profile,
  ];

  const topic2Nodes: Node[] = [
    {
      id: "n-mcp-goal-1",
      workspace_id: ws1Id,
      topic_id: topic2Id,
      kind: "goal",
      title: "JSONL 增量提炼与人类权威锁并发隔离",
      detail: "确保多窗口后台提炼稳定写入对应议题，严禁覆盖人工裁决。",
      status: "accepted",
      verdict_reason: "核心隔离边界已确认",
      verdict_by: "human",
      is_global_redline: false,
      human_locked: true,
      source_tool: "antigravity",
      source_session_id: "sess-agy-2",
      file_anchors: ["crates/graft-watcher/src/distiller.rs"],
      confidence: 0.96,
      created_at: "2026-12-29T10:18:00.000000Z",
      updated_at: "2026-12-29T11:20:00.000000Z",
    },
    {
      id: "n-mcp-prop-1",
      workspace_id: ws1Id,
      topic_id: topic2Id,
      kind: "proposal",
      title: "使用 session_id 绑定 sidecar 元数据持久化手动分流结果",
      detail: "重启应用后保持手动改绑的 topic_id 与 manual_workspace_pinned 状态。",
      status: "proposed",
      verdict_reason: null,
      verdict_by: "auto",
      is_global_redline: false,
      human_locked: false,
      source_tool: "antigravity",
      source_session_id: "sess-agy-2",
      file_anchors: ["src-tauri/src/state.rs"],
      confidence: 0.9,
      created_at: "2026-12-29T11:05:00.000000Z",
      updated_at: "2026-12-29T11:20:00.000000Z",
    },
  ];

  const topic3Nodes: Node[] = [
    {
      id: "n-ir-goal-1",
      workspace_id: ws2Id,
      topic_id: topic3Id,
      kind: "goal",
      title: "评估 ARM64 JIT 线性扫描与图着色寄存器分配延迟",
      detail: "在冷启动编译延迟 <8ms 约束下比较热点函数生成代码质量。",
      status: "accepted",
      verdict_reason: "基线目标",
      verdict_by: "human",
      is_global_redline: false,
      human_locked: true,
      source_tool: "claude",
      source_session_id: "sess-cld-1",
      file_anchors: ["src/regalloc/linear_scan.rs"],
      confidence: 0.95,
      created_at: "2026-12-28T10:30:00.000000Z",
      updated_at: "2026-12-29T09:10:00.000000Z",
    },
  ];

  const topic4Nodes: Node[] = [
    {
      id: "n-legacy-goal-1",
      workspace_id: ws3Id,
      topic_id: topic4Id,
      kind: "goal",
      title: "验证早期上下文压缩基线召回率",
      detail: "用于历史对照实验的旧基准记录。",
      status: "completed",
      verdict_reason: "基线已完成",
      verdict_by: "human",
      is_global_redline: false,
      human_locked: true,
      source_tool: "codex",
      source_session_id: "sess-cdx-old",
      file_anchors: ["benches/recall.rs"],
      confidence: 0.92,
      created_at: agoIso(38 * 3600_000),
      updated_at: agoIso(26 * 3600_000),
    },
  ];

  const store: MockStore = {
    state,
    allTopics: topics,
    graphsByTopic: {
      [topic1Id]: { nodes, edges },
      [topic2Id]: { nodes: topic2Nodes, edges: [] },
      [topic3Id]: { nodes: topic3Nodes, edges: [] },
      [topic4Id]: { nodes: topic4Nodes, edges: [] },
      [topic5Id]: { nodes: [], edges: [] },
    },
    redlinesByWorkspace: {
      [ws1Id]: globalRedlines,
      [ws2Id]: [],
      [ws3Id]: [],
    },
    subagentsBySession,
    manualFoldPending: false,
    integrations,
    realApiKey: null,
    translationsByLang: {
      "zh-CN": structuredClone(initialZhTranslations),
    },
    listeners: new Map(),
  };
  syncMockActiveWorkspaceProjection(store);
  return store;
}

let _mock: MockStore | null = null;
function getMock(): MockStore {
  if (!_mock) {
    _mock = createInitialMockStore();
  }
  return _mock;
}

function emitMock<K extends MockEventName>(name: K, payload: MockEventMap[K]): void {
  const set = getMock().listeners.get(name);
  if (!set) return;
  for (const fn of set) {
    fn(payload);
  }
}

function mockCompileBrief(
  workspaceId: string,
  topicId: string,
  focusNodeId?: string | null,
  tokenBudget = 1_800,
): CompiledBrief {
  const mock = getMock();
  const ws = mock.state.workspaces.find((w) => w.id === workspaceId) ?? mock.state.workspaces[0];
  const graph = mock.state.graph;
  const topic =
    mock.state.topics.find((t) => t.id === topicId) ??
    graph?.topic ?? {
      id: topicId,
      workspace_id: workspaceId,
      title: "Active Topic",
      summary: "",
      status: "active" as const,
      revision: 1,
      created_at: nowIso(),
      updated_at: nowIso(),
    };
  const nodes = graph?.nodes ?? [];
  const redlines = mock.state.global_redlines;
  const focusNode = focusNodeId ? nodes.find((n) => n.id === focusNodeId) : null;

  const lines: string[] = [
    `# Graft Reasoning Brief · ${topic.title} (r${topic.revision})`,
    `Workspace: \`${ws?.name ?? "workspace"}\` (\`${ws?.root_path ?? ""}\`)`,
    focusNode ? `Focus Node: **${focusNode.title}** (\`${focusNode.kind}\` / \`${focusNode.status}\`)` : "",
    "",
    "## 1. Global Red-Lines (Non-Negotiable)",
    ...redlines.map((r) => `- [RED] ${r.title}${r.verdict_reason ? ` — ${r.verdict_reason}` : ""}`),
    "",
    "## 2. Active Goals & Verified Decisions",
    ...nodes
      .filter((n) => n.status === "accepted" || n.status === "completed")
      .map((n) => `- [${n.kind.toUpperCase()}] ${n.title}${n.detail ? `\n  ${n.detail}` : ""}`),
    "",
    "## 3. Rejected Paths (Do Not Re-propose)",
    ...nodes
      .filter((n) => n.status === "rejected")
      .map(
        (n) =>
          `- [${n.kind.toUpperCase()}] ~~${n.title}~~${n.verdict_reason ? ` — Reason: ${n.verdict_reason}` : ""}`,
      ),
    "",
    "## 4. Stale / Pending Proposals & Open Gaps",
    ...nodes
      .filter((n) => n.status === "stale" || n.status === "proposed")
      .map((n) => `- [${n.status.toUpperCase()} · ${n.kind.toUpperCase()}] ${n.title}`),
  ].filter((l) => l !== "");

  const rendered = lines.join("\n");
  const estimatedTokens = Math.min(tokenBudget, Math.max(420, Math.round(rendered.length * 1.45)));

  return {
    workspace_id: ws?.id ?? workspaceId,
    workspace_name: ws?.name ?? "workspace",
    topic_id: topic.id,
    topic_title: topic.title,
    revision: topic.revision,
    token_budget: tokenBudget,
    estimated_tokens: estimatedTokens,
    rendered_markdown: rendered,
    included_node_ids: [...redlines.map((r) => r.id), ...nodes.map((n) => n.id)],
    truncated_count: 0,
    section_stats: [
      { name: "global_redlines", included_count: redlines.length, omitted_count: 0, estimated_tokens: 280 },
      {
        name: "accepted",
        included_count: nodes.filter((n) => n.status === "accepted" || n.status === "completed").length,
        omitted_count: 0,
        estimated_tokens: 460,
      },
      {
        name: "rejected",
        included_count: nodes.filter((n) => n.status === "rejected").length,
        omitted_count: 0,
        estimated_tokens: 220,
      },
      {
        name: "pending",
        included_count: nodes.filter((n) => n.status === "stale" || n.status === "proposed").length,
        omitted_count: 0,
        estimated_tokens: Math.max(180, estimatedTokens - 960),
      },
    ],
    compile_time_ms: 4,
  };
}

// =============================================================================
// Typed IPC API Surface (100% synced with src-tauri/src/commands.rs)
// =============================================================================

export const api = {
  async getRuntimeInfo(): Promise<RuntimeInfo> {
    if (isTauriRuntime()) {
      return invokeCommand<RuntimeInfo>("get_runtime_info");
    }
    return {
      version: "0.1.0",
      proxy_addr: getMock().state.proxy_telemetry.bind_addr,
    };
  },

  async getDashboardState(): Promise<DashboardState> {
    if (isTauriRuntime()) {
      return invokeCommand<DashboardState>("get_dashboard_state");
    }
    const mock = getMock();
    syncMockActiveWorkspaceProjection(mock);
    return structuredClone(mock.state);
  },

  async listWorkspaces(): Promise<Workspace[]> {
    if (isTauriRuntime()) {
      return invokeCommand<Workspace[]>("list_workspaces");
    }
    return structuredClone(getMock().state.workspaces);
  },

  async createWorkspace(rootPath: string, name?: string): Promise<Workspace> {
    if (isTauriRuntime()) {
      return invokeCommand<Workspace>("create_workspace", { rootPath, name });
    }
    const mock = getMock();
    const trimmed = rootPath.trim();
    const id = `ws-${Date.now()}`;
    const derivedName =
      name?.trim() || trimmed.split("/").filter(Boolean).pop() || "workspace";
    const topicId = `topic-${Date.now()}`;
    const ts = nowIso();
    const ws: Workspace = {
      id,
      name: derivedName,
      root_path: trimmed,
      active_topic_id: topicId,
      created_at: ts,
      updated_at: ts,
    };
    const topic: Topic = {
      id: topicId,
      workspace_id: id,
      title: "General",
      summary: "",
      status: "active",
      revision: 1,
      created_at: ts,
      updated_at: ts,
    };
    mock.state.workspaces.unshift(ws);
    mock.allTopics.unshift(topic);
    mock.graphsByTopic[topicId] = { nodes: [], edges: [] };
    mock.redlinesByWorkspace[id] = [];
    mock.state.active_workspace_id = id;
    syncMockActiveWorkspaceProjection(mock);
    emitMock(GRAFT_EVENTS.GRAPH_UPDATED, {
      workspace_id: id,
      topic_id: topicId,
      revision: 1,
      reason: "workspace_created",
    });
    return structuredClone(ws);
  },

  async setActiveWorkspace(workspaceId: string): Promise<Workspace> {
    if (isTauriRuntime()) {
      return invokeCommand<Workspace>("set_active_workspace", { workspaceId });
    }
    const mock = getMock();
    const ws = mock.state.workspaces.find((w) => w.id === workspaceId);
    if (!ws) throw new Error(`workspace ${workspaceId} not found`);
    mock.state.active_workspace_id = ws.id;
    syncMockActiveWorkspaceProjection(mock);
    emitMock(GRAFT_EVENTS.GRAPH_UPDATED, {
      workspace_id: ws.id,
      topic_id: ws.active_topic_id,
      revision: null,
      reason: "workspace_switched",
    });
    return structuredClone(ws);
  },

  async listTopics(workspaceId: string, includeArchived?: boolean): Promise<Topic[]> {
    if (isTauriRuntime()) {
      return invokeCommand<Topic[]>("list_topics", { workspaceId, includeArchived });
    }
    return structuredClone(
      getMock().allTopics.filter(
        (t) => t.workspace_id === workspaceId && (includeArchived || t.status !== "archived"),
      ),
    );
  },

  async createTopic(workspaceId: string, title: string, summary?: string): Promise<Topic> {
    if (isTauriRuntime()) {
      return invokeCommand<Topic>("create_topic", { workspaceId, title, summary });
    }
    const mock = getMock();
    const ws = mock.state.workspaces.find((w) => w.id === workspaceId);
    if (!ws) throw new Error(`workspace ${workspaceId} not found`);
    const ts = nowIso();
    const topic: Topic = {
      id: `topic-${Date.now()}-${Math.floor(Math.random() * 1000)}`,
      workspace_id: workspaceId,
      title: title.trim(),
      summary: summary?.trim() ?? "",
      status: "active",
      revision: 1,
      created_at: ts,
      updated_at: ts,
    };
    mock.allTopics.unshift(topic);
    mock.graphsByTopic[topic.id] = { nodes: [], edges: [] };
    ws.active_topic_id = topic.id;
    syncMockActiveWorkspaceProjection(mock);
    emitMock(GRAFT_EVENTS.GRAPH_UPDATED, {
      workspace_id: workspaceId,
      topic_id: topic.id,
      revision: 1,
      reason: "topic_created",
    });
    return structuredClone(topic);
  },

  async setActiveTopic(workspaceId: string, topicId: string): Promise<Workspace> {
    if (isTauriRuntime()) {
      return invokeCommand<Workspace>("set_active_topic", { workspaceId, topicId });
    }
    const mock = getMock();
    const ws = mock.state.workspaces.find((w) => w.id === workspaceId);
    const topic = mock.allTopics.find(
      (t) => t.id === topicId && t.workspace_id === workspaceId && t.status !== "archived",
    );
    if (!ws || !topic) throw new Error("workspace or topic not found");
    ws.active_topic_id = topic.id;
    if (mock.state.active_workspace_id === workspaceId) {
      syncMockActiveWorkspaceProjection(mock);
    } else {
      syncMockActiveSessionViews(mock);
    }
    emitMock(GRAFT_EVENTS.GRAPH_UPDATED, {
      workspace_id: workspaceId,
      topic_id: topicId,
      revision: topic.revision,
      reason: "topic_switched",
    });
    return structuredClone(ws);
  },

  async rebindSessionTopic(
    logPath: string,
    workspaceId: string,
    topicId: string,
  ): Promise<Session> {
    if (isTauriRuntime()) {
      return invokeCommand<Session>("rebind_session_topic", {
        logPath,
        workspaceId,
        topicId,
      });
    }
    const mock = getMock();
    const cleanLogPath = logPath.trim();
    const cleanWorkspaceId = workspaceId.trim();
    const cleanTopicId = topicId.trim();
    if (!cleanLogPath) throw new Error("log_path cannot be empty");
    const ws = mock.state.workspaces.find((w) => w.id === cleanWorkspaceId);
    if (!ws) throw new Error(`workspace ${cleanWorkspaceId} not found`);
    const topic = mock.allTopics.find((t) => t.id === cleanTopicId);
    if (!topic) throw new Error(`topic ${cleanTopicId} not found`);
    if (topic.workspace_id !== cleanWorkspaceId) {
      throw new Error(`topic ${cleanTopicId} does not belong to workspace ${cleanWorkspaceId}`);
    }
    if (topic.status === "archived") {
      throw new Error(`cannot rebind session to archived topic ${cleanTopicId}`);
    }
    const sess = mock.state.sessions.find((s) => s.log_path === cleanLogPath);
    if (!sess) throw new Error(`session not found for log_path ${cleanLogPath}`);

    sess.workspace_id = cleanWorkspaceId;
    sess.topic_id = cleanTopicId;
    sess.cwd = ws.root_path;
    sess.updated_at = nowIso();
    syncMockActiveSessionViews(mock);

    const {
      context_limit: _cl,
      usage_ratio: _ur,
      status: _st,
      model: _md,
      uncached_input_tokens: _ui,
      ...plainSession
    } = sess;

    emitMock(GRAFT_EVENTS.GRAPH_UPDATED, {
      workspace_id: cleanWorkspaceId,
      topic_id: cleanTopicId,
      revision: topic.revision,
      reason: "session_rebound",
      previous_workspace_id: null,
      previous_topic_id: null,
      workspace_name: ws.name,
      topic_title: topic.title,
      source_tool: sess.tool,
      session_id: sess.id,
      log_path: sess.log_path,
    });
    return structuredClone(plainSession);
  },

  async archiveTopic(topicId: string): Promise<Topic> {
    if (isTauriRuntime()) {
      return invokeCommand<Topic>("archive_topic", { topicId });
    }
    const mock = getMock();
    const topic = mock.allTopics.find((t) => t.id === topicId);
    if (!topic) throw new Error("topic not found");
    topic.status = "archived";
    topic.revision += 1;
    const ws = mock.state.workspaces.find((w) => w.id === topic.workspace_id);
    if (ws && ws.active_topic_id === topicId) {
      const next = mock.allTopics.find(
        (t) => t.workspace_id === topic.workspace_id && t.status !== "archived",
      );
      ws.active_topic_id = next?.id ?? null;
    }
    syncMockActiveWorkspaceProjection(mock);
    emitMock(GRAFT_EVENTS.GRAPH_UPDATED, {
      workspace_id: topic.workspace_id,
      topic_id: topic.id,
      revision: topic.revision,
      reason: "topic_archived",
    });
    return structuredClone(topic);
  },

  async getTopicGraph(topicId: string): Promise<TopicGraph> {
    if (isTauriRuntime()) {
      return invokeCommand<TopicGraph>("get_topic_graph", { topicId });
    }
    const mock = getMock();
    if (!mock.state.graph) throw new Error("no graph");
    return structuredClone(mock.state.graph);
  },

  async createNode(input: CreateNodePayload): Promise<Node> {
    if (isTauriRuntime()) {
      return invokeCommand<Node>("create_node", { input });
    }
    const mock = getMock();
    const ts = nowIso();
    const node: Node = {
      id: input.id ?? `n-${Date.now()}`,
      workspace_id: input.workspace_id,
      topic_id: input.topic_id,
      kind: input.kind,
      title: input.title.trim(),
      detail: input.detail?.trim() ?? "",
      status: input.status ?? "proposed",
      verdict_reason: input.verdict_reason ?? null,
      verdict_by: input.verdict_by ?? "human",
      is_global_redline: Boolean(input.is_global_redline),
      human_locked: input.human_locked ?? true,
      source_tool: input.source_tool ?? "human",
      source_session_id: input.source_session_id ?? null,
      file_anchors: input.file_anchors ?? [],
      confidence: input.confidence ?? null,
      created_at: ts,
      updated_at: ts,
    };
    if (mock.state.graph) {
      mock.state.graph.nodes.push(node);
      mock.state.graph.topic.revision += 1;
      if (node.kind === "red_line" && node.is_global_redline) {
        mock.state.global_redlines.push(node);
        mock.state.graph.global_redlines = [...mock.state.global_redlines];
      }
      syncMockActiveSessionViews(mock);
    }
    emitMock(GRAFT_EVENTS.GRAPH_UPDATED, {
      workspace_id: node.workspace_id,
      topic_id: node.topic_id,
      revision: mock.state.graph?.topic.revision ?? 1,
      reason: "node_created",
    });
    return structuredClone(node);
  },

  async updateNode(nodeId: string, input: UpdateNodePayload): Promise<Node> {
    if (isTauriRuntime()) {
      return invokeCommand<Node>("update_node", { nodeId, input });
    }
    const mock = getMock();
    const node = mock.state.graph?.nodes.find((n) => n.id === nodeId);
    if (!node) throw new Error("node not found");
    if (input.title !== undefined) node.title = input.title;
    if (input.detail !== undefined) node.detail = input.detail;
    if (input.status !== undefined) node.status = input.status;
    if (input.verdict_reason !== undefined) node.verdict_reason = input.verdict_reason;
    if (input.verdict_by !== undefined) node.verdict_by = input.verdict_by;
    if (input.is_global_redline !== undefined) node.is_global_redline = input.is_global_redline;
    if (input.human_locked !== undefined) node.human_locked = input.human_locked;
    if (input.file_anchors !== undefined) node.file_anchors = input.file_anchors;
    if (input.confidence !== undefined) node.confidence = input.confidence;
    node.updated_at = nowIso();
    syncMockTranslations(mock);
    syncMockActiveSessionViews(mock);
    emitMock(GRAFT_EVENTS.GRAPH_UPDATED, {
      workspace_id: node.workspace_id,
      topic_id: node.topic_id,
      revision: mock.state.graph?.topic.revision ?? 1,
      reason: "node_updated",
    });
    return structuredClone(node);
  },

  async deleteNode(nodeId: string): Promise<boolean> {
    if (isTauriRuntime()) {
      return invokeCommand<boolean>("delete_node", { nodeId });
    }
    const mock = getMock();
    let deleted = false;
    const touchedTopicIds = new Set<string>();

    // Purge node and incident edges across ALL topics so cross-topic global redlines
    // deleted from another topic never orphan or resurrect on topic switch.
    for (const [tid, bucket] of Object.entries(mock.graphsByTopic)) {
      const nextNodes = bucket.nodes.filter((n) => n.id !== nodeId);
      const nextEdges = bucket.edges.filter(
        (e) => e.from_id !== nodeId && e.to_id !== nodeId,
      );
      if (nextNodes.length !== bucket.nodes.length || nextEdges.length !== bucket.edges.length) {
        bucket.nodes = nextNodes;
        bucket.edges = nextEdges;
        deleted = true;
        touchedTopicIds.add(tid);
      }
    }

    // Purge workspace global redlines across ALL workspaces even when `mock.state.graph === null`.
    for (const [wsId, list] of Object.entries(mock.redlinesByWorkspace)) {
      const nextRedlines = list.filter((n) => n.id !== nodeId);
      if (nextRedlines.length !== list.length) {
        mock.redlinesByWorkspace[wsId] = nextRedlines;
        deleted = true;
      }
    }

    if (deleted) {
      for (const bucket of Object.values(mock.translationsByLang)) {
        delete bucket[nodeId];
      }
      for (const tid of touchedTopicIds) {
        const t = mock.allTopics.find((topic) => topic.id === tid);
        if (t) t.revision += 1;
      }
      syncMockActiveWorkspaceProjection(mock);
      emitMock(GRAFT_EVENTS.GRAPH_UPDATED, {
        workspace_id: mock.state.active_workspace_id,
        topic_id: mock.state.active_topic_id,
        revision: mock.state.graph?.topic.revision ?? null,
        reason: "node_deleted",
      });
    }
    return deleted;
  },

  async createEdge(
    topicId: string,
    fromId: string,
    toId: string,
    kind: EdgeKind,
    note?: string,
  ): Promise<Edge> {
    if (isTauriRuntime()) {
      return invokeCommand<Edge>("create_edge", { topicId, fromId, toId, kind, note });
    }
    const mock = getMock();
    const edge: Edge = {
      id: `e-${Date.now()}`,
      topic_id: topicId,
      from_id: fromId,
      to_id: toId,
      kind,
      created_at: nowIso(),
    };
    mock.state.graph?.edges.push(edge);
    emitMock(GRAFT_EVENTS.GRAPH_UPDATED, {
      workspace_id: mock.state.active_workspace_id,
      topic_id: topicId,
      revision: mock.state.graph?.topic.revision ?? 1,
      reason: "edge_created",
    });
    return structuredClone(edge);
  },

  async deleteEdge(edgeId: string): Promise<boolean> {
    if (isTauriRuntime()) {
      return invokeCommand<boolean>("delete_edge", { edgeId });
    }
    const mock = getMock();
    if (!mock.state.graph) return false;
    const before = mock.state.graph.edges.length;
    const nextEdges = mock.state.graph.edges.filter((e) => e.id !== edgeId);
    mock.state.graph.edges = nextEdges;
    const bucket = mock.graphsByTopic[mock.state.graph.topic.id];
    if (bucket) {
      bucket.edges = nextEdges;
    }
    return nextEdges.length < before;
  },

  async acceptNode(nodeId: string, reason?: string): Promise<AcceptOutcome> {
    if (isTauriRuntime()) {
      return invokeCommand<AcceptOutcome>("accept_node", { nodeId, reason });
    }
    const mock = getMock();
    const graph = mock.state.graph;
    const node = graph?.nodes.find((n) => n.id === nodeId);
    if (!graph || !node) throw new Error("node not found");
    node.status = "accepted";
    node.verdict_by = "human";
    node.human_locked = true;
    if (reason) node.verdict_reason = reason;
    node.updated_at = nowIso();
    const restored: string[] = [];
    for (const e of graph.edges) {
      if (e.kind === "based_on" && e.to_id === nodeId) {
        const dep = graph.nodes.find((n) => n.id === e.from_id);
        if (dep && dep.status === "stale") {
          dep.status = "proposed";
          restored.push(dep.id);
        }
      }
    }
    graph.topic.revision += 1;
    syncMockActiveSessionViews(mock);
    emitMock(GRAFT_EVENTS.GRAPH_UPDATED, {
      workspace_id: node.workspace_id,
      topic_id: node.topic_id,
      revision: graph.topic.revision,
      reason: "node_accepted",
    });
    return {
      accepted_node: structuredClone(node),
      restored_node_ids: restored,
      topic_revision: graph.topic.revision,
    };
  },

  async rejectNode(
    nodeId: string,
    reason: string,
    promoteGlobalRedline = false,
  ): Promise<RejectionOutcome> {
    if (isTauriRuntime()) {
      return invokeCommand<RejectionOutcome>("reject_node", {
        nodeId,
        reason,
        promoteGlobalRedline,
      });
    }
    const mock = getMock();
    const graph = mock.state.graph;
    const node = graph?.nodes.find((n) => n.id === nodeId);
    if (!graph || !node) throw new Error("node not found");
    if (promoteGlobalRedline && node.kind === "red_line") {
      throw new Error(
        "cannot promote a RedLine node into a global RedLine while rejecting it",
      );
    }
    node.status = "rejected";
    node.verdict_reason = reason;
    node.verdict_by = "human";
    node.human_locked = true;
    node.updated_at = nowIso();

    // Mirror `crates/graft-core/src/graph.rs::cascade_stale_dependents_in_tx` exactly:
    // - `proposed | accepted`: transition to `stale`, record id, continue BFS
    // - `stale`: continue BFS without recounting
    // - `rejected | completed | superseded`: stop traversal
    const staled: string[] = [];
    const queue = [nodeId];
    const visited = new Set<string>([nodeId]);
    while (queue.length > 0) {
      const cur = queue.shift()!;
      for (const e of graph.edges) {
        if (e.kind === "based_on" && e.to_id === cur && !visited.has(e.from_id)) {
          visited.add(e.from_id);
          const dep = graph.nodes.find((n) => n.id === e.from_id);
          if (!dep) continue;
          if (dep.status === "proposed" || dep.status === "accepted") {
            dep.status = "stale";
            staled.push(dep.id);
            queue.push(e.from_id);
          } else if (dep.status === "stale") {
            queue.push(e.from_id);
          }
        }
      }
    }

    let globalRedline: Node | null = null;
    if (promoteGlobalRedline) {
      const ts = nowIso();
      globalRedline = {
        id: `rl-${Date.now()}`,
        workspace_id: node.workspace_id,
        topic_id: node.topic_id,
        kind: "red_line",
        title: `禁止: ${node.title}`,
        detail: reason,
        status: "accepted",
        verdict_reason: reason,
        verdict_by: "human",
        is_global_redline: true,
        human_locked: true,
        source_tool: "human",
        source_session_id: null,
        file_anchors: node.file_anchors,
        confidence: 1.0,
        created_at: ts,
        updated_at: ts,
      };
      mock.state.global_redlines.unshift(globalRedline);
      graph.global_redlines = [...mock.state.global_redlines];
    }

    graph.topic.revision += 1;
    syncMockActiveSessionViews(mock);
    emitMock(GRAFT_EVENTS.GRAPH_UPDATED, {
      workspace_id: node.workspace_id,
      topic_id: node.topic_id,
      revision: graph.topic.revision,
      reason: "node_rejected",
    });

    return {
      rejected_node: structuredClone(node),
      staled_node_ids: staled,
      untouched_sibling_ids: [],
      global_redline: globalRedline ? structuredClone(globalRedline) : null,
      global_redline_created: Boolean(globalRedline),
      topic_revision: graph.topic.revision,
      bumped_topic_ids: [graph.topic.id],
    };
  },

  async checkRedlines(
    workspaceId: string,
    text: string,
    topicId?: string,
    limit?: number,
  ): Promise<RedlineMatch[]> {
    if (isTauriRuntime()) {
      return invokeCommand<RedlineMatch[]>("check_redlines", { workspaceId, topicId, text, limit });
    }
    const q = text.toLowerCase();
    return getMock()
      .state.global_redlines.filter(
        (r) => r.title.toLowerCase().includes(q) || r.detail.toLowerCase().includes(q),
      )
      .slice(0, limit ?? 10)
      .map((node) => ({
        node: structuredClone(node),
        score: 0.9,
        is_global: true,
        matched_terms: [text],
        reason: node.verdict_reason ?? node.detail,
      }));
  },

  async getCausalChain(nodeId: string): Promise<CausalChain> {
    if (isTauriRuntime()) {
      return invokeCommand<CausalChain>("get_causal_chain", { nodeId });
    }
    const graph = getMock().state.graph;
    const focus = graph?.nodes.find((n) => n.id === nodeId);
    if (!graph || !focus) throw new Error("node not found");

    const ancestorIds = new Set<string>();
    const upQueue = [nodeId];
    while (upQueue.length > 0) {
      const cur = upQueue.shift()!;
      for (const e of graph.edges) {
        if (
          (e.kind === "based_on" || e.kind === "part_of") &&
          e.from_id === cur &&
          !ancestorIds.has(e.to_id) &&
          e.to_id !== nodeId
        ) {
          ancestorIds.add(e.to_id);
          upQueue.push(e.to_id);
        }
      }
    }

    const dependentIds = new Set<string>();
    const downQueue = [nodeId];
    while (downQueue.length > 0) {
      const cur = downQueue.shift()!;
      for (const e of graph.edges) {
        if (
          (e.kind === "based_on" || e.kind === "part_of") &&
          e.to_id === cur &&
          !dependentIds.has(e.from_id) &&
          e.from_id !== nodeId
        ) {
          dependentIds.add(e.from_id);
          downQueue.push(e.from_id);
        }
      }
    }

    const allIds = new Set<string>([nodeId, ...ancestorIds, ...dependentIds]);
    return {
      focus_node: structuredClone(focus),
      ancestors: graph.nodes.filter((n) => ancestorIds.has(n.id)).map((n) => structuredClone(n)),
      dependents: graph.nodes.filter((n) => dependentIds.has(n.id)).map((n) => structuredClone(n)),
      edges: graph.edges
        .filter((e) => allIds.has(e.from_id) && allIds.has(e.to_id))
        .map((e) => structuredClone(e)),
    };
  },

  async compileBrief(
    workspaceId: string,
    topicId: string,
    focusNodeId?: string | null,
    tokenBudget?: number,
  ): Promise<CompiledBrief> {
    if (isTauriRuntime()) {
      return invokeCommand<CompiledBrief>("compile_brief", {
        workspaceId,
        topicId,
        focusNodeId: focusNodeId ?? undefined,
        tokenBudget,
      });
    }
    return mockCompileBrief(workspaceId, topicId, focusNodeId, tokenBudget);
  },

  async exportTopicToProject(
    workspaceId: string,
    topicId: string,
    targetDir?: string,
  ): Promise<ExportResult> {
    if (isTauriRuntime()) {
      return invokeCommand<ExportResult>("export_topic_to_project", {
        workspaceId,
        topicId,
        targetDir,
      });
    }
    const mock = getMock();
    const ws = mock.state.workspaces.find((w) => w.id === workspaceId) ?? mock.state.workspaces[0];
    const base = targetDir?.trim() || ws?.root_path || "/workspace";
    const brief = mockCompileBrief(workspaceId, topicId);
    return {
      brief_path: `${base}/.graft/BRIEF.md`,
      graph_path: `${base}/.graft/graph.json`,
      topic_revision: brief.revision,
      estimated_tokens: brief.estimated_tokens,
      node_count: mock.state.graph?.nodes.length ?? 0,
      edge_count: mock.state.graph?.edges.length ?? 0,
    };
  },

  async handoffAntigravity(params?: {
    workspaceId?: string;
    topicId?: string;
    focusNodeId?: string | null;
    tokenBudget?: number;
  }): Promise<HandoffResult> {
    if (isTauriRuntime()) {
      return invokeCommand<HandoffResult>("handoff_antigravity", {
        workspaceId: params?.workspaceId,
        topicId: params?.topicId,
        focusNodeId: params?.focusNodeId ?? undefined,
        tokenBudget: params?.tokenBudget,
      });
    }
    return this.handoffToTool("antigravity", params);
  },

  async handoffToTool(
    target: HandoffTarget,
    params?: {
      workspaceId?: string;
      topicId?: string;
      focusNodeId?: string | null;
      tokenBudget?: number;
    },
  ): Promise<HandoffResult> {
    if (isTauriRuntime()) {
      return invokeCommand<HandoffResult>("handoff_to_tool", {
        target,
        workspaceId: params?.workspaceId,
        topicId: params?.topicId,
        focusNodeId: params?.focusNodeId ?? undefined,
        tokenBudget: params?.tokenBudget,
      });
    }
    const mock = getMock();
    const wsId = params?.workspaceId ?? mock.state.active_workspace_id ?? "ws-graft";
    const tid = params?.topicId ?? mock.state.active_topic_id ?? "topic-sawtooth";
    const brief = mockCompileBrief(wsId, tid, params?.focusNodeId, params?.tokenBudget);
    const agSession = mock.state.sessions.find((s) => s.tool === target) ?? mock.state.sessions[0];
    const prevTokens = agSession?.input_tokens ?? 128_400;
    const compiledTokens = 1_420;
    const savedPercent =
      prevTokens > compiledTokens
        ? Math.round(((prevTokens - compiledTokens) / prevTokens) * 1000) / 10
        : 0;

    await copyTextToClipboard(brief.rendered_markdown);

    const mode =
      target === "antigravity"
        ? mock.state.accessibility_granted
          ? mock.state.settings.auto_send_enter
            ? "automated_sent"
            : "automated"
          : "clipboard_fallback"
        : "clipboard_only";

    const result: HandoffResult = {
      target,
      mode,
      workspace_id: brief.workspace_id,
      topic_id: brief.topic_id,
      topic_title: brief.topic_title,
      revision: brief.revision,
      previous_tokens: prevTokens,
      compiled_tokens: compiledTokens,
      saved_percent: savedPercent,
      accessibility_granted: mock.state.accessibility_granted,
      clipboard_copied: true,
      activated_app: target === "antigravity" ? mock.state.settings.antigravity_app_name : null,
      hint:
        mode === "automated"
          ? "已自动切至 Antigravity · ⌘N 新窗并粘贴简报（等待确认发送）"
          : mode === "automated_sent"
            ? "已自动切至 Antigravity · ⌘N 新窗并已发送简报"
            : target === "antigravity"
              ? "已复制简报并切至 Antigravity · 按 ⌘N 新窗 → ⌘V 粘贴"
              : `已复制简报到剪贴板 · 可直接粘贴至 ${target === "codex" ? "Codex" : "Claude Code"}`,
      rendered_markdown: brief.rendered_markdown,
    };

    // Mirror `handoff::deactivate_handed_off_sessions` so mock parity matches Tauri
    for (const sess of mock.state.sessions) {
      if (sess.workspace_id === wsId && sess.tool === target && sess.is_active) {
        sess.is_active = false;
      }
    }
    syncMockActiveSessionViews(mock);

    emitMock(GRAFT_EVENTS.HANDOFF_RESULT, result);
    return result;
  },

  async checkAccessibilityPermission(): Promise<boolean> {
    if (isTauriRuntime()) {
      return invokeCommand<boolean>("check_accessibility_permission");
    }
    return getMock().state.accessibility_granted;
  },

  async openAccessibilitySettings(): Promise<void> {
    if (isTauriRuntime()) {
      return invokeCommand<void>("open_accessibility_settings");
    }
  },

  async toggleMainWindow(): Promise<boolean> {
    if (isTauriRuntime()) {
      return invokeCommand<boolean>("toggle_main_window");
    }
    return true;
  },

  async showMainWindow(): Promise<void> {
    if (isTauriRuntime()) {
      return invokeCommand<void>("show_main_window");
    }
  },

  async hideMainWindow(): Promise<void> {
    if (!isTauriRuntime()) return;
    try {
      // Permitted directly by `core:window:allow-hide` in capabilities/default.json
      await getCurrentWindow().hide();
    } catch {
      try {
        await invokeCommand<boolean>("toggle_main_window");
      } catch {
        // Ignore if window is already hidden or closing
      }
    }
  },

  async startWindowDragging(): Promise<void> {
    if (!isTauriRuntime()) return;
    try {
      await getCurrentWindow().startDragging();
    } catch {
      // ignore if drag cancelled
    }
  },

  async hidePillWindow(): Promise<void> {
    if (isTauriRuntime()) {
      return invokeCommand<void>("hide_pill_window");
    }
  },

  async showPillWindow(): Promise<void> {
    if (isTauriRuntime()) {
      return invokeCommand<void>("show_pill_window");
    }
  },

  async setMainPanelMode(mode: MainPanelMode): Promise<WindowGeometry> {
    if (isTauriRuntime()) {
      return invokeCommand<WindowGeometry>("set_main_panel_mode", { mode });
    }
    return { x: 0, y: 0, width: mode === "dag" ? 760 : 440, height: 780 };
  },

  async resizePillWindow(
    width: number,
    height: number,
    anchorRight = true,
  ): Promise<WindowGeometry> {
    if (isTauriRuntime()) {
      return invokeCommand<WindowGeometry>("resize_pill_window", { width, height, anchorRight });
    }
    return { x: 0, y: 0, width, height };
  },

  async getProxyStatus(): Promise<ProxyStatus> {
    if (isTauriRuntime()) {
      return invokeCommand<ProxyStatus>("get_proxy_status");
    }
    const mock = getMock();
    return {
      telemetry: structuredClone(mock.state.proxy_telemetry),
      config: structuredClone(mock.state.sawtooth_config),
      manual_fold_pending: mock.manualFoldPending,
      detected_codex_upstream: structuredClone(mock.integrations.codex_upstream),
    };
  },

  async updateSawtoothConfig(config: SawtoothConfig): Promise<SawtoothConfig> {
    if (isTauriRuntime()) {
      return invokeCommand<SawtoothConfig>("update_sawtooth_config", { config });
    }
    const mock = getMock();
    mock.state.sawtooth_config = structuredClone(config);
    emitMock(GRAFT_EVENTS.PROXY_TELEMETRY, {
      type: "config_updated",
      config: structuredClone(config),
    });
    return structuredClone(config);
  },

  async triggerManualFold(): Promise<boolean> {
    if (isTauriRuntime()) {
      return invokeCommand<boolean>("trigger_manual_fold");
    }
    const mock = getMock();
    mock.manualFoldPending = true;
    emitMock(GRAFT_EVENTS.PROXY_TELEMETRY, { type: "manual_fold_requested" });
    return true;
  },

  async toggleProxy(enabled: boolean): Promise<ProxyStatus> {
    if (isTauriRuntime()) {
      return invokeCommand<ProxyStatus>("toggle_proxy", { enabled });
    }
    const mock = getMock();
    mock.state.proxy_telemetry.running = enabled;
    emitMock(GRAFT_EVENTS.PROXY_TELEMETRY, {
      type: enabled ? "started" : "stopped",
      bind_addr: mock.state.proxy_telemetry.bind_addr,
    });
    return this.getProxyStatus();
  },

  async getSettings(): Promise<AppSettings> {
    if (isTauriRuntime()) {
      return invokeCommand<AppSettings>("get_settings");
    }
    return structuredClone(getMock().state.settings);
  },

  async updateSettings(settings: AppSettings): Promise<AppSettings> {
    if (isTauriRuntime()) {
      return invokeCommand<AppSettings>("update_settings", { settings });
    }
    const mock = getMock();
    const next = structuredClone(settings);
    const isCli =
      next.distiller.provider === "gemini_cli" || next.distiller.provider === "agy_cli";
    const trimmedBaseUrl = next.distiller.base_url.trim();
    next.distiller.base_url =
      isCli && trimmedBaseUrl.length > 0 && !/^https?:\/\//i.test(trimmedBaseUrl)
        ? ""
        : trimmedBaseUrl;
    next.distiller.model = next.distiller.model.trim();
    if (next.distiller.model.includes("\0")) {
      throw new Error("distiller.model must not contain NUL bytes");
    }
    if (
      isCli &&
      next.distiller.model.length > 0 &&
      (next.distiller.model.startsWith("-") || /[\s\x00-\x1f\x7f]/.test(next.distiller.model))
    ) {
      throw new Error(
        "distiller.model for CLI providers must not start with '-' or contain whitespace/control characters",
      );
    }
    if (next.distiller.cli_path !== null) {
      if (next.distiller.cli_path.includes("\0") || /[\x00-\x1f\x7f]/.test(next.distiller.cli_path)) {
        throw new Error("distiller.cli_path must not contain NUL or control characters");
      }
      const trimmedPath = next.distiller.cli_path.trim();
      if (trimmedPath.length > 0) {
        if (/^https?:\/\//i.test(trimmedPath)) {
          throw new Error("distiller.cli_path must be a local executable path, not an HTTP URL");
        }
        if (!(trimmedPath.startsWith("/") || trimmedPath.startsWith("~/"))) {
          throw new Error("distiller.cli_path must be an absolute path or ~/ home-relative path");
        }
        if (trimmedPath.split(/[\\/]/).includes("..")) {
          throw new Error("distiller.cli_path must not contain '..' path traversal components");
        }
        next.distiller.cli_path = trimmedPath;
      } else {
        next.distiller.cli_path = null;
      }
    }

    const normalizedLang = normalizeMockDisplayLangSetting(next.display_language);
    next.display_language = normalizedLang;
    next.distiller.display_language = normalizedLang;

    if (next.distiller.api_key === REDACTED_SECRET_SENTINEL) {
      next.distiller.api_key = mock.realApiKey;
    } else {
      mock.realApiKey = next.distiller.api_key?.trim() ? next.distiller.api_key.trim() : null;
    }
    const redacted = structuredClone(next);
    redacted.distiller.api_key = mock.realApiKey ? REDACTED_SECRET_SENTINEL : null;
    mock.state.settings = redacted;
    mock.state.display_language = normalizedLang ?? "zh-CN";
    syncMockTranslations(mock);
    syncMockActiveSessionViews(mock);
    emitMock(GRAFT_EVENTS.SETTINGS_UPDATED, structuredClone(redacted));
    return structuredClone(redacted);
  },

  async translateTopicNow(params?: {
    topicId?: string | null;
    targetLang?: string | null;
  }): Promise<TranslateStats> {
    if (isTauriRuntime()) {
      return invokeCommand<TranslateStats>("translate_topic_now", {
        topicId: params?.topicId ?? undefined,
        targetLang: params?.targetLang ?? undefined,
      });
    }

    const mock = getMock();
    const cfg = mock.state.settings.distiller;
    if (!cfg.enabled) {
      throw new Error(
        "Distiller is disabled. Enable Gemini CLI, Antigravity CLI, or an API provider in Settings first.",
      );
    }

    const isCli = cfg.provider === "gemini_cli" || cfg.provider === "agy_cli";
    if (isCli) {
      const cliEntry = mock.state.cli_distillers.find((c) => c.provider === cfg.provider);
      const hasCustom = Boolean(cfg.cli_path?.trim());
      if (!hasCustom && !cliEntry?.installed) {
        throw new Error(
          cfg.provider === "gemini_cli"
            ? "Gemini CLI binary (`gemini`) was not found on PATH."
            : "Antigravity CLI binary (`agy`) was not found.",
        );
      }
    } else if (cfg.provider !== "ollama" && !mock.realApiKey) {
      throw new Error(
        `Distiller (${cfg.provider}) is incomplete: configure base_url, model, and api_key in Settings.`,
      );
    }

    const resolvedTopicId = params?.topicId?.trim() || mock.state.active_topic_id;
    if (!resolvedTopicId) {
      throw new Error("no active topic found");
    }

    const explicitLang =
      params?.targetLang !== undefined
        ? normalizeMockDisplayLangSetting(params.targetLang)
        : undefined;
    const targetLang =
      explicitLang !== undefined
        ? (explicitLang ?? "zh-CN")
        : (mock.state.settings.display_language ?? mock.state.display_language ?? "zh-CN");

    await new Promise((resolve) => window.setTimeout(resolve, 260));

    const bucket = (mock.translationsByLang[targetLang] ??= {});
    const visibleNodes = [
      ...(mock.state.graph?.topic.id === resolvedTopicId ? mock.state.graph.nodes : []),
      ...mock.state.global_redlines,
    ];

    const cannedZh: Record<string, { title: string; detail: string }> = {
      "n-gap-1": {
        title: "待实机确认 macOS 27 NSGlassEffectView 深色壁纸对比度",
        detail: "需在亮/暗双色壁纸下实测 440px 树视图与 760px DAG 画布字重可读性。",
      },
      "n-prem-3": {
        title: "SQLite WAL 模式允许 UI 写图期间并发执行 MCP 只读查询",
        detail: "在持续代理遥测写入下实测读取延迟 <1ms。",
      },
    };

    let translated = 0;
    let skippedAlreadyLocalized = 0;
    const ts = nowIso();

    for (const node of visibleNodes) {
      const hash = mockSourceHash(node);
      const existing = bucket[node.id];
      if (existing && existing.source_hash === hash) {
        continue;
      }
      if (isMockTextInLang(node.title, targetLang)) {
        bucket[node.id] = {
          node_id: node.id,
          lang: targetLang,
          source_hash: hash,
          title: node.title,
          detail: node.detail,
          verdict_reason: node.verdict_reason,
          updated_at: ts,
        };
        skippedAlreadyLocalized += 1;
        continue;
      }

      const canned = targetLang.startsWith("zh") ? cannedZh[node.id] : undefined;
      bucket[node.id] = {
        node_id: node.id,
        lang: targetLang,
        source_hash: hash,
        title: canned ? canned.title : `[${targetLang}] ${node.title}`,
        detail: canned ? canned.detail : node.detail ? `[${targetLang}] ${node.detail}` : "",
        verdict_reason: node.verdict_reason ? `[${targetLang}] ${node.verdict_reason}` : null,
        updated_at: ts,
      };
      translated += 1;
    }

    syncMockTranslations(mock);
    syncMockActiveSessionViews(mock);
    if (translated > 0) {
      emitMock(GRAFT_EVENTS.GRAPH_UPDATED, {
        workspace_id: mock.state.active_workspace_id,
        topic_id: resolvedTopicId,
        revision: mock.state.graph?.topic.revision ?? null,
        reason: "translated",
      });
    }

    return {
      translated,
      skipped_already_localized: skippedAlreadyLocalized,
      skipped_errors: 0,
      target_lang: targetLang,
    };
  },

  async clearTopicAutoNodes(params?: {
    topicId?: string | null;
  }): Promise<ClearAutoNodesOutcome> {
    if (isTauriRuntime()) {
      return invokeCommand<ClearAutoNodesOutcome>("clear_topic_auto_nodes", {
        topicId: params?.topicId ?? undefined,
      });
    }

    const mock = getMock();
    const resolvedTopicId = params?.topicId?.trim() || mock.state.active_topic_id;
    if (!resolvedTopicId) {
      throw new Error("no active topic found");
    }
    const topic = mock.state.topics.find((t) => t.id === resolvedTopicId);
    if (!topic) {
      throw new Error(`topic ${resolvedTopicId} not found`);
    }

    const graph = mock.state.graph;
    if (!graph || graph.topic.id !== resolvedTopicId) {
      return {
        topic_id: resolvedTopicId,
        deleted_count: 0,
        preserved_human_locked_count: 0,
        new_revision: topic.revision,
      };
    }

    const deletedIds = new Set<string>();
    const keptNodes: Node[] = [];
    for (const node of graph.nodes) {
      if (node.topic_id === resolvedTopicId && !node.human_locked && !node.is_global_redline) {
        deletedIds.add(node.id);
      } else {
        keptNodes.push(node);
      }
    }

    const deletedCount = deletedIds.size;
    if (deletedCount > 0) {
      const keptEdges = graph.edges.filter(
        (e) => !deletedIds.has(e.from_id) && !deletedIds.has(e.to_id),
      );
      mock.graphsByTopic[resolvedTopicId] = { nodes: keptNodes, edges: keptEdges };
      graph.nodes = keptNodes;
      graph.edges = keptEdges;
      for (const bucket of Object.values(mock.translationsByLang)) {
        for (const id of deletedIds) {
          delete bucket[id];
        }
      }
      graph.topic.revision += 1;
      topic.revision = graph.topic.revision;
      syncMockTranslations(mock);
      syncMockActiveSessionViews(mock);
      emitMock(GRAFT_EVENTS.GRAPH_UPDATED, {
        workspace_id: topic.workspace_id,
        topic_id: resolvedTopicId,
        revision: topic.revision,
        reason: "cleared_auto_nodes",
      });
    }

    const preservedLocked = graph.nodes.filter(
      (n) => n.topic_id === resolvedTopicId && n.human_locked,
    ).length;

    return {
      topic_id: resolvedTopicId,
      deleted_count: deletedCount,
      preserved_human_locked_count: preservedLocked,
      new_revision: topic.revision,
    };
  },

  async listTopicTranslations(params: {
    topicId: string;
    targetLang?: string | null;
  }): Promise<Record<string, NodeTranslation>> {
    if (isTauriRuntime()) {
      return invokeCommand<Record<string, NodeTranslation>>("list_topic_translations", {
        topicId: params.topicId,
        targetLang: params.targetLang ?? undefined,
      });
    }

    const mock = getMock();
    const cleanTopicId = params.topicId.trim();
    if (!cleanTopicId) {
      throw new Error("topic_id cannot be empty");
    }
    const explicitLang =
      params.targetLang !== undefined
        ? normalizeMockDisplayLangSetting(params.targetLang)
        : undefined;
    const targetLang =
      explicitLang !== undefined
        ? (explicitLang ?? "zh-CN")
        : (mock.state.settings.display_language ?? mock.state.display_language ?? "zh-CN");

    const bucket = mock.translationsByLang[targetLang] ?? {};
    const visibleNodes = [
      ...(mock.state.graph?.topic.id === cleanTopicId ? mock.state.graph.nodes : []),
      ...mock.state.global_redlines,
    ];
    const result: Record<string, NodeTranslation> = {};
    for (const node of visibleNodes) {
      const tr = bucket[node.id];
      if (tr && tr.source_hash === mockSourceHash(node)) {
        result[node.id] = structuredClone(tr);
      }
    }
    return result;
  },

  async detectCliDistillers(): Promise<CliDistillerStatus[]> {
    if (isTauriRuntime()) {
      return invokeCommand<CliDistillerStatus[]>("detect_cli_distillers");
    }
    return structuredClone(getMock().state.cli_distillers);
  },

  async distillSessionNow(params?: {
    logPath?: string | null;
    workspaceId?: string | null;
    topicId?: string | null;
    maxTurns?: number | null;
  }): Promise<DistillBackfillResult> {
    if (isTauriRuntime()) {
      return invokeCommand<DistillBackfillResult>("distill_session_now", {
        logPath: params?.logPath ?? undefined,
        workspaceId: params?.workspaceId ?? undefined,
        topicId: params?.topicId ?? undefined,
        maxTurns: params?.maxTurns ?? undefined,
      });
    }

    const mock = getMock();
    const cfg = mock.state.settings.distiller;
    if (!cfg.enabled) {
      throw new Error(
        "Distiller is disabled. Enable Gemini CLI, Antigravity CLI, or an API provider in Settings first.",
      );
    }

    const isCli = cfg.provider === "gemini_cli" || cfg.provider === "agy_cli";
    if (isCli) {
      const cliEntry = mock.state.cli_distillers.find((c) => c.provider === cfg.provider);
      const hasCustom = Boolean(cfg.cli_path?.trim());
      if (!hasCustom && !cliEntry?.installed) {
        throw new Error(
          cfg.provider === "gemini_cli"
            ? "Gemini CLI binary (`gemini`) was not found on PATH. Install via `npm i -g @google/gemini-cli` or configure another distiller provider."
            : "Antigravity CLI binary (`agy`) was not found. Install `~/.gemini/bin/agy` or configure another distiller provider.",
        );
      }
    } else if (cfg.provider !== "ollama" && !mock.realApiKey) {
      throw new Error(
        `Distiller (${cfg.provider}) is incomplete: configure base_url, model, and api_key in Settings.`,
      );
    }

    const wsId = params?.workspaceId ?? mock.state.active_workspace_id;
    if (!wsId) {
      throw new Error("no active workspace found; create or select a workspace first");
    }

    const session = params?.logPath
      ? mock.state.sessions.find((s) => s.log_path === params.logPath)
      : mock.state.sessions.find((s) => s.workspace_id === wsId && s.is_active) ??
        mock.state.sessions.find((s) => s.workspace_id === wsId) ??
        mock.state.sessions.find((s) => s.workspace_id === null);

    if (!session) {
      throw new Error(
        "no tracked coding agent session found for the active workspace; send a turn in Antigravity, Codex, or Claude Code first",
      );
    }
    if (session.workspace_id !== null && session.workspace_id !== wsId) {
      throw new Error(
        `session \`${session.id}\` belongs to workspace \`${session.workspace_id}\`, not \`${wsId}\``,
      );
    }

    // Mirror Rust `resolve_topic_for_workspace` (`ensure_active_topic` when no active topic exists)
    let topicId = params?.topicId ?? mock.state.active_topic_id;
    if (!topicId) {
      const ws = mock.state.workspaces.find((w) => w.id === wsId);
      if (!ws) {
        throw new Error(`workspace ${wsId} not found`);
      }
      const ts = nowIso();
      const autoTopic: Topic = {
        id: `topic-${Date.now()}`,
        workspace_id: wsId,
        title: "Active Session",
        summary: "",
        status: "active",
        revision: 1,
        created_at: ts,
        updated_at: ts,
      };
      mock.allTopics.unshift(autoTopic);
      mock.graphsByTopic[autoTopic.id] = { nodes: [], edges: [] };
      ws.active_topic_id = autoTopic.id;
      syncMockActiveWorkspaceProjection(mock);
      topicId = autoTopic.id;
    }

    // Small realistic delay in browser preview so loading transitions can be inspected
    await new Promise((resolve) => window.setTimeout(resolve, 360));

    const source: AgentSource =
      session.tool === "codex"
        ? "codex"
        : session.tool === "claude"
          ? "claude_code"
          : "antigravity";

    const graph = mock.state.graph;
    const backfillId = `n-backfill-${topicId}-1`;
    const alreadyExists = Boolean(graph?.nodes.some((n) => n.id === backfillId));
    const stats = {
      nodes_created: 0,
      nodes_updated: 0,
      nodes_rejected: 0,
      nodes_accepted: 0,
      edges_created: 0,
      skipped_human_locked: 0,
      skipped_errors: 0,
    };

    if (graph && graph.topic.id === topicId && !alreadyExists) {
      const ts = nowIso();
      const createdNode: Node = {
        id: backfillId,
        workspace_id: wsId,
        topic_id: topicId,
        kind: "proposal",
        title: "支持免 API Key 的 Gemini CLI / Antigravity CLI 后台无头提炼",
        detail: "通过 stdin 管道喂入增量对话，解析严格 DistillDelta JSON 并遵守人类权威锁。",
        status: "proposed",
        verdict_reason: null,
        verdict_by: "auto",
        is_global_redline: false,
        human_locked: false,
        source_tool: session.tool,
        source_session_id: session.id,
        file_anchors: ["crates/graft-watcher/src/distiller.rs"],
        confidence: 0.91,
        created_at: ts,
        updated_at: ts,
      };
      graph.nodes.push(createdNode);
      graph.topic.revision += 1;
      stats.nodes_created = 1;
      syncMockActiveSessionViews(mock);
    }

    const completedEvent: DistillCompletedEvent = {
      workspace_id: wsId,
      topic_id: topicId,
      source,
      log_path: session.log_path,
      external_session_id: session.external_session_id,
      stats,
    };

    emitMock(GRAFT_EVENTS.DISTILL_COMPLETED, completedEvent);
    emitMock(GRAFT_EVENTS.GRAPH_UPDATED, {
      workspace_id: wsId,
      topic_id: topicId,
      revision: graph?.topic.revision ?? 1,
      reason: "backfill_distill",
    });

    return {
      workspace_id: wsId,
      topic_id: topicId,
      log_path: session.log_path,
      applied: true,
      stats,
      message:
        stats.nodes_created > 0
          ? `Distilled session: +${stats.nodes_created} created`
          : "No new reasoning nodes found in recent session turns.",
    };
  },

  async detectIntegrations(): Promise<IntegrationsStatus> {
    if (isTauriRuntime()) {
      return invokeCommand<IntegrationsStatus>("detect_integrations");
    }
    return structuredClone(getMock().integrations);
  },

  async toggleMcpIntegration(tool: McpToolTarget, enable: boolean): Promise<ConfigWriteResult> {
    if (isTauriRuntime()) {
      return invokeCommand<ConfigWriteResult>("toggle_mcp_integration", { tool, enable });
    }
    const mock = getMock();
    const item =
      tool === "antigravity"
        ? mock.integrations.antigravity_mcp
        : tool === "codex"
          ? mock.integrations.codex_mcp
          : mock.integrations.claude_mcp;
    item.configured = enable;
    mock.integrations.items = [
      mock.integrations.antigravity_mcp,
      mock.integrations.codex_mcp,
      mock.integrations.claude_mcp,
      mock.integrations.codex_profile,
    ];
    return {
      config_path: item.config_path,
      backup_path: `${item.config_path}.20261229T124900Z.bak`,
      changed: true,
      preview: item.preview_snippet,
    };
  },

  async toggleCodexGraftProfile(enable: boolean): Promise<ConfigWriteResult> {
    if (isTauriRuntime()) {
      return invokeCommand<ConfigWriteResult>("toggle_codex_graft_profile", { enable });
    }
    const mock = getMock();
    mock.integrations.codex_profile.configured = enable;
    mock.integrations.items = [
      mock.integrations.antigravity_mcp,
      mock.integrations.codex_mcp,
      mock.integrations.claude_mcp,
      mock.integrations.codex_profile,
    ];
    return {
      config_path: mock.integrations.codex_profile.config_path,
      backup_path: "~/.codex/config.toml.20261229T124900Z.bak",
      changed: true,
      preview: mock.integrations.codex_profile.preview_snippet,
    };
  },

  async subscribe<K extends MockEventName>(
    event: K,
    handler: (payload: MockEventMap[K]) => void,
  ): Promise<UnlistenFn> {
    if (isTauriRuntime()) {
      return listen<MockEventMap[K]>(event, (ev) => handler(ev.payload));
    }
    const mock = getMock();
    let set = mock.listeners.get(event);
    if (!set) {
      set = new Set();
      mock.listeners.set(event, set);
    }
    const wrapped = handler as MockListener<MockEventName>;
    set.add(wrapped);
    return () => {
      set?.delete(wrapped);
    };
  },
};
