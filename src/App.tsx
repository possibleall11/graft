import NumberFlow from "@number-flow/react";
import {
  Archive,
  ArrowUpRight,
  ChevronDown,
  FileText,
  FoldVertical,
  FolderPlus,
  GitBranchPlus,
  Languages,
  Loader2,
  Pin,
  Plus,
  Radio,
  RotateCcw,
  SlidersHorizontal,
  Trash2,
  X,
} from "lucide-react";
import { AnimatePresence, MotionConfig, motion } from "motion/react";
import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, isTauriRuntime } from "./api";
import {
  ActiveSessionsStrip,
  type SplitSessionResult,
} from "./components/ActiveSessionsStrip";
import { BriefDrawer } from "./components/BriefDrawer";
import { GraftMark } from "./components/GraftMark";
import { ReasoningTreeView } from "./components/ReasoningTreeView";
import { RejectTray } from "./components/RejectTray";
import { SawtoothSparkline } from "./components/SawtoothSparkline";
import { SettingsSheet, type SettingsTab } from "./components/SettingsSheet";

const ReasoningDagView = lazy(() =>
  import("./components/ReasoningDagView").then((m) => ({ default: m.ReasoningDagView })),
);
import {
  distillerShortLabel,
  formatCompactTokens,
  formatDisplayLanguageLabel,
  isCliDistillerProvider,
  isDistillerConfigured,
  isSessionBloated,
  selectBackfillSession,
  shortenPath,
  toCompactTokenParts,
  toolBadge,
} from "./lib/format";
import {
  BLUR_SWAP_ANIMATE,
  BLUR_SWAP_EXIT,
  BLUR_SWAP_INITIAL,
  BLUR_SWAP_TRANSITION,
  SPRING_SNAPPY,
} from "./lib/motion";
import { formatError } from "./lib/utils";
import {
  GRAFT_EVENTS,
  type ActiveSessionView,
  type AppSettings,
  type CreateNodePayload,
  type DashboardState,
  type DistillCompletedEvent,
  type DistillErrorEvent,
  type EdgeKind,
  type GraphUpdatedEvent,
  type HandoffResult,
  type MainPanelMode,
  type Node,
  type ProxyEvent,
  type RejectionOutcome,
  type SawtoothConfig,
  type SessionLiveness,
  type SessionSnapshot,
  type SessionView,
  type SubagentActivityView,
  type ToolKind,
} from "./types";

const RUNNING_WINDOW_MS = 5 * 60_000;
const RECENT_WINDOW_MS = 60 * 60_000;

function classifySessionLivenessFallback(
  lastEventAt: string,
  subagents: SubagentActivityView[] | undefined,
  isLiveEvent?: boolean,
): SessionLiveness {
  if (isLiveEvent === true) return "running";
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

function resolveActiveViewLiveness(view: ActiveSessionView): SessionLiveness {
  if (view.liveness === "running" || view.liveness === "recent" || view.liveness === "idle") {
    return view.liveness;
  }
  return classifySessionLivenessFallback(view.session.last_event_at, view.subagents);
}

function countLiveSubagents(view: ActiveSessionView): number {
  return (view.subagents ?? []).filter(
    (s) => s.status === "working" || s.status === "waiting",
  ).length;
}

interface StatusNoticeAction {
  label: string;
  onClick: () => void;
  scopedWorkspaceId?: string | null;
  scopedTopicId?: string | null;
}

interface StatusNotice {
  id: number;
  tone: "neutral" | "warn";
  text: string;
  action?: StatusNoticeAction;
}

interface AutoFollowNotice {
  id: number;
  targetWorkspaceId: string | null;
  targetTopicId: string | null;
  workspaceName: string | null;
  topicTitle: string | null;
  sourceTool: ToolKind | null;
  previousWorkspaceId: string | null;
  previousTopicId: string | null;
}

interface BackfillTarget {
  workspaceId: string | null;
  topicId: string | null;
  topicTitle: string | null;
  logPath: string | null;
}

export function App() {
  const [dashboard, setDashboard] = useState<DashboardState | null>(null);
  const [loading, setLoading] = useState(true);
  const [viewMode, setViewMode] = useState<MainPanelMode>("tree");

  // Header dropdowns
  const [openMenu, setOpenMenu] = useState<"workspace" | "topic" | null>(null);
  const [newWorkspacePath, setNewWorkspacePath] = useState("");
  const [newTopicTitle, setNewTopicTitle] = useState("");
  const [menuBusy, setMenuBusy] = useState(false);

  // Overlays
  const [rejectTarget, setRejectTarget] = useState<Node | null>(null);
  const [briefOpen, setBriefOpen] = useState(false);
  const [briefFocusNodeId, setBriefFocusNodeId] = useState<string | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settingsTab, setSettingsTab] = useState<SettingsTab>("integrations");
  const [settingsTabNonce, setSettingsTabNonce] = useState(0);

  // Live transient UI states
  const [showOriginal, setShowOriginal] = useState(false);
  const [translatingTopicId, setTranslatingTopicId] = useState<string | null>(null);
  const translating = translatingTopicId !== null;
  const [clearConfirmOpen, setClearConfirmOpen] = useState(false);
  const [clearingAutoNodes, setClearingAutoNodes] = useState(false);
  const [justClearedTopicId, setJustClearedTopicId] = useState<string | null>(null);
  const [manualFoldArmed, setManualFoldArmed] = useState(false);
  const [handoffBusy, setHandoffBusy] = useState(false);
  const [backfillTarget, setBackfillTarget] = useState<BackfillTarget | null>(null);
  const backfilling = backfillTarget !== null;
  const [notice, setNotice] = useState<StatusNotice | null>(null);
  const [autoFollowNotice, setAutoFollowNotice] = useState<AutoFollowNotice | null>(null);
  const [revertingAutoFollow, setRevertingAutoFollow] = useState(false);
  const [togglingAutoFollow, setTogglingAutoFollow] = useState(false);
  const [settingsWriteBusy, setSettingsWriteBusy] = useState(false);
  const [rebindPopoverOpen, setRebindPopoverOpen] = useState(false);
  const [rebindDismissSignal, setRebindDismissSignal] = useState(0);
  const noticeTimerRef = useRef<number | null>(null);
  const autoFollowTimerRef = useRef<number | null>(null);
  const autoFollowNoticeSeqRef = useRef<number>(0);
  const revertingAutoFollowRef = useRef(false);
  const autoFollowToggleBusyRef = useRef(false);
  const settingsWriteTailRef = useRef<Promise<unknown>>(Promise.resolve());
  const settingsWriteCountRef = useRef(0);
  const routingWriteTailRef = useRef<Promise<unknown>>(Promise.resolve());
  const routingActionSeqRef = useRef<number>(0);
  const routingInFlightRef = useRef<number>(0);
  const refreshInFlightRef = useRef<number>(0);
  const refreshSeqRef = useRef<number>(0);
  const dashboardRef = useRef<DashboardState | null>(null);
  const primarySessionRef = useRef<SessionView | null>(null);
  const settingsOpenRef = useRef(false);
  const menuContainerRef = useRef<HTMLDivElement | null>(null);
  const isMountedRef = useRef(true);
  const translatingRef = useRef(false);
  const clearingRef = useRef(false);
  const backfillingRef = useRef(false);
  const inFlightBackfillRef = useRef<BackfillTarget | null>(null);
  const recentBackfillRef = useRef<{ logPath: string; topicId: string; at: number } | null>(null);

  dashboardRef.current = dashboard;
  settingsOpenRef.current = settingsOpen;

  const dismissAutoFollowNotice = useCallback((onlyIfId?: number) => {
    if (onlyIfId !== undefined) {
      setAutoFollowNotice((cur) => {
        if (!cur || cur.id !== onlyIfId) return cur;
        if (autoFollowTimerRef.current !== null) {
          window.clearTimeout(autoFollowTimerRef.current);
          autoFollowTimerRef.current = null;
        }
        return null;
      });
      return;
    }
    if (autoFollowTimerRef.current !== null) {
      window.clearTimeout(autoFollowTimerRef.current);
      autoFollowTimerRef.current = null;
    }
    setAutoFollowNotice(null);
  }, []);

  const showNotice = useCallback(
    (
      text: string,
      tone: "neutral" | "warn" = "neutral",
      action?: StatusNoticeAction,
    ) => {
      if (noticeTimerRef.current !== null) {
        window.clearTimeout(noticeTimerRef.current);
      }
      setNotice({ id: Date.now(), tone, text, action });
      noticeTimerRef.current = window.setTimeout(
        () => {
          setNotice(null);
          noticeTimerRef.current = null;
        },
        action ? 6_500 : 4_200,
      );
    },
    [],
  );

  const dismissRebindPopover = useCallback(() => {
    setRebindDismissSignal((n) => n + 1);
  }, []);

  // Serialize all `updateSettings` writes (toolbar toggle + SettingsSheet saves) through a
  // single FIFO queue so concurrent reads/writes never clobber fields or wipe a new API key.
  const runSerializedSettingsUpdate = useCallback(
    <T,>(task: () => Promise<T>): Promise<T> => {
      settingsWriteCountRef.current += 1;
      setSettingsWriteBusy(true);
      const run = settingsWriteTailRef.current
        .catch(() => {})
        .then(task)
        .finally(() => {
          settingsWriteCountRef.current = Math.max(0, settingsWriteCountRef.current - 1);
          if (isMountedRef.current && settingsWriteCountRef.current === 0) {
            setSettingsWriteBusy(false);
          }
        });
      settingsWriteTailRef.current = run.catch(() => {});
      return run;
    },
    [],
  );

  const saveSettingsSerialized = useCallback(
    (payload: AppSettings): Promise<AppSettings> =>
      runSerializedSettingsUpdate(() => api.updateSettings(payload)),
    [runSerializedSettingsUpdate],
  );

  const refreshDashboard = useCallback(async (): Promise<DashboardState | null> => {
    const seq = ++refreshSeqRef.current;
    refreshInFlightRef.current += 1;
    try {
      const next = await api.getDashboardState();
      if (refreshSeqRef.current !== seq) return null;
      dashboardRef.current = next;
      setDashboard(next);
      return next;
    } catch (err) {
      if (refreshSeqRef.current !== seq) return null;
      showNotice(`读取状态失败: ${formatError(err, "未知错误")}`, "warn");
      return null;
    } finally {
      refreshInFlightRef.current = Math.max(0, refreshInFlightRef.current - 1);
      if (refreshSeqRef.current === seq) {
        setLoading(false);
      }
    }
  }, [showNotice]);

  // Initial load + live Tauri event subscriptions
  useEffect(() => {
    isMountedRef.current = true;
    void refreshDashboard();
    void api
      .getProxyStatus()
      .then((ps) => setManualFoldArmed(ps.manual_fold_pending))
      .catch(() => {});

    let disposed = false;
    const unlisteners: Array<() => void> = [];

    const attach = async () => {
      const register = async <K extends Parameters<typeof api.subscribe>[0]>(
        event: K,
        handler: Parameters<typeof api.subscribe<K>>[1],
      ) => {
        const unlisten = await api.subscribe(event, handler);
        if (disposed) {
          unlisten();
          return;
        }
        unlisteners.push(unlisten);
      };

      try {
        await register(GRAFT_EVENTS.SESSION_UPDATED, (snap: SessionSnapshot) => {
          const current = dashboardRef.current;
          const existingActiveView = (current?.active_session_views ?? []).find(
            (v) => v.session.id === snap.session_id || v.session.log_path === snap.log_path,
          );
          const activeViewNeedsHydration =
            snap.tool !== "human" &&
            (!existingActiveView ||
              existingActiveView.session.workspace_id !== snap.workspace_id ||
              existingActiveView.session.topic_id !== snap.topic_id);
          const needsHydration =
            !current ||
            activeViewNeedsHydration ||
            (snap.workspace_id != null &&
              (!current.active_workspace_id ||
                !current.workspaces.some((w) => w.id === snap.workspace_id))) ||
            (snap.topic_id != null &&
              (!current.active_topic_id ||
                (snap.workspace_id === current.active_workspace_id &&
                  !current.topics.some((t) => t.id === snap.topic_id))));

          setDashboard((prev) => {
            if (!prev) return prev;
            const idx = prev.sessions.findIndex(
              (s) => s.id === snap.session_id || s.log_path === snap.log_path,
            );
            const updated: SessionView = {
              id: snap.session_id,
              workspace_id: snap.workspace_id,
              topic_id: snap.topic_id,
              tool: snap.tool,
              external_session_id: snap.external_session_id,
              log_path: snap.log_path,
              cwd: snap.cwd,
              input_tokens: snap.last_input_tokens,
              output_tokens: snap.last_output_tokens,
              cached_tokens: snap.cached_tokens,
              total_tokens: snap.total_tokens,
              byte_offset: snap.cursor_offset,
              line_cursor: snap.line_cursor,
              epoch: idx >= 0 ? prev.sessions[idx].epoch : 0,
              is_active: true,
              last_event_at: snap.last_event_at,
              created_at: idx >= 0 ? prev.sessions[idx].created_at : snap.last_event_at,
              updated_at: snap.last_event_at,
              context_limit: snap.context_limit,
              usage_ratio: snap.usage_ratio,
              status: snap.status,
              model: snap.model,
              uncached_input_tokens: snap.uncached_input_tokens,
            };
            const nextSessions = [...prev.sessions];
            if (idx >= 0) nextSessions[idx] = updated;
            else nextSessions.unshift(updated);

            let nextActiveViews = prev.active_session_views;
            if (Array.isArray(prev.active_session_views)) {
              const avIdx = prev.active_session_views.findIndex(
                (v) => v.session.id === snap.session_id || v.session.log_path === snap.log_path,
              );
              if (avIdx >= 0) {
                const prevView = prev.active_session_views[avIdx];
                const bindingChanged =
                  prevView.session.workspace_id !== snap.workspace_id ||
                  prevView.session.topic_id !== snap.topic_id;
                // Keep prior binding tuple intact until `refreshDashboard()` swaps labels &
                // `shared_topic_session_count` atomically so phantom 1-member shared clusters
                // never flash mid-transition.
                const updatedView: ActiveSessionView = {
                  ...prevView,
                  session: {
                    ...prevView.session,
                    id: snap.session_id,
                    workspace_id: bindingChanged
                      ? prevView.session.workspace_id
                      : snap.workspace_id,
                    topic_id: bindingChanged ? prevView.session.topic_id : snap.topic_id,
                    tool: snap.tool,
                    external_session_id: snap.external_session_id,
                    log_path: snap.log_path,
                    cwd: bindingChanged ? prevView.session.cwd : snap.cwd,
                    input_tokens: snap.last_input_tokens,
                    output_tokens: snap.last_output_tokens,
                    cached_tokens: snap.cached_tokens,
                    total_tokens: snap.total_tokens,
                    byte_offset: snap.cursor_offset,
                    line_cursor: snap.line_cursor,
                    is_active: true,
                    last_event_at: snap.last_event_at,
                    updated_at: snap.last_event_at,
                  },
                  context_limit: snap.context_limit,
                  usage_ratio: snap.usage_ratio,
                  status: snap.status,
                  model: snap.model,
                  uncached_input_tokens: snap.uncached_input_tokens,
                  liveness: classifySessionLivenessFallback(
                    snap.last_event_at,
                    prevView.subagents,
                    snap.is_live_event,
                  ),
                };
                nextActiveViews = [...prev.active_session_views];
                nextActiveViews[avIdx] = updatedView;
              }
            }

            return {
              ...prev,
              sessions: nextSessions,
              active_session_views: nextActiveViews,
            };
          });

          if (needsHydration) {
            void refreshDashboard();
          }
        });

        await register(GRAFT_EVENTS.GRAPH_UPDATED, (ev: GraphUpdatedEvent) => {
          const refreshPromise = refreshDashboard();
          if (ev?.reason === "auto_follow_session") {
            const noticeId = ++autoFollowNoticeSeqRef.current;
            const current = dashboardRef.current;
            const targetWorkspaceId = ev.workspace_id ?? null;
            const targetTopicId = ev.topic_id ?? null;
            const initialWorkspaceName =
              ev.workspace_name?.trim() ||
              (targetWorkspaceId
                ? current?.workspaces.find((w) => w.id === targetWorkspaceId)?.name ?? null
                : null);
            const initialTopicTitle =
              ev.topic_title?.trim() ||
              (targetTopicId && targetWorkspaceId === current?.active_workspace_id
                ? current?.topics.find((t) => t.id === targetTopicId)?.title ?? null
                : null);

            if (autoFollowTimerRef.current !== null) {
              window.clearTimeout(autoFollowTimerRef.current);
              autoFollowTimerRef.current = null;
            }
            setBriefFocusNodeId(null);
            setRejectTarget(null);
            setClearConfirmOpen(false);
            setAutoFollowNotice({
              id: noticeId,
              targetWorkspaceId,
              targetTopicId,
              workspaceName: initialWorkspaceName,
              topicTitle: initialTopicTitle,
              sourceTool: ev.source_tool ?? null,
              previousWorkspaceId: ev.previous_workspace_id ?? null,
              previousTopicId: ev.previous_topic_id ?? null,
            });

            autoFollowTimerRef.current = window.setTimeout(() => {
              autoFollowTimerRef.current = null;
              setAutoFollowNotice((cur) => (cur?.id === noticeId ? null : cur));
            }, 8_000);

            if (!initialWorkspaceName || !initialTopicTitle) {
              void refreshPromise.then((next) => {
                if (!isMountedRef.current || !next) return;
                const resolvedWs =
                  (targetWorkspaceId
                    ? next.workspaces.find((w) => w.id === targetWorkspaceId)?.name ?? null
                    : null) ?? null;
                const resolvedTopic =
                  (targetTopicId
                    ? next.topics.find((t) => t.id === targetTopicId)?.title ??
                      (next.graph?.topic.id === targetTopicId ? next.graph.topic.title : null)
                    : null) ?? null;
                if (!resolvedWs && !resolvedTopic) return;
                setAutoFollowNotice((cur) =>
                  cur && cur.id === noticeId
                    ? {
                        ...cur,
                        workspaceName: cur.workspaceName ?? resolvedWs,
                        topicTitle: cur.topicTitle ?? resolvedTopic,
                      }
                    : cur,
                );
              });
            }
          }
        });

        await register(GRAFT_EVENTS.DISTILL_COMPLETED, (ev: DistillCompletedEvent) => {
          const inFlight = inFlightBackfillRef.current;
          const recent = recentBackfillRef.current;
          const matchesInFlight =
            inFlight !== null &&
            (inFlight.logPath === null || inFlight.logPath === ev.log_path) &&
            (inFlight.topicId === null || inFlight.topicId === ev.topic_id);
          const matchesRecent =
            recent !== null &&
            Date.now() - recent.at < 800 &&
            recent.topicId === ev.topic_id &&
            recent.logPath === ev.log_path;

          if (!matchesInFlight && !matchesRecent) {
            const totalChanged =
              ev.stats.nodes_created +
              ev.stats.nodes_updated +
              ev.stats.nodes_accepted +
              ev.stats.nodes_rejected;
            if (totalChanged > 0) {
              showNotice(
                `后台提炼入图 · 新增 ${ev.stats.nodes_created} / 更新 ${ev.stats.nodes_updated} (已保护 ${ev.stats.skipped_human_locked} 个锁定节点)`,
              );
            }
          }
          void refreshDashboard();
        });

        await register(GRAFT_EVENTS.DISTILL_ERROR, (ev: DistillErrorEvent) => {
          showNotice(`后台提炼降级: ${ev.message}`, "warn");
        });

        await register(GRAFT_EVENTS.PROXY_TELEMETRY, (ev: ProxyEvent) => {
          if (ev.type === "manual_fold_requested") {
            setManualFoldArmed(true);
            return;
          }
          setDashboard((prev) => {
            if (!prev) return prev;
            if (ev.type === "started") {
              return {
                ...prev,
                proxy_telemetry: { ...prev.proxy_telemetry, running: true, bind_addr: ev.bind_addr },
              };
            }
            if (ev.type === "stopped") {
              setManualFoldArmed(false);
              return {
                ...prev,
                proxy_telemetry: { ...prev.proxy_telemetry, running: false, bind_addr: ev.bind_addr },
              };
            }
            if (ev.type === "request_recorded") {
              if (ev.point.folded) setManualFoldArmed(false);
              return {
                ...prev,
                proxy_telemetry: {
                  ...prev.proxy_telemetry,
                  total_requests: ev.total_requests,
                  folded_requests: ev.folded_requests,
                  total_tokens_saved: ev.total_tokens_saved,
                  current_epoch: ev.point.epoch,
                  last_raw_tokens: ev.point.raw_tokens,
                  last_sent_tokens: ev.point.sent_tokens,
                  recent_points: [...prev.proxy_telemetry.recent_points.slice(-59), ev.point],
                },
              };
            }
            if (ev.type === "config_updated") {
              return { ...prev, sawtooth_config: ev.config };
            }
            return prev;
          });
        });

        await register(GRAFT_EVENTS.HANDOFF_RESULT, (res: HandoffResult) => {
          const pct = res.saved_percent > 0 ? ` (-${Math.round(res.saved_percent)}%)` : "";
          showNotice(`${res.hint}${pct}`);
          // Refresh dashboard so handed-off sessions deactivated in SQLite clear stale amber state
          void refreshDashboard();
        });

        await register(GRAFT_EVENTS.SETTINGS_UPDATED, (settings: AppSettings) => {
          const prevLang = dashboardRef.current?.settings.display_language ?? null;
          setDashboard((prev) => (prev ? { ...prev, settings } : prev));
          if (prevLang !== (settings.display_language ?? null)) {
            void refreshDashboard();
          }
        });
      } catch {
        while (unlisteners.length > 0) {
          unlisteners.pop()?.();
        }
      }
    };

    void attach();

    return () => {
      disposed = true;
      isMountedRef.current = false;
      translatingRef.current = false;
      clearingRef.current = false;
      backfillingRef.current = false;
      revertingAutoFollowRef.current = false;
      autoFollowToggleBusyRef.current = false;
      inFlightBackfillRef.current = null;
      recentBackfillRef.current = null;
      refreshSeqRef.current += 1;
      routingActionSeqRef.current += 1;
      if (noticeTimerRef.current !== null) window.clearTimeout(noticeTimerRef.current);
      if (autoFollowTimerRef.current !== null) {
        window.clearTimeout(autoFollowTimerRef.current);
        autoFollowTimerRef.current = null;
      }
      for (const unlisten of unlisteners) unlisten();
    };
  }, [refreshDashboard, showNotice]);

  // Close header menus on outside click or Escape
  useEffect(() => {
    if (!openMenu) return;
    const onDown = (e: MouseEvent) => {
      if (menuContainerRef.current && !menuContainerRef.current.contains(e.target as globalThis.Node)) {
        setOpenMenu(null);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        setOpenMenu(null);
      }
    };
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [openMenu]);

  // Dismiss portaled rebind popover whenever any overlay/menu opens
  useEffect(() => {
    if (openMenu || settingsOpen || briefOpen || rejectTarget) {
      dismissRebindPopover();
    }
  }, [briefOpen, dismissRebindPopover, openMenu, rejectTarget, settingsOpen]);

  // Switch between Tree (440px) and DAG (760px) window modes
  const handleSwitchMode = useCallback(async (nextMode: MainPanelMode) => {
    dismissRebindPopover();
    setViewMode(nextMode);
    try {
      await api.setMainPanelMode(nextMode);
    } catch {
      // ignore resize error in non-Tauri preview
    }
  }, [dismissRebindPopover]);

  // Keyboard shortcuts (`⌘1` Tree, `⌘2` DAG, `⌘B` Brief, `⌘,` Settings)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey)) return;
      if (e.key === "1") {
        e.preventDefault();
        setOpenMenu(null);
        void handleSwitchMode("tree");
      } else if (e.key === "2") {
        e.preventDefault();
        setOpenMenu(null);
        void handleSwitchMode("dag");
      } else if (e.key.toLowerCase() === "b") {
        e.preventDefault();
        setOpenMenu(null);
        setSettingsOpen(false);
        setBriefOpen((o) => !o);
      } else if (e.key === ",") {
        e.preventDefault();
        setOpenMenu(null);
        setBriefOpen(false);
        if (settingsOpenRef.current) {
          setSettingsOpen(false);
        } else {
          setSettingsTab("integrations");
          setSettingsTabNonce((n) => n + 1);
          setSettingsOpen(true);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleSwitchMode]);

  const activeWorkspace = useMemo(
    () =>
      dashboard?.workspaces.find((w) => w.id === dashboard.active_workspace_id) ??
      dashboard?.workspaces[0] ??
      null,
    [dashboard?.active_workspace_id, dashboard?.workspaces],
  );

  const activeTopic = useMemo(
    () =>
      dashboard?.topics.find((t) => t.id === dashboard.active_topic_id) ??
      dashboard?.graph?.topic ??
      dashboard?.topics[0] ??
      null,
    [dashboard?.active_topic_id, dashboard?.graph?.topic, dashboard?.topics],
  );

  const topicNodes = dashboard?.graph?.nodes ?? [];
  const topicEdges = dashboard?.graph?.edges ?? [];
  const globalRedlines = dashboard?.global_redlines ?? [];
  const translations = dashboard?.translations ?? {};
  const resolvedDisplayLanguage = dashboard?.display_language ?? "zh-CN";

  const unlockedAutoCount = useMemo(
    () => topicNodes.filter((n) => !n.human_locked && !n.is_global_redline).length,
    [topicNodes],
  );

  // Close inline clear confirmation cleanly on workspace/topic switch or when 0 auto nodes remain
  useEffect(() => {
    setClearConfirmOpen(false);
  }, [dashboard?.active_workspace_id, dashboard?.active_topic_id]);

  useEffect(() => {
    if (unlockedAutoCount === 0) {
      setClearConfirmOpen(false);
    }
  }, [unlockedAutoCount]);

  useEffect(() => {
    if (!clearConfirmOpen || rejectTarget || briefOpen || settingsOpen || openMenu) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        setClearConfirmOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [briefOpen, clearConfirmOpen, openMenu, rejectTarget, settingsOpen]);

  const activeSessionViews = dashboard?.active_session_views ?? [];

  // Per-workspace live session metrics for promoting active workspaces first in dropdowns
  const workspaceActivityMap = useMemo(() => {
    const map = new Map<
      string,
      {
        runningCount: number;
        recentCount: number;
        liveSubagentCount: number;
        latestEventAt: string;
      }
    >();
    for (const view of activeSessionViews) {
      const wsId = view.session.workspace_id;
      if (!wsId) continue;
      const liveness = resolveActiveViewLiveness(view);
      const entry = map.get(wsId) ?? {
        runningCount: 0,
        recentCount: 0,
        liveSubagentCount: 0,
        latestEventAt: "",
      };
      if (liveness === "running") entry.runningCount += 1;
      else if (liveness === "recent") entry.recentCount += 1;
      entry.liveSubagentCount += countLiveSubagents(view);
      if (view.session.last_event_at > entry.latestEventAt) {
        entry.latestEventAt = view.session.last_event_at;
      }
      map.set(wsId, entry);
    }
    return map;
  }, [activeSessionViews]);

  const sortedWorkspaces = useMemo(() => {
    const list = [...(dashboard?.workspaces ?? [])];
    const activeWsId = dashboard?.active_workspace_id ?? null;
    const rank = (wsId: string): number => {
      const stats = workspaceActivityMap.get(wsId);
      if (stats && stats.runningCount > 0) return 0;
      if (stats && stats.recentCount > 0) return 1;
      if (wsId === activeWsId) return 2;
      return 3;
    };
    list.sort((a, b) => {
      const rDiff = rank(a.id) - rank(b.id);
      if (rDiff !== 0) return rDiff;
      const sa = workspaceActivityMap.get(a.id);
      const sb = workspaceActivityMap.get(b.id);
      const runDiff = (sb?.runningCount ?? 0) - (sa?.runningCount ?? 0);
      if (runDiff !== 0) return runDiff;
      const recDiff = (sb?.recentCount ?? 0) - (sa?.recentCount ?? 0);
      if (recDiff !== 0) return recDiff;
      const evDiff = (sb?.latestEventAt ?? "").localeCompare(sa?.latestEventAt ?? "");
      if (evDiff !== 0) return evDiff;
      return b.updated_at.localeCompare(a.updated_at);
    });
    return list;
  }, [dashboard?.active_workspace_id, dashboard?.workspaces, workspaceActivityMap]);

  // Per-topic live session metrics for promoting active topics first in dropdowns
  const topicActivityMap = useMemo(() => {
    const map = new Map<
      string,
      {
        runningCount: number;
        recentCount: number;
        liveSubagentCount: number;
        runningTools: string[];
        recentTools: string[];
        latestEventAt: string;
      }
    >();
    const activeWsId = dashboard?.active_workspace_id ?? null;
    for (const view of activeSessionViews) {
      if (!view.session.topic_id) continue;
      if (activeWsId && view.session.workspace_id !== activeWsId) continue;
      const tid = view.session.topic_id;
      const liveness = resolveActiveViewLiveness(view);
      const badge = toolBadge(view.session.tool);
      const entry = map.get(tid) ?? {
        runningCount: 0,
        recentCount: 0,
        liveSubagentCount: 0,
        runningTools: [],
        recentTools: [],
        latestEventAt: "",
      };
      if (liveness === "running") {
        entry.runningCount += 1;
        if (!entry.runningTools.includes(badge)) entry.runningTools.push(badge);
      } else if (liveness === "recent") {
        entry.recentCount += 1;
        if (!entry.recentTools.includes(badge)) entry.recentTools.push(badge);
      }
      entry.liveSubagentCount += countLiveSubagents(view);
      if (view.session.last_event_at > entry.latestEventAt) {
        entry.latestEventAt = view.session.last_event_at;
      }
      map.set(tid, entry);
    }
    return map;
  }, [activeSessionViews, dashboard?.active_workspace_id]);

  const sortedTopics = useMemo(() => {
    const list = [...(dashboard?.topics ?? [])];
    const activeTid = dashboard?.active_topic_id ?? null;
    const rank = (tid: string): number => {
      const stats = topicActivityMap.get(tid);
      if (stats && stats.runningCount > 0) return 0;
      if (stats && stats.recentCount > 0) return 1;
      if (tid === activeTid) return 2;
      return 3;
    };
    list.sort((a, b) => {
      const rDiff = rank(a.id) - rank(b.id);
      if (rDiff !== 0) return rDiff;
      const sa = topicActivityMap.get(a.id);
      const sb = topicActivityMap.get(b.id);
      const runDiff = (sb?.runningCount ?? 0) - (sa?.runningCount ?? 0);
      if (runDiff !== 0) return runDiff;
      const recDiff = (sb?.recentCount ?? 0) - (sa?.recentCount ?? 0);
      if (recDiff !== 0) return recDiff;
      const evDiff = (sb?.latestEventAt ?? "").localeCompare(sa?.latestEventAt ?? "");
      if (evDiff !== 0) return evDiff;
      return b.updated_at.localeCompare(a.updated_at);
    });
    return list;
  }, [dashboard?.active_topic_id, dashboard?.topics, topicActivityMap]);

  const activeTopicSessions = useMemo(() => {
    const wsId = dashboard?.active_workspace_id ?? null;
    const tid = dashboard?.active_topic_id ?? null;
    if (!wsId || !tid) return [];
    return activeSessionViews
      .filter((v) => v.session.workspace_id === wsId && v.session.topic_id === tid)
      .map((v) => ({
        ...v,
        liveness: resolveActiveViewLiveness(v),
      }));
  }, [activeSessionViews, dashboard?.active_topic_id, dashboard?.active_workspace_id]);

  const primarySession = useMemo(
    () =>
      selectBackfillSession(
        dashboard?.sessions ?? [],
        dashboard?.active_workspace_id ?? null,
        dashboard?.active_topic_id ?? null,
      ),
    [dashboard?.active_topic_id, dashboard?.active_workspace_id, dashboard?.sessions],
  );
  primarySessionRef.current = primarySession;

  const autoFollowEnabled = dashboard?.settings.auto_follow_active_session ?? true;

  const distillerConfig = dashboard?.settings.distiller ?? null;
  const distillerConfigured = useMemo(
    () => isDistillerConfigured(distillerConfig, dashboard?.cli_distillers),
    [dashboard?.cli_distillers, distillerConfig],
  );
  const distillerStatusLabel = useMemo(() => {
    if (!distillerConfig || !distillerConfig.enabled) return "提炼未开";
    return distillerShortLabel(distillerConfig.provider);
  }, [distillerConfig]);

  const openSettings = useCallback((initial: SettingsTab = "integrations") => {
    setOpenMenu(null);
    setBriefOpen(false);
    setSettingsTab(initial);
    setSettingsTabNonce((n) => n + 1);
    setSettingsOpen(true);
  }, []);

  const backfillingCurrentTopic = Boolean(
    backfillTarget &&
      backfillTarget.workspaceId === (dashboard?.active_workspace_id ?? null) &&
      (backfillTarget.topicId === null ||
        backfillTarget.topicId === (dashboard?.active_topic_id ?? null)),
  );

  const focusNode = useMemo(
    () => (briefFocusNodeId ? topicNodes.find((n) => n.id === briefFocusNodeId) ?? null : null),
    [briefFocusNodeId, topicNodes],
  );

  // Pre-compute downstream `based_on` count matching `crates/graft-core/src/graph.rs::cascade_stale_dependents_in_tx`
  const rejectDownstreamCount = useMemo(() => {
    if (!rejectTarget) return 0;
    const visited = new Set<string>([rejectTarget.id]);
    const queue = [rejectTarget.id];
    let count = 0;
    while (queue.length > 0) {
      const cur = queue.shift()!;
      for (const e of topicEdges) {
        if (e.kind === "based_on" && e.to_id === cur && !visited.has(e.from_id)) {
          visited.add(e.from_id);
          const dep = topicNodes.find((n) => n.id === e.from_id);
          if (!dep) continue;
          if (dep.status === "proposed" || dep.status === "accepted") {
            count += 1;
            queue.push(e.from_id);
          } else if (dep.status === "stale") {
            queue.push(e.from_id);
          }
        }
      }
    }
    return count;
  }, [rejectTarget, topicEdges, topicNodes]);

  // Shared FIFO-serialized, stale-guarded routing switcher (workspace + optional topic).
  // Returns `true` only when this call completed as the latest routing action; superseded
  // or unmounted calls return `false` without leaking stale errors or warnings.
  const switchWorkspaceAndTopic = useCallback(
    (
      targetWorkspaceId: string,
      targetTopicId: string | null,
      options?: {
        force?: boolean;
        warnOnMissingTopic?: boolean;
        keepAutoFollowNoticeUntilSettled?: boolean;
      },
    ): Promise<boolean> => {
      const seq = ++routingActionSeqRef.current;
      routingInFlightRef.current += 1;
      if (!options?.keepAutoFollowNoticeUntilSettled) {
        dismissAutoFollowNotice();
      }
      setOpenMenu(null);
      setClearConfirmOpen(false);
      dismissRebindPopover();

      const task = routingWriteTailRef.current
        .catch(() => {})
        .then(async (): Promise<boolean> => {
          if (!isMountedRef.current || routingActionSeqRef.current !== seq) {
            return false;
          }

          let didSwitchWorkspace = false;
          const currentWorkspaceId = dashboardRef.current?.active_workspace_id ?? null;
          const currentTopicId = dashboardRef.current?.active_topic_id ?? null;
          const mustForce =
            Boolean(options?.force) ||
            routingInFlightRef.current > 1 ||
            refreshInFlightRef.current > 0;
          const workspaceChanged = mustForce || targetWorkspaceId !== currentWorkspaceId;

          if (workspaceChanged) {
            try {
              await api.setActiveWorkspace(targetWorkspaceId);
            } catch (err) {
              if (!isMountedRef.current || routingActionSeqRef.current !== seq) {
                return false;
              }
              throw err;
            }
            didSwitchWorkspace = true;
            if (!isMountedRef.current || routingActionSeqRef.current !== seq) {
              return false;
            }
          }

          if (
            targetTopicId &&
            (mustForce || didSwitchWorkspace || targetTopicId !== currentTopicId)
          ) {
            try {
              await api.setActiveTopic(targetWorkspaceId, targetTopicId);
            } catch (err) {
              if (!isMountedRef.current || routingActionSeqRef.current !== seq) {
                return false;
              }
              if (didSwitchWorkspace) {
                setBriefFocusNodeId(null);
                setRejectTarget(null);
                await refreshDashboard();
                if (!isMountedRef.current || routingActionSeqRef.current !== seq) {
                  return false;
                }
              }
              if (options?.warnOnMissingTopic) {
                showNotice(
                  `已切回工作区，但原议题不可用: ${formatError(err, "可能已归档或删除")}`,
                  "warn",
                );
                return true;
              }
              throw err;
            }
            if (!isMountedRef.current || routingActionSeqRef.current !== seq) {
              return false;
            }
          }

          setBriefFocusNodeId(null);
          setRejectTarget(null);
          await refreshDashboard();
          return isMountedRef.current && routingActionSeqRef.current === seq;
        })
        .finally(() => {
          routingInFlightRef.current = Math.max(0, routingInFlightRef.current - 1);
        });

      routingWriteTailRef.current = task.catch(() => {});
      return task;
    },
    [dismissAutoFollowNotice, dismissRebindPopover, refreshDashboard, showNotice],
  );

  // Workspace & Topic CRUD handlers
  const handleSelectWorkspace = async (workspaceId: string) => {
    setOpenMenu(null);
    setClearConfirmOpen(false);
    dismissAutoFollowNotice();
    if (
      workspaceId === dashboard?.active_workspace_id &&
      refreshInFlightRef.current === 0 &&
      routingInFlightRef.current === 0
    ) {
      return;
    }
    try {
      await switchWorkspaceAndTopic(workspaceId, null, { force: true });
    } catch (err) {
      showNotice(formatError(err, "切换工作区失败"), "warn");
    }
  };

  const handleCreateWorkspace = async (e: React.FormEvent) => {
    e.preventDefault();
    const path = newWorkspacePath.trim();
    if (!path || menuBusy) return;
    setClearConfirmOpen(false);
    dismissAutoFollowNotice();
    setMenuBusy(true);
    try {
      await api.createWorkspace(path);
      setNewWorkspacePath("");
      setOpenMenu(null);
      setBriefFocusNodeId(null);
      setRejectTarget(null);
      await refreshDashboard();
      showNotice(`已绑定工作区 ${shortenPath(path)}`);
    } catch (err) {
      showNotice(formatError(err, "创建工作区失败"), "warn");
    } finally {
      setMenuBusy(false);
    }
  };

  const handleSelectTopic = async (topicId: string) => {
    setOpenMenu(null);
    setClearConfirmOpen(false);
    dismissAutoFollowNotice();
    if (!dashboard?.active_workspace_id) return;
    if (
      topicId === dashboard.active_topic_id &&
      refreshInFlightRef.current === 0 &&
      routingInFlightRef.current === 0
    ) {
      return;
    }
    try {
      await switchWorkspaceAndTopic(dashboard.active_workspace_id, topicId, { force: true });
    } catch (err) {
      showNotice(formatError(err, "切换议题失败"), "warn");
    }
  };

  const handleCreateTopic = async (e: React.FormEvent) => {
    e.preventDefault();
    const title = newTopicTitle.trim();
    if (!title || !dashboard?.active_workspace_id || menuBusy) return;
    setClearConfirmOpen(false);
    dismissAutoFollowNotice();
    setMenuBusy(true);
    try {
      await api.createTopic(dashboard.active_workspace_id, title);
      setNewTopicTitle("");
      setOpenMenu(null);
      setBriefFocusNodeId(null);
      setRejectTarget(null);
      await refreshDashboard();
      showNotice(`已创建并切换至议题「${title}」`);
    } catch (err) {
      showNotice(formatError(err, "创建议题失败"), "warn");
    } finally {
      setMenuBusy(false);
    }
  };

  const handleRevertAutoFollow = useCallback(async () => {
    const cur = autoFollowNotice;
    if (!cur?.previousWorkspaceId || revertingAutoFollowRef.current) return;
    if (autoFollowTimerRef.current !== null) {
      window.clearTimeout(autoFollowTimerRef.current);
      autoFollowTimerRef.current = null;
    }
    revertingAutoFollowRef.current = true;
    setRevertingAutoFollow(true);
    try {
      await switchWorkspaceAndTopic(cur.previousWorkspaceId, cur.previousTopicId, {
        force: true,
        warnOnMissingTopic: true,
        keepAutoFollowNoticeUntilSettled: true,
      });
      if (isMountedRef.current) {
        dismissAutoFollowNotice(cur.id);
      }
    } catch (err) {
      if (isMountedRef.current) {
        dismissAutoFollowNotice(cur.id);
        showNotice(formatError(err, "切回原工作区失败"), "warn");
      }
    } finally {
      revertingAutoFollowRef.current = false;
      if (isMountedRef.current) {
        setRevertingAutoFollow(false);
      }
    }
  }, [
    autoFollowNotice,
    dismissAutoFollowNotice,
    showNotice,
    switchWorkspaceAndTopic,
  ]);

  const handleToggleAutoFollow = useCallback(async () => {
    if (autoFollowToggleBusyRef.current || settingsWriteCountRef.current > 0) return;
    const currentSettings = dashboardRef.current?.settings;
    if (!currentSettings) return;

    const targetEnabled = !currentSettings.auto_follow_active_session;
    autoFollowToggleBusyRef.current = true;
    setTogglingAutoFollow(true);
    try {
      await runSerializedSettingsUpdate(async () => {
        // Read latest persisted settings inside the serialized critical section so an
        // immediately preceding SettingsSheet save (e.g. new API key) is never clobbered.
        let baseSettings = dashboardRef.current?.settings ?? currentSettings;
        try {
          baseSettings = await api.getSettings();
        } catch {
          // Fall back to latest dashboard settings snapshot if transient read fails
        }
        const saved = await api.updateSettings({
          ...baseSettings,
          auto_follow_active_session: targetEnabled,
        });
        if (isMountedRef.current) {
          dashboardRef.current = dashboardRef.current
            ? { ...dashboardRef.current, settings: saved }
            : dashboardRef.current;
          setDashboard((prev) => (prev ? { ...prev, settings: saved } : prev));
        }
        return saved;
      });
    } catch (err) {
      if (isMountedRef.current) {
        showNotice(formatError(err, "更新自动跟随模式失败"), "warn");
      }
    } finally {
      autoFollowToggleBusyRef.current = false;
      if (isMountedRef.current) {
        setTogglingAutoFollow(false);
      }
    }
  }, [runSerializedSettingsUpdate, showNotice]);

  const handleJumpToSession = useCallback(
    async (view: ActiveSessionView) => {
      const targetWsId = view.session.workspace_id;
      if (!targetWsId) return;
      const targetTopicId = view.topic_archived ? null : view.session.topic_id;
      try {
        const applied = await switchWorkspaceAndTopic(targetWsId, targetTopicId, { force: true });
        if (applied && view.topic_archived && isMountedRef.current) {
          showNotice("该会话原绑定议题已归档，请点击右侧分流图标重新指定活跃议题", "warn");
        }
      } catch (err) {
        if (isMountedRef.current) {
          showNotice(formatError(err, "跳转至会话议题失败"), "warn");
        }
      }
    },
    [showNotice, switchWorkspaceAndTopic],
  );

  const handleRebindSession = useCallback(
    async (
      view: ActiveSessionView,
      workspaceId: string,
      topicId: string,
      topicTitleHint?: string,
    ) => {
      await api.rebindSessionTopic(view.session.log_path, workspaceId, topicId);
      const next = await refreshDashboard();
      if (!isMountedRef.current) return;
      const wsName =
        next?.workspaces.find((w) => w.id === workspaceId)?.name ??
        dashboardRef.current?.workspaces.find((w) => w.id === workspaceId)?.name ??
        "工作区";
      const topicTitle =
        next?.active_session_views?.find((v) => v.session.id === view.session.id)?.topic_title ??
        next?.topics.find((t) => t.id === topicId)?.title ??
        topicTitleHint?.trim() ??
        "目标议题";
      showNotice(`已将 ${toolBadge(view.session.tool)} 会话绑定至「${wsName} · ${topicTitle}」`);
    },
    [refreshDashboard, showNotice],
  );

  const handleSplitSessionToNewTopic = useCallback(
    async (
      view: ActiveSessionView,
      workspaceId: string,
      topicTitle: string,
    ): Promise<SplitSessionResult> => {
      const isActiveWorkspace = workspaceId === dashboardRef.current?.active_workspace_id;
      if (isActiveWorkspace) {
        dismissAutoFollowNotice();
      }
      const created = await api.createTopic(workspaceId, topicTitle);
      if (isMountedRef.current && workspaceId === dashboardRef.current?.active_workspace_id) {
        setBriefFocusNodeId(null);
        setRejectTarget(null);
        setClearConfirmOpen(false);
      }
      try {
        await api.rebindSessionTopic(view.session.log_path, workspaceId, created.id);
      } catch (err) {
        await refreshDashboard();
        return {
          status: "rebind_failed",
          createdTopic: created,
          errorMessage: formatError(err, "改绑会话至新话题失败"),
        };
      }
      await refreshDashboard();
      if (isMountedRef.current) {
        showNotice(`已将 ${toolBadge(view.session.tool)} 会话拆分至新话题「${created.title}」`);
      }
      return { status: "ok", createdTopic: created };
    },
    [dismissAutoFollowNotice, refreshDashboard, showNotice],
  );

  const handleArchiveTopic = async (topicId: string) => {
    if (menuBusy) return;
    setClearConfirmOpen(false);
    setMenuBusy(true);
    try {
      const archived = await api.archiveTopic(topicId);
      setOpenMenu(null);
      setBriefFocusNodeId(null);
      setRejectTarget(null);
      await refreshDashboard();
      showNotice(`已归档议题「${archived.title}」`);
    } catch (err) {
      showNotice(formatError(err, "归档议题失败"), "warn");
    } finally {
      setMenuBusy(false);
    }
  };

  // Node CRUD handlers
  const handleAcceptNode = async (nodeId: string) => {
    try {
      const outcome = await api.acceptNode(nodeId);
      await refreshDashboard();
      if (outcome.restored_node_ids.length > 0) {
        showNotice(`已采纳并恢复 ${outcome.restored_node_ids.length} 个下游节点`);
      }
    } catch (err) {
      showNotice(formatError(err, "采纳节点失败"), "warn");
    }
  };

  const handleConfirmReject = async (
    nodeId: string,
    reason: string,
    promoteGlobalRedline: boolean,
  ): Promise<RejectionOutcome> => {
    const outcome = await api.rejectNode(nodeId, reason, promoteGlobalRedline);
    await refreshDashboard();
    return outcome;
  };

  const handleDeleteNode = async (nodeId: string) => {
    try {
      await api.deleteNode(nodeId);
      if (briefFocusNodeId === nodeId) setBriefFocusNodeId(null);
      if (rejectTarget?.id === nodeId) setRejectTarget(null);
      await refreshDashboard();
    } catch (err) {
      showNotice(formatError(err, "删除节点失败"), "warn");
    }
  };

  const handleCreateNode = async (
    payload: CreateNodePayload,
    edgeLink?: { targetId: string; kind: EdgeKind },
  ) => {
    const created = await api.createNode(payload);
    if (edgeLink) {
      await api.createEdge(payload.topic_id, created.id, edgeLink.targetId, edgeLink.kind);
    }
    setJustClearedTopicId(null);
    await refreshDashboard();
  };

  const handleTriggerManualFold = async () => {
    try {
      await api.triggerManualFold();
      setManualFoldArmed(true);
      showNotice("已预约锯齿折叠 · 下一次代理请求将立即折回当前 Epoch");
    } catch (err) {
      showNotice(formatError(err, "触发手动折叠失败"), "warn");
    }
  };

  const handleQuickHandoff = async () => {
    if (handoffBusy) return;
    setHandoffBusy(true);
    try {
      // Notice is surfaced once via the `graft://handoff-result` listener (no duplicate toast)
      await api.handoffAntigravity({
        workspaceId: dashboard?.active_workspace_id ?? undefined,
        topicId: dashboard?.active_topic_id ?? undefined,
      });
    } catch (err) {
      showNotice(formatError(err, "Antigravity 无损换窗失败"), "warn");
    } finally {
      setHandoffBusy(false);
    }
  };

  const handleBackfillSession = useCallback(
    async (
      logPath?: string | null,
      options?: {
        clearedSummary?: string;
      },
    ) => {
      if (backfillingRef.current || clearingRef.current) return;
      const current = dashboardRef.current;

      if (!current?.active_workspace_id) {
        showNotice("请先在左上角绑定项目工作区，再执行会话提炼", "warn");
        setOpenMenu("workspace");
        return;
      }

      const cfg = current.settings.distiller;
      if (!cfg.enabled) {
        showNotice(
          "异步提炼尚未开启，请先在「异步提炼」中启用 Gemini CLI / Antigravity CLI 或配置模型 API",
          "warn",
        );
        openSettings("distiller");
        return;
      }

      if (!isCliDistillerProvider(cfg.provider) && !isDistillerConfigured(cfg, current.cli_distillers)) {
        showNotice(
          cfg.provider === "ollama"
            ? "Ollama 提炼配置不完整，请先填写 Base URL 与模型名称"
            : "提炼模型配置不完整，请先配置 API Key 或切换为免 Key 的本地 CLI",
          "warn",
        );
        openSettings("distiller");
        return;
      }

      const resolvedLogPath = logPath ?? primarySessionRef.current?.log_path ?? null;
      const targetTopicId = current.active_topic_id ?? null;
      const targetTopicTitle =
        current.topics.find((t) => t.id === targetTopicId)?.title ??
        current.graph?.topic.title ??
        null;

      const target: BackfillTarget = {
        workspaceId: current.active_workspace_id,
        topicId: targetTopicId,
        topicTitle: targetTopicTitle,
        logPath: resolvedLogPath,
      };

      backfillingRef.current = true;
      inFlightBackfillRef.current = target;
      setBackfillTarget(target);
      try {
        const res = await api.distillSessionNow({
          logPath: resolvedLogPath,
          workspaceId: target.workspaceId ?? undefined,
          topicId: target.topicId ?? undefined,
        });
        if (!isMountedRef.current) return;

        const latest = (await refreshDashboard()) ?? dashboardRef.current;
        if (!isMountedRef.current) return;

        const switchedAway =
          latest?.active_workspace_id !== res.workspace_id ||
          latest?.active_topic_id !== res.topic_id;
        const resolvedTopicName =
          latest?.topics.find((t) => t.id === res.topic_id)?.title ??
          target.topicTitle;

        if (!res.applied) {
          const skipText = res.message || "本次会话提炼已跳过";
          const clearedSummary = options?.clearedSummary;
          if (clearedSummary) {
            const prefix = switchedAway
              ? resolvedTopicName
                ? `议题「${resolvedTopicName}」：`
                : "目标议题："
              : "";
            showNotice(
              `${prefix}${clearedSummary}，但重新提炼已跳过：${skipText}`,
              "warn",
              !switchedAway
                ? {
                    label: "重试提炼",
                    scopedWorkspaceId: res.workspace_id,
                    scopedTopicId: res.topic_id,
                    onClick: () => void handleBackfillSession(undefined, { clearedSummary }),
                  }
                : undefined,
            );
          } else {
            showNotice(
              switchedAway && resolvedTopicName
                ? `议题「${resolvedTopicName}」：${skipText}`
                : skipText,
              "warn",
            );
          }
          return;
        }

        // Only arm the post-completion grace window when `applied === true` (after
        // `refreshDashboard()` settles) so legitimate background distills are never masked.
        recentBackfillRef.current = {
          logPath: res.log_path,
          topicId: res.topic_id,
          at: Date.now(),
        };

        const s = res.stats;
        if (s.nodes_created > 0) {
          setJustClearedTopicId(null);
        }
        const parts: string[] = [];
        if (s.nodes_created > 0) parts.push(`+${s.nodes_created} 节点`);
        if (s.nodes_updated > 0) parts.push(`更新 ${s.nodes_updated}`);
        if (s.nodes_accepted > 0) parts.push(`+${s.nodes_accepted} 采纳`);
        if (s.nodes_rejected > 0) parts.push(`+${s.nodes_rejected} 否决`);
        if (s.edges_created > 0 && parts.length === 0) parts.push(`+${s.edges_created} 边`);

        const targetLabel = switchedAway
          ? resolvedTopicName
            ? `议题「${resolvedTopicName}」`
            : "目标议题"
          : "当前会话";

        if (parts.length > 0) {
          const lockedNote =
            s.skipped_human_locked > 0 ? ` · 保护 ${s.skipped_human_locked} 锁定` : "";
          showNotice(
            switchedAway
              ? `已向${targetLabel}提炼 ${parts.join(" · ")}${lockedNote}`
              : `已从当前会话提炼 ${parts.join(" · ")}${lockedNote}`,
          );
        } else {
          showNotice(
            s.skipped_human_locked > 0
              ? `${targetLabel}无新增可提炼节点（已保护 ${s.skipped_human_locked} 个锁定节点）`
              : `${targetLabel}无新增可提炼节点`,
          );
        }
      } catch (err) {
        if (!isMountedRef.current) return;
        const errMsg = formatError(err, "提炼当前会话失败");
        const clearedSummary = options?.clearedSummary;
        const latest = dashboardRef.current;
        const switchedAwayOnErr =
          latest?.active_workspace_id !== target.workspaceId ||
          latest?.active_topic_id !== target.topicId;
        const retryAction: StatusNoticeAction | undefined =
          clearedSummary && !switchedAwayOnErr
            ? {
                label: "重试提炼",
                scopedWorkspaceId: target.workspaceId,
                scopedTopicId: target.topicId,
                onClick: () => void handleBackfillSession(undefined, { clearedSummary }),
              }
            : undefined;

        if (
          isCliDistillerProvider(cfg.provider) &&
          /not found|not executable|disabled|incomplete/i.test(errMsg)
        ) {
          showNotice(
            clearedSummary
              ? `${clearedSummary}，但本地 CLI 未就绪，重新提炼失败：${errMsg}`
              : `本地 CLI 未就绪，请检查路径或安装指引：${errMsg}`,
            "warn",
            retryAction,
          );
          openSettings("distiller");
        } else {
          showNotice(
            clearedSummary ? `${clearedSummary}，但重新提炼失败：${errMsg}` : errMsg,
            "warn",
            retryAction,
          );
        }
      } finally {
        backfillingRef.current = false;
        inFlightBackfillRef.current = null;
        if (isMountedRef.current) {
          setBackfillTarget(null);
        }
      }
    },
    [openSettings, refreshDashboard, showNotice],
  );

  const handleTranslateTopicNow = useCallback(async () => {
    if (translatingRef.current || clearingRef.current) return;
    const current = dashboardRef.current;
    const targetTopicId = current?.active_topic_id ?? null;
    if (!targetTopicId) {
      showNotice("当前暂无活跃议题可翻译", "warn");
      return;
    }

    const cfg = current?.settings.distiller;
    if (!cfg || !cfg.enabled) {
      showNotice(
        "异步提炼尚未开启，请先在「异步提炼」中启用本地 CLI 或配置模型 API 后再执行翻译",
        "warn",
      );
      openSettings("distiller");
      return;
    }

    if (
      !isCliDistillerProvider(cfg.provider) &&
      !isDistillerConfigured(cfg, current.cli_distillers)
    ) {
      showNotice(
        cfg.provider === "ollama"
          ? "Ollama 配置不完整，请先填写 Base URL 与模型名称后再执行翻译"
          : "提炼模型配置不完整，请先配置 API Key 或切换为免 Key 的本地 CLI",
        "warn",
      );
      openSettings("distiller");
      return;
    }

    const targetTopicTitle =
      current.topics.find((t) => t.id === targetTopicId)?.title ??
      current.graph?.topic.title ??
      null;

    translatingRef.current = true;
    setTranslatingTopicId(targetTopicId);
    try {
      const stats = await api.translateTopicNow({ topicId: targetTopicId });
      if (!isMountedRef.current) return;

      const latest = (await refreshDashboard()) ?? dashboardRef.current;
      if (!isMountedRef.current) return;

      const switchedAway = latest?.active_topic_id !== targetTopicId;
      const topicPrefix = switchedAway
        ? targetTopicTitle
          ? `议题「${targetTopicTitle}」`
          : "目标议题"
        : "";
      const langLabel = formatDisplayLanguageLabel(stats.target_lang);

      if (stats.translated > 0) {
        if (!switchedAway) {
          setShowOriginal(false);
        }
        const errSuffix =
          stats.skipped_errors > 0 ? `（${stats.skipped_errors} 个失败）` : "";
        showNotice(`${topicPrefix}已翻译 ${stats.translated} 个节点${errSuffix}`);
      } else if (stats.skipped_errors > 0) {
        showNotice(
          `${topicPrefix}翻译未完成（${stats.skipped_errors} 个节点失败，请稍后重试）`,
          "warn",
        );
      } else {
        if (!switchedAway) {
          setShowOriginal(false);
        }
        showNotice(`${topicPrefix}全部节点已是${langLabel}`);
      }
    } catch (err) {
      if (!isMountedRef.current) return;
      const errMsg = formatError(err, "翻译当前议题失败");
      if (
        isCliDistillerProvider(cfg.provider) &&
        /not found|not executable|disabled|incomplete/i.test(errMsg)
      ) {
        showNotice(`本地 CLI 未就绪，请检查路径或安装指引：${errMsg}`, "warn");
        openSettings("distiller");
      } else {
        showNotice(errMsg, "warn");
      }
    } finally {
      translatingRef.current = false;
      if (isMountedRef.current) {
        setTranslatingTopicId(null);
      }
    }
  }, [openSettings, refreshDashboard, showNotice]);

  const handleConfirmClearAutoNodes = useCallback(
    async (andRebackfill: boolean) => {
      if (clearingRef.current || backfillingRef.current) return;
      const current = dashboardRef.current;
      const targetWorkspaceId = current?.active_workspace_id ?? null;
      const targetTopicId = current?.active_topic_id ?? null;
      if (!targetTopicId) {
        setClearConfirmOpen(false);
        return;
      }

      const targetTopicTitle =
        current?.topics.find((t) => t.id === targetTopicId)?.title ??
        current?.graph?.topic.title ??
        null;
      const cfg = current?.settings.distiller ?? null;
      const sessionAtStart = primarySessionRef.current;

      if (andRebackfill) {
        if (!sessionAtStart) {
          showNotice("当前工作区暂无可重新提炼的活跃会话", "warn");
          return;
        }
        if (!cfg || !cfg.enabled) {
          showNotice(
            "异步提炼尚未开启，请先在「异步提炼」中启用提炼后端后再执行清空并重提炼",
            "warn",
          );
          openSettings("distiller");
          return;
        }
        if (
          !isCliDistillerProvider(cfg.provider) &&
          !isDistillerConfigured(cfg, current?.cli_distillers)
        ) {
          showNotice(
            cfg.provider === "ollama"
              ? "Ollama 提炼配置不完整，请先填写 Base URL 与模型名称"
              : "提炼模型配置不完整，请先配置 API Key 或切换为免 Key 的本地 CLI",
            "warn",
          );
          openSettings("distiller");
          return;
        }
      }

      clearingRef.current = true;
      setClearingAutoNodes(true);
      let clearedSummaryForBackfill: string | null = null;
      let backfillLogPath: string | null = null;
      try {
        // Pre-flight live CLI probe before destructive clear when CLI provider isn't detected yet
        if (
          andRebackfill &&
          cfg &&
          isCliDistillerProvider(cfg.provider) &&
          !isDistillerConfigured(cfg, current?.cli_distillers)
        ) {
          const freshCli = await api.detectCliDistillers();
          if (!isMountedRef.current) return;
          setDashboard((prev) => (prev ? { ...prev, cli_distillers: freshCli } : prev));
          if (!isDistillerConfigured(cfg, freshCli)) {
            showNotice(
              `未检测到本地 ${distillerShortLabel(cfg.provider)}，已取消清空；请先安装本地 CLI、配置路径或切换提炼后端`,
              "warn",
            );
            openSettings("distiller");
            return;
          }
          // Abort before clearing if the user switched workspace/topic while probing CLI
          if (
            dashboardRef.current?.active_workspace_id !== targetWorkspaceId ||
            dashboardRef.current?.active_topic_id !== targetTopicId
          ) {
            setClearConfirmOpen(false);
            return;
          }
        }

        const res = await api.clearTopicAutoNodes({ topicId: targetTopicId });
        if (!isMountedRef.current) return;

        setClearConfirmOpen(false);
        if (res.deleted_count > 0) {
          setJustClearedTopicId(res.topic_id);
        }

        const latest = (await refreshDashboard()) ?? dashboardRef.current;
        if (!isMountedRef.current) return;

        const switchedAway =
          latest?.active_workspace_id !== targetWorkspaceId ||
          latest?.active_topic_id !== res.topic_id;
        const resolvedTopicName =
          latest?.topics.find((t) => t.id === res.topic_id)?.title ?? targetTopicTitle;

        if (!switchedAway) {
          setBriefFocusNodeId(null);
          setRejectTarget(null);
        }

        const summary = `已清空 ${res.deleted_count} 个自动节点，保留 ${res.preserved_human_locked_count} 个人工节点`;
        const liveSession = primarySessionRef.current;

        if (switchedAway) {
          const prefix = resolvedTopicName ? `议题「${resolvedTopicName}」` : "目标议题";
          showNotice(`${prefix}${summary}`);
        } else if (andRebackfill && (liveSession?.log_path ?? sessionAtStart?.log_path)) {
          clearedSummaryForBackfill = summary;
          backfillLogPath = liveSession?.log_path ?? sessionAtStart?.log_path ?? null;
          showNotice(`${summary} · 正在重新提炼当前会话…`);
        } else {
          showNotice(
            summary,
            "neutral",
            liveSession
              ? {
                  label: "重新提炼当前会话",
                  scopedWorkspaceId: targetWorkspaceId,
                  scopedTopicId: res.topic_id,
                  onClick: () => void handleBackfillSession(),
                }
              : undefined,
          );
        }
      } catch (err) {
        if (!isMountedRef.current) return;
        showNotice(formatError(err, "清空自动节点失败"), "warn");
      } finally {
        clearingRef.current = false;
        if (isMountedRef.current) {
          setClearingAutoNodes(false);
        }
      }

      if (
        clearedSummaryForBackfill &&
        backfillLogPath &&
        isMountedRef.current &&
        dashboardRef.current?.active_workspace_id === targetWorkspaceId &&
        dashboardRef.current?.active_topic_id === targetTopicId
      ) {
        void handleBackfillSession(backfillLogPath, {
          clearedSummary: clearedSummaryForBackfill,
        });
      }
    },
    [handleBackfillSession, openSettings, refreshDashboard, showNotice],
  );

  const isBrowser = !isTauriRuntime();
  const bloatThreshold = dashboard?.settings.bloat_threshold ?? 0.45;
  const telemetry = dashboard?.proxy_telemetry;
  const sawtooth = dashboard?.sawtooth_config;

  const panelContent = (
    <div
      className={`graft-main-surface relative flex h-full w-full flex-col overflow-hidden text-[#111113] dark:text-[#F5F5F7] ${
        isBrowser
          ? "rounded-[16px] border border-black/[0.11] shadow-[0_12px_40px_rgba(0,0,0,0.10)] dark:border-white/[0.12] dark:shadow-[0_16px_48px_rgba(0,0,0,0.55)]"
          : "rounded-[16px]"
      }`}
    >
      {/* ==================================================================== */}
      {/* FRAMELESS MACOS DRAG HEADER (38px)                                   */}
      {/* ==================================================================== */}
      <header
        ref={menuContainerRef}
        data-tauri-drag-region="deep"
        className="relative z-50 flex h-[38px] shrink-0 items-center justify-between gap-1.5 border-b border-black/[0.08] px-2.5 select-none dark:border-white/[0.10]"
      >
        {/* Left: Workspace / Topic selectors + dedicated frameless drag handle spacer */}
        <div
          data-tauri-drag-region="deep"
          className="flex min-w-0 flex-1 items-center gap-1 self-stretch"
        >
          <GraftMark size={13} className="mr-0.5 shrink-0 opacity-85" />

          {/* Workspace Selector */}
          <button
            type="button"
            onClick={() => setOpenMenu((m) => (m === "workspace" ? null : "workspace"))}
            className={`flex h-6 shrink-0 items-center gap-1 rounded px-1.5 text-[11.5px] font-medium transition-colors hover:bg-black/[0.05] dark:hover:bg-white/[0.06] ${
              viewMode === "dag" ? "max-w-[132px]" : "max-w-[82px]"
            }`}
            title={activeWorkspace?.root_path ?? "选择工作区"}
          >
            <span className="truncate">{activeWorkspace?.name ?? "工作区"}</span>
            <ChevronDown className="h-3 w-3 shrink-0 opacity-50" strokeWidth={1.5} />
          </button>

          <span className="font-mono text-[11px] text-neutral-300 dark:text-neutral-600">/</span>

          {/* Topic Selector (shrink-to-content so unused header space remains draggable) */}
          <button
            type="button"
            onClick={() => setOpenMenu((m) => (m === "topic" ? null : "topic"))}
            className={`flex h-6 min-w-0 items-center gap-1 rounded px-1.5 text-left text-[11.5px] transition-colors hover:bg-black/[0.05] dark:hover:bg-white/[0.06] ${
              viewMode === "dag" ? "max-w-[300px]" : "max-w-[132px]"
            }`}
            title={activeTopic?.title ?? "选择议题"}
          >
            <span className="truncate font-medium text-[#111113] dark:text-[#F5F5F7]">
              {activeTopic?.title ?? "暂无议题"}
            </span>
            {activeTopic && (
              <span className="shrink-0 font-mono text-[10px] tabular-nums text-neutral-400 dark:text-neutral-500">
                r{activeTopic.revision}
              </span>
            )}
            <ChevronDown className="h-3 w-3 shrink-0 opacity-50" strokeWidth={1.5} />
          </button>

          {/* Dedicated frameless window drag region */}
          <div data-tauri-drag-region="deep" className="min-w-[14px] flex-1 self-stretch" />
        </div>

        {/* Right: Segmented View Toggle + Brief + Settings + Hide-to-Tray */}
        <div data-tauri-drag-region="false" className="flex shrink-0 items-center gap-1">
          <div className="flex items-center rounded-md border border-black/[0.09] p-[2px] dark:border-white/[0.11]">
            {(
              [
                { id: "tree", label: "树视图" },
                { id: "dag", label: "DAG 图" },
              ] as const
            ).map((opt) => {
              const active = viewMode === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => {
                    setOpenMenu(null);
                    void handleSwitchMode(opt.id);
                  }}
                  className={`relative rounded-[4px] px-2 py-[2px] text-[10.5px] transition-colors ${
                    active
                      ? "font-medium text-[#111113] dark:text-[#F5F5F7]"
                      : "text-neutral-500 hover:text-neutral-900 dark:text-neutral-400 dark:hover:text-neutral-100"
                  }`}
                >
                  {active && (
                    <motion.span
                      layoutId="view-mode-pill"
                      transition={SPRING_SNAPPY}
                      className="absolute inset-0 rounded-[4px] bg-black/[0.08] dark:bg-white/[0.12]"
                    />
                  )}
                  <span className="relative z-10">{opt.label}</span>
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={() => {
              setOpenMenu(null);
              setSettingsOpen(false);
              setBriefOpen((o) => !o);
            }}
            title="简报预览 (⌘B)"
            aria-label="简报预览"
            className={`flex h-6 w-6 items-center justify-center rounded transition-colors ${
              briefOpen
                ? "bg-black/[0.08] text-neutral-950 dark:bg-white/[0.12] dark:text-white"
                : "text-neutral-500 hover:bg-black/[0.05] hover:text-neutral-900 dark:text-neutral-400 dark:hover:bg-white/[0.06] dark:hover:text-neutral-100"
            }`}
          >
            <FileText className="h-3.5 w-3.5" strokeWidth={1.5} />
          </button>

          <button
            type="button"
            onClick={() => {
              setOpenMenu(null);
              setBriefOpen(false);
              if (settingsOpen) {
                setSettingsOpen(false);
              } else {
                setSettingsTab("integrations");
                setSettingsTabNonce((n) => n + 1);
                setSettingsOpen(true);
              }
            }}
            title="设置 (⌘,)"
            aria-label="打开设置"
            className={`flex h-6 w-6 items-center justify-center rounded transition-colors ${
              settingsOpen
                ? "bg-black/[0.08] text-neutral-950 dark:bg-white/[0.12] dark:text-white"
                : "text-neutral-500 hover:bg-black/[0.05] hover:text-neutral-900 dark:text-neutral-400 dark:hover:bg-white/[0.06] dark:hover:text-neutral-100"
            }`}
          >
            <SlidersHorizontal className="h-3.5 w-3.5" strokeWidth={1.5} />
          </button>

          <button
            type="button"
            onClick={() => {
              setOpenMenu(null);
              void api.hideMainWindow();
            }}
            title="隐藏至菜单栏托盘（后台服务保持运行）"
            aria-label="隐藏至托盘"
            className="flex h-6 w-6 items-center justify-center rounded text-neutral-400 transition-colors hover:bg-black/[0.06] hover:text-neutral-900 dark:text-neutral-500 dark:hover:bg-white/[0.08] dark:hover:text-neutral-100"
          >
            <X className="h-3.5 w-3.5" strokeWidth={1.5} />
          </button>
        </div>

        {/* Workspace Dropdown Popover */}
        <AnimatePresence>
          {openMenu === "workspace" && (
            <motion.div
              key="ws-menu"
              data-tauri-drag-region="false"
              initial={{ opacity: 0, y: -4 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.13 }}
              className="graft-elevated-surface absolute top-[40px] left-2.5 z-50 w-[290px] rounded-lg border border-black/[0.11] p-1.5 shadow-[0_8px_28px_rgba(0,0,0,0.12)] dark:border-white/[0.13] dark:shadow-[0_10px_32px_rgba(0,0,0,0.52)]"
            >
              <div className="px-2 py-1 font-mono text-[9.5px] uppercase tracking-wider text-neutral-400">
                工作区 (活跃优先)
              </div>
              <div className="graft-scroll flex max-h-[210px] flex-col gap-0.5 overflow-y-auto overscroll-contain">
                {sortedWorkspaces.map((ws) => {
                  const active = ws.id === dashboard?.active_workspace_id;
                  const stats = workspaceActivityMap.get(ws.id);
                  const runningCount = stats?.runningCount ?? 0;
                  const recentCount = stats?.recentCount ?? 0;
                  const subCount = stats?.liveSubagentCount ?? 0;
                  return (
                    <button
                      key={ws.id}
                      type="button"
                      onClick={() => void handleSelectWorkspace(ws.id)}
                      className={`flex flex-col rounded-md px-2 py-1.5 text-left transition-colors ${
                        active
                          ? "bg-black/[0.07] dark:bg-white/[0.09]"
                          : "hover:bg-black/[0.04] dark:hover:bg-white/[0.05]"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex min-w-0 items-center gap-1.5">
                          {runningCount > 0 && (
                            <span
                              className="graft-live-dot h-[5.5px] w-[5.5px] shrink-0 rounded-full bg-emerald-500 dark:bg-emerald-400"
                              aria-label="运行中"
                            />
                          )}
                          <span className="truncate text-[12px] font-medium">{ws.name}</span>
                        </div>
                        <div className="flex shrink-0 items-center gap-1 font-mono text-[9.5px] tabular-nums">
                          {runningCount > 0 ? (
                            <span className="rounded border border-emerald-700/25 bg-emerald-600/[0.08] px-1.5 py-[0.5px] font-medium text-emerald-800 dark:border-emerald-400/25 dark:bg-emerald-400/[0.11] dark:text-emerald-300">
                              {runningCount} 运行中
                            </span>
                          ) : recentCount > 0 ? (
                            <span className="rounded border border-black/[0.09] px-1.5 py-[0.5px] text-neutral-500 dark:border-white/[0.11] dark:text-neutral-400">
                              {recentCount} 近期
                            </span>
                          ) : null}
                          {subCount > 0 && (
                            <span className="rounded border border-black/[0.09] px-1 py-[0.5px] text-[9px] text-neutral-600 dark:border-white/[0.11] dark:text-neutral-300">
                              +{subCount} 子
                            </span>
                          )}
                        </div>
                      </div>
                      <span className="mt-0.5 truncate font-mono text-[10px] text-neutral-500 dark:text-neutral-400">
                        {ws.root_path}
                      </span>
                    </button>
                  );
                })}
              </div>

              <form
                onSubmit={(e) => void handleCreateWorkspace(e)}
                className="mt-1.5 flex items-center gap-1 border-t border-black/[0.08] pt-1.5 dark:border-white/[0.10]"
              >
                <input
                  type="text"
                  value={newWorkspacePath}
                  onChange={(e) => setNewWorkspacePath(e.target.value)}
                  placeholder="添加项目绝对路径 (/Users/…)"
                  className="h-7 min-w-0 flex-1 rounded border border-black/[0.10] bg-white/75 px-2 font-mono text-[10.5px] outline-none focus:border-neutral-900 dark:border-white/[0.12] dark:bg-black/30 dark:focus:border-neutral-200"
                />
                <button
                  type="submit"
                  disabled={menuBusy || !newWorkspacePath.trim()}
                  title="绑定工作区"
                  className="flex h-7 items-center gap-1 rounded bg-neutral-900 px-2 text-[11px] font-medium text-white disabled:opacity-40 dark:bg-neutral-100 dark:text-neutral-950"
                >
                  <FolderPlus className="h-3 w-3" strokeWidth={1.5} />
                  <span>绑定</span>
                </button>
              </form>
            </motion.div>
          )}

          {/* Topic Dropdown Popover */}
          {openMenu === "topic" && (
            <motion.div
              key="topic-menu"
              data-tauri-drag-region="false"
              initial={{ opacity: 0, y: -4 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.13 }}
              className="graft-elevated-surface absolute top-[40px] left-16 z-50 w-[290px] rounded-lg border border-black/[0.11] p-1.5 shadow-[0_8px_28px_rgba(0,0,0,0.12)] dark:border-white/[0.13] dark:shadow-[0_10px_32px_rgba(0,0,0,0.52)]"
            >
              <div className="px-2 py-1 font-mono text-[9.5px] uppercase tracking-wider text-neutral-400">
                议题图谱 (活跃优先)
              </div>
              <div className="graft-scroll flex max-h-[210px] flex-col gap-0.5 overflow-y-auto overscroll-contain">
                {sortedTopics.length === 0 ? (
                  <div className="px-2 py-3 text-center text-[11px] text-neutral-400">
                    当前工作区暂无活跃议题
                  </div>
                ) : (
                  sortedTopics.map((t) => {
                    const active = t.id === dashboard?.active_topic_id;
                    const stats = topicActivityMap.get(t.id);
                    const runningCount = stats?.runningCount ?? 0;
                    const recentCount = stats?.recentCount ?? 0;
                    const subCount = stats?.liveSubagentCount ?? 0;
                    const liveTools =
                      runningCount > 0 ? stats?.runningTools ?? [] : stats?.recentTools ?? [];
                    return (
                      <div
                        key={t.id}
                        className={`group flex items-center justify-between gap-1 rounded-md px-2 py-1.5 transition-colors ${
                          active
                            ? "bg-black/[0.07] dark:bg-white/[0.09]"
                            : "hover:bg-black/[0.04] dark:hover:bg-white/[0.05]"
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => void handleSelectTopic(t.id)}
                          className="min-w-0 flex-1 text-left"
                        >
                          <div className="flex items-center gap-1.5">
                            {runningCount > 0 && (
                              <span
                                className="graft-live-dot h-[5.5px] w-[5.5px] shrink-0 rounded-full bg-emerald-500 dark:bg-emerald-400"
                                aria-label="运行中"
                              />
                            )}
                            <span className="truncate text-[12px] font-medium">{t.title}</span>
                            <span className="shrink-0 font-mono text-[10px] tabular-nums text-neutral-400">
                              r{t.revision}
                            </span>
                          </div>
                          {(runningCount > 0 || recentCount > 0 || subCount > 0) && (
                            <div className="mt-1 flex flex-wrap items-center gap-1 font-mono text-[9px] tabular-nums">
                              {liveTools.map((tool) => (
                                <span
                                  key={`${t.id}::${tool}`}
                                  className={`rounded border px-1 py-[0.5px] font-medium leading-none ${
                                    runningCount > 0
                                      ? "border-emerald-700/25 bg-emerald-600/[0.08] text-emerald-800 dark:border-emerald-400/25 dark:bg-emerald-400/[0.11] dark:text-emerald-300"
                                      : "border-black/[0.09] text-neutral-500 dark:border-white/[0.11] dark:text-neutral-400"
                                  }`}
                                >
                                  {tool}
                                </span>
                              ))}
                              {subCount > 0 && (
                                <span className="rounded border border-emerald-700/20 bg-emerald-600/[0.06] px-1 py-[0.5px] font-medium leading-none text-emerald-700 dark:border-emerald-400/20 dark:bg-emerald-400/[0.10] dark:text-emerald-300">
                                  +{subCount} 子
                                </span>
                              )}
                              {runningCount === 0 && recentCount > 0 && (
                                <span className="text-neutral-400 dark:text-neutral-500">
                                  近期活跃
                                </span>
                              )}
                            </div>
                          )}
                        </button>
                        <button
                          type="button"
                          onClick={() => void handleArchiveTopic(t.id)}
                          title="归档此议题"
                          aria-label="归档议题"
                          className="flex h-5 w-5 shrink-0 items-center justify-center rounded text-neutral-400 opacity-0 transition-opacity hover:bg-black/[0.07] hover:text-neutral-900 group-hover:opacity-100 dark:hover:bg-white/[0.09] dark:hover:text-neutral-100"
                        >
                          <Archive className="h-3 w-3" strokeWidth={1.5} />
                        </button>
                      </div>
                    );
                  })
                )}
              </div>

              {activeTopic && unlockedAutoCount > 0 && (
                <div className="mt-1.5 border-t border-black/[0.08] pt-1.5 dark:border-white/[0.10]">
                  <button
                    type="button"
                    disabled={clearingAutoNodes || backfilling}
                    onClick={() => {
                      setOpenMenu(null);
                      setClearConfirmOpen(true);
                    }}
                    className="flex h-7 w-full items-center justify-between gap-2 rounded-md px-2 text-left text-[11px] text-neutral-600 transition-colors hover:bg-black/[0.04] hover:text-neutral-950 disabled:opacity-40 dark:text-neutral-300 dark:hover:bg-white/[0.05] dark:hover:text-neutral-100"
                  >
                    <span className="flex items-center gap-1.5">
                      <Trash2 className="h-3 w-3 opacity-70" strokeWidth={1.25} />
                      <span>清空自动节点</span>
                    </span>
                    <span className="font-mono text-[10px] tabular-nums text-neutral-400">
                      {unlockedAutoCount}
                    </span>
                  </button>
                </div>
              )}

              <form
                onSubmit={(e) => void handleCreateTopic(e)}
                className="mt-1.5 flex items-center gap-1 border-t border-black/[0.08] pt-1.5 dark:border-white/[0.10]"
              >
                <input
                  type="text"
                  value={newTopicTitle}
                  onChange={(e) => setNewTopicTitle(e.target.value)}
                  placeholder="新建议题标题…"
                  className="h-7 min-w-0 flex-1 rounded border border-black/[0.10] bg-white/75 px-2 text-[11px] outline-none focus:border-neutral-900 dark:border-white/[0.12] dark:bg-black/30 dark:focus:border-neutral-200"
                />
                <button
                  type="submit"
                  disabled={menuBusy || !newTopicTitle.trim() || !dashboard?.active_workspace_id}
                  className="flex h-7 items-center gap-1 rounded bg-neutral-900 px-2 text-[11px] font-medium text-white disabled:opacity-40 dark:bg-neutral-100 dark:text-neutral-950"
                >
                  <Plus className="h-3 w-3" strokeWidth={1.5} />
                  <span>新建</span>
                </button>
              </form>
            </motion.div>
          )}
        </AnimatePresence>
      </header>

      {/* ==================================================================== */}
      {/* AUTO-FOLLOW NOTICE WITH 1-CLICK 切回                                  */}
      {/* ==================================================================== */}
      <AnimatePresence initial={false}>
        {autoFollowNotice && (() => {
          const targetLabel =
            autoFollowNotice.workspaceName && autoFollowNotice.topicTitle
              ? `${autoFollowNotice.workspaceName} · ${autoFollowNotice.topicTitle}`
              : autoFollowNotice.workspaceName ?? autoFollowNotice.topicTitle;
          const noticeText = targetLabel
            ? `已自动切换至「${targetLabel}」`
            : "已自动切换至最新活跃会话";
          return (
            <motion.div
              key={autoFollowNotice.id}
              data-tauri-drag-region="false"
              initial={BLUR_SWAP_INITIAL}
              animate={BLUR_SWAP_ANIMATE}
              exit={BLUR_SWAP_EXIT}
              transition={BLUR_SWAP_TRANSITION}
              className="flex shrink-0 items-center justify-between gap-2 border-b border-black/[0.08] border-l-2 border-l-neutral-900/75 px-3 py-1.5 text-[11px] text-neutral-700 dark:border-white/[0.10] dark:border-l-neutral-100/75 dark:text-neutral-200"
            >
              <div className="flex min-w-0 flex-1 items-center gap-1.5">
                {autoFollowNotice.sourceTool && (
                  <span className="shrink-0 rounded border border-black/[0.10] px-1 py-[0.5px] font-mono text-[9px] font-medium leading-none text-neutral-600 dark:border-white/[0.12] dark:text-neutral-300">
                    {toolBadge(autoFollowNotice.sourceTool)}
                  </span>
                )}
                <span title={noticeText} className="truncate leading-snug">
                  {noticeText}
                </span>
              </div>

              <div className="flex shrink-0 items-center gap-1.5">
                {autoFollowNotice.previousWorkspaceId && (
                  <button
                    type="button"
                    data-tauri-drag-region="false"
                    disabled={revertingAutoFollow}
                    onClick={() => void handleRevertAutoFollow()}
                    className="inline-flex h-5 items-center gap-1 rounded border border-black/[0.14] px-1.5 text-[10px] font-medium text-neutral-900 transition-colors hover:bg-black/[0.06] active:scale-[0.97] disabled:opacity-45 dark:border-white/[0.16] dark:text-neutral-100 dark:hover:bg-white/[0.08]"
                  >
                    {revertingAutoFollow ? (
                      <Loader2 className="h-2.5 w-2.5 animate-spin" strokeWidth={1.25} />
                    ) : (
                      <RotateCcw className="h-2.5 w-2.5" strokeWidth={1.25} />
                    )}
                    <span>切回</span>
                  </button>
                )}
                <button
                  type="button"
                  data-tauri-drag-region="false"
                  onClick={() => dismissAutoFollowNotice()}
                  aria-label="关闭自动切换提示"
                  className="flex h-4 w-4 items-center justify-center rounded text-neutral-400 transition-colors hover:bg-black/[0.05] hover:text-neutral-900 dark:text-neutral-500 dark:hover:bg-white/[0.08] dark:hover:text-neutral-100"
                >
                  <X className="h-3 w-3" strokeWidth={1.25} />
                </button>
              </div>
            </motion.div>
          );
        })()}
      </AnimatePresence>

      {/* ==================================================================== */}
      {/* MULTI-ACTIVE-SESSION STRIP (Shared vs Split Topics + Rebind Popover) */}
      {/* ==================================================================== */}
      <ActiveSessionsStrip
        activeSessionViews={activeSessionViews}
        workspaces={dashboard?.workspaces ?? []}
        activeWorkspaceId={dashboard?.active_workspace_id ?? null}
        activeTopicId={dashboard?.active_topic_id ?? null}
        activeWorkspaceTopics={dashboard?.topics ?? []}
        bloatThreshold={bloatThreshold}
        compact={viewMode === "tree"}
        dismissSignal={rebindDismissSignal}
        reanchorKey={autoFollowNotice ? "shown" : "hidden"}
        onJumpToSession={handleJumpToSession}
        onRebindSession={handleRebindSession}
        onSplitSessionToNewTopic={handleSplitSessionToNewTopic}
        onPopoverOpenChange={setRebindPopoverOpen}
      />

      {/* ==================================================================== */}
      {/* COMPACT LIVE CONTEXT, AUTO-FOLLOW TOGGLE & SAWTOOTH STRIP            */}
      {/* ==================================================================== */}
      <section className="flex shrink-0 flex-col gap-1.5 border-b border-black/[0.08] px-3 py-2 dark:border-white/[0.10]">
        {/* Primary Session Token Gauge + Auto-Follow Toggle + Distiller + 1-Click Backfill */}
        <div className="flex items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-1.5">
            {!primarySession ? (
              <span className="truncate font-mono text-[10px] text-neutral-400 dark:text-neutral-500">
                等待监听本地会话…
              </span>
            ) : (() => {
              const parts = toCompactTokenParts(primarySession.input_tokens);
              const ratio = Math.min(1, Math.max(0, primarySession.usage_ratio));
              const bloated = isSessionBloated(primarySession, bloatThreshold);
              return (
                <div
                  className="flex min-w-0 items-center gap-1.5"
                  title={`${toolBadge(primarySession.tool)} · ${primarySession.input_tokens.toLocaleString()} / ${primarySession.context_limit.toLocaleString()} tok${primarySession.model ? ` · ${primarySession.model}` : ""}`}
                >
                  <span className="rounded border border-black/[0.09] px-1 py-[0.5px] font-mono text-[9.5px] font-medium text-neutral-600 dark:border-white/[0.11] dark:text-neutral-300">
                    {toolBadge(primarySession.tool)}
                  </span>
                  <span
                    className={`font-mono text-[11px] font-medium tabular-nums ${
                      bloated
                        ? "text-amber-700 dark:text-amber-400"
                        : "text-[#111113] dark:text-[#F5F5F7]"
                    }`}
                  >
                    <NumberFlow
                      value={parts.value}
                      suffix={parts.suffix}
                      format={{
                        minimumFractionDigits: parts.fractionDigits,
                        maximumFractionDigits: parts.fractionDigits,
                      }}
                    />
                  </span>
                  <div className="h-[2px] w-9 shrink-0 overflow-hidden rounded-full bg-black/[0.09] dark:bg-white/[0.11]">
                    <div
                      style={{ width: `${Math.max(4, Math.round(ratio * 100))}%` }}
                      className={`h-full transition-[width] duration-300 ${
                        bloated
                          ? "bg-amber-600 dark:bg-amber-400"
                          : "bg-neutral-900 dark:bg-neutral-100"
                      }`}
                    />
                  </div>
                </div>
              );
            })()}
          </div>

          <div data-tauri-drag-region="false" className="flex shrink-0 items-center gap-1">
            {/* Auto-Follow Mode Toggle (自动跟随 / 已固定) */}
            <button
              type="button"
              data-tauri-drag-region="false"
              disabled={!dashboard || togglingAutoFollow || settingsWriteBusy}
              aria-pressed={!autoFollowEnabled}
              onClick={() => void handleToggleAutoFollow()}
              title={
                autoFollowEnabled
                  ? "自动跟随已开启：收到新对话轮次时自动切换工作区与议题（点击切换为固定）"
                  : "已固定当前视图：后台会话不会自动切换工作区与议题（点击恢复自动跟随）"
              }
              className={`flex h-5 shrink-0 items-center gap-1 rounded border px-1.5 text-[10px] font-medium transition-all active:scale-[0.97] disabled:cursor-not-allowed disabled:opacity-45 ${
                autoFollowEnabled
                  ? "border-black/[0.09] text-neutral-600 hover:bg-black/[0.04] hover:text-neutral-950 dark:border-white/[0.11] dark:text-neutral-300 dark:hover:bg-white/[0.06] dark:hover:text-white"
                  : "border-black/[0.20] bg-black/[0.07] text-[#111113] hover:bg-black/[0.10] dark:border-white/[0.22] dark:bg-white/[0.11] dark:text-[#F5F5F7] dark:hover:bg-white/[0.15]"
              }`}
            >
              {autoFollowEnabled ? (
                <Radio className="h-2.5 w-2.5 shrink-0" strokeWidth={1.25} />
              ) : (
                <Pin className="h-2.5 w-2.5 shrink-0" strokeWidth={1.25} />
              )}
              <span>{autoFollowEnabled ? "自动跟随" : "已固定"}</span>
            </button>

            <button
              type="button"
              data-tauri-drag-region="false"
              onClick={() => openSettings("distiller")}
              title={
                distillerConfigured
                  ? `当前异步提炼后端: ${distillerStatusLabel}（点击配置）`
                  : distillerConfig?.enabled
                    ? `${distillerStatusLabel} 尚未就绪（点击配置 CLI 或密钥）`
                    : "异步提炼未开启（点击前往配置）"
              }
              className="flex h-5 items-center gap-1 rounded border border-black/[0.08] px-1.5 font-mono text-[9.5px] text-neutral-600 transition-colors hover:bg-black/[0.04] hover:text-neutral-950 dark:border-white/[0.10] dark:text-neutral-300 dark:hover:bg-white/[0.06] dark:hover:text-neutral-100"
            >
              <span
                className={`h-[5px] w-[5px] shrink-0 rounded-full ${
                  distillerConfigured
                    ? "bg-emerald-600 dark:bg-emerald-400"
                    : distillerConfig?.enabled
                      ? "bg-amber-600 dark:bg-amber-400"
                      : "border border-neutral-400 dark:border-neutral-500"
                }`}
              />
              <span>{distillerStatusLabel}</span>
            </button>

            <button
              type="button"
              data-tauri-drag-region="false"
              disabled={backfilling || clearingAutoNodes || !primarySession}
              onClick={() => void handleBackfillSession(primarySession?.log_path)}
              title={
                backfilling
                  ? backfillingCurrentTopic
                    ? "正在提炼当前会话…"
                    : backfillTarget?.topicTitle
                      ? `正在后台提炼议题「${backfillTarget.topicTitle}」…`
                      : "正在后台提炼其他议题…"
                  : primarySession
                    ? `从 ${toolBadge(primarySession.tool)} 活跃会话增量提炼推理节点`
                    : "当前工作区暂无可提炼的活跃会话"
              }
              className="flex h-5 shrink-0 items-center gap-1 rounded border border-black/[0.10] px-1.5 text-[10.5px] font-medium text-neutral-700 transition-all hover:bg-black/[0.05] hover:text-neutral-950 active:scale-[0.97] disabled:cursor-not-allowed disabled:opacity-40 dark:border-white/[0.12] dark:text-neutral-200 dark:hover:bg-white/[0.06] dark:hover:text-white"
            >
              {backfilling ? (
                <Loader2 className="h-3 w-3 animate-spin" strokeWidth={1.25} />
              ) : (
                <GitBranchPlus className="h-3 w-3" strokeWidth={1.25} />
              )}
              <span>
                {backfilling ? (backfillingCurrentTopic ? "提炼中…" : "后台提炼中…") : "提炼会话"}
              </span>
            </button>
          </div>
        </div>

        {/* Sawtooth Proxy Mini-Strip + Primary Handoff Action */}
        <div className="flex items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-2">
            <SawtoothSparkline
              points={telemetry?.recent_points ?? []}
              threshold={sawtooth?.fold_threshold_tokens ?? 45_000}
            />
            <span className="flex items-center gap-1 font-mono text-[10.5px] tabular-nums text-neutral-500 dark:text-neutral-400">
              <span
                className={`h-[5px] w-[5px] rounded-full ${
                  telemetry?.running
                    ? "bg-neutral-900 dark:bg-neutral-100"
                    : "bg-neutral-300 dark:bg-neutral-600"
                }`}
              />
              <span>{telemetry?.running ? `E${telemetry.current_epoch}` : "OFF"}</span>
              {telemetry && telemetry.total_tokens_saved > 0 && (
                <span className="hidden opacity-75 sm:inline">
                  · 省 {formatCompactTokens(telemetry.total_tokens_saved)}
                </span>
              )}
            </span>

            <button
              type="button"
              disabled={!telemetry?.running}
              onClick={() => void handleTriggerManualFold()}
              title="预约下一次代理请求立即执行锯齿折叠"
              className={`flex h-6 items-center gap-1 rounded border px-1.5 text-[10.5px] transition-all active:scale-[0.97] disabled:opacity-35 ${
                manualFoldArmed
                  ? "border-amber-600/40 text-amber-700 dark:border-amber-400/40 dark:text-amber-400"
                  : "border-black/[0.09] text-neutral-600 hover:bg-black/[0.04] hover:text-neutral-900 dark:border-white/[0.11] dark:text-neutral-300 dark:hover:bg-white/[0.05] dark:hover:text-neutral-100"
              }`}
            >
              <FoldVertical className="h-3 w-3" strokeWidth={1.5} />
              <span>{manualFoldArmed ? "已预约" : "手动折叠"}</span>
            </button>
          </div>

          <button
            type="button"
            disabled={handoffBusy || !activeTopic}
            onClick={() => void handleQuickHandoff()}
            className="flex h-6 shrink-0 items-center gap-1 rounded-md bg-neutral-900 px-2 text-[11px] font-medium text-white transition-all hover:bg-neutral-800 active:scale-[0.97] disabled:opacity-45 dark:bg-neutral-100 dark:text-neutral-950 dark:hover:bg-neutral-200"
          >
            <ArrowUpRight className="h-3 w-3" strokeWidth={1.6} />
            <span>{handoffBusy ? "蒸馏中…" : "无损新窗"}</span>
          </button>
        </div>
      </section>

      {/* ==================================================================== */}
      {/* COMPACT DISPLAY LANGUAGE & CLEANUP TOOLBAR (30px, fits 440px clean)  */}
      {/* ==================================================================== */}
      <div className="flex h-[30px] shrink-0 items-center justify-between gap-2 border-b border-black/[0.08] px-3 dark:border-white/[0.10]">
        <div className="flex min-w-0 items-center gap-2">
          <span className="truncate font-mono text-[10px] tabular-nums text-neutral-500 dark:text-neutral-400">
            {topicNodes.length} 节点 ·{" "}
            {showOriginal ? "原语言" : formatDisplayLanguageLabel(resolvedDisplayLanguage)}
          </span>

          {activeTopic && unlockedAutoCount > 0 && (
            <button
              type="button"
              disabled={clearingAutoNodes || backfilling}
              onClick={() => setClearConfirmOpen((o) => !o)}
              title="清空本议题未锁定的自动提炼节点（保留人工锁定与全局红线）"
              className={`flex h-5 shrink-0 items-center gap-1 rounded border px-1.5 text-[10px] transition-colors disabled:opacity-40 ${
                clearConfirmOpen
                  ? "border-amber-600/40 text-amber-800 dark:border-amber-400/40 dark:text-amber-300"
                  : "border-black/[0.08] text-neutral-500 hover:bg-black/[0.04] hover:text-neutral-900 dark:border-white/[0.10] dark:text-neutral-400 dark:hover:bg-white/[0.05] dark:hover:text-neutral-100"
              }`}
            >
              <Trash2 className="h-2.5 w-2.5" strokeWidth={1.25} />
              <span>清空自动</span>
              <span className="font-mono text-[9.5px] tabular-nums opacity-75">
                {unlockedAutoCount}
              </span>
            </button>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1.5">
          {/* Instant `译 | 原` Micro-Toggle (zero IPC) */}
          <div
            role="group"
            aria-label="切换译文或原文显示"
            className="flex items-center rounded border border-black/[0.09] p-[1.5px] dark:border-white/[0.11]"
          >
            {(
              [
                { orig: false, label: "译", title: `显示译文 (${formatDisplayLanguageLabel(resolvedDisplayLanguage)})` },
                { orig: true, label: "原", title: "显示节点原文" },
              ] as const
            ).map((opt) => {
              const active = showOriginal === opt.orig;
              return (
                <button
                  key={opt.label}
                  type="button"
                  onClick={() => setShowOriginal(opt.orig)}
                  title={opt.title}
                  className={`relative rounded-[3px] px-1.5 py-[1px] font-mono text-[10px] leading-none transition-colors ${
                    active
                      ? "font-medium text-[#111113] dark:text-[#F5F5F7]"
                      : "text-neutral-400 hover:text-neutral-800 dark:text-neutral-500 dark:hover:text-neutral-200"
                  }`}
                >
                  {active && (
                    <motion.span
                      layoutId="display-lang-toggle"
                      transition={SPRING_SNAPPY}
                      className="absolute inset-0 rounded-[3px] bg-black/[0.08] dark:bg-white/[0.12]"
                    />
                  )}
                  <span className="relative z-10">{opt.label}</span>
                </button>
              );
            })}
          </div>

          {/* 1-Click `翻译` Action */}
          <button
            type="button"
            disabled={
              translating ||
              clearingAutoNodes ||
              !activeTopic ||
              (topicNodes.length === 0 && globalRedlines.length === 0)
            }
            onClick={() => void handleTranslateTopicNow()}
            title={`将当前议题节点翻译为${formatDisplayLanguageLabel(resolvedDisplayLanguage)}（仅翻译展示层）`}
            className="flex h-5 shrink-0 items-center gap-1 rounded border border-black/[0.10] px-1.5 text-[10.5px] font-medium text-neutral-700 transition-all hover:bg-black/[0.05] hover:text-neutral-950 active:scale-[0.97] disabled:cursor-not-allowed disabled:opacity-40 dark:border-white/[0.12] dark:text-neutral-200 dark:hover:bg-white/[0.06] dark:hover:text-white"
          >
            {translating ? (
              <Loader2 className="h-3 w-3 animate-spin" strokeWidth={1.25} />
            ) : (
              <Languages className="h-3 w-3" strokeWidth={1.25} />
            )}
            <span>{translating ? "翻译中…" : "翻译"}</span>
          </button>
        </div>
      </div>

      {/* Inline 2-Step Confirmation Strip for Safe Auto-Node Cleanup */}
      <AnimatePresence initial={false}>
        {clearConfirmOpen && unlockedAutoCount > 0 && (
          <motion.div
            key="clear-auto-confirm"
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: "auto" }}
            exit={{ opacity: 0, height: 0 }}
            transition={{ duration: 0.16, ease: [0.23, 1, 0.32, 1] }}
            className="shrink-0 overflow-hidden border-b border-black/[0.08] dark:border-white/[0.10]"
          >
            <div className="flex flex-col gap-1.5 border-l-2 border-amber-600/80 px-3 py-2 dark:border-amber-400/75">
              <p className="text-[11px] leading-snug text-neutral-700 dark:text-neutral-200">
                确认清空{" "}
                <span className="font-mono font-medium tabular-nums">{unlockedAutoCount}</span>{" "}
                个自动节点？（保留人工锁定与全局红线）
              </p>
              <div className="flex items-center justify-end gap-1.5">
                <button
                  type="button"
                  disabled={clearingAutoNodes}
                  onClick={() => setClearConfirmOpen(false)}
                  className="h-6 rounded px-2 text-[10.5px] text-neutral-500 transition-colors hover:bg-black/[0.05] hover:text-neutral-900 disabled:opacity-40 dark:text-neutral-400 dark:hover:bg-white/[0.06] dark:hover:text-neutral-100"
                >
                  取消
                </button>
                <button
                  type="button"
                  disabled={clearingAutoNodes || backfilling}
                  onClick={() => void handleConfirmClearAutoNodes(false)}
                  className="flex h-6 items-center gap-1 rounded border border-black/[0.12] px-2 text-[10.5px] font-medium text-neutral-800 transition-colors hover:bg-black/[0.05] active:scale-[0.97] disabled:opacity-45 dark:border-white/[0.14] dark:text-neutral-200 dark:hover:bg-white/[0.06]"
                >
                  {clearingAutoNodes && (
                    <Loader2 className="h-2.5 w-2.5 animate-spin" strokeWidth={1.25} />
                  )}
                  <span>确认清空</span>
                </button>
                {primarySession && (
                  <button
                    type="button"
                    disabled={clearingAutoNodes || backfilling}
                    onClick={() => void handleConfirmClearAutoNodes(true)}
                    className="flex h-6 items-center gap-1 rounded bg-neutral-900 px-2 text-[10.5px] font-medium text-white transition-all hover:bg-neutral-800 active:scale-[0.97] disabled:opacity-45 dark:bg-neutral-100 dark:text-neutral-950 dark:hover:bg-neutral-200"
                  >
                    <RotateCcw className="h-2.5 w-2.5" strokeWidth={1.25} />
                    <span>清空并重提炼</span>
                  </button>
                )}
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Ephemeral Hairline Notice Strip */}
      <AnimatePresence>
        {notice && (
          <motion.div
            key={notice.id}
            initial={BLUR_SWAP_INITIAL}
            animate={BLUR_SWAP_ANIMATE}
            exit={BLUR_SWAP_EXIT}
            transition={BLUR_SWAP_TRANSITION}
            className={`flex shrink-0 items-center justify-between gap-2 border-b px-3 py-1.5 text-[11px] ${
              notice.tone === "warn"
                ? "border-amber-600/20 text-amber-800 dark:border-amber-400/25 dark:text-amber-300"
                : "border-black/[0.07] text-neutral-600 dark:border-white/[0.08] dark:text-neutral-300"
            }`}
          >
            <span
              title={notice.text}
              className="min-w-0 flex-1 break-words leading-snug line-clamp-2"
            >
              {notice.text}
            </span>
            <div className="flex shrink-0 items-center gap-1.5">
              {notice.action &&
                (!notice.action.scopedWorkspaceId ||
                  notice.action.scopedWorkspaceId === (dashboard?.active_workspace_id ?? null)) &&
                (!notice.action.scopedTopicId ||
                  notice.action.scopedTopicId === (dashboard?.active_topic_id ?? null)) && (
                  <button
                    type="button"
                    disabled={backfilling || clearingAutoNodes}
                    onClick={() => {
                      const cb = notice.action?.onClick;
                      setNotice(null);
                      cb?.();
                    }}
                    className="inline-flex h-5 items-center gap-1 rounded border border-black/[0.12] px-1.5 text-[10px] font-medium text-neutral-800 transition-colors hover:bg-black/[0.05] disabled:cursor-not-allowed disabled:opacity-40 dark:border-white/[0.14] dark:text-neutral-200 dark:hover:bg-white/[0.06]"
                  >
                    <RotateCcw className="h-2.5 w-2.5" strokeWidth={1.25} />
                    <span>{notice.action.label}</span>
                  </button>
                )}
              <button
                type="button"
                onClick={() => setNotice(null)}
                aria-label="关闭提示"
                className="opacity-60 hover:opacity-100"
              >
                <X className="h-3 w-3" strokeWidth={1.5} />
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* ==================================================================== */}
      {/* DUAL-VIEW REASONING WORKSPACE (Tree 440px <-> DAG 760px)             */}
      {/* ==================================================================== */}
      <main className="relative z-10 min-h-0 flex-1 overflow-hidden">
        {loading && !dashboard ? (
          <div className="flex h-full items-center justify-center font-mono text-[11px] text-neutral-400">
            加载推理图谱…
          </div>
        ) : viewMode === "tree" ? (
          <ReasoningTreeView
            workspaceId={dashboard?.active_workspace_id ?? null}
            topicId={dashboard?.active_topic_id ?? null}
            topicTitle={activeTopic?.title ?? null}
            nodes={topicNodes}
            globalRedlines={globalRedlines}
            edges={topicEdges}
            translations={translations}
            showOriginal={showOriginal}
            activeSession={primarySession}
            activeTopicSessions={activeTopicSessions}
            backfilling={backfilling}
            backfillBusyLabel={
              backfilling
                ? backfillingCurrentTopic
                  ? "正在提炼当前会话…"
                  : backfillTarget?.topicTitle
                    ? `后台提炼「${backfillTarget.topicTitle}」中…`
                    : "后台提炼其他议题中…"
                : undefined
            }
            justClearedAutoNodes={
              justClearedTopicId !== null &&
              justClearedTopicId === (dashboard?.active_topic_id ?? null)
            }
            distillerConfigured={distillerConfigured}
            distillerStatusLabel={distillerStatusLabel}
            onAccept={handleAcceptNode}
            onRequestReject={(node) => setRejectTarget(node)}
            onFocusBrief={(nodeId) => {
              setBriefFocusNodeId(nodeId);
              setSettingsOpen(false);
              setBriefOpen(true);
            }}
            onDelete={handleDeleteNode}
            onCreateNode={handleCreateNode}
            onBackfillSession={() => handleBackfillSession(primarySession?.log_path)}
            onOpenSettings={openSettings}
          />
        ) : (
          <Suspense
            fallback={
              <div className="flex h-full items-center justify-center font-mono text-[11px] text-neutral-400">
                布局因果图谱…
              </div>
            }
          >
            <ReasoningDagView
              nodes={topicNodes}
              edges={topicEdges}
              translations={translations}
              showOriginal={showOriginal}
              escapeDisabled={Boolean(
                rejectTarget ||
                  briefOpen ||
                  settingsOpen ||
                  openMenu ||
                  clearConfirmOpen ||
                  rebindPopoverOpen,
              )}
              onAccept={handleAcceptNode}
              onRequestReject={(node) => setRejectTarget(node)}
              onFocusBrief={(nodeId) => {
                setBriefFocusNodeId(nodeId);
                setSettingsOpen(false);
                setBriefOpen(true);
              }}
            />
          </Suspense>
        )}

        {/* Family Tray Bottom Sheet for Partial Reject */}
        <RejectTray
          node={rejectTarget}
          downstreamCount={rejectDownstreamCount}
          translations={translations}
          showOriginal={showOriginal}
          onClose={() => setRejectTarget(null)}
          onConfirm={handleConfirmReject}
        />

        {/* Deterministic Brief Preview Drawer */}
        <BriefDrawer
          open={briefOpen}
          workspaceId={dashboard?.active_workspace_id ?? null}
          topicId={dashboard?.active_topic_id ?? null}
          focusNode={focusNode}
          translations={translations}
          showOriginal={showOriginal}
          defaultBudget={dashboard?.settings.default_brief_token_budget ?? 1_800}
          revision={activeTopic?.revision ?? 0}
          onClearFocus={() => setBriefFocusNodeId(null)}
          onClose={() => setBriefOpen(false)}
        />

        {/* Settings Sheet */}
        {dashboard && (
          <SettingsSheet
            open={settingsOpen}
            initialTab={settingsTab}
            tabRequestNonce={settingsTabNonce}
            settings={dashboard.settings}
            sawtoothConfig={dashboard.sawtooth_config}
            proxyTelemetry={dashboard.proxy_telemetry}
            accessibilityGranted={dashboard.accessibility_granted}
            cliDistillers={dashboard.cli_distillers ?? []}
            resolvedDisplayLanguage={resolvedDisplayLanguage}
            settingsWriteBusy={settingsWriteBusy}
            saveSettings={saveSettingsSerialized}
            onClose={() => setSettingsOpen(false)}
            onSettingsUpdated={(nextSettings) => {
              const prevLang = dashboardRef.current?.settings.display_language ?? null;
              setDashboard((prev) => (prev ? { ...prev, settings: nextSettings } : prev));
              if (prevLang !== (nextSettings.display_language ?? null)) {
                void refreshDashboard();
              }
            }}
            onSawtoothUpdated={(nextSawtooth: SawtoothConfig) => {
              setDashboard((prev) => (prev ? { ...prev, sawtooth_config: nextSawtooth } : prev));
            }}
            onProxyStatusChanged={(running, bindAddr) => {
              setDashboard((prev) =>
                prev
                  ? {
                      ...prev,
                      proxy_telemetry: {
                        ...prev.proxy_telemetry,
                        running,
                        bind_addr: bindAddr,
                      },
                    }
                  : prev,
              );
            }}
            onAccessibilityChanged={(granted) => {
              setDashboard((prev) =>
                prev ? { ...prev, accessibility_granted: granted } : prev,
              );
            }}
            onCliDistillersUpdated={(nextCli) => {
              setDashboard((prev) => (prev ? { ...prev, cli_distillers: nextCli } : prev));
            }}
          />
        )}
      </main>
    </div>
  );

  return (
    <MotionConfig reducedMotion="user">
      {isBrowser ? (
        <div className="flex h-full w-full items-center justify-center bg-[#ECECEE] p-4 dark:bg-[#0B0B0D]">
          <motion.div
            initial={false}
            animate={{ width: viewMode === "dag" ? 760 : 440 }}
            transition={SPRING_SNAPPY}
            style={{
              height: "min(780px, calc(100vh - 32px))",
            }}
            className="max-w-full"
          >
            {panelContent}
          </motion.div>
        </div>
      ) : (
        panelContent
      )}
    </MotionConfig>
  );
}
