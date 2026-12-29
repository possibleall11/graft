import NumberFlow from "@number-flow/react";
import {
  Archive,
  ArrowUpRight,
  ChevronDown,
  FileText,
  FoldVertical,
  FolderPlus,
  Plus,
  SlidersHorizontal,
  X,
} from "lucide-react";
import { AnimatePresence, MotionConfig, motion } from "motion/react";
import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, isTauriRuntime } from "./api";
import { BriefDrawer } from "./components/BriefDrawer";
import { GraftMark } from "./components/GraftMark";
import { ReasoningTreeView } from "./components/ReasoningTreeView";
import { RejectTray } from "./components/RejectTray";
import { SawtoothSparkline } from "./components/SawtoothSparkline";
import { SettingsSheet } from "./components/SettingsSheet";

const ReasoningDagView = lazy(() =>
  import("./components/ReasoningDagView").then((m) => ({ default: m.ReasoningDagView })),
);
import {
  formatCompactTokens,
  isSessionBloated,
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
  type AppSettings,
  type CreateNodePayload,
  type DashboardState,
  type DistillCompletedEvent,
  type DistillErrorEvent,
  type EdgeKind,
  type HandoffResult,
  type MainPanelMode,
  type Node,
  type ProxyEvent,
  type RejectionOutcome,
  type SawtoothConfig,
  type SessionSnapshot,
  type SessionView,
} from "./types";

interface StatusNotice {
  id: number;
  tone: "neutral" | "warn";
  text: string;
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

  // Live transient UI states
  const [manualFoldArmed, setManualFoldArmed] = useState(false);
  const [handoffBusy, setHandoffBusy] = useState(false);
  const [notice, setNotice] = useState<StatusNotice | null>(null);
  const noticeTimerRef = useRef<number | null>(null);
  const refreshSeqRef = useRef<number>(0);
  const dashboardRef = useRef<DashboardState | null>(null);
  const menuContainerRef = useRef<HTMLDivElement | null>(null);

  dashboardRef.current = dashboard;

  const showNotice = useCallback((text: string, tone: "neutral" | "warn" = "neutral") => {
    if (noticeTimerRef.current !== null) {
      window.clearTimeout(noticeTimerRef.current);
    }
    setNotice({ id: Date.now(), tone, text });
    noticeTimerRef.current = window.setTimeout(() => {
      setNotice(null);
      noticeTimerRef.current = null;
    }, 4_200);
  }, []);

  const refreshDashboard = useCallback(async () => {
    const seq = ++refreshSeqRef.current;
    try {
      const next = await api.getDashboardState();
      if (refreshSeqRef.current !== seq) return;
      setDashboard(next);
    } catch (err) {
      if (refreshSeqRef.current !== seq) return;
      showNotice(`读取状态失败: ${formatError(err, "未知错误")}`, "warn");
    } finally {
      if (refreshSeqRef.current === seq) {
        setLoading(false);
      }
    }
  }, [showNotice]);

  // Initial load + live Tauri event subscriptions
  useEffect(() => {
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
          const needsHydration =
            !current ||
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
            return { ...prev, sessions: nextSessions };
          });

          if (needsHydration) {
            void refreshDashboard();
          }
        });

        await register(GRAFT_EVENTS.GRAPH_UPDATED, () => {
          void refreshDashboard();
        });

        await register(GRAFT_EVENTS.DISTILL_COMPLETED, (ev: DistillCompletedEvent) => {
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
          setDashboard((prev) => (prev ? { ...prev, settings } : prev));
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
      refreshSeqRef.current += 1;
      if (noticeTimerRef.current !== null) window.clearTimeout(noticeTimerRef.current);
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

  // Switch between Tree (440px) and DAG (760px) window modes
  const handleSwitchMode = useCallback(async (nextMode: MainPanelMode) => {
    setViewMode(nextMode);
    try {
      await api.setMainPanelMode(nextMode);
    } catch {
      // ignore resize error in non-Tauri preview
    }
  }, []);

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
        setSettingsOpen((o) => !o);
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

  const visibleSessions = useMemo(() => {
    const all = dashboard?.sessions ?? [];
    const scoped = dashboard?.active_workspace_id
      ? all.filter((s) => s.workspace_id === dashboard.active_workspace_id)
      : all;
    const pool = scoped.length > 0 ? scoped : all;
    const active = pool.filter((s) => s.is_active);
    return (active.length > 0 ? active : pool).slice(0, 3);
  }, [dashboard?.active_workspace_id, dashboard?.sessions]);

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

  // Workspace & Topic CRUD handlers
  const handleSelectWorkspace = async (workspaceId: string) => {
    setOpenMenu(null);
    if (workspaceId === dashboard?.active_workspace_id) return;
    try {
      await api.setActiveWorkspace(workspaceId);
      setBriefFocusNodeId(null);
      setRejectTarget(null);
      await refreshDashboard();
    } catch (err) {
      showNotice(formatError(err, "切换工作区失败"), "warn");
    }
  };

  const handleCreateWorkspace = async (e: React.FormEvent) => {
    e.preventDefault();
    const path = newWorkspacePath.trim();
    if (!path || menuBusy) return;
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
    if (!dashboard?.active_workspace_id || topicId === dashboard.active_topic_id) return;
    try {
      await api.setActiveTopic(dashboard.active_workspace_id, topicId);
      setBriefFocusNodeId(null);
      setRejectTarget(null);
      await refreshDashboard();
    } catch (err) {
      showNotice(formatError(err, "切换议题失败"), "warn");
    }
  };

  const handleCreateTopic = async (e: React.FormEvent) => {
    e.preventDefault();
    const title = newTopicTitle.trim();
    if (!title || !dashboard?.active_workspace_id || menuBusy) return;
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

  const handleArchiveTopic = async (topicId: string) => {
    if (menuBusy) return;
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
              setSettingsOpen((o) => !o);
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
                工作区 (Workspaces)
              </div>
              <div className="graft-scroll flex max-h-[180px] flex-col gap-0.5 overflow-y-auto">
                {(dashboard?.workspaces ?? []).map((ws) => {
                  const active = ws.id === dashboard?.active_workspace_id;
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
                      <span className="truncate text-[12px] font-medium">{ws.name}</span>
                      <span className="truncate font-mono text-[10px] text-neutral-500 dark:text-neutral-400">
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
                议题图谱 (Topics)
              </div>
              <div className="graft-scroll flex max-h-[180px] flex-col gap-0.5 overflow-y-auto">
                {(dashboard?.topics ?? []).length === 0 ? (
                  <div className="px-2 py-3 text-center text-[11px] text-neutral-400">
                    当前工作区暂无活跃议题
                  </div>
                ) : (
                  (dashboard?.topics ?? []).map((t) => {
                    const active = t.id === dashboard?.active_topic_id;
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
                            <span className="truncate text-[12px] font-medium">{t.title}</span>
                            <span className="shrink-0 font-mono text-[10px] tabular-nums text-neutral-400">
                              r{t.revision}
                            </span>
                          </div>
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
      {/* COMPACT LIVE CONTEXT & SAWTOOTH STRIP                                */}
      {/* ==================================================================== */}
      <section className="flex shrink-0 flex-col gap-1.5 border-b border-black/[0.08] px-3 py-2 dark:border-white/[0.10]">
        {/* Active Sessions Row */}
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          {visibleSessions.length === 0 ? (
            <span className="font-mono text-[10.5px] text-neutral-400 dark:text-neutral-500">
              等待监听本地会话日志 (Antigravity / Codex / Claude Code)…
            </span>
          ) : (
            visibleSessions.map((sess) => {
              const parts = toCompactTokenParts(sess.input_tokens);
              const ratio = Math.min(1, Math.max(0, sess.usage_ratio));
              const bloated = isSessionBloated(sess, bloatThreshold);
              return (
                <div
                  key={sess.id}
                  className="flex items-center gap-1.5"
                  title={`${toolBadge(sess.tool)} · ${sess.input_tokens.toLocaleString()} / ${sess.context_limit.toLocaleString()} tok${sess.model ? ` · ${sess.model}` : ""}`}
                >
                  <span className="rounded border border-black/[0.09] px-1 py-[0.5px] font-mono text-[9.5px] font-medium text-neutral-600 dark:border-white/[0.11] dark:text-neutral-300">
                    {toolBadge(sess.tool)}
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
                  <div className="h-[2px] w-11 overflow-hidden rounded-full bg-black/[0.09] dark:bg-white/[0.11]">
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
            })
          )}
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
            <span className="truncate">{notice.text}</span>
            <button
              type="button"
              onClick={() => setNotice(null)}
              aria-label="关闭提示"
              className="shrink-0 opacity-60 hover:opacity-100"
            >
              <X className="h-3 w-3" strokeWidth={1.5} />
            </button>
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
            nodes={topicNodes}
            globalRedlines={globalRedlines}
            edges={topicEdges}
            onAccept={handleAcceptNode}
            onRequestReject={(node) => setRejectTarget(node)}
            onFocusBrief={(nodeId) => {
              setBriefFocusNodeId(nodeId);
              setSettingsOpen(false);
              setBriefOpen(true);
            }}
            onDelete={handleDeleteNode}
            onCreateNode={handleCreateNode}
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
              escapeDisabled={Boolean(rejectTarget || briefOpen || settingsOpen || openMenu)}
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
          onClose={() => setRejectTarget(null)}
          onConfirm={handleConfirmReject}
        />

        {/* Deterministic Brief Preview Drawer */}
        <BriefDrawer
          open={briefOpen}
          workspaceId={dashboard?.active_workspace_id ?? null}
          topicId={dashboard?.active_topic_id ?? null}
          focusNode={focusNode}
          defaultBudget={dashboard?.settings.default_brief_token_budget ?? 1_800}
          revision={activeTopic?.revision ?? 0}
          onClearFocus={() => setBriefFocusNodeId(null)}
          onClose={() => setBriefOpen(false)}
        />

        {/* Settings Sheet */}
        {dashboard && (
          <SettingsSheet
            open={settingsOpen}
            settings={dashboard.settings}
            sawtoothConfig={dashboard.sawtooth_config}
            proxyTelemetry={dashboard.proxy_telemetry}
            accessibilityGranted={dashboard.accessibility_granted}
            onClose={() => setSettingsOpen(false)}
            onSettingsUpdated={(nextSettings) => {
              setDashboard((prev) => (prev ? { ...prev, settings: nextSettings } : prev));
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
