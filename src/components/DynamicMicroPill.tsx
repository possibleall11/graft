import NumberFlow from "@number-flow/react";
import {
  ArrowUpRight,
  ChevronRight,
  FoldVertical,
  GitBranch,
  Layers,
  Link2,
  Pin,
  Radio,
  SendHorizontal,
  X,
} from "lucide-react";
import { AnimatePresence, MotionConfig, motion } from "motion/react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, isTauriRuntime } from "../api";
import {
  isSessionBloated,
  selectPrimarySession,
  toCompactTokenParts,
  toolBadge,
} from "../lib/format";
import {
  BLUR_SWAP_ANIMATE,
  BLUR_SWAP_EXIT,
  BLUR_SWAP_INITIAL,
  BLUR_SWAP_TRANSITION,
  SPRING_PILL,
} from "../lib/motion";
import { formatError } from "../lib/utils";
import {
  GRAFT_EVENTS,
  type ActiveSessionView,
  type DashboardState,
  type GraphUpdatedEvent,
  type HandoffResult,
  type ProxyEvent,
  type SessionSnapshot,
} from "../types";
import { GraftingGlyph, GraftMark } from "./GraftMark";

type PillState = "idle" | "expanded" | "grafting";
type GraftingPhase = "pruning" | "press" | "confirmed";

interface GraftingSession {
  phase: GraftingPhase;
  displayTokens: number;
  forceKUnit: boolean;
  savedPercent: number;
  confirmationText: string;
  isError?: boolean;
}

// Window dimensions give crisp outer margin for 1px hairline border + subtle neutral elevation shadow
// without clipping (`96×42` matches `tauri.conf.json` initial geometry).
const IDLE_WIN = { width: 96, height: 42 };
const EXPANDED_WIN = { width: 276, height: 192 };
const EXPANDED_MULTI_WIN = { width: 276, height: 216 };
const GRAFTING_WIN = { width: 236, height: 46 };

function resolveConfirmationLabel(result: HandoffResult): string {
  if (result.mode === "automated" || result.mode === "automated_sent") {
    return "已填入新窗口";
  }
  if (result.mode === "clipboard_fallback") {
    return "已复制简报 · ⌘N ⌘V";
  }
  return result.target === "codex" ? "已复制 · 交接 Codex" : "已复制简报";
}

export function DynamicMicroPill() {
  const [dashboard, setDashboard] = useState<DashboardState | null>(null);
  const [pillState, setPillState] = useState<PillState>("idle");
  const [selectedAction, setSelectedAction] = useState<number>(0);
  const [topicPickerOpen, setTopicPickerOpen] = useState(false);
  const [thirdActionMode, setThirdActionMode] = useState<"codex" | "fold">("codex");
  const [grafting, setGrafting] = useState<GraftingSession | null>(null);
  const [manualFoldArmed, setManualFoldArmed] = useState(false);

  const timersRef = useRef<number[]>([]);
  const dashboardRef = useRef<DashboardState | null>(null);
  const refreshSeqRef = useRef<number>(0);
  const pillStateRef = useRef<PillState>("idle");
  const transitionSeqRef = useRef<number>(0);
  const liveTokensRef = useRef<number>(0);
  const playGraftingRef = useRef<
    ((initialTokens: number, runOrResult: (() => Promise<HandoffResult>) | HandoffResult) => Promise<void>) | null
  >(null);
  const localHandoffInFlightRef = useRef(false);
  const inFlightResetTimerRef = useRef<number | null>(null);
  const pointerStartRef = useRef<{ x: number; y: number; dragged: boolean } | null>(null);

  const releaseLocalHandoffGuard = useCallback(() => {
    if (inFlightResetTimerRef.current !== null) {
      window.clearTimeout(inFlightResetTimerRef.current);
    }
    inFlightResetTimerRef.current = window.setTimeout(() => {
      localHandoffInFlightRef.current = false;
      inFlightResetTimerRef.current = null;
    }, 300);
  }, []);

  dashboardRef.current = dashboard;
  pillStateRef.current = pillState;

  const clearTimers = useCallback(() => {
    for (const id of timersRef.current) {
      window.clearTimeout(id);
    }
    timersRef.current = [];
  }, []);

  const schedule = useCallback((fn: () => void, ms: number) => {
    const id = window.setTimeout(fn, ms);
    timersRef.current.push(id);
    return id;
  }, []);

  const refreshDashboard = useCallback(async () => {
    const seq = ++refreshSeqRef.current;
    try {
      const next = await api.getDashboardState();
      if (refreshSeqRef.current !== seq) return;
      setDashboard(next);
    } catch {
      // Keep last known state if transient error occurs
    }
  }, []);

  const collapseToIdle = useCallback(async () => {
    const seq = ++transitionSeqRef.current;
    clearTimers();
    if (inFlightResetTimerRef.current !== null) {
      window.clearTimeout(inFlightResetTimerRef.current);
      inFlightResetTimerRef.current = null;
    }
    localHandoffInFlightRef.current = false;
    setTopicPickerOpen(false);
    setGrafting(null);
    pillStateRef.current = "idle";
    setPillState("idle");
    try {
      await api.resizePillWindow(IDLE_WIN.width, IDLE_WIN.height, true);
    } catch {
      // ignore window resize errors
    }
    if (transitionSeqRef.current !== seq) return;
  }, [clearTimers]);

  const activeSessionViews = dashboard?.active_session_views ?? [];
  const activeSessionCount = activeSessionViews.length;
  const currentTopicSharedCount = useMemo(() => {
    const wsId = dashboard?.active_workspace_id;
    const tid = dashboard?.active_topic_id;
    if (!wsId || !tid) return 0;
    const matching = activeSessionViews.filter(
      (v) =>
        v.session.workspace_id === wsId &&
        v.session.topic_id === tid &&
        Boolean(v.workspace_name && v.topic_title),
    );
    if (matching.length < 2) return 0;
    return Math.max(
      matching.length,
      ...matching.map((v) => v.shared_topic_session_count),
    );
  }, [activeSessionViews, dashboard?.active_topic_id, dashboard?.active_workspace_id]);

  const showSessionMetaStrip = activeSessionCount > 1 || currentTopicSharedCount >= 2;
  const showSessionMetaStripRef = useRef(showSessionMetaStrip);
  showSessionMetaStripRef.current = showSessionMetaStrip;

  const expandToDeck = useCallback(async () => {
    if (localHandoffInFlightRef.current || pillStateRef.current === "grafting") return;
    const seq = ++transitionSeqRef.current;
    setSelectedAction(0);
    setTopicPickerOpen(false);
    const targetWin = showSessionMetaStripRef.current ? EXPANDED_MULTI_WIN : EXPANDED_WIN;
    try {
      await api.resizePillWindow(targetWin.width, targetWin.height, true);
    } catch {
      // ignore resize error
    }
    if (transitionSeqRef.current !== seq || localHandoffInFlightRef.current) {
      return;
    }
    pillStateRef.current = "expanded";
    setPillState("expanded");
  }, []);

  // Keep expanded deck window height synced if multi-session metadata strip toggles while open
  useEffect(() => {
    if (pillState !== "expanded") return;
    const targetWin = showSessionMetaStrip ? EXPANDED_MULTI_WIN : EXPANDED_WIN;
    void api.resizePillWindow(targetWin.width, targetWin.height, true).catch(() => {});
  }, [pillState, showSessionMetaStrip]);

  const primarySession = useMemo(
    () =>
      selectPrimarySession(
        dashboard?.sessions ?? [],
        dashboard?.active_workspace_id ?? null,
        dashboard?.active_topic_id ?? null,
      ),
    [dashboard?.active_topic_id, dashboard?.active_workspace_id, dashboard?.sessions],
  );

  const activeTopic = useMemo(() => {
    if (!dashboard) return null;
    return (
      dashboard.topics.find((t) => t.id === dashboard.active_topic_id) ??
      dashboard.graph?.topic ??
      dashboard.topics[0] ??
      null
    );
  }, [dashboard]);

  const bloatThreshold = dashboard?.settings.bloat_threshold ?? 0.45;
  const isBloated = isSessionBloated(primarySession, bloatThreshold);

  const liveTokens = primarySession?.input_tokens ?? 0;
  const liveParts = toCompactTokenParts(liveTokens);
  liveTokensRef.current = liveTokens;

  const proxyRunning = Boolean(dashboard?.proxy_telemetry.running);
  const redlineCount = dashboard?.global_redlines.length ?? 0;
  const staleCount = useMemo(
    () => (dashboard?.graph?.nodes ?? []).filter((n) => n.status === "stale").length,
    [dashboard?.graph?.nodes],
  );

  // Sync default third action with active tool when expanded
  useEffect(() => {
    if (proxyRunning && (primarySession?.tool === "codex" || primarySession?.tool === "claude")) {
      setThirdActionMode("fold");
    } else {
      setThirdActionMode("codex");
    }
  }, [primarySession?.tool, proxyRunning]);

  const playGraftingSequence = useCallback(
    async (
      initialTokens: number,
      runOrResult: (() => Promise<HandoffResult>) | HandoffResult,
    ) => {
      const seq = ++transitionSeqRef.current;
      clearTimers();
      setTopicPickerOpen(false);
      pillStateRef.current = "grafting";
      setPillState("grafting");

      const safeInitial = Number.isFinite(initialTokens) && initialTokens > 0 ? initialTokens : 0;
      setGrafting({
        phase: "pruning",
        displayTokens: safeInitial,
        forceKUnit: safeInitial >= 1_000,
        savedPercent: 0,
        confirmationText: "",
      });

      try {
        await api.resizePillWindow(GRAFTING_WIN.width, GRAFTING_WIN.height, true);
      } catch {
        // ignore resize failure
      }
      if (transitionSeqRef.current !== seq) return;

      let result: HandoffResult;
      try {
        result = typeof runOrResult === "function" ? await runOrResult() : runOrResult;
      } catch (err) {
        if (transitionSeqRef.current !== seq) return;
        setGrafting({
          phase: "confirmed",
          displayTokens: 0,
          forceKUnit: false,
          savedPercent: 0,
          confirmationText: formatError(err, "交接失败").slice(0, 26),
          isError: true,
        });
        schedule(() => {
          if (transitionSeqRef.current === seq) {
            void collapseToIdle();
          }
        }, 1_650);
        return;
      }

      if (transitionSeqRef.current !== seq) return;

      const prevTokens =
        Number.isFinite(result.previous_tokens) && result.previous_tokens > 0
          ? result.previous_tokens
          : 0;
      const compiledTokens =
        Number.isFinite(result.compiled_tokens) && result.compiled_tokens >= 0
          ? result.compiled_tokens
          : 0;
      // Only compute and display savings percentage when genuine pre-handoff tokens exist
      const savedPct =
        prevTokens > 0
          ? result.saved_percent > 0
            ? Math.round(result.saved_percent)
            : prevTokens > compiledTokens
              ? Math.round(((prevTokens - compiledTokens) / prevTokens) * 100)
              : 0
          : 0;
      const useK = prevTokens >= 1_000 || compiledTokens >= 1_000;

      // Ensure NumberFlow starts at real previous_tokens (if available) before rolling down
      if (prevTokens > 0 && prevTokens !== safeInitial) {
        setGrafting({
          phase: "pruning",
          displayTokens: prevTokens,
          forceKUnit: useK,
          savedPercent: 0,
          confirmationText: resolveConfirmationLabel(result),
        });
      }

      // Step 1: Roll NumberFlow smoothly from previous_tokens -> compiled_tokens
      schedule(() => {
        if (transitionSeqRef.current !== seq) return;
        setGrafting({
          phase: "pruning",
          displayTokens: compiledTokens,
          forceKUnit: useK,
          savedPercent: savedPct,
          confirmationText: resolveConfirmationLabel(result),
        });
      }, 90);

      // Step 2: Subtle tactile press (scale 0.96 -> 1) as Antigravity activates & receives ⌘N + ⌘V
      schedule(() => {
        if (transitionSeqRef.current !== seq) return;
        setGrafting((prev) => (prev ? { ...prev, phase: "press" } : prev));
      }, 640);

      // Step 3: Blur-fade confirmation text + 1.25px SVG checkmark pathLength draw
      schedule(() => {
        if (transitionSeqRef.current !== seq) return;
        setGrafting((prev) => (prev ? { ...prev, phase: "confirmed" } : prev));
      }, 820);

      // Refresh dashboard so handed-off sessions deactivated by Rust clear stale amber state
      void refreshDashboard();

      // Step 4: Collapse smoothly back to Idle
      schedule(() => {
        if (transitionSeqRef.current === seq) {
          void collapseToIdle();
        }
      }, 2_450);
    },
    [clearTimers, collapseToIdle, refreshDashboard, schedule],
  );

  playGraftingRef.current = playGraftingSequence;

  const handleHandoffAntigravity = useCallback(async () => {
    if (localHandoffInFlightRef.current || pillStateRef.current === "grafting") return;
    localHandoffInFlightRef.current = true;
    try {
      await playGraftingSequence(liveTokensRef.current, () =>
        api.handoffAntigravity({
          workspaceId: dashboard?.active_workspace_id ?? undefined,
          topicId: dashboard?.active_topic_id ?? undefined,
        }),
      );
    } finally {
      releaseLocalHandoffGuard();
    }
  }, [
    dashboard?.active_topic_id,
    dashboard?.active_workspace_id,
    playGraftingSequence,
    releaseLocalHandoffGuard,
  ]);

  const handleOpenGraph = useCallback(async () => {
    if (localHandoffInFlightRef.current || pillStateRef.current === "grafting") return;
    try {
      await api.toggleMainWindow();
    } catch {
      // Ignore transient window toggle failures rather than emitting unhandled rejections
    } finally {
      await collapseToIdle();
    }
  }, [collapseToIdle]);

  const handleThirdAction = useCallback(
    async (explicitMode?: "codex" | "fold") => {
      if (localHandoffInFlightRef.current || pillStateRef.current === "grafting") return;
      const mode = explicitMode ?? thirdActionMode;
      if (mode === "fold") {
        if (!proxyRunning) return;
        try {
          await api.triggerManualFold();
          setManualFoldArmed(true);
        } catch {
          // ignore
        }
        await collapseToIdle();
        return;
      }

      localHandoffInFlightRef.current = true;
      try {
        await playGraftingSequence(liveTokensRef.current, () =>
          api.handoffToTool("codex", {
            workspaceId: dashboard?.active_workspace_id ?? undefined,
            topicId: dashboard?.active_topic_id ?? undefined,
          }),
        );
      } finally {
        releaseLocalHandoffGuard();
      }
    },
    [
      collapseToIdle,
      dashboard?.active_topic_id,
      dashboard?.active_workspace_id,
      playGraftingSequence,
      proxyRunning,
      releaseLocalHandoffGuard,
      thirdActionMode,
    ],
  );

  const handleSelectTopic = useCallback(
    async (topicId: string) => {
      if (!dashboard?.active_workspace_id) return;
      setTopicPickerOpen(false);
      if (topicId === dashboard.active_topic_id) return;
      try {
        await api.setActiveTopic(dashboard.active_workspace_id, topicId);
        await refreshDashboard();
      } catch {
        // ignore
      }
    },
    [dashboard?.active_topic_id, dashboard?.active_workspace_id, refreshDashboard],
  );

  // Initial hydrate + proxy manual-fold hydration + window size sync + Tauri event subscriptions
  useEffect(() => {
    void refreshDashboard();
    void api
      .getProxyStatus()
      .then((ps) => setManualFoldArmed(ps.manual_fold_pending))
      .catch(() => {});
    void api.resizePillWindow(IDLE_WIN.width, IDLE_WIN.height, true).catch(() => {});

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
            const updatedView = {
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
            const sessions = [...prev.sessions];
            if (idx >= 0) {
              sessions[idx] = updatedView;
            } else {
              sessions.unshift(updatedView);
            }

            let nextActiveViews = prev.active_session_views;
            if (Array.isArray(prev.active_session_views)) {
              const avIdx = prev.active_session_views.findIndex(
                (v) => v.session.id === snap.session_id || v.session.log_path === snap.log_path,
              );
              if (avIdx >= 0) {
                const prevAv = prev.active_session_views[avIdx];
                const bindingChanged =
                  prevAv.session.workspace_id !== snap.workspace_id ||
                  prevAv.session.topic_id !== snap.topic_id;
                // Keep prior binding tuple intact until `refreshDashboard()` swaps labels &
                // `shared_topic_session_count` atomically so phantom 1-member shared clusters
                // never flash mid-transition.
                const updatedAv: ActiveSessionView = {
                  ...prevAv,
                  session: {
                    ...prevAv.session,
                    id: snap.session_id,
                    workspace_id: bindingChanged
                      ? prevAv.session.workspace_id
                      : snap.workspace_id,
                    topic_id: bindingChanged ? prevAv.session.topic_id : snap.topic_id,
                    tool: snap.tool,
                    external_session_id: snap.external_session_id,
                    log_path: snap.log_path,
                    cwd: bindingChanged ? prevAv.session.cwd : snap.cwd,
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
                };
                nextActiveViews = [...prev.active_session_views];
                nextActiveViews[avIdx] = updatedAv;
              }
            }

            return { ...prev, sessions, active_session_views: nextActiveViews };
          });

          if (needsHydration) {
            void refreshDashboard();
          }
        });

        await register(GRAFT_EVENTS.GRAPH_UPDATED, (ev: GraphUpdatedEvent) => {
          if (
            ev?.reason === "auto_follow_session" ||
            ev?.reason === "session_rebound" ||
            ev?.reason === "workspace_switched"
          ) {
            setTopicPickerOpen(false);
          }
          void refreshDashboard();
        });

        await register(GRAFT_EVENTS.DISTILL_COMPLETED, () => {
          void refreshDashboard();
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

        await register(GRAFT_EVENTS.SETTINGS_UPDATED, (settings) => {
          setDashboard((prev) => (prev ? { ...prev, settings } : prev));
        });

        await register(GRAFT_EVENTS.HANDOFF_RESULT, (res: HandoffResult) => {
          void refreshDashboard();
          // Trigger grafting animation when handoff was initiated externally (e.g. Main Panel or Tray)
          if (!localHandoffInFlightRef.current && playGraftingRef.current) {
            void playGraftingRef.current(res.previous_tokens || 0, res);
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
      transitionSeqRef.current += 1;
      refreshSeqRef.current += 1;
      clearTimers();
      if (inFlightResetTimerRef.current !== null) {
        window.clearTimeout(inFlightResetTimerRef.current);
        inFlightResetTimerRef.current = null;
      }
      localHandoffInFlightRef.current = false;
      for (const unlisten of unlisteners) {
        unlisten();
      }
    };
  }, [clearTimers, refreshDashboard]);

  // Clear any dangling Idle drag ref if pointer is released outside window or window blurs
  useEffect(() => {
    if (pillState !== "idle") {
      pointerStartRef.current = null;
      return;
    }
    const clearPointer = () => {
      pointerStartRef.current = null;
    };
    window.addEventListener("pointerup", clearPointer);
    window.addEventListener("pointercancel", clearPointer);
    window.addEventListener("blur", clearPointer);
    return () => {
      window.removeEventListener("pointerup", clearPointer);
      window.removeEventListener("pointercancel", clearPointer);
      window.removeEventListener("blur", clearPointer);
    };
  }, [pillState]);

  // Collapse deck on outside blur (Tauri runtime) and keyboard navigation (`↑/↓/↵/G/Tab/Esc`)
  useEffect(() => {
    if (pillState !== "expanded") return;

    const onBlur = () => {
      if (isTauriRuntime()) {
        void collapseToIdle();
      }
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        if (topicPickerOpen) {
          setTopicPickerOpen(false);
        } else {
          void collapseToIdle();
        }
        return;
      }

      if (topicPickerOpen) return;

      if (e.key === "ArrowDown") {
        e.preventDefault();
        setSelectedAction((i) => (i + 1) % 3);
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setSelectedAction((i) => (i + 2) % 3);
      } else if (e.key === "Enter") {
        e.preventDefault();
        if (selectedAction === 0) void handleHandoffAntigravity();
        else if (selectedAction === 1) void handleOpenGraph();
        else void handleThirdAction();
      } else if (e.key === "g" || e.key === "G") {
        e.preventDefault();
        void handleOpenGraph();
      } else if (e.key === "Tab") {
        e.preventDefault();
        void handleThirdAction();
      }
    };

    window.addEventListener("blur", onBlur);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("blur", onBlur);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [
    collapseToIdle,
    handleHandoffAntigravity,
    handleOpenGraph,
    handleThirdAction,
    pillState,
    selectedAction,
    topicPickerOpen,
  ]);

  // Pointer drag vs click disambiguation on Idle pill so dragging moves window seamlessly
  // while a crisp click always opens the Expanded Action Deck without misfires.
  const handleIdlePointerDown = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (e.button !== 0) return;
    pointerStartRef.current = { x: e.clientX, y: e.clientY, dragged: false };
  };

  const handleIdlePointerMove = (e: React.PointerEvent<HTMLButtonElement>) => {
    if ((e.buttons & 1) === 0) {
      pointerStartRef.current = null;
      return;
    }
    const start = pointerStartRef.current;
    if (!start || start.dragged) return;
    const dx = e.clientX - start.x;
    const dy = e.clientY - start.y;
    if (Math.hypot(dx, dy) > 3) {
      start.dragged = true;
      pointerStartRef.current = null;
      void api.startWindowDragging();
    }
  };

  const handleIdlePointerUp = () => {
    const start = pointerStartRef.current;
    pointerStartRef.current = null;
    if (start && !start.dragged) {
      void expandToDeck();
    }
  };

  const graftingCompact = grafting
    ? toCompactTokenParts(grafting.displayTokens, grafting.forceKUnit)
    : null;
  const isBrowser = !isTauriRuntime();
  const foldDisabled = thirdActionMode === "fold" && !proxyRunning;

  return (
    <MotionConfig reducedMotion="user">
      <div
        data-tauri-drag-region={pillState === "idle" ? "deep" : undefined}
        className={
          isBrowser
            ? "flex h-full w-full items-start justify-end bg-[#ECECEE] p-5 dark:bg-[#0D0D0F]"
            : "flex h-full w-full items-start justify-end bg-transparent p-[4px]"
        }
        onClick={(e) => {
          if (isBrowser && pillState === "expanded" && e.target === e.currentTarget) {
            void collapseToIdle();
          }
        }}
      >
        <motion.div
          layout
          transition={SPRING_PILL}
          animate={
            pillState === "grafting" && grafting?.phase === "press"
              ? { scale: 0.96 }
              : { scale: 1 }
          }
          style={{
            borderRadius: pillState === "expanded" ? 14 : 999,
          }}
          className="relative overflow-hidden border border-black/[0.11] bg-white/[0.88] text-[#111113] shadow-[0_3px_14px_rgba(0,0,0,0.08)] backdrop-blur-2xl dark:border-white/[0.14] dark:bg-[#17171A]/[0.9] dark:text-[#F5F5F7] dark:shadow-[0_4px_16px_rgba(0,0,0,0.45)]"
        >
          <AnimatePresence mode="popLayout" initial={false}>
            {/* ============================================================== */}
            {/* STATE 1 — IDLE (96×42 window, 78×30 inner pill)                */}
            {/* ============================================================== */}
            {pillState === "idle" && (
              <motion.button
                key="idle"
                type="button"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.12 }}
                onPointerDown={handleIdlePointerDown}
                onPointerMove={handleIdlePointerMove}
                onPointerUp={handleIdlePointerUp}
                onPointerCancel={() => {
                  pointerStartRef.current = null;
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    void expandToDeck();
                  }
                }}
                title="点击展开 Graft 动作盘 · 拖拽移动"
                className="flex h-[30px] w-[78px] cursor-pointer items-center justify-center gap-1.5 px-2.5 outline-none transition-colors hover:bg-black/[0.04] active:scale-[0.97] dark:hover:bg-white/[0.05]"
              >
                {isBloated && (
                  <span
                    className="h-[5px] w-[5px] shrink-0 rounded-full bg-amber-600 dark:bg-amber-400"
                    aria-label="上下文超过阈值"
                  />
                )}
                <GraftMark size={12} className="shrink-0 opacity-85" />
                <span className="font-mono text-[11px] font-medium leading-none tracking-[-0.02em] tabular-nums">
                  <NumberFlow
                    value={liveParts.value}
                    suffix={liveParts.suffix}
                    format={{
                      minimumFractionDigits: liveParts.fractionDigits,
                      maximumFractionDigits: liveParts.fractionDigits,
                    }}
                  />
                </span>
              </motion.button>
            )}

            {/* ============================================================== */}
            {/* STATE 2 — EXPANDED ACTION DECK (276×192/216 window)            */}
            {/* ============================================================== */}
            {pillState === "expanded" && (
              <motion.div
                key="expanded"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.14 }}
                className={`flex w-[264px] flex-col justify-between ${
                  showSessionMetaStrip ? "h-[202px]" : "h-[178px]"
                }`}
              >
                {/* Top Header Bar (deep draggable region for non-interactive children) */}
                <div
                  data-tauri-drag-region="deep"
                  className="flex h-[34px] shrink-0 items-center justify-between border-b border-black/[0.08] px-2.5 dark:border-white/[0.10]"
                >
                  <button
                    type="button"
                    data-tauri-drag-region="false"
                    onClick={() => setTopicPickerOpen((o) => !o)}
                    className="flex min-w-0 max-w-[130px] items-center gap-1 rounded px-1 py-0.5 text-left transition-colors hover:bg-black/[0.05] dark:hover:bg-white/[0.06]"
                    title={activeTopic?.title ?? "切换议题"}
                  >
                    <GraftMark size={11} className="shrink-0 opacity-75" />
                    <span className="truncate text-[11px] font-medium tracking-tight">
                      {activeTopic?.title ?? "未选择议题"}
                    </span>
                    <ChevronRight
                      className={`h-3 w-3 shrink-0 opacity-45 transition-transform ${
                        topicPickerOpen ? "rotate-90" : ""
                      }`}
                      strokeWidth={1.5}
                    />
                  </button>

                  <div data-tauri-drag-region="false" className="flex shrink-0 items-center gap-1.5">
                    <span className="rounded border border-black/[0.08] px-1 py-[1px] font-mono text-[9.5px] font-medium text-neutral-600 dark:border-white/[0.10] dark:text-neutral-300">
                      {primarySession ? toolBadge(primarySession.tool) : "IDLE"}
                    </span>
                    <span className="font-mono text-[10.5px] font-medium tabular-nums">
                      <NumberFlow
                        value={liveParts.value}
                        suffix={liveParts.suffix}
                        format={{
                          minimumFractionDigits: liveParts.fractionDigits,
                          maximumFractionDigits: liveParts.fractionDigits,
                        }}
                      />
                    </span>
                    <span
                      className="font-mono text-[9.5px] tabular-nums text-neutral-500 dark:text-neutral-400"
                      title={`Sawtooth Proxy Epoch ${dashboard?.proxy_telemetry.current_epoch ?? 0}`}
                    >
                      E{dashboard?.proxy_telemetry.current_epoch ?? 0}
                    </span>
                    <button
                      type="button"
                      data-tauri-drag-region="false"
                      onClick={() => void collapseToIdle()}
                      aria-label="收起悬浮微件"
                      className="ml-0.5 flex h-4 w-4 items-center justify-center rounded text-neutral-400 transition-colors hover:bg-black/[0.05] hover:text-neutral-800 dark:hover:bg-white/[0.08] dark:hover:text-neutral-200"
                    >
                      <X className="h-3 w-3" strokeWidth={1.5} />
                    </button>
                  </div>
                </div>

                {/* Subtle Multi-Session / Shared-Topic Metadata Strip (Expanded Deck Only) */}
                {showSessionMetaStrip && (
                  <div className="flex h-[24px] shrink-0 items-center justify-between gap-1.5 border-b border-black/[0.06] px-2.5 font-mono text-[9.5px] tabular-nums text-neutral-500 dark:border-white/[0.08] dark:text-neutral-400">
                    <span className="flex min-w-0 items-center gap-1">
                      {dashboard?.settings.auto_follow_active_session === false ? (
                        <Pin className="h-2.5 w-2.5 shrink-0 opacity-75" strokeWidth={1.25} />
                      ) : (
                        <Radio className="h-2.5 w-2.5 shrink-0 opacity-75" strokeWidth={1.25} />
                      )}
                      <span className="truncate">{activeSessionCount} 个活跃会话</span>
                    </span>
                    {currentTopicSharedCount >= 2 ? (
                      <span className="inline-flex shrink-0 items-center gap-1 rounded border border-black/[0.09] px-1.5 py-[0.5px] text-[9px] font-medium text-neutral-700 dark:border-white/[0.11] dark:text-neutral-200">
                        <Link2 className="h-2.5 w-2.5" strokeWidth={1.25} />
                        <span>共享 · {currentTopicSharedCount}</span>
                      </span>
                    ) : (
                      dashboard?.settings.auto_follow_active_session === false && (
                        <span className="shrink-0 text-[9px] text-neutral-400 dark:text-neutral-500">
                          已固定
                        </span>
                      )
                    )}
                  </div>
                )}

                {/* Middle: Either inline Topic Switcher OR 3 Keyboard-Accessible Actions */}
                <div className="flex flex-1 flex-col justify-center px-1.5 py-1">
                  {topicPickerOpen ? (
                    <div className="graft-scroll flex max-h-[104px] flex-col gap-0.5 overflow-y-auto">
                      {(dashboard?.topics ?? []).length === 0 ? (
                        <div className="px-2 py-3 text-center text-[11px] text-neutral-500">
                          当前工作区暂无议题
                        </div>
                      ) : (
                        (dashboard?.topics ?? []).map((t) => {
                          const active = t.id === dashboard?.active_topic_id;
                          return (
                            <button
                              key={t.id}
                              type="button"
                              onClick={() => void handleSelectTopic(t.id)}
                              className={`flex w-full items-center justify-between rounded-md px-2 py-1.5 text-left text-[11.5px] transition-colors ${
                                active
                                  ? "bg-black/[0.07] font-medium dark:bg-white/[0.09]"
                                  : "hover:bg-black/[0.04] dark:hover:bg-white/[0.05]"
                              }`}
                            >
                              <span className="truncate">{t.title}</span>
                              <span className="ml-2 shrink-0 font-mono text-[10px] tabular-nums text-neutral-500">
                                r{t.revision}
                              </span>
                            </button>
                          );
                        })
                      )}
                    </div>
                  ) : (
                    <div className="flex flex-col gap-0.5">
                      {/* Action 1: Antigravity Lossless New Window */}
                      <button
                        type="button"
                        onMouseEnter={() => setSelectedAction(0)}
                        onClick={() => void handleHandoffAntigravity()}
                        className={`flex h-[32px] w-full items-center justify-between rounded-md px-2 text-left transition-all active:scale-[0.98] ${
                          selectedAction === 0
                            ? "bg-black/[0.06] dark:bg-white/[0.08]"
                            : "hover:bg-black/[0.04] dark:hover:bg-white/[0.05]"
                        }`}
                      >
                        <span className="flex items-center gap-2 text-[12px] font-medium">
                          <ArrowUpRight className="h-3.5 w-3.5 opacity-80" strokeWidth={1.35} />
                          <span>无损开新窗 · Antigravity</span>
                        </span>
                        <kbd className="rounded border border-black/[0.09] px-1 py-[1px] font-mono text-[9.5px] text-neutral-500 dark:border-white/[0.12] dark:text-neutral-400">
                          ↵
                        </kbd>
                      </button>

                      {/* Action 2: Toggle Main Reasoning Graph Window */}
                      <button
                        type="button"
                        onMouseEnter={() => setSelectedAction(1)}
                        onClick={() => void handleOpenGraph()}
                        className={`flex h-[32px] w-full items-center justify-between rounded-md px-2 text-left transition-all active:scale-[0.98] ${
                          selectedAction === 1
                            ? "bg-black/[0.06] dark:bg-white/[0.08]"
                            : "hover:bg-black/[0.04] dark:hover:bg-white/[0.05]"
                        }`}
                      >
                        <span className="flex items-center gap-2 text-[12px]">
                          <GitBranch className="h-3.5 w-3.5 opacity-75" strokeWidth={1.35} />
                          <span>展开推理图谱</span>
                        </span>
                        <kbd className="rounded border border-black/[0.09] px-1 py-[1px] font-mono text-[9.5px] text-neutral-500 dark:border-white/[0.12] dark:text-neutral-400">
                          G
                        </kbd>
                      </button>

                      {/* Action 3: Handoff to Codex / Trigger Manual Sawtooth Fold */}
                      <div
                        onMouseEnter={() => setSelectedAction(2)}
                        className={`flex h-[32px] w-full items-center justify-between rounded-md px-2 transition-colors ${
                          selectedAction === 2
                            ? "bg-black/[0.06] dark:bg-white/[0.08]"
                            : "hover:bg-black/[0.04] dark:hover:bg-white/[0.05]"
                        }`}
                      >
                        <button
                          type="button"
                          disabled={foldDisabled}
                          title={foldDisabled ? "本地锯齿代理未运行" : undefined}
                          onClick={() => void handleThirdAction()}
                          className="flex flex-1 items-center gap-2 text-left text-[12px] active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40"
                        >
                          {thirdActionMode === "fold" ? (
                            <FoldVertical className="h-3.5 w-3.5 opacity-75" strokeWidth={1.35} />
                          ) : (
                            <SendHorizontal className="h-3.5 w-3.5 opacity-75" strokeWidth={1.35} />
                          )}
                          <span>
                            {thirdActionMode === "fold" ? "立即锯齿折叠" : "交接至 Codex"}
                          </span>
                        </button>
                        <div className="flex items-center gap-1">
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              setThirdActionMode((m) => (m === "codex" ? "fold" : "codex"));
                            }}
                            title={thirdActionMode === "codex" ? "切换为手动锯齿折叠" : "切换为交接至 Codex"}
                            className="rounded px-1 py-[1px] font-mono text-[9.5px] text-neutral-500 transition-colors hover:bg-black/[0.06] hover:text-neutral-900 dark:text-neutral-400 dark:hover:bg-white/[0.08] dark:hover:text-neutral-100"
                          >
                            {thirdActionMode === "codex" ? "折叠" : "CDX"}
                          </button>
                          <kbd className="rounded border border-black/[0.09] px-1 py-[1px] font-mono text-[9.5px] text-neutral-500 dark:border-white/[0.12] dark:text-neutral-400">
                            ⇥
                          </kbd>
                        </div>
                      </div>
                    </div>
                  )}
                </div>

                {/* Crisp Single-Line Footer */}
                <div className="flex h-[28px] shrink-0 items-center justify-between border-t border-black/[0.08] px-2.5 font-mono text-[10px] tabular-nums text-neutral-500 dark:border-white/[0.10] dark:text-neutral-400">
                  <span className="flex items-center gap-1.5">
                    <Layers className="h-3 w-3 opacity-60" strokeWidth={1.35} />
                    <span>
                      {redlineCount} 红线 · {staleCount} 待重算
                    </span>
                  </span>
                  <span className="flex items-center gap-1">
                    {manualFoldArmed && proxyRunning && (
                      <span className="text-amber-600 dark:text-amber-400">待折叠</span>
                    )}
                    <span
                      className={`h-[5px] w-[5px] rounded-full ${
                        proxyRunning
                          ? "bg-neutral-800 dark:bg-neutral-200"
                          : "bg-neutral-300 dark:bg-neutral-600"
                      }`}
                    />
                    <span>{dashboard?.settings.proxy_port ?? 7788}</span>
                  </span>
                </div>
              </motion.div>
            )}

            {/* ============================================================== */}
            {/* STATE 3 — LOSSLESS GRAFTING SEQUENCE (236×46 window, 224×34)   */}
            {/* ============================================================== */}
            {pillState === "grafting" && grafting && (
              <motion.div
                key="grafting"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.12 }}
                className="flex h-[34px] w-[224px] items-center justify-between gap-2 px-3"
              >
                <GraftingGlyph phase={grafting.phase} isError={grafting.isError} />

                <div className="flex min-w-0 flex-1 items-center justify-end overflow-hidden">
                  <AnimatePresence mode="wait" initial={false}>
                    {grafting.phase !== "confirmed" && graftingCompact ? (
                      <motion.div
                        key="rolling"
                        initial={BLUR_SWAP_INITIAL}
                        animate={BLUR_SWAP_ANIMATE}
                        exit={BLUR_SWAP_EXIT}
                        transition={BLUR_SWAP_TRANSITION}
                        className="flex items-center gap-2 font-mono text-[11.5px] font-medium tabular-nums"
                      >
                        <span className="text-neutral-500 dark:text-neutral-400">蒸馏</span>
                        <NumberFlow
                          value={graftingCompact.value}
                          suffix={graftingCompact.suffix}
                          format={{
                            minimumFractionDigits: graftingCompact.fractionDigits,
                            maximumFractionDigits: graftingCompact.fractionDigits,
                          }}
                          className="text-neutral-900 dark:text-neutral-100"
                        />
                        {grafting.savedPercent > 0 && (
                          <span className="text-[10.5px] text-neutral-500 dark:text-neutral-400">
                            -{grafting.savedPercent}%
                          </span>
                        )}
                      </motion.div>
                    ) : (
                      <motion.span
                        key="confirmed"
                        initial={BLUR_SWAP_INITIAL}
                        animate={BLUR_SWAP_ANIMATE}
                        exit={BLUR_SWAP_EXIT}
                        transition={BLUR_SWAP_TRANSITION}
                        className={`truncate text-[11.5px] font-medium tracking-tight ${
                          grafting.isError
                            ? "text-rose-800 dark:text-rose-400"
                            : "text-neutral-900 dark:text-neutral-100"
                        }`}
                      >
                        {grafting.confirmationText}
                      </motion.span>
                    )}
                  </AnimatePresence>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </motion.div>
      </div>
    </MotionConfig>
  );
}
