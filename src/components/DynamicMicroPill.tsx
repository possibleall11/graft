import NumberFlow from "@number-flow/react";
import {
  ArrowUpRight,
  ChevronDown,
  ChevronRight,
  FoldVertical,
  PanelRightOpen,
  SendHorizontal,
  Users,
  X,
} from "lucide-react";
import { AnimatePresence, MotionConfig, motion } from "motion/react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, isTauriRuntime } from "../api";
import {
  isSessionBloated,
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
  type OfficeRoomView,
  type ProxyEvent,
  type SessionLiveness,
  type SessionSnapshot,
  type ToolKind,
} from "../types";
import {
  EmptyOfficeScene,
  GraftingCourierSprite,
  OfficeRoomStage,
  ToolCartoonAvatar,
  getRoomDisplaySessions,
  livenessLabel,
} from "./CartoonOfficeSprites";

type PillState = "idle" | "expanded" | "grafting";
type GraftingPhase = "pruning" | "press" | "confirmed";

interface GraftingSession {
  phase: GraftingPhase;
  targetTool: ToolKind;
  displayTokens: number;
  forceKUnit: boolean;
  savedPercent: number;
  confirmationText: string;
  isError?: boolean;
}

// Window dimensions give crisp outer margin for 1px hairline border + elevation shadow
// without clipping (`188×48` matches `tauri.conf.json` initial geometry).
const IDLE_WIN = { width: 188, height: 48 };
const EXPANDED_WIN_WIDTH = 352;
const EXPANDED_MIN_HEIGHT = 300;
const EXPANDED_MAX_HEIGHT = 388;
const GRAFTING_WIN = { width: 256, height: 52 };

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

function resolveHandoffTool(rawTarget: string | null | undefined, fallback: ToolKind): ToolKind {
  if (rawTarget === "antigravity" || rawTarget === "codex" || rawTarget === "claude") {
    return rawTarget;
  }
  return fallback === "human" ? "antigravity" : fallback;
}

function resolveConfirmationLabel(result: HandoffResult): string {
  if (result.mode === "automated" || result.mode === "automated_sent") {
    return "已填入新窗口";
  }
  if (result.mode === "clipboard_fallback") {
    return "已复制简报 · ⌘N ⌘V";
  }
  return result.target === "codex" ? "已复制 · 交接 Codex" : "已复制简报";
}

/**
 * Picks up to 3 active sessions for the Compact Floating Office Bar avatar cluster.
 * When >3 sessions are active, prioritizes distinct AI tools (`AGY`/`CDX`/`CLD`) first
 * so the user immediately sees the full multi-AI cast at a glance.
 */
function selectCompactCast(liveRooms: OfficeRoomView[]): ActiveSessionView[] {
  const ordered: ActiveSessionView[] = [];
  for (const room of liveRooms) {
    for (const sv of getRoomDisplaySessions(room)) {
      ordered.push(sv);
    }
  }
  if (ordered.length <= 3) return ordered;

  const picked: ActiveSessionView[] = [];
  const seenTools = new Set<ToolKind>();
  for (const sv of ordered) {
    if (picked.length >= 3) break;
    if (!seenTools.has(sv.session.tool)) {
      seenTools.add(sv.session.tool);
      picked.push(sv);
    }
  }
  for (const sv of ordered) {
    if (picked.length >= 3) break;
    if (!picked.includes(sv)) {
      picked.push(sv);
    }
  }
  return picked;
}

function computeExpandedHeight(
  liveRooms: OfficeRoomView[],
  idleRooms: OfficeRoomView[],
  idleDrawerOpen: boolean,
): number {
  if (liveRooms.length === 0) {
    const base = idleRooms.length > 0 && idleDrawerOpen ? 352 : EXPANDED_MIN_HEIGHT;
    return Math.max(EXPANDED_MIN_HEIGHT, Math.min(EXPANDED_MAX_HEIGHT, base));
  }

  // Header (~50) + pinned bottom action dock (~44) + outer padding & spacing (~24)
  let estimate = 118;
  for (const room of liveRooms) {
    const isRoundTable = getRoomDisplaySessions(room).length >= 2;
    estimate += isRoundTable ? 174 : 132;
    if (room.goal_summary || room.active_work_summary) {
      estimate += room.goal_summary && room.active_work_summary && room.goal_summary !== room.active_work_summary ? 30 : 18;
    }
    if (room.subagents.length > 0) {
      estimate += 26 + Math.min(room.subagents.length, 3) * 32;
    }
    estimate += 8;
  }
  if (idleRooms.length > 0) {
    estimate += idleDrawerOpen ? 116 : 36;
  }

  return Math.max(EXPANDED_MIN_HEIGHT, Math.min(EXPANDED_MAX_HEIGHT, Math.round(estimate)));
}

export function DynamicMicroPill() {
  const [dashboard, setDashboard] = useState<DashboardState | null>(null);
  const [pillState, setPillState] = useState<PillState>("idle");
  const [idleDrawerOpen, setIdleDrawerOpen] = useState(false);
  const [thirdActionMode, setThirdActionMode] = useState<"codex" | "fold">("codex");
  const [grafting, setGrafting] = useState<GraftingSession | null>(null);
  const [manualFoldArmed, setManualFoldArmed] = useState(false);

  const timersRef = useRef<number[]>([]);
  const dashboardRef = useRef<DashboardState | null>(null);
  const refreshSeqRef = useRef<number>(0);
  const pillStateRef = useRef<PillState>("idle");
  const transitionSeqRef = useRef<number>(0);
  const jumpSeqRef = useRef<number>(0);
  const liveTokensRef = useRef<number>(0);
  const primaryToolRef = useRef<ToolKind>("antigravity");
  const disposedRef = useRef<boolean>(false);
  const resizeSeqRef = useRef<number>(0);
  const resizeDesiredRef = useRef<{
    width: number;
    height: number;
    anchorRight: boolean;
    seq: number;
  } | null>(null);
  const resizeAppliedRef = useRef<{
    width: number;
    height: number;
    anchorRight: boolean;
  } | null>(null);
  const resizeChainRef = useRef<Promise<void>>(Promise.resolve());
  const playGraftingRef = useRef<
    | ((
        initialTokens: number,
        targetTool: ToolKind,
        runOrResult: (() => Promise<HandoffResult>) | HandoffResult,
      ) => Promise<void>)
    | null
  >(null);
  const localHandoffInFlightRef = useRef(false);
  const manualFoldInFlightRef = useRef(false);
  const expandingRef = useRef(false);
  const inFlightResetTimerRef = useRef<number | null>(null);
  const pointerStartRef = useRef<{
    pointerId: number;
    x: number;
    y: number;
    dragged: boolean;
  } | null>(null);

  /**
   * Serializes all `api.resizePillWindow` calls client-side with latest-wins superseding
   * and duplicate target coalescing so concurrent Tauri IPC tasks never race `resize_lock`.
   */
  const enqueuePillResize = useCallback(
    (width: number, height: number, anchorRight = true): Promise<void> => {
      if (disposedRef.current) return Promise.resolve();
      const mySeq = ++resizeSeqRef.current;
      resizeDesiredRef.current = { width, height, anchorRight, seq: mySeq };

      const next = resizeChainRef.current.then(async () => {
        if (disposedRef.current) return;
        const desired = resizeDesiredRef.current;
        if (!desired || desired.seq !== mySeq) return;

        const applied = resizeAppliedRef.current;
        if (
          applied &&
          applied.width === desired.width &&
          applied.height === desired.height &&
          applied.anchorRight === desired.anchorRight
        ) {
          return;
        }

        try {
          await api.resizePillWindow(desired.width, desired.height, desired.anchorRight);
          if (!disposedRef.current) {
            resizeAppliedRef.current = {
              width: desired.width,
              height: desired.height,
              anchorRight: desired.anchorRight,
            };
          }
        } catch {
          resizeAppliedRef.current = null;
        }
      });

      resizeChainRef.current = next;
      return next;
    },
    [],
  );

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
    jumpSeqRef.current += 1;
    expandingRef.current = false;
    clearTimers();
    if (inFlightResetTimerRef.current !== null) {
      window.clearTimeout(inFlightResetTimerRef.current);
      inFlightResetTimerRef.current = null;
    }
    localHandoffInFlightRef.current = false;
    setIdleDrawerOpen(false);
    setGrafting(null);
    pillStateRef.current = "idle";
    setPillState("idle");
    await enqueuePillResize(IDLE_WIN.width, IDLE_WIN.height, true);
    if (transitionSeqRef.current !== seq) return;
  }, [clearTimers, enqueuePillResize]);

  // Derive active & idle Floating Office Rooms strictly sorted (`running > recent`, then `is_focused`)
  const officeRooms = useMemo<OfficeRoomView[]>(() => {
    const rooms = dashboard?.office_rooms ?? [];
    return [...rooms].sort((a, b) => {
      const lDiff = livenessRank(a.liveness) - livenessRank(b.liveness);
      if (lDiff !== 0) return lDiff;
      const fDiff = (b.is_focused ? 1 : 0) - (a.is_focused ? 1 : 0);
      if (fDiff !== 0) return fDiff;
      const aTs = a.sessions[0]?.session.last_event_at ?? "";
      const bTs = b.sessions[0]?.session.last_event_at ?? "";
      return bTs.localeCompare(aTs);
    });
  }, [dashboard?.office_rooms]);

  const liveRooms = useMemo(
    () => officeRooms.filter((r) => r.liveness !== "idle"),
    [officeRooms],
  );
  const idleRooms = useMemo(
    () => officeRooms.filter((r) => r.liveness === "idle"),
    [officeRooms],
  );

  const liveRoomCount = liveRooms.length;
  const runningRoomCount = useMemo(
    () => liveRooms.filter((r) => r.liveness === "running").length,
    [liveRooms],
  );
  const liveMainCount = useMemo(
    () => liveRooms.reduce((sum, r) => sum + r.main_ai_count, 0),
    [liveRooms],
  );
  const liveSubagentCount = useMemo(
    () => liveRooms.reduce((sum, r) => sum + r.active_subagent_count, 0),
    [liveRooms],
  );

  const compactCast = useMemo(() => selectCompactCast(liveRooms), [liveRooms]);

  const bloatThreshold = dashboard?.settings.bloat_threshold ?? 0.45;

  // Strictly derive primary live session & bloat alert from live (`is_active && !== idle`)
  // sessions inside `liveRooms` so deactivated post-handoff or >60m idle sessions never
  // keep a phantom amber alert or stale token count alive.
  const primaryLiveSession = useMemo<ActiveSessionView | null>(() => {
    const focusedRoom = liveRooms.find((r) => r.is_focused);
    const prioritizedRooms = focusedRoom
      ? [focusedRoom, ...liveRooms.filter((r) => r !== focusedRoom)]
      : liveRooms;
    for (const room of prioritizedRooms) {
      const liveCandidates = getRoomDisplaySessions(room).filter(
        (sv) => sv.session.is_active && (sv.liveness ?? room.liveness) !== "idle",
      );
      if (liveCandidates.length > 0) {
        return liveCandidates[0];
      }
    }
    return null;
  }, [liveRooms]);

  const bloatedAlertSession = useMemo(() => {
    const focusedRoom = liveRooms.find((r) => r.is_focused);
    const pickWorstBloated = (rooms: OfficeRoomView[]): ActiveSessionView | null => {
      let worst: ActiveSessionView | null = null;
      for (const room of rooms) {
        for (const sv of getRoomDisplaySessions(room)) {
          if (
            sv.session.is_active &&
            (sv.liveness ?? room.liveness) !== "idle" &&
            isSessionBloated(sv, bloatThreshold)
          ) {
            if (!worst || sv.usage_ratio > worst.usage_ratio) {
              worst = sv;
            }
          }
        }
      }
      return worst;
    };

    const focusedBloated = focusedRoom ? pickWorstBloated([focusedRoom]) : null;
    const worst = focusedBloated ?? pickWorstBloated(liveRooms);
    if (!worst) return null;
    return {
      inputTokens: worst.session.input_tokens,
      usageRatio: worst.usage_ratio,
      tool: worst.session.tool,
    };
  }, [bloatThreshold, liveRooms]);

  const isBloated = bloatedAlertSession !== null;
  const bloatedPct = bloatedAlertSession
    ? Math.min(100, Math.round(bloatedAlertSession.usageRatio * 100))
    : 0;

  const liveTokens =
    bloatedAlertSession?.inputTokens ??
    primaryLiveSession?.session.input_tokens ??
    0;
  const liveParts = toCompactTokenParts(liveTokens);
  liveTokensRef.current = liveTokens;
  const primaryActiveTool: ToolKind =
    primaryLiveSession?.session.tool && primaryLiveSession.session.tool !== "human"
      ? primaryLiveSession.session.tool
      : bloatedAlertSession?.tool && bloatedAlertSession.tool !== "human"
        ? bloatedAlertSession.tool
        : compactCast[0]?.session.tool && compactCast[0].session.tool !== "human"
          ? compactCast[0].session.tool
          : "antigravity";
  primaryToolRef.current = primaryActiveTool;

  const proxyRunning = Boolean(dashboard?.proxy_telemetry.running);

  const targetExpandedHeight = useMemo(
    () => computeExpandedHeight(liveRooms, idleRooms, idleDrawerOpen),
    [idleDrawerOpen, idleRooms, liveRooms],
  );
  const targetExpandedHeightRef = useRef(targetExpandedHeight);
  targetExpandedHeightRef.current = targetExpandedHeight;

  const expandToOffice = useCallback(async () => {
    if (
      disposedRef.current ||
      localHandoffInFlightRef.current ||
      pillStateRef.current !== "idle" ||
      expandingRef.current
    ) {
      return;
    }
    const seq = ++transitionSeqRef.current;
    expandingRef.current = true;
    // Fetch fresh liveness + subagent telemetry immediately on open
    void refreshDashboard();
    try {
      await enqueuePillResize(
        EXPANDED_WIN_WIDTH,
        targetExpandedHeightRef.current,
        true,
      );
    } finally {
      if (transitionSeqRef.current === seq) {
        expandingRef.current = false;
      }
    }
    if (
      disposedRef.current ||
      transitionSeqRef.current !== seq ||
      localHandoffInFlightRef.current ||
      pillStateRef.current !== "idle"
    ) {
      return;
    }
    if (isTauriRuntime() && !document.hasFocus()) {
      void collapseToIdle();
      return;
    }
    pillStateRef.current = "expanded";
    setPillState("expanded");
  }, [collapseToIdle, enqueuePillResize, refreshDashboard]);

  // Keep expanded office window height smoothly synced as rooms or idle drawer change
  useEffect(() => {
    if (pillState !== "expanded") return;
    void enqueuePillResize(EXPANDED_WIN_WIDTH, targetExpandedHeight, true);
  }, [enqueuePillResize, pillState, targetExpandedHeight]);

  // Periodic background refresh so on-demand liveness decay (5m/60m) and subagent
  // completion stay accurate even when no parent JSONL events arrive.
  useEffect(() => {
    if (pillState === "grafting") return;
    const hasAnyRooms = officeRooms.length > 0;
    if (pillState === "idle" && !hasAnyRooms) return;
    const intervalMs = pillState === "expanded" ? 12_000 : 30_000;
    const id = window.setInterval(() => {
      if (pillStateRef.current !== "grafting") {
        void refreshDashboard();
      }
    }, intervalMs);
    return () => {
      window.clearInterval(id);
    };
  }, [officeRooms.length, pillState, refreshDashboard]);

  // Sync default secondary action with active tool & proxy state
  useEffect(() => {
    if (proxyRunning && (primaryActiveTool === "codex" || primaryActiveTool === "claude")) {
      setThirdActionMode("fold");
    } else {
      setThirdActionMode("codex");
    }
  }, [primaryActiveTool, proxyRunning]);

  const playGraftingSequence = useCallback(
    async (
      initialTokens: number,
      targetTool: ToolKind,
      runOrResult: (() => Promise<HandoffResult>) | HandoffResult,
    ) => {
      const seq = ++transitionSeqRef.current;
      jumpSeqRef.current += 1;
      expandingRef.current = false;
      clearTimers();
      setIdleDrawerOpen(false);
      pillStateRef.current = "grafting";
      setPillState("grafting");

      const safeInitial = Number.isFinite(initialTokens) && initialTokens > 0 ? initialTokens : 0;
      setGrafting({
        phase: "pruning",
        targetTool,
        displayTokens: safeInitial,
        forceKUnit: safeInitial >= 1_000,
        savedPercent: 0,
        confirmationText: "",
      });

      await enqueuePillResize(GRAFTING_WIN.width, GRAFTING_WIN.height, true);
      if (transitionSeqRef.current !== seq) return;

      let result: HandoffResult;
      try {
        result = typeof runOrResult === "function" ? await runOrResult() : runOrResult;
      } catch (err) {
        if (transitionSeqRef.current !== seq) return;
        setGrafting({
          phase: "confirmed",
          targetTool,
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

      const resolvedTool = resolveHandoffTool(result.target, targetTool);
      const prevTokens =
        Number.isFinite(result.previous_tokens) && result.previous_tokens > 0
          ? result.previous_tokens
          : 0;
      const compiledTokens =
        Number.isFinite(result.compiled_tokens) && result.compiled_tokens >= 0
          ? result.compiled_tokens
          : 0;
      const savedPct =
        prevTokens > 0
          ? result.saved_percent > 0
            ? Math.round(result.saved_percent)
            : prevTokens > compiledTokens
              ? Math.round(((prevTokens - compiledTokens) / prevTokens) * 100)
              : 0
          : 0;
      const useK = prevTokens >= 1_000 || compiledTokens >= 1_000;

      if (prevTokens > 0 && prevTokens !== safeInitial) {
        setGrafting({
          phase: "pruning",
          targetTool: resolvedTool,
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
          targetTool: resolvedTool,
          displayTokens: compiledTokens,
          forceKUnit: useK,
          savedPercent: savedPct,
          confirmationText: resolveConfirmationLabel(result),
        });
      }, 90);

      // Step 2: Subtle tactile press
      schedule(() => {
        if (transitionSeqRef.current !== seq) return;
        setGrafting((prev) => (prev ? { ...prev, phase: "press" } : prev));
      }, 640);

      // Step 3: Blur-fade confirmation + celebratory checkmark
      schedule(() => {
        if (transitionSeqRef.current !== seq) return;
        setGrafting((prev) => (prev ? { ...prev, phase: "confirmed" } : prev));
      }, 820);

      void refreshDashboard();

      // Step 4: Return smoothly to compact Floating Office Bar
      schedule(() => {
        if (transitionSeqRef.current === seq) {
          void collapseToIdle();
        }
      }, 2_450);
    },
    [clearTimers, collapseToIdle, enqueuePillResize, refreshDashboard, schedule],
  );

  playGraftingRef.current = playGraftingSequence;

  const handleHandoffAntigravity = useCallback(async () => {
    if (localHandoffInFlightRef.current || pillStateRef.current === "grafting") return;
    localHandoffInFlightRef.current = true;
    try {
      await playGraftingSequence(liveTokensRef.current, "antigravity", () =>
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

  const handleShowMainWindow = useCallback(async () => {
    if (localHandoffInFlightRef.current || pillStateRef.current === "grafting") return;
    const seq = ++jumpSeqRef.current;
    const isStillCurrent = () =>
      !disposedRef.current &&
      jumpSeqRef.current === seq &&
      !localHandoffInFlightRef.current &&
      pillStateRef.current === "expanded";
    try {
      await api.showMainWindow();
    } catch {
      // Ignore transient focus errors
    }
    if (isStillCurrent() && isTauriRuntime()) {
      await collapseToIdle();
    }
  }, [collapseToIdle]);

  const handleJumpToRoom = useCallback(
    async (room: OfficeRoomView) => {
      if (localHandoffInFlightRef.current || pillStateRef.current === "grafting") return;
      const seq = ++jumpSeqRef.current;
      const isStillCurrent = () =>
        !disposedRef.current &&
        jumpSeqRef.current === seq &&
        !localHandoffInFlightRef.current &&
        pillStateRef.current === "expanded";
      const currentDash = dashboardRef.current;

      try {
        if (room.workspace_id) {
          const needsWorkspaceSwitch =
            currentDash?.active_workspace_id !== room.workspace_id;
          if (needsWorkspaceSwitch) {
            await api.setActiveWorkspace(room.workspace_id);
            if (!isStillCurrent()) return;
          }
          const needsTopicSwitch =
            Boolean(room.topic_id) &&
            !room.topic_archived &&
            (needsWorkspaceSwitch || currentDash?.active_topic_id !== room.topic_id);
          if (needsTopicSwitch && room.topic_id) {
            await api.setActiveTopic(room.workspace_id, room.topic_id);
            if (!isStillCurrent()) return;
          }
        }
        await api.showMainWindow();
        if (!isStillCurrent()) return;
        void refreshDashboard();
        if (isTauriRuntime()) {
          await collapseToIdle();
        }
      } catch {
        if (!isStillCurrent()) return;
        void refreshDashboard();
        try {
          await api.showMainWindow();
        } catch {
          // ignore
        }
        if (isStillCurrent() && isTauriRuntime()) {
          await collapseToIdle();
        }
      }
    },
    [collapseToIdle, refreshDashboard],
  );

  const handleSecondaryAction = useCallback(
    async (explicitMode?: "codex" | "fold") => {
      if (localHandoffInFlightRef.current || pillStateRef.current === "grafting") return;
      const mode = explicitMode ?? thirdActionMode;
      if (mode === "fold") {
        if (!proxyRunning || manualFoldInFlightRef.current) return;
        manualFoldInFlightRef.current = true;
        const seq = ++jumpSeqRef.current;
        const isStillCurrent = () =>
          !disposedRef.current &&
          jumpSeqRef.current === seq &&
          !localHandoffInFlightRef.current &&
          pillStateRef.current === "expanded";
        try {
          await api.triggerManualFold();
          if (!disposedRef.current) {
            setManualFoldArmed(true);
          }
        } catch {
          // ignore
        } finally {
          manualFoldInFlightRef.current = false;
        }
        if (isStillCurrent()) {
          await collapseToIdle();
        }
        return;
      }

      localHandoffInFlightRef.current = true;
      try {
        await playGraftingSequence(liveTokensRef.current, "codex", () =>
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

  // Initial hydrate + proxy manual-fold hydration + window size sync + Tauri event subscriptions
  useEffect(() => {
    disposedRef.current = false;
    void refreshDashboard();
    void api
      .getProxyStatus()
      .then((ps) => setManualFoldArmed(ps.manual_fold_pending))
      .catch(() => {});
    void enqueuePillResize(IDLE_WIN.width, IDLE_WIN.height, true);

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
          const existingInOffice = (current?.office_rooms ?? []).some((r) =>
            r.sessions.some(
              (v) => v.session.id === snap.session_id || v.session.log_path === snap.log_path,
            ),
          );
          const activeViewNeedsHydration =
            snap.tool !== "human" &&
            (!existingActiveView ||
              !existingInOffice ||
              existingActiveView.session.workspace_id !== snap.workspace_id ||
              existingActiveView.session.topic_id !== snap.topic_id);
          const needsHydration =
            !current ||
            activeViewNeedsHydration ||
            Boolean(snap.is_live_event) ||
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
            const updatedSessionView = {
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
              sessions[idx] = updatedSessionView;
            } else {
              sessions.unshift(updatedSessionView);
            }

            const patchActiveView = (prevAv: ActiveSessionView): ActiveSessionView => {
              const bindingChanged =
                prevAv.session.workspace_id !== snap.workspace_id ||
                prevAv.session.topic_id !== snap.topic_id;
              return {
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
                liveness: snap.is_live_event ? "running" : prevAv.liveness,
                context_limit: snap.context_limit,
                usage_ratio: snap.usage_ratio,
                status: snap.status,
                model: snap.model,
                uncached_input_tokens: snap.uncached_input_tokens,
              };
            };

            let nextActiveViews = prev.active_session_views;
            if (Array.isArray(prev.active_session_views)) {
              const avIdx = prev.active_session_views.findIndex(
                (v) => v.session.id === snap.session_id || v.session.log_path === snap.log_path,
              );
              if (avIdx >= 0) {
                nextActiveViews = [...prev.active_session_views];
                nextActiveViews[avIdx] = patchActiveView(prev.active_session_views[avIdx]);
              }
            }

            let nextOfficeRooms = prev.office_rooms;
            if (Array.isArray(prev.office_rooms)) {
              nextOfficeRooms = prev.office_rooms.map((room) => {
                const sIdx = room.sessions.findIndex(
                  (v) =>
                    v.session.id === snap.session_id || v.session.log_path === snap.log_path,
                );
                if (sIdx < 0) return room;
                const nextSessions = [...room.sessions];
                nextSessions[sIdx] = patchActiveView(room.sessions[sIdx]);
                const nextLiveness: SessionLiveness =
                  snap.is_live_event || room.liveness === "running"
                    ? "running"
                    : room.liveness;
                return {
                  ...room,
                  liveness: nextLiveness,
                  sessions: nextSessions,
                };
              });
            }

            return {
              ...prev,
              sessions,
              active_session_views: nextActiveViews,
              office_rooms: nextOfficeRooms,
            };
          });

          if (needsHydration) {
            void refreshDashboard();
          }
        });

        await register(GRAFT_EVENTS.GRAPH_UPDATED, (_ev: GraphUpdatedEvent) => {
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
          if (ev.type === "stopped" || (ev.type === "request_recorded" && ev.point.folded)) {
            setManualFoldArmed(false);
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
              return {
                ...prev,
                proxy_telemetry: { ...prev.proxy_telemetry, running: false, bind_addr: ev.bind_addr },
              };
            }
            if (ev.type === "request_recorded") {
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
          const prevLang = dashboardRef.current?.settings.display_language ?? null;
          const nextLang = settings.display_language ?? null;
          setDashboard((prev) => (prev ? { ...prev, settings } : prev));
          if (prevLang !== nextLang) {
            void refreshDashboard();
          }
        });

        await register(GRAFT_EVENTS.HANDOFF_RESULT, (res: HandoffResult) => {
          void refreshDashboard();
          if (!localHandoffInFlightRef.current && playGraftingRef.current) {
            const targetTool = resolveHandoffTool(res.target, primaryToolRef.current);
            void playGraftingRef.current(res.previous_tokens || 0, targetTool, res);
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
      disposedRef.current = true;
      expandingRef.current = false;
      manualFoldInFlightRef.current = false;
      transitionSeqRef.current += 1;
      jumpSeqRef.current += 1;
      refreshSeqRef.current += 1;
      resizeSeqRef.current += 1;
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
  }, [clearTimers, enqueuePillResize, refreshDashboard]);

  // Clear any dangling Idle drag ref if pointer is released outside window or window blurs,
  // and cancel any in-flight Tauri expansion if focus is lost mid-resize.
  useEffect(() => {
    if (pillState !== "idle") {
      pointerStartRef.current = null;
      return;
    }
    const clearPointer = () => {
      pointerStartRef.current = null;
    };
    const onIdleBlur = () => {
      pointerStartRef.current = null;
      if (
        (expandingRef.current || pillStateRef.current === "expanded") &&
        isTauriRuntime() &&
        !localHandoffInFlightRef.current &&
        pillStateRef.current !== "grafting"
      ) {
        void collapseToIdle();
      }
    };
    window.addEventListener("pointerup", clearPointer);
    window.addEventListener("pointercancel", clearPointer);
    window.addEventListener("blur", onIdleBlur);
    return () => {
      window.removeEventListener("pointerup", clearPointer);
      window.removeEventListener("pointercancel", clearPointer);
      window.removeEventListener("blur", onIdleBlur);
    };
  }, [collapseToIdle, pillState]);

  // Collapse office on outside blur (Tauri runtime) and Escape / G keyboard navigation
  useEffect(() => {
    if (pillState !== "expanded") return;
    if (isTauriRuntime() && !document.hasFocus() && !localHandoffInFlightRef.current) {
      void collapseToIdle();
      return;
    }

    const onBlur = () => {
      if (localHandoffInFlightRef.current || pillStateRef.current !== "expanded") return;
      if (isTauriRuntime()) {
        void collapseToIdle();
      }
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        void collapseToIdle();
      } else if ((e.key === "g" || e.key === "G") && !e.metaKey && !e.ctrlKey && !e.altKey) {
        e.preventDefault();
        void handleShowMainWindow();
      }
    };

    window.addEventListener("blur", onBlur);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("blur", onBlur);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [collapseToIdle, handleShowMainWindow, pillState]);

  // Pointer drag vs click disambiguation on Compact Floating Office Bar
  const handleIdlePointerDown = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (e.button !== 0) return;
    pointerStartRef.current = {
      pointerId: e.pointerId,
      x: e.clientX,
      y: e.clientY,
      dragged: false,
    };
  };

  const handleIdlePointerMove = (e: React.PointerEvent<HTMLButtonElement>) => {
    const start = pointerStartRef.current;
    if (!start || start.pointerId !== e.pointerId) return;
    if ((e.buttons & 1) === 0) {
      pointerStartRef.current = null;
      return;
    }
    if (start.dragged) return;
    const dx = e.clientX - start.x;
    const dy = e.clientY - start.y;
    if (Math.hypot(dx, dy) > 3) {
      start.dragged = true;
      pointerStartRef.current = null;
      void api.startWindowDragging();
    }
  };

  const handleIdlePointerLeave = (e: React.PointerEvent<HTMLButtonElement>) => {
    const start = pointerStartRef.current;
    if (!start || start.pointerId !== e.pointerId) return;
    pointerStartRef.current = null;
    if (
      (e.buttons & 1) === 1 &&
      !start.dragged &&
      Math.hypot(e.clientX - start.x, e.clientY - start.y) > 3
    ) {
      start.dragged = true;
      void api.startWindowDragging();
    }
  };

  const handleIdlePointerUp = (e: React.PointerEvent<HTMLButtonElement>) => {
    const start = pointerStartRef.current;
    if (!start || start.pointerId !== e.pointerId) return;
    pointerStartRef.current = null;
    if (e.button === 0 && !start.dragged) {
      void expandToOffice();
    }
  };

  const handleIdleClick = (e: React.MouseEvent<HTMLButtonElement>) => {
    // Support native keyboard activation (Enter/Space), VoiceOver AXPress, Switch Control,
    // and programmatic `.click()` (`detail === 0`) without duplicating mouse pointer clicks.
    if (e.detail === 0) {
      void expandToOffice();
    }
  };

  const graftingCompact = grafting
    ? toCompactTokenParts(grafting.displayTokens, grafting.forceKUnit)
    : null;
  const isBrowser = !isTauriRuntime();
  const foldDisabled = thirdActionMode === "fold" && !proxyRunning;

  // Compact Bar Line 1 text
  const compactHeadline = isBloated
    ? `需无损换窗 · ${bloatedPct}%`
    : liveRoomCount === 1
      ? liveRooms[0].topic_title || "1 话题进行中"
      : liveRoomCount > 1
        ? `${liveRoomCount} 话题进行中`
        : "办公室待命中";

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
            borderRadius: pillState === "expanded" ? 16 : 999,
          }}
          className={`relative overflow-hidden border bg-white/[0.92] text-[#111113] shadow-[0_4px_18px_rgba(15,23,42,0.11)] backdrop-blur-2xl dark:bg-[#16171C]/[0.94] dark:text-[#F5F5F7] dark:shadow-[0_6px_22px_rgba(0,0,0,0.52)] ${
            isBloated && pillState === "idle"
              ? "border-amber-500/55 dark:border-amber-400/50"
              : "border-black/[0.11] dark:border-white/[0.14]"
          }`}
        >
          <AnimatePresence mode="popLayout" initial={false}>
            {/* ============================================================== */}
            {/* STATE 1 — COMPACT FLOATING OFFICE BAR (188×48 win, 178×38 pill)*/}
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
                onPointerLeave={handleIdlePointerLeave}
                onPointerUp={handleIdlePointerUp}
                onPointerCancel={() => {
                  pointerStartRef.current = null;
                }}
                onClick={handleIdleClick}
                title="点击展开悬浮 AI 办公室 · 拖拽移动"
                className="flex h-[38px] w-[178px] cursor-pointer items-center gap-1.5 rounded-full px-1.5 text-left outline-none transition-colors hover:bg-black/[0.035] focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-indigo-500/60 active:scale-[0.98] dark:hover:bg-white/[0.045] dark:focus-visible:ring-indigo-400/65"
              >
                {/* Left: Live Mini Cartoon Cast Cluster + Subagent Bouncing Pips */}
                <div className="relative flex shrink-0 items-center">
                  {compactCast.length > 0 ? (
                    <div className="flex items-center">
                      {compactCast.map((sv, idx) => (
                        <div
                          key={sv.session.id}
                          style={{ zIndex: 3 - idx }}
                          className={`relative flex h-[23px] w-[23px] items-center justify-center rounded-full border border-white bg-neutral-100/95 shadow-xs dark:border-[#16171C] dark:bg-[#232632] ${
                            idx > 0 ? "-ml-3" : ""
                          }`}
                        >
                          <ToolCartoonAvatar
                            tool={sv.session.tool}
                            liveness={sv.liveness ?? "running"}
                            bloated={
                              sv.session.is_active &&
                              (sv.liveness ?? "running") !== "idle" &&
                              isSessionBloated(sv, bloatThreshold)
                            }
                            size={20}
                            compact
                            animDelayMs={idx * 220}
                          />
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="flex h-[24px] w-[24px] items-center justify-center rounded-full border border-black/[0.08] bg-indigo-50/80 dark:border-white/[0.1] dark:bg-indigo-950/50">
                      <ToolCartoonAvatar
                        tool="antigravity"
                        liveness="idle"
                        size={20}
                        compact
                      />
                    </div>
                  )}

                  {/* Animated bouncing mini-bot pips when subagents are working */}
                  {liveSubagentCount > 0 && (
                    <span
                      aria-label={`${liveSubagentCount} 个子 Agent 运行中`}
                      className="absolute -right-0.5 -bottom-0.5 z-10 flex items-center gap-[1.5px] rounded-full border border-white bg-emerald-500 px-[3px] py-[1px] shadow-xs dark:border-[#16171C]"
                    >
                      <span className="office-minibot-pip h-[3px] w-[3px] rounded-full bg-white" />
                      {liveSubagentCount > 1 && (
                        <span
                          className="office-minibot-pip h-[3px] w-[3px] rounded-full bg-amber-200"
                          style={{ animationDelay: "180ms" }}
                        />
                      )}
                    </span>
                  )}
                </div>

                {/* Right: Crisp 2-Line Office Telemetry Readout */}
                <div className="flex min-w-0 flex-1 flex-col justify-center gap-[1px]">
                  <div className="flex items-center gap-1">
                    {isBloated ? (
                      <span className="h-[5px] w-[5px] shrink-0 rounded-full bg-amber-500 dark:bg-amber-400" />
                    ) : runningRoomCount > 0 ? (
                      <span className="relative flex h-[5px] w-[5px] shrink-0">
                        <span className="office-live-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400" />
                        <span className="relative inline-flex h-[5px] w-[5px] rounded-full bg-emerald-500" />
                      </span>
                    ) : null}
                    <span
                      className={`truncate text-[10px] font-semibold leading-tight tracking-[-0.02em] tabular-nums ${
                        isBloated
                          ? "text-amber-700 dark:text-amber-300"
                          : "text-neutral-900 dark:text-neutral-100"
                      }`}
                    >
                      {compactHeadline}
                    </span>
                  </div>

                  <div className="flex items-center gap-[3px] font-mono text-[8.5px] leading-tight tracking-[-0.03em] tabular-nums text-neutral-500 dark:text-neutral-400">
                    <span className="shrink-0 font-medium text-neutral-700 dark:text-neutral-300">
                      {liveMainCount} AI
                    </span>
                    {liveSubagentCount > 0 && (
                      <span className="shrink-0 font-medium text-emerald-700 dark:text-emerald-300">
                        ·+{liveSubagentCount}子
                      </span>
                    )}
                    <span className="opacity-45">·</span>
                    <span className="shrink-0 font-medium text-neutral-700 dark:text-neutral-200">
                      <NumberFlow
                        value={liveParts.value}
                        suffix={liveParts.suffix}
                        format={{
                          minimumFractionDigits: liveParts.fractionDigits,
                          maximumFractionDigits: liveParts.fractionDigits,
                        }}
                      />
                    </span>
                  </div>
                </div>
              </motion.button>
            )}

            {/* ============================================================== */}
            {/* STATE 2 — EXPANDED FLOATING AI OFFICE (352 × [300..388] win)   */}
            {/* ============================================================== */}
            {pillState === "expanded" && (
              <motion.div
                key="expanded"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.14 }}
                style={{ height: targetExpandedHeight - 10 }}
                className="flex w-[342px] flex-col"
              >
                {/* Office Header (deep drag region on background, interactive controls excluded) */}
                <div
                  data-tauri-drag-region="deep"
                  className="flex shrink-0 items-center justify-between gap-2 border-b border-black/[0.08] px-3 py-2 dark:border-white/[0.1]"
                >
                  <div className="flex min-w-0 flex-col gap-0.5">
                    <div className="flex items-center gap-1.5">
                      <span className="relative flex h-2 w-2 shrink-0 items-center justify-center">
                        {runningRoomCount > 0 && (
                          <span className="office-live-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400" />
                        )}
                        <span
                          className={`relative inline-flex h-1.5 w-1.5 rounded-full ${
                            runningRoomCount > 0
                              ? "bg-emerald-500"
                              : liveRoomCount > 0
                                ? "bg-sky-500"
                                : "bg-neutral-400"
                          }`}
                        />
                      </span>
                      <span className="text-[12px] font-semibold tracking-tight text-neutral-900 dark:text-neutral-50">
                        悬浮办公室
                      </span>
                      {isBloated && (
                        <span className="rounded-full border border-amber-500/35 bg-amber-500/12 px-1.5 py-[0.5px] font-mono text-[9px] font-semibold tabular-nums text-amber-700 dark:border-amber-400/35 dark:text-amber-300">
                          {bloatedPct}%
                        </span>
                      )}
                    </div>
                    <div className="truncate font-mono text-[9.5px] tabular-nums text-neutral-500 dark:text-neutral-400">
                      {liveRoomCount} 话题 · {liveMainCount} AI · {liveSubagentCount} 子Agent
                    </div>
                  </div>

                  <div
                    data-tauri-drag-region="false"
                    className="flex shrink-0 items-center gap-1"
                  >
                    <button
                      type="button"
                      onClick={() => void handleShowMainWindow()}
                      className="flex items-center gap-1 rounded-md border border-black/[0.09] bg-black/[0.03] px-2 py-1 text-[10.5px] font-medium text-neutral-700 transition-colors hover:bg-black/[0.07] hover:text-neutral-950 active:scale-[0.97] dark:border-white/[0.12] dark:bg-white/[0.06] dark:text-neutral-100 dark:hover:bg-white/[0.12] dark:hover:text-white"
                      title="聚焦主推理面板 (G)"
                    >
                      <PanelRightOpen className="h-3 w-3 opacity-80" strokeWidth={1.6} />
                      <span>打开主窗</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => void collapseToIdle()}
                      aria-label="收起悬浮办公室"
                      title="收起 (Esc)"
                      className="flex h-6 w-6 items-center justify-center rounded-md text-neutral-400 transition-colors hover:bg-black/[0.06] hover:text-neutral-900 dark:hover:bg-white/[0.09] dark:hover:text-neutral-100"
                    >
                      <X className="h-3.5 w-3.5" strokeWidth={1.6} />
                    </button>
                  </div>
                </div>

                {/* Mouse-Wheel Scrollable Cartoon Office Floor */}
                <div className="graft-scroll flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto overscroll-contain px-2.5 py-2">
                  {liveRooms.length === 0 ? (
                    <EmptyOfficeScene />
                  ) : (
                    liveRooms.map((room) => {
                      const displaySessions = getRoomDisplaySessions(room);
                      const isShared = displaySessions.length >= 2;
                      const goalText = room.goal_summary?.trim() || null;
                      const workText = room.active_work_summary?.trim() || null;
                      const showDistinctWork = Boolean(workText && workText !== goalText);
                      const roomTooltip = [
                        `${room.workspace_name} · ${room.topic_title}`,
                        goalText ? `目标: ${goalText}` : null,
                        workText ? `当前: ${workText}` : null,
                        "点击在主窗中定位该话题",
                      ]
                        .filter(Boolean)
                        .join("\n");

                      return (
                        <section
                          key={room.room_key}
                          className={`flex flex-col gap-1.5 rounded-xl border p-2 transition-colors ${
                            room.is_focused
                              ? "border-indigo-500/35 bg-indigo-500/[0.035] dark:border-indigo-400/35 dark:bg-indigo-400/[0.05]"
                              : "border-black/[0.08] bg-black/[0.015] dark:border-white/[0.1] dark:bg-white/[0.025]"
                          }`}
                        >
                          {/* Clickable Room Header -> Jump Main Window to (workspace_id, topic_id) */}
                          <button
                            type="button"
                            onClick={() => void handleJumpToRoom(room)}
                            title={roomTooltip}
                            className="group flex w-full flex-col gap-1 rounded-md px-0.5 py-0.5 text-left transition-colors hover:bg-black/[0.04] dark:hover:bg-white/[0.05]"
                          >
                            <div className="flex w-full items-center justify-between gap-1.5">
                              <span className="max-w-[118px] truncate rounded bg-black/[0.055] px-1.5 py-[0.5px] font-mono text-[9px] font-medium text-neutral-600 dark:bg-white/[0.08] dark:text-neutral-300">
                                {room.workspace_name}
                              </span>

                              <div className="flex shrink-0 items-center gap-1">
                                {isShared ? (
                                  <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/30 bg-amber-500/12 px-1.5 py-[1px] font-mono text-[9px] font-semibold tabular-nums text-amber-800 dark:border-amber-400/30 dark:bg-amber-400/15 dark:text-amber-200">
                                    <Users className="h-2.5 w-2.5" strokeWidth={1.7} />
                                    <span>圆桌讨论 · {displaySessions.length} AI</span>
                                  </span>
                                ) : (
                                  <span
                                    className={`inline-flex items-center gap-1 rounded-full px-1.5 py-[1px] font-mono text-[9px] font-medium ${
                                      room.liveness === "running"
                                        ? "bg-emerald-500/12 text-emerald-700 dark:bg-emerald-400/15 dark:text-emerald-300"
                                        : "bg-sky-500/12 text-sky-700 dark:bg-sky-400/15 dark:text-sky-300"
                                    }`}
                                  >
                                    <span
                                      className={`h-1.5 w-1.5 rounded-full ${
                                        room.liveness === "running"
                                          ? "bg-emerald-500"
                                          : "bg-sky-500"
                                      }`}
                                    />
                                    <span>{livenessLabel(room.liveness)}</span>
                                  </span>
                                )}

                                {room.is_focused && (
                                  <span className="rounded-full bg-indigo-600 px-1.5 py-[1px] text-[8.5px] font-semibold text-white dark:bg-indigo-500">
                                    当前聚焦
                                  </span>
                                )}
                              </div>
                            </div>

                            <div className="truncate text-[11.5px] font-semibold tracking-tight text-neutral-900 group-hover:text-indigo-700 dark:text-neutral-50 dark:group-hover:text-indigo-300">
                              {room.topic_title}
                            </div>
                          </button>

                          {/* Goal / Current Work Strip */}
                          {(goalText || workText) && (
                            <div
                              title={[
                                goalText ? `目标: ${goalText}` : null,
                                workText ? `当前: ${workText}` : null,
                              ]
                                .filter(Boolean)
                                .join("\n")}
                              className="flex flex-col gap-0.5 rounded-md bg-black/[0.03] px-2 py-1 text-[10px] leading-tight dark:bg-white/[0.04]"
                            >
                              {goalText ? (
                                <div className="truncate text-neutral-700 dark:text-neutral-200">
                                  <span className="mr-1 font-semibold text-indigo-700 dark:text-indigo-300">
                                    目标:
                                  </span>
                                  <span>{goalText}</span>
                                </div>
                              ) : (
                                <div className="truncate text-neutral-700 dark:text-neutral-200">
                                  <span className="mr-1 font-semibold text-emerald-700 dark:text-emerald-300">
                                    当前:
                                  </span>
                                  <span>{workText}</span>
                                </div>
                              )}
                              {goalText && showDistinctWork && (
                                <div className="truncate text-[9.5px] text-neutral-500 dark:text-neutral-400">
                                  <span className="mr-1 font-medium text-emerald-700 dark:text-emerald-300">
                                    当前:
                                  </span>
                                  <span>{workText}</span>
                                </div>
                              )}
                            </div>
                          )}

                          {/* Cartoon Desk / Round-Table Stage + Dispatched Subagent Helper Bay */}
                          <OfficeRoomStage room={room} bloatThreshold={bloatThreshold} />
                        </section>
                      );
                    })
                  )}

                  {/* Collapsible Idle Rooms Bottom Strip (collapsed by default) */}
                  {idleRooms.length > 0 && (
                    <div className="rounded-xl border border-black/[0.07] bg-black/[0.015] dark:border-white/[0.09] dark:bg-white/[0.02]">
                      <button
                        type="button"
                        onClick={() => setIdleDrawerOpen((open) => !open)}
                        className="flex w-full items-center justify-between px-2.5 py-1.5 text-[10.5px] font-medium text-neutral-500 transition-colors hover:text-neutral-800 dark:text-neutral-400 dark:hover:text-neutral-200"
                      >
                        <span className="flex items-center gap-1.5">
                          {idleDrawerOpen ? (
                            <ChevronDown className="h-3 w-3 opacity-75" strokeWidth={1.6} />
                          ) : (
                            <ChevronRight className="h-3 w-3 opacity-75" strokeWidth={1.6} />
                          )}
                          <span>休眠工位 · {idleRooms.length}</span>
                        </span>
                        <span className="font-mono text-[9.5px] opacity-70">
                          {idleDrawerOpen ? "收起" : "超过 60 分钟"}
                        </span>
                      </button>

                      {idleDrawerOpen && (
                        <div className="flex flex-col gap-1 border-t border-black/[0.06] px-2 py-1.5 dark:border-white/[0.08]">
                          {idleRooms.map((room) => {
                            const firstTool = room.sessions[0]?.session.tool ?? "antigravity";
                            return (
                              <button
                                key={room.room_key}
                                type="button"
                                onClick={() => void handleJumpToRoom(room)}
                                className="flex w-full items-center gap-2 rounded-lg border border-black/[0.05] bg-white/70 px-2 py-1.5 text-left opacity-80 transition-all hover:opacity-100 dark:border-white/[0.07] dark:bg-[#1E2028]/70"
                              >
                                <ToolCartoonAvatar
                                  tool={firstTool}
                                  liveness="idle"
                                  size={26}
                                  compact
                                  className="shrink-0"
                                />
                                <div className="flex min-w-0 flex-1 flex-col">
                                  <span className="truncate text-[10.5px] font-medium text-neutral-700 dark:text-neutral-200">
                                    {room.workspace_name} · {room.topic_title}
                                  </span>
                                  {room.goal_summary && (
                                    <span className="truncate text-[9.5px] text-neutral-500 dark:text-neutral-400">
                                      {room.goal_summary}
                                    </span>
                                  )}
                                </div>
                                <span className="shrink-0 rounded bg-black/[0.05] px-1 py-[1px] font-mono text-[8.5px] text-neutral-500 dark:bg-white/[0.08] dark:text-neutral-400">
                                  {toolBadge(firstTool)}
                                </span>
                              </button>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  )}
                </div>

                {/* Pinned Bottom Core Anti-Compaction Action Dock (never scrolls away) */}
                <div className="flex shrink-0 items-center gap-2 border-t border-black/[0.08] bg-white/60 px-2.5 py-2 dark:border-white/[0.1] dark:bg-[#121318]/75">
                  {/* Primary: Lossless New Window */}
                  <button
                    type="button"
                    onClick={() => void handleHandoffAntigravity()}
                    className={`flex h-[30px] flex-1 items-center justify-center gap-1.5 rounded-lg px-3 text-[11.5px] font-semibold transition-all active:scale-[0.97] ${
                      isBloated
                        ? "bg-amber-600 text-white shadow-xs hover:bg-amber-700 dark:bg-amber-500 dark:text-neutral-950 dark:hover:bg-amber-400"
                        : "bg-neutral-900 text-white shadow-xs hover:bg-neutral-800 dark:bg-neutral-100 dark:text-neutral-950 dark:hover:bg-white"
                    }`}
                    title="编译确定性简报并在 Antigravity 无损开新窗"
                  >
                    <ArrowUpRight className="h-3.5 w-3.5 shrink-0" strokeWidth={1.8} />
                    <span className="truncate">无损新窗</span>
                  </button>

                  {/* Secondary: Handoff Codex / Manual Sawtooth Fold (context-aware + quick switch) */}
                  <div className="flex h-[30px] shrink-0 items-center overflow-hidden rounded-lg border border-black/[0.1] bg-white/85 dark:border-white/[0.13] dark:bg-white/[0.06]">
                    <button
                      type="button"
                      disabled={foldDisabled}
                      onClick={() => void handleSecondaryAction()}
                      title={
                        foldDisabled
                          ? "本地锯齿代理未运行"
                          : thirdActionMode === "fold"
                            ? "下一次代理请求立即执行锯齿折叠"
                            : "复制简报交接至 Codex"
                      }
                      className="flex h-full items-center gap-1.5 px-2.5 text-[11px] font-medium text-neutral-800 transition-colors hover:bg-black/[0.05] active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40 dark:text-neutral-100 dark:hover:bg-white/[0.08]"
                    >
                      {thirdActionMode === "fold" ? (
                        <FoldVertical className="h-3.5 w-3.5 shrink-0 opacity-80" strokeWidth={1.6} />
                      ) : (
                        <SendHorizontal className="h-3.5 w-3.5 shrink-0 opacity-80" strokeWidth={1.6} />
                      )}
                      <span>
                        {thirdActionMode === "fold"
                          ? manualFoldArmed && proxyRunning
                            ? "待折叠"
                            : "手动折叠"
                          : "交接 Codex"}
                      </span>
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setThirdActionMode((m) => (m === "codex" ? "fold" : "codex"))
                      }
                      title={
                        thirdActionMode === "codex"
                          ? "切换为手动锯齿折叠"
                          : "切换为交接 Codex"
                      }
                      className="flex h-full items-center border-l border-black/[0.08] px-2 font-mono text-[9.5px] text-neutral-500 transition-colors hover:bg-black/[0.06] hover:text-neutral-900 dark:border-white/[0.1] dark:text-neutral-400 dark:hover:bg-white/[0.09] dark:hover:text-neutral-100"
                    >
                      {thirdActionMode === "codex" ? "折叠" : "CDX"}
                    </button>
                  </div>
                </div>
              </motion.div>
            )}

            {/* ============================================================== */}
            {/* STATE 3 — GRAFTING HANDOFF TOAST (256×52 win, 246×42 inner)    */}
            {/* ============================================================== */}
            {pillState === "grafting" && grafting && (
              <motion.div
                key="grafting"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.12 }}
                className="flex h-[42px] w-[246px] items-center justify-between gap-2 px-2.5"
              >
                <GraftingCourierSprite
                  tool={grafting.targetTool}
                  phase={grafting.phase}
                  isError={grafting.isError}
                />

                <div className="flex min-w-0 flex-1 items-center justify-end overflow-hidden">
                  <AnimatePresence mode="wait" initial={false}>
                    {grafting.phase !== "confirmed" && graftingCompact ? (
                      <motion.div
                        key="rolling"
                        initial={BLUR_SWAP_INITIAL}
                        animate={BLUR_SWAP_ANIMATE}
                        exit={BLUR_SWAP_EXIT}
                        transition={BLUR_SWAP_TRANSITION}
                        className="flex items-center gap-1.5 font-mono text-[11.5px] font-semibold tabular-nums"
                      >
                        <span className="text-[10.5px] font-normal text-neutral-500 dark:text-neutral-400">
                          无损蒸馏
                        </span>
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
                          <span className="rounded bg-emerald-500/15 px-1 py-[0.5px] text-[10px] text-emerald-700 dark:text-emerald-300">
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
                        className={`truncate text-[11.5px] font-semibold tracking-tight ${
                          grafting.isError
                            ? "text-rose-700 dark:text-rose-400"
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
