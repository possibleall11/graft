import NumberFlow from "@number-flow/react";
import {
  ArrowUpRight,
  ChevronDown,
  ChevronRight,
  FoldVertical,
  LayoutGrid,
  Maximize2,
  Minimize2,
  PanelRightOpen,
  PictureInPicture2,
  SendHorizontal,
  Users,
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
  PetAllHandsScene,
  ToolCartoonAvatar,
  getRoomDisplaySessions,
  livenessLabel,
} from "./CartoonOfficeSprites";

type PillState = "pet" | "office" | "capsule" | "grafting";
type RestingMode = "pet" | "capsule";
type GraftingPhase = "pruning" | "press" | "confirmed";
type PetViewSelection =
  | { kind: "auto" }
  | { kind: "all_hands" }
  | { kind: "room"; roomKey: string };
type ResolvedPetView =
  | { kind: "empty" }
  | { kind: "all_hands" }
  | { kind: "room"; room: OfficeRoomView };

interface PetWindowSize {
  width: number;
  height: number;
}

interface GraftingSession {
  phase: GraftingPhase;
  targetTool: ToolKind;
  displayTokens: number;
  forceKUnit: boolean;
  savedPercent: number;
  confirmationText: string;
  isError?: boolean;
}

const RESTING_MODE_STORAGE_KEY = "graft.office.restingMode";

// Adaptive window dimensions give crisp outer margin (`10px` total) without clipping:
// - Pre-hydration default: `280 × 204` (matches `tauri.conf.json`)
// - Empty / 1-AI solo desk: `280 × 188..232`
// - 2–3 AI Round Table: `304 × 210..236`
// - 4–6 AI Full-Team Round Table: `352 × 218..244`
// - `全员` All-Hands borderless floor: `348 × 214` (2 rooms) / `368 × 256` (3–4 rooms)
// - Full Office: `352 × 300..396`
// - Minimized Capsule: `188 × 48`
// - Grafting Toast: `256 × 52`
const PET_DEFAULT_SIZE: PetWindowSize = { width: 280, height: 204 };

const OFFICE_WIN_WIDTH = 352;
const OFFICE_MIN_HEIGHT = 300;
const OFFICE_MAX_HEIGHT = 396;

const CAPSULE_WIN = { width: 188, height: 48 };
const GRAFTING_WIN = { width: 256, height: 52 };

function readStoredRestingMode(): RestingMode {
  try {
    const raw = window.localStorage.getItem(RESTING_MODE_STORAGE_KEY);
    return raw === "capsule" ? "capsule" : "pet";
  } catch {
    return "pet";
  }
}

function writeStoredRestingMode(mode: RestingMode): void {
  try {
    window.localStorage.setItem(RESTING_MODE_STORAGE_KEY, mode);
  } catch {
    // Ignore storage errors in restricted webview contexts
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
 * Picks up to 3 active sessions for the Minimized Capsule avatar cluster.
 * Prioritizes currently live (`liveness !== "idle"`) sessions and distinct AI tools
 * (`AGY`/`CDX`/`CLD`) first so the user immediately sees the full multi-AI cast.
 */
function selectCompactCast(liveRooms: OfficeRoomView[]): ActiveSessionView[] {
  const liveFirst: ActiveSessionView[] = [];
  const standby: ActiveSessionView[] = [];
  for (const room of liveRooms) {
    for (const sv of getRoomDisplaySessions(room)) {
      if ((sv.liveness ?? room.liveness) !== "idle") {
        liveFirst.push(sv);
      } else {
        standby.push(sv);
      }
    }
  }
  const ordered = [...liveFirst, ...standby];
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

function computePetSize(
  hydrated: boolean,
  liveRooms: OfficeRoomView[],
  resolvedPetView: ResolvedPetView,
): PetWindowSize {
  if (!hydrated) return PET_DEFAULT_SIZE;
  if (liveRooms.length === 0 || resolvedPetView.kind === "empty") {
    return { width: 280, height: 188 };
  }
  if (resolvedPetView.kind === "all_hands") {
    return liveRooms.length <= 2
      ? { width: 348, height: 214 }
      : { width: 368, height: 256 };
  }
  const room = resolvedPetView.room;
  const sessionCount = getRoomDisplaySessions(room).length;
  const hasSubagents = room.subagents.length > 0;
  if (sessionCount >= 4) {
    return { width: 352, height: hasSubagents ? 244 : 218 };
  }
  if (sessionCount >= 2) {
    return { width: 304, height: hasSubagents ? 236 : 210 };
  }
  return { width: 280, height: hasSubagents ? 232 : 204 };
}

function computeOfficeHeight(
  liveRooms: OfficeRoomView[],
  idleRooms: OfficeRoomView[],
  idleDrawerOpen: boolean,
): number {
  if (liveRooms.length === 0) {
    const base = idleRooms.length > 0 && idleDrawerOpen ? 356 : OFFICE_MIN_HEIGHT;
    return Math.max(OFFICE_MIN_HEIGHT, Math.min(OFFICE_MAX_HEIGHT, base));
  }

  // Header (~50) + pinned bottom action dock (~44) + outer padding & spacing (~24)
  let estimate = 118;
  for (const room of liveRooms) {
    const isRoundTable = getRoomDisplaySessions(room).length >= 2;
    estimate += isRoundTable ? 174 : 132;
    if (room.goal_summary || room.active_work_summary) {
      estimate +=
        room.goal_summary &&
        room.active_work_summary &&
        room.goal_summary !== room.active_work_summary
          ? 30
          : 18;
    }
    if (room.subagents.length > 0) {
      estimate += 26 + Math.min(room.subagents.length, 3) * 32;
    }
    estimate += 8;
  }
  if (idleRooms.length > 0) {
    estimate += idleDrawerOpen ? 116 : 36;
  }

  return Math.max(OFFICE_MIN_HEIGHT, Math.min(OFFICE_MAX_HEIGHT, Math.round(estimate)));
}

export function DynamicMicroPill() {
  const [dashboard, setDashboard] = useState<DashboardState | null>(null);
  const [restingMode, setRestingMode] = useState<RestingMode>(() => readStoredRestingMode());
  const [pillState, setPillState] = useState<PillState>(restingMode);
  const [petViewSelection, setPetViewSelection] = useState<PetViewSelection>({
    kind: "auto",
  });
  const [petHovered, setPetHovered] = useState(false);
  const [petFocusWithin, setPetFocusWithin] = useState(false);
  const [petDragging, setPetDragging] = useState(false);
  const [idleDrawerOpen, setIdleDrawerOpen] = useState(false);
  const [thirdActionMode, setThirdActionMode] = useState<"codex" | "fold">("codex");
  const [grafting, setGrafting] = useState<GraftingSession | null>(null);
  const [manualFoldArmed, setManualFoldArmed] = useState(false);

  const timersRef = useRef<number[]>([]);
  const dashboardRef = useRef<DashboardState | null>(null);
  const refreshSeqRef = useRef<number>(0);
  const restingModeRef = useRef<RestingMode>(restingMode);
  const pillStateRef = useRef<PillState>(pillState);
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

  const capsulePointerStartRef = useRef<{
    pointerId: number;
    x: number;
    y: number;
    dragged: boolean;
  } | null>(null);
  const petPointerStartRef = useRef<{
    pointerId: number;
    x: number;
    y: number;
    dragged: boolean;
    action: "drag-only" | "jump" | { kind: "jump-room"; room: OfficeRoomView };
  } | null>(null);
  const suppressPetClickUntilRef = useRef<number>(0);
  const petRootRef = useRef<HTMLDivElement | null>(null);
  const petDraggingRef = useRef<boolean>(false);
  const roomTabsRef = useRef<HTMLDivElement | null>(null);
  const prevActualFocusedRoomKeyRef = useRef<string | null>(null);
  const hasHydratedFocusRef = useRef<boolean>(false);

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
  restingModeRef.current = restingMode;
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
  const liveSessionCount = useMemo(
    () => liveRooms.reduce((sum, r) => sum + getRoomDisplaySessions(r).length, 0),
    [liveRooms],
  );
  const liveActiveSubagentCount = useMemo(
    () => liveRooms.reduce((sum, r) => sum + r.active_subagent_count, 0),
    [liveRooms],
  );
  const liveVisibleSubagentCount = useMemo(
    () => liveRooms.reduce((sum, r) => sum + r.subagents.length, 0),
    [liveRooms],
  );
  const liveCompletedSubagentCount = Math.max(
    0,
    liveVisibleSubagentCount - liveActiveSubagentCount,
  );
  const subagentSummaryHint =
    liveActiveSubagentCount > 0 && liveCompletedSubagentCount > 0
      ? `${liveActiveSubagentCount} 活跃 · ${liveCompletedSubagentCount} 刚完成`
      : liveActiveSubagentCount > 0
        ? `${liveActiveSubagentCount} 活跃子Agent`
        : liveCompletedSubagentCount > 0
          ? `${liveCompletedSubagentCount} 刚完成子Agent`
          : "";

  const compactCast = useMemo(() => selectCompactCast(liveRooms), [liveRooms]);

  const actualFocusedLiveRoomKey = useMemo<string | null>(
    () => liveRooms.find((r) => r.is_focused)?.room_key ?? null,
    [liveRooms],
  );

  const focusedLiveRoom = useMemo<OfficeRoomView | null>(
    () => liveRooms.find((r) => r.is_focused) ?? liveRooms[0] ?? null,
    [liveRooms],
  );

  const resolvedPetView = useMemo<ResolvedPetView>(() => {
    if (liveRooms.length === 0) return { kind: "empty" };
    if (liveRooms.length === 1) return { kind: "room", room: liveRooms[0] };

    if (petViewSelection.kind === "all_hands") {
      return { kind: "all_hands" };
    }
    if (petViewSelection.kind === "room") {
      const matched = liveRooms.find((r) => r.room_key === petViewSelection.roomKey);
      if (matched) return { kind: "room", room: matched };
    }

    // Smart Default View when user has not pinned a specific tab (`"auto"`):
    // - If focused Goal already has >= 2 participating sessions OR >= 1 subagent -> show its rich Round Table/Team!
    // - If focused Goal only has 1 solo session and 0 subagents AND >= 2 live rooms exist -> auto-show `全员`!
    const focused = focusedLiveRoom ?? liveRooms[0];
    const focusedTeamCount = getRoomDisplaySessions(focused).length;
    const focusedSubCount = focused.subagents.length;
    if (focusedTeamCount >= 2 || focusedSubCount >= 1) {
      return { kind: "room", room: focused };
    }
    return { kind: "all_hands" };
  }, [focusedLiveRoom, liveRooms, petViewSelection]);

  const isAllHandsView = resolvedPetView.kind === "all_hands";
  const activePetRoom = useMemo<OfficeRoomView | null>(
    () => (resolvedPetView.kind === "room" ? resolvedPetView.room : null),
    [resolvedPetView],
  );

  // Resume auto-following whenever Main Window focus genuinely switches to a different live
  // room, while keeping an explicit pinned `全员` view intact across routine polls.
  const isDashboardHydrated = dashboard !== null;
  useEffect(() => {
    if (!isDashboardHydrated) return;
    if (!hasHydratedFocusRef.current) {
      hasHydratedFocusRef.current = true;
      prevActualFocusedRoomKeyRef.current = actualFocusedLiveRoomKey;
      return;
    }
    const prevKey = prevActualFocusedRoomKeyRef.current;
    prevActualFocusedRoomKeyRef.current = actualFocusedLiveRoomKey;
    if (actualFocusedLiveRoomKey !== null && prevKey !== actualFocusedLiveRoomKey) {
      setPetViewSelection((prev) =>
        prev.kind === "room" && prev.roomKey !== actualFocusedLiveRoomKey
          ? { kind: "auto" }
          : prev,
      );
    }
  }, [actualFocusedLiveRoomKey, isDashboardHydrated]);

  // Drop manual room tab selection if that room leaves `liveRooms`
  useEffect(() => {
    if (
      petViewSelection.kind === "room" &&
      !liveRooms.some((r) => r.room_key === petViewSelection.roomKey)
    ) {
      setPetViewSelection({ kind: "auto" });
    }
  }, [liveRooms, petViewSelection]);

  const bloatThreshold = dashboard?.settings.bloat_threshold ?? 0.45;

  // Strictly derive primary live session & bloat alert from live (`is_active && !== idle`)
  // sessions inside `liveRooms` so deactivated post-handoff or >60m idle sessions never
  // keep a phantom amber alert or stale token count alive.
  const primaryLiveSession = useMemo<ActiveSessionView | null>(() => {
    const prioritizedRooms = focusedLiveRoom
      ? [focusedLiveRoom, ...liveRooms.filter((r) => r !== focusedLiveRoom)]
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
  }, [focusedLiveRoom, liveRooms]);

  const bloatedAlertSession = useMemo(() => {
    const pickWorstBloated = (
      rooms: OfficeRoomView[],
    ): { room: OfficeRoomView; sv: ActiveSessionView } | null => {
      let worst: { room: OfficeRoomView; sv: ActiveSessionView } | null = null;
      for (const room of rooms) {
        for (const sv of getRoomDisplaySessions(room)) {
          if (
            sv.session.is_active &&
            (sv.liveness ?? room.liveness) !== "idle" &&
            isSessionBloated(sv, bloatThreshold)
          ) {
            if (!worst || sv.usage_ratio > worst.sv.usage_ratio) {
              worst = { room, sv };
            }
          }
        }
      }
      return worst;
    };

    const focusedBloated = focusedLiveRoom ? pickWorstBloated([focusedLiveRoom]) : null;
    const worst = focusedBloated ?? pickWorstBloated(liveRooms);
    if (!worst) return null;
    return {
      room: worst.room,
      inputTokens: worst.sv.session.input_tokens,
      usageRatio: worst.sv.usage_ratio,
      tool: worst.sv.session.tool,
    };
  }, [bloatThreshold, focusedLiveRoom, liveRooms]);

  // Selected Desktop Pet room's live telemetry (strictly live-only sessions)
  const activePetTelemetry = useMemo(() => {
    if (!activePetRoom) {
      return { tokens: 0, pct: 0, bloated: false, tool: "antigravity" as ToolKind };
    }
    const liveCandidates = getRoomDisplaySessions(activePetRoom).filter(
      (sv) => sv.session.is_active && (sv.liveness ?? activePetRoom.liveness) !== "idle",
    );
    let worstBloated: ActiveSessionView | null = null;
    for (const sv of liveCandidates) {
      if (isSessionBloated(sv, bloatThreshold)) {
        if (!worstBloated || sv.usage_ratio > worstBloated.usage_ratio) {
          worstBloated = sv;
        }
      }
    }
    const lead = worstBloated ?? liveCandidates[0] ?? null;
    return {
      tokens: lead?.session.input_tokens ?? 0,
      pct: lead ? Math.min(100, Math.round(lead.usage_ratio * 100)) : 0,
      bloated: worstBloated !== null,
      tool:
        lead?.session.tool && lead.session.tool !== "human"
          ? lead.session.tool
          : ("antigravity" as ToolKind),
    };
  }, [activePetRoom, bloatThreshold]);

  const hasLiveCodexOrClaude = useMemo(
    () =>
      liveRooms.some((room) =>
        getRoomDisplaySessions(room).some(
          (sv) =>
            sv.session.is_active &&
            (sv.liveness ?? room.liveness) !== "idle" &&
            (sv.session.tool === "codex" || sv.session.tool === "claude"),
        ),
      ),
    [liveRooms],
  );

  const isBloated = bloatedAlertSession !== null;
  const bloatedPct = bloatedAlertSession
    ? Math.min(100, Math.round(bloatedAlertSession.usageRatio * 100))
    : 0;

  const liveTokens =
    bloatedAlertSession?.inputTokens ??
    primaryLiveSession?.session.input_tokens ??
    0;
  const liveParts = toCompactTokenParts(liveTokens);
  const petParts = toCompactTokenParts(activePetTelemetry.tokens);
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

  const targetPetSize = useMemo(
    () => computePetSize(dashboard !== null, liveRooms, resolvedPetView),
    [dashboard, liveRooms, resolvedPetView],
  );
  const targetPetSizeRef = useRef<PetWindowSize>(targetPetSize);
  targetPetSizeRef.current = targetPetSize;

  const targetOfficeHeight = useMemo(
    () => computeOfficeHeight(liveRooms, idleRooms, idleDrawerOpen),
    [idleDrawerOpen, idleRooms, liveRooms],
  );
  const targetOfficeHeightRef = useRef(targetOfficeHeight);
  targetOfficeHeightRef.current = targetOfficeHeight;

  const returnToPet = useCallback(
    async (options?: { persist?: boolean; refresh?: boolean }) => {
      const seq = ++transitionSeqRef.current;
      jumpSeqRef.current += 1;
      expandingRef.current = false;
      clearTimers();
      if (inFlightResetTimerRef.current !== null) {
        window.clearTimeout(inFlightResetTimerRef.current);
        inFlightResetTimerRef.current = null;
      }
      localHandoffInFlightRef.current = false;
      if (options?.persist) {
        writeStoredRestingMode("pet");
        restingModeRef.current = "pet";
        setRestingMode("pet");
      }
      if (options?.refresh) {
        void refreshDashboard();
      }

      const prevState = pillStateRef.current;
      if (prevState === "grafting" || prevState === "capsule") {
        // Grow the OS window first when expanding back from smaller `"grafting"` / `"capsule"`
        // geometry so `"pet"` never flashes clipped inside `256×52` or `188×48`.
        expandingRef.current = true;
        try {
          await enqueuePillResize(
            targetPetSizeRef.current.width,
            targetPetSizeRef.current.height,
            true,
          );
        } finally {
          if (transitionSeqRef.current === seq) {
            expandingRef.current = false;
          }
        }
        if (disposedRef.current || transitionSeqRef.current !== seq) return;
        setIdleDrawerOpen(false);
        setGrafting(null);
        pillStateRef.current = "pet";
        setPillState("pet");
        return;
      }

      setIdleDrawerOpen(false);
      setGrafting(null);
      pillStateRef.current = "pet";
      setPillState("pet");
      await enqueuePillResize(
        targetPetSizeRef.current.width,
        targetPetSizeRef.current.height,
        true,
      );
      if (transitionSeqRef.current !== seq) return;
    },
    [clearTimers, enqueuePillResize, refreshDashboard],
  );

  const minimizeToCapsule = useCallback(
    async (options?: { persist?: boolean }) => {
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
      if (options?.persist !== false) {
        writeStoredRestingMode("capsule");
        restingModeRef.current = "capsule";
        setRestingMode("capsule");
      }
      pillStateRef.current = "capsule";
      setPillState("capsule");
      await enqueuePillResize(CAPSULE_WIN.width, CAPSULE_WIN.height, true);
      if (transitionSeqRef.current !== seq) return;
    },
    [clearTimers, enqueuePillResize],
  );

  const returnToRestingMode = useCallback(async () => {
    if (restingModeRef.current === "capsule") {
      await minimizeToCapsule({ persist: false });
    } else {
      await returnToPet({ persist: false });
    }
  }, [minimizeToCapsule, returnToPet]);

  const restorePetFromCapsule = useCallback(async () => {
    if (
      disposedRef.current ||
      localHandoffInFlightRef.current ||
      pillStateRef.current !== "capsule" ||
      expandingRef.current
    ) {
      return;
    }
    const seq = ++transitionSeqRef.current;
    expandingRef.current = true;
    writeStoredRestingMode("pet");
    restingModeRef.current = "pet";
    setRestingMode("pet");
    void refreshDashboard();
    try {
      await enqueuePillResize(
        targetPetSizeRef.current.width,
        targetPetSizeRef.current.height,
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
      pillStateRef.current !== "capsule"
    ) {
      return;
    }
    pillStateRef.current = "pet";
    setPillState("pet");
  }, [enqueuePillResize, refreshDashboard]);

  const expandToOffice = useCallback(async () => {
    if (
      disposedRef.current ||
      localHandoffInFlightRef.current ||
      pillStateRef.current !== "pet" ||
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
        OFFICE_WIN_WIDTH,
        targetOfficeHeightRef.current,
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
      pillStateRef.current !== "pet"
    ) {
      return;
    }
    if (isTauriRuntime() && !document.hasFocus()) {
      void returnToPet({ persist: false });
      return;
    }
    pillStateRef.current = "office";
    setPillState("office");
  }, [enqueuePillResize, refreshDashboard, returnToPet]);

  // Keep adaptive desktop-pet window size `(width, height)` smoothly synced as rooms,
  // team size, subagents, or `全员` view change (never collide with `"pet"` -> `"office"`).
  useEffect(() => {
    if (pillState !== "pet" || expandingRef.current) return;
    void enqueuePillResize(targetPetSize.width, targetPetSize.height, true);
  }, [enqueuePillResize, pillState, targetPetSize.height, targetPetSize.width]);

  // Keep full office window height smoothly synced as rooms or idle drawer change
  useEffect(() => {
    if (pillState !== "office") return;
    void enqueuePillResize(OFFICE_WIN_WIDTH, targetOfficeHeight, true);
  }, [enqueuePillResize, pillState, targetOfficeHeight]);

  // Native non-passive vertical->horizontal wheel scrolling on Multi-Room Quick Switcher strip
  // with `deltaMode` normalization and edge boundary release.
  useEffect(() => {
    const el = roomTabsRef.current;
    if (!el || pillState !== "pet" || liveRooms.length < 2) return;
    const onWheel = (e: WheelEvent) => {
      if (Math.abs(e.deltaY) <= Math.abs(e.deltaX)) return;
      const maxScroll = el.scrollWidth - el.clientWidth;
      if (maxScroll <= 1) return;

      const delta =
        e.deltaMode === 1
          ? e.deltaY * 24
          : e.deltaMode === 2
            ? e.deltaY * el.clientWidth
            : e.deltaY;
      const prev = el.scrollLeft;
      const next = Math.max(0, Math.min(maxScroll, prev + delta));
      if (Math.abs(next - prev) > 0.5) {
        el.scrollLeft = next;
        e.preventDefault();
      }
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => {
      el.removeEventListener("wheel", onWheel);
    };
  }, [liveRooms.length, pillState]);

  // Periodic liveness/subagent polling: 12s in `"pet"` / `"office"`, 30s in `"capsule"`,
  // paused in `"grafting"`.
  useEffect(() => {
    if (pillState === "grafting") return;
    const hasAnyRooms = officeRooms.length > 0;
    if (pillState === "capsule" && !hasAnyRooms) return;
    const intervalMs = pillState === "capsule" ? 30_000 : 12_000;
    const id = window.setInterval(() => {
      if (pillStateRef.current !== "grafting") {
        void refreshDashboard();
      }
    }, intervalMs);
    return () => {
      window.clearInterval(id);
    };
  }, [officeRooms.length, pillState, refreshDashboard]);

  // Sync default secondary action in `"office"` dock with active tool & proxy state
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
      const prevState = pillStateRef.current;
      const seq = ++transitionSeqRef.current;
      jumpSeqRef.current += 1;
      expandingRef.current = false;
      clearTimers();

      const safeInitial = Number.isFinite(initialTokens) && initialTokens > 0 ? initialTokens : 0;
      const initialGraftingState: GraftingSession = {
        phase: "pruning",
        targetTool,
        displayTokens: safeInitial,
        forceKUnit: safeInitial >= 1_000,
        savedPercent: 0,
        confirmationText: "",
      };

      if (prevState === "capsule") {
        // Grow OS window from `188×48` -> `256×52` before mounting the wider grafting toast
        // so the courier sprite and bottom border never clip during Tauri resize IPC.
        expandingRef.current = true;
        try {
          await enqueuePillResize(GRAFTING_WIN.width, GRAFTING_WIN.height, true);
        } finally {
          if (transitionSeqRef.current === seq) {
            expandingRef.current = false;
          }
        }
        if (disposedRef.current || transitionSeqRef.current !== seq) return;
        setIdleDrawerOpen(false);
        pillStateRef.current = "grafting";
        setPillState("grafting");
        setGrafting(initialGraftingState);
      } else {
        setIdleDrawerOpen(false);
        pillStateRef.current = "grafting";
        setPillState("grafting");
        setGrafting(initialGraftingState);

        await enqueuePillResize(GRAFTING_WIN.width, GRAFTING_WIN.height, true);
        if (disposedRef.current || transitionSeqRef.current !== seq) return;
      }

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
            void returnToRestingMode();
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

      // Step 4: Return smoothly to user's resting mode (`"pet"` by default, or `"capsule"`)
      schedule(() => {
        if (transitionSeqRef.current === seq) {
          void returnToRestingMode();
        }
      }, 2_450);
    },
    [clearTimers, enqueuePillResize, refreshDashboard, returnToRestingMode, schedule],
  );

  playGraftingRef.current = playGraftingSequence;

  const handleHandoffAntigravity = useCallback(
    async (roomOverride?: OfficeRoomView | null, initialTokensOverride?: number) => {
      if (localHandoffInFlightRef.current || pillStateRef.current === "grafting") return;
      localHandoffInFlightRef.current = true;
      // Gate both IDs on one branch so we never mix `roomOverride.workspace_id` with
      // `dashboard.active_topic_id` from a different workspace.
      const useRoomOverride = Boolean(
        roomOverride && roomOverride.workspace_id && !roomOverride.topic_archived,
      );
      const targetWsId = useRoomOverride
        ? roomOverride!.workspace_id!
        : dashboard?.active_workspace_id ?? undefined;
      const targetTopicId = useRoomOverride
        ? roomOverride!.topic_id ?? undefined
        : dashboard?.active_topic_id ?? undefined;
      const startTokens =
        typeof initialTokensOverride === "number" && initialTokensOverride > 0
          ? initialTokensOverride
          : liveTokensRef.current;

      try {
        await playGraftingSequence(startTokens, "antigravity", () =>
          api.handoffAntigravity({
            workspaceId: targetWsId,
            topicId: targetTopicId,
          }),
        );
      } finally {
        releaseLocalHandoffGuard();
      }
    },
    [
      dashboard?.active_topic_id,
      dashboard?.active_workspace_id,
      playGraftingSequence,
      releaseLocalHandoffGuard,
    ],
  );

  const handleShowMainWindow = useCallback(async () => {
    if (localHandoffInFlightRef.current || pillStateRef.current === "grafting") return;
    const originState = pillStateRef.current;
    const seq = ++jumpSeqRef.current;
    const isStillCurrent = () =>
      !disposedRef.current &&
      jumpSeqRef.current === seq &&
      !localHandoffInFlightRef.current &&
      pillStateRef.current === originState;
    try {
      await api.showMainWindow();
    } catch {
      // Ignore transient focus errors
    }
    // Keep Desktop Pet alive; only collapse full `"office"` panel back to `"pet"` in Tauri.
    if (originState === "office" && isStillCurrent() && isTauriRuntime()) {
      await returnToPet({ persist: false });
    }
  }, [returnToPet]);

  const handleJumpToRoom = useCallback(
    async (room: OfficeRoomView) => {
      if (localHandoffInFlightRef.current || pillStateRef.current === "grafting") return;
      const originState = pillStateRef.current;
      if (originState !== "pet" && originState !== "office") return;
      // Pin `petViewSelection` ONLY when intentionally navigating into a specific room from
      // `全员` (`isAllHandsView`), `"office"`, or a different room while >= 2 live rooms exist;
      // preserve `{ kind: "auto" }` on already-active single-room clicks so Smart Default still
      // auto-switches to `全员` when a 2nd live room later appears.
      const shouldPinRoom =
        room.liveness !== "idle" &&
        liveRooms.length >= 2 &&
        (originState === "office" ||
          isAllHandsView ||
          activePetRoom?.room_key !== room.room_key);
      if (shouldPinRoom) {
        setPetViewSelection({ kind: "room", roomKey: room.room_key });
      } else if (room.liveness === "idle") {
        setPetViewSelection({ kind: "auto" });
      }
      const seq = ++jumpSeqRef.current;
      const isStillCurrent = () =>
        !disposedRef.current &&
        jumpSeqRef.current === seq &&
        !localHandoffInFlightRef.current &&
        pillStateRef.current === originState;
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
        void refreshDashboard();
        // Desktop Pet stays visible; full `"office"` collapses smoothly back to `"pet"` in Tauri.
        if (originState === "office" && isStillCurrent() && isTauriRuntime()) {
          await returnToPet({ persist: false });
        }
      } catch {
        if (!isStillCurrent()) return;
        void refreshDashboard();
        try {
          await api.showMainWindow();
        } catch {
          // ignore
        }
        if (originState === "office" && isStillCurrent() && isTauriRuntime()) {
          await returnToPet({ persist: false });
        }
      }
    },
    [activePetRoom?.room_key, isAllHandsView, liveRooms.length, refreshDashboard, returnToPet],
  );

  const handleManualFold = useCallback(async () => {
    if (
      !proxyRunning ||
      manualFoldInFlightRef.current ||
      localHandoffInFlightRef.current ||
      pillStateRef.current === "grafting"
    ) {
      return;
    }
    const originState = pillStateRef.current;
    manualFoldInFlightRef.current = true;
    const seq = ++jumpSeqRef.current;
    const isStillCurrent = () =>
      !disposedRef.current &&
      jumpSeqRef.current === seq &&
      !localHandoffInFlightRef.current &&
      pillStateRef.current === originState;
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
    // Keep `"pet"` open & live; collapse full `"office"` back to `"pet"` after arming fold.
    if (originState === "office" && isStillCurrent()) {
      await returnToPet({ persist: false });
    }
  }, [proxyRunning, returnToPet]);

  const handleSecondaryAction = useCallback(
    async (explicitMode?: "codex" | "fold") => {
      if (localHandoffInFlightRef.current || pillStateRef.current === "grafting") return;
      const mode = explicitMode ?? thirdActionMode;
      if (mode === "fold") {
        await handleManualFold();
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
      dashboard?.active_topic_id,
      dashboard?.active_workspace_id,
      handleManualFold,
      playGraftingSequence,
      releaseLocalHandoffGuard,
      thirdActionMode,
    ],
  );

  // Initial hydrate + proxy manual-fold hydration + initial window size sync + Tauri event subscriptions
  useEffect(() => {
    disposedRef.current = false;
    void refreshDashboard();
    void api
      .getProxyStatus()
      .then((ps) => setManualFoldArmed(ps.manual_fold_pending))
      .catch(() => {});

    if (restingModeRef.current === "capsule") {
      void enqueuePillResize(CAPSULE_WIN.width, CAPSULE_WIN.height, true);
    } else {
      void enqueuePillResize(
        targetPetSizeRef.current.width,
        targetPetSizeRef.current.height,
        true,
      );
    }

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

  // Clear pet hover / focus-within / drag flags whenever leaving `"pet"` or when the
  // pointer exits the small transparent WebView boundary quickly.
  useEffect(() => {
    if (pillState !== "pet") {
      petDraggingRef.current = false;
      setPetDragging(false);
      setPetHovered(false);
      setPetFocusWithin(false);
      return;
    }
    const handleDocMouseLeave = () => {
      petDraggingRef.current = false;
      setPetDragging(false);
      setPetHovered(false);
      const active = document.activeElement;
      if (
        active instanceof HTMLElement &&
        petRootRef.current?.contains(active) &&
        !active.matches(":focus-visible")
      ) {
        active.blur();
        setPetFocusWithin(false);
      }
    };
    document.addEventListener("mouseleave", handleDocMouseLeave);
    return () => {
      document.removeEventListener("mouseleave", handleDocMouseLeave);
    };
  }, [pillState]);

  // Clear dangling pointer drag refs & hover/focus chrome in `"pet"` / `"capsule"` modes.
  // CRITICAL: `window.blur` in `"pet"` NEVER collapses `"pet"`! It only resets transient
  // hover/focus chrome and cancels an in-flight `"pet"` -> `"office"` resize in Tauri.
  useEffect(() => {
    if (pillState !== "pet" && pillState !== "capsule") {
      petPointerStartRef.current = null;
      capsulePointerStartRef.current = null;
      return;
    }
    const clearPointers = () => {
      petPointerStartRef.current = null;
      capsulePointerStartRef.current = null;
      if (petDraggingRef.current) {
        petDraggingRef.current = false;
        setPetDragging(false);
      }
    };
    const onRestingBlur = () => {
      petPointerStartRef.current = null;
      capsulePointerStartRef.current = null;
      if (petDraggingRef.current) {
        petDraggingRef.current = false;
        setPetDragging(false);
      }
      if (pillStateRef.current === "pet") {
        setPetHovered(false);
        setPetFocusWithin(false);
        const active = document.activeElement;
        if (active instanceof HTMLElement && petRootRef.current?.contains(active)) {
          active.blur();
        }
      }
      if (
        pillStateRef.current === "pet" &&
        expandingRef.current &&
        isTauriRuntime() &&
        !localHandoffInFlightRef.current
      ) {
        void returnToPet({ persist: false });
      }
    };
    window.addEventListener("pointerup", clearPointers);
    window.addEventListener("pointercancel", clearPointers);
    window.addEventListener("blur", onRestingBlur);
    return () => {
      window.removeEventListener("pointerup", clearPointers);
      window.removeEventListener("pointercancel", clearPointers);
      window.removeEventListener("blur", onRestingBlur);
    };
  }, [pillState, returnToPet]);

  // Collapse full `"office"` -> `"pet"` (NEVER `"capsule"`) on outside blur (Tauri) or Escape,
  // and support `G` shortcut to focus Main Window.
  useEffect(() => {
    if (pillState !== "office") return;
    if (isTauriRuntime() && !document.hasFocus() && !localHandoffInFlightRef.current) {
      void returnToPet({ persist: false });
      return;
    }

    const onOfficeBlur = () => {
      if (localHandoffInFlightRef.current || pillStateRef.current !== "office") return;
      if (isTauriRuntime()) {
        void returnToPet({ persist: false });
      }
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        void returnToPet({ persist: false });
      } else if ((e.key === "g" || e.key === "G") && !e.metaKey && !e.ctrlKey && !e.altKey) {
        e.preventDefault();
        void handleShowMainWindow();
      }
    };

    window.addEventListener("blur", onOfficeBlur);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("blur", onOfficeBlur);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [handleShowMainWindow, pillState, returnToPet]);

  // =========================================================================
  // Pointer Drag vs Click Disambiguation — Mode `"pet"` (Roof Bar & Stage)
  // =========================================================================

  const triggerPetStageJump = useCallback(() => {
    if (activePetRoom) {
      void handleJumpToRoom(activePetRoom);
    } else {
      void handleShowMainWindow();
    }
  }, [activePetRoom, handleJumpToRoom, handleShowMainWindow]);

  const handleSelectAllHandsRoom = useCallback(
    (room: OfficeRoomView) => {
      void handleJumpToRoom(room);
    },
    [handleJumpToRoom],
  );

  const handlePetPointerDown = (
    e: React.PointerEvent<HTMLElement>,
    action: "drag-only" | "jump" | { kind: "jump-room"; room: OfficeRoomView },
  ) => {
    if (e.button !== 0) return;
    if (typeof action === "string") {
      const target = e.target as HTMLElement | null;
      if (target?.closest("button, a, input, [data-no-drag='true']")) {
        return;
      }
    }
    petPointerStartRef.current = {
      pointerId: e.pointerId,
      x: e.clientX,
      y: e.clientY,
      dragged: false,
      action,
    };
  };

  const beginPetWindowDrag = () => {
    petDraggingRef.current = true;
    setPetDragging(true);
    setPetHovered(false);
    setPetFocusWithin(false);
    const active = document.activeElement;
    if (active instanceof HTMLElement && petRootRef.current?.contains(active)) {
      active.blur();
    }
    suppressPetClickUntilRef.current = Date.now() + 260;
    void api.startWindowDragging();
  };

  const handlePetPointerMove = (e: React.PointerEvent<HTMLElement>) => {
    const start = petPointerStartRef.current;
    if (!start || start.pointerId !== e.pointerId) return;
    if ((e.buttons & 1) === 0) {
      petPointerStartRef.current = null;
      return;
    }
    if (start.dragged) return;
    if (Math.hypot(e.clientX - start.x, e.clientY - start.y) > 3) {
      start.dragged = true;
      petPointerStartRef.current = null;
      beginPetWindowDrag();
    }
  };

  const handlePetPointerLeave = (e: React.PointerEvent<HTMLElement>) => {
    if (
      e.relatedTarget instanceof Node &&
      petRootRef.current?.contains(e.relatedTarget)
    ) {
      return;
    }
    const start = petPointerStartRef.current;
    if (!start || start.pointerId !== e.pointerId) return;
    petPointerStartRef.current = null;
    if (
      (e.buttons & 1) === 1 &&
      !start.dragged &&
      Math.hypot(e.clientX - start.x, e.clientY - start.y) > 3
    ) {
      start.dragged = true;
      beginPetWindowDrag();
    }
  };

  const handlePetPointerUp = (e: React.PointerEvent<HTMLElement>) => {
    const start = petPointerStartRef.current;
    if (!start || start.pointerId !== e.pointerId) return;
    petPointerStartRef.current = null;
    if (e.button === 0 && !start.dragged) {
      if (start.action === "jump") {
        triggerPetStageJump();
      } else if (typeof start.action === "object" && start.action.kind === "jump-room") {
        handleSelectAllHandsRoom(start.action.room);
      }
    }
  };

  const handleAllHandsIslandClick = (
    e: React.MouseEvent<HTMLButtonElement>,
    room: OfficeRoomView,
  ) => {
    // Support keyboard activation (Enter/Space), VoiceOver AXPress & programmatic `.click()`
    // without duplicating mouse clicks or firing after a drag.
    if (e.detail === 0 && Date.now() >= suppressPetClickUntilRef.current) {
      handleSelectAllHandsRoom(room);
    }
  };

  const handlePetStageClick = (e: React.MouseEvent<HTMLDivElement>) => {
    // Support keyboard/VoiceOver AXPress & programmatic `.click()` (`detail === 0`)
    // without duplicating mouse clicks or firing after a drag.
    if (e.detail === 0 && Date.now() >= suppressPetClickUntilRef.current) {
      triggerPetStageJump();
    }
  };

  const handlePetStageKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.target !== e.currentTarget) return;
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      triggerPetStageJump();
    }
  };

  // =========================================================================
  // Pointer Drag vs Click Disambiguation — Mode `"capsule"` (188×48)
  // =========================================================================

  const handleCapsulePointerDown = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (e.button !== 0) return;
    capsulePointerStartRef.current = {
      pointerId: e.pointerId,
      x: e.clientX,
      y: e.clientY,
      dragged: false,
    };
  };

  const handleCapsulePointerMove = (e: React.PointerEvent<HTMLButtonElement>) => {
    const start = capsulePointerStartRef.current;
    if (!start || start.pointerId !== e.pointerId) return;
    if ((e.buttons & 1) === 0) {
      capsulePointerStartRef.current = null;
      return;
    }
    if (start.dragged) return;
    if (Math.hypot(e.clientX - start.x, e.clientY - start.y) > 3) {
      start.dragged = true;
      capsulePointerStartRef.current = null;
      void api.startWindowDragging();
    }
  };

  const handleCapsulePointerLeave = (e: React.PointerEvent<HTMLButtonElement>) => {
    const start = capsulePointerStartRef.current;
    if (!start || start.pointerId !== e.pointerId) return;
    capsulePointerStartRef.current = null;
    if (
      (e.buttons & 1) === 1 &&
      !start.dragged &&
      Math.hypot(e.clientX - start.x, e.clientY - start.y) > 3
    ) {
      start.dragged = true;
      void api.startWindowDragging();
    }
  };

  const handleCapsulePointerUp = (e: React.PointerEvent<HTMLButtonElement>) => {
    const start = capsulePointerStartRef.current;
    if (!start || start.pointerId !== e.pointerId) return;
    capsulePointerStartRef.current = null;
    if (e.button === 0 && !start.dragged) {
      void restorePetFromCapsule();
    }
  };

  const handleCapsuleClick = (e: React.MouseEvent<HTMLButtonElement>) => {
    // Support native keyboard activation (Enter/Space), VoiceOver AXPress, Switch Control,
    // and programmatic `.click()` (`detail === 0`) without duplicating mouse pointer clicks.
    if (e.detail === 0) {
      void restorePetFromCapsule();
    }
  };

  const graftingCompact = grafting
    ? toCompactTokenParts(grafting.displayTokens, grafting.forceKUnit)
    : null;
  const isBrowser = !isTauriRuntime();
  const foldDisabled = thirdActionMode === "fold" && !proxyRunning;

  // Compact Capsule Line 1 text
  const compactHeadline = isBloated
    ? `需无损换窗 · ${bloatedPct}%`
    : liveRoomCount === 1
      ? liveRooms[0].topic_title || "1 话题进行中"
      : liveRoomCount > 1
        ? `${liveRoomCount} 话题进行中`
        : "桌宠待命中";

  const isBorderlessPet = pillState === "pet";
  const showPetChrome = !petDragging && (petHovered || petFocusWithin);
  const cardBorderRadius =
    isBorderlessPet ? 0 : pillState === "office" ? 16 : 999;

  const isAmberRim = pillState === "capsule" && isBloated;

  // Strictly scope the pet bottom bar's amber bloat CTA:
  // - Single-room pet view: strictly `activePetRoom`'s own live sessions (1:1 match).
  // - `全员` All-Hands view: all live rooms are visible simultaneously, so offer 1:1
  //   room-scoped handoff for the focused/worst bloated live room on screen.
  const petBloatTarget = isAllHandsView
    ? bloatedAlertSession
      ? {
          room: bloatedAlertSession.room,
          tokens: bloatedAlertSession.inputTokens,
          pct: bloatedPct,
        }
      : null
    : activePetRoom && activePetTelemetry.bloated
      ? {
          room: activePetRoom,
          tokens: activePetTelemetry.tokens,
          pct: activePetTelemetry.pct,
        }
      : null;

  return (
    <MotionConfig reducedMotion="user">
      <div
        data-pill-canvas="true"
        data-tauri-drag-region={pillState === "capsule" ? "deep" : undefined}
        className={
          isBrowser
            ? "flex h-full w-full items-start justify-end bg-[#ECECEE] p-5 dark:bg-[#0D0D0F]"
            : "flex h-full w-full items-start justify-end bg-transparent p-[5px]"
        }
        onClick={(e) => {
          if (isBrowser && pillState === "office" && e.target === e.currentTarget) {
            void returnToPet({ persist: false });
          }
        }}
      >
        <motion.div
          layout={!isBorderlessPet}
          transition={SPRING_PILL}
          animate={
            pillState === "grafting" && grafting?.phase === "press"
              ? { scale: 0.96 }
              : { scale: 1 }
          }
          style={{
            borderRadius: cardBorderRadius,
          }}
          className={
            isBorderlessPet
              ? "relative overflow-visible border-0 bg-transparent text-[#111113] shadow-none backdrop-blur-none dark:text-[#F5F5F7]"
              : `relative overflow-hidden border bg-white/[0.92] text-[#111113] shadow-[0_4px_18px_rgba(15,23,42,0.11)] backdrop-blur-2xl dark:bg-[#16171C]/[0.94] dark:text-[#F5F5F7] dark:shadow-[0_6px_22px_rgba(0,0,0,0.52)] ${
                  isAmberRim
                    ? "border-amber-500/55 dark:border-amber-400/50"
                    : "border-black/[0.11] dark:border-white/[0.14]"
                }`
          }
        >
          <AnimatePresence mode="popLayout" initial={false}>
            {/* ============================================================== */}
            {/* MODE 1 — TRUE BORDERLESS DESKTOP PET (adaptive 280..368px)     */}
            {/* Zero outer card/box/border — floats naked over user's desktop! */}
            {/* ============================================================== */}
            {pillState === "pet" && (
              <motion.div
                ref={petRootRef}
                key="pet"
                data-pill-state="pet"
                data-pet-view={resolvedPetView.kind}
                data-pet-width={targetPetSize.width}
                data-pet-height={targetPetSize.height}
                data-pet-hovered={showPetChrome ? "true" : "false"}
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.14 }}
                style={{
                  width: targetPetSize.width - 10,
                  maxWidth: "100%",
                  height: targetPetSize.height - 10,
                }}
                onMouseEnter={(e) => {
                  if (!petDraggingRef.current && (e.buttons & 1) === 0) {
                    setPetHovered(true);
                  }
                }}
                onMouseMove={(e) => {
                  if (petDraggingRef.current && (e.buttons & 1) === 0) {
                    petDraggingRef.current = false;
                    setPetDragging(false);
                  }
                  if (!petDraggingRef.current && (e.buttons & 1) === 0 && !petHovered) {
                    setPetHovered(true);
                  }
                }}
                onMouseLeave={(e) => {
                  petDraggingRef.current = false;
                  setPetDragging(false);
                  setPetHovered(false);
                  const active = document.activeElement;
                  if (
                    active instanceof HTMLElement &&
                    e.currentTarget.contains(active) &&
                    !active.matches(":focus-visible")
                  ) {
                    active.blur();
                    setPetFocusWithin(false);
                  }
                }}
                onFocus={(e) => {
                  if (
                    e.target instanceof HTMLElement &&
                    e.target.matches(":focus-visible")
                  ) {
                    if (petDraggingRef.current) {
                      petDraggingRef.current = false;
                      setPetDragging(false);
                    }
                    setPetFocusWithin(true);
                  }
                }}
                onBlur={(e) => {
                  if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
                    setPetFocusWithin(false);
                  }
                }}
                onPointerMove={handlePetPointerMove}
                onPointerLeave={handlePetPointerLeave}
                onPointerUp={handlePetPointerUp}
                onPointerCancel={() => {
                  petPointerStartRef.current = null;
                }}
                className="relative flex flex-col border-0 bg-transparent shadow-none"
              >
                {/* TOP FLOATING MICRO-CONTROLS SLOT (fixed 26px tall — ZERO layout shift on hover) */}
                <div
                  data-pet-top-slot="true"
                  onPointerDown={(e) => handlePetPointerDown(e, "drag-only")}
                  className="relative flex h-[26px] w-full shrink-0 items-center justify-center bg-transparent"
                >
                  {/* At-Rest Minimal Multi-Room Indicator Dots (`全员` grid pip + room dots) */}
                  {liveRooms.length >= 2 && (
                    <div
                      aria-hidden="true"
                      data-pet-rest-dots="true"
                      className={`pet-chrome-fade pet-glass-subtle pointer-events-none absolute flex h-[14px] items-center gap-1 rounded-full px-1.5 ring-1 ring-black/[0.09] dark:ring-white/[0.14] ${
                        showPetChrome ? "opacity-0" : "opacity-90"
                      }`}
                    >
                      {/* Subtle 2x2 grid indicator for `全员` All-Hands view */}
                      <span
                        data-rest-all-hands={isAllHandsView ? "active" : "inactive"}
                        className="grid grid-cols-2 gap-[1.5px]"
                      >
                        {[0, 1, 2, 3].map((dot) => (
                          <span
                            key={dot}
                            className={`h-[2.5px] w-[2.5px] rounded-[0.5px] ${
                              isAllHandsView
                                ? "bg-indigo-500 dark:bg-indigo-400"
                                : "bg-neutral-500/70 dark:bg-neutral-400/70"
                            }`}
                          />
                        ))}
                      </span>
                      <span className="h-[6px] w-[1px] bg-black/[0.14] dark:bg-white/[0.18]" />
                      {liveRooms.map((room) => {
                        const isSelected =
                          !isAllHandsView && activePetRoom?.room_key === room.room_key;
                        const roomBloated = getRoomDisplaySessions(room).some(
                          (sv) =>
                            sv.session.is_active &&
                            (sv.liveness ?? room.liveness) !== "idle" &&
                            isSessionBloated(sv, bloatThreshold),
                        );
                        return (
                          <span
                            key={room.room_key}
                            className={`rounded-full transition-all ${
                              isSelected
                                ? roomBloated
                                  ? "h-[4.5px] w-3 bg-amber-500 dark:bg-amber-400"
                                  : "h-[4.5px] w-3 bg-indigo-500 dark:bg-indigo-400"
                                : roomBloated
                                  ? "h-[4.5px] w-[4.5px] bg-amber-500/80 dark:bg-amber-400/80"
                                  : room.liveness === "running"
                                    ? "h-[4.5px] w-[4.5px] bg-emerald-500/80 dark:bg-emerald-400/80"
                                    : "h-[4.5px] w-[4.5px] bg-neutral-400/80 dark:bg-neutral-500"
                            }`}
                          />
                        );
                      })}
                    </div>
                  )}

                  {/* Hover / Focus-Visible Floating Glass Micro-Controls Bar */}
                  <div
                    data-pet-hover-controls="true"
                    className={`pet-chrome-fade flex h-[24px] w-full items-center justify-between gap-1.5 ${
                      showPetChrome
                        ? "pointer-events-auto opacity-100"
                        : "pointer-events-none opacity-0"
                    }`}
                  >
                    {/* Left: Seamless Switcher (`全员` | Goal 1 | Goal 2 | ...) OR Summary Glass Badge */}
                    {liveRooms.length >= 2 ? (
                      <div
                        data-tauri-drag-region="false"
                        data-no-drag="true"
                        className="pet-glass-surface flex h-[24px] min-w-0 flex-1 items-center rounded-full px-0.5 ring-1 ring-black/[0.11] dark:ring-white/[0.16]"
                      >
                        <div
                          ref={roomTabsRef}
                          role="tablist"
                          aria-label="全员与活跃话题切换"
                          className="pet-no-scrollbar flex h-full min-w-0 flex-1 items-center gap-0.5 overflow-x-auto px-[2px]"
                        >
                          {/* First Tab: `全员` All-Hands Multi-Work Floor */}
                          <button
                            type="button"
                            role="tab"
                            data-pet-tab="all_hands"
                            aria-selected={isAllHandsView}
                            onClick={() => setPetViewSelection({ kind: "all_hands" })}
                            title={`全员协作 · ${liveRoomCount} 话题 · ${liveSessionCount} 会话${liveVisibleSubagentCount > 0 ? ` · +${liveVisibleSubagentCount} 子 (${subagentSummaryHint})` : ""}`}
                            className={`flex h-[18px] shrink-0 cursor-pointer items-center gap-[3px] rounded-full px-1.5 text-[8.5px] font-semibold transition-colors focus-visible:ring-2 focus-visible:ring-indigo-500/60 focus-visible:outline-none ${
                              isAllHandsView
                                ? "bg-indigo-500/16 text-indigo-800 ring-1 ring-indigo-500/50 dark:bg-indigo-400/22 dark:text-indigo-200 dark:ring-indigo-400/55"
                                : "text-neutral-600 hover:bg-black/[0.06] hover:text-neutral-900 dark:text-neutral-300 dark:hover:bg-white/[0.1] dark:hover:text-neutral-50"
                            }`}
                          >
                            <LayoutGrid className="h-[9px] w-[9px] shrink-0" strokeWidth={1.7} />
                            <span>全员</span>
                          </button>

                          {liveRooms.map((room) => {
                            const displaySessions = getRoomDisplaySessions(room);
                            const isSelected =
                              !isAllHandsView && activePetRoom?.room_key === room.room_key;
                            const roomBloated = displaySessions.some(
                              (sv) =>
                                sv.session.is_active &&
                                (sv.liveness ?? room.liveness) !== "idle" &&
                                isSessionBloated(sv, bloatThreshold),
                            );
                            const countTag =
                              displaySessions.length >= 2
                                ? `圆桌 ${displaySessions.length} 会话`
                                : `${displaySessions.length} 会话`;
                            const subTag =
                              room.subagents.length > 0 ? ` · +${room.subagents.length} 子` : "";

                            return (
                              <button
                                key={room.room_key}
                                type="button"
                                role="tab"
                                data-pet-tab={room.room_key}
                                aria-selected={isSelected}
                                onClick={() =>
                                  setPetViewSelection({
                                    kind: "room",
                                    roomKey: room.room_key,
                                  })
                                }
                                title={`${room.workspace_name} · ${room.topic_title} (${countTag}${subTag})`}
                                className={`flex h-[18px] max-w-[96px] shrink-0 cursor-pointer items-center gap-[3px] rounded-full px-1.5 text-[8.5px] font-medium transition-colors focus-visible:ring-2 focus-visible:ring-indigo-500/60 focus-visible:outline-none ${
                                  isSelected
                                    ? roomBloated
                                      ? "bg-amber-500/18 text-amber-800 ring-1 ring-amber-500/50 dark:bg-amber-400/20 dark:text-amber-200 dark:ring-amber-400/50"
                                      : "bg-indigo-500/15 text-indigo-800 ring-1 ring-indigo-500/45 dark:bg-indigo-400/20 dark:text-indigo-200 dark:ring-indigo-400/50"
                                    : "text-neutral-600 hover:bg-black/[0.06] hover:text-neutral-900 dark:text-neutral-300 dark:hover:bg-white/[0.1] dark:hover:text-neutral-50"
                                }`}
                              >
                                <span
                                  className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                                    roomBloated
                                      ? "bg-amber-500 dark:bg-amber-400"
                                      : room.liveness === "running"
                                        ? "bg-emerald-500 dark:bg-emerald-400"
                                        : "bg-sky-500 dark:bg-sky-400"
                                  }`}
                                />
                                <span className="truncate">{room.topic_title}</span>
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    ) : (
                      <div
                        title={
                          subagentSummaryHint
                            ? `拖拽移动桌宠办公室 · ${subagentSummaryHint}`
                            : "拖拽移动桌宠办公室"
                        }
                        className="pet-glass-surface flex h-[22px] max-w-[230px] cursor-grab items-center gap-1.5 rounded-full px-2.5 ring-1 ring-black/[0.11] select-none active:cursor-grabbing dark:ring-white/[0.16]"
                      >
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
                        <div className="flex min-w-0 items-center gap-1 truncate font-mono text-[9px] font-medium tabular-nums text-neutral-800 dark:text-neutral-100">
                          {liveRoomCount > 0 ? (
                            <>
                              <span className="shrink-0">
                                {liveRoomCount} 话题 · {liveSessionCount} 会话
                              </span>
                              {liveVisibleSubagentCount > 0 && (
                                <span
                                  className={`shrink-0 rounded-full px-1 py-[0.5px] text-[8px] font-semibold ${
                                    liveActiveSubagentCount > 0
                                      ? "bg-emerald-500/15 text-emerald-700 dark:bg-emerald-400/20 dark:text-emerald-300"
                                      : "bg-slate-500/12 text-slate-600 dark:bg-white/[0.1] dark:text-slate-300"
                                  }`}
                                >
                                  +{liveVisibleSubagentCount} 子
                                </span>
                              )}
                            </>
                          ) : (
                            <span className="font-sans text-[9.5px] font-medium">桌宠待命中</span>
                          )}
                        </div>
                      </div>
                    )}

                    {/* Right: 3 Tiny Circular Floating Glass Icon Buttons */}
                    <div
                      data-tauri-drag-region="false"
                      data-no-drag="true"
                      className="flex shrink-0 items-center gap-[3px]"
                    >
                      <button
                        type="button"
                        onClick={() => void expandToOffice()}
                        aria-label="展开全览"
                        title="展开全览"
                        className="pet-glass-surface flex h-[22px] w-[22px] cursor-pointer items-center justify-center rounded-full text-neutral-700 ring-1 ring-black/[0.11] transition-colors hover:bg-white hover:text-neutral-950 active:scale-[0.94] focus-visible:ring-2 focus-visible:ring-indigo-500/60 focus-visible:outline-none dark:text-neutral-200 dark:ring-white/[0.16] dark:hover:bg-[#262834] dark:hover:text-white"
                      >
                        <Maximize2 className="h-[11px] w-[11px]" strokeWidth={1.35} />
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleShowMainWindow()}
                        aria-label="打开主窗"
                        title="打开主窗"
                        className="pet-glass-surface flex h-[22px] w-[22px] cursor-pointer items-center justify-center rounded-full text-neutral-700 ring-1 ring-black/[0.11] transition-colors hover:bg-white hover:text-neutral-950 active:scale-[0.94] focus-visible:ring-2 focus-visible:ring-indigo-500/60 focus-visible:outline-none dark:text-neutral-200 dark:ring-white/[0.16] dark:hover:bg-[#262834] dark:hover:text-white"
                      >
                        <PanelRightOpen className="h-[11.5px] w-[11.5px]" strokeWidth={1.35} />
                      </button>
                      <button
                        type="button"
                        onClick={() => void minimizeToCapsule({ persist: true })}
                        aria-label="缩小为胶囊"
                        title="缩小为胶囊"
                        className="pet-glass-surface flex h-[22px] w-[22px] cursor-pointer items-center justify-center rounded-full text-neutral-700 ring-1 ring-black/[0.11] transition-colors hover:bg-white hover:text-neutral-950 active:scale-[0.94] focus-visible:ring-2 focus-visible:ring-indigo-500/60 focus-visible:outline-none dark:text-neutral-200 dark:ring-white/[0.16] dark:hover:bg-[#262834] dark:hover:text-white"
                      >
                        <Minimize2 className="h-[11px] w-[11px]" strokeWidth={1.35} />
                      </button>
                    </div>
                  </div>
                </div>

                {/* CENTER LIVING BORDERLESS DIORAMA STAGE (Always 100% visible & draggable!) */}
                {isAllHandsView ? (
                  <div
                    data-pet-stage="true"
                    onPointerDown={(e) => handlePetPointerDown(e, "drag-only")}
                    className="flex min-h-0 flex-1 cursor-grab flex-col items-center justify-center bg-transparent px-0.5 py-0.5 active:cursor-grabbing"
                  >
                    <PetAllHandsScene
                      rooms={liveRooms}
                      bloatThreshold={bloatThreshold}
                      onSelectRoom={handleSelectAllHandsRoom}
                      onExpandOffice={() => void expandToOffice()}
                      onIslandPointerDown={(e, room) =>
                        handlePetPointerDown(e, { kind: "jump-room", room })
                      }
                      onIslandClick={handleAllHandsIslandClick}
                    />
                  </div>
                ) : (
                  <div
                    role="button"
                    tabIndex={0}
                    data-pet-stage="true"
                    onPointerDown={(e) => handlePetPointerDown(e, "jump")}
                    onClick={handlePetStageClick}
                    onKeyDown={handlePetStageKeyDown}
                    title={
                      activePetRoom
                        ? `${activePetRoom.workspace_name} · ${activePetRoom.topic_title}\n点击在主窗定位该话题 · 拖拽移动桌宠`
                        : "点击打开主窗 · 拖拽移动桌宠"
                    }
                    className="flex min-h-0 flex-1 cursor-grab flex-col items-center justify-center bg-transparent px-1 py-0.5 text-left outline-none active:cursor-grabbing focus-visible:rounded-2xl focus-visible:ring-2 focus-visible:ring-indigo-500/60"
                  >
                    {activePetRoom ? (
                      <OfficeRoomStage
                        room={activePetRoom}
                        bloatThreshold={bloatThreshold}
                        variant="pet"
                        onExpandOffice={() => void expandToOffice()}
                      />
                    ) : (
                      <EmptyOfficeScene compact />
                    )}
                  </div>
                )}

                {/* BOTTOM WHISPER-SLIM FLOATING STATUS & ACTION PILL SLOT (fixed 28px tall) */}
                <div
                  data-pet-bottom-slot="true"
                  onPointerDown={(e) => handlePetPointerDown(e, "drag-only")}
                  className="flex h-[28px] w-full shrink-0 items-center justify-center bg-transparent px-0.5"
                >
                  {/* Floating Sleek Status Pill (Always visible at rest, clickable to focus topic/window) */}
                  <button
                    type="button"
                    data-tauri-drag-region="false"
                    data-no-drag="true"
                    onClick={isAllHandsView ? () => void handleShowMainWindow() : triggerPetStageJump}
                    title={
                      isAllHandsView
                        ? `全员协作 · ${liveRoomCount} 话题 · ${liveSessionCount} 会话${subagentSummaryHint ? ` · ${subagentSummaryHint}` : ""}（点击打开主窗）`
                        : activePetRoom
                          ? `${activePetRoom.workspace_name} · ${activePetRoom.topic_title}（点击定位主窗）`
                          : "点击打开主窗"
                    }
                    className="pet-glass-surface group/chip flex h-[24px] min-w-0 shrink cursor-pointer items-center gap-1 rounded-full px-2.5 text-left ring-1 ring-black/[0.11] transition-colors hover:bg-white focus-visible:ring-2 focus-visible:ring-indigo-500/60 focus-visible:outline-none dark:ring-white/[0.16] dark:hover:bg-[#222430]"
                  >
                    <span className="relative flex h-[6px] w-[6px] shrink-0 items-center justify-center">
                      {(activePetRoom
                        ? activePetRoom.liveness === "running"
                        : runningRoomCount > 0) && (
                        <span className="office-live-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400" />
                      )}
                      <span
                        className={`relative inline-flex h-[5.5px] w-[5.5px] rounded-full ${
                          activePetRoom
                            ? activePetRoom.liveness === "running"
                              ? "bg-emerald-500 dark:bg-emerald-400"
                              : "bg-sky-500 dark:bg-sky-400"
                            : runningRoomCount > 0
                              ? "bg-emerald-500 dark:bg-emerald-400"
                              : liveRoomCount > 0
                                ? "bg-sky-500 dark:bg-sky-400"
                                : "bg-neutral-400"
                        }`}
                      />
                    </span>

                    {isAllHandsView ? (
                      <>
                        <span className="truncate font-mono text-[9px] font-semibold tracking-tight tabular-nums text-neutral-900 group-hover/chip:text-indigo-700 dark:text-neutral-50 dark:group-hover/chip:text-indigo-300">
                          {liveRoomCount} 话题 · {liveSessionCount} 会话
                        </span>
                        {liveVisibleSubagentCount > 0 && (
                          <span
                            className={`shrink-0 rounded-full px-1 py-[0.5px] font-mono text-[8px] font-semibold tabular-nums ${
                              liveActiveSubagentCount > 0
                                ? "bg-emerald-500/15 text-emerald-700 dark:bg-emerald-400/20 dark:text-emerald-300"
                                : "bg-slate-500/12 text-slate-600 dark:bg-white/[0.1] dark:text-slate-300"
                            }`}
                          >
                            +{liveVisibleSubagentCount} 子
                          </span>
                        )}
                      </>
                    ) : (
                      <>
                        <span className="truncate text-[9.5px] font-semibold tracking-tight text-neutral-900 group-hover/chip:text-indigo-700 dark:text-neutral-50 dark:group-hover/chip:text-indigo-300">
                          {activePetRoom ? activePetRoom.topic_title : "桌宠待命中"}
                        </span>

                        {activePetRoom ? (
                          <>
                            <span className="shrink-0 text-[9px] text-neutral-400 dark:text-neutral-400">
                              ·
                            </span>
                            <span className="shrink-0 font-mono text-[9px] font-semibold tabular-nums text-neutral-700 dark:text-neutral-200">
                              <NumberFlow
                                value={petParts.value}
                                suffix={petParts.suffix}
                                format={{
                                  minimumFractionDigits: petParts.fractionDigits,
                                  maximumFractionDigits: petParts.fractionDigits,
                                }}
                              />
                            </span>
                          </>
                        ) : (
                          <span className="shrink-0 text-[9px] text-neutral-500 dark:text-neutral-400">
                            · 等待会话
                          </span>
                        )}
                      </>
                    )}
                  </button>

                  {/* 1-Tap Handoff Action Pill:
                      - When bloated: warm amber glowing `↗ 需换窗 64%` ALWAYS visible & clickable even at rest!
                      - When not bloated: inline `↗ 无损新窗` smoothly revealed on hover/focus-within! */}
                  {petBloatTarget ? (
                    <button
                      type="button"
                      data-tauri-drag-region="false"
                      data-no-drag="true"
                      data-pet-handoff-btn="bloated"
                      onClick={() =>
                        void handleHandoffAntigravity(
                          petBloatTarget.room,
                          petBloatTarget.tokens,
                        )
                      }
                      title={`${petBloatTarget.room?.topic_title ?? "当前话题"} 上下文偏满 (${petBloatTarget.pct}%) · 点击编译确定性简报并无损开新窗`}
                      className="pet-amber-glow ml-1 flex h-[24px] shrink-0 cursor-pointer items-center gap-0.5 rounded-full bg-amber-500 px-2 text-[9.5px] font-semibold tabular-nums text-white ring-1 ring-amber-700/25 transition-colors hover:bg-amber-600 active:scale-[0.96] focus-visible:ring-2 focus-visible:ring-amber-400 focus-visible:outline-none dark:bg-amber-400 dark:text-neutral-950 dark:ring-amber-200/35 dark:hover:bg-amber-300"
                    >
                      <ArrowUpRight className="h-[11px] w-[11px] shrink-0" strokeWidth={1.65} />
                      <span>需换窗 {petBloatTarget.pct}%</span>
                    </button>
                  ) : (
                    <div
                      data-tauri-drag-region="false"
                      data-no-drag="true"
                      data-pet-hover-actions="true"
                      className={`flex h-[28px] shrink-0 items-center transition-[max-width,opacity,margin] duration-150 motion-reduce:transition-none ${
                        showPetChrome
                          ? "pointer-events-auto ml-1 max-w-[88px] overflow-visible opacity-100"
                          : "pointer-events-none ml-0 max-w-0 overflow-hidden opacity-0"
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() =>
                          void handleHandoffAntigravity(
                            isAllHandsView ? focusedLiveRoom : activePetRoom,
                            isAllHandsView ? liveTokens : activePetTelemetry.tokens,
                          )
                        }
                        title="编译确定性简报并无损开新窗"
                        className="flex h-[24px] shrink-0 cursor-pointer items-center gap-0.5 rounded-full bg-neutral-900/95 px-2 text-[9.5px] font-semibold text-white shadow-[0_3px_10px_rgba(0,0,0,0.22)] ring-1 ring-white/15 transition-colors hover:bg-neutral-800 active:scale-[0.96] focus-visible:ring-2 focus-visible:ring-indigo-500/60 focus-visible:outline-none dark:bg-neutral-100/95 dark:text-neutral-950 dark:ring-black/15 dark:hover:bg-white"
                      >
                        <ArrowUpRight className="h-[11px] w-[11px] shrink-0" strokeWidth={1.55} />
                        <span>无损新窗</span>
                      </button>
                    </div>
                  )}

                  {/* Compact Manual Sawtooth Fold Pill (revealed on hover when proxy running & Codex/Claude active) */}
                  {proxyRunning && hasLiveCodexOrClaude && (
                    <div
                      data-tauri-drag-region="false"
                      data-no-drag="true"
                      data-pet-fold-wrap="true"
                      className={`flex h-[28px] shrink-0 items-center transition-[max-width,opacity,margin] duration-150 motion-reduce:transition-none ${
                        showPetChrome
                          ? "pointer-events-auto ml-1 max-w-[44px] overflow-visible opacity-100"
                          : "pointer-events-none ml-0 max-w-0 overflow-hidden opacity-0"
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => void handleManualFold()}
                        aria-label={manualFoldArmed ? "已预约手动折叠" : "手动折叠"}
                        title={
                          manualFoldArmed
                            ? "已预约：下一次代理请求立即执行锯齿折叠"
                            : "下一次 Codex/Claude 代理请求立即执行锯齿折叠"
                        }
                        className={`pet-glass-surface flex h-[24px] shrink-0 cursor-pointer items-center justify-center rounded-full px-2 text-[9.5px] font-semibold ring-1 transition-colors active:scale-[0.96] focus-visible:ring-2 focus-visible:ring-indigo-500/60 focus-visible:outline-none ${
                          manualFoldArmed
                            ? "text-emerald-700 ring-emerald-500/50 dark:text-emerald-300 dark:ring-emerald-400/50"
                            : "text-neutral-800 ring-black/[0.11] hover:bg-white hover:text-neutral-950 dark:text-neutral-100 dark:ring-white/[0.16] dark:hover:bg-[#262834]"
                        }`}
                      >
                        {manualFoldArmed ? "待折" : "折"}
                      </button>
                    </div>
                  )}
                </div>
              </motion.div>
            )}

            {/* ============================================================== */}
            {/* MODE 2 — EXPANDED FULL MULTI-ROOM OFFICE (`352 × 300..396`)    */}
            {/* ============================================================== */}
            {pillState === "office" && (
              <motion.div
                key="office"
                data-pill-state="office"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.14 }}
                style={{ height: targetOfficeHeight - 10 }}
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
                    <div
                      title={subagentSummaryHint || undefined}
                      className="truncate font-mono text-[9.5px] tabular-nums text-neutral-500 dark:text-neutral-400"
                    >
                      {liveRoomCount} 话题 · {liveSessionCount} 会话
                      {liveVisibleSubagentCount > 0 ? ` · +${liveVisibleSubagentCount} 子` : ""}
                    </div>
                  </div>

                  <div
                    data-tauri-drag-region="false"
                    className="flex shrink-0 items-center gap-1"
                  >
                    <button
                      type="button"
                      onClick={() => void returnToPet({ persist: true })}
                      title="回到桌宠 (Esc)"
                      className="flex cursor-pointer items-center gap-1 rounded-md border border-black/[0.09] bg-black/[0.03] px-1.5 py-1 text-[10px] font-medium text-neutral-700 transition-colors hover:bg-black/[0.07] hover:text-neutral-950 active:scale-[0.97] dark:border-white/[0.12] dark:bg-white/[0.06] dark:text-neutral-100 dark:hover:bg-white/[0.12] dark:hover:text-white"
                    >
                      <PictureInPicture2 className="h-3 w-3 opacity-80" strokeWidth={1.35} />
                      <span>回到桌宠</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleShowMainWindow()}
                      title="打开主窗 (G)"
                      className="flex cursor-pointer items-center gap-1 rounded-md border border-black/[0.09] bg-black/[0.03] px-1.5 py-1 text-[10px] font-medium text-neutral-700 transition-colors hover:bg-black/[0.07] hover:text-neutral-950 active:scale-[0.97] dark:border-white/[0.12] dark:bg-white/[0.06] dark:text-neutral-100 dark:hover:bg-white/[0.12] dark:hover:text-white"
                    >
                      <PanelRightOpen className="h-3 w-3 opacity-80" strokeWidth={1.35} />
                      <span>打开主窗</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => void minimizeToCapsule({ persist: true })}
                      aria-label="缩小为胶囊"
                      title="缩小为胶囊"
                      className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-md text-neutral-500 transition-colors hover:bg-black/[0.06] hover:text-neutral-900 dark:text-neutral-400 dark:hover:bg-white/[0.09] dark:hover:text-neutral-100"
                    >
                      <Minimize2 className="h-3.5 w-3.5" strokeWidth={1.35} />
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
                            className="group flex w-full cursor-pointer flex-col gap-1 rounded-md px-0.5 py-0.5 text-left transition-colors hover:bg-black/[0.04] dark:hover:bg-white/[0.05]"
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
                          <OfficeRoomStage
                            room={room}
                            bloatThreshold={bloatThreshold}
                            variant="office"
                          />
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
                        className="flex w-full cursor-pointer items-center justify-between px-2.5 py-1.5 text-[10.5px] font-medium text-neutral-500 transition-colors hover:text-neutral-800 dark:text-neutral-400 dark:hover:text-neutral-200"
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
                          {idleDrawerOpen ? "收起" : "已休眠"}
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
                                className="flex w-full cursor-pointer items-center gap-2 rounded-lg border border-black/[0.05] bg-white/70 px-2 py-1.5 text-left opacity-80 transition-all hover:opacity-100 dark:border-white/[0.07] dark:bg-[#1E2028]/70"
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
                    data-office-handoff-btn="true"
                    onClick={() =>
                      void handleHandoffAntigravity(
                        bloatedAlertSession?.room ?? focusedLiveRoom,
                        liveTokens,
                      )
                    }
                    className={`flex h-[30px] flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-lg px-3 text-[11.5px] font-semibold transition-all active:scale-[0.97] ${
                      isBloated
                        ? "bg-amber-600 text-white shadow-xs hover:bg-amber-700 dark:bg-amber-500 dark:text-neutral-950 dark:hover:bg-amber-400"
                        : "bg-neutral-900 text-white shadow-xs hover:bg-neutral-800 dark:bg-neutral-100 dark:text-neutral-950 dark:hover:bg-white"
                    }`}
                    title={
                      bloatedAlertSession
                        ? `${bloatedAlertSession.room.topic_title} 上下文偏满 (${bloatedPct}%) · 点击编译确定性简报并无损开新窗`
                        : "编译确定性简报并在 Antigravity 无损开新窗"
                    }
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
                      className="flex h-full cursor-pointer items-center gap-1.5 px-2.5 text-[11px] font-medium text-neutral-800 transition-colors hover:bg-black/[0.05] active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40 dark:text-neutral-100 dark:hover:bg-white/[0.08]"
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
                      className="flex h-full cursor-pointer items-center border-l border-black/[0.08] px-2 font-mono text-[9.5px] text-neutral-500 transition-colors hover:bg-black/[0.06] hover:text-neutral-900 dark:border-white/[0.1] dark:text-neutral-400 dark:hover:bg-white/[0.09] dark:hover:text-neutral-100"
                    >
                      {thirdActionMode === "codex" ? "折叠" : "CDX"}
                    </button>
                  </div>
                </div>
              </motion.div>
            )}

            {/* ============================================================== */}
            {/* MODE 3 — USER-MINIMIZED COMPACT CAPSULE (188×48 win, 178×38)   */}
            {/* ============================================================== */}
            {pillState === "capsule" && (
              <motion.button
                key="capsule"
                data-pill-state="capsule"
                type="button"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.12 }}
                onPointerDown={handleCapsulePointerDown}
                onPointerMove={handleCapsulePointerMove}
                onPointerLeave={handleCapsulePointerLeave}
                onPointerUp={handleCapsulePointerUp}
                onPointerCancel={() => {
                  capsulePointerStartRef.current = null;
                }}
                onClick={handleCapsuleClick}
                title="点击展开桌宠办公室 · 拖拽移动"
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
                            standby={(sv.liveness ?? "running") === "idle"}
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

                  {/* Animated bouncing mini-bot pips when subagents are working/waiting */}
                  {liveVisibleSubagentCount > 0 && (
                    <span
                      aria-label={subagentSummaryHint || `${liveVisibleSubagentCount} 个子 Agent`}
                      className={`absolute -right-0.5 -bottom-0.5 z-10 flex items-center gap-[1.5px] rounded-full border border-white px-[3px] py-[1px] shadow-xs dark:border-[#16171C] ${
                        liveActiveSubagentCount > 0
                          ? "bg-emerald-500"
                          : "bg-slate-500"
                      }`}
                    >
                      <span
                        className={`h-[3px] w-[3px] rounded-full bg-white ${
                          liveActiveSubagentCount > 0 ? "office-minibot-pip" : ""
                        }`}
                      />
                      {liveVisibleSubagentCount > 1 && (
                        <span
                          className={`h-[3px] w-[3px] rounded-full bg-amber-200 ${
                            liveActiveSubagentCount > 0 ? "office-minibot-pip" : ""
                          }`}
                          style={
                            liveActiveSubagentCount > 0
                              ? { animationDelay: "180ms" }
                              : undefined
                          }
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
                      {liveSessionCount} 会话
                    </span>
                    {liveVisibleSubagentCount > 0 && (
                      <span
                        className={`shrink-0 font-medium ${
                          liveActiveSubagentCount > 0
                            ? "text-emerald-700 dark:text-emerald-300"
                            : "text-slate-500 dark:text-slate-400"
                        }`}
                      >
                        ·+{liveVisibleSubagentCount}子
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
            {/* MODE 4 — TRANSIENT GRAFTING HANDOFF TOAST (256×52 win, 246×42) */}
            {/* ============================================================== */}
            {pillState === "grafting" && grafting && (
              <motion.div
                key="grafting"
                data-pill-state="grafting"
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
