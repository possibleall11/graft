import {
  ArrowLeftRight,
  Check,
  ChevronLeft,
  ChevronRight,
  Clock,
  GitBranchPlus,
  Link2,
  Loader2,
  X,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
} from "react";
import { createPortal } from "react-dom";
import { api } from "../api";
import { isSessionBloated, shortenPath, toolBadge } from "../lib/format";
import { formatError } from "../lib/utils";
import type {
  ActiveSessionView,
  SessionLiveness,
  SubagentActivityView,
  Topic,
  Workspace,
} from "../types";

export interface SplitSessionResult {
  status: "ok" | "rebind_failed";
  createdTopic: Topic;
  errorMessage?: string;
}

export interface ActiveSessionsStripProps {
  activeSessionViews: ActiveSessionView[];
  workspaces: Workspace[];
  activeWorkspaceId: string | null;
  activeTopicId: string | null;
  activeWorkspaceTopics: Topic[];
  bloatThreshold: number;
  compact: boolean;
  dismissSignal?: number;
  reanchorKey?: string;
  onJumpToSession: (view: ActiveSessionView) => Promise<void> | void;
  onRebindSession: (
    view: ActiveSessionView,
    workspaceId: string,
    topicId: string,
    topicTitleHint?: string,
  ) => Promise<void>;
  onSplitSessionToNewTopic: (
    view: ActiveSessionView,
    workspaceId: string,
    topicTitle: string,
  ) => Promise<SplitSessionResult>;
  onPopoverOpenChange?: (open: boolean) => void;
}

interface SessionCluster {
  key: string;
  workspaceId: string | null;
  topicId: string | null;
  workspaceName: string | null;
  topicTitle: string | null;
  topicArchived: boolean;
  liveness: SessionLiveness;
  latestEventAt: string;
  isShared: boolean;
  sharedCount: number;
  isActiveTarget: boolean;
  members: ActiveSessionView[];
  liveSubagents: SubagentActivityView[];
}

const RUNNING_WINDOW_MS = 5 * 60_000;
const RECENT_WINDOW_MS = 60 * 60_000;

function resolveSessionLiveness(view: ActiveSessionView): SessionLiveness {
  if (view.liveness === "running" || view.liveness === "recent" || view.liveness === "idle") {
    return view.liveness;
  }
  if (view.subagents?.some((s) => s.status === "working")) return "running";
  const ts = Date.parse(view.session.last_event_at);
  if (Number.isFinite(ts)) {
    const ageMs = Math.max(0, Date.now() - ts);
    if (ageMs <= RUNNING_WINDOW_MS) return "running";
    if (ageMs <= RECENT_WINDOW_MS) return "recent";
  }
  if (view.subagents?.some((s) => s.status === "waiting")) return "recent";
  return "idle";
}

function livenessOrder(liveness: SessionLiveness): number {
  switch (liveness) {
    case "running":
      return 0;
    case "recent":
      return 1;
    case "idle":
      return 2;
  }
}

function getLiveSubagents(view: ActiveSessionView): SubagentActivityView[] {
  return (view.subagents ?? []).filter(
    (s) => s.status === "working" || s.status === "waiting",
  );
}

function formatSubagentsTooltip(subagents: SubagentActivityView[]): string {
  if (subagents.length === 0) return "";
  return subagents
    .map((s) => {
      const state = s.status === "working" ? "执行中" : "等待中";
      const focus = s.current_focus?.trim() || s.role;
      return `${s.name} (${state})${focus ? `: ${focus}` : ""}`;
    })
    .join("\n");
}

interface PopoverAnchor {
  sessionId: string;
  triggerRect: {
    top: number;
    bottom: number;
    left: number;
    right: number;
  };
  boundsRect: {
    left: number;
    right: number;
  } | null;
  initialRailScrollLeft: number;
}

const POPOVER_WIDTH = 276;
const POPOVER_EST_HEIGHT = 310;
const MAX_SPLIT_TOPIC_TITLE_LEN = 120;

function formatUsagePercent(ratio: number): string {
  if (!Number.isFinite(ratio) || ratio <= 0) return "0%";
  const pct = Math.min(999, Math.round(ratio * 100));
  return `${pct}%`;
}

function resolveSessionShortLabel(
  view: ActiveSessionView,
  activeWorkspaceId: string | null,
): { prefix: string | null; primary: string; archived: boolean } {
  const { session, workspace_name, topic_title, topic_archived } = view;
  if (!session.workspace_id) {
    return { prefix: null, primary: "未绑定工作区", archived: false };
  }
  const sameWorkspace = session.workspace_id === activeWorkspaceId;
  const topicText = topic_title?.trim() || "未分配议题";
  if (sameWorkspace) {
    return { prefix: null, primary: topicText, archived: topic_archived };
  }
  return {
    prefix: workspace_name?.trim() || "其他工作区",
    primary: topicText,
    archived: topic_archived,
  };
}

export function ActiveSessionsStrip({
  activeSessionViews,
  workspaces,
  activeWorkspaceId,
  activeTopicId,
  activeWorkspaceTopics,
  bloatThreshold,
  compact,
  dismissSignal = 0,
  reanchorKey = "",
  onJumpToSession,
  onRebindSession,
  onSplitSessionToNewTopic,
  onPopoverOpenChange,
}: ActiveSessionsStripProps) {
  const railRef = useRef<HTMLDivElement | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const triggerMapRef = useRef<Map<string, HTMLButtonElement>>(new Map());

  const [anchor, setAnchor] = useState<PopoverAnchor | null>(null);
  const [selectedWorkspaceId, setSelectedWorkspaceId] = useState<string | null>(null);
  const [workspaceTopics, setWorkspaceTopics] = useState<Topic[]>([]);
  const [loadingTopics, setLoadingTopics] = useState(false);
  const [topicsError, setTopicsError] = useState<string | null>(null);
  const [topicsRefreshNonce, setTopicsRefreshNonce] = useState(0);
  const [splitTitle, setSplitTitle] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [showIdleHistory, setShowIdleHistory] = useState(false);
  const [canScrollLeft, setCanScrollLeft] = useState(false);
  const [canScrollRight, setCanScrollRight] = useState(false);

  const isMountedRef = useRef(true);
  const topicsFetchSeqRef = useRef(0);
  const popoverSessionSeqRef = useRef(0);
  const submitBusyRef = useRef(false);
  const lastFetchedWorkspaceIdRef = useRef<string | null>(null);
  const anchorRef = useRef<PopoverAnchor | null>(null);
  const reanchorRafRef = useRef<number | null>(null);
  const reanchorTimerRef = useRef<number | null>(null);
  const activeWorkspaceIdRef = useRef(activeWorkspaceId);
  const activeWorkspaceTopicsRef = useRef(activeWorkspaceTopics);
  const prevDismissSignalRef = useRef(dismissSignal);
  const prevCompactRef = useRef(compact);
  const prevReanchorKeyRef = useRef(reanchorKey);

  anchorRef.current = anchor;
  activeWorkspaceIdRef.current = activeWorkspaceId;
  activeWorkspaceTopicsRef.current = activeWorkspaceTopics;

  const clearReanchorTimers = useCallback(() => {
    if (reanchorRafRef.current !== null) {
      window.cancelAnimationFrame(reanchorRafRef.current);
      reanchorRafRef.current = null;
    }
    if (reanchorTimerRef.current !== null) {
      window.clearTimeout(reanchorTimerRef.current);
      reanchorTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      topicsFetchSeqRef.current += 1;
      popoverSessionSeqRef.current += 1;
      clearReanchorTimers();
    };
  }, [clearReanchorTimers]);

  const targetView = useMemo(
    () =>
      anchor
        ? activeSessionViews.find((v) => v.session.id === anchor.sessionId) ?? null
        : null,
    [activeSessionViews, anchor],
  );

  const popoverOpen = Boolean(anchor && targetView);

  useEffect(() => {
    onPopoverOpenChange?.(popoverOpen);
  }, [onPopoverOpenChange, popoverOpen]);

  const closePopover = useCallback(() => {
    popoverSessionSeqRef.current += 1;
    topicsFetchSeqRef.current += 1;
    lastFetchedWorkspaceIdRef.current = null;
    clearReanchorTimers();
    setAnchor(null);
    setSubmitError(null);
    setTopicsError(null);
    setSplitTitle("");
  }, [clearReanchorTimers]);

  // Close popover cleanly if its target session disappears (e.g. deactivated after handoff)
  useEffect(() => {
    if (anchor && !targetView) {
      closePopover();
    }
  }, [anchor, closePopover, targetView]);

  // Partition live vs historical idle sessions BEFORE clustering so mixed live+idle sessions
  // on the same topic never inflate `共享 · N` or bypass `历史 · N` collapsing.
  // Focused idle sessions stay visible up front only when no live session already occupies that topic.
  const {
    primaryClusters,
    idleClusters,
    runningSessionCount,
    recentSessionCount,
    idleSessionCount,
    totalLiveSubagents,
  } = useMemo(() => {
    let runningCount = 0;
    let recentCount = 0;
    let liveSubCount = 0;

    const liveTopicKeys = new Set<string>();
    const classified = activeSessionViews.map((view) => {
      const liveness = resolveSessionLiveness(view);
      if (liveness === "running") runningCount += 1;
      else if (liveness === "recent") recentCount += 1;
      const liveSubs = getLiveSubagents(view);
      liveSubCount += liveSubs.length;

      const wsId = view.session.workspace_id;
      const tid = view.session.topic_id;
      const hasResolvedTarget = Boolean(
        wsId && tid && view.workspace_name && view.topic_title,
      );
      const topicPairKey = hasResolvedTarget ? `${wsId}::${tid}` : null;
      if (topicPairKey && liveness !== "idle") {
        liveTopicKeys.add(topicPairKey);
      }
      const isFocused = Boolean(
        activeWorkspaceId &&
          activeTopicId &&
          wsId === activeWorkspaceId &&
          tid === activeTopicId,
      );
      return { view, liveness, liveSubs, hasResolvedTarget, topicPairKey, isFocused };
    });

    const buildClusters = (
      entries: typeof classified,
      mode: "primary" | "idle",
    ): SessionCluster[] => {
      const map = new Map<string, SessionCluster>();
      const list: SessionCluster[] = [];

      for (const item of entries) {
        const { view, liveness, liveSubs, topicPairKey, isFocused } = item;
        const key = topicPairKey
          ? `${mode}::${topicPairKey}`
          : `${mode}::solo::${view.session.id}`;
        const viewSharedMetric =
          mode === "primary" && liveness !== "idle"
            ? (view.live_shared_topic_session_count ?? 0)
            : 0;

        let cluster = map.get(key);
        if (!cluster) {
          cluster = {
            key,
            workspaceId: view.session.workspace_id,
            topicId: view.session.topic_id,
            workspaceName: view.workspace_name,
            topicTitle: view.topic_title,
            topicArchived: view.topic_archived,
            liveness,
            latestEventAt: view.session.last_event_at,
            isShared: false,
            sharedCount: viewSharedMetric,
            isActiveTarget: isFocused,
            members: [],
            liveSubagents: [],
          };
          map.set(key, cluster);
          list.push(cluster);
        }

        cluster.members.push(view);
        if (livenessOrder(liveness) < livenessOrder(cluster.liveness)) {
          cluster.liveness = liveness;
        }
        if (view.session.last_event_at > cluster.latestEventAt) {
          cluster.latestEventAt = view.session.last_event_at;
        }
        if (viewSharedMetric > cluster.sharedCount) {
          cluster.sharedCount = viewSharedMetric;
        }
        if (!cluster.workspaceName && view.workspace_name) {
          cluster.workspaceName = view.workspace_name;
        }
        if (!cluster.topicTitle && view.topic_title) {
          cluster.topicTitle = view.topic_title;
        }
        if (view.topic_archived) {
          cluster.topicArchived = true;
        }
        for (const sub of liveSubs) {
          if (!cluster.liveSubagents.some((s) => s.id === sub.id)) {
            cluster.liveSubagents.push(sub);
          }
        }
      }

      for (const cluster of list) {
        cluster.members.sort((a, b) => {
          const lDiff =
            livenessOrder(resolveSessionLiveness(a)) -
            livenessOrder(resolveSessionLiveness(b));
          if (lDiff !== 0) return lDiff;
          return b.session.last_event_at.localeCompare(a.session.last_event_at);
        });
        const hasResolvedTarget = Boolean(
          cluster.workspaceId &&
            cluster.topicId &&
            cluster.workspaceName &&
            cluster.topicTitle,
        );
        const liveCount =
          mode === "primary" && cluster.liveness !== "idle"
            ? Math.max(cluster.members.length, cluster.sharedCount)
            : cluster.members.length;
        cluster.sharedCount = hasResolvedTarget ? liveCount : 0;
        cluster.isShared = hasResolvedTarget && cluster.members.length >= 2;
      }

      const clusterTier = (c: SessionCluster): number => {
        if (c.liveness === "running") return 0;
        if (c.liveness === "recent") return 1;
        if (c.isActiveTarget) return 2;
        return 3;
      };

      list.sort((a, b) => {
        const tierDiff = clusterTier(a) - clusterTier(b);
        if (tierDiff !== 0) return tierDiff;
        const focusDiff = (b.isActiveTarget ? 1 : 0) - (a.isActiveTarget ? 1 : 0);
        if (focusDiff !== 0) return focusDiff;
        return b.latestEventAt.localeCompare(a.latestEventAt);
      });

      return list;
    };

    const primaryEntries = classified.filter(
      (item) =>
        item.liveness !== "idle" ||
        (item.isFocused && !(item.topicPairKey && liveTopicKeys.has(item.topicPairKey))),
    );
    const idleEntries = classified.filter(
      (item) =>
        item.liveness === "idle" &&
        !(item.isFocused && !(item.topicPairKey && liveTopicKeys.has(item.topicPairKey))),
    );

    const primary = buildClusters(primaryEntries, "primary");
    const idle = buildClusters(idleEntries, "idle");

    return {
      primaryClusters: primary,
      idleClusters: idle,
      runningSessionCount: runningCount,
      recentSessionCount: recentCount,
      idleSessionCount: idleEntries.length,
      totalLiveSubagents: liveSubCount,
    };
  }, [activeSessionViews, activeTopicId, activeWorkspaceId]);

  const clusters = useMemo(
    () => (showIdleHistory ? [...primaryClusters, ...idleClusters] : primaryClusters),
    [idleClusters, primaryClusters, showIdleHistory],
  );

  const hasSessions = activeSessionViews.length > 0;

  const updateRailOverflow = useCallback(() => {
    const rail = railRef.current;
    if (!rail) {
      setCanScrollLeft(false);
      setCanScrollRight(false);
      return;
    }
    const maxScroll = Math.max(0, rail.scrollWidth - rail.clientWidth);
    setCanScrollLeft(rail.scrollLeft > 2);
    setCanScrollRight(maxScroll - rail.scrollLeft > 2);
  }, []);

  // Non-passive wheel listener: vertical mouse-wheel smoothly scrolls the horizontal rail
  // while keeping native trackpad horizontal deltaX completely intact.
  useEffect(() => {
    if (!hasSessions) return;
    const rail = railRef.current;
    if (!rail) return;

    const onWheel = (e: WheelEvent) => {
      if (Math.abs(e.deltaY) <= Math.abs(e.deltaX)) return;
      const maxScroll = rail.scrollWidth - rail.clientWidth;
      if (maxScroll <= 1) return;

      const delta =
        e.deltaMode === 1
          ? e.deltaY * 24
          : e.deltaMode === 2
            ? e.deltaY * rail.clientWidth
            : e.deltaY;
      const prev = rail.scrollLeft;
      const next = Math.max(0, Math.min(maxScroll, prev + delta));
      if (Math.abs(next - prev) > 0.5) {
        rail.scrollLeft = next;
        e.preventDefault();
        updateRailOverflow();
      }
    };

    rail.addEventListener("wheel", onWheel, { passive: false });
    updateRailOverflow();

    let ro: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined") {
      ro = new ResizeObserver(() => updateRailOverflow());
      ro.observe(rail);
    }

    return () => {
      rail.removeEventListener("wheel", onWheel);
      ro?.disconnect();
    };
  }, [hasSessions, updateRailOverflow]);

  useEffect(() => {
    if (!hasSessions) return;
    const raf = window.requestAnimationFrame(() => updateRailOverflow());
    return () => window.cancelAnimationFrame(raf);
  }, [
    activeSessionViews,
    clusters.length,
    compact,
    hasSessions,
    idleClusters.length,
    showIdleHistory,
    updateRailOverflow,
  ]);

  const scrollRailBy = useCallback((delta: number) => {
    const rail = railRef.current;
    if (!rail) return;
    rail.scrollBy({ left: delta, behavior: "smooth" });
  }, []);

  const distinctWorkspaceCount = useMemo(() => {
    const ids = new Set<string>();
    for (const view of activeSessionViews) {
      if (view.session.workspace_id) ids.add(view.session.workspace_id);
    }
    return ids.size;
  }, [activeSessionViews]);

  const topicSessionCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const view of activeSessionViews) {
      if (view.session.workspace_id && view.session.topic_id) {
        const key = `${view.session.workspace_id}::${view.session.topic_id}`;
        counts.set(key, (counts.get(key) ?? 0) + 1);
      }
    }
    return counts;
  }, [activeSessionViews]);

  // Promote workspaces & topics strictly in `running (0) > recent (1) > focused (2) > idle/none (3)` order
  const sortedPopoverWorkspaces = useMemo(() => {
    const bestTierByWs = new Map<string, number>();
    for (const view of activeSessionViews) {
      const wsId = view.session.workspace_id;
      if (!wsId) continue;
      const t = livenessOrder(resolveSessionLiveness(view));
      const prev = bestTierByWs.get(wsId);
      if (prev === undefined || t < prev) bestTierByWs.set(wsId, t);
    }
    const rankWs = (wsId: string): number => {
      const t = bestTierByWs.get(wsId);
      if (t === 0) return 0;
      if (t === 1) return 1;
      if (wsId === activeWorkspaceId) return 2;
      return 3;
    };
    return [...workspaces].sort((a, b) => {
      const rDiff = rankWs(a.id) - rankWs(b.id);
      if (rDiff !== 0) return rDiff;
      return b.updated_at.localeCompare(a.updated_at);
    });
  }, [activeSessionViews, activeWorkspaceId, workspaces]);

  const sortedPopoverTopics = useMemo(() => {
    if (!selectedWorkspaceId) return workspaceTopics;
    const bestTierByTopic = new Map<string, number>();
    for (const view of activeSessionViews) {
      if (view.session.workspace_id !== selectedWorkspaceId || !view.session.topic_id) continue;
      const t = livenessOrder(resolveSessionLiveness(view));
      const prev = bestTierByTopic.get(view.session.topic_id);
      if (prev === undefined || t < prev) bestTierByTopic.set(view.session.topic_id, t);
    }
    const rankTopic = (tid: string): number => {
      const t = bestTierByTopic.get(tid);
      if (t === 0) return 0;
      if (t === 1) return 1;
      if (tid === activeTopicId) return 2;
      return 3;
    };
    return [...workspaceTopics].sort((a, b) => {
      const rDiff = rankTopic(a.id) - rankTopic(b.id);
      if (rDiff !== 0) return rDiff;
      return b.updated_at.localeCompare(a.updated_at);
    });
  }, [activeSessionViews, activeTopicId, selectedWorkspaceId, workspaceTopics]);

  const openRebindPopover = useCallback(
    (view: ActiveSessionView, triggerEl: HTMLElement | null) => {
      if (submitBusyRef.current) return;
      if (anchor?.sessionId === view.session.id) {
        closePopover();
        return;
      }
      const rect = triggerEl?.getBoundingClientRect();
      if (!rect) return;
      const surfaceRect =
        triggerEl?.closest(".graft-main-surface")?.getBoundingClientRect() ?? null;

      const defaultWsId =
        (view.session.workspace_id &&
        workspaces.some((w) => w.id === view.session.workspace_id)
          ? view.session.workspace_id
          : null) ??
        activeWorkspaceId ??
        workspaces[0]?.id ??
        null;

      popoverSessionSeqRef.current += 1;
      lastFetchedWorkspaceIdRef.current = null;
      setSelectedWorkspaceId(defaultWsId);
      setSplitTitle("");
      setSubmitError(null);
      setTopicsError(null);
      setAnchor({
        sessionId: view.session.id,
        triggerRect: {
          top: rect.top,
          bottom: rect.bottom,
          left: rect.left,
          right: rect.right,
        },
        boundsRect: surfaceRect
          ? { left: surfaceRect.left, right: surfaceRect.right }
          : null,
        initialRailScrollLeft: railRef.current?.scrollLeft ?? 0,
      });
    },
    [activeWorkspaceId, anchor?.sessionId, closePopover, workspaces],
  );

  // Dismiss popover cleanly when parent overlays open, shortcuts fire, or panel mode changes
  useEffect(() => {
    if (prevDismissSignalRef.current === dismissSignal) return;
    prevDismissSignalRef.current = dismissSignal;
    if (anchor) {
      closePopover();
    }
  }, [anchor, closePopover, dismissSignal]);

  useEffect(() => {
    if (prevCompactRef.current === compact) return;
    prevCompactRef.current = compact;
    if (anchor) {
      closePopover();
    }
  }, [anchor, closePopover, compact]);

  // Re-anchor smoothly whenever layout above the strip shifts (e.g. AutoFollowNotice appearing
  // or auto-dismissing after 8s) so typing in `splitTitle` or viewing a `rebind_failed` prompt
  // is never interrupted. Deliberately omits `anchor` from deps so frame-1 rAF never cancels
  // the 220ms post-exit timer.
  useEffect(() => {
    if (prevReanchorKeyRef.current === reanchorKey) return;
    prevReanchorKeyRef.current = reanchorKey;
    clearReanchorTimers();

    const initialAnchor = anchorRef.current;
    if (!initialAnchor) return;

    const sessionId = initialAnchor.sessionId;
    const remeasure = () => {
      if (!isMountedRef.current) return;
      const current = anchorRef.current;
      if (!current || current.sessionId !== sessionId) return;
      const triggerEl = triggerMapRef.current.get(sessionId);
      if (!triggerEl) {
        if (!submitBusyRef.current) {
          closePopover();
        }
        return;
      }
      const rect = triggerEl.getBoundingClientRect();
      if (rect.width === 0 && rect.height === 0) {
        if (!submitBusyRef.current) {
          closePopover();
        }
        return;
      }
      const surfaceRect =
        triggerEl.closest(".graft-main-surface")?.getBoundingClientRect() ?? null;
      const nextBounds = surfaceRect
        ? { left: surfaceRect.left, right: surfaceRect.right }
        : null;
      setAnchor((cur) => {
        if (!cur || cur.sessionId !== sessionId) return cur;
        const sameTrigger =
          cur.triggerRect.top === rect.top &&
          cur.triggerRect.bottom === rect.bottom &&
          cur.triggerRect.left === rect.left &&
          cur.triggerRect.right === rect.right;
        const sameBounds =
          (cur.boundsRect === null && nextBounds === null) ||
          (cur.boundsRect !== null &&
            nextBounds !== null &&
            cur.boundsRect.left === nextBounds.left &&
            cur.boundsRect.right === nextBounds.right);
        if (sameTrigger && sameBounds) return cur;
        return {
          ...cur,
          triggerRect: {
            top: rect.top,
            bottom: rect.bottom,
            left: rect.left,
            right: rect.right,
          },
          boundsRect: nextBounds,
        };
      });
    };

    reanchorRafRef.current = window.requestAnimationFrame(() => {
      reanchorRafRef.current = null;
      remeasure();
    });
    reanchorTimerRef.current = window.setTimeout(() => {
      reanchorTimerRef.current = null;
      remeasure();
    }, 220);
  }, [clearReanchorTimers, closePopover, reanchorKey]);

  // Load active topics whenever popover opens, selectedWorkspaceId changes, or explicit refresh fires
  useEffect(() => {
    if (!popoverOpen || !selectedWorkspaceId) {
      topicsFetchSeqRef.current += 1;
      lastFetchedWorkspaceIdRef.current = null;
      setWorkspaceTopics([]);
      setLoadingTopics(false);
      setTopicsError(null);
      return;
    }

    const seq = ++topicsFetchSeqRef.current;
    const switchedWorkspace = lastFetchedWorkspaceIdRef.current !== selectedWorkspaceId;
    lastFetchedWorkspaceIdRef.current = selectedWorkspaceId;

    if (switchedWorkspace) {
      if (selectedWorkspaceId === activeWorkspaceIdRef.current) {
        setWorkspaceTopics(
          activeWorkspaceTopicsRef.current.filter((t) => t.status !== "archived"),
        );
      } else {
        setWorkspaceTopics([]);
      }
    }
    setLoadingTopics(true);
    setTopicsError(null);

    void api
      .listTopics(selectedWorkspaceId, false)
      .then((list) => {
        if (!isMountedRef.current || topicsFetchSeqRef.current !== seq) return;
        setWorkspaceTopics(list.filter((t) => t.status !== "archived"));
      })
      .catch((err) => {
        if (!isMountedRef.current || topicsFetchSeqRef.current !== seq) return;
        setTopicsError(formatError(err, "加载工作区议题失败"));
      })
      .finally(() => {
        if (isMountedRef.current && topicsFetchSeqRef.current === seq) {
          setLoadingTopics(false);
        }
      });

    return () => {
      topicsFetchSeqRef.current += 1;
    };
  }, [popoverOpen, selectedWorkspaceId, topicsRefreshNonce]);

  // Dismiss popover on outside click, Escape, or window resize (guarded against mid-submit loss)
  useEffect(() => {
    if (!popoverOpen || !anchor) return;
    const onMouseDown = (e: MouseEvent) => {
      if (submitBusyRef.current) return;
      const target = e.target as globalThis.Node;
      if (popoverRef.current?.contains(target)) return;
      const triggerEl = triggerMapRef.current.get(anchor.sessionId);
      if (triggerEl?.contains(target)) return;
      closePopover();
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        if (!submitBusyRef.current) {
          closePopover();
        }
      }
    };
    const onResize = () => {
      if (!submitBusyRef.current) {
        closePopover();
      }
    };
    window.addEventListener("mousedown", onMouseDown);
    window.addEventListener("keydown", onKeyDown, true);
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("mousedown", onMouseDown);
      window.removeEventListener("keydown", onKeyDown, true);
      window.removeEventListener("resize", onResize);
    };
  }, [anchor, closePopover, popoverOpen]);

  const handleSelectRebindTopic = async (topic: Topic) => {
    if (!targetView || !selectedWorkspaceId || submitBusyRef.current) return;
    if (
      targetView.session.workspace_id === selectedWorkspaceId &&
      targetView.session.topic_id === topic.id
    ) {
      closePopover();
      return;
    }
    const openSeq = popoverSessionSeqRef.current;
    submitBusyRef.current = true;
    setSubmitting(true);
    setSubmitError(null);
    try {
      await onRebindSession(targetView, selectedWorkspaceId, topic.id, topic.title);
      if (isMountedRef.current && popoverSessionSeqRef.current === openSeq) {
        closePopover();
      }
    } catch (err) {
      if (isMountedRef.current && popoverSessionSeqRef.current === openSeq) {
        setSubmitError(formatError(err, "改绑会话议题失败"));
      }
    } finally {
      submitBusyRef.current = false;
      if (isMountedRef.current) {
        setSubmitting(false);
      }
    }
  };

  const handleSplitSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const title = splitTitle.trim();
    if (!title || !targetView || !selectedWorkspaceId || submitBusyRef.current) return;
    if (/[\x00-\x1f\x7f]/.test(title)) {
      setSubmitError("话题标题不能包含控制字符");
      return;
    }
    if (title.length > MAX_SPLIT_TOPIC_TITLE_LEN) {
      setSubmitError(`话题标题不能超过 ${MAX_SPLIT_TOPIC_TITLE_LEN} 个字符`);
      return;
    }

    const openSeq = popoverSessionSeqRef.current;
    submitBusyRef.current = true;
    setSubmitting(true);
    setSubmitError(null);
    try {
      const result = await onSplitSessionToNewTopic(
        targetView,
        selectedWorkspaceId,
        title,
      );
      if (!isMountedRef.current || popoverSessionSeqRef.current !== openSeq) return;
      if (result.status === "rebind_failed") {
        setSplitTitle("");
        setWorkspaceTopics((prev) =>
          prev.some((t) => t.id === result.createdTopic.id)
            ? prev
            : [result.createdTopic, ...prev],
        );
        setTopicsRefreshNonce((n) => n + 1);
        setSubmitError(
          `已创建新话题「${result.createdTopic.title}」，但改绑会话失败：${result.errorMessage ?? "请重试"}。请直接点击上方新话题重试绑定。`,
        );
        return;
      }
      closePopover();
    } catch (err) {
      if (isMountedRef.current && popoverSessionSeqRef.current === openSeq) {
        setSubmitError(formatError(err, "新建并拆分话题失败"));
      }
    } finally {
      submitBusyRef.current = false;
      if (isMountedRef.current) {
        setSubmitting(false);
      }
    }
  };

  if (activeSessionViews.length === 0) {
    return null;
  }

  // Compute non-clipped fixed coordinates for the portaled popover
  const popoverStyle = (() => {
    if (!anchor || typeof window === "undefined") return null;
    const minX = Math.max(8, (anchor.boundsRect?.left ?? 0) + 8);
    const maxX = Math.min(
      window.innerWidth - POPOVER_WIDTH - 8,
      (anchor.boundsRect?.right ?? window.innerWidth) - POPOVER_WIDTH - 8,
    );
    const preferredLeft = anchor.triggerRect.right - POPOVER_WIDTH;
    const left =
      maxX >= minX
        ? Math.min(Math.max(preferredLeft, minX), maxX)
        : Math.max(8, window.innerWidth - POPOVER_WIDTH - 8);

    const spaceBelow = window.innerHeight - anchor.triggerRect.bottom - 10;
    const openAbove =
      spaceBelow < POPOVER_EST_HEIGHT && anchor.triggerRect.top > POPOVER_EST_HEIGHT;

    if (openAbove) {
      return {
        left,
        bottom: window.innerHeight - anchor.triggerRect.top + 6,
        width: POPOVER_WIDTH,
      } as const;
    }
    return {
      left,
      top: anchor.triggerRect.bottom + 6,
      width: POPOVER_WIDTH,
    } as const;
  })();

  const renderSessionChip = (view: ActiveSessionView, inSharedCluster: boolean) => {
    const { session } = view;
    const liveness = resolveSessionLiveness(view);
    const isRunning = liveness === "running";
    const isIdle = liveness === "idle";
    const liveSubagents = getLiveSubagents(view);
    const isCurrentActive = Boolean(
      activeWorkspaceId &&
        activeTopicId &&
        session.workspace_id === activeWorkspaceId &&
        session.topic_id === activeTopicId,
    );
    const bloated = isSessionBloated(view, bloatThreshold);
    const label = resolveSessionShortLabel(view, activeWorkspaceId);
    const isMenuOpen = anchor?.sessionId === session.id;
    const pctText = formatUsagePercent(view.usage_ratio);
    const livenessLabel =
      liveness === "running" ? "进行中" : liveness === "recent" ? "近期活跃" : "历史闲置";
    const tooltipParts = [
      `${toolBadge(session.tool)} (${livenessLabel})`,
      view.workspace_name ?? "未绑定工作区",
      view.topic_title
        ? `${view.topic_title}${view.topic_archived ? " (已归档)" : ""}`
        : "未分配议题",
      `${pctText} (${session.input_tokens.toLocaleString()} / ${view.context_limit.toLocaleString()} tok)`,
    ];
    if (view.model) tooltipParts.push(view.model);
    if (view.shared_topic_session_count >= 2) {
      tooltipParts.push(`共享话题 · ${view.shared_topic_session_count} 会话`);
    }
    if (liveSubagents.length > 0) {
      tooltipParts.push(`子Agent:\n${formatSubagentsTooltip(liveSubagents)}`);
    }

    const handleMainClick = () => {
      if (submitBusyRef.current) return;
      if (!session.workspace_id) {
        const triggerEl = triggerMapRef.current.get(session.id) ?? null;
        openRebindPopover(view, triggerEl);
        return;
      }
      void onJumpToSession(view);
    };

    return (
      <div
        key={session.id}
        data-tauri-drag-region="false"
        className={`inline-flex h-[24px] shrink-0 items-center transition-colors ${
          isIdle && !isCurrentActive ? "opacity-65 hover:opacity-100" : ""
        } ${
          inSharedCluster
            ? `rounded-[4px] ${
                isMenuOpen
                  ? "bg-black/[0.08] dark:bg-white/[0.12]"
                  : "hover:bg-black/[0.045] dark:hover:bg-white/[0.06]"
              }`
            : `rounded-md border ${
                isCurrentActive
                  ? "border-black/[0.20] bg-black/[0.06] dark:border-white/[0.22] dark:bg-white/[0.09]"
                  : isMenuOpen
                    ? "border-black/[0.18] bg-black/[0.05] dark:border-white/[0.20] dark:bg-white/[0.07]"
                    : "border-black/[0.09] hover:border-black/[0.15] hover:bg-black/[0.035] dark:border-white/[0.11] dark:hover:border-white/[0.17] dark:hover:bg-white/[0.05]"
              }`
        }`}
      >
        <button
          type="button"
          data-tauri-drag-region="false"
          onClick={handleMainClick}
          title={tooltipParts.join(" · ")}
          className="inline-flex h-full items-center gap-1.5 pl-1.5 pr-1 text-left outline-none"
        >
          {isRunning ? (
            <span
              className="graft-live-dot h-[5.5px] w-[5.5px] shrink-0 rounded-full bg-emerald-500 dark:bg-emerald-400"
              aria-label="进行中"
            />
          ) : !inSharedCluster && isCurrentActive ? (
            <span
              className="h-[5px] w-[5px] shrink-0 rounded-full bg-neutral-900 dark:bg-neutral-100"
              aria-label="当前聚焦议题"
            />
          ) : null}
          <span className="rounded border border-black/[0.09] px-1 py-[0.5px] font-mono text-[9px] font-medium leading-none text-neutral-600 dark:border-white/[0.11] dark:text-neutral-300">
            {toolBadge(session.tool)}
          </span>
          {!inSharedCluster && (
            <span
              className={`truncate text-[10.5px] leading-none ${
                compact ? "max-w-[86px]" : "max-w-[132px]"
              } ${
                isCurrentActive
                  ? "font-medium text-[#111113] dark:text-[#F5F5F7]"
                  : "text-neutral-600 dark:text-neutral-300"
              }`}
            >
              {label.prefix && (
                <>
                  <span className="font-mono text-[9.5px] text-neutral-400 dark:text-neutral-500">
                    {label.prefix}
                  </span>
                  <span className="mx-0.5 text-neutral-300 dark:text-neutral-600">·</span>
                </>
              )}
              <span>{label.primary}</span>
              {label.archived && (
                <span className="ml-0.5 font-mono text-[9px] text-amber-700 dark:text-amber-400">
                  (归档)
                </span>
              )}
            </span>
          )}
          <span
            className={`shrink-0 font-mono text-[9.5px] leading-none tabular-nums ${
              bloated
                ? "font-medium text-amber-700 dark:text-amber-400"
                : "text-neutral-500 dark:text-neutral-400"
            }`}
          >
            {pctText}
          </span>
          {liveSubagents.length > 0 && (
            <span
              title={`执行中子Agent:\n${formatSubagentsTooltip(liveSubagents)}`}
              className="shrink-0 rounded border border-emerald-600/25 bg-emerald-600/[0.07] px-1 py-[0.5px] font-mono text-[9px] font-medium leading-none tabular-nums text-emerald-700 dark:border-emerald-400/25 dark:bg-emerald-400/[0.10] dark:text-emerald-300"
            >
              +{liveSubagents.length} 子
            </span>
          )}
        </button>

        <span className="h-3 w-px shrink-0 bg-black/[0.08] dark:bg-white/[0.10]" />

        <button
          ref={(el) => {
            if (el) triggerMapRef.current.set(session.id, el);
            else triggerMapRef.current.delete(session.id);
          }}
          type="button"
          data-tauri-drag-region="false"
          aria-label={`调整 ${toolBadge(session.tool)} 会话所属议题`}
          aria-expanded={isMenuOpen}
          title="合入其他议题或拆分为新话题"
          onClick={(e) => {
            e.stopPropagation();
            openRebindPopover(view, e.currentTarget);
          }}
          className={`flex h-full w-[20px] shrink-0 items-center justify-center rounded-r-[4px] transition-colors ${
            isMenuOpen
              ? "bg-black/[0.08] text-neutral-950 dark:bg-white/[0.14] dark:text-white"
              : "text-neutral-400 hover:bg-black/[0.05] hover:text-neutral-900 dark:text-neutral-500 dark:hover:bg-white/[0.08] dark:hover:text-neutral-100"
          }`}
        >
          <ArrowLeftRight className="h-2.5 w-2.5" strokeWidth={1.25} />
        </button>
      </div>
    );
  };

  return (
    <section
      aria-label="并发活跃会话"
      data-tauri-drag-region="false"
      className="flex shrink-0 flex-col gap-1 border-b border-black/[0.08] px-3 py-1.5 dark:border-white/[0.10]"
    >
      {/* Compact hairline meta header */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-1.5">
          {runningSessionCount > 0 ? (
            <>
              <span className="graft-live-dot h-[5.5px] w-[5.5px] shrink-0 rounded-full bg-emerald-500 dark:bg-emerald-400" />
              <span className="text-[10px] font-medium text-emerald-700 dark:text-emerald-400">
                进行中
              </span>
              <span className="font-mono text-[10px] font-medium tabular-nums text-neutral-700 dark:text-neutral-200">
                {runningSessionCount}
              </span>
              {totalLiveSubagents > 0 && (
                <span className="font-mono text-[9.5px] tabular-nums text-neutral-500 dark:text-neutral-400">
                  · +{totalLiveSubagents} 子
                </span>
              )}
            </>
          ) : recentSessionCount > 0 ? (
            <>
              <span className="font-mono text-[9.5px] uppercase tracking-wider text-neutral-500 dark:text-neutral-400">
                近期活跃
              </span>
              <span className="font-mono text-[10px] font-medium tabular-nums text-neutral-700 dark:text-neutral-200">
                {recentSessionCount}
              </span>
              {totalLiveSubagents > 0 && (
                <span className="font-mono text-[9.5px] tabular-nums text-neutral-500 dark:text-neutral-400">
                  · +{totalLiveSubagents} 子
                </span>
              )}
            </>
          ) : (
            <>
              <span className="font-mono text-[9.5px] uppercase tracking-wider text-neutral-500 dark:text-neutral-400">
                历史会话
              </span>
              <span className="font-mono text-[10px] font-medium tabular-nums text-neutral-700 dark:text-neutral-200">
                {activeSessionViews.length}
              </span>
            </>
          )}
        </div>
        <span className="truncate font-mono text-[9.5px] tabular-nums text-neutral-400 dark:text-neutral-500">
          {runningSessionCount === 0 && recentSessionCount === 0
            ? "超过 60 分钟 · 点击展开查看"
            : distinctWorkspaceCount > 1
              ? `${distinctWorkspaceCount} 工作区 · ${primaryClusters.length} 活跃议题`
              : primaryClusters.length > 1
                ? `${primaryClusters.length} 个活跃议题`
                : primaryClusters[0]?.isShared
                  ? "同议题协同"
                  : "滚轮左右滑动 · 点击跳转"}
        </span>
      </div>

      {/* Horizontal scrollable session rail with mouse-wheel support + overflow edge cues */}
      <div className="relative flex items-center">
        {canScrollLeft && (
          <button
            type="button"
            data-tauri-drag-region="false"
            aria-label="向左滚动活跃会话"
            onClick={() => scrollRailBy(-168)}
            className="graft-elevated-surface absolute left-0 z-10 flex h-[24px] w-5 items-center justify-center rounded-md border border-black/[0.10] text-neutral-600 shadow-sm transition-colors hover:text-neutral-950 dark:border-white/[0.12] dark:text-neutral-300 dark:hover:text-white"
          >
            <ChevronLeft className="h-3 w-3" strokeWidth={1.25} />
          </button>
        )}

        <div
          ref={railRef}
          onScroll={() => {
            updateRailOverflow();
            if (!anchor || !railRef.current || submitBusyRef.current) return;
            if (Math.abs(railRef.current.scrollLeft - anchor.initialRailScrollLeft) > 6) {
              closePopover();
            }
          }}
          className="graft-scroll graft-scroll-rail flex w-full items-center gap-1.5 overflow-x-auto overscroll-contain pb-0.5"
        >
          {clusters.length === 0 && idleSessionCount > 0 && (
            <span className="shrink-0 font-mono text-[10px] text-neutral-400 dark:text-neutral-500">
              暂无进行中
            </span>
          )}

          {clusters.map((cluster) => {
            if (!cluster.isShared) {
              return renderSessionChip(cluster.members[0], false);
            }

            const clusterLabel = resolveSessionShortLabel(cluster.members[0], activeWorkspaceId);
            const clusterRunning = cluster.liveness === "running";
            const clusterIdle = cluster.liveness === "idle";
            const clusterTooltipParts = [
              `共享话题 · ${cluster.sharedCount} 个会话共用「${cluster.workspaceName ?? ""} · ${cluster.topicTitle ?? ""}${cluster.topicArchived ? " (已归档)" : ""}」`,
            ];
            if (cluster.liveSubagents.length > 0) {
              clusterTooltipParts.push(
                `活跃子Agent:\n${formatSubagentsTooltip(cluster.liveSubagents)}`,
              );
            }

            return (
              <div
                key={cluster.key}
                data-tauri-drag-region="false"
                className={`inline-flex shrink-0 items-center gap-1 rounded-md border p-[2px] ${
                  clusterIdle && !cluster.isActiveTarget ? "opacity-65 hover:opacity-100" : ""
                } ${
                  cluster.isActiveTarget
                    ? "border-black/[0.20] bg-black/[0.04] dark:border-white/[0.22] dark:bg-white/[0.06]"
                    : "border-black/[0.11] bg-black/[0.015] dark:border-white/[0.13] dark:bg-white/[0.025]"
                }`}
              >
                <button
                  type="button"
                  data-tauri-drag-region="false"
                  onClick={() => {
                    if (submitBusyRef.current) return;
                    void onJumpToSession(cluster.members[0]);
                  }}
                  title={clusterTooltipParts.join("\n")}
                  className="inline-flex h-[24px] shrink-0 items-center gap-1 rounded-[4px] bg-black/[0.045] px-1.5 text-[10px] text-neutral-700 transition-colors hover:bg-black/[0.08] hover:text-neutral-950 dark:bg-white/[0.07] dark:text-neutral-200 dark:hover:bg-white/[0.12] dark:hover:text-white"
                >
                  {clusterRunning ? (
                    <span
                      className="graft-live-dot h-[5.5px] w-[5.5px] shrink-0 rounded-full bg-emerald-500 dark:bg-emerald-400"
                      aria-label="进行中"
                    />
                  ) : cluster.isActiveTarget ? (
                    <span
                      className="h-[5px] w-[5px] shrink-0 rounded-full bg-neutral-900 dark:bg-neutral-100"
                      aria-label="当前聚焦议题"
                    />
                  ) : null}
                  <Link2 className="h-2.5 w-2.5 shrink-0 opacity-80" strokeWidth={1.25} />
                  <span className="shrink-0 font-mono text-[9.5px] font-medium tabular-nums">
                    共享 · {cluster.sharedCount}
                  </span>
                  <span className="text-neutral-300 dark:text-neutral-600">·</span>
                  <span
                    className={`truncate text-[10.5px] leading-none ${
                      compact ? "max-w-[74px]" : "max-w-[116px]"
                    } ${
                      cluster.isActiveTarget
                        ? "font-medium text-[#111113] dark:text-[#F5F5F7]"
                        : "text-neutral-600 dark:text-neutral-300"
                    }`}
                  >
                    {clusterLabel.prefix && (
                      <>
                        <span className="font-mono text-[9.5px] text-neutral-400 dark:text-neutral-500">
                          {clusterLabel.prefix}
                        </span>
                        <span className="mx-0.5 text-neutral-300 dark:text-neutral-600">·</span>
                      </>
                    )}
                    <span>{clusterLabel.primary}</span>
                    {cluster.topicArchived && (
                      <span className="ml-0.5 font-mono text-[9px] text-amber-700 dark:text-amber-400">
                        (归档)
                      </span>
                    )}
                  </span>
                </button>

                {cluster.members.map((member, idx) => (
                  <div key={member.session.id} className="inline-flex items-center">
                    {idx > 0 && (
                      <span className="mr-1 h-3.5 w-px shrink-0 bg-black/[0.09] dark:bg-white/[0.11]" />
                    )}
                    {renderSessionChip(member, true)}
                  </div>
                ))}
              </div>
            );
          })}

          {/* Collapsible historical idle sessions toggle chip */}
          {idleSessionCount > 0 && (
            <button
              type="button"
              data-tauri-drag-region="false"
              aria-expanded={showIdleHistory}
              onClick={() => {
                const next = !showIdleHistory;
                if (!next && submitBusyRef.current) return;
                if (!next && anchor) {
                  const anchorInIdle = idleClusters.some((c) =>
                    c.members.some((m) => m.session.id === anchor.sessionId),
                  );
                  if (anchorInIdle) {
                    closePopover();
                  }
                }
                setShowIdleHistory(next);
              }}
              title={
                showIdleHistory
                  ? "收起超过 60 分钟的历史闲置会话"
                  : `展开 ${idleSessionCount} 个超过 60 分钟的历史闲置会话`
              }
              className={`inline-flex h-[24px] shrink-0 items-center gap-1 rounded-md border px-2 font-mono text-[9.5px] tabular-nums transition-colors ${
                showIdleHistory
                  ? "border-black/[0.16] bg-black/[0.06] text-neutral-800 dark:border-white/[0.18] dark:bg-white/[0.09] dark:text-neutral-100"
                  : "border-dashed border-black/[0.12] text-neutral-500 hover:border-black/[0.20] hover:bg-black/[0.03] hover:text-neutral-800 dark:border-white/[0.14] dark:text-neutral-400 dark:hover:border-white/[0.22] dark:hover:bg-white/[0.05] dark:hover:text-neutral-200"
              }`}
            >
              <Clock className="h-2.5 w-2.5 shrink-0 opacity-75" strokeWidth={1.25} />
              <span>{showIdleHistory ? `收起历史 · ${idleSessionCount}` : `历史 · ${idleSessionCount}`}</span>
            </button>
          )}
        </div>

        {canScrollRight && (
          <button
            type="button"
            data-tauri-drag-region="false"
            aria-label="向右滚动活跃会话"
            onClick={() => scrollRailBy(168)}
            className="graft-elevated-surface absolute right-0 z-10 flex h-[24px] w-5 items-center justify-center rounded-md border border-black/[0.10] text-neutral-600 shadow-sm transition-colors hover:text-neutral-950 dark:border-white/[0.12] dark:text-neutral-300 dark:hover:text-white"
          >
            <ChevronRight className="h-3 w-3" strokeWidth={1.25} />
          </button>
        )}
      </div>

      {/* Portaled Non-Clipped Inline Merge / Split Rebind Popover */}
      {typeof document !== "undefined" &&
        createPortal(
          <AnimatePresence>
            {popoverOpen && targetView && popoverStyle && (
              <motion.div
                ref={popoverRef}
                key={`rebind-${targetView.session.id}`}
                role="dialog"
                aria-label="调整会话所属议题或拆分新话题"
                data-tauri-drag-region="false"
                initial={{ opacity: 0, y: -4, scale: 0.98 }}
                animate={{ opacity: 1, y: 0, scale: 1 }}
                exit={{ opacity: 0, y: -3, scale: 0.98 }}
                transition={{ duration: 0.13, ease: [0.23, 1, 0.32, 1] }}
                style={{
                  position: "fixed",
                  zIndex: 80,
                  ...popoverStyle,
                }}
                className="graft-elevated-surface flex flex-col rounded-lg border border-black/[0.12] p-2 text-[#111113] shadow-[0_10px_32px_rgba(0,0,0,0.14)] dark:border-white/[0.14] dark:text-[#F5F5F7] dark:shadow-[0_12px_36px_rgba(0,0,0,0.58)]"
              >
                {/* Popover Header */}
                <div className="flex items-start justify-between gap-2 border-b border-black/[0.08] pb-1.5 dark:border-white/[0.10]">
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1.5">
                      <span className="rounded border border-black/[0.10] px-1 py-[0.5px] font-mono text-[9.5px] font-medium text-neutral-600 dark:border-white/[0.12] dark:text-neutral-300">
                        {toolBadge(targetView.session.tool)}
                      </span>
                      <span className="truncate text-[11.5px] font-medium">
                        合入或拆分会话话题
                      </span>
                    </div>
                    <div
                      className="mt-0.5 truncate font-mono text-[9.5px] text-neutral-500 dark:text-neutral-400"
                      title={targetView.session.log_path}
                    >
                      {shortenPath(targetView.session.log_path)}
                    </div>
                  </div>
                  <button
                    type="button"
                    data-tauri-drag-region="false"
                    disabled={submitting}
                    onClick={closePopover}
                    aria-label="关闭分流菜单"
                    className="flex h-5 w-5 shrink-0 items-center justify-center rounded text-neutral-400 transition-colors hover:bg-black/[0.05] hover:text-neutral-900 disabled:opacity-40 dark:text-neutral-500 dark:hover:bg-white/[0.08] dark:hover:text-neutral-100"
                  >
                    <X className="h-3 w-3" strokeWidth={1.25} />
                  </button>
                </div>

                {/* Workspace Selector */}
                <div className="mt-2 flex flex-col gap-1">
                  <span className="font-mono text-[9.5px] uppercase tracking-wider text-neutral-400">
                    目标工作区
                  </span>
                  {workspaces.length === 0 ? (
                    <div className="py-1 text-[10.5px] text-neutral-400">
                      暂无已绑定工作区
                    </div>
                  ) : (
                    <div className="graft-scroll flex items-center gap-1 overflow-x-auto overscroll-contain pb-0.5">
                      {sortedPopoverWorkspaces.map((ws) => {
                        const selected = ws.id === selectedWorkspaceId;
                        return (
                          <button
                            key={ws.id}
                            type="button"
                            data-tauri-drag-region="false"
                            disabled={submitting}
                            onClick={() => setSelectedWorkspaceId(ws.id)}
                            title={ws.root_path}
                            className={`h-6 shrink-0 rounded border px-2 text-[10.5px] transition-colors disabled:opacity-45 ${
                              selected
                                ? "border-neutral-900 bg-neutral-900 font-medium text-white dark:border-neutral-100 dark:bg-neutral-100 dark:text-neutral-950"
                                : "border-black/[0.09] text-neutral-600 hover:bg-black/[0.04] hover:text-neutral-900 dark:border-white/[0.11] dark:text-neutral-300 dark:hover:bg-white/[0.06] dark:hover:text-neutral-100"
                            }`}
                          >
                            {ws.name}
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>

                {/* Active Topics in Selected Workspace */}
                <div className="mt-2 flex flex-col gap-1">
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-[9.5px] uppercase tracking-wider text-neutral-400">
                      合入已有议题
                    </span>
                    {loadingTopics && (
                      <Loader2
                        className="h-2.5 w-2.5 animate-spin text-neutral-400"
                        strokeWidth={1.25}
                      />
                    )}
                  </div>

                  {topicsError ? (
                    <div className="rounded border border-rose-800/20 px-2 py-1.5 text-[10.5px] text-rose-800 dark:border-rose-400/25 dark:text-rose-300">
                      {topicsError}
                    </div>
                  ) : workspaceTopics.length === 0 ? (
                    <div className="px-1.5 py-2 text-center text-[10.5px] text-neutral-400">
                      {loadingTopics ? "加载议题中…" : "该工作区暂无活跃议题"}
                    </div>
                  ) : (
                    <div className="graft-scroll flex max-h-[132px] flex-col gap-0.5 overflow-y-auto overscroll-contain">
                      {sortedPopoverTopics.map((topic) => {
                        const isCurrentBinding =
                          targetView.session.workspace_id === selectedWorkspaceId &&
                          targetView.session.topic_id === topic.id;
                        const boundCount =
                          selectedWorkspaceId
                            ? (topicSessionCounts.get(
                                `${selectedWorkspaceId}::${topic.id}`,
                              ) ?? 0)
                            : 0;
                        return (
                          <button
                            key={topic.id}
                            type="button"
                            data-tauri-drag-region="false"
                            disabled={submitting}
                            onClick={() => void handleSelectRebindTopic(topic)}
                            className={`flex w-full items-center justify-between gap-1.5 rounded-md px-2 py-1.5 text-left transition-colors disabled:opacity-45 ${
                              isCurrentBinding
                                ? "bg-black/[0.07] dark:bg-white/[0.10]"
                                : "hover:bg-black/[0.045] dark:hover:bg-white/[0.06]"
                            }`}
                          >
                            <div className="flex min-w-0 flex-1 items-center gap-1.5">
                              {isCurrentBinding ? (
                                <Check
                                  className="h-3 w-3 shrink-0 text-neutral-900 dark:text-neutral-100"
                                  strokeWidth={1.25}
                                />
                              ) : (
                                <span className="h-3 w-3 shrink-0" />
                              )}
                              <span className="truncate text-[11px] font-medium">
                                {topic.title}
                              </span>
                            </div>
                            <div className="flex shrink-0 items-center gap-1 font-mono text-[9.5px] tabular-nums text-neutral-400">
                              {boundCount > 0 && !isCurrentBinding && (
                                <span className="rounded border border-black/[0.09] px-1 py-[0.5px] text-[9px] text-neutral-600 dark:border-white/[0.11] dark:text-neutral-300">
                                  共享 · {boundCount + 1}
                                </span>
                              )}
                              <span>r{topic.revision}</span>
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>

                {/* Split into Brand-New Topic */}
                <form
                  onSubmit={(e) => void handleSplitSubmit(e)}
                  className="mt-2 flex flex-col gap-1.5 border-t border-black/[0.08] pt-2 dark:border-white/[0.10]"
                >
                  <span className="font-mono text-[9.5px] uppercase tracking-wider text-neutral-400">
                    新建并拆分话题
                  </span>
                  <div className="flex items-center gap-1">
                    <input
                      type="text"
                      maxLength={MAX_SPLIT_TOPIC_TITLE_LEN}
                      value={splitTitle}
                      onChange={(e) => setSplitTitle(e.target.value)}
                      disabled={submitting || !selectedWorkspaceId}
                      placeholder="输入新话题标题…"
                      className="h-7 min-w-0 flex-1 rounded border border-black/[0.11] bg-white/75 px-2 text-[11px] outline-none focus:border-neutral-900 disabled:opacity-45 dark:border-white/[0.13] dark:bg-black/30 dark:focus:border-neutral-200"
                    />
                    <button
                      type="submit"
                      data-tauri-drag-region="false"
                      disabled={submitting || !splitTitle.trim() || !selectedWorkspaceId}
                      className="inline-flex h-7 shrink-0 items-center gap-1 rounded bg-neutral-900 px-2 text-[10.5px] font-medium text-white transition-all hover:bg-neutral-800 active:scale-[0.97] disabled:opacity-40 dark:bg-neutral-100 dark:text-neutral-950 dark:hover:bg-neutral-200"
                    >
                      {submitting ? (
                        <Loader2 className="h-3 w-3 animate-spin" strokeWidth={1.25} />
                      ) : (
                        <GitBranchPlus className="h-3 w-3" strokeWidth={1.25} />
                      )}
                      <span>拆分</span>
                    </button>
                  </div>
                </form>

                {submitError && (
                  <div className="mt-1.5 rounded border border-rose-800/20 px-2 py-1 text-[10.5px] text-rose-800 dark:border-rose-400/25 dark:text-rose-300">
                    {submitError}
                  </div>
                )}
              </motion.div>
            )}
          </AnimatePresence>,
          document.body,
        )}
    </section>
  );
}
