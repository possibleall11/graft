import {
  Background,
  BackgroundVariant,
  Controls,
  Handle,
  MarkerType,
  PanOnScrollMode,
  Position,
  ReactFlow,
  ReactFlowProvider,
  useReactFlow,
  type Edge as FlowEdge,
  type Node as FlowNode,
  type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import ELK from "elkjs/lib/elk.bundled.js";
import { Ban, Check, Crosshair, Lock, Target, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { getDisplayNodeText, type DisplayNodeText } from "../lib/format";
import { SPRING_SHEET } from "../lib/motion";
import type { CausalChain, Edge, Node, NodeKind, NodeStatus, NodeTranslation } from "../types";

interface ReasoningDagViewProps {
  nodes: Node[];
  edges: Edge[];
  translations: Record<string, NodeTranslation>;
  showOriginal: boolean;
  escapeDisabled?: boolean;
  onAccept: (nodeId: string) => Promise<void>;
  onRequestReject: (node: Node) => void;
  onFocusBrief: (nodeId: string) => void;
}

type DagFilterMode = "mainline" | "all" | "risks";

interface GraftDagNodeData extends Record<string, unknown> {
  node: Node;
  display: DisplayNodeText;
  dimmed: boolean;
  isFocus: boolean;
  isNowActive: boolean;
}

const NODE_WIDTH = 244;
const NODE_HEIGHT = 88;
const MIN_ZOOM = 0.4;
const MAX_ZOOM = 1.6;
const SAFE_FIT_MAX_ZOOM = 1.05;
const TOP_SAFE_INSET = 54;
const BOTTOM_SAFE_INSET = 46;
const SIDE_SAFE_INSET = 24;

function estimateNodeHeight(node: Node): number {
  if (node.status === "rejected" && node.verdict_reason) return NODE_HEIGHT + 34;
  if (node.verdict_reason) return NODE_HEIGHT + 16;
  return NODE_HEIGHT;
}

const elk = new ELK();

function dagKindLabel(kind: NodeKind): string {
  switch (kind) {
    case "goal":
      return "目标";
    case "proposal":
      return "方案";
    case "premise":
      return "前提";
    case "gap":
      return "卡点";
    case "red_line":
      return "红线";
  }
}

function dagStatusMeta(node: Node): { label: string; className: string } {
  switch (node.status) {
    case "rejected":
      return {
        label: "已否决",
        className:
          "border-rose-800/25 bg-rose-800/[0.08] text-rose-800 dark:border-rose-400/30 dark:bg-rose-400/[0.12] dark:text-rose-300",
      };
    case "stale":
      return {
        label: "需重审",
        className:
          "border-amber-600/30 bg-amber-600/[0.09] text-amber-800 dark:border-amber-400/30 dark:bg-amber-400/[0.12] dark:text-amber-300",
      };
    case "completed":
      return {
        label: "已完成",
        className:
          "border-black/[0.08] bg-black/[0.03] text-neutral-500 dark:border-white/[0.10] dark:bg-white/[0.04] dark:text-neutral-400",
      };
    case "superseded":
      return {
        label: "已替代",
        className:
          "border-black/[0.08] bg-black/[0.03] text-neutral-400 dark:border-white/[0.10] dark:bg-white/[0.04] dark:text-neutral-500",
      };
    case "accepted":
      if (node.kind === "proposal") {
        return {
          label: "推进中",
          className:
            "border-emerald-700/25 bg-emerald-600/[0.09] text-emerald-800 dark:border-emerald-400/25 dark:bg-emerald-400/[0.11] dark:text-emerald-300",
        };
      }
      return {
        label: "已采纳",
        className:
          "border-black/[0.12] bg-black/[0.05] text-neutral-700 dark:border-white/[0.14] dark:bg-white/[0.08] dark:text-neutral-200",
      };
    case "proposed":
    default:
      return {
        label: "待确认",
        className:
          "border-black/[0.14] bg-black/[0.045] text-neutral-700 dark:border-white/[0.16] dark:bg-white/[0.07] dark:text-neutral-200",
      };
  }
}

function cmpAscii(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

function selectPrimaryGoal(nodes: Node[]): Node | null {
  const tier = (status: NodeStatus): number => {
    switch (status) {
      case "accepted":
      case "proposed":
        return 0;
      case "completed":
        return 1;
      case "stale":
        return 2;
      case "rejected":
      case "superseded":
        return 3;
    }
  };
  let best: Node | null = null;
  for (const candidate of nodes) {
    if (
      candidate.kind !== "goal" ||
      candidate.status === "rejected" ||
      candidate.status === "superseded"
    ) {
      continue;
    }
    if (!best) {
      best = candidate;
      continue;
    }
    const tDiff = tier(candidate.status) - tier(best.status);
    if (tDiff !== 0) {
      if (tDiff < 0) best = candidate;
      continue;
    }
    const lDiff = (candidate.human_locked ? 0 : 1) - (best.human_locked ? 0 : 1);
    if (lDiff !== 0) {
      if (lDiff < 0) best = candidate;
      continue;
    }
    const aDiff =
      (candidate.status === "accepted" ? 0 : 1) - (best.status === "accepted" ? 0 : 1);
    if (aDiff !== 0) {
      if (aDiff < 0) best = candidate;
      continue;
    }
    const cDiff = cmpAscii(candidate.created_at, best.created_at);
    if (cDiff !== 0) {
      if (cDiff < 0) best = candidate;
      continue;
    }
    if (cmpAscii(candidate.id, best.id) < 0) best = candidate;
  }
  return best;
}

const GraftBlueprintNode = memo(function GraftBlueprintNode({
  data,
}: NodeProps<FlowNode<GraftDagNodeData>>) {
  const { node, display, dimmed, isFocus, isNowActive } = data;
  const isRejected = node.status === "rejected";
  const isStale = node.status === "stale";
  const isCompleted = node.status === "completed" || node.status === "superseded";
  const statusMeta = dagStatusMeta(node);

  const leftBar = isRejected
    ? "border-l-[3px] border-l-rose-800 dark:border-l-rose-400"
    : isStale
      ? "border-l-[3px] border-l-amber-600 dark:border-l-amber-400"
      : node.kind === "red_line"
        ? "border-l-[3px] border-l-rose-800/80 dark:border-l-rose-400/80"
        : node.kind === "gap"
          ? "border-l-[3px] border-l-amber-600/85 dark:border-l-amber-400/85"
          : isNowActive
            ? "border-l-[3px] border-l-emerald-600 dark:border-l-emerald-400"
            : isCompleted
              ? "border-l-2 border-l-black/[0.14] dark:border-l-white/[0.16]"
              : "border-l-2 border-l-neutral-400 dark:border-l-neutral-500";

  const baseOpacity = dimmed ? 0.2 : isCompleted && !isFocus ? 0.65 : 1;

  return (
    <div
      style={{ width: NODE_WIDTH, opacity: baseOpacity }}
      className={`rounded-md border px-2.5 py-2 text-[#111113] transition-[opacity,border-color] duration-150 dark:text-[#F5F5F7] ${leftBar} ${
        isFocus
          ? "border-neutral-900 bg-white shadow-[0_4px_14px_rgba(0,0,0,0.09)] ring-1 ring-neutral-900/20 dark:border-neutral-100 dark:bg-[#1C1C20] dark:ring-neutral-100/25"
          : isNowActive
            ? "border-black/[0.20] bg-white/95 shadow-[0_2px_8px_rgba(0,0,0,0.05)] hover:border-black/[0.32] dark:border-white/[0.22] dark:bg-[#1C1C21]/95 dark:hover:border-white/[0.34]"
            : "border-black/[0.11] bg-white/90 hover:border-black/[0.24] dark:border-white/[0.12] dark:bg-[#18181C]/90 dark:hover:border-white/[0.26]"
      }`}
    >
      <Handle type="target" position={Position.Top} />

      <div className="flex items-center justify-between gap-1.5">
        <div className="flex items-center gap-1.5">
          {isNowActive && !isRejected && !isStale && (
            <span
              className={`h-[5.5px] w-[5.5px] shrink-0 rounded-full ${
                node.kind === "gap"
                  ? "bg-amber-600 dark:bg-amber-400"
                  : "graft-live-dot bg-emerald-500 dark:bg-emerald-400"
              }`}
            />
          )}
          <span
            className={`rounded px-1.5 py-[1px] text-[9.5px] font-medium leading-none ${
              node.kind === "goal"
                ? "bg-neutral-900 text-white dark:bg-neutral-100 dark:text-neutral-950"
                : "bg-black/[0.055] text-neutral-600 dark:bg-white/[0.08] dark:text-neutral-300"
            }`}
          >
            {dagKindLabel(node.kind)}
          </span>
          <span
            className={`rounded border px-1.5 py-[1px] text-[9px] font-medium leading-none ${statusMeta.className}`}
          >
            {statusMeta.label}
          </span>
        </div>

        <div className="flex items-center gap-1">
          {display.isTranslated && (
            <span
              title={`已译 · 原文: ${node.title}`}
              className="rounded border border-black/[0.09] px-1 font-mono text-[8.5px] text-neutral-400 dark:border-white/[0.11] dark:text-neutral-500"
            >
              译
            </span>
          )}
          {node.human_locked && (
            <Lock className="h-[9.5px] w-[9.5px] text-neutral-400" strokeWidth={1.25} />
          )}
        </div>
      </div>

      <p
        className={`mt-1.5 line-clamp-2 text-[12px] leading-[1.38] ${
          isRejected
            ? "font-normal text-neutral-500 line-through decoration-rose-800/60 dark:text-neutral-400 dark:decoration-rose-400/60"
            : isNowActive
              ? "font-semibold"
              : "font-medium"
        }`}
      >
        {display.title}
      </p>

      {isRejected && display.verdictReason ? (
        <p className="mt-1.5 line-clamp-2 rounded bg-rose-800/[0.06] px-1.5 py-1 text-[10px] leading-[1.35] text-rose-900 dark:bg-rose-400/[0.10] dark:text-rose-200">
          否决：{display.verdictReason}
        </p>
      ) : display.verdictReason ? (
        <p className="mt-1 truncate text-[10px] text-neutral-500 dark:text-neutral-400">
          {display.verdictReason}
        </p>
      ) : null}

      <Handle type="source" position={Position.Bottom} />
    </div>
  );
});

const nodeTypes = {
  graftBlueprint: GraftBlueprintNode,
};

/**
 * Resolve visual top-down edge direction so Goals/Premises sit upstream (top)
 * and dependent Proposals/subparts sit downstream (bottom):
 * - `based_on` (`from` depends on `to`): visual `to -> from`
 * - `part_of` (`from` is child of `to`): visual `to -> from`
 * - `refutes` / `blocks` / `supersedes`: visual `from -> to`
 */
function visualEdgeEndpoints(edge: Edge): { source: string; target: string } {
  if (edge.kind === "based_on" || edge.kind === "part_of") {
    return { source: edge.to_id, target: edge.from_id };
  }
  return { source: edge.from_id, target: edge.to_id };
}

function ReasoningDagCanvas({
  nodes,
  edges,
  translations,
  showOriginal,
  escapeDisabled = false,
  onAccept,
  onRequestReject,
  onFocusBrief,
}: ReasoningDagViewProps) {
  const { getViewport, setViewport } = useReactFlow();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const fitTimerRef = useRef<number | null>(null);
  const [filterMode, setFilterMode] = useState<DagFilterMode>("mainline");
  const [positions, setPositions] = useState<Map<string, { x: number; y: number }>>(
    () => new Map(),
  );
  const positionsRef = useRef<Map<string, { x: number; y: number }>>(positions);
  positionsRef.current = positions;
  const [layoutSeq, setLayoutSeq] = useState(0);
  const [chain, setChain] = useState<CausalChain | null>(null);
  const [loadingChainId, setLoadingChainId] = useState<string | null>(null);
  const chainReqSeqRef = useRef(0);
  const nodesRef = useRef<Node[]>(nodes);
  const focusIdRef = useRef<string | null>(null);
  const loadingFocusIdRef = useRef<string | null>(null);
  nodesRef.current = nodes;
  focusIdRef.current = chain?.focus_node.id ?? null;

  const clearIsolation = useCallback(() => {
    chainReqSeqRef.current += 1;
    loadingFocusIdRef.current = null;
    setChain(null);
    setLoadingChainId(null);
  }, []);

  const [isDark, setIsDark] = useState<boolean>(() =>
    typeof window !== "undefined"
      ? window.matchMedia("(prefers-color-scheme: dark)").matches
      : false,
  );

  // Track macOS light/dark preference for crisp SVG edge stroke colors
  useEffect(() => {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const update = () => setIsDark(mq.matches);
    update();
    mq.addEventListener("change", update);
    return () => mq.removeEventListener("change", update);
  }, []);

  const visibleNodesRef = useRef<Node[]>(nodes);

  // Support macOS `⌘ + wheel` zoom cleanly around cursor (while `Ctrl + wheel` / pinch is handled
  // natively by React Flow's `zoomOnPinch` and plain wheel pans via `panOnScroll`).
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const onWheelCapture = (e: WheelEvent) => {
      if (!e.metaKey || e.ctrlKey || visibleNodesRef.current.length === 0) return;
      e.preventDefault();
      e.stopPropagation();

      const rect = el.getBoundingClientRect();
      const vp = getViewport();
      const delta =
        e.deltaMode === 1 ? e.deltaY * 24 : e.deltaMode === 2 ? e.deltaY * rect.height : e.deltaY;
      const factor = Math.exp(-delta * 0.0024);
      const nextZoom = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, vp.zoom * factor));
      if (Math.abs(nextZoom - vp.zoom) < 0.0005) return;

      const cursorX = e.clientX - rect.left;
      const cursorY = e.clientY - rect.top;
      const flowX = (cursorX - vp.x) / vp.zoom;
      const flowY = (cursorY - vp.y) / vp.zoom;
      const nextX = cursorX - flowX * nextZoom;
      const nextY = cursorY - flowY * nextZoom;

      void setViewport({ x: nextX, y: nextY, zoom: nextZoom }, { duration: 0 });
    };

    el.addEventListener("wheel", onWheelCapture, { passive: false, capture: true });
    return () => {
      el.removeEventListener("wheel", onWheelCapture, { capture: true });
    };
  }, [getViewport, setViewport]);

  const activeTopicKey = nodes[0]?.topic_id ?? "";
  useEffect(() => {
    setFilterMode("mainline");
  }, [activeTopicKey]);

  const primaryGoal = useMemo(() => selectPrimaryGoal(nodes), [nodes]);

  // Filter visible nodes & edges cleanly according to selected DAG mode
  const { visibleNodes, visibleEdges, mainlineFallbackToAll, activeFrontierIds } = useMemo(() => {
    const nodeById = new Map(nodes.map((n) => [n.id, n]));
    const validEdges = edges.filter(
      (e) => nodeById.has(e.from_id) && nodeById.has(e.to_id) && e.from_id !== e.to_id,
    );

    const frontier = new Set<string>();
    if (
      primaryGoal &&
      (primaryGoal.status === "accepted" || primaryGoal.status === "proposed")
    ) {
      frontier.add(primaryGoal.id);
    }
    for (const n of nodes) {
      if (
        (n.kind === "proposal" && (n.status === "proposed" || n.status === "accepted")) ||
        (n.kind === "gap" && n.status !== "completed" && n.status !== "superseded" && n.status !== "rejected")
      ) {
        frontier.add(n.id);
      }
    }

    if (filterMode === "all") {
      return {
        visibleNodes: nodes,
        visibleEdges: validEdges,
        mainlineFallbackToAll: false,
        activeFrontierIds: frontier,
      };
    }

    if (filterMode === "risks") {
      const seedIds = new Set<string>();
      for (const n of nodes) {
        if (n.status === "rejected" || n.status === "stale" || n.kind === "red_line") {
          seedIds.add(n.id);
        }
      }
      const keptIds = new Set(seedIds);
      // Include direct causal neighbors (1-hop) so every rejection shows its causal context
      for (const e of validEdges) {
        if (seedIds.has(e.from_id)) keptIds.add(e.to_id);
        if (seedIds.has(e.to_id)) keptIds.add(e.from_id);
      }
      const filteredNodes = nodes.filter((n) => keptIds.has(n.id));
      const filteredEdges = validEdges.filter(
        (e) => keptIds.has(e.from_id) && keptIds.has(e.to_id),
      );
      return {
        visibleNodes: filteredNodes,
        visibleEdges: filteredEdges,
        mainlineFallbackToAll: false,
        activeFrontierIds: frontier,
      };
    }

    // Default: "mainline" — Primary Goal + active proposals + open gaps + rejected/stale +
    // active redlines + direct connected premises & structural parents (filtering ancient completed noise)
    const keptIds = new Set<string>();
    if (primaryGoal) keptIds.add(primaryGoal.id);

    let hasNonGoalKept = false;
    for (const n of nodes) {
      const keep =
        n.status === "rejected" ||
        n.status === "stale" ||
        (n.kind === "proposal" && (n.status === "proposed" || n.status === "accepted")) ||
        (n.kind === "gap" && n.status !== "completed" && n.status !== "superseded") ||
        (n.kind === "red_line" && n.status !== "completed" && n.status !== "superseded");
      if (keep) {
        keptIds.add(n.id);
        if (!primaryGoal || n.id !== primaryGoal.id) {
          hasNonGoalKept = true;
        }
      }
    }

    // Pull in direct connected Premises (`based_on` targets) and non-completed `part_of` parents
    const initialKept = Array.from(keptIds);
    for (const id of initialKept) {
      for (const e of validEdges) {
        if (e.from_id === id && e.kind === "based_on") {
          const target = nodeById.get(e.to_id);
          if (target && target.kind === "premise") {
            keptIds.add(target.id);
            hasNonGoalKept = true;
          }
        }
        if (e.from_id === id && e.kind === "part_of") {
          const parent = nodeById.get(e.to_id);
          if (parent && parent.status !== "completed" && parent.status !== "superseded") {
            keptIds.add(parent.id);
            if (!primaryGoal || parent.id !== primaryGoal.id) {
              hasNonGoalKept = true;
            }
          }
        }
      }
    }

    // If no non-goal active/risk nodes remain (e.g. an all-completed topic with a Goal + completed
    // proposals), fall back to showing all nodes so the canvas never collapses to 1 isolated card.
    if (
      nodes.length > 0 &&
      (keptIds.size === 0 || (!hasNonGoalKept && nodes.length > keptIds.size))
    ) {
      return {
        visibleNodes: nodes,
        visibleEdges: validEdges,
        mainlineFallbackToAll: true,
        activeFrontierIds: frontier,
      };
    }

    const filteredNodes = nodes.filter((n) => keptIds.has(n.id));
    const filteredEdges = validEdges.filter(
      (e) => keptIds.has(e.from_id) && keptIds.has(e.to_id),
    );
    return {
      visibleNodes: filteredNodes,
      visibleEdges: filteredEdges,
      mainlineFallbackToAll: false,
      activeFrontierIds: frontier,
    };
  }, [edges, filterMode, nodes, primaryGoal]);

  // Keep visibleNodesRef fresh during render so async callbacks & effects validate against
  // the latest filtered graph immediately.
  visibleNodesRef.current = visibleNodes;

  // Cancel in-flight requests targeting a now-hidden node, and clear settled isolation if hidden
  useEffect(() => {
    const visibleIds = new Set(visibleNodes.map((n) => n.id));
    const pendingId = loadingFocusIdRef.current;
    const settledId = chain?.focus_node.id ?? null;

    if (pendingId && !visibleIds.has(pendingId)) {
      chainReqSeqRef.current += 1;
      loadingFocusIdRef.current = null;
      setLoadingChainId(null);
    }
    if (settledId && !visibleIds.has(settledId)) {
      clearIsolation();
    }
  }, [chain, clearIsolation, visibleNodes]);

  // Invalidate any in-flight chain requests on unmount
  useEffect(() => {
    return () => {
      chainReqSeqRef.current += 1;
      loadingFocusIdRef.current = null;
    };
  }, []);

  // Re-validate or clear isolation when underlying nodes/edges change (sequence-guarded,
  // preserving the latest clicked pending node and cleaning up `loadingChainId` symmetrically)
  useEffect(() => {
    const targetFocusId = loadingFocusIdRef.current ?? focusIdRef.current;
    if (!targetFocusId) return;

    if (!visibleNodesRef.current.some((n) => n.id === targetFocusId)) {
      clearIsolation();
      return;
    }

    const reqId = ++chainReqSeqRef.current;
    loadingFocusIdRef.current = targetFocusId;
    setLoadingChainId(targetFocusId);
    void api
      .getCausalChain(targetFocusId)
      .then((next) => {
        if (chainReqSeqRef.current !== reqId) return;
        if (!visibleNodesRef.current.some((n) => n.id === next.focus_node.id)) {
          clearIsolation();
          return;
        }
        loadingFocusIdRef.current = null;
        setLoadingChainId(null);
        setChain(next);
      })
      .catch(() => {
        if (chainReqSeqRef.current === reqId) {
          clearIsolation();
        }
      });
    return () => {
      if (chainReqSeqRef.current === reqId) {
        chainReqSeqRef.current += 1;
        loadingFocusIdRef.current = null;
        setLoadingChainId(null);
      }
    };
  }, [clearIsolation, nodes, edges]);

  // Run ELK layered auto-layout whenever visible graph topology changes
  useEffect(() => {
    let cancelled = false;

    if (visibleNodes.length === 0) {
      setPositions(new Map());
      return;
    }

    const elkGraph = {
      id: "root",
      layoutOptions: {
        "elk.algorithm": "layered",
        "elk.direction": "DOWN",
        "elk.layered.spacing.nodeNodeBetweenLayers": "58",
        "elk.spacing.nodeNode": "32",
        "elk.layered.nodePlacement.strategy": "NETWORK_SIMPLEX",
        "elk.edgeRouting": "ORTHOGONAL",
      },
      children: visibleNodes.map((n) => ({
        id: n.id,
        width: NODE_WIDTH,
        height: estimateNodeHeight(n),
      })),
      edges: visibleEdges.map((e) => {
        const { source, target } = visualEdgeEndpoints(e);
        return {
          id: e.id,
          sources: [source],
          targets: [target],
        };
      }),
    };

    void elk
      .layout(elkGraph)
      .then((layouted) => {
        if (cancelled) return;
        const map = new Map<string, { x: number; y: number }>();
        for (const child of layouted.children ?? []) {
          map.set(child.id, { x: child.x ?? 0, y: child.y ?? 0 });
        }
        setPositions(map);
        setLayoutSeq((s) => s + 1);
      })
      .catch(() => {
        if (cancelled) return;
        const map = new Map<string, { x: number; y: number }>();
        visibleNodes.forEach((n, idx) => {
          map.set(n.id, {
            x: (idx % 3) * (NODE_WIDTH + 34),
            y: Math.floor(idx / 3) * (NODE_HEIGHT + 52),
          });
        });
        setPositions(map);
        setLayoutSeq((s) => s + 1);
      });

    return () => {
      cancelled = true;
    };
  }, [visibleEdges, visibleNodes]);

  // Frame target nodes strictly inside the safe canvas rectangle (never colliding with the
  // floating top filter pill bar, top-right Controls, or bottom-left legend).
  const fitNodesInSafeArea = useCallback(
    (targetNodes: Node[], durationMs = 200) => {
      const el = containerRef.current;
      const posMap = positionsRef.current;
      if (!el || targetNodes.length === 0) return;

      let minX = Infinity;
      let minY = Infinity;
      let maxX = -Infinity;
      let maxY = -Infinity;

      for (const n of targetNodes) {
        const pos = posMap.get(n.id);
        if (!pos) continue;
        const h = estimateNodeHeight(n);
        if (pos.x < minX) minX = pos.x;
        if (pos.y < minY) minY = pos.y;
        if (pos.x + NODE_WIDTH > maxX) maxX = pos.x + NODE_WIDTH;
        if (pos.y + h > maxY) maxY = pos.y + h;
      }

      if (!Number.isFinite(minX) || !Number.isFinite(minY)) return;

      const cw = el.clientWidth;
      const ch = el.clientHeight;
      if (cw <= 0 || ch <= 0) return;

      const availW = Math.max(120, cw - SIDE_SAFE_INSET * 2);
      const availH = Math.max(120, ch - TOP_SAFE_INSET - BOTTOM_SAFE_INSET);
      const boxW = Math.max(NODE_WIDTH, maxX - minX);
      const boxH = Math.max(NODE_HEIGHT, maxY - minY);

      const zoom = Math.min(
        SAFE_FIT_MAX_ZOOM,
        Math.max(MIN_ZOOM, Math.min(availW / boxW, availH / boxH)),
      );
      const x = SIDE_SAFE_INSET + (availW - boxW * zoom) / 2 - minX * zoom;
      const y = TOP_SAFE_INSET + (availH - boxH * zoom) / 2 - minY * zoom;

      void setViewport({ x, y, zoom }, { duration: durationMs });
    },
    [setViewport],
  );

  visibleNodesRef.current = visibleNodes;

  const scheduleFitView = useCallback(
    (delayMs: number, durationMs = 180) => {
      if (fitTimerRef.current !== null) {
        window.clearTimeout(fitTimerRef.current);
      }
      fitTimerRef.current = window.setTimeout(() => {
        fitTimerRef.current = null;
        fitNodesInSafeArea(visibleNodesRef.current, durationMs);
      }, delayMs);
    },
    [fitNodesInSafeArea],
  );

  // Smoothly frame the DAG whenever ELK finishes computing a layout
  useEffect(() => {
    if (layoutSeq === 0 || visibleNodes.length === 0) return;
    scheduleFitView(30, 200);
  }, [layoutSeq, scheduleFitView, visibleNodes.length]);

  // Re-fit automatically as panel width settles during `440px <-> 760px` expansion/resize
  useEffect(() => {
    const el = containerRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    let lastW = Math.round(el.clientWidth);
    let lastH = Math.round(el.clientHeight);
    const observer = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (!rect || visibleNodes.length === 0 || layoutSeq === 0) return;
      const w = Math.round(rect.width);
      const h = Math.round(rect.height);
      if (w === 0 || h === 0 || (w === lastW && h === lastH)) return;
      lastW = w;
      lastH = h;
      scheduleFitView(80, 160);
    });
    observer.observe(el);
    return () => {
      observer.disconnect();
      if (fitTimerRef.current !== null) {
        window.clearTimeout(fitTimerRef.current);
        fitTimerRef.current = null;
      }
    };
  }, [layoutSeq, scheduleFitView, visibleNodes.length]);

  // Clear isolation on Escape only when no top overlay/drawer/popover is open
  useEffect(() => {
    if (!chain || escapeDisabled) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        clearIsolation();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [chain, clearIsolation, escapeDisabled]);

  const handleFocusMainline = useCallback(() => {
    const frontierNodes = visibleNodes.filter((n) => activeFrontierIds.has(n.id));
    fitNodesInSafeArea(frontierNodes.length > 0 ? frontierNodes : visibleNodes, 240);
  }, [activeFrontierIds, fitNodesInSafeArea, visibleNodes]);

  const handleSelectNode = useCallback(
    async (nodeId: string) => {
      const reqId = ++chainReqSeqRef.current;
      loadingFocusIdRef.current = nodeId;
      setLoadingChainId(nodeId);
      try {
        const next = await api.getCausalChain(nodeId);
        if (chainReqSeqRef.current !== reqId) return;
        if (!visibleNodesRef.current.some((n) => n.id === next.focus_node.id)) {
          clearIsolation();
          return;
        }
        setChain(next);
      } catch {
        // ignore transient error
      } finally {
        if (chainReqSeqRef.current === reqId) {
          loadingFocusIdRef.current = null;
          setLoadingChainId(null);
        }
      }
    },
    [clearIsolation],
  );

  const focusNode = useMemo(() => {
    if (!chain) return null;
    return visibleNodes.find((n) => n.id === chain.focus_node.id) ?? null;
  }, [chain, visibleNodes]);

  const highlightedNodeIds = useMemo<Set<string> | null>(() => {
    if (!chain || !focusNode) return null;
    const set = new Set<string>([chain.focus_node.id]);
    for (const a of chain.ancestors) set.add(a.id);
    for (const d of chain.dependents) set.add(d.id);
    return set;
  }, [chain, focusNode]);

  const highlightedEdgeIds = useMemo<Set<string> | null>(() => {
    if (!chain || !focusNode) return null;
    return new Set(chain.edges.map((e) => e.id));
  }, [chain, focusNode]);

  const flowNodes = useMemo<FlowNode<GraftDagNodeData>[]>(() => {
    return visibleNodes.map((node, idx) => {
      const pos = positions.get(node.id) ?? {
        x: (idx % 3) * (NODE_WIDTH + 34),
        y: Math.floor(idx / 3) * (NODE_HEIGHT + 52),
      };
      const dimmed = highlightedNodeIds != null && !highlightedNodeIds.has(node.id);
      const isFocus = chain?.focus_node.id === node.id;
      const isNowActive = activeFrontierIds.has(node.id);
      const display = getDisplayNodeText(node, translations, showOriginal);
      return {
        id: node.id,
        type: "graftBlueprint",
        position: pos,
        draggable: false,
        data: { node, display, dimmed, isFocus, isNowActive },
      };
    });
  }, [
    activeFrontierIds,
    chain?.focus_node.id,
    highlightedNodeIds,
    positions,
    showOriginal,
    translations,
    visibleNodes,
  ]);

  const flowEdges = useMemo<FlowEdge[]>(() => {
    const neutralStroke = isDark ? "rgba(245, 245, 247, 0.36)" : "rgba(17, 17, 19, 0.32)";
    const partOfStroke = isDark ? "rgba(245, 245, 247, 0.25)" : "rgba(17, 17, 19, 0.22)";
    const crimsonStroke = isDark ? "#FB7185" : "#9F1239";

    return visibleEdges.map((e) => {
      const { source, target } = visualEdgeEndpoints(e);
      const isHighlighted = highlightedEdgeIds == null || highlightedEdgeIds.has(e.id);
      const stroke =
        e.kind === "refutes"
          ? crimsonStroke
          : e.kind === "part_of"
            ? partOfStroke
            : neutralStroke;

      const dash =
        e.kind === "based_on"
          ? undefined
          : e.kind === "part_of" || e.kind === "refutes"
            ? "4 3"
            : "2 3";

      return {
        id: e.id,
        source,
        target,
        type: "smoothstep",
        animated: false,
        markerEnd: {
          type: MarkerType.ArrowClosed,
          width: 11,
          height: 11,
          color: stroke,
        },
        style: {
          stroke,
          strokeWidth: e.kind === "based_on" || e.kind === "refutes" ? 1.25 : 1.05,
          strokeDasharray: dash,
          opacity: isHighlighted ? 1 : 0.2,
          transition: "opacity 150ms ease",
        },
      };
    });
  }, [highlightedEdgeIds, isDark, visibleEdges]);

  const focusDisplay = useMemo(
    () => (focusNode ? getDisplayNodeText(focusNode, translations, showOriginal) : null),
    [focusNode, showOriginal, translations],
  );

  return (
    <div ref={containerRef} className="relative h-full w-full overflow-hidden">
      {nodes.length === 0 ? (
        <div className="flex h-full flex-col items-center justify-center px-8 text-center">
          <p className="text-[12.5px] font-medium text-neutral-600 dark:text-neutral-300">
            当前议题暂无可绘制的因果节点
          </p>
          <p className="mt-1 text-[11px] text-neutral-400 dark:text-neutral-500">
            切换至树视图添加节点，或由后台日志自动提炼后即可查看完整因果链。
          </p>
        </div>
      ) : (
        <>
          {/* Floating Top-Left Filter Pill Bar + Focus Mainline Button */}
          <div className="pointer-events-auto absolute top-2.5 left-3 z-20 flex flex-wrap items-center gap-1.5">
            <div
              role="tablist"
              aria-label="DAG 图谱筛选模式"
              className="graft-elevated-surface flex items-center rounded-md border border-black/[0.10] p-[2px] shadow-[0_2px_10px_rgba(0,0,0,0.06)] dark:border-white/[0.12] dark:shadow-[0_4px_14px_rgba(0,0,0,0.35)]"
            >
              {(
                [
                  { id: "mainline", label: "当前主线" },
                  { id: "all", label: `全量图谱 (${nodes.length})` },
                  { id: "risks", label: "否决与红线" },
                ] as const
              ).map((opt) => {
                const active = filterMode === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => setFilterMode(opt.id)}
                    className={`rounded-[4px] px-2 py-1 text-[10.5px] leading-none tabular-nums transition-colors ${
                      active
                        ? "bg-neutral-900 font-medium text-white dark:bg-neutral-100 dark:text-neutral-950"
                        : "text-neutral-600 hover:bg-black/[0.045] hover:text-neutral-950 dark:text-neutral-300 dark:hover:bg-white/[0.07] dark:hover:text-white"
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              onClick={handleFocusMainline}
              disabled={visibleNodes.length === 0}
              title="平滑居中聚焦至当前活跃主线节点"
              className="graft-elevated-surface inline-flex h-[26px] items-center gap-1 rounded-md border border-black/[0.10] px-2 text-[10.5px] font-medium text-neutral-700 shadow-[0_2px_10px_rgba(0,0,0,0.06)] transition-colors hover:bg-black/[0.05] hover:text-neutral-950 active:scale-[0.97] disabled:opacity-40 dark:border-white/[0.12] dark:text-neutral-200 dark:hover:bg-white/[0.08] dark:hover:text-white"
            >
              <Crosshair className="h-3 w-3" strokeWidth={1.25} />
              <span>聚焦主线</span>
            </button>

            {filterMode === "mainline" &&
              !mainlineFallbackToAll &&
              visibleNodes.length < nodes.length && (
                <span className="graft-elevated-surface rounded-md border border-black/[0.08] px-2 py-1 font-mono text-[9.5px] tabular-nums text-neutral-500 dark:border-white/[0.10] dark:text-neutral-400">
                  显示 {visibleNodes.length}/{nodes.length} · 已折叠已完成项
                </span>
              )}
          </div>

          {/* Empty filter state (e.g. Risks mode when zero rejected/stale/redlines exist) */}
          {visibleNodes.length === 0 ? (
            <div className="flex h-full flex-col items-center justify-center px-8 text-center">
              <p className="text-[12.5px] font-medium text-neutral-600 dark:text-neutral-300">
                当前议题暂无已否决、需重审或红线节点
              </p>
              <button
                type="button"
                onClick={() => setFilterMode("mainline")}
                className="mt-2.5 rounded-md border border-black/[0.12] px-3 py-1 text-[11px] font-medium text-neutral-700 transition-colors hover:bg-black/[0.05] dark:border-white/[0.14] dark:text-neutral-200 dark:hover:bg-white/[0.07]"
              >
                切回当前主线
              </button>
            </div>
          ) : (
            <ReactFlow
              className="graft-dag-flow"
              nodes={flowNodes}
              edges={flowEdges}
              nodeTypes={nodeTypes}
              minZoom={MIN_ZOOM}
              maxZoom={MAX_ZOOM}
              panOnScroll
              panOnScrollMode={PanOnScrollMode.Free}
              zoomOnScroll={false}
              zoomOnPinch
              panOnDrag
              nodesConnectable={false}
              elementsSelectable
              onNodeClick={(_ev, clicked) => {
                void handleSelectNode(clicked.id);
              }}
              onPaneClick={clearIsolation}
            >
              <Background
                variant={BackgroundVariant.Dots}
                gap={18}
                size={1}
                color={isDark ? "rgba(255,255,255,0.12)" : "rgba(0,0,0,0.12)"}
              />
              <Controls
                showInteractive={false}
                fitViewOptions={{ padding: 0.24, maxZoom: SAFE_FIT_MAX_ZOOM }}
                position="top-right"
              />
            </ReactFlow>
          )}

          {/* Clear Chinese Legend Overlay (hidden while bottom inspector is open) */}
          {!focusNode && visibleNodes.length > 0 && (
            <div className="pointer-events-none absolute bottom-2.5 left-3 z-10 flex flex-wrap items-center gap-x-3 gap-y-1 rounded-md border border-black/[0.08] bg-white/85 px-2.5 py-1 text-[10px] text-neutral-500 backdrop-blur-md dark:border-white/[0.10] dark:bg-[#17171A]/85 dark:text-neutral-400">
              <span className="flex items-center gap-1.5">
                <span className="inline-block h-[1.25px] w-3.5 bg-neutral-700 dark:bg-neutral-300" />
                <span>依赖依据</span>
              </span>
              <span className="flex items-center gap-1.5">
                <span className="inline-block w-3.5 border-t border-dashed border-neutral-500" />
                <span>子任务</span>
              </span>
              <span className="flex items-center gap-1.5">
                <span className="inline-block w-3.5 border-t border-dashed border-rose-800 dark:border-rose-400" />
                <span>反驳否决</span>
              </span>
              <span className="hidden opacity-75 sm:inline">
                · 滚轮平移 · ⌘+滚轮缩放 · 点击隔离因果链
              </span>
            </div>
          )}

          {/* Slim Bottom Causal Inspector Bar */}
          <AnimatePresence>
            {focusNode && chain && (
              <motion.div
                key="dag-inspector"
                initial={{ y: 24, opacity: 0 }}
                animate={{ y: 0, opacity: 1 }}
                exit={{ y: 24, opacity: 0 }}
                transition={SPRING_SHEET}
                className="graft-elevated-surface absolute right-3 bottom-3 left-3 z-20 flex items-center justify-between gap-3 rounded-lg border border-black/[0.11] px-3 py-2 dark:border-white/[0.13]"
              >
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2 text-[10px] tabular-nums text-neutral-500 dark:text-neutral-400">
                    <span className="rounded bg-black/[0.06] px-1.5 py-[0.5px] font-medium text-neutral-800 dark:bg-white/[0.09] dark:text-neutral-200">
                      {dagKindLabel(focusNode.kind)}
                    </span>
                    <span>{dagStatusMeta(focusNode).label}</span>
                    <span>·</span>
                    <span>上游 {chain.ancestors.length}</span>
                    <span>·</span>
                    <span>下游 {chain.dependents.length}</span>
                    {loadingChainId === focusNode.id && <span>· 计算中</span>}
                  </div>
                  <div className="mt-0.5 flex items-center gap-1.5">
                    <p className="truncate text-[12px] font-medium text-[#111113] dark:text-[#F5F5F7]">
                      {focusDisplay?.title ?? focusNode.title}
                    </p>
                    {focusDisplay?.isTranslated && (
                      <span
                        title={`已译 · 原文: ${focusNode.title}`}
                        className="shrink-0 rounded border border-black/[0.09] px-1 py-[0.5px] font-mono text-[8.5px] leading-none text-neutral-400 dark:border-white/[0.11] dark:text-neutral-500"
                      >
                        译
                      </span>
                    )}
                  </div>
                  {focusDisplay?.verdictReason && (
                    <p className="mt-0.5 truncate text-[10.5px] text-neutral-500 dark:text-neutral-400">
                      {focusDisplay.verdictReason}
                    </p>
                  )}
                </div>

                <div className="flex shrink-0 items-center gap-1">
                  {focusNode.status !== "accepted" && (
                    <button
                      type="button"
                      onClick={() => void onAccept(focusNode.id)}
                      className="flex h-7 items-center gap-1 rounded-md border border-black/[0.10] px-2 text-[11px] font-medium transition-colors hover:bg-black/[0.05] active:scale-[0.97] dark:border-white/[0.12] dark:hover:bg-white/[0.06]"
                    >
                      <Check className="h-3 w-3" strokeWidth={1.25} />
                      <span>采纳</span>
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => onRequestReject(focusNode)}
                    className="flex h-7 items-center gap-1 rounded-md border border-rose-800/25 px-2 text-[11px] font-medium text-rose-800 transition-colors hover:bg-rose-800/10 active:scale-[0.97] dark:border-rose-400/30 dark:text-rose-300 dark:hover:bg-rose-400/15"
                  >
                    <Ban className="h-3 w-3" strokeWidth={1.25} />
                    <span>局部否决</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onFocusBrief(focusNode.id)}
                    className="flex h-7 items-center gap-1 rounded-md border border-black/[0.10] px-2 text-[11px] transition-colors hover:bg-black/[0.05] active:scale-[0.97] dark:border-white/[0.12] dark:hover:bg-white/[0.06]"
                  >
                    <Target className="h-3 w-3" strokeWidth={1.25} />
                    <span>聚焦简报</span>
                  </button>
                  <button
                    type="button"
                    onClick={clearIsolation}
                    title="清除因果隔离 (Esc)"
                    className="flex h-7 items-center gap-1 rounded-md px-2 text-[11px] text-neutral-500 transition-colors hover:bg-black/[0.05] hover:text-neutral-900 dark:text-neutral-400 dark:hover:bg-white/[0.06] dark:hover:text-neutral-100"
                  >
                    <X className="h-3 w-3" strokeWidth={1.25} />
                    <span>清除</span>
                  </button>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </>
      )}
    </div>
  );
}

export function ReasoningDagView(props: ReasoningDagViewProps) {
  return (
    <ReactFlowProvider>
      <ReasoningDagCanvas {...props} />
    </ReactFlowProvider>
  );
}
