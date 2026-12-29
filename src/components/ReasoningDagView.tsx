import {
  Background,
  BackgroundVariant,
  Controls,
  Handle,
  MarkerType,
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
import { Ban, Check, Lock, Target, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { getDisplayNodeText, nodeKindCode, nodeStatusLabel, type DisplayNodeText } from "../lib/format";
import { SPRING_SHEET } from "../lib/motion";
import type { CausalChain, Edge, Node, NodeTranslation } from "../types";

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

interface GraftDagNodeData extends Record<string, unknown> {
  node: Node;
  display: DisplayNodeText;
  dimmed: boolean;
  isFocus: boolean;
}

const NODE_WIDTH = 224;
const NODE_HEIGHT = 76;

const elk = new ELK();

const GraftBlueprintNode = memo(function GraftBlueprintNode({
  data,
}: NodeProps<FlowNode<GraftDagNodeData>>) {
  const { node, display, dimmed, isFocus } = data;
  const isRejected = node.status === "rejected";
  const isStale = node.status === "stale";
  const isAccepted = node.status === "accepted" || node.status === "completed";

  const leftBar = isRejected
    ? "border-l-2 border-l-rose-800 dark:border-l-rose-400"
    : isStale
      ? "border-l-2 border-l-amber-600 dark:border-l-amber-400"
      : isAccepted
        ? "border-l-2 border-l-neutral-900 dark:border-l-neutral-100"
        : "border-l-2 border-l-neutral-300 dark:border-l-neutral-600";

  return (
    <div
      style={{ width: NODE_WIDTH, opacity: dimmed ? 0.22 : 1 }}
      className={`rounded-md border bg-white/92 px-2.5 py-2 text-[#111113] transition-opacity duration-150 dark:bg-[#19191D]/92 dark:text-[#F5F5F7] ${leftBar} ${
        isFocus
          ? "border-neutral-900 ring-1 ring-neutral-900/20 dark:border-neutral-100 dark:ring-neutral-100/25"
          : "border-black/[0.11] hover:border-black/[0.24] dark:border-white/[0.12] dark:hover:border-white/[0.26]"
      }`}
    >
      <Handle type="target" position={Position.Top} />

      <div className="flex items-center justify-between gap-1.5">
        <span className="font-mono text-[9.5px] font-medium tracking-wider text-neutral-400 dark:text-neutral-500">
          {nodeKindCode(node.kind)}
        </span>
        <div className="flex items-center gap-1">
          {isStale && (
            <span className="font-mono text-[9px] text-amber-700 dark:text-amber-400">
              上游已变更
            </span>
          )}
          {display.isTranslated && (
            <span
              title={`已译 · 原文: ${node.title}`}
              className="rounded border border-black/[0.09] px-1 font-mono text-[8.5px] text-neutral-400 dark:border-white/[0.11] dark:text-neutral-500"
            >
              译
            </span>
          )}
          {node.status === "proposed" && node.verdict_by === "auto" && (
            <span className="rounded border border-black/[0.09] px-1 font-mono text-[8.5px] uppercase text-neutral-500 dark:border-white/[0.12] dark:text-neutral-400">
              auto
            </span>
          )}
          {node.human_locked && (
            <Lock className="h-[9.5px] w-[9.5px] text-neutral-400" strokeWidth={1.5} />
          )}
        </div>
      </div>

      <p
        className={`mt-1 line-clamp-2 text-[11.5px] leading-[1.35] font-medium ${
          isRejected
            ? "text-neutral-500 line-through decoration-rose-800/60 dark:text-neutral-400 dark:decoration-rose-400/60"
            : ""
        }`}
      >
        {display.title}
      </p>

      {display.verdictReason && (
        <p
          className={`mt-1 truncate font-mono text-[9.5px] ${
            isRejected
              ? "text-rose-800/90 dark:text-rose-400/90"
              : "text-neutral-500 dark:text-neutral-400"
          }`}
        >
          {display.verdictReason}
        </p>
      )}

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
  const { fitView } = useReactFlow();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const fitTimerRef = useRef<number | null>(null);
  const [positions, setPositions] = useState<Map<string, { x: number; y: number }>>(
    () => new Map(),
  );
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

  // Invalidate any in-flight chain requests on unmount
  useEffect(() => {
    return () => {
      chainReqSeqRef.current += 1;
      loadingFocusIdRef.current = null;
    };
  }, []);

  // Re-validate or clear isolation when underlying nodes/edges change (sequence-guarded)
  useEffect(() => {
    const activeFocusId = focusIdRef.current;
    if (!activeFocusId) {
      const pendingId = loadingFocusIdRef.current;
      if (pendingId && !nodes.some((n) => n.id === pendingId)) {
        clearIsolation();
      }
      return;
    }
    const exists = nodes.some((n) => n.id === activeFocusId);
    if (!exists) {
      clearIsolation();
      return;
    }
    const reqId = ++chainReqSeqRef.current;
    loadingFocusIdRef.current = activeFocusId;
    void api
      .getCausalChain(activeFocusId)
      .then((next) => {
        if (chainReqSeqRef.current !== reqId) return;
        if (!nodesRef.current.some((n) => n.id === next.focus_node.id)) {
          clearIsolation();
          return;
        }
        loadingFocusIdRef.current = null;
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
      }
    };
  }, [clearIsolation, nodes, edges]);

  // Run ELK layered auto-layout whenever graph topology changes
  useEffect(() => {
    let cancelled = false;

    const validNodeIds = new Set(nodes.map((n) => n.id));
    const validEdges = edges.filter(
      (e) => validNodeIds.has(e.from_id) && validNodeIds.has(e.to_id) && e.from_id !== e.to_id,
    );

    if (nodes.length === 0) {
      setPositions(new Map());
      return;
    }

    const elkGraph = {
      id: "root",
      layoutOptions: {
        "elk.algorithm": "layered",
        "elk.direction": "DOWN",
        "elk.layered.spacing.nodeNodeBetweenLayers": "54",
        "elk.spacing.nodeNode": "28",
        "elk.layered.nodePlacement.strategy": "NETWORK_SIMPLEX",
        "elk.edgeRouting": "ORTHOGONAL",
      },
      children: nodes.map((n) => ({
        id: n.id,
        width: NODE_WIDTH,
        height: n.verdict_reason ? NODE_HEIGHT + 16 : NODE_HEIGHT,
      })),
      edges: validEdges.map((e) => {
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
        // Deterministic grid fallback if ELK encounters an edge case
        const map = new Map<string, { x: number; y: number }>();
        nodes.forEach((n, idx) => {
          map.set(n.id, {
            x: (idx % 3) * (NODE_WIDTH + 32),
            y: Math.floor(idx / 3) * (NODE_HEIGHT + 48),
          });
        });
        setPositions(map);
        setLayoutSeq((s) => s + 1);
      });

    return () => {
      cancelled = true;
    };
  }, [nodes, edges]);

  const scheduleFitView = useCallback(
    (delayMs: number, durationMs = 180) => {
      if (fitTimerRef.current !== null) {
        window.clearTimeout(fitTimerRef.current);
      }
      fitTimerRef.current = window.setTimeout(() => {
        fitTimerRef.current = null;
        void fitView({ padding: 0.18, maxZoom: 1.05, duration: durationMs });
      }, delayMs);
    },
    [fitView],
  );

  // Smoothly frame the DAG whenever ELK finishes computing a layout
  useEffect(() => {
    if (layoutSeq === 0 || nodes.length === 0) return;
    scheduleFitView(40, 200);
  }, [layoutSeq, nodes.length, scheduleFitView]);

  // Re-fit automatically as panel width settles during `440px <-> 760px` expansion/resize
  useEffect(() => {
    const el = containerRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    let lastW = Math.round(el.clientWidth);
    let lastH = Math.round(el.clientHeight);
    const observer = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (!rect || nodes.length === 0 || layoutSeq === 0) return;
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
  }, [layoutSeq, nodes.length, scheduleFitView]);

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

  const handleSelectNode = useCallback(
    async (nodeId: string) => {
      const reqId = ++chainReqSeqRef.current;
      loadingFocusIdRef.current = nodeId;
      setLoadingChainId(nodeId);
      try {
        const next = await api.getCausalChain(nodeId);
        if (chainReqSeqRef.current !== reqId) return;
        if (!nodesRef.current.some((n) => n.id === next.focus_node.id)) {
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
    return nodes.find((n) => n.id === chain.focus_node.id) ?? null;
  }, [chain, nodes]);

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
    return nodes.map((node, idx) => {
      const pos = positions.get(node.id) ?? {
        x: (idx % 3) * (NODE_WIDTH + 32),
        y: Math.floor(idx / 3) * (NODE_HEIGHT + 44),
      };
      const dimmed = highlightedNodeIds != null && !highlightedNodeIds.has(node.id);
      const isFocus = chain?.focus_node.id === node.id;
      const display = getDisplayNodeText(node, translations, showOriginal);
      return {
        id: node.id,
        type: "graftBlueprint",
        position: pos,
        draggable: false,
        data: { node, display, dimmed, isFocus },
      };
    });
  }, [chain?.focus_node.id, highlightedNodeIds, nodes, positions, showOriginal, translations]);

  const flowEdges = useMemo<FlowEdge[]>(() => {
    const validIds = new Set(nodes.map((n) => n.id));
    const neutralStroke = isDark ? "rgba(245, 245, 247, 0.34)" : "rgba(17, 17, 19, 0.30)";
    const partOfStroke = isDark ? "rgba(245, 245, 247, 0.24)" : "rgba(17, 17, 19, 0.22)";
    const crimsonStroke = isDark ? "#FB7185" : "#9F1239";

    return edges
      .filter((e) => validIds.has(e.from_id) && validIds.has(e.to_id))
      .map((e) => {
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
            opacity: isHighlighted ? 1 : 0.22,
            transition: "opacity 150ms ease",
          },
        };
      });
  }, [edges, highlightedEdgeIds, isDark, nodes]);

  const focusDisplay = useMemo(
    () => (focusNode ? getDisplayNodeText(focusNode, translations, showOriginal) : null),
    [focusNode, showOriginal, translations],
  );

  if (nodes.length === 0) {
    return (
      <div className="flex h-full flex-col items-center justify-center px-8 text-center">
        <p className="text-[12.5px] font-medium text-neutral-600 dark:text-neutral-300">
          当前议题暂无可绘制的因果节点
        </p>
        <p className="mt-1 text-[11px] text-neutral-400 dark:text-neutral-500">
          切换至树视图添加节点，或由后台日志自动提炼后即可查看完整因果链。
        </p>
      </div>
    );
  }

  return (
    <div ref={containerRef} className="relative h-full w-full overflow-hidden">
      {/* Blueprint Legend Overlay */}
      <div className="pointer-events-none absolute top-2.5 left-3 z-10 flex items-center gap-3 rounded-md border border-black/[0.08] bg-white/80 px-2.5 py-1 font-mono text-[10px] text-neutral-500 backdrop-blur-md dark:border-white/[0.10] dark:bg-[#17171A]/80 dark:text-neutral-400">
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-[1.25px] w-3.5 bg-neutral-700 dark:bg-neutral-300" />
          based_on
        </span>
        <span className="flex items-center gap-1.5">
          <span className="inline-block w-3.5 border-t border-dashed border-neutral-500" />
          part_of
        </span>
        <span className="flex items-center gap-1.5">
          <span className="inline-block w-3.5 border-t border-dashed border-rose-800 dark:border-rose-400" />
          refutes
        </span>
        <span className="hidden opacity-65 sm:inline">· 点击任意节点隔离因果链</span>
      </div>

      <ReactFlow
        className="graft-dag-flow"
        nodes={flowNodes}
        edges={flowEdges}
        nodeTypes={nodeTypes}
        fitView
        fitViewOptions={{ padding: 0.18, maxZoom: 1.05 }}
        minZoom={0.4}
        maxZoom={1.6}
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
        <Controls showInteractive={false} position="top-right" />
      </ReactFlow>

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
              <div className="flex items-center gap-2 font-mono text-[10px] tabular-nums text-neutral-500 dark:text-neutral-400">
                <span className="font-medium text-neutral-800 dark:text-neutral-200">
                  {nodeKindCode(focusNode.kind)}
                </span>
                <span>{nodeStatusLabel(focusNode.status)}</span>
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
                <p className="mt-0.5 truncate font-mono text-[10px] text-neutral-500 dark:text-neutral-400">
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
                  <Check className="h-3 w-3" strokeWidth={1.5} />
                  <span>采纳</span>
                </button>
              )}
              <button
                type="button"
                onClick={() => onRequestReject(focusNode)}
                className="flex h-7 items-center gap-1 rounded-md border border-rose-800/25 px-2 text-[11px] font-medium text-rose-800 transition-colors hover:bg-rose-800/10 active:scale-[0.97] dark:border-rose-400/30 dark:text-rose-300 dark:hover:bg-rose-400/15"
              >
                <Ban className="h-3 w-3" strokeWidth={1.5} />
                <span>局部否决</span>
              </button>
              <button
                type="button"
                onClick={() => onFocusBrief(focusNode.id)}
                className="flex h-7 items-center gap-1 rounded-md border border-black/[0.10] px-2 text-[11px] transition-colors hover:bg-black/[0.05] active:scale-[0.97] dark:border-white/[0.12] dark:hover:bg-white/[0.06]"
              >
                <Target className="h-3 w-3" strokeWidth={1.5} />
                <span>聚焦简报</span>
              </button>
              <button
                type="button"
                onClick={clearIsolation}
                title="清除因果隔离 (Esc)"
                className="flex h-7 items-center gap-1 rounded-md px-2 text-[11px] text-neutral-500 transition-colors hover:bg-black/[0.05] hover:text-neutral-900 dark:text-neutral-400 dark:hover:bg-white/[0.06] dark:hover:text-neutral-100"
              >
                <X className="h-3 w-3" strokeWidth={1.5} />
                <span>清除</span>
              </button>
            </div>
          </motion.div>
        )}
        </AnimatePresence>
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
