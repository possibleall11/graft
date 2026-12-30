import {
  AlertTriangle,
  Ban,
  Check,
  ChevronDown,
  ChevronRight,
  CircleCheck,
  FileCode2,
  GitBranchPlus,
  Loader2,
  Lock,
  Plus,
  RotateCcw,
  Search,
  ShieldAlert,
  SlidersHorizontal,
  Target,
  Trash2,
  X,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  formatCompactTokens,
  getDisplayNodeText,
  shortenPath,
  toolBadge,
} from "../lib/format";
import { SPRING_SNAPPY } from "../lib/motion";
import { formatError } from "../lib/utils";
import type {
  ActiveSessionView,
  CreateNodePayload,
  Edge,
  EdgeKind,
  Node,
  NodeKind,
  NodeStatus,
  NodeTranslation,
  SessionView,
  SubagentActivityView,
} from "../types";
import type { SettingsTab } from "./SettingsSheet";

interface ReasoningTreeViewProps {
  workspaceId: string | null;
  topicId: string | null;
  topicTitle?: string | null;
  nodes: Node[];
  globalRedlines: Node[];
  edges: Edge[];
  translations: Record<string, NodeTranslation>;
  showOriginal: boolean;
  activeSession: SessionView | null;
  activeTopicSessions?: ActiveSessionView[];
  backfilling: boolean;
  backfillBusyLabel?: string;
  justClearedAutoNodes?: boolean;
  distillerConfigured: boolean;
  distillerStatusLabel: string;
  onAccept: (nodeId: string) => Promise<void>;
  onRequestReject: (node: Node) => void;
  onFocusBrief: (nodeId: string) => void;
  onDelete: (nodeId: string) => Promise<void>;
  onCreateNode: (
    payload: CreateNodePayload,
    edgeLink?: { targetId: string; kind: EdgeKind },
  ) => Promise<void>;
  onBackfillSession: () => Promise<void> | void;
  onOpenSettings: (tab: SettingsTab) => void;
}

type TreeFilterMode = "focus" | "all" | "risks";

const COMPOSER_KINDS: NodeKind[] = ["goal", "proposal", "premise", "gap", "red_line"];

const PREMISE_STATUS_ORDER: Record<NodeStatus, number> = {
  rejected: 0,
  stale: 1,
  accepted: 2,
  proposed: 3,
  completed: 4,
  superseded: 5,
};

interface NestedPremiseEntry {
  node: Node;
  isReference: boolean;
}

interface ProposalTreeItem {
  node: Node;
  children: ProposalTreeItem[];
  linkedPremises: NestedPremiseEntry[];
  otherRefs: Node[];
  newestTimestamp: string;
}

function cmpAscii(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

function nodeTimestamp(node: Node): string {
  return node.updated_at || node.created_at || "";
}

function compareNewestFirst(a: Node, b: Node): number {
  const updDiff = cmpAscii(nodeTimestamp(b), nodeTimestamp(a));
  if (updDiff !== 0) return updDiff;
  const crtDiff = cmpAscii(b.created_at, a.created_at);
  if (crtDiff !== 0) return crtDiff;
  return cmpAscii(b.id, a.id);
}

function treeKindLabel(kind: NodeKind): string {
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

function treeStatusMeta(node: Node): {
  label: string;
  className: string;
} {
  switch (node.status) {
    case "rejected":
      return {
        label: "已否决",
        className:
          "border-rose-800/25 bg-rose-800/[0.07] text-rose-800 dark:border-rose-400/25 dark:bg-rose-400/[0.11] dark:text-rose-300",
      };
    case "stale":
      return {
        label: "需重审",
        className:
          "border-amber-600/30 bg-amber-600/[0.08] text-amber-800 dark:border-amber-400/30 dark:bg-amber-400/[0.11] dark:text-amber-300",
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
            "border-emerald-700/25 bg-emerald-600/[0.08] text-emerald-800 dark:border-emerald-400/25 dark:bg-emerald-400/[0.10] dark:text-emerald-300",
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
          "border-black/[0.13] bg-black/[0.04] text-neutral-700 dark:border-white/[0.15] dark:bg-white/[0.06] dark:text-neutral-200",
      };
  }
}

/**
 * Deterministic Primary Goal selection mirroring `crates/graft-watcher/src/distiller.rs::select_primary_goal`:
 * active (`accepted`/`proposed`) > `completed` > `stale`, then `human_locked`, then `accepted`,
 * then oldest `created_at` ASC, then `id` ASC. Excludes `rejected` and `superseded`.
 */
function selectPrimaryGoal(nodes: Node[]): Node | null {
  const lifecycleTier = (status: NodeStatus): number => {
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
    const tierDiff = lifecycleTier(candidate.status) - lifecycleTier(best.status);
    if (tierDiff !== 0) {
      if (tierDiff < 0) best = candidate;
      continue;
    }
    const lockDiff = (candidate.human_locked ? 0 : 1) - (best.human_locked ? 0 : 1);
    if (lockDiff !== 0) {
      if (lockDiff < 0) best = candidate;
      continue;
    }
    const accDiff =
      (candidate.status === "accepted" ? 0 : 1) - (best.status === "accepted" ? 0 : 1);
    if (accDiff !== 0) {
      if (accDiff < 0) best = candidate;
      continue;
    }
    const createdDiff = cmpAscii(candidate.created_at, best.created_at);
    if (createdDiff !== 0) {
      if (createdDiff < 0) best = candidate;
      continue;
    }
    if (cmpAscii(candidate.id, best.id) < 0) {
      best = candidate;
    }
  }
  return best;
}

function StatusGlyph({ node }: { node: Node }) {
  switch (node.status) {
    case "accepted":
      return node.kind === "proposal" ? (
        <span
          className="h-[6px] w-[6px] shrink-0 rounded-full bg-emerald-600 dark:bg-emerald-400"
          title="推进中"
        />
      ) : (
        <span
          className="h-[6px] w-[6px] shrink-0 rounded-full bg-neutral-900 dark:bg-neutral-100"
          title="已采纳"
        />
      );
    case "completed":
      return (
        <Check
          className="h-3 w-3 shrink-0 text-neutral-500 dark:text-neutral-400"
          strokeWidth={1.5}
          aria-label="已完成"
        />
      );
    case "rejected":
      return (
        <span
          className="h-[6px] w-[6px] shrink-0 rounded-full bg-rose-800 dark:bg-rose-400"
          title="已否决"
        />
      );
    case "stale":
      return (
        <span
          className="h-[6px] w-[6px] shrink-0 rounded-full border border-dashed border-amber-700 dark:border-amber-400"
          title="需重审"
        />
      );
    case "superseded":
      return (
        <span
          className="h-[6px] w-[6px] shrink-0 rounded-full bg-neutral-300 dark:bg-neutral-600"
          title="已替代"
        />
      );
    case "proposed":
    default:
      return (
        <span
          className="h-[6px] w-[6px] shrink-0 rounded-full border-[1.5px] border-neutral-600 dark:border-neutral-300"
          title="待确认"
        />
      );
  }
}

function TranslatedMicroBadge({ originalTitle }: { originalTitle: string }) {
  return (
    <span
      title={`已译 · 原文: ${originalTitle}`}
      className="shrink-0 rounded border border-black/[0.09] px-1 py-[0.5px] font-mono text-[8.5px] leading-none text-neutral-400 dark:border-white/[0.11] dark:text-neutral-500"
    >
      译
    </span>
  );
}

function nodeMatchesQuery(
  node: Node,
  query: string,
  translations: Record<string, NodeTranslation>,
  showOriginal: boolean,
): boolean {
  if (!query) return true;
  const display = getDisplayNodeText(node, translations, showOriginal);
  const haystack = [
    display.title,
    display.detail,
    display.verdictReason ?? "",
    node.title,
    node.detail,
    node.verdict_reason ?? "",
    treeKindLabel(node.kind),
    treeStatusMeta(node).label,
    ...node.file_anchors,
  ]
    .join("\n")
    .toLowerCase();
  return haystack.includes(query);
}

export function ReasoningTreeView({
  workspaceId,
  topicId,
  topicTitle,
  nodes,
  globalRedlines,
  edges,
  translations,
  showOriginal,
  activeSession,
  activeTopicSessions = [],
  backfilling,
  backfillBusyLabel,
  justClearedAutoNodes = false,
  distillerConfigured,
  distillerStatusLabel,
  onAccept,
  onRequestReject,
  onFocusBrief,
  onDelete,
  onCreateNode,
  onBackfillSession,
  onOpenSettings,
}: ReasoningTreeViewProps) {
  const scrollPaneRef = useRef<HTMLDivElement | null>(null);
  const gapsSectionRef = useRef<HTMLElement | null>(null);
  const rejectedSectionRef = useRef<HTMLElement | null>(null);
  const redlinesSectionRef = useRef<HTMLElement | null>(null);

  const [filterMode, setFilterMode] = useState<TreeFilterMode>("focus");
  const [keyword, setKeyword] = useState("");

  // Section expansion state (tri-state overrides reset on topic & filterMode switch so
  // `全部节点` / `否决与红线` auto-open on entry while letting users collapse without leaking across tabs)
  const [activeOpen, setActiveOpen] = useState(true);
  const [gapsOpen, setGapsOpen] = useState(true);
  const [rejectedOpen, setRejectedOpen] = useState(true);
  const [redlinesOpenOverride, setRedlinesOpenOverride] = useState<boolean | null>(null);
  const [completedOpenOverride, setCompletedOpenOverride] = useState<boolean | null>(null);
  const [otherPremisesOpenOverride, setOtherPremisesOpenOverride] = useState<boolean | null>(null);

  const [expandedDetailKeys, setExpandedDetailKeys] = useState<Set<string>>(() => new Set());
  const [premiseGroupOverrides, setPremiseGroupOverrides] = useState<Record<string, boolean>>({});
  const [highlightedNodeId, setHighlightedNodeId] = useState<string | null>(null);
  const [composerOpen, setComposerOpen] = useState(false);

  // Composer fields
  const [kind, setKind] = useState<NodeKind>("proposal");
  const [title, setTitle] = useState("");
  const [detail, setDetail] = useState("");
  const [linkKind, setLinkKind] = useState<"none" | "part_of" | "based_on">("none");
  const [linkTargetId, setLinkTargetId] = useState("");
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);

  const highlightTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (highlightTimerRef.current !== null) {
        window.clearTimeout(highlightTimerRef.current);
      }
    };
  }, []);

  const globalRedlineIds = useMemo(
    () => new Set(globalRedlines.map((r) => r.id)),
    [globalRedlines],
  );

  // Reset per-topic UI state cleanly on topic switch
  useEffect(() => {
    setFilterMode("focus");
    setKeyword("");
    setActiveOpen(true);
    setGapsOpen(true);
    setRejectedOpen(true);
    setRedlinesOpenOverride(null);
    setCompletedOpenOverride(null);
    setOtherPremisesOpenOverride(null);
    setExpandedDetailKeys(new Set());
    setPremiseGroupOverrides({});
    setHighlightedNodeId(null);
    setLinkKind("none");
    setLinkTargetId("");
    setCreateError(null);
    if (!workspaceId || !topicId) {
      setComposerOpen(false);
    }
  }, [topicId, workspaceId]);

  // Clear section collapse overrides whenever user switches filter tabs so overrides never leak across modes
  useEffect(() => {
    setRedlinesOpenOverride(null);
    setCompletedOpenOverride(null);
    setOtherPremisesOpenOverride(null);
  }, [filterMode]);

  useEffect(() => {
    if (linkKind === "none") return;
    if (nodes.length === 0) {
      setLinkKind("none");
      setLinkTargetId("");
      return;
    }
    if (!nodes.some((n) => n.id === linkTargetId)) {
      setLinkTargetId(nodes[0].id);
    }
  }, [linkKind, linkTargetId, nodes]);

  // Display-only live collaboration summary for this topic (never mixed into Reasoning Graph nodes!)
  const liveCollab = useMemo(() => {
    const liveSessions = activeTopicSessions.filter((v) => v.liveness !== "idle");
    if (liveSessions.length === 0) return null;
    const hasRunning = liveSessions.some((v) => v.liveness === "running");
    const toolOrder: string[] = [];
    const subagents: SubagentActivityView[] = [];
    for (const view of liveSessions) {
      const badge = toolBadge(view.session.tool);
      if (!toolOrder.includes(badge)) toolOrder.push(badge);
      for (const sub of view.subagents ?? []) {
        if (
          (sub.status === "working" || sub.status === "waiting") &&
          !subagents.some((s) => s.id === sub.id)
        ) {
          subagents.push(sub);
        }
      }
    }
    return {
      hasRunning,
      toolsLabel: toolOrder.join(" + "),
      sessionCount: liveSessions.length,
      subagents,
    };
  }, [activeTopicSessions]);

  // Build structured human-first reasoning model (zero dropped nodes, newest-first active proposals)
  const model = useMemo(() => {
    const rawNodeMap = new Map<string, Node>();
    for (const n of nodes) rawNodeMap.set(n.id, n);

    const rawPartOfChildCount = new Map<string, number>();
    for (const e of edges) {
      if (
        e.kind === "part_of" &&
        e.from_id !== e.to_id &&
        rawNodeMap.has(e.from_id) &&
        rawNodeMap.has(e.to_id)
      ) {
        rawPartOfChildCount.set(e.to_id, (rawPartOfChildCount.get(e.to_id) ?? 0) + 1);
      }
    }

    const isDedupedGlobalRedline = (n: Node) =>
      n.is_global_redline &&
      globalRedlineIds.has(n.id) &&
      (rawPartOfChildCount.get(n.id) ?? 0) === 0;

    const visibleNodes = nodes.filter((n) => !isDedupedGlobalRedline(n));
    const nodeMap = new Map<string, Node>();
    for (const n of visibleNodes) nodeMap.set(n.id, n);

    const primaryGoal = selectPrimaryGoal(visibleNodes);

    const partOfParent = new Map<string, string>();
    const rawPremisesByDependent = new Map<string, Node[]>();
    const otherRefsByDependent = new Map<string, Node[]>();

    for (const e of edges) {
      if (e.from_id === e.to_id || !nodeMap.has(e.from_id) || !nodeMap.has(e.to_id)) {
        continue;
      }
      if (e.kind === "part_of") {
        if (primaryGoal && e.from_id === primaryGoal.id) continue;
        if (!partOfParent.has(e.from_id)) {
          partOfParent.set(e.from_id, e.to_id);
        }
      } else if (e.kind === "based_on") {
        const target = nodeMap.get(e.to_id)!;
        if (target.kind === "premise") {
          const list = rawPremisesByDependent.get(e.from_id) ?? [];
          if (!list.some((p) => p.id === target.id)) {
            list.push(target);
            rawPremisesByDependent.set(e.from_id, list);
          }
        } else {
          const list = otherRefsByDependent.get(e.from_id) ?? [];
          if (!list.some((r) => r.id === target.id)) {
            list.push(target);
            otherRefsByDependent.set(e.from_id, list);
          }
        }
      }
    }

    const sortPremises = (list: Node[]) =>
      [...list].sort((a, b) => {
        const so = PREMISE_STATUS_ORDER[a.status] - PREMISE_STATUS_ORDER[b.status];
        if (so !== 0) return so;
        return compareNewestFirst(a, b);
      });

    // Partition non-primary-goal visible nodes into crisp human-first buckets
    const activeProposalPool: Node[] = [];
    const openGaps: Node[] = [];
    const rejectedAndLocalRedlines: Node[] = [];
    const completedNodes: Node[] = [];
    const premisePool: Node[] = [];

    for (const n of visibleNodes) {
      if (primaryGoal && n.id === primaryGoal.id) continue;

      if (n.status === "rejected" || (n.kind === "red_line" && n.status !== "completed" && n.status !== "superseded")) {
        rejectedAndLocalRedlines.push(n);
      } else if (n.status === "completed" || n.status === "superseded") {
        completedNodes.push(n);
      } else if (n.kind === "gap") {
        openGaps.push(n);
      } else if (n.kind === "premise") {
        premisePool.push(n);
      } else {
        // proposal or secondary goal with status proposed | accepted | stale
        activeProposalPool.push(n);
      }
    }

    // Now-Focus top 1–2 active proposals (proposed / accepted, strictly newest-first!)
    const nowActiveProposals = activeProposalPool
      .filter((n) => n.kind === "proposal" && (n.status === "proposed" || n.status === "accepted"))
      .sort((a, b) => {
        // Newest-first strictly so latest progress always surfaces at top
        return compareNewestFirst(a, b);
      })
      .slice(0, 2);

    // Build nested active proposal tree (so active sub-proposals sit cleanly under active parent
    // while ordering sibling branches by their newest activity timestamp DESC!)
    const activeIdSet = new Set(activeProposalPool.map((n) => n.id));
    const activeChildrenMap = new Map<string, Node[]>();
    const activeRoots: Node[] = [];

    for (const n of activeProposalPool) {
      const parentId = partOfParent.get(n.id);
      if (parentId && activeIdSet.has(parentId)) {
        const list = activeChildrenMap.get(parentId) ?? [];
        list.push(n);
        activeChildrenMap.set(parentId, list);
      } else {
        activeRoots.push(n);
      }
    }

    const attachedPremiseIds = new Set<string>();
    const seenPremiseIds = new Set<string>();

    const hydratePremises = (nodeId: string, directChildIds: Set<string>): NestedPremiseEntry[] => {
      const raw = sortPremises(rawPremisesByDependent.get(nodeId) ?? []);
      const entries: NestedPremiseEntry[] = [];
      for (const prem of raw) {
        if (directChildIds.has(prem.id)) continue;
        // Rejected premises are also showcased in "已否决与避坑", so we still keep them
        // visible in context as linked premises without hiding them from the avoid-trap section.
        if (prem.status !== "rejected" && prem.status !== "completed" && prem.status !== "superseded") {
          attachedPremiseIds.add(prem.id);
        }
        const isReference = seenPremiseIds.has(prem.id);
        seenPremiseIds.add(prem.id);
        entries.push({ node: prem, isReference });
      }
      return entries;
    };

    const visitedActive = new Set<string>();
    const buildActiveBranch = (node: Node, ancestry: Set<string>): ProposalTreeItem => {
      visitedActive.add(node.id);
      const nextAnc = new Set(ancestry);
      nextAnc.add(node.id);
      const rawChildren = (activeChildrenMap.get(node.id) ?? []).filter(
        (c) => !nextAnc.has(c.id) && !visitedActive.has(c.id),
      );
      const children = rawChildren
        .map((c) => buildActiveBranch(c, nextAnc))
        .sort((a, b) => cmpAscii(b.newestTimestamp, a.newestTimestamp));

      const directChildIds = new Set(children.map((c) => c.node.id));
      const linkedPremises = hydratePremises(node.id, directChildIds);

      let newestTimestamp = nodeTimestamp(node);
      for (const child of children) {
        if (child.newestTimestamp > newestTimestamp) {
          newestTimestamp = child.newestTimestamp;
        }
      }

      return {
        node,
        children,
        linkedPremises,
        otherRefs: otherRefsByDependent.get(node.id) ?? [],
        newestTimestamp,
      };
    };

    const activeProposalTree: ProposalTreeItem[] = [];
    for (const root of activeRoots) {
      if (visitedActive.has(root.id)) continue;
      activeProposalTree.push(buildActiveBranch(root, new Set()));
    }
    // Cycle safety for pure active cycles
    for (const n of activeProposalPool) {
      if (visitedActive.has(n.id)) continue;
      activeProposalTree.push(buildActiveBranch(n, new Set()));
    }
    // Sort active branches NEWEST-FIRST (putting stale slightly after proposed/accepted only on tie)
    activeProposalTree.sort((a, b) => {
      const aStaleOnly = a.node.status === "stale" && a.children.length === 0 ? 1 : 0;
      const bStaleOnly = b.node.status === "stale" && b.children.length === 0 ? 1 : 0;
      if (aStaleOnly !== bStaleOnly) return aStaleOnly - bStaleOnly;
      const tsDiff = cmpAscii(b.newestTimestamp, a.newestTimestamp);
      if (tsDiff !== 0) return tsDiff;
      return compareNewestFirst(a.node, b.node);
    });

    // Hydrate premises for gaps, rejected, completed as well
    const buildFlatItems = (list: Node[]): ProposalTreeItem[] =>
      [...list].sort(compareNewestFirst).map((node) => ({
        node,
        children: [],
        linkedPremises: hydratePremises(node.id, new Set()),
        otherRefs: otherRefsByDependent.get(node.id) ?? [],
        newestTimestamp: nodeTimestamp(node),
      }));

    const gapItems = buildFlatItems(openGaps);
    const rejectedItems = buildFlatItems(rejectedAndLocalRedlines);
    const completedItems = buildFlatItems(completedNodes);

    // Remaining unattached premises (so 0 nodes are dropped)
    const otherPremises = premisePool
      .filter((p) => !attachedPremiseIds.has(p.id))
      .sort((a, b) => {
        const so = PREMISE_STATUS_ORDER[a.status] - PREMISE_STATUS_ORDER[b.status];
        if (so !== 0) return so;
        return compareNewestFirst(a, b);
      });

    // Build ALL stale nodes across visibleNodes (proposals, premises, gaps, goals) with
    // non-mutating premise/ref hydration so `否决与红线` keeps causal drawers & search parity.
    const staleItems: ProposalTreeItem[] = visibleNodes
      .filter((n) => n.status === "stale")
      .sort(compareNewestFirst)
      .map((node) => ({
        node,
        children: [],
        linkedPremises: sortPremises(rawPremisesByDependent.get(node.id) ?? []).map((prem) => ({
          node: prem,
          isReference: false,
        })),
        otherRefs: otherRefsByDependent.get(node.id) ?? [],
        newestTimestamp: nodeTimestamp(node),
      }));

    return {
      visibleNodesCount: visibleNodes.length,
      primaryGoal,
      primaryGoalPremises: primaryGoal
        ? sortPremises(rawPremisesByDependent.get(primaryGoal.id) ?? [])
        : [],
      nowActiveProposals,
      activeProposalTree,
      activeProposalCount: activeProposalPool.length,
      gapItems,
      rejectedItems,
      completedItems,
      otherPremises,
      staleItems,
    };
  }, [edges, globalRedlineIds, nodes]);

  const normalizedQuery = keyword.trim().toLowerCase();

  // Apply keyword search cleanly across all sections
  const filtered = useMemo(() => {
    const matchNode = (n: Node) =>
      nodeMatchesQuery(n, normalizedQuery, translations, showOriginal);

    const filterBranch = (item: ProposalTreeItem): ProposalTreeItem | null => {
      const filteredChildren = item.children
        .map(filterBranch)
        .filter((c): c is ProposalTreeItem => c !== null);
      const selfMatches = matchNode(item.node);
      const premMatches = item.linkedPremises.some((p) => matchNode(p.node));
      if (!selfMatches && !premMatches && filteredChildren.length === 0) {
        return null;
      }
      return {
        ...item,
        children: filteredChildren,
      };
    };

    const activeProposalTree = normalizedQuery
      ? model.activeProposalTree
          .map(filterBranch)
          .filter((c): c is ProposalTreeItem => c !== null)
      : model.activeProposalTree;

    const filterFlat = (items: ProposalTreeItem[]) =>
      normalizedQuery
        ? items.filter(
            (i) =>
              matchNode(i.node) || i.linkedPremises.some((p) => matchNode(p.node)),
          )
        : items;

    const gapItems = filterFlat(model.gapItems);
    const rejectedItems = filterFlat(model.rejectedItems);
    const completedItems = filterFlat(model.completedItems);
    const otherPremises = normalizedQuery
      ? model.otherPremises.filter(matchNode)
      : model.otherPremises;
    const staleItems = filterFlat(model.staleItems);
    const filteredGlobalRedlines = normalizedQuery
      ? globalRedlines.filter(matchNode)
      : globalRedlines;

    const countTree = (list: ProposalTreeItem[]): number =>
      list.reduce((sum, item) => sum + 1 + countTree(item.children), 0);

    return {
      activeProposalTree,
      activeProposalCount: countTree(activeProposalTree),
      gapItems,
      rejectedItems,
      completedItems,
      otherPremises,
      staleItems,
      globalRedlines: filteredGlobalRedlines,
    };
  }, [globalRedlines, model, normalizedQuery, showOriginal, translations]);

  const toggleDetailExpand = (detailKey: string) => {
    setExpandedDetailKeys((prev) => {
      const next = new Set(prev);
      if (next.has(detailKey)) next.delete(detailKey);
      else next.add(detailKey);
      return next;
    });
  };

  const scrollToRef = (ref: React.RefObject<HTMLElement | null>) => {
    window.requestAnimationFrame(() => {
      window.requestAnimationFrame(() => {
        ref.current?.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    });
  };

  const jumpToNodeCard = (nodeId: string) => {
    if (keyword) {
      setKeyword("");
    }
    if (filterMode === "risks") {
      setFilterMode("focus");
    }
    setActiveOpen(true);
    setExpandedDetailKeys((prev) => {
      const next = new Set(prev);
      next.add(nodeId);
      return next;
    });
    setHighlightedNodeId(nodeId);
    if (highlightTimerRef.current !== null) {
      window.clearTimeout(highlightTimerRef.current);
    }
    highlightTimerRef.current = window.setTimeout(() => {
      setHighlightedNodeId(null);
      highlightTimerRef.current = null;
    }, 1600);

    window.requestAnimationFrame(() => {
      window.requestAnimationFrame(() => {
        const el = scrollPaneRef.current?.querySelector<HTMLElement>(
          `[data-node-card="${CSS.escape(nodeId)}"]`,
        );
        el?.scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
    });
  };

  const handleSubmitCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!workspaceId || !topicId || creating) return;
    const trimmedTitle = title.trim();
    if (!trimmedTitle) {
      setCreateError("请输入节点标题");
      return;
    }

    setCreating(true);
    setCreateError(null);
    try {
      const payload: CreateNodePayload = {
        workspace_id: workspaceId,
        topic_id: topicId,
        kind,
        title: trimmedTitle,
        detail: detail.trim(),
        is_global_redline: kind === "red_line",
        human_locked: true,
      };
      const edgeLink =
        linkKind !== "none" && linkTargetId
          ? { targetId: linkTargetId, kind: linkKind }
          : undefined;

      await onCreateNode(payload, edgeLink);
      setTitle("");
      setDetail("");
      setLinkKind("none");
      setLinkTargetId("");
      setComposerOpen(false);
    } catch (err) {
      setCreateError(formatError(err, "添加节点失败"));
    } finally {
      setCreating(false);
    }
  };

  const renderInlineActions = (node: Node, variant: "node" | "premise" = "node") => {
    const compact = variant === "premise";
    const visibilityClass =
      variant === "premise"
        ? "group-focus-within/premise:opacity-100 group-hover/premise:opacity-100"
        : "group-focus-within/node:opacity-100 group-hover/node:opacity-100";

    if (compact) {
      return (
        <div
          className={`flex shrink-0 items-center gap-0.5 opacity-0 transition-opacity duration-120 ${visibilityClass}`}
        >
          {node.status !== "accepted" && (
            <button
              type="button"
              onClick={() => void onAccept(node.id)}
              title="采纳并锁定"
              aria-label="采纳节点"
              className="flex h-5 w-5 items-center justify-center rounded text-neutral-500 transition-colors hover:bg-black/[0.07] hover:text-neutral-950 active:scale-[0.95] dark:text-neutral-400 dark:hover:bg-white/[0.09] dark:hover:text-neutral-100"
            >
              <Check className="h-3 w-3" strokeWidth={1.25} />
            </button>
          )}
          <button
            type="button"
            onClick={() => onRequestReject(node)}
            title="否决（级联标记下游需重审）"
            aria-label="否决节点"
            className="flex h-5 w-5 items-center justify-center rounded text-neutral-500 transition-colors hover:bg-rose-800/10 hover:text-rose-800 active:scale-[0.95] dark:text-neutral-400 dark:hover:bg-rose-400/15 dark:hover:text-rose-300"
          >
            <Ban className="h-3 w-3" strokeWidth={1.25} />
          </button>
          <button
            type="button"
            onClick={() => onFocusBrief(node.id)}
            title="以此节点聚焦简报"
            aria-label="聚焦简报"
            className="flex h-5 w-5 items-center justify-center rounded text-neutral-500 transition-colors hover:bg-black/[0.07] hover:text-neutral-950 active:scale-[0.95] dark:text-neutral-400 dark:hover:bg-white/[0.09] dark:hover:text-neutral-100"
          >
            <Target className="h-3 w-3" strokeWidth={1.25} />
          </button>
          <button
            type="button"
            onClick={() => void onDelete(node.id)}
            title="删除节点"
            aria-label="删除节点"
            className="flex h-5 w-5 items-center justify-center rounded text-neutral-400 transition-colors hover:bg-black/[0.07] hover:text-neutral-900 active:scale-[0.95] dark:text-neutral-500 dark:hover:bg-white/[0.09] dark:hover:text-neutral-100"
          >
            <Trash2 className="h-2.5 w-2.5" strokeWidth={1.25} />
          </button>
        </div>
      );
    }

    return (
      <div
        className={`flex shrink-0 items-center gap-0.5 opacity-0 transition-opacity duration-120 ${visibilityClass}`}
      >
        {node.status !== "accepted" && (
          <button
            type="button"
            onClick={() => void onAccept(node.id)}
            title="采纳并锁定"
            aria-label="采纳节点"
            className="inline-flex h-5 items-center gap-0.5 rounded border border-black/[0.09] bg-white/80 px-1.5 text-[10px] font-medium text-neutral-700 transition-colors hover:bg-black/[0.07] hover:text-neutral-950 active:scale-[0.96] dark:border-white/[0.11] dark:bg-white/[0.06] dark:text-neutral-200 dark:hover:bg-white/[0.12]"
          >
            <Check className="h-2.5 w-2.5" strokeWidth={1.25} />
            <span>采纳</span>
          </button>
        )}
        <button
          type="button"
          onClick={() => onRequestReject(node)}
          title="否决此节点（级联标记下游需重审）"
          aria-label="否决节点"
          className="inline-flex h-5 items-center gap-0.5 rounded border border-rose-800/20 bg-white/80 px-1.5 text-[10px] font-medium text-rose-800 transition-colors hover:bg-rose-800/10 active:scale-[0.96] dark:border-rose-400/25 dark:bg-white/[0.06] dark:text-rose-300 dark:hover:bg-rose-400/15"
        >
          <Ban className="h-2.5 w-2.5" strokeWidth={1.25} />
          <span>否决</span>
        </button>
        <button
          type="button"
          onClick={() => onFocusBrief(node.id)}
          title="以此节点聚焦编译简报"
          aria-label="聚焦简报"
          className="inline-flex h-5 items-center gap-0.5 rounded border border-black/[0.09] bg-white/80 px-1.5 text-[10px] text-neutral-600 transition-colors hover:bg-black/[0.07] hover:text-neutral-950 active:scale-[0.96] dark:border-white/[0.11] dark:bg-white/[0.06] dark:text-neutral-300 dark:hover:bg-white/[0.12]"
        >
          <Target className="h-2.5 w-2.5" strokeWidth={1.25} />
          <span>简报</span>
        </button>
        <button
          type="button"
          onClick={() => void onDelete(node.id)}
          title="删除节点"
          aria-label="删除节点"
          className="flex h-5 w-5 items-center justify-center rounded text-neutral-400 transition-colors hover:bg-black/[0.07] hover:text-neutral-900 active:scale-[0.95] dark:text-neutral-500 dark:hover:bg-white/[0.09] dark:hover:text-neutral-100"
        >
          <Trash2 className="h-2.5 w-2.5" strokeWidth={1.25} />
        </button>
      </div>
    );
  };

  const renderNestedPremiseRow = (parentKey: string, entry: NestedPremiseEntry) => {
    const { node: prem, isReference } = entry;
    const rowKey = `${parentKey}::premise::${prem.id}`;
    const display = getDisplayNodeText(prem, translations, showOriginal);
    const isExpanded = expandedDetailKeys.has(rowKey);
    const isRejected = prem.status === "rejected";
    const isStale = prem.status === "stale";
    const statusMeta = treeStatusMeta(prem);

    const railClass = isRejected
      ? "border-l-2 border-rose-800/80 dark:border-rose-400/75"
      : isStale
        ? "border-l-2 border-dashed border-amber-600/80 dark:border-amber-400/75"
        : "border-l border-transparent";

    return (
      <div
        key={rowKey}
        className={`group/premise relative flex flex-col rounded-r py-1 pr-1.5 pl-2 transition-colors hover:bg-black/[0.035] dark:hover:bg-white/[0.045] ${railClass}`}
      >
        <div className="flex items-start gap-1.5">
          <div className="mt-[4.5px] flex w-2.5 shrink-0 items-center justify-center">
            <StatusGlyph node={prem} />
          </div>

          <button
            type="button"
            onClick={() => toggleDetailExpand(rowKey)}
            className="min-w-0 flex-1 text-left outline-none"
          >
            <div className="flex flex-wrap items-center gap-1">
              <span className="shrink-0 rounded bg-black/[0.045] px-1 py-[0.5px] text-[9.5px] font-medium text-neutral-500 dark:bg-white/[0.07] dark:text-neutral-400">
                {treeKindLabel(prem.kind)}
              </span>
              {(isRejected || isStale) && (
                <span
                  className={`shrink-0 rounded border px-1 py-[0.5px] text-[9px] font-medium leading-none ${statusMeta.className}`}
                >
                  {statusMeta.label}
                </span>
              )}
              <span
                className={`min-w-0 break-words text-[11.5px] leading-[1.4] ${
                  isRejected
                    ? "text-neutral-500 line-through decoration-rose-800/60 dark:text-neutral-400 dark:decoration-rose-400/60"
                    : "text-neutral-800 dark:text-neutral-200"
                }`}
              >
                {display.title}
              </span>
              {display.isTranslated && <TranslatedMicroBadge originalTitle={prem.title} />}
              {isReference && (
                <span
                  title="此前提已被其他节点引用"
                  className="shrink-0 rounded border border-black/[0.08] px-1 py-[0.5px] text-[9px] leading-none text-neutral-400 dark:border-white/[0.10] dark:text-neutral-500"
                >
                  引用
                </span>
              )}
            </div>

            {display.verdictReason && (
              <p
                className={`mt-0.5 line-clamp-2 text-[10.5px] leading-[1.38] ${
                  isRejected
                    ? "text-rose-800 dark:text-rose-300"
                    : "text-neutral-500 dark:text-neutral-400"
                }`}
              >
                {isRejected ? `否决原因：${display.verdictReason}` : display.verdictReason}
              </p>
            )}
          </button>

          {renderInlineActions(prem, "premise")}
        </div>

        <AnimatePresence initial={false}>
          {isExpanded && (display.detail || prem.file_anchors.length > 0) && (
            <motion.div
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: "auto" }}
              exit={{ opacity: 0, height: 0 }}
              transition={{ duration: 0.14, ease: [0.23, 1, 0.32, 1] }}
              className="overflow-hidden pl-4"
            >
              {display.detail && (
                <p className="mt-1 break-words text-[11px] leading-relaxed text-neutral-600 dark:text-neutral-400">
                  {display.detail}
                </p>
              )}
              {prem.file_anchors.length > 0 && (
                <div className="mt-1 flex flex-wrap gap-1">
                  {prem.file_anchors.map((anchor) => (
                    <span
                      key={anchor}
                      className="inline-flex items-center gap-1 rounded border border-black/[0.07] px-1.5 py-[1px] font-mono text-[9.5px] text-neutral-500 dark:border-white/[0.09] dark:text-neutral-400"
                      title={anchor}
                    >
                      <FileCode2 className="h-2.5 w-2.5 opacity-60" strokeWidth={1.25} />
                      <span>{shortenPath(anchor)}</span>
                    </span>
                  ))}
                </div>
              )}
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    );
  };

  const renderNodeCard = (
    item: ProposalTreeItem,
    options?: {
      depth?: number;
      accent?: "default" | "gap" | "rejected" | "completed";
    },
  ) => {
    const { node, children, linkedPremises, otherRefs } = item;
    const depth = options?.depth ?? 0;
    const accent = options?.accent ?? "default";
    const display = getDisplayNodeText(node, translations, showOriginal);
    const statusMeta = treeStatusMeta(node);
    const isExpanded = expandedDetailKeys.has(node.id);
    const isHighlighted = highlightedNodeId === node.id;
    const isRejected = node.status === "rejected";
    const isStale = node.status === "stale";
    const isCompleted = node.status === "completed" || node.status === "superseded";

    const hasWarningPremise = linkedPremises.some(
      (p) => p.node.status === "rejected" || p.node.status === "stale",
    );
    const hasMatchingPremise =
      Boolean(normalizedQuery) &&
      linkedPremises.some((p) =>
        nodeMatchesQuery(p.node, normalizedQuery, translations, showOriginal),
      );
    const defaultPremisesOpen = hasWarningPremise;
    const premisesOpen = hasMatchingPremise
      ? true
      : premiseGroupOverrides[node.id] !== undefined
        ? premiseGroupOverrides[node.id]
        : defaultPremisesOpen;

    const rejectedPremisesCount = linkedPremises.filter(
      (p) => p.node.status === "rejected",
    ).length;
    const stalePremisesCount = linkedPremises.filter((p) => p.node.status === "stale").length;

    const leftBarClass =
      isRejected || accent === "rejected"
        ? "border-l-2 border-l-rose-800/85 dark:border-l-rose-400/80"
        : isStale || accent === "gap"
          ? "border-l-2 border-l-amber-600/85 dark:border-l-amber-400/80"
          : isCompleted
            ? "border-l-2 border-l-black/[0.12] dark:border-l-white/[0.14]"
            : node.status === "accepted"
              ? "border-l-2 border-l-emerald-600/80 dark:border-l-emerald-400/75"
              : "border-l-2 border-l-neutral-800/75 dark:border-l-neutral-200/75";

    const showInlineDetailSnippet = Boolean(display.detail) && (!isCompleted || isExpanded);

    return (
      <div key={node.id} className="flex flex-col">
        <div
          data-node-card={node.id}
          className={`group/node relative rounded-md border px-2.5 py-2 transition-colors ${leftBarClass} ${
            isHighlighted
              ? "border-neutral-900 bg-black/[0.045] dark:border-neutral-100 dark:bg-white/[0.07]"
              : isCompleted
                ? "border-black/[0.06] bg-white/45 opacity-80 hover:border-black/[0.12] hover:opacity-100 dark:border-white/[0.07] dark:bg-white/[0.015] dark:hover:border-white/[0.14]"
                : "border-black/[0.08] bg-white/75 hover:border-black/[0.15] hover:bg-white/95 dark:border-white/[0.09] dark:bg-white/[0.03] dark:hover:border-white/[0.16] dark:hover:bg-white/[0.05]"
          }`}
        >
          {/* Meta row: Semantic Chinese kind badge + status tag + hover inline actions */}
          <div className="flex items-center justify-between gap-2">
            <div className="flex min-w-0 flex-wrap items-center gap-1.5">
              <StatusGlyph node={node} />
              <span className="shrink-0 rounded bg-black/[0.05] px-1.5 py-[1px] text-[10px] font-medium leading-none text-neutral-600 dark:bg-white/[0.08] dark:text-neutral-300">
                {treeKindLabel(node.kind)}
              </span>
              <span
                className={`shrink-0 rounded border px-1.5 py-[1px] text-[9.5px] font-medium leading-none ${statusMeta.className}`}
              >
                {statusMeta.label}
              </span>
              {display.isTranslated && <TranslatedMicroBadge originalTitle={node.title} />}
              {node.human_locked && (
                <span
                  className="inline-flex items-center text-neutral-400 dark:text-neutral-500"
                  title="人类权威锁：后台自动提炼不会覆盖此节点"
                >
                  <Lock className="h-[10px] w-[10px]" strokeWidth={1.25} />
                </span>
              )}
              {node.source_tool && node.source_tool !== "human" && (
                <span className="font-mono text-[9px] text-neutral-400 dark:text-neutral-500">
                  {toolBadge(node.source_tool)}
                </span>
              )}
            </div>

            {renderInlineActions(node, "node")}
          </div>

          {/* Clickable body: Title + 2-line readable detail + rejection callout */}
          <button
            type="button"
            onClick={() => toggleDetailExpand(node.id)}
            className="mt-1.5 block w-full text-left outline-none"
          >
            <p
              className={`break-words text-[12.5px] leading-[1.42] tracking-[-0.005em] ${
                isRejected
                  ? "font-normal text-neutral-500 line-through decoration-rose-800/60 dark:text-neutral-400 dark:decoration-rose-400/60"
                  : isCompleted
                    ? "font-medium text-neutral-600 dark:text-neutral-300"
                    : "font-medium text-[#111113] dark:text-[#F5F5F7]"
              }`}
            >
              {display.title}
            </p>

            {/* Prominent rejection reason callout so avoid-traps are readable in 0.5s */}
            {isRejected && display.verdictReason && (
              <div className="mt-1.5 rounded border border-rose-800/15 bg-rose-800/[0.05] px-2 py-1 text-[11px] leading-[1.4] text-rose-900 dark:border-rose-400/20 dark:bg-rose-400/[0.09] dark:text-rose-200">
                <span className="font-medium">否决原因：</span>
                <span className={isExpanded ? "break-words" : "line-clamp-2"}>
                  {display.verdictReason}
                </span>
              </div>
            )}

            {/* Non-rejection verdict note */}
            {!isRejected && display.verdictReason && (
              <p className="mt-1 truncate text-[10.5px] text-neutral-500 dark:text-neutral-400">
                {display.verdictReason}
              </p>
            )}

            {/* 2-line readable detail snippet (expands fully on click) */}
            {showInlineDetailSnippet && (
              <p
                className={`mt-1 break-words text-[11.5px] leading-[1.45] text-neutral-600 dark:text-neutral-400 ${
                  isExpanded ? "" : "line-clamp-2"
                }`}
              >
                {display.detail}
              </p>
            )}
          </button>

          {/* Non-premise based_on reference pills */}
          {otherRefs.length > 0 && (
            <div className="mt-1.5 flex flex-wrap items-center gap-1">
              {otherRefs.map((refNode) => {
                const refDisplay = getDisplayNodeText(refNode, translations, showOriginal);
                const refRejected = refNode.status === "rejected";
                return (
                  <span
                    key={`${node.id}::ref::${refNode.id}`}
                    className={`inline-flex max-w-full items-center gap-1 rounded border px-1.5 py-[1px] text-[10px] ${
                      refRejected
                        ? "border-rose-800/30 text-rose-800 line-through dark:border-rose-400/30 dark:text-rose-300"
                        : "border-black/[0.08] text-neutral-500 dark:border-white/[0.10] dark:text-neutral-400"
                    }`}
                  >
                    <span className="opacity-65">依赖</span>
                    <span className="max-w-[200px] truncate">{refDisplay.title}</span>
                  </span>
                );
              })}
            </div>
          )}

          {/* File anchors (visible when expanded) */}
          <AnimatePresence initial={false}>
            {isExpanded && node.file_anchors.length > 0 && (
              <motion.div
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                transition={{ duration: 0.14, ease: [0.23, 1, 0.32, 1] }}
                className="overflow-hidden"
              >
                <div className="mt-1.5 flex flex-wrap gap-1 border-t border-black/[0.06] pt-1.5 dark:border-white/[0.07]">
                  {node.file_anchors.map((anchor) => (
                    <span
                      key={anchor}
                      className="inline-flex items-center gap-1 rounded border border-black/[0.08] px-1.5 py-[1px] font-mono text-[9.5px] text-neutral-500 dark:border-white/[0.10] dark:text-neutral-400"
                      title={anchor}
                    >
                      <FileCode2 className="h-2.5 w-2.5 opacity-60" strokeWidth={1.25} />
                      <span>{shortenPath(anchor)}</span>
                    </span>
                  ))}
                </div>
              </motion.div>
            )}
          </AnimatePresence>

          {/* Inline collapsible `依据 · N` premises drawer */}
          {linkedPremises.length > 0 && (
            <div className="mt-1.5 border-t border-black/[0.06] pt-1 dark:border-white/[0.07]">
              <button
                type="button"
                onClick={() =>
                  setPremiseGroupOverrides((prev) => ({
                    ...prev,
                    [node.id]: !premisesOpen,
                  }))
                }
                className="inline-flex items-center gap-1 rounded px-1 py-0.5 text-[10.5px] font-medium tabular-nums text-neutral-500 transition-colors hover:bg-black/[0.04] hover:text-neutral-900 dark:text-neutral-400 dark:hover:bg-white/[0.06] dark:hover:text-neutral-100"
              >
                {premisesOpen ? (
                  <ChevronDown className="h-3 w-3 opacity-65" strokeWidth={1.25} />
                ) : (
                  <ChevronRight className="h-3 w-3 opacity-65" strokeWidth={1.25} />
                )}
                <span>依据 · {linkedPremises.length}</span>
                {!premisesOpen && rejectedPremisesCount > 0 && (
                  <span className="text-rose-800 dark:text-rose-300">
                    ({rejectedPremisesCount} 已否决)
                  </span>
                )}
                {!premisesOpen && stalePremisesCount > 0 && (
                  <span className="text-amber-700 dark:text-amber-300">
                    ({stalePremisesCount} 需重审)
                  </span>
                )}
              </button>

              <AnimatePresence initial={false}>
                {premisesOpen && (
                  <motion.div
                    initial={{ opacity: 0, height: 0 }}
                    animate={{ opacity: 1, height: "auto" }}
                    exit={{ opacity: 0, height: 0 }}
                    transition={{ duration: 0.14, ease: [0.23, 1, 0.32, 1] }}
                    className="mt-1 ml-1 overflow-hidden border-l border-black/[0.09] pl-1 dark:border-white/[0.11]"
                  >
                    {linkedPremises.map((entry) => renderNestedPremiseRow(node.id, entry))}
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          )}
        </div>

        {/* Nested active sub-proposals (indented with clean hairline guide) */}
        {children.length > 0 && (
          <div
            className="mt-1.5 flex flex-col gap-1.5 border-l border-black/[0.09] pl-2.5 dark:border-white/[0.11]"
            style={{ marginLeft: depth === 0 ? 10 : 8 }}
          >
            {children.map((child) =>
              renderNodeCard(child, { depth: depth + 1, accent }),
            )}
          </div>
        )}
      </div>
    );
  };

  const renderGlobalRedlinesSection = () => {
    const items = filtered.globalRedlines;
    if (Boolean(normalizedQuery) && items.length === 0) {
      return null;
    }
    const isOpen = Boolean(normalizedQuery) || (redlinesOpenOverride ?? true);

    return (
      <section
        ref={redlinesSectionRef}
        className="mx-2.5 mt-2.5 rounded-lg border border-black/[0.08] bg-white/55 dark:border-white/[0.09] dark:bg-white/[0.02]"
      >
        <button
          type="button"
          onClick={() => setRedlinesOpenOverride(!isOpen)}
          className="flex h-8 w-full items-center justify-between px-2.5 text-left transition-colors hover:bg-black/[0.03] dark:hover:bg-white/[0.04]"
        >
          <span className="flex items-center gap-1.5 text-[11px] font-medium tracking-tight text-neutral-700 dark:text-neutral-200">
            {isOpen ? (
              <ChevronDown className="h-3 w-3 opacity-60" strokeWidth={1.25} />
            ) : (
              <ChevronRight className="h-3 w-3 opacity-60" strokeWidth={1.25} />
            )}
            <ShieldAlert
              className="h-3 w-3 text-rose-800/85 dark:text-rose-400/85"
              strokeWidth={1.25}
            />
            <span>项目全局红线池</span>
          </span>
          <span className="font-mono text-[10px] tabular-nums text-neutral-500 dark:text-neutral-400">
            {items.length}
          </span>
        </button>

        <AnimatePresence initial={false}>
          {isOpen && (
            <motion.div
              initial={{ height: 0, opacity: 0 }}
              animate={{ height: "auto", opacity: 1 }}
              exit={{ height: 0, opacity: 0 }}
              transition={{ duration: 0.15, ease: [0.23, 1, 0.32, 1] }}
              className="overflow-hidden border-t border-black/[0.06] dark:border-white/[0.07]"
            >
              {items.length === 0 ? (
                <p className="px-3 py-2 text-[11px] text-neutral-400 dark:text-neutral-500">
                  {normalizedQuery
                    ? "无匹配的全局红线"
                    : "暂无全局红线。局部否决时可勾选升格，跨议题自动生效。"}
                </p>
              ) : (
                <div className="flex flex-col divide-y divide-black/[0.05] dark:divide-white/[0.06]">
                  {items.map((rl) => {
                    const rlDisplay = getDisplayNodeText(rl, translations, showOriginal);
                    return (
                      <div
                        key={rl.id}
                        className="group/redline flex items-start justify-between gap-2 border-l-2 border-rose-800/80 py-1.5 pr-2 pl-2.5 transition-colors hover:bg-black/[0.03] dark:border-rose-400/75 dark:hover:bg-white/[0.04]"
                      >
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center gap-1.5">
                            <span className="min-w-0 break-words text-[12px] font-medium leading-snug text-[#111113] dark:text-[#F5F5F7]">
                              {rlDisplay.title}
                            </span>
                            {rlDisplay.isTranslated && (
                              <TranslatedMicroBadge originalTitle={rl.title} />
                            )}
                            {rl.human_locked && (
                              <Lock
                                className="h-[10px] w-[10px] shrink-0 text-neutral-400 dark:text-neutral-500"
                                strokeWidth={1.25}
                              />
                            )}
                          </div>
                          {rlDisplay.verdictReason && (
                            <p className="mt-0.5 line-clamp-2 text-[10.5px] leading-snug text-neutral-500 dark:text-neutral-400">
                              {rlDisplay.verdictReason}
                            </p>
                          )}
                        </div>
                        <button
                          type="button"
                          onClick={() => void onDelete(rl.id)}
                          title="移除红线"
                          aria-label="移除红线"
                          className="flex h-5 w-5 shrink-0 items-center justify-center rounded text-neutral-400 opacity-0 transition-opacity hover:bg-black/[0.06] hover:text-neutral-900 group-focus-within/redline:opacity-100 group-hover/redline:opacity-100 dark:hover:bg-white/[0.08] dark:hover:text-neutral-100"
                        >
                          <Trash2 className="h-3 w-3" strokeWidth={1.25} />
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}
            </motion.div>
          )}
        </AnimatePresence>
      </section>
    );
  };

  const primaryGoalDisplay = model.primaryGoal
    ? getDisplayNodeText(model.primaryGoal, translations, showOriginal)
    : null;
  const primaryGoalExpanded = model.primaryGoal
    ? expandedDetailKeys.has(model.primaryGoal.id)
    : false;

  const hasPrimaryFocusSections =
    filtered.activeProposalTree.length > 0 ||
    filtered.gapItems.length > 0 ||
    filtered.rejectedItems.length > 0;
  const defaultCompletedOpen =
    filterMode === "all" || (!hasPrimaryFocusSections && filtered.completedItems.length > 0);
  const defaultOtherPremisesOpen =
    filterMode === "all" ||
    (!hasPrimaryFocusSections &&
      filtered.completedItems.length === 0 &&
      filtered.otherPremises.length > 0);

  const isActiveSectionOpen = Boolean(normalizedQuery) || activeOpen;
  const isGapsSectionOpen = Boolean(normalizedQuery) || gapsOpen;
  const isRejectedSectionOpen = Boolean(normalizedQuery) || rejectedOpen;
  const isCompletedSectionOpen =
    Boolean(normalizedQuery) || (completedOpenOverride ?? defaultCompletedOpen);
  const isOtherPremisesSectionOpen =
    Boolean(normalizedQuery) || (otherPremisesOpenOverride ?? defaultOtherPremisesOpen);

  const goalMatchesQuery = useMemo(
    () =>
      Boolean(
        normalizedQuery &&
          model.primaryGoal &&
          nodeMatchesQuery(model.primaryGoal, normalizedQuery, translations, showOriginal),
      ),
    [model.primaryGoal, normalizedQuery, showOriginal, translations],
  );

  const hasAnyFilteredContent =
    filterMode === "risks"
      ? filtered.globalRedlines.length > 0 ||
        filtered.rejectedItems.length > 0 ||
        filtered.staleItems.length > 0
      : goalMatchesQuery ||
        filtered.activeProposalTree.length > 0 ||
        filtered.gapItems.length > 0 ||
        filtered.rejectedItems.length > 0 ||
        filtered.completedItems.length > 0 ||
        filtered.otherPremises.length > 0 ||
        filtered.globalRedlines.length > 0;

  return (
    <div className="flex h-full min-h-0 flex-col">
      {/* Main Vertical Scroll Pane */}
      <div
        ref={scrollPaneRef}
        className="graft-scroll min-h-0 flex-1 overflow-y-auto overscroll-contain pb-3"
      >
        {nodes.length === 0 ? (
          <>
            {globalRedlines.length > 0 && renderGlobalRedlinesSection()}
            <div className="flex min-h-[260px] items-center justify-center px-4 py-8">
              <div className="flex w-full max-w-[316px] flex-col rounded-lg border border-black/[0.08] p-4 dark:border-white/[0.10]">
                <div className="flex items-center gap-2 text-[12.5px] font-medium tracking-tight text-[#111113] dark:text-[#F5F5F7]">
                  <GitBranchPlus className="h-3.5 w-3.5 shrink-0 opacity-75" strokeWidth={1.25} />
                  <span>
                    {!workspaceId
                      ? "尚未绑定项目工作区"
                      : !topicId
                        ? "当前工作区暂无活跃议题"
                        : justClearedAutoNodes
                          ? "已清空本议题自动节点"
                          : "当前议题暂无推理节点"}
                  </span>
                </div>

                {!workspaceId ? (
                  <>
                    <p className="mt-1.5 text-[11px] leading-relaxed text-neutral-500 dark:text-neutral-400">
                      请先在左上角绑定一个项目目录，随后即可监听本地编码会话或一键提炼推理图谱。
                    </p>
                    <div className="mt-3.5 flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => onOpenSettings("integrations")}
                        className="flex h-7 flex-1 items-center justify-center gap-1 rounded-md border border-black/[0.10] px-2.5 text-[11px] font-medium text-neutral-700 transition-colors hover:bg-black/[0.04] hover:text-neutral-950 dark:border-white/[0.12] dark:text-neutral-300 dark:hover:bg-white/[0.05] dark:hover:text-neutral-100"
                      >
                        <SlidersHorizontal className="h-3 w-3" strokeWidth={1.25} />
                        <span>前往接入设置</span>
                      </button>
                    </div>
                  </>
                ) : activeSession ? (
                  <>
                    <div className="mt-2 flex min-w-0 items-center gap-1.5 font-mono text-[10px] tabular-nums text-neutral-500 dark:text-neutral-400">
                      <span className="shrink-0 whitespace-nowrap rounded border border-black/[0.09] px-1 py-[0.5px] font-medium text-neutral-600 dark:border-white/[0.11] dark:text-neutral-300">
                        {toolBadge(activeSession.tool)}
                      </span>
                      <span className="shrink-0 whitespace-nowrap">
                        {formatCompactTokens(activeSession.input_tokens)} tok
                      </span>
                      <span className="shrink-0">·</span>
                      <span className="min-w-0 flex-1 truncate" title={activeSession.log_path}>
                        {shortenPath(activeSession.log_path)}
                      </span>
                    </div>
                    <p className="mt-1.5 text-[11px] leading-relaxed text-neutral-500 dark:text-neutral-400">
                      {justClearedAutoNodes
                        ? "立即重新提炼当前活跃会话，生成整洁的单根推理图谱，或手动添加主目标。"
                        : topicId
                          ? "一键从当前活跃会话历史中增量提炼目标、前提与否决记录，或直接手动录入节点。"
                          : "可直接一键提炼当前活跃会话（自动新建活跃议题），或在顶部议题菜单中手动新建议题。"}
                    </p>

                    <div className="mt-3.5 flex flex-col gap-1.5">
                      <button
                        type="button"
                        disabled={backfilling}
                        onClick={() => void onBackfillSession()}
                        className="flex h-8 w-full items-center justify-center gap-1.5 rounded-md bg-neutral-900 px-3 text-[11.5px] font-medium text-white transition-all hover:bg-neutral-800 active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-50 dark:bg-neutral-100 dark:text-neutral-950 dark:hover:bg-neutral-200"
                      >
                        {backfilling ? (
                          <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" strokeWidth={1.25} />
                        ) : justClearedAutoNodes ? (
                          <RotateCcw className="h-3.5 w-3.5 shrink-0" strokeWidth={1.25} />
                        ) : (
                          <GitBranchPlus className="h-3.5 w-3.5 shrink-0" strokeWidth={1.25} />
                        )}
                        <span className="truncate">
                          {backfilling
                            ? (backfillBusyLabel ?? "正在提炼当前会话…")
                            : justClearedAutoNodes
                              ? "重新提炼当前会话"
                              : "提炼当前活跃会话"}
                        </span>
                      </button>

                      {topicId && (
                        <button
                          type="button"
                          onClick={() => setComposerOpen(true)}
                          className="flex h-7 w-full items-center justify-center gap-1 rounded-md border border-black/[0.10] px-2.5 text-[11px] font-medium text-neutral-700 transition-colors hover:bg-black/[0.04] hover:text-neutral-950 dark:border-white/[0.12] dark:text-neutral-300 dark:hover:bg-white/[0.05] dark:hover:text-neutral-100"
                        >
                          <Plus className="h-3 w-3" strokeWidth={1.25} />
                          <span>手动添加节点</span>
                        </button>
                      )}
                    </div>

                    {!distillerConfigured && (
                      <div className="mt-3 flex items-center justify-between gap-2 border-t border-black/[0.07] pt-2.5 dark:border-white/[0.08]">
                        <span className="flex min-w-0 items-center gap-1.5 font-mono text-[10px] text-neutral-500 dark:text-neutral-400">
                          <span className="h-[5px] w-[5px] shrink-0 rounded-full bg-amber-600 dark:bg-amber-400" />
                          <span className="truncate">{distillerStatusLabel}</span>
                        </span>
                        <button
                          type="button"
                          onClick={() => onOpenSettings("distiller")}
                          className="inline-flex shrink-0 items-center gap-1 text-[10.5px] font-medium text-neutral-700 underline decoration-black/25 underline-offset-2 transition-colors hover:text-neutral-950 dark:text-neutral-300 dark:decoration-white/25 dark:hover:text-white"
                        >
                          <SlidersHorizontal className="h-2.5 w-2.5" strokeWidth={1.25} />
                          <span>配置 CLI 提炼</span>
                        </button>
                      </div>
                    )}
                  </>
                ) : (
                  <>
                    <p className="mt-1.5 text-[11px] leading-relaxed text-neutral-500 dark:text-neutral-400">
                      {topicId
                        ? "在 Antigravity、Codex 或 Claude Code 中发送对话后，Graft 将自动监听并提炼推理节点；也可先手动录入或完成本地工具接入。"
                        : "请在顶部议题菜单中新建一个活跃议题，或在 Antigravity、Codex、Claude Code 中发送对话以自动建图。"}
                    </p>

                    <div className="mt-3.5 flex items-center gap-1.5">
                      {topicId && (
                        <button
                          type="button"
                          onClick={() => setComposerOpen(true)}
                          className="flex h-7 flex-1 items-center justify-center gap-1 rounded-md bg-neutral-900 px-2.5 text-[11px] font-medium text-white transition-all hover:bg-neutral-800 active:scale-[0.98] dark:bg-neutral-100 dark:text-neutral-950 dark:hover:bg-neutral-200"
                        >
                          <Plus className="h-3 w-3" strokeWidth={1.25} />
                          <span>手动添加节点</span>
                        </button>
                      )}

                      <button
                        type="button"
                        onClick={() => onOpenSettings("integrations")}
                        className={`flex h-7 items-center justify-center gap-1 rounded-md border border-black/[0.10] px-2.5 text-[11px] font-medium text-neutral-700 transition-colors hover:bg-black/[0.04] hover:text-neutral-950 dark:border-white/[0.12] dark:text-neutral-300 dark:hover:bg-white/[0.05] dark:hover:text-neutral-100 ${
                          topicId ? "" : "flex-1"
                        }`}
                      >
                        <SlidersHorizontal className="h-3 w-3" strokeWidth={1.25} />
                        <span>前往接入设置</span>
                      </button>
                    </div>
                  </>
                )}
              </div>
            </div>
          </>
        ) : (
          <>
            {/* ============================================================== */}
            {/* TOP "此刻聚焦 / NOW FOCUS" COCKPIT CARD                         */}
            {/* ============================================================== */}
            <section
              aria-label="此刻聚焦"
              className="group/node mx-2.5 mt-2.5 rounded-lg border border-black/[0.10] bg-white/80 p-2.5 dark:border-white/[0.11] dark:bg-white/[0.035]"
            >
              {/* Current Goal Header */}
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5">
                  <span className="rounded bg-neutral-900 px-1.5 py-[1px] text-[9.5px] font-medium leading-none text-white dark:bg-neutral-100 dark:text-neutral-950">
                    当前目标
                  </span>
                  {model.primaryGoal &&
                    (model.primaryGoal.status === "completed" ||
                      model.primaryGoal.status === "stale" ||
                      model.primaryGoal.status === "proposed") && (
                      <span
                        className={`shrink-0 rounded border px-1.5 py-[1px] text-[9.5px] font-medium leading-none ${treeStatusMeta(model.primaryGoal).className}`}
                      >
                        {treeStatusMeta(model.primaryGoal).label}
                      </span>
                    )}
                  {model.primaryGoal?.human_locked && (
                    <span
                      title="核心目标已加人类权威锁"
                      className="inline-flex items-center text-neutral-400 dark:text-neutral-500"
                    >
                      <Lock className="h-[10px] w-[10px]" strokeWidth={1.25} />
                    </span>
                  )}
                  {primaryGoalDisplay?.isTranslated && model.primaryGoal && (
                    <TranslatedMicroBadge originalTitle={model.primaryGoal.title} />
                  )}
                </div>

                {model.primaryGoal && renderInlineActions(model.primaryGoal, "node")}
              </div>

              {/* Goal Title (13.5px crisp semibold Chinese) */}
              <button
                type="button"
                onClick={() => {
                  if (model.primaryGoal) toggleDetailExpand(model.primaryGoal.id);
                }}
                className="mt-1.5 block w-full text-left outline-none"
              >
                <h2 className="break-words text-[13.5px] font-semibold leading-[1.4] tracking-[-0.01em] text-[#111113] dark:text-[#F5F5F7]">
                  {primaryGoalDisplay?.title ?? (topicTitle?.trim() || "当前议题")}
                </h2>
                {primaryGoalDisplay?.detail && (
                  <p
                    className={`mt-1 break-words text-[11.5px] leading-[1.45] text-neutral-600 dark:text-neutral-400 ${
                      primaryGoalExpanded ? "" : "line-clamp-2"
                    }`}
                  >
                    {primaryGoalDisplay.detail}
                  </p>
                )}
              </button>

              {primaryGoalExpanded && model.primaryGoal && model.primaryGoal.file_anchors.length > 0 && (
                <div className="mt-1.5 flex flex-wrap gap-1">
                  {model.primaryGoal.file_anchors.map((anchor) => (
                    <span
                      key={anchor}
                      className="inline-flex items-center gap-1 rounded border border-black/[0.08] px-1.5 py-[1px] font-mono text-[9.5px] text-neutral-500 dark:border-white/[0.10] dark:text-neutral-400"
                      title={anchor}
                    >
                      <FileCode2 className="h-2.5 w-2.5 opacity-60" strokeWidth={1.25} />
                      <span>{shortenPath(anchor)}</span>
                    </span>
                  ))}
                </div>
              )}

              {/* Display-Only Live Collaboration Readout (never mixed into Reasoning Graph nodes!) */}
              {liveCollab && (
                <div
                  title={
                    liveCollab.subagents.length > 0
                      ? liveCollab.subagents
                          .map(
                            (s) =>
                              `${s.name} (${s.status === "working" ? "执行中" : "等待中"})${s.current_focus ? `: ${s.current_focus}` : ""}`,
                          )
                          .join("\n")
                      : `当前共有 ${liveCollab.sessionCount} 个活跃会话协作推进此议题`
                  }
                  className="mt-2 flex items-center gap-1.5 rounded border border-black/[0.07] bg-black/[0.025] px-2 py-1 text-[10.5px] text-neutral-600 dark:border-white/[0.08] dark:bg-white/[0.03] dark:text-neutral-300"
                >
                  <span
                    className={`h-[5.5px] w-[5.5px] shrink-0 rounded-full ${
                      liveCollab.hasRunning
                        ? "graft-live-dot bg-emerald-500 dark:bg-emerald-400"
                        : "bg-neutral-400 dark:bg-neutral-500"
                    }`}
                  />
                  <span className="truncate tabular-nums">
                    <span>{liveCollab.hasRunning ? "协作中" : "近期协作"}: </span>
                    <span className="font-mono font-medium text-neutral-800 dark:text-neutral-100">
                      {liveCollab.toolsLabel}
                    </span>
                    {liveCollab.subagents.length > 0 && (
                      <span className="text-emerald-700 dark:text-emerald-300">
                        {" "}
                        · {liveCollab.subagents.length} 子Agent 执行中
                      </span>
                    )}
                  </span>
                </div>
              )}

              {/* Right Now: Newest 1-2 Active Proposals */}
              {model.nowActiveProposals.length > 0 && (
                <div className="mt-2 border-t border-black/[0.07] pt-2 dark:border-white/[0.08]">
                  <div className="mb-1 flex items-center justify-between">
                    <span className="text-[10px] font-medium text-neutral-500 dark:text-neutral-400">
                      此刻正在推进
                    </span>
                    <span className="font-mono text-[9.5px] tabular-nums text-neutral-400 dark:text-neutral-500">
                      最新优先
                    </span>
                  </div>
                  <div className="flex flex-col gap-1">
                    {model.nowActiveProposals.map((prop) => {
                      const propDisplay = getDisplayNodeText(prop, translations, showOriginal);
                      const meta = treeStatusMeta(prop);
                      return (
                        <button
                          key={`now::${prop.id}`}
                          type="button"
                          onClick={() => jumpToNodeCard(prop.id)}
                          className="flex w-full items-center gap-1.5 rounded-md border border-black/[0.07] bg-black/[0.02] px-2 py-1 text-left transition-colors hover:border-black/[0.14] hover:bg-black/[0.045] dark:border-white/[0.08] dark:bg-white/[0.025] dark:hover:border-white/[0.16] dark:hover:bg-white/[0.05]"
                        >
                          <span
                            className={`shrink-0 rounded border px-1.5 py-[1px] text-[9.5px] font-medium leading-none ${meta.className}`}
                          >
                            {meta.label}
                          </span>
                          <span className="min-w-0 flex-1 truncate text-[11.5px] font-medium text-[#111113] dark:text-[#F5F5F7]">
                            {propDisplay.title}
                          </span>
                          {propDisplay.isTranslated && (
                            <TranslatedMicroBadge originalTitle={prop.title} />
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* 3 Clickable Jump / Filter Pills */}
              <div className="mt-2 flex flex-wrap items-center gap-1.5 border-t border-black/[0.07] pt-2 dark:border-white/[0.08]">
                <button
                  type="button"
                  onClick={() => {
                    if (keyword) setKeyword("");
                    if (filterMode === "risks") setFilterMode("focus");
                    setGapsOpen(true);
                    scrollToRef(gapsSectionRef);
                  }}
                  className={`inline-flex h-6 items-center gap-1 rounded-md border px-2 text-[10.5px] font-medium tabular-nums transition-colors ${
                    model.gapItems.length > 0
                      ? "border-amber-600/30 bg-amber-600/[0.07] text-amber-800 hover:bg-amber-600/[0.13] dark:border-amber-400/30 dark:bg-amber-400/[0.10] dark:text-amber-300 dark:hover:bg-amber-400/[0.16]"
                      : "border-black/[0.08] text-neutral-500 hover:bg-black/[0.04] dark:border-white/[0.10] dark:text-neutral-400 dark:hover:bg-white/[0.05]"
                  }`}
                >
                  <AlertTriangle className="h-3 w-3 shrink-0" strokeWidth={1.25} />
                  <span>待决卡点 {model.gapItems.length}</span>
                </button>

                <button
                  type="button"
                  onClick={() => {
                    if (keyword) setKeyword("");
                    setRejectedOpen(true);
                    scrollToRef(rejectedSectionRef);
                  }}
                  className={`inline-flex h-6 items-center gap-1 rounded-md border px-2 text-[10.5px] font-medium tabular-nums transition-colors ${
                    model.rejectedItems.length > 0
                      ? "border-rose-800/25 bg-rose-800/[0.07] text-rose-800 hover:bg-rose-800/[0.12] dark:border-rose-400/30 dark:bg-rose-400/[0.10] dark:text-rose-300 dark:hover:bg-rose-400/[0.16]"
                      : "border-black/[0.08] text-neutral-500 hover:bg-black/[0.04] dark:border-white/[0.10] dark:text-neutral-400 dark:hover:bg-white/[0.05]"
                  }`}
                >
                  <Ban className="h-3 w-3 shrink-0" strokeWidth={1.25} />
                  <span>已否决避坑 {model.rejectedItems.length}</span>
                </button>

                <button
                  type="button"
                  onClick={() => {
                    if (keyword) setKeyword("");
                    setRedlinesOpenOverride(true);
                    scrollToRef(redlinesSectionRef);
                  }}
                  className={`inline-flex h-6 items-center gap-1 rounded-md border px-2 text-[10.5px] font-medium tabular-nums transition-colors ${
                    globalRedlines.length > 0
                      ? "border-rose-800/25 bg-rose-800/[0.05] text-rose-800 hover:bg-rose-800/[0.11] dark:border-rose-400/25 dark:bg-rose-400/[0.08] dark:text-rose-300 dark:hover:bg-rose-400/[0.14]"
                      : "border-black/[0.08] text-neutral-500 hover:bg-black/[0.04] dark:border-white/[0.10] dark:text-neutral-400 dark:hover:bg-white/[0.05]"
                  }`}
                >
                  <ShieldAlert className="h-3 w-3 shrink-0" strokeWidth={1.25} />
                  <span>全局红线 {globalRedlines.length}</span>
                </button>
              </div>
            </section>

            {/* ============================================================== */}
            {/* VIEW FILTER BAR (Segmented Mode + Compact Keyword Search)       */}
            {/* ============================================================== */}
            <div className="mx-2.5 mt-2 flex items-center justify-between gap-1.5">
              <div
                role="tablist"
                aria-label="推理节点视图筛选"
                className="flex shrink-0 items-center rounded-md border border-black/[0.09] bg-black/[0.02] p-[2px] dark:border-white/[0.11] dark:bg-white/[0.025]"
              >
                {(
                  [
                    { id: "focus", label: "当前聚焦" },
                    { id: "all", label: "全部节点" },
                    { id: "risks", label: "否决与红线" },
                  ] as const
                ).map((tab) => {
                  const active = filterMode === tab.id;
                  return (
                    <button
                      key={tab.id}
                      type="button"
                      role="tab"
                      aria-selected={active}
                      onClick={() => setFilterMode(tab.id)}
                      className={`rounded-[4px] px-2 py-[3px] text-[10.5px] leading-none transition-colors ${
                        active
                          ? "bg-white font-medium text-[#111113] shadow-[0_1px_2px_rgba(0,0,0,0.08)] dark:bg-white/[0.13] dark:text-[#F5F5F7]"
                          : "text-neutral-500 hover:text-neutral-900 dark:text-neutral-400 dark:hover:text-neutral-100"
                      }`}
                    >
                      {tab.label}
                    </button>
                  );
                })}
              </div>

              <div className="relative flex min-w-0 flex-1 items-center">
                <Search
                  className="pointer-events-none absolute left-2 h-3 w-3 text-neutral-400 dark:text-neutral-500"
                  strokeWidth={1.25}
                />
                <input
                  type="text"
                  value={keyword}
                  onChange={(e) => setKeyword(e.target.value)}
                  placeholder="筛选关键词…"
                  aria-label="关键词筛选节点"
                  className="h-6 w-full min-w-0 rounded-md border border-black/[0.09] bg-white/75 pr-6 pl-6 text-[10.5px] text-[#111113] placeholder:text-neutral-400 outline-none transition-colors focus:border-neutral-900 dark:border-white/[0.11] dark:bg-black/25 dark:text-[#F5F5F7] dark:placeholder:text-neutral-500 dark:focus:border-neutral-200"
                />
                {keyword && (
                  <button
                    type="button"
                    onClick={() => setKeyword("")}
                    aria-label="清除关键词筛选"
                    className="absolute right-1.5 flex h-4 w-4 items-center justify-center rounded text-neutral-400 hover:text-neutral-800 dark:hover:text-neutral-200"
                  >
                    <X className="h-2.5 w-2.5" strokeWidth={1.25} />
                  </button>
                )}
              </div>
            </div>

            {/* ============================================================== */}
            {/* HUMAN-FIRST GROUPED SECTIONS UNDER SINGLE GOAL ROOT            */}
            {/* ============================================================== */}
            {!hasAnyFilteredContent ? (
              <div className="mx-2.5 mt-4 rounded-lg border border-dashed border-black/[0.10] px-4 py-6 text-center dark:border-white/[0.12]">
                <p className="text-[11.5px] font-medium text-neutral-600 dark:text-neutral-300">
                  {normalizedQuery
                    ? `未找到包含「${keyword.trim()}」的推理节点`
                    : filterMode === "risks"
                      ? "当前议题暂无已否决路径、需重审项或全局红线"
                      : model.primaryGoal
                        ? "已确立当前目标，暂无推进中的子方案或卡点"
                        : "当前议题的约束均已归入全局红线池"}
                </p>
                {normalizedQuery && (
                  <button
                    type="button"
                    onClick={() => setKeyword("")}
                    className="mt-2 rounded border border-black/[0.12] px-2.5 py-1 text-[10.5px] font-medium text-neutral-700 hover:bg-black/[0.04] dark:border-white/[0.14] dark:text-neutral-200 dark:hover:bg-white/[0.06]"
                  >
                    清除筛选条件
                  </button>
                )}
              </div>
            ) : filterMode === "risks" ? (
              <>
                {/* Risks View: Global Red-Lines -> Rejected & Local Red-Lines -> Stale Dependents */}
                {renderGlobalRedlinesSection()}

                {filtered.rejectedItems.length > 0 && (
                  <section ref={rejectedSectionRef} className="mx-2.5 mt-2.5">
                    <div className="mb-1.5 flex items-center justify-between px-0.5">
                      <span className="flex items-center gap-1.5 text-[11px] font-medium text-rose-800 dark:text-rose-300">
                        <Ban className="h-3 w-3" strokeWidth={1.25} />
                        <span>已否决与避坑</span>
                      </span>
                      <span className="font-mono text-[10px] tabular-nums text-neutral-400">
                        {filtered.rejectedItems.length}
                      </span>
                    </div>
                    <div className="flex flex-col gap-1.5">
                      {filtered.rejectedItems.map((item) =>
                        renderNodeCard(item, { accent: "rejected" }),
                      )}
                    </div>
                  </section>
                )}

                {filtered.staleItems.length > 0 && (
                  <section className="mx-2.5 mt-2.5">
                    <div className="mb-1.5 flex items-center justify-between px-0.5">
                      <span className="flex items-center gap-1.5 text-[11px] font-medium text-amber-800 dark:text-amber-300">
                        <AlertTriangle className="h-3 w-3" strokeWidth={1.25} />
                        <span>受上游否决影响 · 需重审</span>
                      </span>
                      <span className="font-mono text-[10px] tabular-nums text-neutral-400">
                        {filtered.staleItems.length}
                      </span>
                    </div>
                    <div className="flex flex-col gap-1.5">
                      {filtered.staleItems.map((item) =>
                        renderNodeCard(item, { accent: "gap" }),
                      )}
                    </div>
                  </section>
                )}
              </>
            ) : (
              <>
                {/* 1. 正在推进 / 待拍板 (Expanded by default, newest first) */}
                {filtered.activeProposalTree.length > 0 && (
                  <section className="mx-2.5 mt-2.5">
                    <button
                      type="button"
                      onClick={() => setActiveOpen((o) => !o)}
                      className="mb-1.5 flex w-full items-center justify-between rounded px-1 py-0.5 text-left transition-colors hover:bg-black/[0.03] dark:hover:bg-white/[0.04]"
                    >
                      <span className="flex items-center gap-1.5 text-[11px] font-medium text-neutral-800 dark:text-neutral-200">
                        {isActiveSectionOpen ? (
                          <ChevronDown className="h-3 w-3 opacity-60" strokeWidth={1.25} />
                        ) : (
                          <ChevronRight className="h-3 w-3 opacity-60" strokeWidth={1.25} />
                        )}
                        <span>正在推进 / 待拍板</span>
                      </span>
                      <span className="font-mono text-[10px] tabular-nums text-neutral-400">
                        {filtered.activeProposalCount}
                      </span>
                    </button>
                    {isActiveSectionOpen && (
                      <div className="flex flex-col gap-1.5">
                        {filtered.activeProposalTree.map((item) => renderNodeCard(item))}
                      </div>
                    )}
                  </section>
                )}

                {/* 2. 待决卡点 (Expanded when non-empty, amber accent) */}
                {filtered.gapItems.length > 0 && (
                  <section ref={gapsSectionRef} className="mx-2.5 mt-2.5">
                    <button
                      type="button"
                      onClick={() => setGapsOpen((o) => !o)}
                      className="mb-1.5 flex w-full items-center justify-between rounded px-1 py-0.5 text-left transition-colors hover:bg-black/[0.03] dark:hover:bg-white/[0.04]"
                    >
                      <span className="flex items-center gap-1.5 text-[11px] font-medium text-amber-800 dark:text-amber-300">
                        {isGapsSectionOpen ? (
                          <ChevronDown className="h-3 w-3 opacity-70" strokeWidth={1.25} />
                        ) : (
                          <ChevronRight className="h-3 w-3 opacity-70" strokeWidth={1.25} />
                        )}
                        <AlertTriangle className="h-3 w-3 shrink-0" strokeWidth={1.25} />
                        <span>待决卡点</span>
                      </span>
                      <span className="font-mono text-[10px] tabular-nums text-amber-700/80 dark:text-amber-300/80">
                        {filtered.gapItems.length}
                      </span>
                    </button>
                    {isGapsSectionOpen && (
                      <div className="flex flex-col gap-1.5">
                        {filtered.gapItems.map((item) =>
                          renderNodeCard(item, { accent: "gap" }),
                        )}
                      </div>
                    )}
                  </section>
                )}

                {/* 3. 已否决与避坑 (Expanded when non-empty, crimson left rail + reason) */}
                {filtered.rejectedItems.length > 0 && (
                  <section ref={rejectedSectionRef} className="mx-2.5 mt-2.5">
                    <button
                      type="button"
                      onClick={() => setRejectedOpen((o) => !o)}
                      className="mb-1.5 flex w-full items-center justify-between rounded px-1 py-0.5 text-left transition-colors hover:bg-black/[0.03] dark:hover:bg-white/[0.04]"
                    >
                      <span className="flex items-center gap-1.5 text-[11px] font-medium text-rose-800 dark:text-rose-300">
                        {isRejectedSectionOpen ? (
                          <ChevronDown className="h-3 w-3 opacity-70" strokeWidth={1.25} />
                        ) : (
                          <ChevronRight className="h-3 w-3 opacity-70" strokeWidth={1.25} />
                        )}
                        <Ban className="h-3 w-3 shrink-0" strokeWidth={1.25} />
                        <span>已否决与避坑</span>
                      </span>
                      <span className="font-mono text-[10px] tabular-nums text-rose-800/80 dark:text-rose-300/80">
                        {filtered.rejectedItems.length}
                      </span>
                    </button>
                    {isRejectedSectionOpen && (
                      <div className="flex flex-col gap-1.5">
                        {filtered.rejectedItems.map((item) =>
                          renderNodeCard(item, { accent: "rejected" }),
                        )}
                      </div>
                    )}
                  </section>
                )}

                {/* 4. 已完成脉络 (N) — collapsed by default when active work exists, auto-open on all-completed topics */}
                {filtered.completedItems.length > 0 && (
                  <section className="mx-2.5 mt-2.5">
                    <button
                      type="button"
                      onClick={() => setCompletedOpenOverride(!isCompletedSectionOpen)}
                      className="flex h-7 w-full items-center justify-between rounded-md border border-black/[0.07] bg-black/[0.015] px-2 text-left transition-colors hover:bg-black/[0.04] dark:border-white/[0.08] dark:bg-white/[0.02] dark:hover:bg-white/[0.045]"
                    >
                      <span className="flex items-center gap-1.5 text-[11px] font-medium text-neutral-600 dark:text-neutral-300">
                        {isCompletedSectionOpen ? (
                          <ChevronDown className="h-3 w-3 opacity-60" strokeWidth={1.25} />
                        ) : (
                          <ChevronRight className="h-3 w-3 opacity-60" strokeWidth={1.25} />
                        )}
                        <CircleCheck className="h-3 w-3 opacity-65" strokeWidth={1.25} />
                        <span>已完成脉络 ({filtered.completedItems.length})</span>
                      </span>
                      <span className="text-[10px] text-neutral-400 dark:text-neutral-500">
                        {isCompletedSectionOpen ? "收起" : "展开查看"}
                      </span>
                    </button>

                    <AnimatePresence initial={false}>
                      {isCompletedSectionOpen && (
                        <motion.div
                          initial={{ opacity: 0, height: 0 }}
                          animate={{ opacity: 1, height: "auto" }}
                          exit={{ opacity: 0, height: 0 }}
                          transition={{ duration: 0.15, ease: [0.23, 1, 0.32, 1] }}
                          className="mt-1.5 flex flex-col gap-1.5 overflow-hidden"
                        >
                          {filtered.completedItems.map((item) =>
                            renderNodeCard(item, { accent: "completed" }),
                          )}
                        </motion.div>
                      )}
                    </AnimatePresence>
                  </section>
                )}

                {/* 5. 其他前提依据 (N) — collapsed by default when active/completed items exist, auto-open on premise-only topics */}
                {filtered.otherPremises.length > 0 && (
                  <section className="mx-2.5 mt-2">
                    <button
                      type="button"
                      onClick={() => setOtherPremisesOpenOverride(!isOtherPremisesSectionOpen)}
                      className="flex h-7 w-full items-center justify-between rounded-md border border-black/[0.07] bg-black/[0.015] px-2 text-left transition-colors hover:bg-black/[0.04] dark:border-white/[0.08] dark:bg-white/[0.02] dark:hover:bg-white/[0.045]"
                    >
                      <span className="flex items-center gap-1.5 text-[11px] font-medium text-neutral-600 dark:text-neutral-300">
                        {isOtherPremisesSectionOpen ? (
                          <ChevronDown className="h-3 w-3 opacity-60" strokeWidth={1.25} />
                        ) : (
                          <ChevronRight className="h-3 w-3 opacity-60" strokeWidth={1.25} />
                        )}
                        <span>其他前提依据 ({filtered.otherPremises.length})</span>
                      </span>
                      <span className="text-[10px] text-neutral-400 dark:text-neutral-500">
                        {isOtherPremisesSectionOpen ? "收起" : "展开查看"}
                      </span>
                    </button>

                    <AnimatePresence initial={false}>
                      {isOtherPremisesSectionOpen && (
                        <motion.div
                          initial={{ opacity: 0, height: 0 }}
                          animate={{ opacity: 1, height: "auto" }}
                          exit={{ opacity: 0, height: 0 }}
                          transition={{ duration: 0.15, ease: [0.23, 1, 0.32, 1] }}
                          className="mt-1.5 flex flex-col gap-1.5 overflow-hidden"
                        >
                          {filtered.otherPremises.map((prem) =>
                            renderNodeCard({
                              node: prem,
                              children: [],
                              linkedPremises: [],
                              otherRefs: [],
                              newestTimestamp: nodeTimestamp(prem),
                            }),
                          )}
                        </motion.div>
                      )}
                    </AnimatePresence>
                  </section>
                )}

                {/* 项目全局红线池 (Collapsible, jumpable via Now Focus pill) */}
                {renderGlobalRedlinesSection()}
              </>
            )}
          </>
        )}
      </div>

      {/* Pinned Inline + 添加节点 Composer (outside scroll region so zero scroll/sticky traps) */}
      <section className="shrink-0 border-t border-black/[0.08] bg-white/80 backdrop-blur-xl dark:border-white/[0.10] dark:bg-[#161619]/85">
        {!composerOpen ? (
          <button
            type="button"
            disabled={!workspaceId || !topicId}
            onClick={() => setComposerOpen(true)}
            className="flex h-9 w-full items-center gap-1.5 px-3 text-[11.5px] font-medium text-neutral-600 transition-colors hover:bg-black/[0.04] hover:text-neutral-950 disabled:opacity-40 dark:text-neutral-400 dark:hover:bg-white/[0.05] dark:hover:text-neutral-100"
          >
            <Plus className="h-3.5 w-3.5" strokeWidth={1.25} />
            <span>添加节点</span>
            <span className="ml-auto text-[10px] text-neutral-400 dark:text-neutral-500">
              目标 · 方案 · 前提 · 卡点 · 红线
            </span>
          </button>
        ) : (
          <motion.form
            layout
            transition={SPRING_SNAPPY}
            onSubmit={(e) => void handleSubmitCreate(e)}
            className="flex flex-col gap-2 px-3 py-2.5"
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-0.5 rounded-md border border-black/[0.08] p-0.5 dark:border-white/[0.10]">
                {COMPOSER_KINDS.map((k) => {
                  const active = kind === k;
                  return (
                    <button
                      key={k}
                      type="button"
                      onClick={() => setKind(k)}
                      className={`rounded px-1.5 py-0.5 text-[10.5px] transition-colors ${
                        active
                          ? "bg-neutral-900 font-medium text-white dark:bg-neutral-100 dark:text-neutral-950"
                          : "text-neutral-500 hover:text-neutral-900 dark:text-neutral-400 dark:hover:text-neutral-100"
                      }`}
                    >
                      {treeKindLabel(k)}
                    </button>
                  );
                })}
              </div>

              <button
                type="button"
                onClick={() => {
                  setComposerOpen(false);
                  setCreateError(null);
                }}
                aria-label="收起节点输入框"
                className="rounded p-1 text-neutral-400 hover:bg-black/[0.05] hover:text-neutral-900 dark:hover:bg-white/[0.06] dark:hover:text-neutral-100"
              >
                <X className="h-3.5 w-3.5" strokeWidth={1.25} />
              </button>
            </div>

            <input
              type="text"
              autoFocus
              value={title}
              onChange={(e) => {
                setTitle(e.target.value);
                if (createError) setCreateError(null);
              }}
              placeholder={`输入${treeKindLabel(kind)}标题…`}
              className="h-8 w-full rounded-md border border-black/[0.11] bg-white/80 px-2.5 text-[12px] text-neutral-900 outline-none focus:border-neutral-900 dark:border-white/[0.14] dark:bg-black/30 dark:text-neutral-100 dark:focus:border-neutral-200"
            />

            <textarea
              rows={2}
              value={detail}
              onChange={(e) => setDetail(e.target.value)}
              placeholder="补充技术细节或文件锚点（可选）"
              className="w-full resize-none rounded-md border border-black/[0.09] bg-white/70 px-2.5 py-1.5 text-[11.5px] text-neutral-800 outline-none focus:border-neutral-900 dark:border-white/[0.12] dark:bg-black/25 dark:text-neutral-200 dark:focus:border-neutral-200"
            />

            {nodes.length > 0 && (
              <div className="flex items-center gap-1.5">
                <select
                  value={linkKind}
                  onChange={(e) => {
                    const next = e.target.value as "none" | "part_of" | "based_on";
                    setLinkKind(next);
                    if (next === "none") setLinkTargetId("");
                    else if (!linkTargetId && nodes[0]) setLinkTargetId(nodes[0].id);
                  }}
                  className="h-7 rounded-md border border-black/[0.10] bg-white/75 px-2 text-[11px] text-neutral-700 outline-none dark:border-white/[0.12] dark:bg-neutral-900 dark:text-neutral-300"
                >
                  <option value="none">无关联边</option>
                  <option value="part_of">子任务 (属于)</option>
                  <option value="based_on">依赖依据 (基于)</option>
                </select>

                {linkKind !== "none" && (
                  <select
                    value={linkTargetId}
                    onChange={(e) => setLinkTargetId(e.target.value)}
                    className="h-7 min-w-0 flex-1 rounded-md border border-black/[0.10] bg-white/75 px-2 text-[11px] text-neutral-700 outline-none dark:border-white/[0.12] dark:bg-neutral-900 dark:text-neutral-300"
                  >
                    {nodes.map((n) => (
                      <option key={n.id} value={n.id}>
                        [{treeKindLabel(n.kind)}] {getDisplayNodeText(n, translations, showOriginal).title}
                      </option>
                    ))}
                  </select>
                )}
              </div>
            )}

            {createError && (
              <span className="text-[11px] text-rose-800 dark:text-rose-400">{createError}</span>
            )}

            <div className="flex items-center justify-between pt-0.5">
              <span className="text-[10px] text-neutral-400 dark:text-neutral-500">
                {kind === "red_line" ? "将自动加入本项目全局红线池" : "默认加人类权威锁"}
              </span>
              <button
                type="submit"
                disabled={creating}
                className="h-7 rounded-md bg-neutral-900 px-3 text-[11.5px] font-medium text-white transition-all hover:bg-neutral-800 active:scale-[0.97] disabled:opacity-50 dark:bg-neutral-100 dark:text-neutral-950 dark:hover:bg-neutral-200"
              >
                {creating ? "创建中…" : "确认添加"}
              </button>
            </div>
          </motion.form>
        )}
      </section>
    </div>
  );
}
