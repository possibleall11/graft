import {
  Ban,
  Check,
  ChevronDown,
  ChevronRight,
  FileCode2,
  GitBranchPlus,
  Loader2,
  Lock,
  Plus,
  RotateCcw,
  ShieldAlert,
  SlidersHorizontal,
  Target,
  Trash2,
  X,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import {
  formatCompactTokens,
  getDisplayNodeText,
  nodeKindCode,
  nodeKindLabel,
  shortenPath,
  toolBadge,
} from "../lib/format";
import { SPRING_SNAPPY } from "../lib/motion";
import { formatError } from "../lib/utils";
import type {
  CreateNodePayload,
  Edge,
  EdgeKind,
  Node,
  NodeKind,
  NodeStatus,
  NodeTranslation,
  SessionView,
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

const KIND_ORDER: Record<NodeKind, number> = {
  goal: 0,
  proposal: 1,
  premise: 2,
  gap: 3,
  red_line: 4,
};

const PREMISE_STATUS_ORDER: Record<NodeStatus, number> = {
  rejected: 0,
  stale: 1,
  accepted: 2,
  proposed: 3,
  completed: 4,
  superseded: 5,
};

const COMPOSER_KINDS: NodeKind[] = ["goal", "premise", "proposal", "red_line", "gap"];

type BucketKind = "gap" | "premise" | "red_line";

interface NestedPremiseEntry {
  node: Node;
  isReference: boolean;
}

interface TreeItem {
  node: Node;
  children: TreeItem[];
  linkedPremises: NestedPremiseEntry[];
  otherRefs: Node[];
}

interface BucketSection {
  id: BucketKind;
  label: string;
  items: TreeItem[];
  totalCount: number;
  rejectedCount: number;
  staleCount: number;
  defaultOpen: boolean;
}

interface SingleRootTreeModel {
  primaryGoalItem: TreeItem | null;
  syntheticChildren: TreeItem[];
  buckets: BucketSection[];
  totalVisibleNodes: number;
}

function cmpAscii(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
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

function summarizeBucketStats(items: TreeItem[]): {
  totalCount: number;
  rejectedCount: number;
  staleCount: number;
} {
  let totalCount = 0;
  let rejectedCount = 0;
  let staleCount = 0;

  const visit = (list: TreeItem[]) => {
    for (const item of list) {
      totalCount += 1;
      if (item.node.status === "rejected") rejectedCount += 1;
      else if (item.node.status === "stale") staleCount += 1;
      visit(item.children);
    }
  };

  visit(items);
  return { totalCount, rejectedCount, staleCount };
}

function StatusGlyph({ node }: { node: Node }) {
  switch (node.status) {
    case "accepted":
      return (
        <span
          className="h-[6px] w-[6px] shrink-0 rounded-full bg-neutral-900 dark:bg-neutral-100"
          title="已采纳"
        />
      );
    case "completed":
      return (
        <Check
          className="h-3 w-3 shrink-0 text-neutral-700 dark:text-neutral-300"
          strokeWidth={1.6}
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
          title="上游已变更"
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
          className="h-[6px] w-[6px] shrink-0 rounded-full border border-neutral-500 dark:border-neutral-400"
          title="待裁决"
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
  const [redlinesOpen, setRedlinesOpen] = useState(true);
  const [expandedDetailKeys, setExpandedDetailKeys] = useState<Set<string>>(() => new Set());
  const [collapsedBranchIds, setCollapsedBranchIds] = useState<Set<string>>(() => new Set());
  const [premiseGroupOverrides, setPremiseGroupOverrides] = useState<Record<string, boolean>>({});
  const [bucketOverrides, setBucketOverrides] = useState<Partial<Record<BucketKind, boolean>>>({});
  const [composerOpen, setComposerOpen] = useState(false);

  // Composer fields
  const [kind, setKind] = useState<NodeKind>("proposal");
  const [title, setTitle] = useState("");
  const [detail, setDetail] = useState("");
  const [linkKind, setLinkKind] = useState<"none" | "part_of" | "based_on">("none");
  const [linkTargetId, setLinkTargetId] = useState("");
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);

  const globalRedlineIds = useMemo(
    () => new Set(globalRedlines.map((r) => r.id)),
    [globalRedlines],
  );

  // Build strict Single-Root Topic hierarchy (never >1 top-level root; cycle-safe; 0 dropped nodes)
  const treeModel = useMemo<SingleRootTreeModel>(() => {
    const rawNodeMap = new Map<string, Node>();
    for (const n of nodes) {
      rawNodeMap.set(n.id, n);
    }

    // Track which nodes have any `part_of` children so global redlines with children stay anchored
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
    if (visibleNodes.length === 0) {
      return {
        primaryGoalItem: null,
        syntheticChildren: [],
        buckets: [],
        totalVisibleNodes: 0,
      };
    }

    const nodeMap = new Map<string, Node>();
    for (const n of visibleNodes) {
      nodeMap.set(n.id, n);
    }

    const primaryGoal = selectPrimaryGoal(visibleNodes);

    const partOfParent = new Map<string, string>();
    const partOfChildren = new Map<string, Node[]>();
    const rawPremisesByDependent = new Map<string, Node[]>();
    const otherRefsByDependent = new Map<string, Node[]>();

    for (const e of edges) {
      if (e.from_id === e.to_id || !nodeMap.has(e.from_id) || !nodeMap.has(e.to_id)) {
        continue;
      }

      if (e.kind === "part_of") {
        // Primary Goal is always anchored at depth 0; ignore any outgoing part_of from it.
        if (primaryGoal && e.from_id === primaryGoal.id) continue;
        if (!partOfParent.has(e.from_id)) {
          partOfParent.set(e.from_id, e.to_id);
          const list = partOfChildren.get(e.to_id) ?? [];
          list.push(nodeMap.get(e.from_id)!);
          partOfChildren.set(e.to_id, list);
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

    const sortNodes = (list: Node[]) =>
      [...list].sort((a, b) => {
        const ko = KIND_ORDER[a.kind] - KIND_ORDER[b.kind];
        if (ko !== 0) return ko;
        const createdDiff = cmpAscii(a.created_at, b.created_at);
        if (createdDiff !== 0) return createdDiff;
        return cmpAscii(a.id, b.id);
      });

    const sortPremises = (list: Node[]) =>
      [...list].sort((a, b) => {
        const so = PREMISE_STATUS_ORDER[a.status] - PREMISE_STATUS_ORDER[b.status];
        if (so !== 0) return so;
        const createdDiff = cmpAscii(a.created_at, b.created_at);
        if (createdDiff !== 0) return createdDiff;
        return cmpAscii(a.id, b.id);
      });

    const treeVisited = new Set<string>();
    const attachedPremiseIds = new Set<string>();
    const seenPremiseIds = new Set<string>();

    const buildPartOfBranch = (node: Node, ancestry: Set<string>): TreeItem => {
      treeVisited.add(node.id);
      if (node.kind === "premise") {
        seenPremiseIds.add(node.id);
      }

      const nextAncestry = new Set(ancestry);
      nextAncestry.add(node.id);

      const directChildren = sortNodes(partOfChildren.get(node.id) ?? []).filter(
        (c) => !nextAncestry.has(c.id) && !treeVisited.has(c.id),
      );
      const children = directChildren.map((c) => buildPartOfBranch(c, nextAncestry));

      return {
        node,
        children,
        linkedPremises: [],
        otherRefs: otherRefsByDependent.get(node.id) ?? [],
      };
    };

    const hydrateLinkedPremises = (item: TreeItem) => {
      const rawPremises = sortPremises(rawPremisesByDependent.get(item.node.id) ?? []);
      const directChildIds = new Set(item.children.map((c) => c.node.id));
      const entries: NestedPremiseEntry[] = [];

      for (const prem of rawPremises) {
        // Avoid duplicating a premise already rendered as a direct `part_of` child of the same node
        if (directChildIds.has(prem.id)) continue;
        attachedPremiseIds.add(prem.id);
        const isReference = seenPremiseIds.has(prem.id);
        seenPremiseIds.add(prem.id);
        entries.push({ node: prem, isReference });
      }

      item.linkedPremises = entries;
      for (const child of item.children) {
        hydrateLinkedPremises(child);
      }
    };

    // 1. Anchor primary Goal (if present) and walk its `part_of` subtree first
    let primaryGoalItem: TreeItem | null = null;
    if (primaryGoal) {
      primaryGoalItem = buildPartOfBranch(primaryGoal, new Set());
    }

    // 2. Attach all remaining Goal & Proposal nodes under the Single Root (chain-roots first, then cycle fallback)
    const remainingMainCandidates = sortNodes(
      visibleNodes.filter(
        (n) => (n.kind === "goal" || n.kind === "proposal") && !treeVisited.has(n.id),
      ),
    );
    const remainingMainIds = new Set(remainingMainCandidates.map((n) => n.id));
    const extraMainBranches: TreeItem[] = [];

    // Pass 2a: top of unattached `part_of` chains among Goal/Proposal nodes
    for (const candidate of remainingMainCandidates) {
      if (treeVisited.has(candidate.id)) continue;
      const parentId = partOfParent.get(candidate.id);
      if (parentId && remainingMainIds.has(parentId)) {
        continue;
      }
      extraMainBranches.push(buildPartOfBranch(candidate, new Set()));
    }

    // Pass 2b: cycle safety for pure `part_of` cycles among remaining Goal/Proposal nodes
    for (const candidate of remainingMainCandidates) {
      if (treeVisited.has(candidate.id)) continue;
      extraMainBranches.push(buildPartOfBranch(candidate, new Set()));
    }

    if (primaryGoalItem) {
      primaryGoalItem.children = [...primaryGoalItem.children, ...extraMainBranches];
      hydrateLinkedPremises(primaryGoalItem);
    } else {
      for (const branch of extraMainBranches) {
        hydrateLinkedPremises(branch);
      }
    }

    // 3. Build clean collapsible buckets for remaining unattached nodes (Gap, Topic RedLine, Orphan Premise)
    const buildBucketItems = (targetKind: BucketKind): TreeItem[] => {
      const candidates = sortNodes(
        visibleNodes.filter(
          (n) =>
            n.kind === targetKind &&
            !treeVisited.has(n.id) &&
            !(targetKind === "premise" && attachedPremiseIds.has(n.id)),
        ),
      );
      if (candidates.length === 0) return [];

      const candidateIds = new Set(candidates.map((n) => n.id));
      const items: TreeItem[] = [];

      for (const c of candidates) {
        if (treeVisited.has(c.id)) continue;
        const parentId = partOfParent.get(c.id);
        if (parentId && candidateIds.has(parentId)) continue;
        items.push(buildPartOfBranch(c, new Set()));
      }

      // Cycle safety within bucket
      for (const c of candidates) {
        if (treeVisited.has(c.id)) continue;
        items.push(buildPartOfBranch(c, new Set()));
      }

      for (const item of items) {
        hydrateLinkedPremises(item);
      }
      return items;
    };

    const gapItems = buildBucketItems("gap");
    const topicRedlineItems = buildBucketItems("red_line");
    const orphanPremiseItems = buildBucketItems("premise");

    const buckets: BucketSection[] = [];
    if (gapItems.length > 0) {
      const stats = summarizeBucketStats(gapItems);
      buckets.push({
        id: "gap",
        label: "待定缺口",
        items: gapItems,
        ...stats,
        defaultOpen: stats.totalCount <= 3,
      });
    }
    if (orphanPremiseItems.length > 0) {
      const stats = summarizeBucketStats(orphanPremiseItems);
      buckets.push({
        id: "premise",
        label: "其他前提",
        items: orphanPremiseItems,
        ...stats,
        defaultOpen: stats.totalCount <= 3,
      });
    }
    if (topicRedlineItems.length > 0) {
      const stats = summarizeBucketStats(topicRedlineItems);
      buckets.push({
        id: "red_line",
        label: "议题红线",
        items: topicRedlineItems,
        ...stats,
        defaultOpen: stats.totalCount <= 5,
      });
    }

    // Final invariant catch-all: ensure zero visible nodes are ever dropped even if an unexpected edge exists
    const leftover = sortNodes(
      visibleNodes.filter((n) => !treeVisited.has(n.id) && !attachedPremiseIds.has(n.id)),
    );
    if (leftover.length > 0) {
      const fallbackBranches = leftover.map((n) => {
        const b = buildPartOfBranch(n, new Set());
        hydrateLinkedPremises(b);
        return b;
      });
      if (primaryGoalItem) {
        primaryGoalItem.children = [...primaryGoalItem.children, ...fallbackBranches];
      } else {
        extraMainBranches.push(...fallbackBranches);
      }
    }

    return {
      primaryGoalItem,
      syntheticChildren: primaryGoalItem ? [] : extraMainBranches,
      buckets,
      totalVisibleNodes: visibleNodes.length,
    };
  }, [edges, globalRedlineIds, nodes]);

  // Reset per-topic expansion/collapse overrides & composer link state cleanly on topic switch
  useEffect(() => {
    setExpandedDetailKeys(new Set());
    setCollapsedBranchIds(new Set());
    setPremiseGroupOverrides({});
    setBucketOverrides({});
    setLinkKind("none");
    setLinkTargetId("");
    setCreateError(null);
    if (!workspaceId || !topicId) {
      setComposerOpen(false);
    }
  }, [topicId, workspaceId]);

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

  const toggleDetailExpand = (detailKey: string) => {
    setExpandedDetailKeys((prev) => {
      const next = new Set(prev);
      if (next.has(detailKey)) next.delete(detailKey);
      else next.add(detailKey);
      return next;
    });
  };

  const toggleBranchCollapse = (nodeId: string) => {
    setCollapsedBranchIds((prev) => {
      const next = new Set(prev);
      if (next.has(nodeId)) next.delete(nodeId);
      else next.add(nodeId);
      return next;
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
    const btnSize = compact ? "h-5 w-5" : "h-6 w-6";
    const iconSize = compact ? "h-3 w-3" : "h-3.5 w-3.5";
    const visibilityClass =
      variant === "premise"
        ? "group-focus-within/premise:opacity-100 group-hover/premise:opacity-100"
        : "group-focus-within/node:opacity-100 group-hover/node:opacity-100";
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
            className={`flex ${btnSize} items-center justify-center rounded text-neutral-500 transition-colors hover:bg-black/[0.07] hover:text-neutral-950 active:scale-[0.95] dark:text-neutral-400 dark:hover:bg-white/[0.09] dark:hover:text-neutral-100`}
          >
            <Check className={iconSize} strokeWidth={1.35} />
          </button>
        )}
        <button
          type="button"
          onClick={() => onRequestReject(node)}
          title="局部否决（级联标黄下游）"
          aria-label="局部否决节点"
          className={`flex ${btnSize} items-center justify-center rounded text-neutral-500 transition-colors hover:bg-rose-800/10 hover:text-rose-800 active:scale-[0.95] dark:text-neutral-400 dark:hover:bg-rose-400/15 dark:hover:text-rose-300`}
        >
          <Ban className={iconSize} strokeWidth={1.35} />
        </button>
        <button
          type="button"
          onClick={() => onFocusBrief(node.id)}
          title="以此节点聚焦编译简报"
          aria-label="聚焦简报"
          className={`flex ${btnSize} items-center justify-center rounded text-neutral-500 transition-colors hover:bg-black/[0.07] hover:text-neutral-950 active:scale-[0.95] dark:text-neutral-400 dark:hover:bg-white/[0.09] dark:hover:text-neutral-100`}
        >
          <Target className={iconSize} strokeWidth={1.35} />
        </button>
        <button
          type="button"
          onClick={() => void onDelete(node.id)}
          title="删除节点"
          aria-label="删除节点"
          className={`flex ${btnSize} items-center justify-center rounded text-neutral-400 transition-colors hover:bg-black/[0.07] hover:text-neutral-900 active:scale-[0.95] dark:text-neutral-500 dark:hover:bg-white/[0.09] dark:hover:text-neutral-100`}
        >
          <Trash2 className="h-3 w-3" strokeWidth={1.35} />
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
    const isSuperseded = prem.status === "superseded";
    const isAutoProposed = prem.status === "proposed" && prem.verdict_by === "auto";

    const railClass = isRejected
      ? "border-l-2 border-rose-800/80 dark:border-rose-400/75"
      : isStale
        ? "border-l-2 border-dashed border-amber-600/80 dark:border-amber-400/75"
        : "border-l border-transparent";

    return (
      <div
        key={rowKey}
        className={`group/premise relative flex flex-col py-1 pr-2 pl-2 transition-colors hover:bg-black/[0.035] dark:hover:bg-white/[0.045] ${railClass}`}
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
            <div className="flex items-baseline gap-1.5">
              <span className="shrink-0 font-mono text-[9px] font-medium tracking-wide text-neutral-400 dark:text-neutral-500">
                {nodeKindCode(prem.kind)}
              </span>
              <span
                className={`min-w-0 break-words text-[11.5px] leading-[1.36] ${
                  isRejected
                    ? "text-neutral-500 line-through decoration-rose-800/60 dark:text-neutral-400 dark:decoration-rose-400/60"
                    : isSuperseded
                      ? "text-neutral-400 line-through dark:text-neutral-500"
                      : isReference
                        ? "text-neutral-600 dark:text-neutral-300"
                        : "text-neutral-800 dark:text-neutral-200"
                }`}
              >
                {display.title}
              </span>
              {display.isTranslated && <TranslatedMicroBadge originalTitle={prem.title} />}
              {isReference && (
                <span
                  title="此前提已被其他节点引用"
                  className="shrink-0 rounded border border-black/[0.08] px-1 py-[0.5px] font-mono text-[8.5px] leading-none text-neutral-400 dark:border-white/[0.10] dark:text-neutral-500"
                >
                  引用
                </span>
              )}
            </div>

            {(!isReference || isRejected || isStale) &&
              (isStale ||
                isAutoProposed ||
                isSuperseded ||
                prem.human_locked ||
                display.verdictReason) && (
                <div className="mt-0.5 flex flex-wrap items-center gap-x-1.5 gap-y-0.5">
                  {isStale && (
                    <span className="font-mono text-[9.5px] font-medium text-amber-700 dark:text-amber-400">
                      上游已变更
                    </span>
                  )}
                  {isAutoProposed && !isReference && (
                    <span className="rounded border border-black/[0.09] px-1 py-[0.5px] font-mono text-[8.5px] uppercase text-neutral-500 dark:border-white/[0.12] dark:text-neutral-400">
                      auto
                    </span>
                  )}
                  {isSuperseded && (
                    <span className="font-mono text-[9.5px] text-neutral-400 dark:text-neutral-500">
                      已替代
                    </span>
                  )}
                  {prem.human_locked && !isReference && (
                    <span
                      className="inline-flex items-center text-neutral-400 dark:text-neutral-500"
                      title="人类权威锁"
                    >
                      <Lock className="h-[9.5px] w-[9.5px]" strokeWidth={1.4} />
                    </span>
                  )}
                  {display.verdictReason && (
                    <span
                      className={`max-w-full truncate font-mono text-[10px] ${
                        isRejected
                          ? "text-rose-800/90 dark:text-rose-400/90"
                          : "text-neutral-500 dark:text-neutral-400"
                      }`}
                    >
                      {isRejected ? `否决: ${display.verdictReason}` : display.verdictReason}
                    </span>
                  )}
                </div>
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
              transition={{ duration: 0.15, ease: [0.23, 1, 0.32, 1] }}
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
                      <FileCode2 className="h-2.5 w-2.5 opacity-60" strokeWidth={1.35} />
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

  const renderTreeItem = (
    item: TreeItem,
    depth: number,
    options?: { isPrimaryRoot?: boolean; extraRootChildren?: React.ReactNode },
  ) => {
    const { node, children, linkedPremises, otherRefs } = item;
    const isPrimaryRoot = Boolean(options?.isPrimaryRoot);
    const display = getDisplayNodeText(node, translations, showOriginal);
    const isExpanded = expandedDetailKeys.has(node.id);
    const isRejected = node.status === "rejected";
    const isStale = node.status === "stale";
    const isSuperseded = node.status === "superseded";
    const isAutoProposed = node.status === "proposed" && node.verdict_by === "auto";

    const hasWarningPremise = linkedPremises.some(
      (p) => p.node.status === "rejected" || p.node.status === "stale",
    );
    const defaultPremisesOpen = linkedPremises.length <= 3 || hasWarningPremise;
    const premisesOpen =
      premiseGroupOverrides[node.id] !== undefined
        ? premiseGroupOverrides[node.id]
        : defaultPremisesOpen;

    const rejectedPremisesCount = linkedPremises.filter(
      (p) => p.node.status === "rejected",
    ).length;
    const stalePremisesCount = linkedPremises.filter((p) => p.node.status === "stale").length;

    const canFoldChildren = !isPrimaryRoot && children.length > 0;
    const branchCollapsed = canFoldChildren && collapsedBranchIds.has(node.id);

    const railClass = isRejected
      ? "border-l-2 border-rose-800/80 dark:border-rose-400/75"
      : isStale
        ? "border-l-2 border-dashed border-amber-600/80 dark:border-amber-400/75"
        : node.kind === "red_line"
          ? "border-l-2 border-rose-800/60 dark:border-rose-400/60"
          : isPrimaryRoot
            ? "border-l-2 border-neutral-900/75 dark:border-neutral-100/75"
            : "border-l border-transparent";

    return (
      <div key={node.id} className="flex flex-col">
        <div
          className={`group/node relative flex flex-col pr-2.5 pl-2.5 transition-colors hover:bg-black/[0.04] dark:hover:bg-white/[0.05] ${
            isPrimaryRoot ? "py-2" : "py-1.5"
          } ${railClass}`}
        >
          <div className="flex items-start gap-1.5">
            {/* Branch fold chevron (for non-root nodes with children) or status glyph */}
            <div className="mt-[4.5px] flex shrink-0 items-center gap-1">
              {canFoldChildren && (
                <button
                  type="button"
                  onClick={() => toggleBranchCollapse(node.id)}
                  aria-label={branchCollapsed ? "展开子项" : "折叠子项"}
                  className="-ml-1 flex h-3.5 w-3.5 items-center justify-center rounded text-neutral-400 transition-colors hover:bg-black/[0.06] hover:text-neutral-800 dark:hover:bg-white/[0.08] dark:hover:text-neutral-200"
                >
                  {branchCollapsed ? (
                    <ChevronRight className="h-3 w-3" strokeWidth={1.35} />
                  ) : (
                    <ChevronDown className="h-3 w-3" strokeWidth={1.35} />
                  )}
                </button>
              )}
              <div className="flex w-3 items-center justify-center">
                <StatusGlyph node={node} />
              </div>
            </div>

            {/* Main text column */}
            <button
              type="button"
              onClick={() => toggleDetailExpand(node.id)}
              className="min-w-0 flex-1 text-left outline-none"
            >
              <div className="flex items-baseline gap-1.5">
                <span
                  className={`shrink-0 font-mono text-[9.5px] font-medium tracking-wide ${
                    isPrimaryRoot
                      ? "text-neutral-600 dark:text-neutral-300"
                      : "text-neutral-400 dark:text-neutral-500"
                  }`}
                >
                  {nodeKindCode(node.kind)}
                </span>
                <span
                  className={`min-w-0 break-words ${
                    isPrimaryRoot
                      ? "text-[13px] font-semibold leading-[1.36] tracking-[-0.01em]"
                      : "text-[12.5px] leading-[1.38] tracking-[-0.005em]"
                  } ${
                    isRejected
                      ? "font-normal text-neutral-500 line-through decoration-rose-800/60 dark:text-neutral-400 dark:decoration-rose-400/60"
                      : isSuperseded
                        ? "font-normal text-neutral-400 line-through dark:text-neutral-500"
                        : isPrimaryRoot
                          ? "text-[#111113] dark:text-[#F5F5F7]"
                          : "font-medium text-[#111113] dark:text-[#F5F5F7]"
                  }`}
                >
                  {display.title}
                </span>
                {display.isTranslated && <TranslatedMicroBadge originalTitle={node.title} />}
              </div>

              {/* Metadata & restraint badges row */}
              {(isStale ||
                isAutoProposed ||
                isSuperseded ||
                node.human_locked ||
                display.verdictReason ||
                (branchCollapsed && children.length > 0)) && (
                <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1">
                  {branchCollapsed && children.length > 0 && (
                    <span className="font-mono text-[9.5px] tabular-nums text-neutral-400 dark:text-neutral-500">
                      +{children.length} 子项
                    </span>
                  )}
                  {isStale && (
                    <span className="font-mono text-[10px] font-medium text-amber-700 dark:text-amber-400">
                      上游已变更
                    </span>
                  )}
                  {isAutoProposed && (
                    <span className="rounded border border-black/[0.09] px-1 py-[0.5px] font-mono text-[9px] uppercase text-neutral-500 dark:border-white/[0.12] dark:text-neutral-400">
                      auto
                    </span>
                  )}
                  {isSuperseded && (
                    <span className="font-mono text-[10px] text-neutral-400 dark:text-neutral-500">
                      已替代
                    </span>
                  )}
                  {node.human_locked && (
                    <span
                      className="inline-flex items-center gap-0.5 font-mono text-[9.5px] text-neutral-400 dark:text-neutral-500"
                      title="人类权威锁：后台自动提炼不会覆盖此节点"
                    >
                      <Lock className="h-[10px] w-[10px]" strokeWidth={1.5} />
                    </span>
                  )}
                  {display.verdictReason && (
                    <span
                      className={`max-w-full truncate font-mono text-[10.5px] ${
                        isRejected
                          ? "text-rose-800/90 dark:text-rose-400/90"
                          : "text-neutral-500 dark:text-neutral-400"
                      }`}
                    >
                      {isRejected ? `否决: ${display.verdictReason}` : display.verdictReason}
                    </span>
                  )}
                </div>
              )}

              {/* Non-premise based_on reference chips (e.g. proposal -> proposal/redline) */}
              {otherRefs.length > 0 && (
                <div className="mt-1 flex flex-wrap items-center gap-1">
                  {otherRefs.map((refNode) => {
                    const refDisplay = getDisplayNodeText(refNode, translations, showOriginal);
                    const refRejected = refNode.status === "rejected";
                    return (
                      <span
                        key={`${node.id}::ref::${refNode.id}`}
                        className={`inline-flex max-w-full items-center gap-1 rounded border px-1.5 py-[1px] font-mono text-[9.5px] ${
                          refRejected
                            ? "border-rose-800/30 text-rose-800 line-through dark:border-rose-400/30 dark:text-rose-400"
                            : "border-black/[0.08] text-neutral-500 dark:border-white/[0.10] dark:text-neutral-400"
                        }`}
                      >
                        <span className="opacity-60">依赖</span>
                        <span className="max-w-[190px] truncate">{refDisplay.title}</span>
                      </span>
                    );
                  })}
                </div>
              )}
            </button>

            {/* Hover inline actions */}
            {renderInlineActions(node, "node")}
          </div>

          {/* Expandable detail & file anchors */}
          <AnimatePresence initial={false}>
            {isExpanded && (display.detail || node.file_anchors.length > 0) && (
              <motion.div
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                transition={{ duration: 0.16, ease: [0.23, 1, 0.32, 1] }}
                className="overflow-hidden pl-5"
              >
                {display.detail && (
                  <p className="mt-1.5 break-words text-[11.5px] leading-relaxed text-neutral-600 dark:text-neutral-400">
                    {display.detail}
                  </p>
                )}
                {node.file_anchors.length > 0 && (
                  <div className="mt-1.5 flex flex-wrap gap-1">
                    {node.file_anchors.map((anchor) => (
                      <span
                        key={anchor}
                        className="inline-flex items-center gap-1 rounded border border-black/[0.07] px-1.5 py-[1px] font-mono text-[10px] text-neutral-500 dark:border-white/[0.09] dark:text-neutral-400"
                        title={anchor}
                      >
                        <FileCode2 className="h-2.5 w-2.5 opacity-60" strokeWidth={1.4} />
                        <span>{shortenPath(anchor)}</span>
                      </span>
                    ))}
                  </div>
                )}
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        {/* Compact collapsible nested `based_on` Premise sub-list (isolated outside parent hover group) */}
        {linkedPremises.length > 0 && (
          <div className="pr-2 pb-1 pl-6">
            <button
              type="button"
              onClick={() =>
                setPremiseGroupOverrides((prev) => ({
                  ...prev,
                  [node.id]: !premisesOpen,
                }))
              }
              className="inline-flex items-center gap-1 rounded px-1 py-0.5 font-mono text-[10px] tabular-nums text-neutral-500 transition-colors hover:bg-black/[0.04] hover:text-neutral-900 dark:text-neutral-400 dark:hover:bg-white/[0.06] dark:hover:text-neutral-100"
            >
              {premisesOpen ? (
                <ChevronDown className="h-2.5 w-2.5 opacity-65" strokeWidth={1.35} />
              ) : (
                <ChevronRight className="h-2.5 w-2.5 opacity-65" strokeWidth={1.35} />
              )}
              <span>依据 · {linkedPremises.length}</span>
              {!premisesOpen && rejectedPremisesCount > 0 && (
                <span className="text-rose-800 dark:text-rose-400">
                  ({rejectedPremisesCount} 否决)
                </span>
              )}
              {!premisesOpen && stalePremisesCount > 0 && (
                <span className="text-amber-700 dark:text-amber-400">
                  ({stalePremisesCount} 变更)
                </span>
              )}
            </button>

            <AnimatePresence initial={false}>
              {premisesOpen && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: "auto" }}
                  exit={{ opacity: 0, height: 0 }}
                  transition={{ duration: 0.15, ease: [0.23, 1, 0.32, 1] }}
                  className="mt-0.5 ml-1.5 overflow-hidden border-l border-black/[0.09] pl-1 dark:border-white/[0.11]"
                >
                  {linkedPremises.map((entry) => renderNestedPremiseRow(node.id, entry))}
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        )}

        {/* Hairline indented children & single-root trunk buckets */}
        {((!branchCollapsed && children.length > 0) || options?.extraRootChildren) && (
          <div
            className="border-l border-black/[0.08] pl-1 dark:border-white/[0.10]"
            style={{ marginLeft: depth === 0 ? 14 : 12 }}
          >
            {!branchCollapsed && children.map((child) => renderTreeItem(child, depth + 1))}
            {options?.extraRootChildren}
          </div>
        )}
      </div>
    );
  };

  const renderBuckets = (buckets: BucketSection[]) => {
    if (buckets.length === 0) return null;
    return (
      <div className="mt-1 flex flex-col border-t border-black/[0.06] pt-1 dark:border-white/[0.07]">
        {buckets.map((bucket) => {
          const isOpen =
            bucketOverrides[bucket.id] !== undefined
              ? bucketOverrides[bucket.id]!
              : bucket.defaultOpen;

          return (
            <div key={`bucket::${bucket.id}`} className="flex flex-col">
              <button
                type="button"
                onClick={() =>
                  setBucketOverrides((prev) => ({
                    ...prev,
                    [bucket.id]: !isOpen,
                  }))
                }
                className="flex h-7 w-full items-center justify-between gap-2 px-2.5 text-left transition-colors hover:bg-black/[0.035] dark:hover:bg-white/[0.045]"
              >
                <span className="flex min-w-0 items-center gap-1.5 text-[11px] font-medium text-neutral-600 dark:text-neutral-300">
                  {isOpen ? (
                    <ChevronDown className="h-3 w-3 shrink-0 opacity-60" strokeWidth={1.35} />
                  ) : (
                    <ChevronRight className="h-3 w-3 shrink-0 opacity-60" strokeWidth={1.35} />
                  )}
                  <span className="truncate">{bucket.label}</span>
                  <span className="font-mono text-[10px] font-normal tabular-nums text-neutral-400 dark:text-neutral-500">
                    ({bucket.totalCount})
                  </span>
                </span>

                {!isOpen && (bucket.rejectedCount > 0 || bucket.staleCount > 0) && (
                  <span className="flex shrink-0 items-center gap-1.5 font-mono text-[9.5px] tabular-nums">
                    {bucket.rejectedCount > 0 && (
                      <span className="text-rose-800 dark:text-rose-400">
                        {bucket.rejectedCount} 否决
                      </span>
                    )}
                    {bucket.staleCount > 0 && (
                      <span className="text-amber-700 dark:text-amber-400">
                        {bucket.staleCount} 变更
                      </span>
                    )}
                  </span>
                )}
              </button>

              <AnimatePresence initial={false}>
                {isOpen && (
                  <motion.div
                    initial={{ opacity: 0, height: 0 }}
                    animate={{ opacity: 1, height: "auto" }}
                    exit={{ opacity: 0, height: 0 }}
                    transition={{ duration: 0.16, ease: [0.23, 1, 0.32, 1] }}
                    className="ml-3 overflow-hidden border-l border-black/[0.07] pl-1 dark:border-white/[0.09]"
                  >
                    {bucket.items.map((item) => renderTreeItem(item, 2))}
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          );
        })}
      </div>
    );
  };

  return (
    <div className="graft-scroll flex h-full flex-col overflow-y-auto">
      {/* Collapsible Workspace Global Red-Lines Pool */}
      <section className="border-b border-black/[0.08] dark:border-white/[0.10]">
        <button
          type="button"
          onClick={() => setRedlinesOpen((o) => !o)}
          className="flex h-8 w-full items-center justify-between px-3 text-left transition-colors hover:bg-black/[0.03] dark:hover:bg-white/[0.04]"
        >
          <span className="flex items-center gap-1.5 text-[11px] font-medium tracking-tight text-neutral-700 dark:text-neutral-300">
            {redlinesOpen ? (
              <ChevronDown className="h-3 w-3 opacity-60" strokeWidth={1.5} />
            ) : (
              <ChevronRight className="h-3 w-3 opacity-60" strokeWidth={1.5} />
            )}
            <ShieldAlert
              className="h-3 w-3 text-rose-800/80 dark:text-rose-400/80"
              strokeWidth={1.5}
            />
            <span>项目全局红线池</span>
          </span>
          <span className="font-mono text-[10.5px] tabular-nums text-neutral-500 dark:text-neutral-400">
            {globalRedlines.length}
          </span>
        </button>

        <AnimatePresence initial={false}>
          {redlinesOpen && (
            <motion.div
              initial={{ height: 0, opacity: 0 }}
              animate={{ height: "auto", opacity: 1 }}
              exit={{ height: 0, opacity: 0 }}
              transition={{ duration: 0.16, ease: [0.23, 1, 0.32, 1] }}
              className="overflow-hidden"
            >
              {globalRedlines.length === 0 ? (
                <p className="px-3.5 pb-2.5 text-[11px] text-neutral-400 dark:text-neutral-500">
                  暂无全局红线。局部否决时可勾选升格，跨议题自动生效。
                </p>
              ) : (
                <div className="flex flex-col divide-y divide-black/[0.05] pb-1 dark:divide-white/[0.06]">
                  {globalRedlines.map((rl) => {
                    const rlDisplay = getDisplayNodeText(rl, translations, showOriginal);
                    return (
                      <div
                        key={rl.id}
                        className="group/redline flex items-start justify-between gap-2 border-l-2 border-rose-800/80 py-1.5 pr-2.5 pl-3 transition-colors hover:bg-black/[0.03] dark:border-rose-400/75 dark:hover:bg-white/[0.04]"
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
                                strokeWidth={1.5}
                              />
                            )}
                          </div>
                          {rlDisplay.verdictReason && (
                            <p className="mt-0.5 truncate font-mono text-[10px] text-neutral-500 dark:text-neutral-400">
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
                          <Trash2 className="h-3 w-3" strokeWidth={1.5} />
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

      {/* Main Strict Single-Root Hairline Reasoning Tree */}
      <section className="flex-1 py-1.5">
        {nodes.length === 0 ? (
          <div className="flex h-full items-center justify-center px-4 py-8">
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
        ) : treeModel.totalVisibleNodes === 0 ? (
          <div className="flex flex-col items-center justify-center px-6 py-10 text-center">
            <p className="text-[11.5px] font-medium text-neutral-600 dark:text-neutral-300">
              当前议题的约束均已归入上方全局红线池
            </p>
            <p className="mt-1 text-[11px] text-neutral-400 dark:text-neutral-500">
              可在下方继续添加目标、前提或方案节点。
            </p>
          </div>
        ) : treeModel.primaryGoalItem ? (
          /* Single Primary Goal Root (strictly 1 top-level root) */
          <div className="flex flex-col">
            {renderTreeItem(treeModel.primaryGoalItem, 0, {
              isPrimaryRoot: true,
              extraRootChildren: renderBuckets(treeModel.buckets),
            })}
          </div>
        ) : (
          /* Synthetic Single Topic Root Header when no non-rejected Goal exists yet */
          <div className="flex flex-col">
            <div className="flex items-center justify-between gap-2 border-l-2 border-neutral-800/70 py-1.5 pr-3 pl-2.5 dark:border-neutral-200/70">
              <div className="flex min-w-0 items-baseline gap-1.5">
                <span className="shrink-0 font-mono text-[9.5px] font-medium tracking-wide text-neutral-500 dark:text-neutral-400">
                  TOPIC
                </span>
                <span className="truncate text-[13px] font-semibold tracking-[-0.01em] text-[#111113] dark:text-[#F5F5F7]">
                  {topicTitle?.trim() || "当前议题"}
                </span>
              </div>
              <span className="shrink-0 font-mono text-[10px] tabular-nums text-neutral-400 dark:text-neutral-500">
                {treeModel.totalVisibleNodes} 节点
              </span>
            </div>

            <div
              className="border-l border-black/[0.08] pl-1 dark:border-white/[0.10]"
              style={{ marginLeft: 14 }}
            >
              {treeModel.syntheticChildren.map((child) => renderTreeItem(child, 1))}
              {renderBuckets(treeModel.buckets)}
            </div>
          </div>
        )}
      </section>

      {/* Inline + 添加节点 Composer */}
      <section className="sticky bottom-0 border-t border-black/[0.08] bg-white/75 backdrop-blur-xl dark:border-white/[0.10] dark:bg-[#161619]/80">
        {!composerOpen ? (
          <button
            type="button"
            disabled={!workspaceId || !topicId}
            onClick={() => setComposerOpen(true)}
            className="flex h-9 w-full items-center gap-1.5 px-3 text-[11.5px] font-medium text-neutral-600 transition-colors hover:bg-black/[0.04] hover:text-neutral-950 disabled:opacity-40 dark:text-neutral-400 dark:hover:bg-white/[0.05] dark:hover:text-neutral-100"
          >
            <Plus className="h-3.5 w-3.5" strokeWidth={1.5} />
            <span>添加节点</span>
            <span className="ml-auto font-mono text-[10px] text-neutral-400">
              Goal / Premise / Proposal / RedLine / Gap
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
                      {nodeKindLabel(k)}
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
                <X className="h-3.5 w-3.5" strokeWidth={1.5} />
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
              placeholder={`输入${nodeKindLabel(kind)}标题…`}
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
                  <option value="part_of">子项 (part_of)</option>
                  <option value="based_on">依赖前提 (based_on)</option>
                </select>

                {linkKind !== "none" && (
                  <select
                    value={linkTargetId}
                    onChange={(e) => setLinkTargetId(e.target.value)}
                    className="h-7 min-w-0 flex-1 rounded-md border border-black/[0.10] bg-white/75 px-2 text-[11px] text-neutral-700 outline-none dark:border-white/[0.12] dark:bg-neutral-900 dark:text-neutral-300"
                  >
                    {nodes.map((n) => (
                      <option key={n.id} value={n.id}>
                        [{nodeKindCode(n.kind)}] {getDisplayNodeText(n, translations, showOriginal).title}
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
              <span className="font-mono text-[10px] text-neutral-400">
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
