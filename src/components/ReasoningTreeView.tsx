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
  nodeKindCode,
  nodeKindLabel,
  shortenPath,
  toolBadge,
} from "../lib/format";
import { SPRING_SNAPPY } from "../lib/motion";
import { formatError } from "../lib/utils";
import type { CreateNodePayload, Edge, EdgeKind, Node, NodeKind, SessionView } from "../types";
import type { SettingsTab } from "./SettingsSheet";

interface ReasoningTreeViewProps {
  workspaceId: string | null;
  topicId: string | null;
  nodes: Node[];
  globalRedlines: Node[];
  edges: Edge[];
  activeSession: SessionView | null;
  backfilling: boolean;
  backfillBusyLabel?: string;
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

const COMPOSER_KINDS: NodeKind[] = ["goal", "premise", "proposal", "red_line", "gap"];

interface TreeItem {
  node: Node;
  children: TreeItem[];
  premises: Node[];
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

export function ReasoningTreeView({
  workspaceId,
  topicId,
  nodes,
  globalRedlines,
  edges,
  activeSession,
  backfilling,
  backfillBusyLabel,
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
  const [expandedIds, setExpandedIds] = useState<Set<string>>(() => new Set());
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

  // Build deterministic hairline hierarchy (`part_of` tree + inline `based_on` premise chips)
  const treeRoots = useMemo<TreeItem[]>(() => {
    const nodeMap = new Map<string, Node>();
    for (const n of nodes) {
      nodeMap.set(n.id, n);
    }

    const childrenByParent = new Map<string, Node[]>();
    const hasPartOfParent = new Set<string>();
    const premisesByNode = new Map<string, Node[]>();

    for (const e of edges) {
      if (e.kind === "part_of" && nodeMap.has(e.from_id) && nodeMap.has(e.to_id)) {
        if (e.from_id !== e.to_id && !hasPartOfParent.has(e.from_id)) {
          hasPartOfParent.add(e.from_id);
          const list = childrenByParent.get(e.to_id) ?? [];
          list.push(nodeMap.get(e.from_id)!);
          childrenByParent.set(e.to_id, list);
        }
      } else if (e.kind === "based_on" && nodeMap.has(e.from_id) && nodeMap.has(e.to_id)) {
        const target = nodeMap.get(e.to_id)!;
        const list = premisesByNode.get(e.from_id) ?? [];
        if (!list.some((item) => item.id === target.id)) {
          list.push(target);
          premisesByNode.set(e.from_id, list);
        }
      }
    }

    const sortNodes = (list: Node[]) =>
      [...list].sort((a, b) => {
        const ko = KIND_ORDER[a.kind] - KIND_ORDER[b.kind];
        if (ko !== 0) return ko;
        return a.created_at.localeCompare(b.created_at);
      });

    const visitedAll = new Set<string>();

    const buildBranch = (node: Node, ancestry: Set<string>): TreeItem => {
      visitedAll.add(node.id);
      const nextAncestry = new Set(ancestry);
      nextAncestry.add(node.id);
      const rawChildren = childrenByParent.get(node.id) ?? [];
      const children = sortNodes(rawChildren)
        .filter((c) => !nextAncestry.has(c.id))
        .map((c) => buildBranch(c, nextAncestry));

      return {
        node,
        children,
        premises: premisesByNode.get(node.id) ?? [],
      };
    };

    const isDedupedGlobalRedline = (n: Node) =>
      n.is_global_redline &&
      globalRedlineIds.has(n.id) &&
      !(childrenByParent.get(n.id)?.length);

    const roots = sortNodes(
      nodes.filter((n) => !hasPartOfParent.has(n.id) && !isDedupedGlobalRedline(n)),
    );

    const items = roots.map((root) => buildBranch(root, new Set()));

    // Cycle safety: if a `part_of` cycle exists (`A -> B -> A`), promote unvisited
    // cycle members as fallback roots so no nodes or descendants are ever dropped.
    for (const candidate of sortNodes(nodes)) {
      if (!visitedAll.has(candidate.id) && !isDedupedGlobalRedline(candidate)) {
        items.push(buildBranch(candidate, new Set()));
      }
    }

    return items;
  }, [edges, globalRedlineIds, nodes]);

  // Reset composer link selection on topic switch, close composer when workspace/topic is missing
  useEffect(() => {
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

  const toggleExpand = (id: string) => {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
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

  const renderTreeItem = (item: TreeItem, depth: number) => {
    const { node, children, premises } = item;
    const isExpanded = expandedIds.has(node.id);
    const isRejected = node.status === "rejected";
    const isStale = node.status === "stale";
    const isSuperseded = node.status === "superseded";
    const isAutoProposed = node.status === "proposed" && node.verdict_by === "auto";

    const railClass = isRejected
      ? "border-l-2 border-rose-800/80 dark:border-rose-400/75"
      : isStale
        ? "border-l-2 border-dashed border-amber-600/80 dark:border-amber-400/75"
        : node.kind === "red_line"
          ? "border-l-2 border-rose-800/60 dark:border-rose-400/60"
          : "border-l border-transparent";

    return (
      <div key={node.id} className="flex flex-col">
        <div
          className={`group relative flex flex-col py-1.5 pr-2.5 pl-2.5 transition-colors hover:bg-black/[0.04] dark:hover:bg-white/[0.05] ${railClass}`}
        >
          <div className="flex items-start gap-2">
            {/* Status glyph */}
            <div className="mt-[5px] flex w-3 shrink-0 items-center justify-center">
              <StatusGlyph node={node} />
            </div>

            {/* Main text column */}
            <button
              type="button"
              onClick={() => toggleExpand(node.id)}
              className="min-w-0 flex-1 text-left outline-none"
            >
              <div className="flex items-baseline gap-1.5">
                <span className="shrink-0 font-mono text-[9.5px] font-medium tracking-wide text-neutral-400 dark:text-neutral-500">
                  {nodeKindCode(node.kind)}
                </span>
                <span
                  className={`text-[12.5px] leading-[1.38] tracking-[-0.005em] ${
                    isRejected
                      ? "text-neutral-500 line-through decoration-rose-800/60 dark:text-neutral-400 dark:decoration-rose-400/60"
                      : isSuperseded
                        ? "text-neutral-400 line-through dark:text-neutral-500"
                        : "font-medium text-[#111113] dark:text-[#F5F5F7]"
                  }`}
                >
                  {node.title}
                </span>
              </div>

              {/* Metadata & restraint badges row */}
              <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1">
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
                {node.verdict_reason && (
                  <span
                    className={`truncate font-mono text-[10.5px] ${
                      isRejected
                        ? "text-rose-800/90 dark:text-rose-400/90"
                        : "text-neutral-500 dark:text-neutral-400"
                    }`}
                  >
                    {isRejected ? `否决: ${node.verdict_reason}` : node.verdict_reason}
                  </span>
                )}
              </div>

              {/* Inline based_on premise chips */}
              {premises.length > 0 && (
                <div className="mt-1.5 flex flex-wrap items-center gap-1">
                  {premises.map((prem) => {
                    const premRejected = prem.status === "rejected";
                    return (
                      <span
                        key={prem.id}
                        className={`inline-flex max-w-full items-center gap-1 rounded border px-1.5 py-[1px] font-mono text-[10px] ${
                          premRejected
                            ? "border-rose-800/30 text-rose-800 line-through dark:border-rose-400/30 dark:text-rose-400"
                            : "border-black/[0.08] text-neutral-600 dark:border-white/[0.10] dark:text-neutral-400"
                        }`}
                      >
                        <span className="opacity-60">依据</span>
                        <span className="truncate max-w-[200px]">{prem.title}</span>
                      </span>
                    );
                  })}
                </div>
              )}
            </button>

            {/* Hover inline actions (hidden until hover/focus-within) */}
            <div className="flex shrink-0 items-center gap-0.5 opacity-0 transition-opacity duration-120 group-focus-within:opacity-100 group-hover:opacity-100">
              {node.status !== "accepted" && (
                <button
                  type="button"
                  onClick={() => void onAccept(node.id)}
                  title="采纳并锁定"
                  aria-label="采纳节点"
                  className="flex h-6 w-6 items-center justify-center rounded text-neutral-500 transition-colors hover:bg-black/[0.07] hover:text-neutral-950 active:scale-[0.95] dark:text-neutral-400 dark:hover:bg-white/[0.09] dark:hover:text-neutral-100"
                >
                  <Check className="h-3.5 w-3.5" strokeWidth={1.5} />
                </button>
              )}
              <button
                type="button"
                onClick={() => onRequestReject(node)}
                title="局部否决（级联标黄下游）"
                aria-label="局部否决节点"
                className="flex h-6 w-6 items-center justify-center rounded text-neutral-500 transition-colors hover:bg-rose-800/10 hover:text-rose-800 active:scale-[0.95] dark:text-neutral-400 dark:hover:bg-rose-400/15 dark:hover:text-rose-300"
              >
                <Ban className="h-3.5 w-3.5" strokeWidth={1.5} />
              </button>
              <button
                type="button"
                onClick={() => onFocusBrief(node.id)}
                title="以此节点聚焦编译简报"
                aria-label="聚焦简报"
                className="flex h-6 w-6 items-center justify-center rounded text-neutral-500 transition-colors hover:bg-black/[0.07] hover:text-neutral-950 active:scale-[0.95] dark:text-neutral-400 dark:hover:bg-white/[0.09] dark:hover:text-neutral-100"
              >
                <Target className="h-3.5 w-3.5" strokeWidth={1.5} />
              </button>
              <button
                type="button"
                onClick={() => void onDelete(node.id)}
                title="删除节点"
                aria-label="删除节点"
                className="flex h-6 w-6 items-center justify-center rounded text-neutral-400 transition-colors hover:bg-black/[0.07] hover:text-neutral-900 active:scale-[0.95] dark:text-neutral-500 dark:hover:bg-white/[0.09] dark:hover:text-neutral-100"
              >
                <Trash2 className="h-3 w-3" strokeWidth={1.5} />
              </button>
            </div>
          </div>

          {/* Expandable detail & file anchors */}
          <AnimatePresence initial={false}>
            {isExpanded && (node.detail || node.file_anchors.length > 0) && (
              <motion.div
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                transition={{ duration: 0.16, ease: [0.23, 1, 0.32, 1] }}
                className="overflow-hidden pl-5"
              >
                {node.detail && (
                  <p className="mt-1.5 text-[11.5px] leading-relaxed text-neutral-600 dark:text-neutral-400">
                    {node.detail}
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

        {/* Hairline indented subparts (`part_of` children) */}
        {children.length > 0 && (
          <div
            className="ml-4 border-l border-black/[0.08] pl-1 dark:border-white/[0.10]"
            style={{ marginLeft: depth === 0 ? 14 : 12 }}
          >
            {children.map((child) => renderTreeItem(child, depth + 1))}
          </div>
        )}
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
                  {globalRedlines.map((rl) => (
                    <div
                      key={rl.id}
                      className="group flex items-start justify-between gap-2 border-l-2 border-rose-800/80 py-1.5 pr-2.5 pl-3 transition-colors hover:bg-black/[0.03] dark:border-rose-400/75 dark:hover:bg-white/[0.04]"
                    >
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-1.5">
                          <span className="text-[12px] font-medium leading-snug text-[#111113] dark:text-[#F5F5F7]">
                            {rl.title}
                          </span>
                          {rl.human_locked && (
                            <Lock
                              className="h-[10px] w-[10px] shrink-0 text-neutral-400 dark:text-neutral-500"
                              strokeWidth={1.5}
                            />
                          )}
                        </div>
                        {rl.verdict_reason && (
                          <p className="mt-0.5 truncate font-mono text-[10px] text-neutral-500 dark:text-neutral-400">
                            {rl.verdict_reason}
                          </p>
                        )}
                      </div>
                      <button
                        type="button"
                        onClick={() => void onDelete(rl.id)}
                        title="移除红线"
                        aria-label="移除红线"
                        className="flex h-5 w-5 shrink-0 items-center justify-center rounded text-neutral-400 opacity-0 transition-opacity hover:bg-black/[0.06] hover:text-neutral-900 group-hover:opacity-100 dark:hover:bg-white/[0.08] dark:hover:text-neutral-100"
                      >
                        <Trash2 className="h-3 w-3" strokeWidth={1.5} />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </motion.div>
          )}
        </AnimatePresence>
      </section>

      {/* Main Hairline Reasoning Tree */}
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
                    {topicId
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
                      ) : (
                        <GitBranchPlus className="h-3.5 w-3.5 shrink-0" strokeWidth={1.25} />
                      )}
                      <span className="truncate">
                        {backfilling
                          ? (backfillBusyLabel ?? "正在提炼当前会话…")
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
        ) : treeRoots.length === 0 ? (
          <div className="flex flex-col items-center justify-center px-6 py-10 text-center">
            <p className="text-[11.5px] font-medium text-neutral-600 dark:text-neutral-300">
              当前议题的约束均已归入上方全局红线池
            </p>
            <p className="mt-1 text-[11px] text-neutral-400 dark:text-neutral-500">
              可在下方继续添加目标、前提或方案节点。
            </p>
          </div>
        ) : (
          <div className="flex flex-col divide-y divide-black/[0.04] dark:divide-white/[0.05]">
            {treeRoots.map((root) => renderTreeItem(root, 0))}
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
                        [{nodeKindCode(n.kind)}] {n.title}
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
