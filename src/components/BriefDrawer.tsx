import NumberFlow from "@number-flow/react";
import {
  ArrowUpRight,
  Check,
  Copy,
  FolderOutput,
  SendHorizontal,
  Target,
  X,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import { getDisplayNodeText, shortenPath } from "../lib/format";
import { SPRING_SHEET } from "../lib/motion";
import { copyTextToClipboard, formatError } from "../lib/utils";
import type { CompiledBrief, ExportResult, Node, NodeTranslation } from "../types";

interface BriefDrawerProps {
  open: boolean;
  workspaceId: string | null;
  topicId: string | null;
  focusNode: Node | null;
  translations?: Record<string, NodeTranslation>;
  showOriginal?: boolean;
  defaultBudget: number;
  revision: number;
  onClearFocus: () => void;
  onClose: () => void;
}

const BUDGET_PRESETS = [800, 1_800, 3_200] as const;

export function BriefDrawer({
  open,
  workspaceId,
  topicId,
  focusNode,
  translations,
  showOriginal = false,
  defaultBudget,
  revision,
  onClearFocus,
  onClose,
}: BriefDrawerProps) {
  const [budget, setBudget] = useState<number>(defaultBudget || 1_800);
  const [brief, setBrief] = useState<CompiledBrief | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [busyAction, setBusyAction] = useState<"antigravity" | "codex" | "export" | null>(null);
  const [exportResult, setExportResult] = useState<ExportResult | null>(null);
  const loadSeqRef = useRef(0);
  const copiedTimerRef = useRef<number | null>(null);

  useEffect(() => {
    if (defaultBudget) setBudget(defaultBudget);
  }, [defaultBudget]);

  useEffect(() => {
    return () => {
      loadSeqRef.current += 1;
      if (copiedTimerRef.current !== null) {
        window.clearTimeout(copiedTimerRef.current);
      }
    };
  }, []);

  // Clear stale export paths whenever drawer closes or workspace/topic changes
  useEffect(() => {
    setExportResult(null);
  }, [open, workspaceId, topicId]);

  const loadBrief = useCallback(async () => {
    const seq = ++loadSeqRef.current;
    if (!open) return;
    if (!workspaceId || !topicId) {
      setBrief(null);
      setLoading(false);
      setError(null);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const compiled = await api.compileBrief(
        workspaceId,
        topicId,
        focusNode?.id ?? null,
        budget,
      );
      if (loadSeqRef.current !== seq) return;
      setBrief(compiled);
    } catch (err) {
      if (loadSeqRef.current !== seq) return;
      setError(formatError(err, "编译简报失败"));
    } finally {
      if (loadSeqRef.current === seq) {
        setLoading(false);
      }
    }
  }, [budget, focusNode?.id, open, topicId, workspaceId]);

  useEffect(() => {
    if (!open) return;
    void loadBrief();
  }, [loadBrief, open, revision]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, open]);

  const handleCopy = async () => {
    if (!brief) return;
    const ok = await copyTextToClipboard(brief.rendered_markdown);
    if (ok) {
      if (copiedTimerRef.current !== null) {
        window.clearTimeout(copiedTimerRef.current);
      }
      setCopied(true);
      copiedTimerRef.current = window.setTimeout(() => {
        setCopied(false);
        copiedTimerRef.current = null;
      }, 1_500);
    } else {
      setError("剪贴板写入失败，请手动选中复制文本");
    }
  };

  const handleHandoff = async (target: "antigravity" | "codex") => {
    if (!workspaceId || !topicId || busyAction) return;
    setBusyAction(target);
    setError(null);
    try {
      if (target === "antigravity") {
        await api.handoffAntigravity({
          workspaceId,
          topicId,
          focusNodeId: focusNode?.id ?? null,
          tokenBudget: budget,
        });
      } else {
        await api.handoffToTool("codex", {
          workspaceId,
          topicId,
          focusNodeId: focusNode?.id ?? null,
          tokenBudget: budget,
        });
      }
    } catch (err) {
      setError(formatError(err, "交接执行失败"));
    } finally {
      setBusyAction(null);
    }
  };

  const handleExport = async () => {
    if (!workspaceId || !topicId || busyAction) return;
    setBusyAction("export");
    setError(null);
    try {
      const res = await api.exportTopicToProject(workspaceId, topicId);
      setExportResult(res);
    } catch (err) {
      setError(formatError(err, "导出 .graft/ 失败"));
    } finally {
      setBusyAction(null);
    }
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          key="brief-backdrop"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.14 }}
          className="absolute inset-0 z-30 flex justify-end bg-black/15 backdrop-blur-[2px] dark:bg-black/40"
          onClick={(e) => {
            if (e.target === e.currentTarget) onClose();
          }}
        >
          <motion.aside
            key="brief-panel"
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={SPRING_SHEET}
            className="graft-elevated-surface flex h-full w-full max-w-[432px] flex-col border-l border-black/[0.10] dark:border-white/[0.12]"
          >
            {/* Header */}
            <header className="flex h-[40px] shrink-0 items-center justify-between border-b border-black/[0.08] px-3.5 dark:border-white/[0.10]">
              <div className="flex items-center gap-2">
                <span className="text-[12.5px] font-medium tracking-tight">确定性简报预览</span>
                {brief && (
                  <span className="font-mono text-[10.5px] tabular-nums text-neutral-500 dark:text-neutral-400">
                    r{brief.revision} · {brief.compile_time_ms}ms
                  </span>
                )}
              </div>
              <button
                type="button"
                onClick={onClose}
                aria-label="关闭简报预览"
                className="flex h-6 w-6 items-center justify-center rounded text-neutral-500 transition-colors hover:bg-black/[0.05] hover:text-neutral-900 dark:text-neutral-400 dark:hover:bg-white/[0.06] dark:hover:text-neutral-100"
              >
                <X className="h-3.5 w-3.5" strokeWidth={1.5} />
              </button>
            </header>

            {/* Token Counter & Budget Selector Bar */}
            <div className="flex shrink-0 flex-col gap-2 border-b border-black/[0.08] px-3.5 py-2.5 dark:border-white/[0.10]">
              <div className="flex items-center justify-between">
                <div className="flex items-baseline gap-1.5 font-mono tabular-nums">
                  <span className="text-[15px] font-medium tracking-tight text-[#111113] dark:text-[#F5F5F7]">
                    <NumberFlow value={brief?.estimated_tokens ?? 0} />
                  </span>
                  <span className="text-[10.5px] text-neutral-500 dark:text-neutral-400">
                    / {budget} tok
                  </span>
                </div>

                {/* Budget Selector (800 / 1800 / 3200) */}
                <div className="flex items-center gap-0.5 rounded-md border border-black/[0.08] p-0.5 dark:border-white/[0.10]">
                  {BUDGET_PRESETS.map((preset) => {
                    const active = budget === preset;
                    return (
                      <button
                        key={preset}
                        type="button"
                        onClick={() => setBudget(preset)}
                        className={`rounded px-2 py-0.5 font-mono text-[10.5px] tabular-nums transition-colors ${
                          active
                            ? "bg-neutral-900 font-medium text-white dark:bg-neutral-100 dark:text-neutral-950"
                            : "text-neutral-500 hover:text-neutral-900 dark:text-neutral-400 dark:hover:text-neutral-100"
                        }`}
                      >
                        {preset}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Focus Node Indicator */}
              {focusNode && (
                <div className="flex items-center justify-between gap-2 rounded-md border border-black/[0.08] px-2 py-1 text-[11px] dark:border-white/[0.10]">
                  <span className="flex min-w-0 items-center gap-1.5">
                    <Target className="h-3 w-3 shrink-0 opacity-65" strokeWidth={1.5} />
                    <span className="truncate text-neutral-700 dark:text-neutral-300">
                      聚焦: {getDisplayNodeText(focusNode, translations, showOriginal).title}
                    </span>
                  </span>
                  <button
                    type="button"
                    onClick={onClearFocus}
                    className="shrink-0 font-mono text-[10px] text-neutral-500 hover:text-neutral-900 dark:text-neutral-400 dark:hover:text-neutral-100"
                  >
                    取消聚焦
                  </button>
                </div>
              )}

              {/* Section Stats */}
              {brief && brief.section_stats.length > 0 && (
                <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 font-mono text-[10px] tabular-nums text-neutral-500 dark:text-neutral-400">
                  {brief.section_stats.map((sec) => (
                    <span key={sec.name}>
                      {sec.name}: {sec.included_count}
                      {sec.omitted_count > 0 ? `(-${sec.omitted_count})` : ""}
                    </span>
                  ))}
                </div>
              )}
            </div>

            {/* Markdown Preview */}
            <div className="graft-scroll flex-1 overflow-y-auto px-3.5 py-3">
              {error && (
                <div className="mb-2 rounded-md border border-rose-800/30 px-2.5 py-1.5 text-[11.5px] text-rose-800 dark:border-rose-400/30 dark:text-rose-300">
                  {error}
                </div>
              )}

              {loading && !brief ? (
                <div className="py-10 text-center font-mono text-[11px] text-neutral-400">
                  编译中…
                </div>
              ) : brief ? (
                <pre className="m-0 whitespace-pre-wrap break-words font-mono text-[11px] leading-[1.6] text-neutral-800 dark:text-neutral-200">
                  {brief.rendered_markdown}
                </pre>
              ) : (
                <div className="py-10 text-center text-[11.5px] text-neutral-400">
                  请先选择工作区与活跃议题
                </div>
              )}

              {exportResult && (
                <div className="mt-3 rounded-md border border-black/[0.09] px-2.5 py-2 font-mono text-[10.5px] text-neutral-600 dark:border-white/[0.11] dark:text-neutral-300">
                  <div className="font-medium text-neutral-900 dark:text-neutral-100">
                    已导出至项目目录 (.graft/)
                  </div>
                  <div className="mt-1 truncate text-neutral-500 dark:text-neutral-400">
                    {shortenPath(exportResult.brief_path)}
                  </div>
                  <div className="truncate text-neutral-500 dark:text-neutral-400">
                    {shortenPath(exportResult.graph_path)}
                  </div>
                </div>
              )}
            </div>

            {/* Action Footer */}
            <footer className="flex shrink-0 flex-col gap-1.5 border-t border-black/[0.08] px-3.5 py-2.5 dark:border-white/[0.10]">
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  disabled={!brief || busyAction !== null}
                  onClick={() => void handleHandoff("antigravity")}
                  className="flex h-8 items-center justify-center gap-1.5 rounded-md bg-neutral-900 px-2.5 text-[11.5px] font-medium text-white transition-all hover:bg-neutral-800 active:scale-[0.97] disabled:opacity-45 dark:bg-neutral-100 dark:text-neutral-950 dark:hover:bg-neutral-200"
                >
                  <ArrowUpRight className="h-3.5 w-3.5" strokeWidth={1.5} />
                  <span>{busyAction === "antigravity" ? "交接中…" : "Antigravity 无损新窗"}</span>
                </button>

                <button
                  type="button"
                  disabled={!brief || busyAction !== null}
                  onClick={() => void handleHandoff("codex")}
                  className="flex h-8 items-center justify-center gap-1.5 rounded-md border border-black/[0.11] px-2.5 text-[11.5px] font-medium text-neutral-800 transition-all hover:bg-black/[0.04] active:scale-[0.97] disabled:opacity-45 dark:border-white/[0.13] dark:text-neutral-200 dark:hover:bg-white/[0.05]"
                >
                  <SendHorizontal className="h-3.5 w-3.5" strokeWidth={1.5} />
                  <span>{busyAction === "codex" ? "复制中…" : "交接至 Codex"}</span>
                </button>
              </div>

              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  disabled={!brief}
                  onClick={() => void handleCopy()}
                  className="flex h-7 items-center justify-center gap-1.5 rounded-md border border-black/[0.08] px-2 text-[11px] text-neutral-600 transition-all hover:bg-black/[0.04] hover:text-neutral-900 active:scale-[0.97] disabled:opacity-45 dark:border-white/[0.10] dark:text-neutral-300 dark:hover:bg-white/[0.05] dark:hover:text-neutral-100"
                >
                  {copied ? (
                    <Check className="h-3 w-3" strokeWidth={1.5} />
                  ) : (
                    <Copy className="h-3 w-3" strokeWidth={1.5} />
                  )}
                  <span>{copied ? "已复制简报" : "复制简报"}</span>
                </button>

                <button
                  type="button"
                  disabled={!workspaceId || !topicId || busyAction !== null}
                  onClick={() => void handleExport()}
                  className="flex h-7 items-center justify-center gap-1.5 rounded-md border border-black/[0.08] px-2 text-[11px] text-neutral-600 transition-all hover:bg-black/[0.04] hover:text-neutral-900 active:scale-[0.97] disabled:opacity-45 dark:border-white/[0.10] dark:text-neutral-300 dark:hover:bg-white/[0.05] dark:hover:text-neutral-100"
                >
                  <FolderOutput className="h-3 w-3" strokeWidth={1.5} />
                  <span>{busyAction === "export" ? "导出中…" : "导出到项目 (.graft/)"}</span>
                </button>
              </div>
            </footer>
          </motion.aside>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
