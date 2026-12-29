import { AlertTriangle, Ban, Check, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useMemo, useRef, useState } from "react";
import { getDisplayNodeText, nodeKindCode } from "../lib/format";
import {
  BLUR_SWAP_ANIMATE,
  BLUR_SWAP_EXIT,
  BLUR_SWAP_INITIAL,
  BLUR_SWAP_TRANSITION,
  SPRING_SHEET,
} from "../lib/motion";
import { formatError } from "../lib/utils";
import type { Node, NodeTranslation, RejectionOutcome } from "../types";

interface RejectTrayProps {
  node: Node | null;
  downstreamCount: number;
  translations: Record<string, NodeTranslation>;
  showOriginal: boolean;
  onClose: () => void;
  onConfirm: (
    nodeId: string,
    reason: string,
    promoteGlobalRedline: boolean,
  ) => Promise<RejectionOutcome>;
}

/**
 * Family Tray bottom spring sheet for Partial Reject (`reject_node`).
 * Captures explicit human rejection rationale, optional promotion to Workspace
 * Global Red-Lines, and confirms exact downstream cascade-stale count.
 */
export function RejectTray({
  node,
  downstreamCount,
  translations,
  showOriginal,
  onClose,
  onConfirm,
}: RejectTrayProps) {
  const [reason, setReason] = useState("");
  const [promoteGlobal, setPromoteGlobal] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [outcome, setOutcome] = useState<RejectionOutcome | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const closeTimerRef = useRef<number | null>(null);
  const reasonDirtyRef = useRef(false);

  const display = useMemo(
    () => (node ? getDisplayNodeText(node, translations, showOriginal) : null),
    [node, showOriginal, translations],
  );
  const displayRef = useRef(display);
  displayRef.current = display;

  const clearCloseTimer = () => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  };

  const requestClose = () => {
    if (submitting && !outcome) return;
    clearCloseTimer();
    onClose();
  };

  useEffect(() => {
    clearCloseTimer();
    if (!node) return;
    // Only pre-fill an existing rationale when re-editing an already-rejected node;
    // never pre-fill an acceptance rationale as a rejection reason, and never default
    // `promoteGlobal` to true (Rust forbids promoting a RedLine node while rejecting it).
    reasonDirtyRef.current = false;
    setReason(
      node.status === "rejected"
        ? (displayRef.current?.verdictReason ?? node.verdict_reason ?? "")
        : "",
    );
    setPromoteGlobal(false);
    setSubmitting(false);
    setError(null);
    setOutcome(null);
    const id = window.setTimeout(() => {
      inputRef.current?.focus();
    }, 40);
    return () => {
      window.clearTimeout(id);
      clearCloseTimer();
    };
  }, [node]);

  // Keep pristine pre-filled rejection rationale synced if user flips `译 | 原` before typing
  useEffect(() => {
    if (!node || reasonDirtyRef.current || node.status !== "rejected") return;
    setReason(display?.verdictReason ?? node.verdict_reason ?? "");
  }, [display?.verdictReason, node]);

  useEffect(() => {
    if (!node) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        if (submitting && !outcome) return;
        clearCloseTimer();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [node, onClose, outcome, submitting]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!node || submitting) return;
    const trimmed = reason.trim();
    if (!trimmed) {
      setError("请填写否决原因，方便后续简报精准规避此路径");
      inputRef.current?.focus();
      return;
    }

    setSubmitting(true);
    setError(null);
    try {
      const canPromote = node.kind !== "red_line";
      const res = await onConfirm(node.id, trimmed, canPromote ? promoteGlobal : false);
      setOutcome(res);
      clearCloseTimer();
      closeTimerRef.current = window.setTimeout(() => {
        closeTimerRef.current = null;
        onClose();
      }, 950);
    } catch (err) {
      setError(formatError(err, "局部否决失败"));
      setSubmitting(false);
    }
  };

  return (
    <AnimatePresence>
      {node && (
        <motion.div
          key="reject-tray-backdrop"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.14 }}
          className="absolute inset-0 z-40 flex items-end bg-black/15 backdrop-blur-[2px] dark:bg-black/40"
          onClick={(e) => {
            if (e.target === e.currentTarget) {
              requestClose();
            }
          }}
        >
          <motion.div
            key="reject-tray-sheet"
            initial={{ y: "100%" }}
            animate={{ y: 0 }}
            exit={{ y: "100%" }}
            transition={SPRING_SHEET}
            className="graft-elevated-surface w-full border-t border-black/[0.10] px-3.5 py-3 shadow-[0_-8px_28px_rgba(0,0,0,0.08)] dark:border-white/[0.12] dark:shadow-[0_-10px_32px_rgba(0,0,0,0.45)]"
          >
            <AnimatePresence mode="wait" initial={false}>
              {outcome ? (
                <motion.div
                  key="confirmed"
                  initial={BLUR_SWAP_INITIAL}
                  animate={BLUR_SWAP_ANIMATE}
                  exit={BLUR_SWAP_EXIT}
                  transition={BLUR_SWAP_TRANSITION}
                  className="flex items-center justify-between py-2"
                >
                  <div className="flex items-center gap-2 text-[12px]">
                    <span className="flex h-5 w-5 items-center justify-center rounded-full border border-black/[0.12] dark:border-white/[0.15]">
                      <Check className="h-3 w-3" strokeWidth={1.5} />
                    </span>
                    <div className="flex flex-col">
                      <span className="font-medium text-neutral-900 dark:text-neutral-100">
                        已局部否决并锁定人工权威
                      </span>
                      <span className="font-mono text-[10.5px] tabular-nums text-neutral-500 dark:text-neutral-400">
                        级联标黄 {outcome.staled_node_ids.length} 个下游节点
                        {outcome.global_redline_created ? " · 已升格本项目全局红线" : ""}
                      </span>
                    </div>
                  </div>
                  <span className="font-mono text-[10px] tabular-nums text-neutral-400">
                    r{outcome.topic_revision}
                  </span>
                </motion.div>
              ) : (
                <motion.form
                  key="form"
                  initial={{ opacity: 0.9 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  onSubmit={(e) => void handleSubmit(e)}
                  className="flex flex-col gap-2.5"
                >
                  {/* Header */}
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0 flex-1 border-l-2 border-rose-800/80 pl-2 dark:border-rose-400/75">
                      <div className="flex items-center gap-1.5">
                        <Ban
                          className="h-3 w-3 shrink-0 text-rose-800 dark:text-rose-400"
                          strokeWidth={1.5}
                        />
                        <span className="font-mono text-[9.5px] font-medium uppercase tracking-wider text-neutral-500 dark:text-neutral-400">
                          局部否决 · {nodeKindCode(node.kind)}
                        </span>
                        {downstreamCount > 0 && (
                          <span className="flex items-center gap-1 font-mono text-[9.5px] tabular-nums text-amber-700 dark:text-amber-400">
                            <AlertTriangle className="h-2.5 w-2.5" strokeWidth={1.5} />
                            将标黄 {downstreamCount} 个下游
                          </span>
                        )}
                      </div>
                      <div className="mt-0.5 flex items-center gap-1.5">
                        <p className="truncate text-[12px] font-medium text-neutral-900 dark:text-neutral-100">
                          {display?.title ?? node.title}
                        </p>
                        {display?.isTranslated && (
                          <span
                            title={`已译 · 原文: ${node.title}`}
                            className="shrink-0 rounded border border-black/[0.09] px-1 py-[0.5px] font-mono text-[8.5px] leading-none text-neutral-400 dark:border-white/[0.11] dark:text-neutral-500"
                          >
                            译
                          </span>
                        )}
                      </div>
                      {display?.verdictReason && (
                        <p className="mt-0.5 truncate font-mono text-[10px] text-neutral-500 dark:text-neutral-400">
                          {node.status === "rejected"
                            ? `当前否决理由: ${display.verdictReason}`
                            : `当前备注: ${display.verdictReason}`}
                        </p>
                      )}
                    </div>
                    <button
                      type="button"
                      disabled={submitting}
                      onClick={requestClose}
                      aria-label="关闭否决面板"
                      className="rounded p-1 text-neutral-400 transition-colors hover:bg-black/[0.05] hover:text-neutral-900 disabled:opacity-40 dark:hover:bg-white/[0.06] dark:hover:text-neutral-100"
                    >
                      <X className="h-3.5 w-3.5" strokeWidth={1.5} />
                    </button>
                  </div>

                  {/* Single focused reason input */}
                  <div className="flex flex-col gap-1">
                    <input
                      ref={inputRef}
                      type="text"
                      value={reason}
                      onChange={(e) => {
                        reasonDirtyRef.current = true;
                        setReason(e.target.value);
                        if (error) setError(null);
                      }}
                      placeholder="输入否决原因（按 Enter 提交，兄弟节点保持完好）"
                      className="h-8 w-full rounded-md border border-black/[0.12] bg-white/75 px-2.5 text-[12px] text-neutral-900 outline-none transition-colors placeholder:text-neutral-400 focus:border-neutral-900 dark:border-white/[0.14] dark:bg-black/30 dark:text-neutral-100 dark:placeholder:text-neutral-500 dark:focus:border-neutral-200"
                    />
                    {error && (
                      <span className="text-[11px] text-rose-800 dark:text-rose-400">{error}</span>
                    )}
                  </div>

                  {/* Footer controls */}
                  <div className="flex items-center justify-between gap-2 pt-0.5">
                    {node.kind !== "red_line" ? (
                      <label className="flex cursor-pointer items-center gap-2 select-none text-[11.5px] text-neutral-600 dark:text-neutral-300">
                        <input
                          type="checkbox"
                          checked={promoteGlobal}
                          onChange={(e) => setPromoteGlobal(e.target.checked)}
                          className="h-3.5 w-3.5 rounded border-black/25 accent-neutral-900 dark:border-white/25 dark:accent-neutral-100"
                        />
                        <span>同时升格为本项目全局红线</span>
                      </label>
                    ) : (
                      <span className="font-mono text-[10.5px] text-neutral-400 dark:text-neutral-500">
                        撤销红线将刷新本工作区活跃简报
                      </span>
                    )}

                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={requestClose}
                        disabled={submitting}
                        className="h-7 rounded-md px-2.5 text-[11.5px] text-neutral-600 transition-colors hover:bg-black/[0.05] dark:text-neutral-400 dark:hover:bg-white/[0.06]"
                      >
                        取消
                      </button>
                      <button
                        type="submit"
                        disabled={submitting}
                        className="flex h-7 items-center gap-1.5 rounded-md bg-neutral-900 px-3 text-[11.5px] font-medium text-white transition-all hover:bg-neutral-800 active:scale-[0.97] disabled:opacity-50 dark:bg-neutral-100 dark:text-neutral-950 dark:hover:bg-neutral-200"
                      >
                        <span>{submitting ? "提交中…" : "确认否决"}</span>
                        <kbd className="font-mono text-[9.5px] opacity-65">↵</kbd>
                      </button>
                    </div>
                  </div>
                </motion.form>
              )}
            </AnimatePresence>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
