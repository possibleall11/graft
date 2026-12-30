import {
  REDACTED_SECRET_SENTINEL,
  type CliDistillerStatus,
  type DistillerConfig,
  type DistillerProvider,
  type Node,
  type NodeKind,
  type NodeStatus,
  type NodeTranslation,
  type SessionView,
  type ToolKind,
} from "../types";

export interface DisplayNodeText {
  title: string;
  detail: string;
  verdictReason: string | null;
  isTranslated: boolean;
}

/**
 * Resolves the display-layer text for a reasoning node using cached hash-fresh translations.
 * When `showOriginal` is true or no differing cached translation exists, returns canonical node fields.
 */
export function getDisplayNodeText(
  node: Node,
  translations: Record<string, NodeTranslation> | null | undefined,
  showOriginal: boolean,
): DisplayNodeText {
  if (showOriginal || !translations) {
    return {
      title: node.title,
      detail: node.detail,
      verdictReason: node.verdict_reason,
      isTranslated: false,
    };
  }

  const tr = translations[node.id];
  if (!tr) {
    return {
      title: node.title,
      detail: node.detail,
      verdictReason: node.verdict_reason,
      isTranslated: false,
    };
  }

  const title = tr.title.trim().length > 0 ? tr.title : node.title;
  const detail =
    node.detail.trim().length === 0
      ? ""
      : tr.detail.trim().length > 0
        ? tr.detail
        : node.detail;
  const verdictReason =
    node.verdict_reason && node.verdict_reason.trim().length > 0
      ? tr.verdict_reason && tr.verdict_reason.trim().length > 0
        ? tr.verdict_reason
        : node.verdict_reason
      : null;

  const isTranslated =
    title !== node.title ||
    detail !== node.detail ||
    verdictReason !== node.verdict_reason;

  return {
    title,
    detail,
    verdictReason,
    isTranslated,
  };
}

export function formatDisplayLanguageLabel(lang: string | null | undefined): string {
  const normalized = (lang ?? "").trim();
  if (!normalized) return "简体中文";
  const lower = normalized.toLowerCase();
  if (lower === "zh-cn" || lower === "zh-hans" || lower === "zh") return "简体中文";
  if (lower === "zh-tw" || lower === "zh-hk" || lower === "zh-hant") return "繁體中文";
  if (lower === "en" || lower.startsWith("en-")) return "English";
  if (lower === "ja" || lower.startsWith("ja-")) return "日本語";
  if (lower === "ko" || lower.startsWith("ko-")) return "한국어";
  return normalized;
}

export interface CompactTokenParts {
  value: number;
  suffix: string;
  fractionDigits: number;
}

/**
 * Splits a raw token count into a NumberFlow-friendly numeric value + compact suffix.
 * When `forceK` is true (e.g. during the lossless handoff roll `128.4k -> 1.4k`),
 * keeps the `k` suffix consistent so mechanical digits roll smoothly without unit jumps.
 */
export function toCompactTokenParts(tokens: number, forceK = false): CompactTokenParts {
  const safe = Number.isFinite(tokens) && tokens > 0 ? tokens : 0;
  if (forceK || safe >= 1_000) {
    return {
      value: Math.round((safe / 1_000) * 10) / 10,
      suffix: "k",
      fractionDigits: 1,
    };
  }
  return {
    value: Math.round(safe),
    suffix: "",
    fractionDigits: 0,
  };
}

export function formatCompactTokens(tokens: number): string {
  const safe = Number.isFinite(tokens) && tokens > 0 ? tokens : 0;
  if (safe >= 1_000_000) {
    return `${(safe / 1_000_000).toFixed(2)}m`;
  }
  if (safe >= 1_000) {
    return `${(safe / 1_000).toFixed(1)}k`;
  }
  return `${Math.round(safe)}`;
}

export function toolBadge(tool: ToolKind): string {
  switch (tool) {
    case "antigravity":
      return "AGY";
    case "codex":
      return "CDX";
    case "claude":
      return "CLD";
    case "human":
      return "HUM";
  }
}

export function toolLabel(tool: ToolKind): string {
  switch (tool) {
    case "antigravity":
      return "Antigravity";
    case "codex":
      return "Codex";
    case "claude":
      return "Claude Code";
    case "human":
      return "Human";
  }
}

export function nodeKindCode(kind: NodeKind): string {
  switch (kind) {
    case "goal":
      return "GOAL";
    case "premise":
      return "PREM";
    case "proposal":
      return "PROP";
    case "red_line":
      return "RED";
    case "gap":
      return "GAP";
  }
}

export function nodeKindLabel(kind: NodeKind): string {
  switch (kind) {
    case "goal":
      return "目标";
    case "premise":
      return "前提";
    case "proposal":
      return "方案";
    case "red_line":
      return "红线";
    case "gap":
      return "缺口";
  }
}

export function nodeStatusLabel(status: NodeStatus): string {
  switch (status) {
    case "proposed":
      return "待裁决";
    case "accepted":
      return "已采纳";
    case "rejected":
      return "已否决";
    case "stale":
      return "上游已变更";
    case "superseded":
      return "已替代";
    case "completed":
      return "已完成";
  }
}

/**
 * Selects the highest-priority live session for the active workspace/topic (or globally if
 * none match workspace yet), prioritizing active sessions on the active topic first.
 */
export function selectPrimarySession(
  sessions: SessionView[],
  activeWorkspaceId: string | null,
  activeTopicId?: string | null,
): SessionView | null {
  if (sessions.length === 0) return null;
  const topicScoped =
    activeWorkspaceId && activeTopicId
      ? sessions.filter(
          (s) => s.workspace_id === activeWorkspaceId && s.topic_id === activeTopicId,
        )
      : [];
  const wsScoped = activeWorkspaceId
    ? sessions.filter((s) => s.workspace_id === activeWorkspaceId)
    : sessions;
  const pool = topicScoped.length > 0 ? topicScoped : wsScoped.length > 0 ? wsScoped : sessions;

  const active = pool.filter((s) => s.is_active);
  const candidates = active.length > 0 ? active : pool;

  return [...candidates].sort((a, b) => {
    if (b.last_event_at !== a.last_event_at) {
      return b.last_event_at.localeCompare(a.last_event_at);
    }
    return b.input_tokens - a.input_tokens;
  })[0];
}

export function shortenPath(fullPath: string): string {
  const parts = fullPath.split("/").filter(Boolean);
  if (parts.length <= 2) return fullPath;
  return `…/${parts.slice(-2).join("/")}`;
}

/**
 * Computes whether a session currently breaches the live `bloatThreshold`,
 * avoiding stale `SessionView.status === "bloated"` after settings edits.
 */
export function isSessionBloated(
  session: { context_limit: number; usage_ratio: number } | null | undefined,
  bloatThreshold: number,
): boolean {
  if (!session || session.context_limit <= 0) return false;
  const threshold = Number.isFinite(bloatThreshold) && bloatThreshold > 0 ? bloatThreshold : 0.45;
  return session.usage_ratio >= threshold;
}

export function isCliDistillerProvider(provider: DistillerProvider): boolean {
  return provider === "gemini_cli" || provider === "agy_cli";
}

export function distillerShortLabel(provider: DistillerProvider): string {
  switch (provider) {
    case "gemini_cli":
      return "Gemini CLI";
    case "agy_cli":
      return "agy CLI";
    case "open_ai_compatible":
      return "OpenAI";
    case "gemini":
      return "Gemini API";
    case "ollama":
      return "Ollama";
  }
}

export function isDistillerConfigured(
  config: DistillerConfig | null | undefined,
  cliDistillers: CliDistillerStatus[] | null | undefined,
): boolean {
  if (!config || !config.enabled) return false;
  if (isCliDistillerProvider(config.provider)) {
    if (config.cli_path && config.cli_path.trim().length > 0) return true;
    return Boolean(
      cliDistillers?.some((item) => item.provider === config.provider && item.installed),
    );
  }
  if (config.provider === "ollama") {
    return config.base_url.trim().length > 0 && config.model.trim().length > 0;
  }
  const hasKey =
    config.api_key === REDACTED_SECRET_SENTINEL || Boolean(config.api_key?.trim());
  return hasKey && config.base_url.trim().length > 0 && config.model.trim().length > 0;
}

/**
 * Selects the best tracked coding-agent session eligible for 1-click backfill for the
 * active workspace/topic while strictly preserving workspace isolation:
 * 1. Prefer sessions belonging to `(activeWorkspaceId, activeTopicId)`
 * 2. Else prefer sessions belonging to `activeWorkspaceId`
 * 3. Fall back to unassigned sessions (`workspace_id === null`, e.g. Antigravity without cwd)
 * 4. Only pick from any workspace when `activeWorkspaceId` is null.
 */
export function selectBackfillSession(
  sessions: SessionView[],
  activeWorkspaceId: string | null,
  activeTopicId?: string | null,
): SessionView | null {
  const agentSessions = sessions.filter((s) => s.tool !== "human");
  if (agentSessions.length === 0) return null;

  let pool: SessionView[];
  if (activeWorkspaceId) {
    const topicScoped = activeTopicId
      ? agentSessions.filter(
          (s) => s.workspace_id === activeWorkspaceId && s.topic_id === activeTopicId,
        )
      : [];
    const wsScoped = agentSessions.filter((s) => s.workspace_id === activeWorkspaceId);
    pool =
      topicScoped.length > 0
        ? topicScoped
        : wsScoped.length > 0
          ? wsScoped
          : agentSessions.filter((s) => s.workspace_id === null);
  } else {
    pool = agentSessions;
  }

  if (pool.length === 0) return null;

  const active = pool.filter((s) => s.is_active);
  const candidates = active.length > 0 ? active : pool;
  return [...candidates].sort((a, b) => {
    if (b.last_event_at !== a.last_event_at) {
      return b.last_event_at.localeCompare(a.last_event_at);
    }
    return b.input_tokens - a.input_tokens;
  })[0];
}
