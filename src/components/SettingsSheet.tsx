import NumberFlow from "@number-flow/react";
import {
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Eye,
  EyeOff,
  ExternalLink,
  RefreshCw,
  ShieldCheck,
  X,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import { SPRING_SHEET, SPRING_SNAPPY } from "../lib/motion";
import { copyTextToClipboard, formatError } from "../lib/utils";
import {
  REDACTED_SECRET_SENTINEL,
  type AppSettings,
  type DistillerProvider,
  type IntegrationItem,
  type IntegrationsStatus,
  type McpToolTarget,
  type ProxyTelemetry,
  type SawtoothConfig,
} from "../types";

interface SettingsSheetProps {
  open: boolean;
  settings: AppSettings;
  sawtoothConfig: SawtoothConfig;
  proxyTelemetry: ProxyTelemetry;
  accessibilityGranted: boolean;
  onClose: () => void;
  onSettingsUpdated: (next: AppSettings) => void;
  onSawtoothUpdated: (next: SawtoothConfig) => void;
  onProxyStatusChanged: (running: boolean, bindAddr: string) => void;
  onAccessibilityChanged: (granted: boolean) => void;
}

type SettingsTab = "integrations" | "proxy" | "handoff" | "distiller";

const TABS: Array<{ id: SettingsTab; label: string }> = [
  { id: "integrations", label: "接入配置" },
  { id: "proxy", label: "锯齿代理" },
  { id: "handoff", label: "无损交接" },
  { id: "distiller", label: "异步提炼" },
];

const PROVIDER_DEFAULTS: Record<DistillerProvider, { label: string; baseUrl: string; model: string }> = {
  open_ai_compatible: {
    label: "OpenAI 兼容",
    baseUrl: "https://api.openai.com/v1",
    model: "gpt-4o-mini",
  },
  gemini: {
    label: "Gemini",
    baseUrl: "https://generativelanguage.googleapis.com/v1beta",
    model: "gemini-2.5-flash",
  },
  ollama: {
    label: "Ollama (本地)",
    baseUrl: "http://127.0.0.1:11434",
    model: "qwen2.5:7b",
  },
};

function HairlineToggle({
  checked,
  disabled,
  onChange,
  label,
}: {
  checked: boolean;
  disabled?: boolean;
  onChange: (next: boolean) => void;
  label: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={`relative inline-flex h-[18px] w-[32px] shrink-0 items-center rounded-full border transition-colors disabled:opacity-45 ${
        checked
          ? "border-neutral-900 bg-neutral-900 dark:border-neutral-100 dark:bg-neutral-100"
          : "border-black/[0.15] bg-black/[0.08] dark:border-white/[0.16] dark:bg-white/[0.10]"
      }`}
    >
      <motion.span
        layout
        transition={SPRING_SNAPPY}
        className={`h-[12px] w-[12px] rounded-full ${
          checked
            ? "ml-[16px] bg-white dark:bg-neutral-950"
            : "ml-[2px] bg-white dark:bg-neutral-300"
        }`}
      />
    </button>
  );
}

export function SettingsSheet({
  open,
  settings,
  sawtoothConfig,
  proxyTelemetry,
  accessibilityGranted,
  onClose,
  onSettingsUpdated,
  onSawtoothUpdated,
  onProxyStatusChanged,
  onAccessibilityChanged,
}: SettingsSheetProps) {
  const [tab, setTab] = useState<SettingsTab>("integrations");

  // Integrations state
  const [integrations, setIntegrations] = useState<IntegrationsStatus | null>(null);
  const [loadingIntegrations, setLoadingIntegrations] = useState(false);
  const [expandedSnippetId, setExpandedSnippetId] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const copiedTimerRef = useRef<number | null>(null);
  const [togglingId, setTogglingId] = useState<string | null>(null);
  const [writeNote, setWriteNote] = useState<string | null>(null);

  // Editable drafts synced strictly when sheet opens (`false -> true`) so live background
  // telemetry updates or save callbacks never erase feedback or clobber unsaved edits.
  const wasOpenRef = useRef(false);
  const [draftSettings, setDraftSettings] = useState<AppSettings>(settings);
  const [draftSawtooth, setDraftSawtooth] = useState<SawtoothConfig>(sawtoothConfig);
  const [portInput, setPortInput] = useState<string>(String(settings.proxy_port));

  // Preserve `[REDACTED]` sentinel unless user explicitly types a new key or clears it
  const [hasStoredApiKey, setHasStoredApiKey] = useState<boolean>(
    settings.distiller.api_key === REDACTED_SECRET_SENTINEL || Boolean(settings.distiller.api_key),
  );
  const [apiKeyDraft, setApiKeyDraft] = useState<string>("");
  const [apiKeyDirty, setApiKeyDirty] = useState<boolean>(false);
  const [showApiKey, setShowApiKey] = useState<boolean>(false);

  const [saving, setSaving] = useState(false);
  const [proxyBusy, setProxyBusy] = useState(false);
  const [feedback, setFeedback] = useState<{ kind: "ok" | "err"; text: string } | null>(null);

  const refreshIntegrations = useCallback(async () => {
    setLoadingIntegrations(true);
    try {
      const res = await api.detectIntegrations();
      setIntegrations(res);
    } catch (err) {
      setFeedback({
        kind: "err",
        text: formatError(err, "检测本地接入状态失败"),
      });
    } finally {
      setLoadingIntegrations(false);
    }
  }, []);

  useEffect(() => {
    const justOpened = open && !wasOpenRef.current;
    wasOpenRef.current = open;
    if (!justOpened) return;

    setDraftSettings(structuredClone(settings));
    setDraftSawtooth(structuredClone(sawtoothConfig));
    setPortInput(String(settings.proxy_port));
    const hasKey =
      settings.distiller.api_key === REDACTED_SECRET_SENTINEL ||
      Boolean(settings.distiller.api_key?.trim());
    setHasStoredApiKey(hasKey);
    setApiKeyDraft("");
    setApiKeyDirty(false);
    setShowApiKey(false);
    setFeedback(null);
    setWriteNote(null);
    void refreshIntegrations();
  }, [open, refreshIntegrations, sawtoothConfig, settings]);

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

  useEffect(() => {
    return () => {
      if (copiedTimerRef.current !== null) {
        window.clearTimeout(copiedTimerRef.current);
      }
    };
  }, []);

  const handleCopySnippet = async (item: IntegrationItem) => {
    const ok = await copyTextToClipboard(item.preview_snippet);
    if (ok) {
      if (copiedTimerRef.current !== null) {
        window.clearTimeout(copiedTimerRef.current);
      }
      setCopiedId(item.id);
      copiedTimerRef.current = window.setTimeout(() => {
        setCopiedId((cur) => (cur === item.id ? null : cur));
        copiedTimerRef.current = null;
      }, 1_400);
    } else {
      setFeedback({ kind: "err", text: "剪贴板复制失败，请手动选中复制" });
    }
  };

  const handleToggleIntegration = async (item: IntegrationItem) => {
    if (togglingId) return;
    setTogglingId(item.id);
    setFeedback(null);
    setWriteNote(null);
    try {
      const enable = !item.configured;
      let res;
      if (item.id === "codex_profile") {
        res = await api.toggleCodexGraftProfile(enable);
      } else {
        const toolMap: Record<string, McpToolTarget> = {
          antigravity_mcp: "antigravity",
          codex_mcp: "codex",
          claude_mcp: "claude",
        };
        const tool = toolMap[item.id];
        if (!tool) throw new Error(`未知集成项: ${item.id}`);
        res = await api.toggleMcpIntegration(tool, enable);
      }
      setWriteNote(
        res.backup_path
          ? `${enable ? "已启用" : "已移除"} ${item.label} · 备份: ${res.backup_path}`
          : `${enable ? "已启用" : "已移除"} ${item.label}`,
      );
      await refreshIntegrations();
    } catch (err) {
      setFeedback({
        kind: "err",
        text: formatError(err, "写入配置失败"),
      });
    } finally {
      setTogglingId(null);
    }
  };

  const handleToggleProxyRuntime = async (enabled: boolean) => {
    if (proxyBusy) return;
    setProxyBusy(true);
    setFeedback(null);
    try {
      const status = await api.toggleProxy(enabled);
      onProxyStatusChanged(status.telemetry.running, status.telemetry.bind_addr);
      onSawtoothUpdated(status.config);
      setDraftSawtooth(status.config);
    } catch (err) {
      setFeedback({
        kind: "err",
        text: formatError(err, "切换代理状态失败"),
      });
    } finally {
      setProxyBusy(false);
    }
  };

  const parseValidatedPort = (): number | null => {
    const trimmed = portInput.trim();
    if (!/^\d+$/.test(trimmed)) return null;
    const parsed = Number.parseInt(trimmed, 10);
    if (!Number.isInteger(parsed) || parsed < 1 || parsed > 65_535) return null;
    return parsed;
  };

  const buildSettingsPayload = (validatedPort: number): AppSettings => {
    let resolvedApiKey: string | null;
    if (apiKeyDirty) {
      resolvedApiKey = apiKeyDraft.trim() ? apiKeyDraft.trim() : null;
    } else if (hasStoredApiKey) {
      resolvedApiKey = REDACTED_SECRET_SENTINEL;
    } else {
      resolvedApiKey = null;
    }

    return {
      ...draftSettings,
      proxy_port: validatedPort,
      distiller: {
        ...draftSettings.distiller,
        api_key: resolvedApiKey,
      },
    };
  };

  const handleSaveProxyTab = async () => {
    if (saving) return;
    const validatedPort = parseValidatedPort();
    if (validatedPort === null) {
      setFeedback({ kind: "err", text: "本地监听端口必须是 1–65535 之间的整数" });
      return;
    }

    setSaving(true);
    setFeedback(null);
    try {
      // 1. Save AppSettings first (resolves custom upstream URLs & proxy port cleanly).
      const savedSettings = await api.updateSettings(buildSettingsPayload(validatedPort));
      onSettingsUpdated(savedSettings);
      setDraftSettings(savedSettings);
      setPortInput(String(savedSettings.proxy_port));
      const stillHasKey =
        savedSettings.distiller.api_key === REDACTED_SECRET_SENTINEL ||
        Boolean(savedSettings.distiller.api_key?.trim());
      setHasStoredApiKey(stillHasKey);
      setApiKeyDraft("");
      setApiKeyDirty(false);

      // 2. Read back resolved proxy upstream config before updating Sawtooth parameters so
      // clearing custom_*_upstream_url is never overwritten by a stale client draft URL.
      const freshProxy = await api.getProxyStatus();
      const savedSawtooth = await api.updateSawtoothConfig({
        ...freshProxy.config,
        enabled: draftSawtooth.enabled,
        fold_threshold_tokens: draftSawtooth.fold_threshold_tokens,
        keep_recent_turns: draftSawtooth.keep_recent_turns,
        brief_token_budget: draftSawtooth.brief_token_budget,
      });
      onSawtoothUpdated(savedSawtooth);
      onProxyStatusChanged(freshProxy.telemetry.running, freshProxy.telemetry.bind_addr);
      setDraftSawtooth(savedSawtooth);
      setFeedback({ kind: "ok", text: "锯齿代理配置已保存并热生效" });
    } catch (err) {
      setFeedback({
        kind: "err",
        text: formatError(err, "保存代理配置失败"),
      });
    } finally {
      setSaving(false);
    }
  };

  const handleSaveSettingsOnly = async (successText: string) => {
    if (saving) return;
    const validatedPort = parseValidatedPort() ?? draftSettings.proxy_port;
    setSaving(true);
    setFeedback(null);
    try {
      const saved = await api.updateSettings(buildSettingsPayload(validatedPort));
      onSettingsUpdated(saved);
      setDraftSettings(saved);
      setPortInput(String(saved.proxy_port));
      const stillHasKey =
        saved.distiller.api_key === REDACTED_SECRET_SENTINEL ||
        Boolean(saved.distiller.api_key?.trim());
      setHasStoredApiKey(stillHasKey);
      setApiKeyDraft("");
      setApiKeyDirty(false);
      setFeedback({ kind: "ok", text: successText });
    } catch (err) {
      setFeedback({
        kind: "err",
        text: formatError(err, "保存设置失败"),
      });
    } finally {
      setSaving(false);
    }
  };

  const handleOpenAccessibility = async () => {
    setFeedback(null);
    try {
      await api.openAccessibilitySettings();
    } catch (err) {
      setFeedback({
        kind: "err",
        text: formatError(err, "无法打开系统辅助功能设置"),
      });
    }
  };

  const handleRefreshAccessibility = async () => {
    try {
      const granted = await api.checkAccessibilityPermission();
      onAccessibilityChanged(granted);
    } catch {
      // ignore
    }
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          key="settings-backdrop"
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
            key="settings-panel"
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={SPRING_SHEET}
            className="graft-elevated-surface flex h-full w-full max-w-[432px] flex-col border-l border-black/[0.10] dark:border-white/[0.12]"
          >
            {/* Header */}
            <header className="flex h-[40px] shrink-0 items-center justify-between border-b border-black/[0.08] px-3.5 dark:border-white/[0.10]">
              <span className="text-[12.5px] font-medium tracking-tight">Graft 设置</span>
              <button
                type="button"
                onClick={onClose}
                aria-label="关闭设置"
                className="flex h-6 w-6 items-center justify-center rounded text-neutral-500 transition-colors hover:bg-black/[0.05] hover:text-neutral-900 dark:text-neutral-400 dark:hover:bg-white/[0.06] dark:hover:text-neutral-100"
              >
                <X className="h-3.5 w-3.5" strokeWidth={1.5} />
              </button>
            </header>

            {/* Segmented Tab Bar */}
            <div className="flex shrink-0 items-center gap-0.5 border-b border-black/[0.08] px-2.5 py-1.5 dark:border-white/[0.10]">
              {TABS.map((t) => {
                const active = tab === t.id;
                return (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => {
                      setTab(t.id);
                      setFeedback(null);
                    }}
                    className={`relative flex-1 rounded-md py-1 text-[11.5px] transition-colors ${
                      active
                        ? "font-medium text-[#111113] dark:text-[#F5F5F7]"
                        : "text-neutral-500 hover:text-neutral-800 dark:text-neutral-400 dark:hover:text-neutral-200"
                    }`}
                  >
                    {active && (
                      <motion.span
                        layoutId="settings-tab-indicator"
                        transition={SPRING_SNAPPY}
                        className="absolute inset-0 rounded-md bg-black/[0.07] dark:bg-white/[0.09]"
                      />
                    )}
                    <span className="relative z-10">{t.label}</span>
                  </button>
                );
              })}
            </div>

            {/* Inline Feedback Banner */}
            {feedback && (
              <div
                className={`shrink-0 border-b px-3.5 py-1.5 text-[11px] ${
                  feedback.kind === "err"
                    ? "border-rose-800/20 text-rose-800 dark:border-rose-400/25 dark:text-rose-300"
                    : "border-black/[0.08] text-neutral-700 dark:border-white/[0.10] dark:text-neutral-300"
                }`}
              >
                {feedback.text}
              </div>
            )}

            {/* Tab Content */}
            <div className="graft-scroll flex-1 overflow-y-auto px-3.5 py-3">
              {/* ============================================================ */}
              {/* TAB 1: INTEGRATIONS                                          */}
              {/* ============================================================ */}
              {tab === "integrations" && (
                <div className="flex flex-col gap-3">
                  <div className="flex items-center justify-between">
                    <div className="min-w-0 flex-1">
                      <div className="text-[11.5px] font-medium">本地工具安全接入</div>
                      <div className="mt-0.5 truncate font-mono text-[10px] text-neutral-500 dark:text-neutral-400">
                        graft-mcp: {integrations?.mcp_binary_found ? integrations.mcp_binary_path : "未找到二进制"}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => void refreshIntegrations()}
                      disabled={loadingIntegrations}
                      className="flex h-6 items-center gap-1 rounded border border-black/[0.09] px-2 text-[10.5px] text-neutral-600 transition-colors hover:bg-black/[0.04] dark:border-white/[0.11] dark:text-neutral-300 dark:hover:bg-white/[0.05]"
                    >
                      <RefreshCw
                        className={`h-3 w-3 ${loadingIntegrations ? "animate-spin" : ""}`}
                        strokeWidth={1.5}
                      />
                      <span>刷新</span>
                    </button>
                  </div>

                  {/* Codex zero-mutation safety callout */}
                  <div className="border-l-2 border-neutral-800/70 pl-2.5 text-[11px] leading-relaxed text-neutral-600 dark:border-neutral-300/70 dark:text-neutral-400">
                    Codex 隔离模式仅写入独立 <code className="font-mono">[profiles.graft]</code>，绝不改动原有{" "}
                    <code className="font-mono">custom</code> 等默认 provider；每次写入自动生成时间戳{" "}
                    <code className="font-mono">.bak</code> 备份并保留软链接。
                    {integrations?.codex_upstream?.base_url && (
                      <div className="mt-1 font-mono text-[10px] text-neutral-500">
                        已检测 Codex 上游 ({integrations.codex_upstream.active_provider}):{" "}
                        {integrations.codex_upstream.base_url}
                      </div>
                    )}
                  </div>

                  {writeNote && (
                    <div className="rounded-md border border-black/[0.09] px-2.5 py-1.5 font-mono text-[10px] text-neutral-600 dark:border-white/[0.11] dark:text-neutral-300">
                      {writeNote}
                    </div>
                  )}

                  {/* Integration List */}
                  <div className="flex flex-col divide-y divide-black/[0.08] border-y border-black/[0.08] dark:divide-white/[0.10] dark:border-white/[0.10]">
                    {(integrations?.items ?? []).map((item) => {
                      const snippetOpen = expandedSnippetId === item.id;
                      const busy = togglingId === item.id;
                      return (
                        <div key={item.id} className="flex flex-col py-2.5">
                          <div className="flex items-start justify-between gap-2">
                            <div className="min-w-0 flex-1">
                              <div className="flex items-center gap-1.5">
                                <span
                                  className={`h-[6px] w-[6px] shrink-0 rounded-full ${
                                    item.configured
                                      ? "bg-neutral-900 dark:bg-neutral-100"
                                      : "border border-neutral-400 dark:border-neutral-500"
                                  }`}
                                />
                                <span className="truncate text-[12px] font-medium">
                                  {item.label}
                                </span>
                              </div>
                              <div className="mt-0.5 flex items-center gap-2 font-mono text-[10px] text-neutral-500 dark:text-neutral-400">
                                <span>{item.installed ? "已检测本机" : "未检测到目录"}</span>
                                <span>·</span>
                                <span className="truncate">{item.config_path}</span>
                              </div>
                              {item.error && (
                                <div className="mt-0.5 text-[10.5px] text-rose-800 dark:text-rose-400">
                                  {item.error}
                                </div>
                              )}
                            </div>

                            <button
                              type="button"
                              disabled={busy}
                              onClick={() => void handleToggleIntegration(item)}
                              className={`h-7 shrink-0 rounded-md px-2.5 text-[11px] font-medium transition-all active:scale-[0.97] disabled:opacity-45 ${
                                item.configured
                                  ? "border border-black/[0.12] text-neutral-700 hover:bg-black/[0.05] dark:border-white/[0.14] dark:text-neutral-300 dark:hover:bg-white/[0.06]"
                                  : "bg-neutral-900 text-white hover:bg-neutral-800 dark:bg-neutral-100 dark:text-neutral-950 dark:hover:bg-neutral-200"
                              }`}
                            >
                              {busy ? "写入中…" : item.configured ? "移除" : "启用"}
                            </button>
                          </div>

                          {/* Expandable Raw Config Snippet Preview */}
                          <div className="mt-1.5 flex items-center justify-between">
                            <button
                              type="button"
                              onClick={() =>
                                setExpandedSnippetId(snippetOpen ? null : item.id)
                              }
                              className="inline-flex items-center gap-1 font-mono text-[10px] text-neutral-500 transition-colors hover:text-neutral-900 dark:text-neutral-400 dark:hover:text-neutral-100"
                            >
                              {snippetOpen ? (
                                <ChevronDown className="h-3 w-3" strokeWidth={1.5} />
                              ) : (
                                <ChevronRight className="h-3 w-3" strokeWidth={1.5} />
                              )}
                              <span>{snippetOpen ? "收起配置片段" : "预览配置片段"}</span>
                            </button>

                            {snippetOpen && (
                              <button
                                type="button"
                                onClick={() => void handleCopySnippet(item)}
                                className="inline-flex items-center gap-1 font-mono text-[10px] text-neutral-500 hover:text-neutral-900 dark:text-neutral-400 dark:hover:text-neutral-100"
                              >
                                {copiedId === item.id ? (
                                  <Check className="h-3 w-3" strokeWidth={1.5} />
                                ) : (
                                  <Copy className="h-3 w-3" strokeWidth={1.5} />
                                )}
                                <span>{copiedId === item.id ? "已复制" : "复制片段"}</span>
                              </button>
                            )}
                          </div>

                          {snippetOpen && (
                            <pre className="mt-1.5 overflow-x-auto rounded-md border border-black/[0.08] bg-black/[0.03] p-2 font-mono text-[10px] leading-relaxed text-neutral-700 dark:border-white/[0.10] dark:bg-white/[0.03] dark:text-neutral-300">
                              {item.preview_snippet || "# 暂无可预览片段"}
                            </pre>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* ============================================================ */}
              {/* TAB 2: SAWTOOTH PROXY                                        */}
              {/* ============================================================ */}
              {tab === "proxy" && (
                <div className="flex flex-col gap-3.5">
                  <div className="flex items-center justify-between border-b border-black/[0.08] pb-3 dark:border-white/[0.10]">
                    <div>
                      <div className="text-[12px] font-medium">本地锯齿代理服务</div>
                      <div className="mt-0.5 font-mono text-[10.5px] tabular-nums text-neutral-500 dark:text-neutral-400">
                        {proxyTelemetry.running ? "运行中" : "已停止"} · {proxyTelemetry.bind_addr}
                      </div>
                    </div>
                    <HairlineToggle
                      checked={proxyTelemetry.running}
                      disabled={proxyBusy}
                      onChange={(next) => void handleToggleProxyRuntime(next)}
                      label="启停锯齿代理"
                    />
                  </div>

                  <div className="flex items-center justify-between">
                    <div>
                      <div className="text-[12px] font-medium">启用锯齿上下文折叠</div>
                      <div className="text-[10.5px] text-neutral-500 dark:text-neutral-400">
                        关闭时仅作为 100% 字节原样透传代理
                      </div>
                    </div>
                    <HairlineToggle
                      checked={draftSawtooth.enabled}
                      onChange={(enabled) =>
                        setDraftSawtooth((prev) => ({ ...prev, enabled }))
                      }
                      label="启用锯齿重写"
                    />
                  </div>

                  {/* Fold threshold slider (20k..120k) */}
                  <div className="flex flex-col gap-1.5">
                    <div className="flex items-center justify-between text-[11.5px]">
                      <span>折叠触发阈值</span>
                      <span className="font-mono text-[11.5px] font-medium tabular-nums">
                        <NumberFlow
                          value={Math.round(draftSawtooth.fold_threshold_tokens / 1_000)}
                          suffix="k tok"
                        />
                      </span>
                    </div>
                    <input
                      type="range"
                      min={20_000}
                      max={120_000}
                      step={5_000}
                      value={draftSawtooth.fold_threshold_tokens}
                      onChange={(e) =>
                        setDraftSawtooth((prev) => ({
                          ...prev,
                          fold_threshold_tokens: Number(e.target.value),
                        }))
                      }
                      className="graft-slider w-full"
                    />
                    <div className="flex justify-between font-mono text-[9.5px] tabular-nums text-neutral-400">
                      <span>20k</span>
                      <span>45k (推荐)</span>
                      <span>120k</span>
                    </div>
                  </div>

                  {/* keep_recent_turns (2..12) */}
                  <div className="flex flex-col gap-1.5">
                    <div className="flex items-center justify-between text-[11.5px]">
                      <span>保留最近原子轮次 (keep_recent_turns)</span>
                      <span className="font-mono text-[11.5px] font-medium tabular-nums">
                        <NumberFlow value={draftSawtooth.keep_recent_turns} suffix=" 轮" />
                      </span>
                    </div>
                    <input
                      type="range"
                      min={2}
                      max={12}
                      step={1}
                      value={draftSawtooth.keep_recent_turns}
                      onChange={(e) =>
                        setDraftSawtooth((prev) => ({
                          ...prev,
                          keep_recent_turns: Number(e.target.value),
                        }))
                      }
                      className="graft-slider w-full"
                    />
                  </div>

                  {/* Port & Bloat Threshold */}
                  <div className="grid grid-cols-2 gap-2.5">
                    <label className="flex flex-col gap-1 text-[11px] text-neutral-600 dark:text-neutral-300">
                      <span>本地监听端口</span>
                      <input
                        type="text"
                        inputMode="numeric"
                        value={portInput}
                        onChange={(e) => setPortInput(e.target.value.replace(/[^\d]/g, ""))}
                        placeholder="7788"
                        className="h-8 rounded-md border border-black/[0.11] bg-white/75 px-2.5 font-mono text-[11.5px] tabular-nums outline-none focus:border-neutral-900 dark:border-white/[0.14] dark:bg-black/30 dark:focus:border-neutral-200"
                      />
                    </label>

                    <label className="flex flex-col gap-1 text-[11px] text-neutral-600 dark:text-neutral-300">
                      <span>膨胀琥珀告警 ({Math.round(draftSettings.bloat_threshold * 100)}%)</span>
                      <input
                        type="range"
                        min={20}
                        max={85}
                        step={5}
                        value={Math.round(draftSettings.bloat_threshold * 100)}
                        onChange={(e) =>
                          setDraftSettings((prev) => ({
                            ...prev,
                            bloat_threshold: Number(e.target.value) / 100,
                          }))
                        }
                        className="graft-slider mt-3 w-full"
                      />
                    </label>
                  </div>

                  <div className="flex items-center justify-between">
                    <span className="text-[11.5px]">启动应用时自动运行本地代理</span>
                    <HairlineToggle
                      checked={draftSettings.proxy_auto_start}
                      onChange={(proxy_auto_start) =>
                        setDraftSettings((prev) => ({ ...prev, proxy_auto_start }))
                      }
                      label="自动启动代理"
                    />
                  </div>

                  {/* Custom Upstream URLs */}
                  <div className="flex flex-col gap-2 border-t border-black/[0.08] pt-3 dark:border-white/[0.10]">
                    <label className="flex flex-col gap-1 text-[11px] text-neutral-600 dark:text-neutral-300">
                      <span>自定义 OpenAI 上游 URL（留空则自动探测 Codex 配置）</span>
                      <input
                        type="url"
                        value={draftSettings.custom_openai_upstream_url ?? ""}
                        onChange={(e) =>
                          setDraftSettings((prev) => ({
                            ...prev,
                            custom_openai_upstream_url: e.target.value || null,
                          }))
                        }
                        placeholder={
                          integrations?.codex_upstream?.base_url ?? "https://api.openai.com"
                        }
                        className="h-8 rounded-md border border-black/[0.11] bg-white/75 px-2.5 font-mono text-[11px] outline-none focus:border-neutral-900 dark:border-white/[0.14] dark:bg-black/30 dark:focus:border-neutral-200"
                      />
                    </label>

                    <label className="flex flex-col gap-1 text-[11px] text-neutral-600 dark:text-neutral-300">
                      <span>自定义 Anthropic 上游 URL（可选）</span>
                      <input
                        type="url"
                        value={draftSettings.custom_anthropic_upstream_url ?? ""}
                        onChange={(e) =>
                          setDraftSettings((prev) => ({
                            ...prev,
                            custom_anthropic_upstream_url: e.target.value || null,
                          }))
                        }
                        placeholder="https://api.anthropic.com"
                        className="h-8 rounded-md border border-black/[0.11] bg-white/75 px-2.5 font-mono text-[11px] outline-none focus:border-neutral-900 dark:border-white/[0.14] dark:bg-black/30 dark:focus:border-neutral-200"
                      />
                    </label>
                  </div>

                  <button
                    type="button"
                    disabled={saving}
                    onClick={() => void handleSaveProxyTab()}
                    className="mt-1 h-8 rounded-md bg-neutral-900 text-[12px] font-medium text-white transition-all hover:bg-neutral-800 active:scale-[0.98] disabled:opacity-50 dark:bg-neutral-100 dark:text-neutral-950 dark:hover:bg-neutral-200"
                  >
                    {saving ? "保存中…" : "保存并应用代理配置"}
                  </button>
                </div>
              )}

              {/* ============================================================ */}
              {/* TAB 3: ANTIGRAVITY HANDOFF                                   */}
              {/* ============================================================ */}
              {tab === "handoff" && (
                <div className="flex flex-col gap-3.5">
                  {/* Accessibility Status */}
                  <div className="flex flex-col gap-2 rounded-md border border-black/[0.09] p-2.5 dark:border-white/[0.11]">
                    <div className="flex items-center justify-between">
                      <span className="flex items-center gap-1.5 text-[12px] font-medium">
                        <ShieldCheck className="h-3.5 w-3.5 opacity-80" strokeWidth={1.5} />
                        <span>macOS 辅助功能权限</span>
                      </span>
                      <span
                        className={`font-mono text-[10.5px] ${
                          accessibilityGranted
                            ? "text-neutral-900 dark:text-neutral-100"
                            : "text-amber-700 dark:text-amber-400"
                        }`}
                      >
                        {accessibilityGranted ? "已授权 · 半自动 ⌘N+⌘V" : "未授权 · 剪贴板降级"}
                      </span>
                    </div>
                    <p className="text-[11px] leading-relaxed text-neutral-500 dark:text-neutral-400">
                      授权后 Graft 可在切至 Antigravity 后自动执行 ⌘N 新窗与 ⌘V 填入简报；未授权时自动安全降级为剪贴板复制 + 切窗提示。
                    </p>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => void handleOpenAccessibility()}
                        className="flex h-7 items-center gap-1 rounded-md bg-neutral-900 px-2.5 text-[11px] font-medium text-white transition-all hover:bg-neutral-800 active:scale-[0.97] dark:bg-neutral-100 dark:text-neutral-950 dark:hover:bg-neutral-200"
                      >
                        <span>打开系统授权</span>
                        <ExternalLink className="h-3 w-3" strokeWidth={1.5} />
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleRefreshAccessibility()}
                        className="flex h-7 items-center gap-1 rounded-md border border-black/[0.10] px-2.5 text-[11px] text-neutral-600 transition-colors hover:bg-black/[0.04] dark:border-white/[0.12] dark:text-neutral-300 dark:hover:bg-white/[0.05]"
                      >
                        <RefreshCw className="h-3 w-3" strokeWidth={1.5} />
                        <span>重新检测</span>
                      </button>
                    </div>
                  </div>

                  {/* Allowlisted Antigravity App Selector */}
                  <div className="flex flex-col gap-1.5">
                    <span className="text-[11.5px] font-medium">目标 Antigravity 应用（静态白名单）</span>
                    <div className="grid grid-cols-3 gap-1 rounded-md border border-black/[0.08] p-0.5 dark:border-white/[0.10]">
                      {(
                        [
                          { val: null, label: "自动检测" },
                          { val: "Antigravity", label: "Antigravity" },
                          { val: "Antigravity IDE", label: "Antigravity IDE" },
                        ] as const
                      ).map((opt) => {
                        const active = draftSettings.antigravity_app_name === opt.val;
                        return (
                          <button
                            key={opt.label}
                            type="button"
                            onClick={() =>
                              setDraftSettings((prev) => ({
                                ...prev,
                                antigravity_app_name: opt.val,
                              }))
                            }
                            className={`rounded py-1 text-[11px] transition-colors ${
                              active
                                ? "bg-neutral-900 font-medium text-white dark:bg-neutral-100 dark:text-neutral-950"
                                : "text-neutral-500 hover:text-neutral-900 dark:text-neutral-400 dark:hover:text-neutral-100"
                            }`}
                          >
                            {opt.label}
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {/* Auto send enter toggle */}
                  <div className="flex items-center justify-between border-y border-black/[0.08] py-2.5 dark:border-white/[0.10]">
                    <div className="pr-3">
                      <div className="text-[12px] font-medium">自动发送回车 (Return)</div>
                      <div className="mt-0.5 text-[10.5px] text-neutral-500 dark:text-neutral-400">
                        默认关闭：仅填入新窗口输入框并暂停，等待人工确认后发送
                      </div>
                    </div>
                    <HairlineToggle
                      checked={draftSettings.auto_send_enter}
                      onChange={(auto_send_enter) =>
                        setDraftSettings((prev) => ({ ...prev, auto_send_enter }))
                      }
                      label="自动发送回车"
                    />
                  </div>

                  {/* Default brief token budget */}
                  <div className="flex flex-col gap-1.5">
                    <span className="text-[11.5px] font-medium">默认简报 Token 预算</span>
                    <div className="grid grid-cols-3 gap-1 rounded-md border border-black/[0.08] p-0.5 dark:border-white/[0.10]">
                      {[800, 1_800, 3_200].map((b) => {
                        const active = draftSettings.default_brief_token_budget === b;
                        return (
                          <button
                            key={b}
                            type="button"
                            onClick={() =>
                              setDraftSettings((prev) => ({
                                ...prev,
                                default_brief_token_budget: b,
                              }))
                            }
                            className={`rounded py-1 font-mono text-[11px] tabular-nums transition-colors ${
                              active
                                ? "bg-neutral-900 font-medium text-white dark:bg-neutral-100 dark:text-neutral-950"
                                : "text-neutral-500 hover:text-neutral-900 dark:text-neutral-400 dark:hover:text-neutral-100"
                            }`}
                          >
                            {b} tok
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  <button
                    type="button"
                    disabled={saving}
                    onClick={() => void handleSaveSettingsOnly("无损交接配置已保存")}
                    className="mt-1 h-8 rounded-md bg-neutral-900 text-[12px] font-medium text-white transition-all hover:bg-neutral-800 active:scale-[0.98] disabled:opacity-50 dark:bg-neutral-100 dark:text-neutral-950 dark:hover:bg-neutral-200"
                  >
                    {saving ? "保存中…" : "保存交接设置"}
                  </button>
                </div>
              )}

              {/* ============================================================ */}
              {/* TAB 4: ASYNC DISTILLER                                       */}
              {/* ============================================================ */}
              {tab === "distiller" && (
                <div className="flex flex-col gap-3.5">
                  <div className="flex items-center justify-between border-b border-black/[0.08] pb-3 dark:border-white/[0.10]">
                    <div className="pr-3">
                      <div className="text-[12px] font-medium">启用后台防抖增量提炼</div>
                      <div className="mt-0.5 text-[10.5px] text-neutral-500 dark:text-neutral-400">
                        仅提炼最近 1–2 轮增量并标 <code className="font-mono">auto</code>；永不覆盖人类权威锁节点
                      </div>
                    </div>
                    <HairlineToggle
                      checked={draftSettings.distiller.enabled}
                      onChange={(enabled) =>
                        setDraftSettings((prev) => ({
                          ...prev,
                          distiller: { ...prev.distiller, enabled },
                        }))
                      }
                      label="启用异步提炼"
                    />
                  </div>

                  {/* Provider selector */}
                  <div className="flex flex-col gap-1.5">
                    <span className="text-[11.5px] font-medium">提炼模型提供商</span>
                    <div className="grid grid-cols-3 gap-1 rounded-md border border-black/[0.08] p-0.5 dark:border-white/[0.10]">
                      {(["open_ai_compatible", "gemini", "ollama"] as DistillerProvider[]).map(
                        (prov) => {
                          const active = draftSettings.distiller.provider === prov;
                          return (
                            <button
                              key={prov}
                              type="button"
                              onClick={() =>
                                setDraftSettings((prev) => ({
                                  ...prev,
                                  distiller: {
                                    ...prev.distiller,
                                    provider: prov,
                                    base_url: PROVIDER_DEFAULTS[prov].baseUrl,
                                    model: PROVIDER_DEFAULTS[prov].model,
                                  },
                                }))
                              }
                              className={`rounded py-1 text-[11px] transition-colors ${
                                active
                                  ? "bg-neutral-900 font-medium text-white dark:bg-neutral-100 dark:text-neutral-950"
                                  : "text-neutral-500 hover:text-neutral-900 dark:text-neutral-400 dark:hover:text-neutral-100"
                              }`}
                            >
                              {PROVIDER_DEFAULTS[prov].label}
                            </button>
                          );
                        },
                      )}
                    </div>
                  </div>

                  <label className="flex flex-col gap-1 text-[11px] text-neutral-600 dark:text-neutral-300">
                    <span>Base URL</span>
                    <input
                      type="url"
                      value={draftSettings.distiller.base_url}
                      onChange={(e) =>
                        setDraftSettings((prev) => ({
                          ...prev,
                          distiller: { ...prev.distiller, base_url: e.target.value },
                        }))
                      }
                      placeholder={PROVIDER_DEFAULTS[draftSettings.distiller.provider].baseUrl}
                      className="h-8 rounded-md border border-black/[0.11] bg-white/75 px-2.5 font-mono text-[11px] outline-none focus:border-neutral-900 dark:border-white/[0.14] dark:bg-black/30 dark:focus:border-neutral-200"
                    />
                  </label>

                  <label className="flex flex-col gap-1 text-[11px] text-neutral-600 dark:text-neutral-300">
                    <span>模型名称 (Model)</span>
                    <input
                      type="text"
                      value={draftSettings.distiller.model}
                      onChange={(e) =>
                        setDraftSettings((prev) => ({
                          ...prev,
                          distiller: { ...prev.distiller, model: e.target.value },
                        }))
                      }
                      placeholder={PROVIDER_DEFAULTS[draftSettings.distiller.provider].model}
                      className="h-8 rounded-md border border-black/[0.11] bg-white/75 px-2.5 font-mono text-[11px] outline-none focus:border-neutral-900 dark:border-white/[0.14] dark:bg-black/30 dark:focus:border-neutral-200"
                    />
                  </label>

                  {/* API Key input with safe [REDACTED] preservation */}
                  <div className="flex flex-col gap-1">
                    <div className="flex items-center justify-between text-[11px] text-neutral-600 dark:text-neutral-300">
                      <span>API Key {draftSettings.distiller.provider === "ollama" ? "(Ollama 可留空)" : ""}</span>
                      {hasStoredApiKey && !apiKeyDirty && (
                        <button
                          type="button"
                          onClick={() => {
                            setHasStoredApiKey(false);
                            setApiKeyDraft("");
                            setApiKeyDirty(true);
                          }}
                          className="font-mono text-[10px] text-rose-800 hover:underline dark:text-rose-400"
                        >
                          清除已存密钥
                        </button>
                      )}
                    </div>
                    <div className="relative flex items-center">
                      <input
                        type={showApiKey ? "text" : "password"}
                        value={apiKeyDirty ? apiKeyDraft : ""}
                        onChange={(e) => {
                          setApiKeyDirty(true);
                          setApiKeyDraft(e.target.value);
                        }}
                        placeholder={
                          hasStoredApiKey && !apiKeyDirty
                            ? `${REDACTED_SECRET_SENTINEL}（留空则保持原密钥不变）`
                            : "输入新的 API Key…"
                        }
                        className="h-8 w-full rounded-md border border-black/[0.11] bg-white/75 pr-8 pl-2.5 font-mono text-[11px] outline-none focus:border-neutral-900 dark:border-white/[0.14] dark:bg-black/30 dark:focus:border-neutral-200"
                      />
                      <button
                        type="button"
                        onClick={() => setShowApiKey((s) => !s)}
                        aria-label={showApiKey ? "隐藏密钥" : "显示密钥"}
                        className="absolute right-2 text-neutral-400 hover:text-neutral-800 dark:hover:text-neutral-200"
                      >
                        {showApiKey ? (
                          <EyeOff className="h-3.5 w-3.5" strokeWidth={1.5} />
                        ) : (
                          <Eye className="h-3.5 w-3.5" strokeWidth={1.5} />
                        )}
                      </button>
                    </div>
                  </div>

                  {/* Debounce interval */}
                  <label className="flex flex-col gap-1 text-[11px] text-neutral-600 dark:text-neutral-300">
                    <div className="flex items-center justify-between">
                      <span>防抖合并窗口 (debounce_ms)</span>
                      <span className="font-mono tabular-nums text-neutral-800 dark:text-neutral-200">
                        {draftSettings.distiller.debounce_ms} ms
                      </span>
                    </div>
                    <input
                      type="range"
                      min={1_000}
                      max={12_000}
                      step={500}
                      value={draftSettings.distiller.debounce_ms}
                      onChange={(e) =>
                        setDraftSettings((prev) => ({
                          ...prev,
                          distiller: {
                            ...prev.distiller,
                            debounce_ms: Number(e.target.value),
                          },
                        }))
                      }
                      className="graft-slider w-full"
                    />
                  </label>

                  <button
                    type="button"
                    disabled={saving}
                    onClick={() => void handleSaveSettingsOnly("异步提炼设置已保存并实时生效")}
                    className="mt-1 h-8 rounded-md bg-neutral-900 text-[12px] font-medium text-white transition-all hover:bg-neutral-800 active:scale-[0.98] disabled:opacity-50 dark:bg-neutral-100 dark:text-neutral-950 dark:hover:bg-neutral-200"
                  >
                    {saving ? "保存中…" : "保存提炼配置"}
                  </button>
                </div>
              )}
            </div>
          </motion.aside>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
