import NumberFlow from "@number-flow/react";
import {
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Eye,
  EyeOff,
  ExternalLink,
  Languages,
  RefreshCw,
  ShieldCheck,
  X,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import { formatDisplayLanguageLabel, isCliDistillerProvider } from "../lib/format";
import { SPRING_SHEET, SPRING_SNAPPY } from "../lib/motion";
import { copyTextToClipboard, formatError } from "../lib/utils";
import {
  REDACTED_SECRET_SENTINEL,
  type AppSettings,
  type CliDistillerStatus,
  type DistillerProvider,
  type IntegrationItem,
  type IntegrationsStatus,
  type McpToolTarget,
  type ProxyTelemetry,
  type SawtoothConfig,
} from "../types";

export type SettingsTab = "integrations" | "proxy" | "handoff" | "distiller";

interface SettingsSheetProps {
  open: boolean;
  initialTab?: SettingsTab;
  tabRequestNonce?: number;
  settings: AppSettings;
  sawtoothConfig: SawtoothConfig;
  proxyTelemetry: ProxyTelemetry;
  accessibilityGranted: boolean;
  cliDistillers: CliDistillerStatus[];
  resolvedDisplayLanguage: string;
  settingsWriteBusy?: boolean;
  saveSettings?: (payload: AppSettings) => Promise<AppSettings>;
  onClose: () => void;
  onSettingsUpdated: (next: AppSettings) => void;
  onSawtoothUpdated: (next: SawtoothConfig) => void;
  onProxyStatusChanged: (running: boolean, bindAddr: string) => void;
  onAccessibilityChanged: (granted: boolean) => void;
  onCliDistillersUpdated?: (next: CliDistillerStatus[]) => void;
}

const TABS: Array<{ id: SettingsTab; label: string }> = [
  { id: "integrations", label: "接入配置" },
  { id: "proxy", label: "锯齿代理" },
  { id: "handoff", label: "无损交接" },
  { id: "distiller", label: "异步提炼" },
];

const DISPLAY_LANGUAGE_OPTIONS: Array<{ value: string | null; label: string }> = [
  { value: null, label: "跟随系统 (自动)" },
  { value: "zh-CN", label: "简体中文" },
  { value: "zh-TW", label: "繁體中文" },
  { value: "en", label: "English" },
];

const CLI_PROVIDERS: Array<{
  id: "gemini_cli" | "agy_cli";
  label: string;
  badge: string;
  defaultInstallHint: string;
}> = [
  {
    id: "gemini_cli",
    label: "Gemini CLI",
    badge: "免 Key",
    defaultInstallHint: "npm i -g @google/gemini-cli",
  },
  {
    id: "agy_cli",
    label: "Antigravity CLI",
    badge: "免 Key",
    defaultInstallHint: "Install Antigravity CLI (~/.gemini/bin/agy)",
  },
];

const HTTP_PROVIDERS: Array<{
  id: "open_ai_compatible" | "gemini" | "ollama";
  label: string;
  baseUrl: string;
  model: string;
}> = [
  {
    id: "open_ai_compatible",
    label: "OpenAI 兼容",
    baseUrl: "https://api.openai.com/v1",
    model: "gpt-4o-mini",
  },
  {
    id: "gemini",
    label: "Gemini API",
    baseUrl: "https://generativelanguage.googleapis.com/v1beta",
    model: "gemini-2.5-flash",
  },
  {
    id: "ollama",
    label: "Ollama",
    baseUrl: "http://127.0.0.1:11434",
    model: "qwen2.5:7b",
  },
];

const HTTP_PROVIDER_DEFAULTS: Record<
  "open_ai_compatible" | "gemini" | "ollama",
  { baseUrl: string; model: string }
> = {
  open_ai_compatible: {
    baseUrl: "https://api.openai.com/v1",
    model: "gpt-4o-mini",
  },
  gemini: {
    baseUrl: "https://generativelanguage.googleapis.com/v1beta",
    model: "gemini-2.5-flash",
  },
  ollama: {
    baseUrl: "http://127.0.0.1:11434",
    model: "qwen2.5:7b",
  },
};

interface ProviderDraftCache {
  gemini_cli: { model: string; cli_path: string };
  agy_cli: { model: string; cli_path: string };
  open_ai_compatible: { base_url: string; model: string };
  gemini: { base_url: string; model: string };
  ollama: { base_url: string; model: string };
}

function buildInitialProviderDrafts(settings: AppSettings): ProviderDraftCache {
  const { distiller } = settings;
  return {
    gemini_cli: {
      model: distiller.provider === "gemini_cli" ? distiller.model : "",
      cli_path: distiller.provider === "gemini_cli" ? (distiller.cli_path ?? "") : "",
    },
    agy_cli: {
      model: distiller.provider === "agy_cli" ? distiller.model : "",
      cli_path: distiller.provider === "agy_cli" ? (distiller.cli_path ?? "") : "",
    },
    open_ai_compatible: {
      base_url:
        distiller.provider === "open_ai_compatible"
          ? distiller.base_url
          : HTTP_PROVIDER_DEFAULTS.open_ai_compatible.baseUrl,
      model:
        distiller.provider === "open_ai_compatible"
          ? distiller.model
          : HTTP_PROVIDER_DEFAULTS.open_ai_compatible.model,
    },
    gemini: {
      base_url:
        distiller.provider === "gemini"
          ? distiller.base_url
          : HTTP_PROVIDER_DEFAULTS.gemini.baseUrl,
      model:
        distiller.provider === "gemini"
          ? distiller.model
          : HTTP_PROVIDER_DEFAULTS.gemini.model,
    },
    ollama: {
      base_url:
        distiller.provider === "ollama"
          ? distiller.base_url
          : HTTP_PROVIDER_DEFAULTS.ollama.baseUrl,
      model:
        distiller.provider === "ollama"
          ? distiller.model
          : HTTP_PROVIDER_DEFAULTS.ollama.model,
    },
  };
}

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
  initialTab = "integrations",
  tabRequestNonce,
  settings,
  sawtoothConfig,
  proxyTelemetry,
  accessibilityGranted,
  cliDistillers,
  resolvedDisplayLanguage,
  settingsWriteBusy = false,
  saveSettings,
  onClose,
  onSettingsUpdated,
  onSawtoothUpdated,
  onProxyStatusChanged,
  onAccessibilityChanged,
  onCliDistillersUpdated,
}: SettingsSheetProps) {
  const [tab, setTab] = useState<SettingsTab>(initialTab);
  const lastTabNonceRef = useRef<number | undefined>(tabRequestNonce);

  // Integrations & local CLI distiller detection state
  const [integrations, setIntegrations] = useState<IntegrationsStatus | null>(null);
  const [loadingIntegrations, setLoadingIntegrations] = useState(false);
  const [cliStatuses, setCliStatuses] = useState<CliDistillerStatus[]>(cliDistillers);
  const [detectingCli, setDetectingCli] = useState(false);
  const [expandedSnippetId, setExpandedSnippetId] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const copiedTimerRef = useRef<number | null>(null);
  const [togglingId, setTogglingId] = useState<string | null>(null);
  const [writeNote, setWriteNote] = useState<string | null>(null);

  const isMountedRef = useRef(true);
  const integrationsSeqRef = useRef(0);
  const cliResultSeqRef = useRef(0);
  const cliDetectBtnSeqRef = useRef(0);

  // Editable drafts synced strictly when sheet opens (`false -> true`) so live background
  // telemetry updates or save callbacks never erase feedback or clobber unsaved edits.
  const wasOpenRef = useRef(false);
  const prevExternalAutoFollowRef = useRef(settings.auto_follow_active_session);
  const [draftSettings, setDraftSettings] = useState<AppSettings>(settings);
  const [draftSawtooth, setDraftSawtooth] = useState<SawtoothConfig>(sawtoothConfig);
  const [portInput, setPortInput] = useState<string>(String(settings.proxy_port));
  const providerDraftsRef = useRef<ProviderDraftCache>(buildInitialProviderDrafts(settings));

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
    const intSeq = ++integrationsSeqRef.current;
    const cliSeq = ++cliResultSeqRef.current;
    setLoadingIntegrations(true);
    try {
      const res = await api.detectIntegrations();
      if (!isMountedRef.current || integrationsSeqRef.current !== intSeq) return;
      setIntegrations(res);
      if (Array.isArray(res.cli_distillers) && cliResultSeqRef.current === cliSeq) {
        setCliStatuses(res.cli_distillers);
        onCliDistillersUpdated?.(res.cli_distillers);
      }
    } catch (err) {
      if (!isMountedRef.current || integrationsSeqRef.current !== intSeq) return;
      setFeedback({
        kind: "err",
        text: formatError(err, "检测本地接入状态失败"),
      });
    } finally {
      if (isMountedRef.current && integrationsSeqRef.current === intSeq) {
        setLoadingIntegrations(false);
      }
    }
  }, [onCliDistillersUpdated]);

  const refreshCliDistillers = useCallback(async () => {
    const resultSeq = ++cliResultSeqRef.current;
    const btnSeq = ++cliDetectBtnSeqRef.current;
    setDetectingCli(true);
    setFeedback(null);
    try {
      const next = await api.detectCliDistillers();
      if (!isMountedRef.current || cliResultSeqRef.current !== resultSeq) return;
      setCliStatuses(next);
      onCliDistillersUpdated?.(next);
    } catch (err) {
      if (!isMountedRef.current || cliResultSeqRef.current !== resultSeq) return;
      setFeedback({
        kind: "err",
        text: formatError(err, "检测本地 CLI 失败"),
      });
    } finally {
      if (isMountedRef.current && cliDetectBtnSeqRef.current === btnSeq) {
        setDetectingCli(false);
      }
    }
  }, [onCliDistillersUpdated]);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    const justOpened = open && !wasOpenRef.current;
    wasOpenRef.current = open;
    if (!justOpened) return;

    lastTabNonceRef.current = tabRequestNonce;
    setTab(initialTab);
    setDraftSettings(structuredClone(settings));
    prevExternalAutoFollowRef.current = settings.auto_follow_active_session;
    setDraftSawtooth(structuredClone(sawtoothConfig));
    setPortInput(String(settings.proxy_port));
    setCliStatuses(cliDistillers);
    providerDraftsRef.current = buildInitialProviderDrafts(settings);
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
  }, [cliDistillers, initialTab, open, refreshIntegrations, sawtoothConfig, settings, tabRequestNonce]);

  // Keep `auto_follow_active_session` synchronized if toggled externally from the main toolbar
  // while SettingsSheet is open so saving another tab never reverts the external toggle.
  useEffect(() => {
    if (prevExternalAutoFollowRef.current === settings.auto_follow_active_session) return;
    prevExternalAutoFollowRef.current = settings.auto_follow_active_session;
    if (open) {
      setDraftSettings((prev) => ({
        ...prev,
        auto_follow_active_session: settings.auto_follow_active_session,
      }));
    }
  }, [open, settings.auto_follow_active_session]);

  // Allow switching tabs cleanly when the sheet is already open (e.g. clicking the live
  // distiller pill while viewing another tab) without clobbering any unsaved drafts.
  useEffect(() => {
    if (!open) {
      lastTabNonceRef.current = tabRequestNonce;
      return;
    }
    if (tabRequestNonce !== lastTabNonceRef.current) {
      lastTabNonceRef.current = tabRequestNonce;
      setTab(initialTab);
      setFeedback(null);
    }
  }, [initialTab, open, tabRequestNonce]);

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

  const handleCopyText = async (id: string, text: string) => {
    const ok = await copyTextToClipboard(text);
    if (ok) {
      if (copiedTimerRef.current !== null) {
        window.clearTimeout(copiedTimerRef.current);
      }
      setCopiedId(id);
      copiedTimerRef.current = window.setTimeout(() => {
        setCopiedId((cur) => (cur === id ? null : cur));
        copiedTimerRef.current = null;
      }, 1_400);
    } else {
      setFeedback({ kind: "err", text: "剪贴板复制失败，请手动选中复制" });
    }
  };

  const handleCopySnippet = async (item: IntegrationItem) => {
    await handleCopyText(item.id, item.preview_snippet);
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

  const handleSelectDistillerProvider = (nextProv: DistillerProvider) => {
    setDraftSettings((prev) => {
      const prevProv = prev.distiller.provider;
      if (prevProv === nextProv) return prev;

      const cache = providerDraftsRef.current;
      if (prevProv === "gemini_cli" || prevProv === "agy_cli") {
        cache[prevProv] = {
          model: prev.distiller.model,
          cli_path: prev.distiller.cli_path ?? "",
        };
      } else {
        cache[prevProv] = {
          base_url: prev.distiller.base_url,
          model: prev.distiller.model,
        };
      }

      if (nextProv === "gemini_cli" || nextProv === "agy_cli") {
        const nextCached = cache[nextProv];
        const prevBaseUrl = prev.distiller.base_url.trim();
        const safeBaseUrl = /^https?:\/\//i.test(prevBaseUrl) ? prevBaseUrl : "";
        return {
          ...prev,
          distiller: {
            ...prev.distiller,
            provider: nextProv,
            base_url: safeBaseUrl,
            model: nextCached.model,
            cli_path: nextCached.cli_path.length > 0 ? nextCached.cli_path : null,
          },
        };
      }

      const nextCached = cache[nextProv];
      return {
        ...prev,
        distiller: {
          ...prev.distiller,
          provider: nextProv,
          base_url: nextCached.base_url,
          model: nextCached.model,
          cli_path: null,
        },
      };
    });
  };

  const buildSettingsPayload = (
    validatedPort: number,
  ): { payload: AppSettings; error: null } | { payload: null; error: string } => {
    let resolvedApiKey: string | null;
    if (apiKeyDirty) {
      resolvedApiKey = apiKeyDraft.trim() ? apiKeyDraft.trim() : null;
    } else if (hasStoredApiKey) {
      resolvedApiKey = REDACTED_SECRET_SENTINEL;
    } else {
      resolvedApiKey = null;
    }

    const rawModel = draftSettings.distiller.model;
    if (rawModel.includes("\0")) {
      return { payload: null, error: "模型名称不能包含 NUL 字符" };
    }
    const trimmedModel = rawModel.trim();
    const isCli = isCliDistillerProvider(draftSettings.distiller.provider);
    if (
      isCli &&
      trimmedModel.length > 0 &&
      (trimmedModel.startsWith("-") || /[\s\x00-\x1f\x7f]/.test(trimmedModel))
    ) {
      return {
        payload: null,
        error: "CLI 模型覆盖名称不能以 '-' 开头或包含空白或控制字符",
      };
    }

    let normalizedCliPath: string | null = null;
    if (isCli && draftSettings.distiller.cli_path !== null) {
      const rawCliPath = draftSettings.distiller.cli_path;
      if (rawCliPath.includes("\0") || /[\x00-\x1f\x7f]/.test(rawCliPath)) {
        return { payload: null, error: "自定义 CLI 路径不能包含控制字符" };
      }
      const trimmedCliPath = rawCliPath.trim();
      if (trimmedCliPath.length > 0) {
        if (/^https?:\/\//i.test(trimmedCliPath)) {
          return { payload: null, error: "自定义 CLI 路径必须是本地可执行文件路径，不能是 HTTP URL" };
        }
        if (!(trimmedCliPath.startsWith("/") || trimmedCliPath.startsWith("~/"))) {
          return { payload: null, error: "自定义 CLI 路径需为绝对路径（/…）或 ~/ 开头的路径" };
        }
        if (trimmedCliPath.split(/[\\/]/).includes("..")) {
          return { payload: null, error: "自定义 CLI 路径不能包含 '..' 目录穿越片段" };
        }
        normalizedCliPath = trimmedCliPath;
      }
    }

    const rawBaseUrl = draftSettings.distiller.base_url.trim();
    const sanitizedBaseUrl =
      isCli && rawBaseUrl.length > 0 && !/^https?:\/\//i.test(rawBaseUrl)
        ? ""
        : rawBaseUrl;

    return {
      payload: {
        ...draftSettings,
        proxy_port: validatedPort,
        display_language: draftSettings.display_language,
        distiller: {
          ...draftSettings.distiller,
          base_url: sanitizedBaseUrl,
          model: trimmedModel,
          cli_path: normalizedCliPath,
          display_language: draftSettings.display_language,
          api_key: resolvedApiKey,
        },
      },
      error: null,
    };
  };

  const handleSaveProxyTab = async () => {
    if (saving || settingsWriteBusy) return;
    const validatedPort = parseValidatedPort();
    if (validatedPort === null) {
      setFeedback({ kind: "err", text: "本地监听端口必须是 1–65535 之间的整数" });
      return;
    }
    const built = buildSettingsPayload(validatedPort);
    if (built.error !== null) {
      setFeedback({ kind: "err", text: built.error });
      return;
    }

    setSaving(true);
    setFeedback(null);
    try {
      // 1. Save AppSettings first via serialized settings writer (resolves custom upstream URLs & proxy port cleanly).
      const persist = saveSettings ?? api.updateSettings;
      const savedSettings = await persist(built.payload);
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
    if (saving || settingsWriteBusy) return;
    const validatedPort = parseValidatedPort() ?? draftSettings.proxy_port;
    const built = buildSettingsPayload(validatedPort);
    if (built.error !== null) {
      setFeedback({ kind: "err", text: built.error });
      return;
    }
    setSaving(true);
    setFeedback(null);
    try {
      const persist = saveSettings ?? api.updateSettings;
      const saved = await persist(built.payload);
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
                    disabled={saving || settingsWriteBusy}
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

                  {/* Auto follow active session toggle */}
                  <div className="flex items-center justify-between border-t border-black/[0.08] pt-2.5 dark:border-white/[0.10]">
                    <div className="pr-3">
                      <div className="text-[12px] font-medium">自动跟随活跃会话</div>
                      <div className="mt-0.5 text-[10.5px] leading-relaxed text-neutral-500 dark:text-neutral-400">
                        开启后，当 Antigravity、Codex 或 Claude Code 产生新对话轮次时，自动切换至对应工作区与议题；关闭即进入「已固定」模式，保持当前视图不被切换。
                      </div>
                    </div>
                    <HairlineToggle
                      checked={draftSettings.auto_follow_active_session}
                      onChange={(auto_follow_active_session) =>
                        setDraftSettings((prev) => ({
                          ...prev,
                          auto_follow_active_session,
                        }))
                      }
                      label="自动跟随活跃会话"
                    />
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
                    disabled={saving || settingsWriteBusy}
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
              {tab === "distiller" && (() => {
                const selectedProvider = draftSettings.distiller.provider;
                const isCliProvider = isCliDistillerProvider(selectedProvider);
                const selectedCliMeta = CLI_PROVIDERS.find((p) => p.id === selectedProvider) ?? null;
                const selectedCliStatus =
                  cliStatuses.find((c) => c.provider === selectedProvider) ?? null;
                const installHint =
                  selectedCliStatus?.install_hint ?? selectedCliMeta?.defaultInstallHint ?? "";
                const httpDefaults = !isCliProvider
                  ? HTTP_PROVIDER_DEFAULTS[
                      selectedProvider as "open_ai_compatible" | "gemini" | "ollama"
                    ]
                  : null;

                const isPresetLang = DISPLAY_LANGUAGE_OPTIONS.some(
                  (opt) => opt.value === draftSettings.display_language,
                );

                return (
                  <div className="flex flex-col gap-3.5">
                    {/* Display Translation Layer Language Selector */}
                    <div className="flex flex-col gap-1.5 border-b border-black/[0.08] pb-3 dark:border-white/[0.10]">
                      <div className="flex items-center justify-between gap-2">
                        <span className="flex items-center gap-1.5 text-[11.5px] font-medium">
                          <Languages className="h-3.5 w-3.5 opacity-75" strokeWidth={1.25} />
                          <span>显示语言（展示翻译层）</span>
                        </span>
                        <span className="truncate font-mono text-[10px] text-neutral-500 dark:text-neutral-400">
                          当前解析: {formatDisplayLanguageLabel(resolvedDisplayLanguage)} ({resolvedDisplayLanguage})
                        </span>
                      </div>

                      <div className="grid grid-cols-2 gap-1 rounded-md border border-black/[0.08] p-1 dark:border-white/[0.10]">
                        {DISPLAY_LANGUAGE_OPTIONS.map((opt) => {
                          const active = draftSettings.display_language === opt.value;
                          return (
                            <button
                              key={opt.value ?? "auto"}
                              type="button"
                              onClick={() =>
                                setDraftSettings((prev) => ({
                                  ...prev,
                                  display_language: opt.value,
                                  distiller: {
                                    ...prev.distiller,
                                    display_language: opt.value,
                                  },
                                }))
                              }
                              className={`flex h-7 items-center justify-center rounded px-2 text-[11px] transition-colors ${
                                active
                                  ? "bg-neutral-900 font-medium text-white dark:bg-neutral-100 dark:text-neutral-950"
                                  : "text-neutral-600 hover:bg-black/[0.04] hover:text-neutral-900 dark:text-neutral-300 dark:hover:bg-white/[0.05] dark:hover:text-neutral-100"
                              }`}
                            >
                              <span className="truncate">{opt.label}</span>
                            </button>
                          );
                        })}
                      </div>

                      {!isPresetLang && draftSettings.display_language && (
                        <div className="font-mono text-[10px] text-neutral-500 dark:text-neutral-400">
                          当前自定义语言代码: {draftSettings.display_language}
                        </div>
                      )}

                      <p className="text-[10.5px] leading-relaxed text-neutral-500 dark:text-neutral-400">
                        仅翻译界面展示文本（保留图谱与简报原文）；保存后自动同步提炼语言并在后台翻译当前议题。
                      </p>
                    </div>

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

                    {/* 5-Provider Hairline Segmented Grid (CLI zero-key row + HTTP API row) */}
                    <div className="flex flex-col gap-1.5">
                      <span className="text-[11.5px] font-medium">提炼后端</span>
                      <div className="flex flex-col gap-1 rounded-md border border-black/[0.08] p-1 dark:border-white/[0.10]">
                        <div className="grid grid-cols-2 gap-1">
                          {CLI_PROVIDERS.map((prov) => {
                            const active = selectedProvider === prov.id;
                            const status = cliStatuses.find((c) => c.provider === prov.id);
                            return (
                              <button
                                key={prov.id}
                                type="button"
                                onClick={() => handleSelectDistillerProvider(prov.id)}
                                className={`flex h-7 items-center justify-center gap-1.5 rounded px-2 text-[11px] transition-colors ${
                                  active
                                    ? "bg-neutral-900 font-medium text-white dark:bg-neutral-100 dark:text-neutral-950"
                                    : "text-neutral-600 hover:bg-black/[0.04] hover:text-neutral-900 dark:text-neutral-300 dark:hover:bg-white/[0.05] dark:hover:text-neutral-100"
                                }`}
                              >
                                <span
                                  className={`h-[5px] w-[5px] shrink-0 rounded-full ${
                                    status?.installed
                                      ? "bg-emerald-500 dark:bg-emerald-400"
                                      : active
                                        ? "bg-amber-400 dark:bg-amber-600"
                                        : "bg-amber-600/70 dark:bg-amber-400/70"
                                  }`}
                                />
                                <span className="truncate">{prov.label}</span>
                                <span
                                  className={`shrink-0 rounded border px-1 py-[0.5px] font-mono text-[9px] leading-none ${
                                    active
                                      ? "border-white/25 text-white/85 dark:border-black/20 dark:text-neutral-700"
                                      : "border-black/[0.10] text-neutral-500 dark:border-white/[0.12] dark:text-neutral-400"
                                  }`}
                                >
                                  {prov.badge}
                                </span>
                              </button>
                            );
                          })}
                        </div>

                        <div className="grid grid-cols-3 gap-1 border-t border-black/[0.06] pt-1 dark:border-white/[0.08]">
                          {HTTP_PROVIDERS.map((prov) => {
                            const active = selectedProvider === prov.id;
                            return (
                              <button
                                key={prov.id}
                                type="button"
                                onClick={() => handleSelectDistillerProvider(prov.id)}
                                className={`flex h-7 items-center justify-center rounded px-1.5 text-[11px] transition-colors ${
                                  active
                                    ? "bg-neutral-900 font-medium text-white dark:bg-neutral-100 dark:text-neutral-950"
                                    : "text-neutral-500 hover:bg-black/[0.04] hover:text-neutral-900 dark:text-neutral-400 dark:hover:bg-white/[0.05] dark:hover:text-neutral-100"
                                }`}
                              >
                                <span className="truncate">{prov.label}</span>
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    </div>

                    {isCliProvider ? (
                      <>
                        {/* Compact Hairline Local CLI Status Strip */}
                        <div
                          className={`flex flex-col gap-1.5 rounded-md border px-2.5 py-2 ${
                            selectedCliStatus?.installed
                              ? "border-black/[0.09] dark:border-white/[0.11]"
                              : "border-amber-700/25 dark:border-amber-400/25"
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <div className="flex min-w-0 items-center gap-1.5">
                              <span
                                className={`h-[6px] w-[6px] shrink-0 rounded-full ${
                                  selectedCliStatus?.installed
                                    ? "bg-emerald-600 dark:bg-emerald-400"
                                    : "bg-amber-600 dark:bg-amber-400"
                                }`}
                              />
                              <span
                                className={`truncate text-[11px] font-medium ${
                                  selectedCliStatus?.installed
                                    ? "text-neutral-800 dark:text-neutral-200"
                                    : "text-amber-800 dark:text-amber-300"
                                }`}
                              >
                                {selectedCliStatus?.installed
                                  ? "已检测到本地 CLI"
                                  : "未检测到本地 CLI"}
                              </span>
                            </div>
                            <button
                              type="button"
                              disabled={detectingCli}
                              onClick={() => void refreshCliDistillers()}
                              className="inline-flex h-5 shrink-0 items-center gap-1 rounded border border-black/[0.08] px-1.5 font-mono text-[9.5px] text-neutral-500 transition-colors hover:bg-black/[0.04] hover:text-neutral-900 disabled:opacity-50 dark:border-white/[0.10] dark:text-neutral-400 dark:hover:bg-white/[0.06] dark:hover:text-neutral-100"
                            >
                              <RefreshCw
                                className={`h-2.5 w-2.5 ${detectingCli ? "animate-spin" : ""}`}
                                strokeWidth={1.25}
                              />
                              <span>重新检测</span>
                            </button>
                          </div>

                          {selectedCliStatus?.installed && selectedCliStatus.binary_path ? (
                            <div
                              className="truncate font-mono text-[10px] text-neutral-500 dark:text-neutral-400"
                              title={selectedCliStatus.binary_path}
                            >
                              {selectedCliStatus.binary_path}
                            </div>
                          ) : (
                            <div className="flex items-center justify-between gap-1.5 rounded border border-black/[0.07] bg-black/[0.025] px-2 py-1 dark:border-white/[0.08] dark:bg-white/[0.03]">
                              <code
                                className="min-w-0 flex-1 truncate font-mono text-[10px] text-neutral-700 dark:text-neutral-300"
                                title={installHint}
                              >
                                {installHint}
                              </code>
                              <button
                                type="button"
                                onClick={() =>
                                  void handleCopyText(
                                    `cli_install_hint:${selectedProvider}`,
                                    installHint,
                                  )
                                }
                                className="inline-flex shrink-0 items-center gap-1 font-mono text-[10px] text-neutral-500 transition-colors hover:text-neutral-900 dark:text-neutral-400 dark:hover:text-neutral-100"
                              >
                                {copiedId === `cli_install_hint:${selectedProvider}` ? (
                                  <Check className="h-3 w-3" strokeWidth={1.25} />
                                ) : (
                                  <Copy className="h-3 w-3" strokeWidth={1.25} />
                                )}
                                <span>
                                  {copiedId === `cli_install_hint:${selectedProvider}`
                                    ? "已复制"
                                    : "复制"}
                                </span>
                              </button>
                            </div>
                          )}
                        </div>

                        {/* Optional Custom CLI Path */}
                        <label className="flex flex-col gap-1 text-[11px] text-neutral-600 dark:text-neutral-300">
                          <span>自定义 CLI 路径（可选）</span>
                          <input
                            type="text"
                            value={draftSettings.distiller.cli_path ?? ""}
                            onChange={(e) =>
                              setDraftSettings((prev) => ({
                                ...prev,
                                distiller: {
                                  ...prev.distiller,
                                  cli_path: e.target.value,
                                },
                              }))
                            }
                            placeholder={
                              selectedCliStatus?.binary_path
                                ? selectedCliStatus.binary_path
                                : "留空自动探测 PATH 或默认安装路径"
                            }
                            className="h-8 rounded-md border border-black/[0.11] bg-white/75 px-2.5 font-mono text-[11px] outline-none focus:border-neutral-900 dark:border-white/[0.14] dark:bg-black/30 dark:focus:border-neutral-200"
                          />
                        </label>

                        {/* Optional Model Override */}
                        <label className="flex flex-col gap-1 text-[11px] text-neutral-600 dark:text-neutral-300">
                          <span>模型覆盖（可选）</span>
                          <input
                            type="text"
                            value={draftSettings.distiller.model}
                            onChange={(e) =>
                              setDraftSettings((prev) => ({
                                ...prev,
                                distiller: { ...prev.distiller, model: e.target.value },
                              }))
                            }
                            placeholder="留空使用 CLI 默认模型"
                            className="h-8 rounded-md border border-black/[0.11] bg-white/75 px-2.5 font-mono text-[11px] outline-none focus:border-neutral-900 dark:border-white/[0.14] dark:bg-black/30 dark:focus:border-neutral-200"
                          />
                        </label>
                      </>
                    ) : (
                      <>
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
                            placeholder={httpDefaults?.baseUrl ?? ""}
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
                            placeholder={httpDefaults?.model ?? ""}
                            className="h-8 rounded-md border border-black/[0.11] bg-white/75 px-2.5 font-mono text-[11px] outline-none focus:border-neutral-900 dark:border-white/[0.14] dark:bg-black/30 dark:focus:border-neutral-200"
                          />
                        </label>

                        {/* API Key input with safe [REDACTED] preservation */}
                        <div className="flex flex-col gap-1">
                          <div className="flex items-center justify-between text-[11px] text-neutral-600 dark:text-neutral-300">
                            <span>
                              API Key{" "}
                              {selectedProvider === "ollama" ? "(Ollama 可留空)" : ""}
                            </span>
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
                                const nextVal = e.target.value;
                                setApiKeyDraft(nextVal);
                                if (nextVal.length > 0) {
                                  setApiKeyDirty(true);
                                } else if (hasStoredApiKey) {
                                  // Backspacing to empty reverts to keeping the stored [REDACTED] key;
                                  // explicit deletion uses the dedicated "清除已存密钥" button.
                                  setApiKeyDirty(false);
                                }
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
                      </>
                    )}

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
                      disabled={saving || settingsWriteBusy}
                      onClick={() =>
                        void handleSaveSettingsOnly("异步提炼与显示语言配置已保存并实时生效")
                      }
                      className="mt-1 h-8 rounded-md bg-neutral-900 text-[12px] font-medium text-white transition-all hover:bg-neutral-800 active:scale-[0.98] disabled:opacity-50 dark:bg-neutral-100 dark:text-neutral-950 dark:hover:bg-neutral-200"
                    >
                      {saving ? "保存中…" : "保存提炼配置"}
                    </button>
                  </div>
                );
              })()}
            </div>
          </motion.aside>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
