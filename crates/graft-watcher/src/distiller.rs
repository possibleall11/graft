//! Debounced asynchronous incremental graph distiller with strict **Human Authority Lock**.
//!
//! Responsibilities:
//! - Degrades cleanly to zero-error telemetry-only mode when disabled or when a cloud
//!   provider (`OpenAiCompatible` | `Gemini`) has no API key configured.
//! - Debounces per-`(session, topic)` `TurnDelta` bursts (`debounce_ms`, default 3000ms)
//!   with a bounded `max_wait_ms` ceiling so rapid tool-call loops coalesce without ever
//!   starving or mixing turns across topic switches.
//! - Sends only the recent 1–2 turn delta (clamped to `max_delta_chars`) plus a compact
//!   node directory (`id`, `kind`, `status`, `title`) to the configured fast model.
//! - Caps upstream HTTP response reads (`MAX_HTTP_RESPONSE_BYTES = 2 MiB`) and extracts
//!   strict JSON `DistillDelta` robustly (handling markdown code fences, prose wrappers,
//!   unmatched braces, Gemini thought parts, network errors, and timeouts without crashing).
//! - Applies results exclusively via `GraftStore::upsert_auto_node`, `reject_node`, and
//!   `accept_node` with `VerdictBy::Auto`, enforcing workspace/topic isolation, never
//!   promoting global red-lines automatically, and cleanly honoring Human Authority Locks.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use graft_core::{
    canonicalize_workspace_path, normalize_lang_code, AutoNodeInput, AutoUpsertResult, EdgeKind,
    GraftError, GraftStore, Node, NodeKind, NodeStatus, Session, TopicStatus, VerdictBy,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::sync::{broadcast, mpsc, watch, Semaphore};
use tokio::task::JoinHandle;
use tokio::time::Instant;
use tracing::{debug, info, warn};

use crate::error::{Result, WatcherError};
pub use crate::parsers::INTERNAL_DISTILL_SENTINEL;
use crate::parsers::{parse_transcript_incremental, IncrementalCursor, TurnRecord, TurnRole};
use crate::watcher::{
    load_session_meta, save_session_meta, DistillCompletedEvent, DistillErrorEvent,
    SessionRebindCommand, WatcherEvent,
};
use crate::AgentSource;

/// Default trailing-edge debounce interval per session (milliseconds).
pub const DEFAULT_DISTILL_DEBOUNCE_MS: u64 = 3_000;

/// Default character cap for the recent turn delta sent to the distiller model.
pub const DEFAULT_MAX_DELTA_CHARS: usize = 6_000;

/// Default HTTP request timeout for distiller API calls (milliseconds).
pub const DEFAULT_DISTILL_TIMEOUT_MS: u64 = 20_000;

/// Default timeout for headless local CLI distiller invocations (milliseconds, 90s).
pub const DEFAULT_CLI_DISTILL_TIMEOUT_MS: u64 = 90_000;

/// Maximum permitted timeout for headless local CLI distiller invocations (milliseconds, 180s).
pub const MAX_CLI_DISTILL_TIMEOUT_MS: u64 = 180_000;

/// Default maximum recent turns retained per debounced session batch (1–2 exchanges).
pub const DEFAULT_MAX_TURNS_PER_BATCH: usize = 4;

/// Maximum upstream HTTP or CLI stdout response body buffered from a distiller model (2 MiB).
pub const MAX_HTTP_RESPONSE_BYTES: usize = 2 * 1024 * 1024;

const MAX_CLI_STDERR_BYTES: usize = 64 * 1024;
const MAX_BACKFILL_TURNS: usize = 60;
const MIN_BACKFILL_DELTA_CHARS: usize = 24_000;
const MAX_BACKFILL_DELTA_CHARS: usize = 48_000;
const MAX_DIRECTORY_NODES: usize = 64;
const MAX_ROUTING_ACTIVE_TOPICS: usize = 24;
const MAX_CONCURRENT_DISTILLS: usize = 4;
const DELTA_SCHEMA_KEYS: &[&str] = &[
    "topic_route",
    "nodes_to_upsert",
    "rejections",
    "acceptances",
    "edges",
];
const GEMINI_CLI_INSTALL_HINT: &str = "npm i -g @google/gemini-cli";
const AGY_CLI_INSTALL_HINT: &str = "Install Antigravity CLI (~/.gemini/bin/agy)";
const GEMINI_CLI_INSTRUCTION: &str = "Read the system instructions and input payload from stdin and return ONLY strict JSON matching the exact schema requested on stdin (no commentary, no markdown wrapper, no tool execution).";

/// Detect the host system's preferred display language, normalized via
/// [`graft_core::normalize_lang_code`] (e.g. `"zh-CN"`, `"zh-TW"`, `"en"`, `"ja-JP"`).
///
/// Inspects `LC_ALL`, `LC_MESSAGES`, and `LANG` in priority order (skipping empty,
/// `C`, `POSIX`, and charset sentinels like `UTF-8`). On macOS, falls back to a
/// process-wide cached probe of `/usr/bin/defaults read -g AppleLanguages` (preferred
/// UI languages) followed by `/usr/bin/defaults read -g AppleLocale` with a short
/// bounded timeout when POSIX environment variables are unset (such as inside `.app`
/// bundles launched by `launchd`). Defaults to `"en"` when undetectable.
pub fn detect_system_language() -> String {
    let lc_all = std::env::var("LC_ALL").ok();
    let lc_messages = std::env::var("LC_MESSAGES").ok();
    let lang = std::env::var("LANG").ok();

    if let Some(detected) = detect_system_language_from_env(
        lc_all.as_deref(),
        lc_messages.as_deref(),
        lang.as_deref(),
    ) {
        return detected;
    }

    #[cfg(target_os = "macos")]
    if let Some(detected) = cached_macos_locale() {
        return detected;
    }

    "en".to_string()
}

/// Resolve the effective display language from an optional user configuration value.
///
/// - `None`, empty/whitespace, or `"auto"` (case-insensitive) resolves via [`detect_system_language`].
/// - Explicit locale tags are normalized via [`graft_core::normalize_lang_code`],
///   falling back to [`detect_system_language`] if invalid.
pub fn resolve_display_language(configured: Option<&str>) -> String {
    match configured.map(str::trim) {
        None | Some("") => detect_system_language(),
        Some(raw) if raw.eq_ignore_ascii_case("auto") => detect_system_language(),
        Some(raw) => normalize_locale_candidate(raw).unwrap_or_else(detect_system_language),
    }
}

fn is_posix_neutral_locale(raw: &str) -> bool {
    let lower = raw.trim().to_ascii_lowercase();
    lower.is_empty()
        || lower == "c"
        || lower == "posix"
        || lower.starts_with("c.")
        || lower.starts_with("posix.")
        || lower.starts_with("c@")
        || lower.starts_with("posix@")
}

fn normalize_locale_candidate(raw: &str) -> Option<String> {
    if raw.chars().any(char::is_control) {
        return None;
    }
    let trimmed = raw.trim();
    if is_posix_neutral_locale(trimmed) {
        return None;
    }
    // Allow standard POSIX `@modifier` and macOS ICU `@key=val;key2=val2` suffixes
    // (e.g. `en_US@rg=cnzzzz`, `zh_CN@calendar=gregorian`) while rejecting invalid chars.
    let base = match trimmed.split_once('@') {
        Some((before, modifier)) => {
            if modifier.is_empty()
                || !modifier.bytes().all(|b| {
                    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'=' | b';')
                })
            {
                return None;
            }
            before.trim()
        }
        None => trimmed,
    };
    let normalized = normalize_lang_code(base);
    (!normalized.is_empty()).then_some(normalized)
}

fn detect_system_language_from_env(
    lc_all: Option<&str>,
    lc_messages: Option<&str>,
    lang: Option<&str>,
) -> Option<String> {
    for candidate in [lc_all, lc_messages, lang].into_iter().flatten() {
        if let Some(norm) = normalize_locale_candidate(candidate) {
            return Some(norm);
        }
    }
    None
}

#[cfg(any(target_os = "macos", test))]
fn parse_macos_defaults_line(raw: &str) -> Option<String> {
    // Strip only trailing line endings from `defaults read` stdout while still
    // rejecting embedded control characters (such as `\0` or internal `\n`).
    let trimmed = raw.trim_end_matches(['\r', '\n']);
    normalize_locale_candidate(trimmed)
}

#[cfg(any(target_os = "macos", test))]
fn parse_macos_apple_languages(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let inner = trimmed.strip_prefix('(')?.strip_suffix(')')?;

    let mut chars = inner.chars().peekable();
    while let Some(&ch) = chars.peek() {
        if ch.is_whitespace() || ch == ',' {
            chars.next();
            continue;
        }
        let item = if ch == '"' {
            chars.next();
            let mut s = String::new();
            let mut escaped = false;
            let mut closed = false;
            for c in chars.by_ref() {
                if escaped {
                    s.push(c);
                    escaped = false;
                } else if c == '\\' {
                    escaped = true;
                } else if c == '"' {
                    closed = true;
                    break;
                } else {
                    s.push(c);
                }
            }
            if !closed {
                return None;
            }
            s
        } else {
            let mut s = String::new();
            while let Some(&c) = chars.peek() {
                if c == ',' || c.is_whitespace() {
                    break;
                }
                s.push(c);
                chars.next();
            }
            s
        };

        if let Some(norm) = normalize_locale_candidate(&item) {
            return Some(norm);
        }
    }
    None
}

#[cfg(any(target_os = "macos", test))]
fn resolve_macos_defaults_outputs(
    apple_languages: Option<&str>,
    apple_locale: Option<&str>,
) -> Option<String> {
    if let Some(raw_langs) = apple_languages {
        if let Some(parsed) = parse_macos_apple_languages(raw_langs) {
            return Some(parsed);
        }
    }
    if let Some(raw_locale) = apple_locale {
        if let Some(parsed) = parse_macos_defaults_line(raw_locale) {
            return Some(parsed);
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn cached_macos_locale() -> Option<String> {
    use std::sync::OnceLock;
    static MACOS_LOCALE_CACHE: OnceLock<Option<String>> = OnceLock::new();
    MACOS_LOCALE_CACHE.get_or_init(detect_macos_locale).clone()
}

#[cfg(target_os = "macos")]
fn detect_macos_locale() -> Option<String> {
    let raw_langs = run_macos_defaults_read("AppleLanguages", 4_096);
    if let Some(parsed) = resolve_macos_defaults_outputs(raw_langs.as_deref(), None) {
        return Some(parsed);
    }
    let raw_locale = run_macos_defaults_read("AppleLocale", 256);
    resolve_macos_defaults_outputs(None, raw_locale.as_deref())
}

#[cfg(target_os = "macos")]
fn run_macos_defaults_read(key: &str, max_bytes: u64) -> Option<String> {
    use std::io::Read;
    use std::time::Instant as StdInstant;

    let mut child = std::process::Command::new("/usr/bin/defaults")
        .args(["read", "-g", key])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    let deadline = StdInstant::now() + Duration::from_millis(500);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return None;
                }
                let mut raw = String::new();
                if let Some(stdout) = child.stdout.take() {
                    let _ = stdout.take(max_bytes).read_to_string(&mut raw);
                }
                return Some(raw);
            }
            Ok(None) => {
                if StdInstant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

/// Format a normalized language code as a clear human-readable label for LLM prompts
/// (e.g. `"zh-CN"` -> `"Simplified Chinese (zh-CN)"`).
pub(crate) fn describe_display_language(normalized_lang: &str) -> String {
    let norm = normalize_lang_code(normalized_lang);
    let code = if norm.is_empty() {
        normalized_lang.trim()
    } else {
        norm.as_str()
    };
    match code {
        "zh-CN" => "Simplified Chinese (zh-CN)".to_string(),
        "zh-TW" => "Traditional Chinese (zh-TW)".to_string(),
        "en" => "English (en)".to_string(),
        c if c == "ja" || c.starts_with("ja-") => format!("Japanese ({c})"),
        c if c == "ko" || c.starts_with("ko-") => format!("Korean ({c})"),
        c if c == "fr" || c.starts_with("fr-") => format!("French ({c})"),
        c if c == "de" || c.starts_with("de-") => format!("German ({c})"),
        c if c == "es" || c.starts_with("es-") => format!("Spanish ({c})"),
        c if c == "pt" || c.starts_with("pt-") => format!("Portuguese ({c})"),
        c if c == "ru" || c.starts_with("ru-") => format!("Russian ({c})"),
        "" => "English (en)".to_string(),
        other => other.to_string(),
    }
}

/// Build the crisp English distiller system prompt with an explicit
/// **Language & Single-Root Hierarchy Contract** for `target_lang`.
pub fn build_system_prompt(target_lang: &str) -> String {
    build_system_prompt_with_routing(target_lang, false)
}

/// Build the distiller system prompt, optionally including zero-extra-call
/// multi-session `topic_route` instructions when `include_topic_routing` is `true`.
pub fn build_system_prompt_with_routing(
    target_lang: &str,
    include_topic_routing: bool,
) -> String {
    let resolved = resolve_display_language(Some(target_lang));
    let lang_label = describe_display_language(&resolved);
    let route_schema = if include_topic_routing {
        r#"  "topic_route": {
    "action": "reuse" | "create" | "rename_current",
    "topic_id": "existing_topic_id_for_reuse_only",
    "title": "concise_title_for_create_or_rename_current"
  },
"#
    } else {
        ""
    };
    let route_contract = if include_topic_routing {
        format!(
            r#"
6. Topic Routing (when `[Active Topics in Workspace]` is provided):
   - Reuse: If this conversation clearly continues or shares an existing active topic (e.g., Codex and Antigravity collaborating on the same task), emit `"topic_route": {{"action": "reuse", "topic_id": "<existing_id>"}}`.
   - Create: If this conversation is a distinct, unrelated task from existing non-empty topics (e.g., a second window working on a different feature/bug), emit `"topic_route": {{"action": "create", "title": "<concise title in {lang_label}>"}}` and emit fresh nodes (`"id": null`) for the new topic rather than reusing IDs from the unrelated current topic.
   - Rename Current: If the currently assigned topic is still an empty/default placeholder (`"Default Topic"` or `"Active Session"`) and matches this task, emit `"topic_route": {{"action": "rename_current", "title": "<concise title in {lang_label}>"}}`.
   - Omit `"topic_route"` (or set `null`) if the turn is too trivial to classify or already matches the current non-placeholder topic."#
        )
    } else {
        String::new()
    };

    format!(
        r#"You are Graft's incremental reasoning graph distiller.
Given a compact directory of existing reasoning nodes and a tiny recent 1-2 turn conversation delta, emit ONLY strict JSON matching this exact schema (no commentary outside JSON):
{{
{route_schema}  "nodes_to_upsert": [
    {{
      "id": null,
      "temp_id": "optional_local_alias",
      "kind": "goal" | "premise" | "proposal" | "red_line" | "gap",
      "title": "concise title",
      "detail": "concise technical detail",
      "status": "proposed" | "accepted" | "rejected" | "stale" | "superseded" | "completed" | null,
      "file_anchors": ["relative/path.rs"],
      "confidence": 0.85
    }}
  ],
  "rejections": [
    {{ "node_id": "existing_id", "reason": "explicit rejection rationale" }}
  ],
  "acceptances": [
    {{ "node_id": "existing_id", "reason": "optional verification note" }}
  ],
  "edges": [
    {{ "from_id": "node_or_temp_id", "to_id": "node_or_temp_id", "kind": "based_on" | "part_of" | "refutes" | "supersedes" | "blocks" }}
  ]
}}

Language & Single-Root Hierarchy Contract:
1. Output Language: Keep ALL JSON keys and ALL enum values (`kind`, `status`, edge `kind`, `topic_route.action`) strictly in the exact English schema above. Write all human-facing strings (`title`, `detail`, `reason`) in natural {lang_label}, while preserving technical identifiers, code symbols, API/crate/module names, CLI flags, and file paths verbatim.
2. Single Primary Goal Root: Maintain AT MOST ONE primary `goal` root per topic. If a `goal` node already exists in the Existing Node Directory (and you are not creating a new topic), DO NOT create another top-level `goal`; attach new `proposal` nodes to the existing primary `goal` (or a parent `proposal`) via `part_of` edges.
3. Anchored Premises: Every `premise` must be linked via a `based_on` edge from a `proposal` or `goal` (no floating orphan premises).
4. High Signal Only: Extract ONLY high-signal architectural goals, concrete design proposals, key verified premises, explicit user rejections/red-lines, acceptances, and unresolved gaps. Skip trivial test/build/lint/formatting chatter; return empty arrays when nothing high-signal occurred. Cap output to at most ~6 nodes per batch.
5. Reuse Existing IDs & Conciseness: Reuse existing node IDs from the directory when updating, accepting, rejecting, or linking edges. Keep titles under 90 characters and details concise.{route_contract}"#
    )
}

/// Supported fast-model backends for incremental graph distillation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DistillerProvider {
    OpenAiCompatible,
    Gemini,
    Ollama,
    GeminiCli,
    AgyCli,
}

impl DistillerProvider {
    /// Returns `true` when this provider invokes a local headless CLI binary
    /// rather than an HTTP API endpoint.
    pub fn is_cli(self) -> bool {
        matches!(self, Self::GeminiCli | Self::AgyCli)
    }
}

/// Detection status for a locally installed CLI-backed distiller backend.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CliDistillerStatus {
    pub provider: DistillerProvider,
    pub installed: bool,
    pub binary_path: Option<String>,
    pub install_hint: &'static str,
}

/// Detect the executable binary for a local CLI distiller (`GeminiCli` or `AgyCli`).
///
/// Validation rules:
/// - Non-CLI providers (`OpenAiCompatible`, `Gemini`, `Ollama`) always return `None`.
/// - When `custom_path` is provided, non-empty, and NOT an `http://`/`https://` URL,
///   it is validated strictly as an existing regular executable file (never executed
///   through a shell and never silently falling back to another binary if invalid).
/// - Otherwise checks provider-specific standard locations and `$PATH`.
pub fn detect_cli_binary(
    provider: DistillerProvider,
    custom_path: Option<&str>,
) -> Option<PathBuf> {
    if !provider.is_cli() {
        return None;
    }

    if let Some(raw_custom) = custom_path.map(str::trim).filter(|s| !s.is_empty()) {
        if !is_http_url(raw_custom) {
            let expanded = expand_tilde_path(raw_custom)?;
            return validate_cli_binary_path(&expanded);
        }
    }

    let home = dirs::home_dir();
    match provider {
        DistillerProvider::GeminiCli => {
            if let Some(found) = find_executable_in_path("gemini") {
                return Some(found);
            }
            let mut candidates = vec![
                PathBuf::from("/opt/homebrew/bin/gemini"),
                PathBuf::from("/usr/local/bin/gemini"),
            ];
            if let Some(ref h) = home {
                candidates.push(h.join("Library").join("pnpm").join("gemini"));
                candidates.push(h.join(".npm-global").join("bin").join("gemini"));
                candidates.push(h.join(".local").join("bin").join("gemini"));
            }
            candidates
                .into_iter()
                .find_map(|p| validate_cli_binary_path(&p))
        }
        DistillerProvider::AgyCli => {
            if let Some(ref h) = home {
                let primary = h.join(".gemini").join("bin").join("agy");
                if let Some(valid) = validate_cli_binary_path(&primary) {
                    return Some(valid);
                }
            }
            if let Some(found) = find_executable_in_path("agy") {
                return Some(found);
            }
            let fallbacks = [
                PathBuf::from("/opt/homebrew/bin/agy"),
                PathBuf::from("/usr/local/bin/agy"),
            ];
            fallbacks
                .into_iter()
                .find_map(|p| validate_cli_binary_path(&p))
        }
        DistillerProvider::OpenAiCompatible
        | DistillerProvider::Gemini
        | DistillerProvider::Ollama => None,
    }
}

/// Probe all supported local CLI distiller backends (`GeminiCli`, `AgyCli`) and report
/// installation status, resolved binary path, and install instructions.
pub fn detect_local_cli_distillers() -> Vec<CliDistillerStatus> {
    let specs = [
        (DistillerProvider::GeminiCli, GEMINI_CLI_INSTALL_HINT),
        (DistillerProvider::AgyCli, AGY_CLI_INSTALL_HINT),
    ];

    specs
        .into_iter()
        .map(|(provider, install_hint)| {
            let binary_path =
                detect_cli_binary(provider, None).map(|p| p.to_string_lossy().to_string());
            CliDistillerStatus {
                provider,
                installed: binary_path.is_some(),
                binary_path,
                install_hint,
            }
        })
        .collect()
}

fn is_http_url(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("http://"))
        || trimmed
            .get(..8)
            .is_some_and(|p| p.eq_ignore_ascii_case("https://"))
}

fn expand_tilde_path(raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.contains('\0')
        || trimmed.chars().any(|c| c.is_control())
    {
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix("~/") {
        let home = dirs::home_dir()?;
        return Some(home.join(rest));
    }
    if trimmed == "~" {
        return dirs::home_dir();
    }
    Some(PathBuf::from(trimmed))
}

fn validate_cli_binary_path(path: &Path) -> Option<PathBuf> {
    let s = path.to_str()?;
    if s.is_empty() || s.contains('\0') || s.chars().any(|c| c.is_control()) || !path.is_absolute()
    {
        return None;
    }
    // `std::fs::metadata` follows symlinks (required for Homebrew / npm / pnpm symlinks)
    // and rejects missing paths, broken symlinks, and directories.
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o111 == 0 {
            return None;
        }
    }
    Some(path.to_path_buf())
}

fn find_executable_in_path(binary_name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        if dir.as_os_str().is_empty() || !dir.is_absolute() {
            continue;
        }
        let candidate = dir.join(binary_name);
        if let Some(valid) = validate_cli_binary_path(&candidate) {
            return Some(valid);
        }
    }
    None
}

/// Configuration for the asynchronous incremental graph distiller.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistillerConfig {
    pub enabled: bool,
    pub provider: DistillerProvider,
    pub base_url: String,
    pub api_key: Option<String>,
    pub model: String,
    /// Optional explicit binary path override for CLI-backed providers (`GeminiCli`, `AgyCli`).
    #[serde(default)]
    pub cli_path: Option<String>,
    /// Optional target display language for distilled human-facing node text (`None` or
    /// `"auto"` resolves to OS locale; explicit tags like `"zh-CN"` / `"en"` are normalized
    /// via `graft_core::normalize_lang_code`).
    #[serde(default)]
    pub display_language: Option<String>,
    #[serde(default = "default_debounce_ms")]
    pub debounce_ms: u64,
    /// Optional hard upper bound (milliseconds) from the first queued turn before
    /// forcing a flush even under continuous turn streams (prevents debounce starvation).
    /// Defaults to `debounce_ms * 4` when `None`.
    #[serde(default)]
    pub max_wait_ms: Option<u64>,
    #[serde(default = "default_max_delta_chars")]
    pub max_delta_chars: usize,
    #[serde(default = "default_request_timeout_ms")]
    pub request_timeout_ms: u64,
    #[serde(default = "default_max_turns_per_batch")]
    pub max_turns_per_batch: usize,
}

impl fmt::Debug for DistillerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let redacted_key = self
            .api_key
            .as_deref()
            .filter(|k| !k.trim().is_empty())
            .map(|_| "[REDACTED]");
        f.debug_struct("DistillerConfig")
            .field("enabled", &self.enabled)
            .field("provider", &self.provider)
            .field("base_url", &self.base_url)
            .field("api_key", &redacted_key)
            .field("model", &self.model)
            .field("cli_path", &self.cli_path)
            .field("display_language", &self.display_language)
            .field("debounce_ms", &self.debounce_ms)
            .field("max_wait_ms", &self.max_wait_ms)
            .field("max_delta_chars", &self.max_delta_chars)
            .field("request_timeout_ms", &self.request_timeout_ms)
            .field("max_turns_per_batch", &self.max_turns_per_batch)
            .finish()
    }
}

fn default_debounce_ms() -> u64 {
    DEFAULT_DISTILL_DEBOUNCE_MS
}

fn default_max_delta_chars() -> usize {
    DEFAULT_MAX_DELTA_CHARS
}

fn default_request_timeout_ms() -> u64 {
    DEFAULT_DISTILL_TIMEOUT_MS
}

fn default_max_turns_per_batch() -> usize {
    DEFAULT_MAX_TURNS_PER_BATCH
}

impl Default for DistillerConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            provider: DistillerProvider::OpenAiCompatible,
            base_url: "https://api.openai.com/v1".to_string(),
            api_key: None,
            model: "gpt-4o-mini".to_string(),
            cli_path: None,
            display_language: None,
            debounce_ms: DEFAULT_DISTILL_DEBOUNCE_MS,
            max_wait_ms: None,
            max_delta_chars: DEFAULT_MAX_DELTA_CHARS,
            request_timeout_ms: DEFAULT_DISTILL_TIMEOUT_MS,
            max_turns_per_batch: DEFAULT_MAX_TURNS_PER_BATCH,
        }
    }
}

impl DistillerConfig {
    /// Returns the optional custom CLI binary path override, preferring `cli_path`
    /// and falling back to `base_url` when it is non-empty and not an HTTP(S) URL.
    pub fn effective_cli_path(&self) -> Option<&str> {
        if let Some(path) = self.cli_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            return Some(path);
        }
        let base = self.base_url.trim();
        if !base.is_empty() && !is_http_url(base) {
            return Some(base);
        }
        None
    }

    /// Returns `true` if the distiller is enabled and sufficiently configured to
    /// issue model calls.
    /// - Cloud HTTP providers (`OpenAiCompatible`, `Gemini`) require non-empty
    ///   `base_url`, `model`, and `api_key`.
    /// - Local `Ollama` requires non-empty `base_url` and `model` (no `api_key`).
    /// - Local CLI providers (`GeminiCli`, `AgyCli`) require a valid detected CLI
    ///   binary (NO `api_key`, NO `base_url`, and optional `model`).
    pub fn is_active(&self) -> bool {
        if !self.enabled {
            return false;
        }
        match self.provider {
            DistillerProvider::OpenAiCompatible | DistillerProvider::Gemini => {
                if self.base_url.trim().is_empty() || self.model.trim().is_empty() {
                    return false;
                }
                self.api_key
                    .as_deref()
                    .map(str::trim)
                    .is_some_and(|k| !k.is_empty())
            }
            DistillerProvider::Ollama => {
                !self.base_url.trim().is_empty() && !self.model.trim().is_empty()
            }
            DistillerProvider::GeminiCli | DistillerProvider::AgyCli => {
                detect_cli_binary(self.provider, self.effective_cli_path()).is_some()
            }
        }
    }

    /// Returns `true` when the distiller is enabled and ready to run for its
    /// configured provider (HTTP credentials or detected local CLI binary).
    pub fn is_configured(&self) -> bool {
        self.is_active()
    }

    /// Effective timeout (milliseconds) for local CLI distiller invocations:
    /// upgrades the HTTP default (`20s` or `0`) to `90s` and enforces a hard `180s` cap.
    pub fn effective_cli_timeout_ms(&self) -> u64 {
        if self.request_timeout_ms == 0 || self.request_timeout_ms == DEFAULT_DISTILL_TIMEOUT_MS {
            DEFAULT_CLI_DISTILL_TIMEOUT_MS
        } else {
            self.request_timeout_ms
                .clamp(500, MAX_CLI_DISTILL_TIMEOUT_MS)
        }
    }

    /// Effective anti-starvation max wait bound (milliseconds).
    pub fn effective_max_wait_ms(&self) -> u64 {
        self.max_wait_ms
            .unwrap_or_else(|| self.debounce_ms.saturating_mul(4))
            .max(self.debounce_ms)
    }
}

/// Piggybacked zero-extra-call topic routing action emitted by the distiller
/// when `DistillBatch::allow_topic_routing` is enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TopicRouteAction {
    Reuse,
    Create,
    RenameCurrent,
}

/// Topic routing decision piggybacked onto [`DistillDelta`] so concurrent sessions
/// automatically share a Topic when working on the same task and split into separate
/// Topics when working on unrelated tasks with zero extra LLM calls.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopicRouteDecision {
    pub action: TopicRouteAction,
    #[serde(default)]
    pub topic_id: Option<String>,
    #[serde(default)]
    pub title: Option<String>,
}

/// Compact summary of an active workspace topic injected into the distiller prompt
/// when `DistillBatch::allow_topic_routing` is `true`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveTopicSummary {
    pub id: String,
    pub title: String,
    pub node_count: usize,
    pub primary_goal_title: Option<String>,
    pub is_current: bool,
}

/// Structured delta returned by the fast distillation model.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DistillDelta {
    #[serde(default)]
    pub topic_route: Option<TopicRouteDecision>,
    #[serde(default)]
    pub nodes_to_upsert: Vec<DistillNodeOp>,
    #[serde(default)]
    pub rejections: Vec<DistillRejectionOp>,
    #[serde(default)]
    pub acceptances: Vec<DistillAcceptanceOp>,
    #[serde(default)]
    pub edges: Vec<DistillEdgeOp>,
}

impl DistillDelta {
    pub fn is_empty(&self) -> bool {
        self.topic_route.is_none()
            && self.nodes_to_upsert.is_empty()
            && self.rejections.is_empty()
            && self.acceptances.is_empty()
            && self.edges.is_empty()
    }

    fn has_graph_mutations(&self) -> bool {
        !self.nodes_to_upsert.is_empty()
            || !self.rejections.is_empty()
            || !self.acceptances.is_empty()
            || !self.edges.is_empty()
    }
}

/// A single node upsert operation requested by the distiller model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistillNodeOp {
    #[serde(default)]
    pub id: Option<String>,
    /// Optional local alias referenced by `edges` within the same `DistillDelta`.
    #[serde(default)]
    pub temp_id: Option<String>,
    pub kind: NodeKind,
    pub title: String,
    #[serde(default)]
    pub detail: String,
    #[serde(default)]
    pub status: Option<NodeStatus>,
    #[serde(default)]
    pub file_anchors: Vec<String>,
    #[serde(default)]
    pub confidence: Option<f64>,
}

/// A single node rejection operation requested by the distiller model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistillRejectionOp {
    pub node_id: String,
    #[serde(default)]
    pub reason: String,
    /// Retained for schema compatibility; auto-distiller always forces `false` so
    /// untrusted model output can never unilaterally promote workspace-wide global red-lines.
    #[serde(default)]
    pub promote_global_redline: bool,
}

/// A single node acceptance operation requested by the distiller model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistillAcceptanceOp {
    pub node_id: String,
    #[serde(default)]
    pub reason: Option<String>,
}

/// A single directed edge creation requested by the distiller model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistillEdgeOp {
    pub from_id: String,
    pub to_id: String,
    pub kind: EdgeKind,
}

/// Summary statistics from applying a `DistillDelta` to `GraftStore`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistillApplyStats {
    pub nodes_created: usize,
    pub nodes_updated: usize,
    pub nodes_rejected: usize,
    pub nodes_accepted: usize,
    pub edges_created: usize,
    pub skipped_human_locked: usize,
    pub skipped_errors: usize,
}

/// Input batch describing newly observed turns for a session ready for distillation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillBatch {
    pub session_key: String,
    pub workspace_id: String,
    pub topic_id: String,
    pub source: AgentSource,
    pub log_path: PathBuf,
    pub external_session_id: Option<String>,
    pub turns: Vec<TurnRecord>,
    /// When `true`, injects `[Active Topics in Workspace]` into the prompt and honors
    /// a piggybacked `DistillDelta::topic_route` (`reuse` | `create` | `rename_current`)
    /// before applying node/edge mutations.
    #[serde(default)]
    pub allow_topic_routing: bool,
}

/// Complete outcome of executing a [`DistillBatch`], including the final resolved
/// `effective_topic_id` after any piggybacked `topic_route` decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DistillBatchOutcome {
    pub effective_topic_id: String,
    pub topic_routed: bool,
    pub stats: DistillApplyStats,
}

/// Stateless HTTP + `GraftStore` distiller executor (can be called directly via
/// [`Distiller::distill_batch`] or wrapped in [`DebouncedDistiller`] for per-session
/// debouncing).
#[derive(Clone)]
pub struct Distiller {
    config: Arc<RwLock<DistillerConfig>>,
    client: reqwest::Client,
}

impl Distiller {
    /// Construct a new distiller client for `config`.
    pub fn new(config: DistillerConfig) -> Result<Self> {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()?;
        Ok(Self {
            config: Arc::new(RwLock::new(config)),
            client,
        })
    }

    /// Snapshot the active configuration.
    pub fn config(&self) -> DistillerConfig {
        self.config.read().map(|g| g.clone()).unwrap_or_default()
    }

    /// Update configuration dynamically at runtime (e.g. from Settings UI).
    pub fn update_config(&self, new_config: DistillerConfig) {
        if let Ok(mut guard) = self.config.write() {
            *guard = new_config;
        }
    }

    /// Returns `true` if distillation is currently active (enabled + configured).
    pub fn is_active(&self) -> bool {
        self.config().is_active()
    }

    /// Execute a single incremental distillation round for `batch` and apply the resulting
    /// delta into `store`, strictly enforcing workspace/topic isolation and the Human Authority Lock.
    ///
    /// Returns `Ok(None)` when disabled or unconfigured (zero-error telemetry-only mode).
    pub async fn distill_batch(
        &self,
        store: Arc<Mutex<GraftStore>>,
        batch: &DistillBatch,
    ) -> Result<Option<DistillApplyStats>> {
        Ok(self
            .distill_batch_with_limits(store, batch, None, None, true)
            .await?
            .map(|outcome| outcome.stats))
    }

    /// Execute a single incremental distillation round for `batch`, returning both the
    /// applied [`DistillApplyStats`] and the final resolved `effective_topic_id` after any
    /// piggybacked `topic_route` decision.
    pub async fn distill_batch_with_outcome(
        &self,
        store: Arc<Mutex<GraftStore>>,
        batch: &DistillBatch,
    ) -> Result<Option<DistillBatchOutcome>> {
        self.distill_batch_with_limits(store, batch, None, None, true)
            .await
    }

    async fn distill_batch_with_limits(
        &self,
        store: Arc<Mutex<GraftStore>>,
        batch: &DistillBatch,
        max_turns_override: Option<usize>,
        max_delta_chars_override: Option<usize>,
        enforce_session_binding: bool,
    ) -> Result<Option<DistillBatchOutcome>> {
        let cfg = self.config();
        if !cfg.is_active() || batch.turns.is_empty() {
            return Ok(None);
        }

        // 1. Resolve display language (off the Tokio worker thread and BEFORE acquiring
        // the SQLite mutex so any one-time OS locale probe never blocks async workers or DB
        // locks), verify the session has not already been rebound to another workspace/topic,
        // validate target topic, and read the compact existing node directory (plus active
        // workspace topics when `effective_allow_topic_routing == true`).
        let ws_id = batch.workspace_id.clone();
        let topic_id = batch.topic_id.clone();
        let initial_allow_topic_routing = batch.allow_topic_routing;
        let log_path_for_read = batch.log_path.to_string_lossy().to_string();
        let configured_lang = cfg.display_language.clone();
        let store_for_read = Arc::clone(&store);
        let maybe_context = tokio::task::spawn_blocking(move || {
            let target_lang = resolve_display_language(configured_lang.as_deref());
            let guard = store_for_read
                .lock()
                .map_err(|e| WatcherError::Sync(format!("store mutex poisoned: {e}")))?;

            let mut effective_allow_topic_routing = initial_allow_topic_routing;
            if enforce_session_binding {
                if let Some(sess) = lookup_session_by_log_path_flexible(&guard, &log_path_for_read)?
                {
                    if sess.workspace_id.as_deref() != Some(ws_id.as_str())
                        || sess.topic_id.as_deref() != Some(topic_id.as_str())
                    {
                        debug!(
                            log_path = %log_path_for_read,
                            batch_workspace = %ws_id,
                            batch_topic = %topic_id,
                            current_workspace = ?sess.workspace_id,
                            current_topic = ?sess.topic_id,
                            "aborting stale distill batch before LLM call: session was rebound"
                        );
                        return Ok(None);
                    }
                    if effective_allow_topic_routing
                        && load_session_meta(&guard, &sess.id)
                            .ok()
                            .flatten()
                            .is_some_and(|m| m.topic_routed)
                    {
                        effective_allow_topic_routing = false;
                    }
                }
            }

            match guard.get_topic(&topic_id) {
                Ok(topic)
                    if topic.workspace_id == ws_id && topic.status != TopicStatus::Archived => {}
                Ok(_) | Err(GraftError::NotFound { .. }) => return Ok(None),
                Err(err) => return Err(WatcherError::Core(err)),
            }
            let nodes = guard.list_nodes(&topic_id)?;
            let globals = guard.list_global_redlines(&ws_id)?;
            let active_topics = if effective_allow_topic_routing {
                let mut summaries = Vec::new();
                let mut all_active: Vec<_> = guard
                    .list_topics(&ws_id, false)?
                    .into_iter()
                    .filter(|t| t.status == TopicStatus::Active)
                    .collect();
                // Ensure current topic is always included within the cap if active.
                if let Some(cur_idx) = all_active.iter().position(|t| t.id == topic_id) {
                    if cur_idx >= MAX_ROUTING_ACTIVE_TOPICS {
                        let cur = all_active.remove(cur_idx);
                        all_active.insert(0, cur);
                    }
                }
                for topic in all_active.into_iter().take(MAX_ROUTING_ACTIVE_TOPICS) {
                    let is_current = topic.id == topic_id;
                    let (node_count, primary_goal_title) = if is_current {
                        (
                            nodes.len(),
                            select_primary_goal(&nodes).map(|g| g.title.clone()),
                        )
                    } else {
                        let t_nodes = guard.list_nodes(&topic.id)?;
                        (
                            t_nodes.len(),
                            select_primary_goal(&t_nodes).map(|g| g.title.clone()),
                        )
                    };
                    summaries.push(ActiveTopicSummary {
                        id: topic.id,
                        title: topic.title,
                        node_count,
                        primary_goal_title,
                        is_current,
                    });
                }
                Some(summaries)
            } else {
                None
            };
            Ok::<_, WatcherError>(Some((
                nodes,
                globals,
                target_lang,
                active_topics,
                effective_allow_topic_routing,
            )))
        })
        .await
        .map_err(|e| WatcherError::Sync(format!("blocking store read join error: {e}")))??;

        let Some((
            topic_nodes,
            global_redlines,
            target_lang,
            active_topics,
            allow_topic_routing,
        )) = maybe_context
        else {
            return Ok(None);
        };

        // 2. Build compact system & user prompts with resolved target language, single-root
        // contract, and optional piggybacked topic routing context.
        let effective_max_turns = max_turns_override.unwrap_or(cfg.max_turns_per_batch).max(1);
        let effective_max_chars = max_delta_chars_override
            .unwrap_or(cfg.max_delta_chars)
            .max(256);
        let system_prompt = build_system_prompt_with_routing(&target_lang, allow_topic_routing);
        let user_prompt = build_user_prompt_with_routing(
            &topic_nodes,
            &global_redlines,
            &batch.turns,
            effective_max_turns,
            effective_max_chars,
            &target_lang,
            active_topics.as_deref(),
        );

        // 3. Call configured provider (HTTP or local headless CLI) with bounded timeout & I/O.
        let raw_content = self
            .invoke_provider_with_prompts(&cfg, &system_prompt, &user_prompt)
            .await?;

        // 4. Extract strict JSON `DistillDelta` (handling markdown fences & prose).
        let delta = parse_distill_delta_json(&raw_content)?;

        // 5. Re-verify BOTH session binding (preventing stale in-flight batches from clobbering
        // manual rebinds or Turn-N `BriefHeader` rebinds) AND topic active status, safely apply
        // any piggybacked `topic_route` BEFORE node/edge mutations, persist sticky binding,
        // then apply delta to SQLite with strict topic isolation & Human Authority Lock.
        let workspace_id = batch.workspace_id.clone();
        let topic_id = batch.topic_id.clone();
        let source = batch.source;
        let ext_sid = batch.external_session_id.clone();
        let log_path_str = batch.log_path.to_string_lossy().to_string();
        let store_for_write = Arc::clone(&store);

        let maybe_outcome = tokio::task::spawn_blocking(move || {
            let guard = store_for_write
                .lock()
                .map_err(|e| WatcherError::Sync(format!("store mutex poisoned: {e}")))?;

            let mut effective_allow_topic_routing = allow_topic_routing;
            if enforce_session_binding {
                if let Some(sess) = lookup_session_by_log_path_flexible(&guard, &log_path_str)? {
                    if sess.workspace_id.as_deref() != Some(workspace_id.as_str())
                        || sess.topic_id.as_deref() != Some(topic_id.as_str())
                    {
                        debug!(
                            log_path = %log_path_str,
                            batch_workspace = %workspace_id,
                            batch_topic = %topic_id,
                            current_workspace = ?sess.workspace_id,
                            current_topic = ?sess.topic_id,
                            "aborting stale in-flight distill batch after LLM call: session was rebound"
                        );
                        return Ok(None);
                    }
                    if effective_allow_topic_routing
                        && load_session_meta(&guard, &sess.id)
                            .ok()
                            .flatten()
                            .is_some_and(|m| m.topic_routed)
                    {
                        effective_allow_topic_routing = false;
                    }
                }
            }

            let current_topic = match guard.get_topic(&topic_id) {
                Ok(topic)
                    if topic.workspace_id == workspace_id
                        && topic.status != TopicStatus::Archived =>
                {
                    topic
                }
                Ok(_) | Err(GraftError::NotFound { .. }) => return Ok(None),
                Err(err) => return Err(WatcherError::Core(err)),
            };

            if delta.is_empty() || (!effective_allow_topic_routing && !delta.has_graph_mutations())
            {
                return Ok(Some(DistillBatchOutcome {
                    effective_topic_id: current_topic.id,
                    topic_routed: false,
                    stats: DistillApplyStats::default(),
                }));
            }

            let mut effective_topic_id = current_topic.id.clone();
            let mut route_applied = false;

            if effective_allow_topic_routing {
                if let Some(ref route) = delta.topic_route {
                    match route.action {
                        TopicRouteAction::Reuse => {
                            if let Some(target_tid) =
                                route.topic_id.as_deref().map(str::trim).filter(|s| !s.is_empty())
                            {
                                match guard.get_topic(target_tid) {
                                    Ok(target)
                                        if target.workspace_id == workspace_id
                                            && target.status == TopicStatus::Active =>
                                    {
                                        effective_topic_id = target.id;
                                        route_applied = true;
                                    }
                                    Ok(target) => {
                                        warn!(
                                            target_topic_id = %target.id,
                                            target_workspace = %target.workspace_id,
                                            expected_workspace = %workspace_id,
                                            target_status = %target.status,
                                            "distiller ignored invalid topic_route reuse target"
                                        );
                                    }
                                    Err(err) => {
                                        warn!(
                                            target_topic_id = %target_tid,
                                            error = %err,
                                            "distiller ignored topic_route reuse for missing topic"
                                        );
                                    }
                                }
                            }
                        }
                        TopicRouteAction::Create => {
                            if let Some(clean_title) = route
                                .title
                                .as_deref()
                                .and_then(sanitize_topic_route_title)
                            {
                                match guard.create_topic(&workspace_id, &clean_title, "", false) {
                                    Ok(created) => {
                                        info!(
                                            workspace_id = %workspace_id,
                                            topic_id = %created.id,
                                            title = %created.title,
                                            "distiller created new topic via piggybacked topic_route"
                                        );
                                        effective_topic_id = created.id;
                                        route_applied = true;
                                    }
                                    Err(err) => {
                                        warn!(
                                            workspace_id = %workspace_id,
                                            title = %clean_title,
                                            error = %err,
                                            "distiller failed to create topic via topic_route; falling back to current topic"
                                        );
                                    }
                                }
                            }
                        }
                        TopicRouteAction::RenameCurrent => {
                            let is_active_topic = current_topic.status == TopicStatus::Active;
                            let is_placeholder = is_placeholder_topic_title(&current_topic.title);
                            let is_empty_topic = guard.list_nodes(&current_topic.id)?.is_empty();
                            let self_canon = canonicalize_workspace_path(&log_path_str)
                                .to_string_lossy()
                                .to_string();
                            let shared_with_other_session = guard
                                .list_sessions(Some(&workspace_id), true, usize::MAX)?
                                .into_iter()
                                .any(|sess| {
                                    if sess.topic_id.as_deref() != Some(current_topic.id.as_str()) {
                                        return false;
                                    }
                                    let is_self = sess.log_path == log_path_str
                                        || canonicalize_workspace_path(&sess.log_path)
                                            .to_string_lossy()
                                            == self_canon.as_str();
                                    !is_self
                                });

                            if is_active_topic
                                && is_placeholder
                                && is_empty_topic
                                && !shared_with_other_session
                            {
                                if let Some(clean_title) = route
                                    .title
                                    .as_deref()
                                    .and_then(sanitize_topic_route_title)
                                {
                                    match guard.rename_topic(&current_topic.id, &clean_title) {
                                        Ok(renamed) => {
                                            info!(
                                                workspace_id = %workspace_id,
                                                topic_id = %renamed.id,
                                                title = %renamed.title,
                                                "distiller renamed placeholder topic via piggybacked topic_route"
                                            );
                                            route_applied = true;
                                        }
                                        Err(err) => {
                                            warn!(
                                                topic_id = %current_topic.id,
                                                title = %clean_title,
                                                error = %err,
                                                "distiller failed to rename placeholder topic"
                                            );
                                        }
                                    }
                                }
                            } else {
                                debug!(
                                    topic_id = %current_topic.id,
                                    current_title = %current_topic.title,
                                    is_placeholder,
                                    is_empty_topic,
                                    shared_with_other_session,
                                    "distiller ignored topic_route rename_current on non-placeholder, populated, or shared topic"
                                );
                            }
                        }
                    }
                }

                // Persist sticky session-topic binding BEFORE applying nodes/edges when
                // `topic_route` resolved cleanly.
                if route_applied {
                    persist_session_topic_rebind(
                        &guard,
                        &log_path_str,
                        &workspace_id,
                        &effective_topic_id,
                    );
                }
            }

            let stats = if delta.has_graph_mutations() {
                apply_distill_delta(
                    &guard,
                    &workspace_id,
                    &effective_topic_id,
                    source,
                    ext_sid.as_deref(),
                    &delta,
                )
            } else {
                DistillApplyStats::default()
            };

            let topic_routed = effective_allow_topic_routing
                && (route_applied || stats.nodes_created > 0 || stats.nodes_updated > 0);
            if topic_routed && !route_applied {
                persist_session_topic_rebind(
                    &guard,
                    &log_path_str,
                    &workspace_id,
                    &effective_topic_id,
                );
            }

            Ok::<_, WatcherError>(Some(DistillBatchOutcome {
                effective_topic_id,
                topic_routed,
                stats,
            }))
        })
        .await
        .map_err(|e| WatcherError::Sync(format!("blocking store write join error: {e}")))??;

        Ok(maybe_outcome)
    }

    /// Shared prompt invocation helper reusing ALL configured HTTP (`OpenAiCompatible`,
    /// `Gemini`, `Ollama`) and local headless CLI (`GeminiCli`, `AgyCli`) backends with
    /// `INTERNAL_DISTILL_SENTINEL`, isolated `0700` sandboxes, timeouts, and O(N) envelope
    /// unwrapping. Used by both graph distillation and batch display translation.
    pub(crate) async fn invoke_prompt(
        &self,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<String> {
        let cfg = self.config();
        self.invoke_provider_with_prompts(&cfg, system_prompt, user_prompt)
            .await
    }

    async fn invoke_provider_with_prompts(
        &self,
        cfg: &DistillerConfig,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<String> {
        let timeout = Duration::from_millis(cfg.request_timeout_ms.max(500));
        match cfg.provider {
            DistillerProvider::OpenAiCompatible => {
                let url = build_openai_url(&cfg.base_url);
                let api_key = cfg
                    .api_key
                    .as_deref()
                    .map(str::trim)
                    .filter(|k| !k.is_empty())
                    .ok_or_else(|| {
                        WatcherError::Distill("missing api_key for OpenAiCompatible".to_string())
                    })?;

                let body = json!({
                    "model": cfg.model.trim(),
                    "temperature": 0.0,
                    "response_format": { "type": "json_object" },
                    "messages": [
                        { "role": "system", "content": system_prompt },
                        { "role": "user", "content": user_prompt }
                    ]
                });

                let resp = self
                    .client
                    .post(&url)
                    .timeout(timeout)
                    .bearer_auth(api_key)
                    .json(&body)
                    .send()
                    .await?;

                let status = resp.status();
                let resp_text = read_bounded_response_text(resp, MAX_HTTP_RESPONSE_BYTES).await?;
                if !status.is_success() {
                    return Err(WatcherError::Distill(format!(
                        "OpenAI-compatible endpoint returned HTTP {}: {}",
                        status.as_u16(),
                        truncate_chars(&resp_text, 240)
                    )));
                }
                extract_openai_response_text(&resp_text)
            }
            DistillerProvider::Gemini => {
                let url = build_gemini_url(&cfg.base_url, &cfg.model);
                let api_key = cfg
                    .api_key
                    .as_deref()
                    .map(str::trim)
                    .filter(|k| !k.is_empty())
                    .ok_or_else(|| {
                        WatcherError::Distill("missing api_key for Gemini".to_string())
                    })?;

                let body = json!({
                    "systemInstruction": {
                        "parts": [{ "text": system_prompt }]
                    },
                    "contents": [
                        {
                            "role": "user",
                            "parts": [{ "text": user_prompt }]
                        }
                    ],
                    "generationConfig": {
                        "temperature": 0.0,
                        "responseMimeType": "application/json"
                    }
                });

                let resp = self
                    .client
                    .post(&url)
                    .timeout(timeout)
                    .header("x-goog-api-key", api_key)
                    .json(&body)
                    .send()
                    .await?;

                let status = resp.status();
                let resp_text = read_bounded_response_text(resp, MAX_HTTP_RESPONSE_BYTES).await?;
                if !status.is_success() {
                    return Err(WatcherError::Distill(format!(
                        "Gemini endpoint returned HTTP {}: {}",
                        status.as_u16(),
                        truncate_chars(&resp_text, 240)
                    )));
                }
                extract_gemini_response_text(&resp_text)
            }
            DistillerProvider::Ollama => {
                let url = build_ollama_url(&cfg.base_url);
                let body = json!({
                    "model": cfg.model.trim(),
                    "stream": false,
                    "format": "json",
                    "options": { "temperature": 0.0 },
                    "messages": [
                        { "role": "system", "content": system_prompt },
                        { "role": "user", "content": user_prompt }
                    ]
                });

                let mut req = self.client.post(&url).timeout(timeout).json(&body);
                if let Some(key) = cfg
                    .api_key
                    .as_deref()
                    .map(str::trim)
                    .filter(|k| !k.is_empty())
                {
                    req = req.bearer_auth(key);
                }

                let resp = req.send().await?;
                let status = resp.status();
                let resp_text = read_bounded_response_text(resp, MAX_HTTP_RESPONSE_BYTES).await?;
                if !status.is_success() {
                    return Err(WatcherError::Distill(format!(
                        "Ollama endpoint returned HTTP {}: {}",
                        status.as_u16(),
                        truncate_chars(&resp_text, 240)
                    )));
                }
                extract_ollama_response_text(&resp_text)
            }
            DistillerProvider::GeminiCli | DistillerProvider::AgyCli => {
                self.invoke_cli_provider(cfg, system_prompt, user_prompt)
                    .await
            }
        }
    }

    async fn invoke_cli_provider(
        &self,
        cfg: &DistillerConfig,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<String> {
        let binary_path = detect_cli_binary(cfg.provider, cfg.effective_cli_path()).ok_or_else(
            || {
                WatcherError::Distill(format!(
                    "local CLI binary not found for provider {:?}",
                    cfg.provider
                ))
            },
        )?;

        let model_opt = validate_cli_model(&cfg.model)?;
        let sandbox = DistillSandboxDir::create_unique()?;
        let timeout_ms = cfg.effective_cli_timeout_ms();
        let timeout = Duration::from_millis(timeout_ms);
        let timeout_secs = timeout.as_secs().clamp(1, MAX_CLI_DISTILL_TIMEOUT_MS / 1000);

        let mut cmd = tokio::process::Command::new(&binary_path);
        cmd.current_dir(sandbox.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .env("NO_COLOR", "1")
            .env("LANG", "en_US.UTF-8")
            .env("LC_CTYPE", "UTF-8");

        match cfg.provider {
            DistillerProvider::GeminiCli => {
                cmd.arg("-p")
                    .arg(GEMINI_CLI_INSTRUCTION)
                    .arg("--output-format")
                    .arg("json");
                if let Some(model) = model_opt {
                    cmd.arg("-m").arg(model);
                }
            }
            DistillerProvider::AgyCli => {
                cmd.arg("--input-format")
                    .arg("text")
                    .arg("--output-format")
                    .arg("json")
                    .arg("--disable-slash-commands")
                    .arg("--print-timeout")
                    .arg(format!("{timeout_secs}s"));
                if let Some(model) = model_opt {
                    cmd.arg("--model").arg(model);
                } else {
                    cmd.arg("--effort").arg("low");
                }
            }
            _ => unreachable!("invoke_cli_provider called for non-CLI provider"),
        }

        let stdin_payload = format!("{INTERNAL_DISTILL_SENTINEL}\n{system_prompt}\n\n{user_prompt}");

        let mut child = cmd.spawn().map_err(|err| {
            WatcherError::Distill(format!(
                "failed to spawn CLI distiller `{}`: {err}",
                binary_path.display()
            ))
        })?;

        let mut child_stdin = child.stdin.take();
        let child_stdout = child.stdout.take();
        let child_stderr = child.stderr.take();

        let run_result = tokio::time::timeout(timeout, async {
            let write_fut = async {
                if let Some(mut stdin) = child_stdin.take() {
                    if let Err(err) = stdin.write_all(stdin_payload.as_bytes()).await {
                        if err.kind() != std::io::ErrorKind::BrokenPipe {
                            return Err(WatcherError::Distill(format!(
                                "failed writing prompt to CLI distiller stdin: {err}"
                            )));
                        }
                    }
                    let _ = stdin.shutdown().await;
                    drop(stdin);
                }
                Ok::<(), WatcherError>(())
            };

            let stdout_fut = async {
                match child_stdout {
                    Some(out) => read_bounded_stream(out, MAX_HTTP_RESPONSE_BYTES).await,
                    None => Ok(Vec::new()),
                }
            };

            let stderr_fut = async {
                match child_stderr {
                    Some(err_stream) => {
                        read_capped_drain_stream(err_stream, MAX_CLI_STDERR_BYTES).await
                    }
                    None => Ok(Vec::new()),
                }
            };

            let (_, stdout_bytes, stderr_bytes) =
                tokio::try_join!(write_fut, stdout_fut, stderr_fut)?;
            let status = child.wait().await.map_err(|err| {
                WatcherError::Distill(format!("failed waiting on CLI distiller process: {err}"))
            })?;
            Ok::<_, WatcherError>((status, stdout_bytes, stderr_bytes))
        })
        .await;

        let (status, stdout_bytes, stderr_bytes) = match run_result {
            Ok(Ok(triple)) => triple,
            Ok(Err(err)) => {
                // Ensure runaway/overflowing child is terminated and reaped immediately.
                let _ = child.kill().await;
                let _ = child.wait().await;
                return Err(err);
            }
            Err(_) => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                return Err(WatcherError::Distill(format!(
                    "CLI distiller ({:?}) timed out after {}ms",
                    cfg.provider, timeout_ms
                )));
            }
        };

        let stderr_str = String::from_utf8_lossy(&stderr_bytes);

        if !status.success() {
            let stdout_lossy = String::from_utf8_lossy(&stdout_bytes);
            let code_desc = status
                .code()
                .map(|c| c.to_string())
                .unwrap_or_else(|| "signal".to_string());
            let cleaned_stderr = strip_ansi_and_cr(&stderr_str);
            let detail = if !cleaned_stderr.trim().is_empty() {
                truncate_chars(cleaned_stderr.trim(), 240)
            } else if let Some(json_err) = extract_cli_envelope_error(&stdout_lossy) {
                truncate_chars(&json_err, 240)
            } else {
                let cleaned_stdout = strip_ansi_and_cr(&stdout_lossy);
                truncate_chars(cleaned_stdout.trim(), 240)
            };
            return Err(WatcherError::Distill(format!(
                "CLI distiller ({:?}) exited with code {code_desc}: {detail}",
                cfg.provider
            )));
        }

        let stdout_str = String::from_utf8(stdout_bytes).map_err(|err| {
            WatcherError::Distill(format!("CLI distiller stdout was not valid UTF-8: {err}"))
        })?;

        extract_cli_response_text(&stdout_str)
    }
}

/// Backfill-distill an existing session transcript from offset 0 into `(workspace_id, topic_id)`.
///
/// - Returns `Err(WatcherError::Config(_))` immediately when the distiller is disabled
///   or unconfigured (so UI callers receive a clear actionable error rather than a silent skip).
/// - Validates that `topic_id` exists, belongs to `workspace_id`, and is not archived
///   before reading disk or returning empty-turn stats (`Ok(None)` when skipped).
/// - Skips internal Graft distillation transcripts (`is_internal_distill == true`) cleanly.
/// - Returns `Ok(Some(DistillApplyStats::default()))` without invoking the CLI/LLM when
///   the transcript contains no user/assistant turns.
/// - Selects up to the most recent `max_turns.clamp(1, 60)` turns and runs
///   [`Distiller::distill_batch`] (inheriting archived-topic guards, cross-workspace
///   isolation, and strict Human Authority Lock enforcement).
pub async fn distill_session_backfill(
    store: Arc<Mutex<GraftStore>>,
    distiller: &Distiller,
    log_path: &Path,
    source: AgentSource,
    workspace_id: &str,
    topic_id: &str,
    max_turns: usize,
) -> Result<Option<DistillApplyStats>> {
    // 1. Fail fast with a clear configuration error when disabled or unconfigured.
    let cfg = distiller.config();
    if !cfg.enabled {
        return Err(WatcherError::Config(
            "distiller is disabled; enable a distiller backend before backfilling a session"
                .to_string(),
        ));
    }
    if !cfg.is_active() {
        let reason = if cfg.provider.is_cli() {
            format!(
                "CLI distiller ({:?}) binary was not found or cli_path is invalid",
                cfg.provider
            )
        } else {
            format!(
                "distiller ({:?}) is not configured (verify base_url, model, and api_key)",
                cfg.provider
            )
        };
        return Err(WatcherError::Config(reason));
    }

    // 2. Enforce topic existence, workspace ownership, and non-archived guard BEFORE
    //    parsing disk or taking the empty-turns fast path.
    let ws_id_check = workspace_id.to_string();
    let topic_id_check = topic_id.to_string();
    let store_for_check = Arc::clone(&store);
    let topic_active = tokio::task::spawn_blocking(move || {
        let guard = store_for_check
            .lock()
            .map_err(|e| WatcherError::Sync(format!("store mutex poisoned: {e}")))?;
        match guard.get_topic(&topic_id_check) {
            Ok(topic)
                if topic.workspace_id == ws_id_check && topic.status != TopicStatus::Archived =>
            {
                Ok(true)
            }
            Ok(_) | Err(GraftError::NotFound { .. }) => Ok(false),
            Err(err) => Err(WatcherError::Core(err)),
        }
    })
    .await
    .map_err(|e| WatcherError::Sync(format!("backfill topic check join error: {e}")))??;

    if !topic_active {
        return Ok(None);
    }

    // 3. Parse session transcript off the async runtime.
    let path_owned = log_path.to_path_buf();
    let delta = tokio::task::spawn_blocking(move || {
        parse_transcript_incremental(source, &path_owned, IncrementalCursor::default())
    })
    .await
    .map_err(|e| WatcherError::Sync(format!("backfill transcript parse join error: {e}")))??;

    if delta.is_internal_distill || delta.is_subagent {
        return Ok(None);
    }

    if delta.turns.is_empty() {
        return Ok(Some(DistillApplyStats::default()));
    }

    let clamped_turns = max_turns.clamp(1, MAX_BACKFILL_TURNS);
    let selected_turns = if delta.turns.len() > clamped_turns {
        delta.turns[delta.turns.len() - clamped_turns..].to_vec()
    } else {
        delta.turns
    };

    let batch = DistillBatch {
        session_key: log_path.to_string_lossy().to_string(),
        workspace_id: workspace_id.to_string(),
        topic_id: topic_id.to_string(),
        source,
        log_path: log_path.to_path_buf(),
        external_session_id: delta.external_session_id,
        turns: selected_turns,
        allow_topic_routing: false,
    };

    let backfill_max_chars = cfg
        .max_delta_chars
        .clamp(MIN_BACKFILL_DELTA_CHARS, MAX_BACKFILL_DELTA_CHARS);

    Ok(distiller
        .distill_batch_with_limits(
            store,
            &batch,
            Some(clamped_turns),
            Some(backfill_max_chars),
            false,
        )
        .await?
        .map(|outcome| outcome.stats))
}

fn validate_cli_model(raw: &str) -> Result<Option<&str>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.starts_with('-') || trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(WatcherError::Distill(format!(
            "rejected unsafe CLI model identifier: `{}`",
            truncate_chars(trimmed, 80)
        )));
    }
    Ok(Some(trimmed))
}

/// Per-invocation isolated empty sandbox directory (`0700` on Unix) created atomically
/// with a unique UUID name and automatically removed on drop.
struct DistillSandboxDir {
    path: PathBuf,
}

impl DistillSandboxDir {
    fn create_unique() -> Result<Self> {
        let base = std::env::temp_dir();
        for _ in 0..8 {
            let path = base.join(format!("graft-distill-sandbox-{}", uuid::Uuid::new_v4()));
            let create_res = {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::DirBuilderExt;
                    let mut builder = std::fs::DirBuilder::new();
                    builder.recursive(false).mode(0o700);
                    builder.create(&path)
                }
                #[cfg(not(unix))]
                {
                    std::fs::DirBuilder::new().recursive(false).create(&path)
                }
            };
            match create_res {
                Ok(()) => {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        let meta = std::fs::symlink_metadata(&path)?;
                        if meta.file_type().is_symlink() || !meta.is_dir() {
                            return Err(WatcherError::Distill(format!(
                                "distill sandbox `{}` is not a regular directory",
                                path.display()
                            )));
                        }
                        let mode = meta.permissions().mode() & 0o777;
                        if mode & 0o077 != 0 {
                            let _ = std::fs::remove_dir_all(&path);
                            return Err(WatcherError::Distill(format!(
                                "distill sandbox `{}` had permissive mode {:o}",
                                path.display(),
                                mode
                            )));
                        }
                    }
                    return Ok(Self { path });
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err.into()),
            }
        }
        Err(WatcherError::Distill(
            "failed to allocate unique isolated distill sandbox directory".to_string(),
        ))
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for DistillSandboxDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

async fn read_bounded_stream<R: AsyncRead + Unpin>(
    mut reader: R,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let n = reader.read(&mut chunk).await.map_err(|err| {
            WatcherError::Distill(format!("failed reading CLI distiller stdout: {err}"))
        })?;
        if n == 0 {
            break;
        }
        if buf.len().saturating_add(n) > max_bytes {
            return Err(WatcherError::Distill(format!(
                "CLI distiller stdout exceeded {max_bytes}-byte limit"
            )));
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    Ok(buf)
}

async fn read_capped_drain_stream<R: AsyncRead + Unpin>(
    mut reader: R,
    cap_bytes: usize,
) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let n = reader.read(&mut chunk).await.map_err(|err| {
            WatcherError::Distill(format!("failed reading CLI distiller stderr: {err}"))
        })?;
        if n == 0 {
            break;
        }
        if buf.len() < cap_bytes {
            let take = (cap_bytes - buf.len()).min(n);
            buf.extend_from_slice(&chunk[..take]);
        }
    }
    Ok(buf)
}

/// Strip ANSI CSI/OSC escape sequences and normalize `\r` spinner redraws to `\n`
/// so CLI JSON envelopes preceded by terminal progress output parse cleanly.
fn strip_ansi_and_cr(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\x1b' => match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    // CSI sequence ends at final byte 0x40..=0x7E (`@`..=`~`).
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    chars.next();
                    // OSC sequence ends at BEL (`\x07`) or ST (`\x1b\\`).
                    while let Some(c) = chars.next() {
                        if c == '\x07' {
                            break;
                        }
                        if c == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                Some(_) => {
                    chars.next();
                }
                None => {}
            },
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                out.push('\n');
            }
            other => out.push(other),
        }
    }
    out
}

/// Extract candidate balanced `{ ... }` slices (including multi-line pretty-printed
/// JSON objects) in O(N) time, tolerating leading chatter, quotes outside JSON, and
/// unmatched braces in preceding prose. Returns spans ordered from LAST to FIRST
/// because CLIs emit progress chatter before the terminal JSON envelope.
const MAX_TRACKED_CLI_DEPTH: usize = 8;

/// Single-pass O(N) collector of balanced `{ ... }` slices bucketed by remaining brace
/// depth (`0..=MAX_TRACKED_CLI_DEPTH`), using bounded `VecDeque` ring buffers per depth.
///
/// Guarantees:
/// - Inner nested objects (depth > 0) can NEVER evict outer spans at depth 0.
/// - Ring-buffer eviction keeps the *last* `MAX_JSON_CANDIDATES` spans per depth so
///   65+ leading chatter/NDJSON objects never drop the terminal CLI JSON envelope.
/// - Trailing unmatched `{` characters in stderr/stdout chatter never discard
///   already-closed depth-0 envelopes.
/// - Strictly O(N) time and constant bounded memory on adversarial 2 MiB inputs.
fn collect_cli_json_candidates_by_depth(cleaned: &str) -> Vec<Vec<(usize, usize)>> {
    let mut buckets: Vec<VecDeque<(usize, usize)>> = (0..=MAX_TRACKED_CLI_DEPTH)
        .map(|_| VecDeque::new())
        .collect();
    let mut stack: Vec<usize> = Vec::new();
    let mut overflow_depth: usize = 0;
    let mut in_string = false;
    let mut escaped = false;

    for (idx, ch) in cleaned.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }

        match ch {
            '"' if !stack.is_empty() || overflow_depth > 0 => {
                in_string = true;
            }
            '{' => {
                if stack.len() < MAX_BRACE_STACK_DEPTH {
                    stack.push(idx);
                } else {
                    overflow_depth = overflow_depth.saturating_add(1);
                }
            }
            '}' => {
                if overflow_depth > 0 {
                    overflow_depth -= 1;
                } else if let Some(start) = stack.pop() {
                    let rem_depth = stack.len();
                    if rem_depth <= MAX_TRACKED_CLI_DEPTH {
                        let bucket = &mut buckets[rem_depth];
                        if bucket.len() >= MAX_JSON_CANDIDATES {
                            bucket.pop_front();
                        }
                        bucket.push_back((start, idx + ch.len_utf8()));
                    }
                }
            }
            _ => {}
        }
    }

    buckets
        .into_iter()
        .map(|deque| deque.into_iter().rev().collect())
        .collect()
}

/// Bounded O(N) fallback for inputs where leading prose contained BOTH an unmatched `{`
/// AND an unclosed `"` before a pretty-printed JSON block. Only inspects the last few
/// minimally-indented `{`-starting lines so inner indented array/object items never
/// shadow the enclosing outer JSON envelope.
fn collect_fallback_outer_line_json_spans(cleaned: &str) -> Vec<(usize, usize)> {
    let mut line_starts: Vec<(usize, usize)> = Vec::new();
    let mut offset = 0usize;

    for line in cleaned.split_inclusive('\n') {
        let indent = line.len() - line.trim_start_matches([' ', '\t']).len();
        if line[indent..].starts_with('{') {
            line_starts.push((offset + indent, indent));
        }
        offset += line.len();
    }

    if line_starts.is_empty() {
        return Vec::new();
    }

    // Prioritize shallowest-indented `{` lines first (outermost envelopes), and within
    // the same indentation level prefer later lines first (terminal envelope over chatter).
    line_starts.sort_by_key(|&(pos, indent)| (indent, std::cmp::Reverse(pos)));

    let mut spans = Vec::new();
    let mut remaining_budget = cleaned.len().min(MAX_HTTP_RESPONSE_BYTES);
    for (start, _) in line_starts.into_iter().take(8) {
        if remaining_budget == 0 {
            break;
        }
        if let Some(end) = find_matching_brace_end_bounded(cleaned, start, &mut remaining_budget) {
            spans.push((start, end));
        }
    }
    spans
}

fn find_matching_brace_end_bounded(
    input: &str,
    start: usize,
    remaining_budget: &mut usize,
) -> Option<usize> {
    let mut depth: usize = 0;
    let mut in_string = false;
    let mut escaped = false;

    for (rel_idx, ch) in input[start..].char_indices() {
        let char_len = ch.len_utf8();
        if *remaining_budget < char_len {
            *remaining_budget = 0;
            return None;
        }
        *remaining_budget -= char_len;

        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }

        match ch {
            '"' => {
                in_string = true;
            }
            '{' => {
                depth += 1;
            }
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(start + rel_idx + char_len);
                }
            }
            _ => {}
        }
    }
    None
}

fn is_strictly_nested_in(span: (usize, usize), enclosing: &[(usize, usize)]) -> bool {
    enclosing
        .iter()
        .any(|&(os, oe)| os <= span.0 && span.1 <= oe && (os, oe) != span)
}

fn extract_cli_envelope_error(raw: &str) -> Option<String> {
    let cleaned = strip_ansi_and_cr(raw);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        if let Some(err) = extract_error_from_json_value(&v) {
            return Some(err);
        }
        // Full string is already a valid JSON object without an error; do not inspect nested fields.
        if v.is_object() {
            return None;
        }
    }

    let mut valid_enclosing: Vec<(usize, usize)> = Vec::new();
    let mut parse_budget = MAX_HTTP_RESPONSE_BYTES.saturating_mul(4);

    for depth_spans in collect_cli_json_candidates_by_depth(trimmed) {
        for span in depth_spans {
            if is_strictly_nested_in(span, &valid_enclosing) {
                continue;
            }
            let len = span.1.saturating_sub(span.0);
            if len > parse_budget {
                continue;
            }
            parse_budget = parse_budget.saturating_sub(len);
            if let Ok(v) = serde_json::from_str::<Value>(&trimmed[span.0..span.1]) {
                if v.is_object() {
                    valid_enclosing.push(span);
                }
                if let Some(err) = extract_error_from_json_value(&v) {
                    return Some(err);
                }
            }
        }
    }

    for span in collect_fallback_outer_line_json_spans(trimmed) {
        if is_strictly_nested_in(span, &valid_enclosing) {
            continue;
        }
        let len = span.1.saturating_sub(span.0);
        if len > parse_budget {
            continue;
        }
        parse_budget = parse_budget.saturating_sub(len);
        if let Ok(v) = serde_json::from_str::<Value>(&trimmed[span.0..span.1]) {
            if v.is_object() {
                valid_enclosing.push(span);
            }
            if let Some(err) = extract_error_from_json_value(&v) {
                return Some(err);
            }
        }
    }
    None
}

fn extract_nonempty_error_field(obj: &serde_json::Map<String, Value>) -> Option<String> {
    let err_val = obj.get("error")?;
    match err_val {
        Value::Null | Value::Bool(false) => None,
        Value::Bool(true) => Some("error=true".to_string()),
        Value::String(s) => {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        }
        Value::Object(map) => {
            if map.is_empty() {
                return None;
            }
            if let Some(msg) = map
                .get("message")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                return Some(msg.to_string());
            }
            Some(truncate_chars(&err_val.to_string(), 240))
        }
        Value::Array(arr) => {
            if arr.is_empty() {
                None
            } else {
                Some(truncate_chars(&err_val.to_string(), 240))
            }
        }
        Value::Number(_) => Some(err_val.to_string()),
    }
}

fn looks_like_node_op(obj: &serde_json::Map<String, Value>) -> bool {
    obj.contains_key("kind") && obj.contains_key("title")
}

fn extract_error_from_json_value(v: &Value) -> Option<String> {
    let obj = v.as_object()?;
    if let Some(err_msg) = extract_nonempty_error_field(obj) {
        return Some(err_msg);
    }
    if obj.get("is_error").and_then(Value::as_bool) == Some(true) {
        for key in ["result", "response", "message", "text"] {
            if let Some(s) = obj
                .get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                return Some(s.to_string());
            }
        }
        return Some("is_error=true".to_string());
    }
    if !looks_like_node_op(obj) {
        if let Some(status) = obj.get("status").and_then(Value::as_str) {
            if !status.eq_ignore_ascii_case("SUCCESS") && !status.eq_ignore_ascii_case("OK") {
                return Some(format!("status={status}"));
            }
        }
    }
    if let Some(res_obj) = obj.get("result").and_then(Value::as_object) {
        if let Some(nested_err) = extract_error_from_json_value(&Value::Object(res_obj.clone())) {
            return Some(nested_err);
        }
    }
    None
}

fn is_delta_object(map: &serde_json::Map<String, Value>) -> bool {
    DELTA_SCHEMA_KEYS.iter().any(|k| map.contains_key(*k))
}

fn is_known_structured_payload(map: &serde_json::Map<String, Value>) -> bool {
    is_delta_object(map) || map.contains_key("translations")
}

enum CliEnvelopeMatch {
    Matched(Result<String>),
    BareEmptyObject,
    Unrelated,
}

fn unwrap_cli_json_envelope(v: &Value) -> CliEnvelopeMatch {
    let Some(obj) = v.as_object() else {
        return CliEnvelopeMatch::Unrelated;
    };

    if obj.is_empty() {
        return CliEnvelopeMatch::BareEmptyObject;
    }

    // Check explicit `is_error`, non-empty `error`, or non-success envelope `status` first.
    if obj.get("is_error").and_then(Value::as_bool) == Some(true) {
        let err_msg = extract_error_from_json_value(v)
            .unwrap_or_else(|| "CLI returned is_error=true".to_string());
        return CliEnvelopeMatch::Matched(Err(WatcherError::Distill(format!(
            "CLI distiller returned error envelope: {}",
            truncate_chars(&err_msg, 240)
        ))));
    }
    if let Some(err_msg) = extract_nonempty_error_field(obj) {
        return CliEnvelopeMatch::Matched(Err(WatcherError::Distill(format!(
            "CLI distiller returned error envelope: {}",
            truncate_chars(&err_msg, 240)
        ))));
    }
    if !looks_like_node_op(obj) {
        if let Some(status) = obj.get("status").and_then(Value::as_str) {
            if !status.eq_ignore_ascii_case("SUCCESS") && !status.eq_ignore_ascii_case("OK") {
                let err_msg = extract_error_from_json_value(v)
                    .unwrap_or_else(|| format!("CLI returned status={status}"));
                return CliEnvelopeMatch::Matched(Err(WatcherError::Distill(format!(
                    "CLI distiller returned error envelope: {}",
                    truncate_chars(&err_msg, 240)
                ))));
            }
        }
    }

    if let Some(structured) = obj.get("structured_output").and_then(Value::as_object) {
        if is_known_structured_payload(structured) {
            return CliEnvelopeMatch::Matched(Ok(Value::Object(structured.clone()).to_string()));
        }
    }
    if let Some(resp_val) = obj.get("response") {
        if let Some(resp) = resp_val.as_str() {
            return CliEnvelopeMatch::Matched(Ok(resp.to_string()));
        }
        if let Some(resp_obj) = resp_val.as_object() {
            if is_known_structured_payload(resp_obj) || resp_obj.is_empty() {
                return CliEnvelopeMatch::Matched(Ok(Value::Object(resp_obj.clone()).to_string()));
            }
        }
    }
    if let Some(text) = obj.get("text").and_then(Value::as_str) {
        return CliEnvelopeMatch::Matched(Ok(text.to_string()));
    }
    if let Some(res_val) = obj.get("result") {
        if let Some(res_str) = res_val.as_str() {
            return CliEnvelopeMatch::Matched(Ok(res_str.to_string()));
        }
        if let Some(res_obj) = res_val.as_object() {
            match unwrap_cli_json_envelope(&Value::Object(res_obj.clone())) {
                CliEnvelopeMatch::Matched(res) => return CliEnvelopeMatch::Matched(res),
                CliEnvelopeMatch::BareEmptyObject => return CliEnvelopeMatch::BareEmptyObject,
                CliEnvelopeMatch::Unrelated => {}
            }
        }
    }
    if is_known_structured_payload(obj) {
        return CliEnvelopeMatch::Matched(Ok(v.to_string()));
    }
    CliEnvelopeMatch::Unrelated
}

fn extract_cli_response_text(stdout: &str) -> Result<String> {
    let cleaned = strip_ansi_and_cr(stdout);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return Err(WatcherError::Distill(
            "CLI distiller returned empty stdout".to_string(),
        ));
    }

    let mut saw_bare_empty = false;

    // 1. Direct JSON object envelope (standard `gemini --output-format json` / `agy --output-format json`).
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        match unwrap_cli_json_envelope(&v) {
            CliEnvelopeMatch::Matched(res) => return res,
            CliEnvelopeMatch::BareEmptyObject => return Ok("{}".to_string()),
            CliEnvelopeMatch::Unrelated => {
                // Entire stdout is already a single valid JSON object that is neither a
                // CLI envelope nor a DistillDelta; do not descend into its nested children.
                if v.is_object() {
                    return Ok(trimmed.to_string());
                }
            }
        }
    }

    // 2. Depth-ordered (outermost first, last-to-first per depth) balanced JSON extraction.
    //    Spans strictly contained inside a valid enclosing JSON object are never evaluated,
    //    and bare `{}` is deferred so trailing debug `{}` never shadows a real envelope.
    let mut valid_enclosing: Vec<(usize, usize)> = Vec::new();
    let mut parse_budget = MAX_HTTP_RESPONSE_BYTES.saturating_mul(4);

    for depth_spans in collect_cli_json_candidates_by_depth(trimmed) {
        for span in depth_spans {
            if is_strictly_nested_in(span, &valid_enclosing) {
                continue;
            }
            let len = span.1.saturating_sub(span.0);
            if len > parse_budget {
                continue;
            }
            parse_budget = parse_budget.saturating_sub(len);
            if let Ok(v) = serde_json::from_str::<Value>(&trimmed[span.0..span.1]) {
                if v.is_object() {
                    valid_enclosing.push(span);
                }
                match unwrap_cli_json_envelope(&v) {
                    CliEnvelopeMatch::Matched(res) => return res,
                    CliEnvelopeMatch::BareEmptyObject => saw_bare_empty = true,
                    CliEnvelopeMatch::Unrelated => {}
                }
            }
        }
    }

    // 3. Bounded minimally-indented `{`-line fallback for prose containing both an
    //    unmatched `{` and an unclosed `"` before a pretty-printed JSON block.
    for span in collect_fallback_outer_line_json_spans(trimmed) {
        if is_strictly_nested_in(span, &valid_enclosing) {
            continue;
        }
        let len = span.1.saturating_sub(span.0);
        if len > parse_budget {
            continue;
        }
        parse_budget = parse_budget.saturating_sub(len);
        if let Ok(v) = serde_json::from_str::<Value>(&trimmed[span.0..span.1]) {
            if v.is_object() {
                valid_enclosing.push(span);
            }
            match unwrap_cli_json_envelope(&v) {
                CliEnvelopeMatch::Matched(res) => return res,
                CliEnvelopeMatch::BareEmptyObject => saw_bare_empty = true,
                CliEnvelopeMatch::Unrelated => {}
            }
        }
    }

    if saw_bare_empty {
        return Ok("{}".to_string());
    }

    // 4. Fallback to cleaned stdout if CLI emitted plain text / markdown-fenced JSON.
    Ok(trimmed.to_string())
}

async fn read_bounded_response_text(mut resp: reqwest::Response, max_bytes: usize) -> Result<String> {
    if let Some(cl) = resp.content_length() {
        if cl > max_bytes as u64 {
            return Err(WatcherError::Distill(format!(
                "provider HTTP response Content-Length ({cl} bytes) exceeded {max_bytes}-byte limit"
            )));
        }
    }
    let mut buf = Vec::new();
    while let Some(chunk) = resp.chunk().await? {
        if buf.len().saturating_add(chunk.len()) > max_bytes {
            return Err(WatcherError::Distill(format!(
                "provider HTTP response body exceeded {max_bytes}-byte limit"
            )));
        }
        buf.extend_from_slice(&chunk);
    }
    String::from_utf8(buf).map_err(|err| {
        WatcherError::Distill(format!("provider HTTP response was not valid UTF-8: {err}"))
    })
}

/// Apply a parsed `DistillDelta` to `GraftStore`, strictly enforcing:
/// - **Human Authority Lock** (`VerdictBy::Auto` on every write; human-locked nodes
///   are never mutated and are counted in `skipped_human_locked`).
/// - **Workspace & Topic isolation** (rejections, acceptances, and explicit-ID upserts
///   cannot mutate nodes belonging to a different workspace or topic).
/// - **No automatic global red-line promotion** (`is_global_redline = false`,
///   `promote_global_redline = false`).
/// - **No hallucinated primary keys** (unknown `op.id` values are treated as local
///   aliases while `graft-core` generates a UUID v4).
pub fn apply_distill_delta(
    store: &GraftStore,
    workspace_id: &str,
    topic_id: &str,
    source: AgentSource,
    external_session_id: Option<&str>,
    delta: &DistillDelta,
) -> DistillApplyStats {
    let mut stats = DistillApplyStats::default();
    let total_ops = delta.nodes_to_upsert.len()
        + delta.rejections.len()
        + delta.acceptances.len()
        + delta.edges.len();

    // Verify up front that `topic_id` exists, belongs to `workspace_id`, and is NOT
    // archived so NO operation (nodes, verdicts, or edges) mutates mismatched/archived topics.
    match store.get_topic(topic_id) {
        Ok(topic)
            if topic.workspace_id == workspace_id && topic.status != TopicStatus::Archived => {}
        Ok(topic) if topic.workspace_id != workspace_id => {
            warn!(
                topic_id = %topic.id,
                topic_workspace = %topic.workspace_id,
                expected_workspace = %workspace_id,
                "distiller rejected delta: topic does not belong to workspace"
            );
            stats.skipped_errors = total_ops;
            return stats;
        }
        Ok(topic) => {
            warn!(
                topic_id = %topic.id,
                "distiller rejected delta: target topic is archived"
            );
            stats.skipped_errors = total_ops;
            return stats;
        }
        Err(err) => {
            warn!(
                topic_id = %topic_id,
                error = %err,
                "distiller rejected delta: target topic lookup failed"
            );
            stats.skipped_errors = total_ops;
            return stats;
        }
    }

    let mut id_aliases: HashMap<String, String> = HashMap::new();
    let mut newly_created_proposal_ids: Vec<String> = Vec::new();
    let mut seen_new_proposals: HashSet<String> = HashSet::new();

    // 1. Apply node upserts strictly via `upsert_auto_node` with `VerdictBy::Auto`.
    for op in &delta.nodes_to_upsert {
        let title = op.title.trim();
        if title.is_empty() {
            stats.skipped_errors += 1;
            continue;
        }
        let raw_id = op
            .id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);

        // Only forward `id: Some(...)` if that node ALREADY exists in `(workspace_id, topic_id)`.
        // Reject cross-topic/cross-workspace IDs; treat unknown/invented IDs as local aliases.
        let resolved_explicit_id = match raw_id {
            Some(ref cid) => match store.get_node(cid) {
                Ok(existing) => {
                    if existing.workspace_id != workspace_id || existing.topic_id != topic_id {
                        stats.skipped_errors += 1;
                        warn!(
                            node_id = %cid,
                            target_workspace = %workspace_id,
                            target_topic = %topic_id,
                            "distiller blocked cross-topic/cross-workspace node upsert"
                        );
                        continue;
                    }
                    Some(cid.clone())
                }
                Err(GraftError::NotFound { .. }) => None,
                Err(err) => {
                    stats.skipped_errors += 1;
                    warn!(node_id = %cid, error = %err, "distiller failed node lookup");
                    continue;
                }
            },
            None => None,
        };

        let input = AutoNodeInput {
            id: resolved_explicit_id,
            workspace_id: workspace_id.to_string(),
            topic_id: topic_id.to_string(),
            kind: op.kind,
            title: title.to_string(),
            detail: op.detail.trim().to_string(),
            status: op.status,
            verdict_reason: None,
            verdict_by: VerdictBy::Auto,
            is_global_redline: false,
            source_tool: Some(source.into()),
            source_session_id: external_session_id.map(String::from),
            file_anchors: op.file_anchors.clone(),
            confidence: op.confidence,
        };

        match store.upsert_auto_node(input) {
            Ok(AutoUpsertResult::Created { node, .. }) => {
                stats.nodes_created += 1;
                if node.kind == NodeKind::Proposal && seen_new_proposals.insert(node.id.clone()) {
                    newly_created_proposal_ids.push(node.id.clone());
                }
                record_aliases(
                    &mut id_aliases,
                    op.temp_id.as_deref(),
                    raw_id.as_deref(),
                    &node.id,
                );
            }
            Ok(AutoUpsertResult::Updated { node, .. }) => {
                stats.nodes_updated += 1;
                record_aliases(
                    &mut id_aliases,
                    op.temp_id.as_deref(),
                    raw_id.as_deref(),
                    &node.id,
                );
            }
            Ok(AutoUpsertResult::BlockedByHumanLock {
                existing_node,
                reason,
            }) => {
                stats.skipped_human_locked += 1;
                info!(
                    node_id = %existing_node.id,
                    reason = %reason,
                    "distiller skipped auto-upsert due to Human Authority Lock"
                );
                // Map alias read-only so edges referencing this locked node can still resolve.
                record_aliases(
                    &mut id_aliases,
                    op.temp_id.as_deref(),
                    raw_id.as_deref(),
                    &existing_node.id,
                );
            }
            Err(GraftError::HumanLocked { node_id }) => {
                stats.skipped_human_locked += 1;
                info!(
                    node_id = %node_id,
                    "distiller skipped node upsert due to Human Authority Lock"
                );
            }
            Err(err) => {
                stats.skipped_errors += 1;
                warn!(error = %err, title = %title, "distiller skipped invalid node upsert");
            }
        }
    }

    // 2. Apply rejections strictly within `(workspace_id, topic_id)`, with `VerdictBy::Auto`
    // and `promote_global_redline = false`.
    for rej in &delta.rejections {
        let raw_id = rej.node_id.trim();
        if raw_id.is_empty() {
            stats.skipped_errors += 1;
            continue;
        }
        let target_id = id_aliases
            .get(raw_id)
            .map(String::as_str)
            .unwrap_or(raw_id);

        match store.get_node(target_id) {
            Ok(node) if node.workspace_id == workspace_id && node.topic_id == topic_id => {}
            Ok(node) => {
                stats.skipped_errors += 1;
                warn!(
                    node_id = %node.id,
                    node_topic = %node.topic_id,
                    target_topic = %topic_id,
                    "distiller blocked cross-topic/cross-workspace rejection"
                );
                continue;
            }
            Err(err) => {
                stats.skipped_errors += 1;
                warn!(node_id = %target_id, error = %err, "distiller skipped rejection for missing node");
                continue;
            }
        }

        match store.reject_node(target_id, rej.reason.trim(), VerdictBy::Auto, false) {
            Ok(_) => {
                stats.nodes_rejected += 1;
            }
            Err(GraftError::HumanLocked { node_id }) => {
                stats.skipped_human_locked += 1;
                info!(
                    node_id = %node_id,
                    "distiller skipped auto-rejection due to Human Authority Lock"
                );
            }
            Err(err) => {
                stats.skipped_errors += 1;
                warn!(
                    node_id = %target_id,
                    error = %err,
                    "distiller skipped invalid auto-rejection"
                );
            }
        }
    }

    // 3. Apply acceptances strictly within `(workspace_id, topic_id)`, with `VerdictBy::Auto`.
    for acc in &delta.acceptances {
        let raw_id = acc.node_id.trim();
        if raw_id.is_empty() {
            stats.skipped_errors += 1;
            continue;
        }
        let target_id = id_aliases
            .get(raw_id)
            .map(String::as_str)
            .unwrap_or(raw_id);

        match store.get_node(target_id) {
            Ok(node) if node.workspace_id == workspace_id && node.topic_id == topic_id => {}
            Ok(node) => {
                stats.skipped_errors += 1;
                warn!(
                    node_id = %node.id,
                    node_topic = %node.topic_id,
                    target_topic = %topic_id,
                    "distiller blocked cross-topic/cross-workspace acceptance"
                );
                continue;
            }
            Err(err) => {
                stats.skipped_errors += 1;
                warn!(node_id = %target_id, error = %err, "distiller skipped acceptance for missing node");
                continue;
            }
        }

        match store.accept_node(target_id, acc.reason.as_deref(), VerdictBy::Auto) {
            Ok(_) => {
                stats.nodes_accepted += 1;
            }
            Err(GraftError::HumanLocked { node_id }) => {
                stats.skipped_human_locked += 1;
                info!(
                    node_id = %node_id,
                    "distiller skipped auto-acceptance due to Human Authority Lock"
                );
            }
            Err(err) => {
                stats.skipped_errors += 1;
                warn!(
                    node_id = %target_id,
                    error = %err,
                    "distiller skipped invalid auto-acceptance"
                );
            }
        }
    }

    // 4. Apply edges (resolving temp_id / invented-id aliases cleanly).
    for edge in &delta.edges {
        let raw_from = edge.from_id.trim();
        let raw_to = edge.to_id.trim();
        if raw_from.is_empty() || raw_to.is_empty() {
            stats.skipped_errors += 1;
            continue;
        }
        let from_id = id_aliases
            .get(raw_from)
            .map(String::as_str)
            .unwrap_or(raw_from);
        let to_id = id_aliases
            .get(raw_to)
            .map(String::as_str)
            .unwrap_or(raw_to);

        match store.create_edge(topic_id, from_id, to_id, edge.kind) {
            Ok(_) => {
                stats.edges_created += 1;
            }
            Err(err) => {
                stats.skipped_errors += 1;
                warn!(
                    from_id = %from_id,
                    to_id = %to_id,
                    kind = %edge.kind,
                    error = %err,
                    "distiller skipped invalid edge"
                );
            }
        }
    }

    // 5. Deterministic single-root auto-anchoring: ensure every newly inserted `Proposal`
    //    without an outgoing `part_of` edge (or direct `based_on` link to the primary goal)
    //    anchors cleanly under the topic's primary non-rejected `Goal`.
    if !newly_created_proposal_ids.is_empty() {
        if let Ok(topic_nodes) = store.list_nodes(topic_id) {
            if let Some(primary_goal) = select_primary_goal(&topic_nodes) {
                let primary_goal_id = primary_goal.id.clone();
                let mut existing_edges = store.list_edges(topic_id).unwrap_or_default();
                for proposal_id in newly_created_proposal_ids {
                    if proposal_id == primary_goal_id {
                        continue;
                    }
                    let already_anchored = existing_edges.iter().any(|e| {
                        e.from_id == proposal_id
                            && (e.kind == EdgeKind::PartOf
                                || (e.kind == EdgeKind::BasedOn && e.to_id == primary_goal_id))
                    });
                    if already_anchored {
                        continue;
                    }
                    if let Ok(edge) =
                        store.create_edge(topic_id, &proposal_id, &primary_goal_id, EdgeKind::PartOf)
                    {
                        stats.edges_created += 1;
                        existing_edges.push(edge);
                    }
                }
            }
        }
    }

    stats
}

/// Select the deterministic primary non-rejected `Goal` root for a topic:
/// ranks active lifecycle tier first (`Accepted`/`Proposed` > `Completed` > `Stale`),
/// then prefers `human_locked`, then `Accepted`, then oldest `Goal` (`created_at` ASC, `id` ASC).
pub(crate) fn select_primary_goal(nodes: &[Node]) -> Option<&Node> {
    fn lifecycle_tier(status: NodeStatus) -> u8 {
        match status {
            NodeStatus::Accepted | NodeStatus::Proposed => 0,
            NodeStatus::Completed => 1,
            NodeStatus::Stale => 2,
            NodeStatus::Rejected | NodeStatus::Superseded => 3,
        }
    }

    fn rank_key(n: &Node) -> (u8, u8, u8, &str, &str) {
        (
            lifecycle_tier(n.status),
            if n.human_locked { 0 } else { 1 },
            if n.status == NodeStatus::Accepted {
                0
            } else {
                1
            },
            n.created_at.as_str(),
            n.id.as_str(),
        )
    }

    nodes
        .iter()
        .filter(|n| {
            n.kind == NodeKind::Goal
                && !matches!(n.status, NodeStatus::Rejected | NodeStatus::Superseded)
        })
        .min_by(|a, b| rank_key(a).cmp(&rank_key(b)))
}

fn record_aliases(
    map: &mut HashMap<String, String>,
    temp_id: Option<&str>,
    raw_id: Option<&str>,
    actual_id: &str,
) {
    if let Some(tid) = temp_id.map(str::trim).filter(|s| !s.is_empty()) {
        map.insert(tid.to_string(), actual_id.to_string());
    }
    if let Some(eid) = raw_id.map(str::trim).filter(|s| !s.is_empty()) {
        map.insert(eid.to_string(), actual_id.to_string());
    }
}

fn lookup_session_by_log_path_flexible(
    store: &GraftStore,
    log_path: &str,
) -> Result<Option<Session>> {
    let trimmed = log_path.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if let Some(sess) = store.get_session_by_log_path(trimmed)? {
        return Ok(Some(sess));
    }
    let canon = canonicalize_workspace_path(trimmed)
        .to_string_lossy()
        .to_string();
    if canon != trimmed {
        return Ok(store.get_session_by_log_path(&canon)?);
    }
    Ok(None)
}

fn is_placeholder_topic_title(title: &str) -> bool {
    matches!(title.trim(), "Default Topic" | "Active Session")
}

fn sanitize_topic_route_title(raw: &str) -> Option<String> {
    let cleaned: String = raw
        .chars()
        .map(|ch| {
            if ch.is_control() || matches!(ch, '\u{2028}' | '\u{2029}') {
                ' '
            } else {
                ch
            }
        })
        .collect();
    let collapsed = single_line(&cleaned);
    if collapsed.is_empty() {
        return None;
    }
    let max_chars = 100usize;
    let truncated = if collapsed.chars().count() > max_chars {
        collapsed.chars().take(max_chars).collect::<String>()
    } else {
        collapsed
    };
    let final_title = truncated.trim().to_string();
    (!final_title.is_empty()).then_some(final_title)
}

fn persist_session_topic_rebind(
    store: &GraftStore,
    log_path: &str,
    workspace_id: &str,
    topic_id: &str,
) {
    match store.rebind_session_topic(log_path, workspace_id, topic_id) {
        Ok(sess) => {
            if let Ok(Some(mut meta)) = load_session_meta(store, &sess.id) {
                if !meta.topic_routed {
                    meta.topic_routed = true;
                    let _ = save_session_meta(store, &sess.id, &meta);
                }
            }
        }
        Err(GraftError::NotFound { .. }) => {
            debug!(
                log_path = %log_path,
                topic_id = %topic_id,
                "no persisted session row to rebind after topic routing"
            );
        }
        Err(err) => {
            warn!(
                log_path = %log_path,
                workspace_id = %workspace_id,
                topic_id = %topic_id,
                error = %err,
                "failed to persist session-topic rebind after topic routing"
            );
        }
    }
}

// =============================================================================
// Per-(Session, Topic) Debounced Async Distiller Worker (Anti-Starvation)
// =============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PendingKey {
    session_key: String,
    topic_id: String,
}

struct PendingEntry {
    batch: DistillBatch,
    first_enqueued_at: Instant,
    deadline: Instant,
}

struct DoneEvent {
    key: PendingKey,
    effective_topic_id: Option<String>,
    routed: bool,
}

/// Asynchronous per-`(session, topic)` debounced distiller actor.
///
/// Rapid `TurnDelta` arrivals for the same `(session, topic)` coalesce into a single
/// batch whose deadline slides by `debounce_ms`, capped by `max_wait_ms` from
/// `first_enqueued_at` so continuous turn streams flush deterministically instead of
/// starving forever. Switching the active topic creates a separate key so turns never
/// mix across topics.
pub struct DebouncedDistiller {
    tx: mpsc::UnboundedSender<DistillBatch>,
    shutdown_tx: watch::Sender<bool>,
    distiller: Distiller,
    task: Option<JoinHandle<()>>,
}

impl DebouncedDistiller {
    /// Spawn a background debounced distiller actor writing into `store` and
    /// broadcasting `DistillCompleted` / `DistillError` events on `events_tx`.
    pub fn spawn(
        config: DistillerConfig,
        store: Arc<Mutex<GraftStore>>,
        events_tx: broadcast::Sender<WatcherEvent>,
    ) -> Result<Self> {
        Self::spawn_with_rebind_tx(config, store, events_tx, None)
    }

    pub(crate) fn spawn_with_rebind_tx(
        config: DistillerConfig,
        store: Arc<Mutex<GraftStore>>,
        events_tx: broadcast::Sender<WatcherEvent>,
        rebind_tx: Option<mpsc::UnboundedSender<SessionRebindCommand>>,
    ) -> Result<Self> {
        let distiller = Distiller::new(config)?;
        let (tx, rx) = mpsc::unbounded_channel();
        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        let worker_distiller = distiller.clone();
        let task = tokio::spawn(run_debounced_loop(
            worker_distiller,
            store,
            events_tx,
            rebind_tx,
            rx,
            shutdown_rx,
        ));

        Ok(Self {
            tx,
            shutdown_tx,
            distiller,
            task: Some(task),
        })
    }

    /// Enqueue a session turn batch for debounced distillation.
    ///
    /// When the distiller is disabled or unconfigured (e.g. missing cloud API key),
    /// this returns immediately without error (zero-error telemetry-only mode).
    pub fn enqueue(&self, batch: DistillBatch) {
        if batch.turns.is_empty() || !self.distiller.is_active() {
            return;
        }
        let _ = self.tx.send(batch);
    }

    /// Update the distiller configuration live without restarting the actor.
    pub fn update_config(&self, config: DistillerConfig) {
        self.distiller.update_config(config);
    }

    /// Snapshot the current distiller configuration.
    pub fn config(&self) -> DistillerConfig {
        self.distiller.config()
    }

    /// Gracefully stop the background distiller task and wait for it to finish.
    pub async fn shutdown(mut self) {
        let _ = self.shutdown_tx.send(true);
        if let Some(handle) = self.task.take() {
            let _ = handle.await;
        }
    }
}

impl Drop for DebouncedDistiller {
    fn drop(&mut self) {
        let _ = self.shutdown_tx.send(true);
    }
}

async fn run_debounced_loop(
    distiller: Distiller,
    store: Arc<Mutex<GraftStore>>,
    events_tx: broadcast::Sender<WatcherEvent>,
    rebind_tx: Option<mpsc::UnboundedSender<SessionRebindCommand>>,
    mut rx: mpsc::UnboundedReceiver<DistillBatch>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let mut pending: HashMap<PendingKey, PendingEntry> = HashMap::new();
    let mut in_flight: HashSet<PendingKey> = HashSet::new();
    let (done_tx, mut done_rx) = mpsc::unbounded_channel::<DoneEvent>();
    let semaphore = Arc::new(Semaphore::new(MAX_CONCURRENT_DISTILLS));
    let mut active_tasks: Vec<JoinHandle<()>> = Vec::new();

    loop {
        let next_deadline = pending
            .iter()
            .filter(|(k, _)| !in_flight.contains(*k))
            .map(|(_, entry)| entry.deadline)
            .min();

        let sleep_fut = async {
            match next_deadline {
                Some(dl) => tokio::time::sleep_until(dl).await,
                None => std::future::pending::<()>().await,
            }
        };

        tokio::select! {
            biased;

            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    break;
                }
            }

            maybe_done = done_rx.recv() => {
                if let Some(done) = maybe_done {
                    in_flight.remove(&done.key);
                    // If Turn 1 routed this session to a new/reused topic while Turn 2 was
                    // already queued under the old tentative key, migrate Turn 2 immediately
                    // to the routed topic with `allow_topic_routing = false`.
                    if done.routed {
                        if let Some(mut queued) = pending.remove(&done.key) {
                            queued.batch.allow_topic_routing = false;
                            let target_tid = done
                                .effective_topic_id
                                .unwrap_or_else(|| done.key.topic_id.clone());
                            queued.batch.topic_id = target_tid.clone();
                            let new_key = PendingKey {
                                session_key: done.key.session_key,
                                topic_id: target_tid,
                            };
                            match pending.get_mut(&new_key) {
                                Some(existing) => {
                                    let max_turns =
                                        distiller.config().max_turns_per_batch.max(1) * 2;
                                    existing.batch.allow_topic_routing = false;
                                    // Preserve strict chronological order: older `queued` turns
                                    // precede newer `existing` turns so any overflow drains oldest first.
                                    queued.batch.turns.append(&mut existing.batch.turns);
                                    existing.batch.turns = queued.batch.turns;
                                    if existing.batch.turns.len() > max_turns {
                                        let drop_count = existing.batch.turns.len() - max_turns;
                                        existing.batch.turns.drain(0..drop_count);
                                    }
                                    existing.first_enqueued_at =
                                        existing.first_enqueued_at.min(queued.first_enqueued_at);
                                    existing.deadline = existing.deadline.min(queued.deadline);
                                }
                                None => {
                                    pending.insert(new_key, queued);
                                }
                            }
                        }
                    }
                    active_tasks.retain(|h| !h.is_finished());
                }
            }

            maybe_batch = rx.recv() => {
                let Some(batch) = maybe_batch else {
                    break;
                };
                let cfg = distiller.config();
                if !cfg.is_active() || batch.turns.is_empty() {
                    continue;
                }
                let now = Instant::now();
                let debounce = Duration::from_millis(cfg.debounce_ms);
                let max_wait = Duration::from_millis(cfg.effective_max_wait_ms());
                let max_turns = cfg.max_turns_per_batch.max(1) * 2;
                let key = PendingKey {
                    session_key: batch.session_key.clone(),
                    topic_id: batch.topic_id.clone(),
                };

                match pending.get_mut(&key) {
                    Some(existing) => {
                        existing.batch.workspace_id = batch.workspace_id;
                        existing.batch.allow_topic_routing |= batch.allow_topic_routing;
                        if batch.external_session_id.is_some() {
                            existing.batch.external_session_id = batch.external_session_id;
                        }
                        existing.batch.turns.extend(batch.turns);
                        if existing.batch.turns.len() > max_turns {
                            let drop_count = existing.batch.turns.len() - max_turns;
                            existing.batch.turns.drain(0..drop_count);
                        }
                        // Clamp deadline by `first_enqueued_at + max_wait` to prevent starvation.
                        let hard_deadline = existing.first_enqueued_at + max_wait;
                        existing.deadline = (now + debounce).min(hard_deadline);
                    }
                    None => {
                        let mut b = batch;
                        if b.turns.len() > max_turns {
                            let drop_count = b.turns.len() - max_turns;
                            b.turns.drain(0..drop_count);
                        }
                        pending.insert(
                            key,
                            PendingEntry {
                                batch: b,
                                first_enqueued_at: now,
                                deadline: now + debounce,
                            },
                        );
                    }
                }
            }

            _ = sleep_fut => {
                let now = Instant::now();
                let ready_keys: Vec<PendingKey> = pending
                    .iter()
                    .filter(|(k, entry)| !in_flight.contains(*k) && entry.deadline <= now)
                    .map(|(k, _)| k.clone())
                    .collect();

                for key in ready_keys {
                    let Some(entry) = pending.remove(&key) else {
                        continue;
                    };
                    if !distiller.is_active() {
                        continue;
                    }

                    in_flight.insert(key.clone());
                    let distiller_clone = distiller.clone();
                    let store_clone = Arc::clone(&store);
                    let events_clone = events_tx.clone();
                    let rebind_clone = rebind_tx.clone();
                    let done_clone = done_tx.clone();
                    let sem_clone = Arc::clone(&semaphore);
                    let mut child_shutdown = shutdown_rx.clone();

                    let handle = tokio::spawn(async move {
                        let _permit = match sem_clone.acquire_owned().await {
                            Ok(p) => p,
                            Err(_) => {
                                let _ = done_clone.send(DoneEvent {
                                    key,
                                    effective_topic_id: None,
                                    routed: false,
                                });
                                return;
                            }
                        };

                        let batch = entry.batch;
                        let result = tokio::select! {
                            biased;
                            _ = child_shutdown.wait_for(|&stopped| stopped) => {
                                let _ = done_clone.send(DoneEvent {
                                    key,
                                    effective_topic_id: None,
                                    routed: false,
                                });
                                return;
                            }
                            res = distiller_clone.distill_batch_with_outcome(store_clone, &batch) => res,
                        };

                        let mut done_effective_topic: Option<String> = None;
                        let mut done_routed = false;

                        match result {
                            Ok(Some(outcome)) => {
                                let effective_topic_id = outcome.effective_topic_id;
                                let stats = outcome.stats;
                                done_effective_topic = Some(effective_topic_id.clone());
                                done_routed = outcome.topic_routed;

                                if outcome.topic_routed {
                                    if let Some(ref tx) = rebind_clone {
                                        let _ = tx.send(SessionRebindCommand {
                                            log_path: batch.log_path.clone(),
                                            workspace_id: batch.workspace_id.clone(),
                                            topic_id: effective_topic_id.clone(),
                                            manual_override: false,
                                            expected_workspace_id: Some(batch.workspace_id.clone()),
                                            expected_topic_id: Some(batch.topic_id.clone()),
                                        });
                                    }
                                }

                                debug!(
                                    session = %batch.session_key,
                                    topic = %effective_topic_id,
                                    routed = outcome.topic_routed,
                                    created = stats.nodes_created,
                                    updated = stats.nodes_updated,
                                    rejected = stats.nodes_rejected,
                                    accepted = stats.nodes_accepted,
                                    edges = stats.edges_created,
                                    locked_skipped = stats.skipped_human_locked,
                                    "incremental distillation completed"
                                );
                                let _ = events_clone.send(WatcherEvent::DistillCompleted(
                                    DistillCompletedEvent {
                                        workspace_id: batch.workspace_id,
                                        topic_id: effective_topic_id,
                                        source: batch.source,
                                        log_path: batch.log_path.to_string_lossy().to_string(),
                                        external_session_id: batch.external_session_id,
                                        stats,
                                    },
                                ));
                            }
                            Ok(None) => {}
                            Err(err) => {
                                warn!(
                                    session = %batch.session_key,
                                    topic = %batch.topic_id,
                                    error = %err,
                                    "incremental distillation failed (non-fatal)"
                                );
                                let _ = events_clone.send(WatcherEvent::DistillError(
                                    DistillErrorEvent {
                                        workspace_id: Some(batch.workspace_id),
                                        topic_id: Some(batch.topic_id),
                                        source: batch.source,
                                        log_path: batch.log_path.to_string_lossy().to_string(),
                                        message: err.to_string(),
                                    },
                                ));
                            }
                        }

                        let _ = done_clone.send(DoneEvent {
                            key,
                            effective_topic_id: done_effective_topic,
                            routed: done_routed,
                        });
                    });

                    active_tasks.push(handle);
                }
            }
        }
    }

    for handle in active_tasks {
        let _ = handle.await;
    }
}

// =============================================================================
// Prompt Formatting, Provider URLs, & Robust JSON Extraction
// =============================================================================

/// Build the compact user prompt combining the output language & hierarchy directives,
/// the existing node directory, and the most recent 1–2 turn delta bounded strictly by
/// `max_delta_chars`, using the resolved host/system display language.
pub fn build_user_prompt(
    topic_nodes: &[Node],
    global_redlines: &[Node],
    turns: &[TurnRecord],
    max_turns: usize,
    max_delta_chars: usize,
) -> String {
    let target_lang = resolve_display_language(None);
    build_user_prompt_with_language(
        topic_nodes,
        global_redlines,
        turns,
        max_turns,
        max_delta_chars,
        &target_lang,
    )
}

/// Build the compact user prompt with an explicit target display language (normalized
/// via [`resolve_display_language`]) and single-root primary goal guidance.
pub fn build_user_prompt_with_language(
    topic_nodes: &[Node],
    global_redlines: &[Node],
    turns: &[TurnRecord],
    max_turns: usize,
    max_delta_chars: usize,
    target_lang: &str,
) -> String {
    build_user_prompt_with_routing(
        topic_nodes,
        global_redlines,
        turns,
        max_turns,
        max_delta_chars,
        target_lang,
        None,
    )
}

/// Build the compact user prompt with optional `[Active Topics in Workspace]` context
/// for piggybacked zero-extra-call topic routing.
pub fn build_user_prompt_with_routing(
    topic_nodes: &[Node],
    global_redlines: &[Node],
    turns: &[TurnRecord],
    max_turns: usize,
    max_delta_chars: usize,
    target_lang: &str,
    active_topics: Option<&[ActiveTopicSummary]>,
) -> String {
    let resolved_lang = resolve_display_language(Some(target_lang));
    let lang_label = describe_display_language(&resolved_lang);

    let mut prompt = String::new();
    prompt.push_str("## Output Language & Hierarchy Contract\n");
    prompt.push_str(&format!(
        "- Target display language: {lang_label}. Write `title`, `detail`, and `reason` in natural {lang_label}; keep JSON keys, enum values, code symbols, and file paths in English.\n"
    ));
    if let Some(primary_goal) = select_primary_goal(topic_nodes) {
        prompt.push_str(&format!(
            "- Existing primary goal root: [{}] \"{}\". DO NOT create another top-level `goal`; attach new `proposal` nodes to `{}` (or a parent `proposal`) via `part_of` edges.\n",
            primary_goal.id,
            truncate_chars(&single_line(&primary_goal.title), 80),
            primary_goal.id
        ));
    } else {
        prompt.push_str(
            "- No `goal` root exists yet: emit AT MOST ONE concise primary `goal` root if stated, and attach `proposal` nodes to it via `part_of` edges.\n",
        );
    }
    prompt.push_str(
        "- Anchor every `premise` via `based_on` from a `proposal` or `goal` (no orphan premises). Skip trivial build/test/lint chatter (cap ~6 high-signal nodes per batch).\n\n",
    );

    if let Some(topics) = active_topics {
        if !topics.is_empty() {
            prompt.push_str("[Active Topics in Workspace]\n");
            for topic in topics {
                let current_tag = if topic.is_current { "current, " } else { "" };
                let clean_title = truncate_chars(&single_line(&topic.title), 80);
                match topic.primary_goal_title.as_deref() {
                    Some(goal_title) if !goal_title.trim().is_empty() => {
                        let clean_goal = truncate_chars(&single_line(goal_title), 80);
                        prompt.push_str(&format!(
                            "- [{}] \"{}\" ({}nodes: {}, goal: \"{}\")\n",
                            topic.id, clean_title, current_tag, topic.node_count, clean_goal
                        ));
                    }
                    _ => {
                        prompt.push_str(&format!(
                            "- [{}] \"{}\" ({}nodes: {})\n",
                            topic.id, clean_title, current_tag, topic.node_count
                        ));
                    }
                }
            }
            prompt.push('\n');
        }
    }

    prompt.push_str("## Existing Node Directory\n");

    let mut seen_ids = HashSet::new();
    let mut count = 0usize;

    for node in global_redlines.iter().chain(topic_nodes.iter()) {
        if count >= MAX_DIRECTORY_NODES {
            break;
        }
        if !seen_ids.insert(node.id.as_str()) {
            continue;
        }
        let lock_flag = if node.human_locked { "locked" } else { "auto" };
        let scope_flag = if node.is_global_redline {
            "|global"
        } else {
            ""
        };
        prompt.push_str(&format!(
            "- [{}|{}|{}|{}{}] {}\n",
            node.id,
            node.kind.as_str(),
            node.status.as_str(),
            lock_flag,
            scope_flag,
            truncate_chars(&single_line(&node.title), 100)
        ));
        count += 1;
    }
    if count == 0 {
        prompt.push_str("(empty)\n");
    }

    prompt.push_str("\n## Recent Turn Delta\n");
    let recent = if turns.len() > max_turns {
        &turns[turns.len() - max_turns..]
    } else {
        turns
    };

    let mut delta_buf = String::new();
    for turn in recent {
        let role_label = match turn.role {
            TurnRole::User => "USER",
            TurnRole::Assistant => "ASSISTANT",
        };
        delta_buf.push_str(&format!("[{role_label}]: {}\n", turn.text.trim()));
    }

    let bounded_delta = truncate_tail_chars(delta_buf.trim(), max_delta_chars);
    prompt.push_str(&bounded_delta);
    prompt.push('\n');
    prompt
}

/// Robustly extract a `DistillDelta` from raw model output, tolerating:
/// - Plain JSON objects,
/// - Markdown code fences (```` ```json ... ``` ```` or ```` ``` ... ``` ````),
/// - Leading/trailing explanatory prose and unmatched `{` characters before the JSON.
///
/// Requires matched JSON objects to contain at least one `DistillDelta` schema key
/// (`nodes_to_upsert`, `rejections`, `acceptances`, `edges`), allowing bare `{}` only
/// when no keyed candidate exists and rejecting unrelated objects (such as `{"nodes": [...]}`
/// or `{"mode": "strict"}`).
pub fn parse_distill_delta_json(raw: &str) -> Result<DistillDelta> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(WatcherError::Distill(
            "model returned empty response".to_string(),
        ));
    }

    let mut saw_bare_empty_object = false;

    // 1. Direct parse.
    match try_parse_delta_candidate(trimmed) {
        CandidateParse::ValidKeyed(delta) => return Ok(delta),
        CandidateParse::BareEmptyObject => saw_bare_empty_object = true,
        CandidateParse::Invalid => {
            // If the entire response is already a valid non-empty JSON object that failed
            // `DistillDelta` schema validation (e.g. `{"error":{}}`, `{"nodes":[...]}`, or
            // invalid enum values), fail cleanly instead of scanning inner `{}` sub-objects.
            if matches!(
                serde_json::from_str::<Value>(trimmed),
                Ok(Value::Object(ref map)) if !map.is_empty()
            ) {
                return Err(WatcherError::Distill(format!(
                    "model returned non-matching JSON object schema: {}",
                    truncate_chars(trimmed, 200)
                )));
            }
        }
    }

    // 2. Markdown code fence extraction (try all fenced blocks).
    for fenced in extract_markdown_fenced_blocks(trimmed) {
        match try_parse_delta_candidate(fenced.trim()) {
            CandidateParse::ValidKeyed(delta) => return Ok(delta),
            CandidateParse::BareEmptyObject => saw_bare_empty_object = true,
            CandidateParse::Invalid => {}
        }
    }

    // 3. Linear-time O(N) balanced `{ ... }` scan tolerant of unmatched `{`,
    // nested outer prose braces (e.g. `Result { draft: {"nodes_to_upsert": [...]} }`),
    // and adversarial `{` floods.
    let (balanced_spans, found_empty) = extract_balanced_json_candidates(trimmed);
    if found_empty {
        saw_bare_empty_object = true;
    }

    let mut parsed_bytes_budget = MAX_HTTP_RESPONSE_BYTES.saturating_mul(4);
    for (start, end) in balanced_spans {
        let len = end.saturating_sub(start);
        if len > parsed_bytes_budget {
            continue;
        }
        parsed_bytes_budget = parsed_bytes_budget.saturating_sub(len);
        match try_parse_delta_candidate(&trimmed[start..end]) {
            CandidateParse::ValidKeyed(delta) => return Ok(delta),
            CandidateParse::BareEmptyObject => saw_bare_empty_object = true,
            CandidateParse::Invalid => {}
        }
    }

    if saw_bare_empty_object {
        return Ok(DistillDelta::default());
    }

    Err(WatcherError::Distill(format!(
        "failed to extract valid DistillDelta JSON from model response: {}",
        truncate_chars(trimmed, 200)
    )))
}

enum CandidateParse {
    ValidKeyed(DistillDelta),
    BareEmptyObject,
    Invalid,
}

fn try_parse_delta_candidate(candidate: &str) -> CandidateParse {
    let Ok(Value::Object(map)) = serde_json::from_str::<Value>(candidate) else {
        return CandidateParse::Invalid;
    };
    if map.is_empty() {
        return CandidateParse::BareEmptyObject;
    }
    let has_schema_key = DELTA_SCHEMA_KEYS.iter().any(|k| map.contains_key(*k));
    if !has_schema_key {
        return CandidateParse::Invalid;
    }
    match serde_json::from_value::<DistillDelta>(Value::Object(map)) {
        Ok(delta) => CandidateParse::ValidKeyed(delta),
        Err(_) => CandidateParse::Invalid,
    }
}

pub(crate) fn extract_markdown_fenced_blocks(input: &str) -> Vec<&str> {
    let mut blocks = Vec::new();
    let mut rest = input;
    while let Some(open_pos) = rest.find("```") {
        let after_open = &rest[open_pos + 3..];
        let body_start = match after_open.find('\n') {
            Some(nl) => &after_open[nl + 1..],
            None => break,
        };
        match body_start.find("```") {
            Some(close_pos) => {
                blocks.push(&body_start[..close_pos]);
                rest = &body_start[close_pos + 3..];
            }
            None => {
                blocks.push(body_start);
                break;
            }
        }
    }
    blocks
}

const MAX_BRACE_STACK_DEPTH: usize = 4_096;
const MAX_JSON_CANDIDATES: usize = 64;

/// Single-pass `O(N)` extractor for balanced `{ ... }` slices containing at least one
/// `DistillDelta` schema key (plus detection of bare `{}`).
///
/// Handles:
/// - Adversarial `"{" * 2_000_000` floods in linear time and constant `<= 32 KiB` stack memory.
/// - Nested JSON deltas wrapped inside outer prose braces (`Result { draft: {"nodes_to_upsert":[...]} }`).
/// - Unmatched `{` or stray quotes in preceding prose via bounded schema-key anchor fallback.
fn extract_balanced_json_candidates(input: &str) -> (Vec<(usize, usize)>, bool) {
    let mut schema_key_positions = Vec::new();
    for key in DELTA_SCHEMA_KEYS {
        let needle = format!("\"{key}\"");
        for (pos, _) in input.match_indices(&needle) {
            schema_key_positions.push(pos);
        }
    }
    schema_key_positions.sort_unstable();

    let mut stack: Vec<usize> = Vec::new();
    let mut overflow_depth: usize = 0;
    let mut in_string = false;
    let mut escaped = false;
    let mut saw_bare_empty = false;
    let mut candidates: Vec<(usize, usize)> = Vec::new();

    for (idx, ch) in input.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }

        match ch {
            '"' if !stack.is_empty() || overflow_depth > 0 => {
                in_string = true;
            }
            '{' => {
                if stack.len() < MAX_BRACE_STACK_DEPTH {
                    stack.push(idx);
                } else {
                    overflow_depth = overflow_depth.saturating_add(1);
                }
            }
            '}' => {
                if overflow_depth > 0 {
                    overflow_depth -= 1;
                } else if let Some(start) = stack.pop() {
                    let end = idx + ch.len_utf8();
                    let inner_len = idx.saturating_sub(start + 1);
                    if !saw_bare_empty
                        && stack.is_empty()
                        && inner_len <= 64
                        && input[start + 1..idx].trim().is_empty()
                    {
                        saw_bare_empty = true;
                    } else if span_contains_schema_key(&schema_key_positions, start, end)
                        && candidates.len() < MAX_JSON_CANDIDATES
                    {
                        candidates.push((start, end));
                    }
                }
            }
            _ => {}
        }
    }

    // Bounded O(N) fallback when a stray unclosed quote in earlier prose masked the real JSON:
    // anchor from the nearest `{` preceding each of the first few schema keys.
    if candidates.is_empty() && !schema_key_positions.is_empty() {
        let mut tried_starts = HashSet::new();
        for &key_pos in schema_key_positions.iter().take(4) {
            if let Some(start) = input[..key_pos].rfind('{') {
                if tried_starts.insert(start) {
                    if let Some(end) = find_matching_brace_end(input, start) {
                        if end > key_pos {
                            candidates.push((start, end));
                        }
                    }
                }
            }
        }
    }

    // Try inner-to-outer or smallest-valid keyed JSON first? Wait: if an outer prose
    // wrapper `Result { draft: {"nodes_to_upsert": [...]} }` contains the real delta,
    // trying inner (smaller) spans first matches `{"nodes_to_upsert": [...]}` immediately
    // BEFORE trying the non-JSON outer wrapper, while a real delta's nested objects
    // (`{"kind": ...}`) don't contain schema keys so they aren't in `candidates` at all!
    candidates.sort_by_key(|&(s, e)| e.saturating_sub(s));
    (candidates, saw_bare_empty)
}

fn span_contains_schema_key(sorted_positions: &[usize], start: usize, end: usize) -> bool {
    let idx = sorted_positions.partition_point(|&pos| pos < start);
    sorted_positions.get(idx).is_some_and(|&pos| pos < end)
}

fn find_matching_brace_end(input: &str, start: usize) -> Option<usize> {
    let mut depth: usize = 0;
    let mut in_string = false;
    let mut escaped = false;

    for (rel_idx, ch) in input[start..].char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }

        match ch {
            '"' => {
                in_string = true;
            }
            '{' => {
                depth += 1;
            }
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(start + rel_idx + ch.len_utf8());
                }
            }
            _ => {}
        }
    }
    None
}

fn split_url_query(url: &str) -> (&str, Option<&str>) {
    let trimmed = url.trim();
    match trimmed.split_once('?') {
        Some((base, q)) => (base.trim_end_matches('/'), Some(q)),
        None => (trimmed.trim_end_matches('/'), None),
    }
}

fn reattach_query(base: String, query: Option<&str>) -> String {
    match query {
        Some(q) if !q.is_empty() => format!("{base}?{q}"),
        _ => base,
    }
}

/// Normalize an OpenAI-compatible endpoint URL (preserving query parameters such as
/// Azure `api-version`).
pub fn build_openai_url(base_url: &str) -> String {
    let (base, query) = split_url_query(base_url);
    let path = if base.ends_with("/chat/completions") {
        base.to_string()
    } else {
        format!("{base}/chat/completions")
    };
    reattach_query(path, query)
}

/// Normalize a Gemini `:generateContent` endpoint URL (trimming `model`, avoiding
/// `models/models/...` duplication, and preserving query parameters).
pub fn build_gemini_url(base_url: &str, model: &str) -> String {
    let (base, query) = split_url_query(base_url);
    let clean_model = model.trim().trim_start_matches('/');
    let clean_model = clean_model.strip_prefix("models/").unwrap_or(clean_model);

    let path = if base.contains(":generateContent") {
        base.to_string()
    } else if base.ends_with("/models") {
        format!("{base}/{clean_model}:generateContent")
    } else {
        format!("{base}/models/{clean_model}:generateContent")
    };
    reattach_query(path, query)
}

/// Normalize an Ollama `/api/chat` endpoint URL (preventing `/api/api/chat` and
/// rewriting `/api/generate` to `/api/chat` to match the chat `messages` payload).
pub fn build_ollama_url(base_url: &str) -> String {
    let (base, query) = split_url_query(base_url);
    let path = if base.ends_with("/api/chat") {
        base.to_string()
    } else if let Some(prefix) = base.strip_suffix("/api/generate") {
        format!("{prefix}/api/chat")
    } else if base.ends_with("/api") {
        format!("{base}/chat")
    } else {
        format!("{base}/api/chat")
    };
    reattach_query(path, query)
}

fn extract_openai_response_text(resp_body: &str) -> Result<String> {
    let v: Value = serde_json::from_str(resp_body)?;
    let content = v
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .ok_or_else(|| {
            WatcherError::Distill(
                "OpenAI-compatible response missing choices[0].message.content".to_string(),
            )
        })?;

    if let Some(s) = content.as_str() {
        return Ok(s.to_string());
    }
    if let Some(arr) = content.as_array() {
        let joined: String = arr
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        if !joined.is_empty() {
            return Ok(joined);
        }
    }
    Err(WatcherError::Distill(
        "OpenAI-compatible response content was neither string nor text parts".to_string(),
    ))
}

fn extract_gemini_response_text(resp_body: &str) -> Result<String> {
    let v: Value = serde_json::from_str(resp_body)?;
    let parts = v
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("content"))
        .and_then(|content| content.get("parts"))
        .and_then(Value::as_array)
        .ok_or_else(|| {
            WatcherError::Distill(
                "Gemini response missing candidates[0].content.parts".to_string(),
            )
        })?;

    // Strictly extract non-thought text parts (`"thought": true` internal reasoning
    // drafts must never fall through and mutate the reasoning graph).
    let non_thought: Vec<&str> = parts
        .iter()
        .filter(|p| p.get("thought").and_then(Value::as_bool) != Some(true))
        .filter_map(|p| p.get("text").and_then(Value::as_str))
        .filter(|s| !s.trim().is_empty())
        .collect();

    if non_thought.is_empty() {
        return Err(WatcherError::Distill(
            "Gemini response contained no non-thought text parts".to_string(),
        ));
    }
    Ok(non_thought.join("\n"))
}

fn extract_ollama_response_text(resp_body: &str) -> Result<String> {
    let v: Value = serde_json::from_str(resp_body)?;
    if let Some(s) = v
        .get("message")
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
    {
        return Ok(s.to_string());
    }
    if let Some(s) = v.get("response").and_then(Value::as_str) {
        return Ok(s.to_string());
    }
    Err(WatcherError::Distill(
        "Ollama response missing message.content / response".to_string(),
    ))
}

fn single_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub(crate) fn truncate_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => format!("{}…", &s[..idx]),
        None => s.to_string(),
    }
}

/// Keep the trailing `max_chars` characters on valid UTF-8 boundaries so the
/// most recent turn content is always preserved.
fn truncate_tail_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let total_chars = s.chars().count();
    if total_chars <= max_chars {
        return s.to_string();
    }
    let skip = total_chars - max_chars;
    match s.char_indices().nth(skip) {
        Some((idx, _)) => format!("…{}", &s[idx..]),
        None => s.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_locale_precedence_and_posix_neutral_skipping() {
        assert_eq!(
            detect_system_language_from_env(
                Some("zh_CN.UTF-8"),
                Some("en_US.UTF-8"),
                Some("ja_JP.UTF-8")
            ),
            Some("zh-CN".to_string())
        );
        // LC_ALL=C / POSIX / UTF-8 are skipped in favor of LC_MESSAGES -> LANG.
        assert_eq!(
            detect_system_language_from_env(Some("C"), Some("zh_TW.UTF-8"), Some("en_US.UTF-8")),
            Some("zh-TW".to_string())
        );
        assert_eq!(
            detect_system_language_from_env(Some("POSIX.UTF-8"), Some("UTF-8"), Some("ja_JP.UTF-8")),
            Some("ja-JP".to_string())
        );
        assert_eq!(
            detect_system_language_from_env(Some("C.UTF-8"), Some(""), Some("POSIX")),
            None
        );
        // macOS ICU `@rg=...` / `@calendar=...` modifiers normalize cleanly while invalid chars fail.
        assert_eq!(
            normalize_locale_candidate("en_US@rg=cnzzzz"),
            Some("en".to_string())
        );
        assert_eq!(
            normalize_locale_candidate("zh_CN@calendar=gregorian"),
            Some("zh-CN".to_string())
        );
        assert_eq!(normalize_locale_candidate("zh_CN@bad!modifier"), None);
        assert_eq!(normalize_locale_candidate("zh_CN\0"), None);
    }

    #[test]
    fn macos_defaults_apple_languages_and_newline_terminated_apple_locale() {
        // Real newline-terminated `defaults read -g AppleLocale` outputs.
        assert_eq!(
            parse_macos_defaults_line("zh-Hans_JP\n"),
            Some("zh-CN".to_string())
        );
        assert_eq!(
            parse_macos_defaults_line("zh_CN\r\n"),
            Some("zh-CN".to_string())
        );
        assert_eq!(
            parse_macos_defaults_line("en_US@rg=cnzzzz\n"),
            Some("en".to_string())
        );
        // Embedded control chars (NUL, internal newline) must still be rejected.
        assert_eq!(parse_macos_defaults_line("zh_CN\0\n"), None);
        assert_eq!(parse_macos_defaults_line("zh_CN\nen_US\n"), None);

        // Real OpenStep plist arrays from `defaults read -g AppleLanguages`.
        assert_eq!(
            parse_macos_apple_languages("(\n    \"zh-Hans-JP\",\n    \"en-JP\"\n)\n"),
            Some("zh-CN".to_string())
        );
        assert_eq!(
            parse_macos_apple_languages("(\n    \"zh-Hans-US\",\n    \"en-US\"\n)\n"),
            Some("zh-CN".to_string())
        );
        assert_eq!(
            parse_macos_apple_languages("(\n    \"en-CN\",\n    \"zh-Hans-CN\"\n)\n"),
            Some("en".to_string())
        );
        assert_eq!(
            parse_macos_apple_languages("(\n    \"zh-Hant-TW\",\n    \"en-US\"\n)\n"),
            Some("zh-TW".to_string())
        );
        assert_eq!(
            parse_macos_apple_languages("(\n    en,\n    \"zh-Hans-CN\"\n)\n"),
            Some("en".to_string())
        );
        assert_eq!(
            parse_macos_apple_languages("(\n    \"C\",\n    \"UTF-8\",\n    \"ja-JP\"\n)\n"),
            Some("ja-JP".to_string())
        );
        assert_eq!(parse_macos_apple_languages("(\n)\n"), None);
        assert_eq!(parse_macos_apple_languages("not-a-plist\n"), None);

        // Precedence: AppleLanguages (Preferred UI Languages) wins over AppleLocale (region),
        // and falls back cleanly to newline-terminated AppleLocale when AppleLanguages is empty.
        assert_eq!(
            resolve_macos_defaults_outputs(
                Some("(\n    \"zh-Hans-US\",\n    \"en-US\"\n)\n"),
                Some("en_US\n"),
            ),
            Some("zh-CN".to_string())
        );
        assert_eq!(
            resolve_macos_defaults_outputs(Some("(\n)\n"), Some("zh_CN@calendar=gregorian\n")),
            Some("zh-CN".to_string())
        );
        assert_eq!(
            resolve_macos_defaults_outputs(None, Some("zh-Hans_JP\n")),
            Some("zh-CN".to_string())
        );
    }
}
