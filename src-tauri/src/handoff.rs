//! Semi-automatic lossless new-window handoff for Antigravity and cross-tool
//! brief handoff for Codex and Claude Code.
//!
//! Security & Reliability Invariants:
//! - Deterministic `<50ms` brief compilation via `GraftStore::compile_brief` (zero LLM calls).
//! - Clipboard write uses direct `/usr/bin/pbcopy` piped stdin with bounded timeout (NO shell).
//! - Antigravity application names are restricted to a compile-time `&'static str` allowlist
//!   (`"Antigravity"`, `"Antigravity IDE"`). Untrusted strings are NEVER interpolated into
//!   shell commands or AppleScript.
//! - AppleScript payloads are static constants (`APPLESCRIPT_PASTE_ONLY` and
//!   `APPLESCRIPT_PASTE_AND_SEND`); by default `auto_send_enter == false` so the pasted brief
//!   pauses in Antigravity's input box for human confirmation.
//! - Graceful degradation: if macOS Accessibility (`AXIsProcessTrusted`) is not granted or
//!   automation fails, degrades cleanly to `HandoffMode::ClipboardFallback` with a clear hint.

#[cfg(target_os = "macos")]
use std::io::{Read, Write};
use std::path::Path;
#[cfg(target_os = "macos")]
use std::process::{Command, Stdio};
#[cfg(target_os = "macos")]
use std::thread;
#[cfg(target_os = "macos")]
use std::time::{Duration, Instant};

use graft_core::{CompiledBrief, GraftStore, ToolKind};
use serde::{Deserialize, Serialize};
use tracing::warn;

/// Strict allowlist of macOS application names accepted for Antigravity activation.
pub const ALLOWED_ANTIGRAVITY_APPS: &[&str] = &["Antigravity", "Antigravity IDE"];

/// Default hint shown when Accessibility is not granted or AppleScript automation degrades.
pub const FALLBACK_HINT: &str = "已复制简报并切至 Antigravity · 按 ⌘N 新窗 → ⌘V 粘贴";

/// Hint when Antigravity could not be launched/activated on this machine.
pub const CLIPBOARD_ONLY_ANTIGRAVITY_HINT: &str =
    "已复制简报到剪贴板 · 请手动切至 Antigravity 按 ⌘N 新窗 → ⌘V 粘贴";

/// Hint when automated `⌘N` + `⌘V` completes and pauses in the input box.
pub const AUTOMATED_PASTE_HINT: &str = "已自动切至 Antigravity · ⌘N 新窗并粘贴简报（等待确认发送）";

/// Hint when automated `⌘N` + `⌘V` + `Return` completes (`auto_send_enter == true`).
pub const AUTOMATED_SENT_HINT: &str = "已自动切至 Antigravity · ⌘N 新窗并已发送简报";

/// Bounded timeout for clipboard/open/osascript subprocesses (allows up to 2s frontmost poll
/// plus keystroke pacing without risking hangs).
#[cfg(target_os = "macos")]
const SUBPROCESS_TIMEOUT: Duration = Duration::from_secs(6);

/// Maximum stderr bytes captured for diagnostics.
#[cfg(target_os = "macos")]
const MAX_STDERR_BYTES: usize = 4_096;

/// Hardcoded non-interpolated AppleScript: receives validated allowlisted `targetApp` via
/// `argv` (`osascript -e <script> <targetApp>`), polls `System Events` up to 2.0s until
/// `targetApp` is confirmed frontmost (matching `name`, `displayed name`, `displayed name`
/// with `.app` when Finder's `AppleShowAllExtensions` is enabled, or guarded `short name`
/// for Electron apps such as `Antigravity IDE`), then sends `⌘N`, waits 0.28s, and sends
/// `⌘V` (pausing in the input box). Fails cleanly if `targetApp` never becomes frontmost.
#[cfg(target_os = "macos")]
const APPLESCRIPT_PASTE_ONLY: &str = r#"on run argv
    set targetApp to item 1 of argv
    set targetAppBundle to targetApp & ".app"
    set isFront to false
    tell application "System Events"
        repeat 20 times
            try
                set frontProc to first application process whose frontmost is true
                set frontName to name of frontProc
                set frontDisplayed to displayed name of frontProc
                if frontName is targetApp or frontDisplayed is targetApp or frontDisplayed is targetAppBundle then
                    set isFront to true
                    exit repeat
                end if
                try
                    set frontShort to short name of frontProc
                    if frontShort is targetApp then
                        set isFront to true
                        exit repeat
                    end if
                end try
            end try
            delay 0.1
        end repeat
        if not isFront then
            error "target app did not become frontmost" number 1001
        end if
        keystroke "n" using command down
        delay 0.28
        keystroke "v" using command down
    end tell
end run"#;

/// Hardcoded non-interpolated AppleScript: same frontmost verification as
/// `APPLESCRIPT_PASTE_ONLY`, then sends `⌘N`, `⌘V`, and Return (`key code 36`).
#[cfg(target_os = "macos")]
const APPLESCRIPT_PASTE_AND_SEND: &str = r#"on run argv
    set targetApp to item 1 of argv
    set targetAppBundle to targetApp & ".app"
    set isFront to false
    tell application "System Events"
        repeat 20 times
            try
                set frontProc to first application process whose frontmost is true
                set frontName to name of frontProc
                set frontDisplayed to displayed name of frontProc
                if frontName is targetApp or frontDisplayed is targetApp or frontDisplayed is targetAppBundle then
                    set isFront to true
                    exit repeat
                end if
                try
                    set frontShort to short name of frontProc
                    if frontShort is targetApp then
                        set isFront to true
                        exit repeat
                    end if
                end try
            end try
            delay 0.1
        end repeat
        if not isFront then
            error "target app did not become frontmost" number 1001
        end if
        keystroke "n" using command down
        delay 0.28
        keystroke "v" using command down
        delay 0.12
        key code 36
    end tell
end run"#;

/// macOS System Settings deep link for Privacy & Security → Accessibility.
#[cfg(target_os = "macos")]
const ACCESSIBILITY_SETTINGS_URL: &str =
    "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility";

#[cfg(target_os = "macos")]
#[link(name = "ApplicationServices", kind = "framework")]
extern "C" {
    // macOS `Boolean` is `unsigned char` (`0` = false, non-zero = true).
    fn AXIsProcessTrusted() -> u8;
}

/// Check whether this process has been granted macOS Accessibility trust.
pub fn is_accessibility_trusted() -> bool {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `AXIsProcessTrusted` takes no arguments and returns macOS `Boolean` (`u8`).
        unsafe { AXIsProcessTrusted() != 0 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// Open macOS System Settings directly to Privacy & Security → Accessibility.
pub fn open_accessibility_settings() -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        run_command_with_timeout(
            "/usr/bin/open",
            &[ACCESSIBILITY_SETTINGS_URL],
            None,
            SUBPROCESS_TIMEOUT,
        )
        .map_err(|e| format!("failed to open Accessibility settings: {e}"))
    }
    #[cfg(not(target_os = "macos"))]
    {
        Err("Accessibility settings are only available on macOS".to_string())
    }
}

/// Supported handoff destinations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandoffTarget {
    Antigravity,
    Codex,
    Claude,
}

impl HandoffTarget {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "antigravity" => Ok(Self::Antigravity),
            "codex" => Ok(Self::Codex),
            "claude" | "claude_code" | "claude-code" => Ok(Self::Claude),
            other => Err(format!(
                "unsupported handoff target `{other}`: expected `antigravity`, `codex`, or `claude`"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Antigravity => "antigravity",
            Self::Codex => "codex",
            Self::Claude => "claude",
        }
    }

    pub fn to_tool_kind(self) -> ToolKind {
        match self {
            Self::Antigravity => ToolKind::Antigravity,
            Self::Codex => ToolKind::Codex,
            Self::Claude => ToolKind::Claude,
        }
    }
}

/// Execution mode achieved by a handoff invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandoffMode {
    /// Antigravity activated, `⌘N` + `⌘V` dispatched, paused in input box.
    Automated,
    /// Antigravity activated, `⌘N` + `⌘V` + `Return` dispatched (`auto_send_enter == true`).
    AutomatedSent,
    /// Brief copied to clipboard and Antigravity focused (or user notified to paste manually).
    ClipboardFallback,
    /// Cross-tool brief compiled and copied to clipboard (Codex / Claude Code).
    ClipboardOnly,
}

/// Structured handoff result returned to Tauri windows (`"main"` and `"pill"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HandoffResult {
    pub target: String,
    pub mode: HandoffMode,
    pub workspace_id: String,
    pub topic_id: String,
    pub topic_title: String,
    pub revision: i64,
    pub previous_tokens: u64,
    pub compiled_tokens: usize,
    pub saved_percent: f64,
    pub accessibility_granted: bool,
    pub clipboard_copied: bool,
    pub activated_app: Option<String>,
    pub hint: String,
    pub rendered_markdown: String,
}

/// Runtime options controlling handoff execution.
#[derive(Debug, Clone, Default)]
pub struct HandoffOptions {
    pub auto_send_enter: bool,
    pub preferred_antigravity_app: Option<String>,
    pub token_budget: usize,
}

/// Intermediate brief snapshot computed before releasing the SQLite mutex.
#[derive(Debug, Clone)]
pub struct PreparedHandoff {
    pub target: HandoffTarget,
    pub brief: CompiledBrief,
    pub previous_tokens: u64,
}

/// Platform side-effect abstraction enabling deterministic unit testing of every
/// handoff branch without touching the system clipboard or dispatching OS keystrokes.
pub trait HandoffExecutor: Send + Sync {
    fn copy_to_clipboard(&self, text: &str) -> Result<(), String>;
    fn is_accessibility_trusted(&self) -> bool;
    fn activate_allowlisted_app(&self, app_name: &'static str) -> Result<(), String>;
    fn run_antigravity_keystrokes(
        &self,
        app_name: &'static str,
        auto_send_enter: bool,
    ) -> Result<(), String>;
}

/// Production macOS handoff executor backed by `pbcopy`, `open -a`, `AXIsProcessTrusted`,
/// and static non-interpolated `osascript`.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemHandoffExecutor;

/// Build a `/usr/bin/pbcopy` `Command` with explicit UTF-8 locale environment variables so
/// macOS `.app` bundles launched via Finder/Dock/`launchd` (where `LANG`/`LC_CTYPE` are
/// absent) never mangle UTF-8 / CJK briefs into MacRoman.
#[cfg(target_os = "macos")]
pub(crate) fn build_pbcopy_command() -> Command {
    let pbcopy = if Path::new("/usr/bin/pbcopy").exists() {
        "/usr/bin/pbcopy"
    } else {
        "pbcopy"
    };
    let mut cmd = Command::new(pbcopy);
    cmd.env_remove("LC_ALL")
        .env("LANG", "en_US.UTF-8")
        .env("LC_CTYPE", "UTF-8");
    cmd
}

impl HandoffExecutor for SystemHandoffExecutor {
    fn copy_to_clipboard(&self, text: &str) -> Result<(), String> {
        #[cfg(target_os = "macos")]
        {
            run_prepared_command_with_timeout(
                build_pbcopy_command(),
                "pbcopy",
                Some(text.as_bytes()),
                SUBPROCESS_TIMEOUT,
            )
            .map_err(|e| format!("failed to copy brief to clipboard via pbcopy: {e}"))
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = text;
            Err("clipboard copy via pbcopy is only supported on macOS".to_string())
        }
    }

    fn is_accessibility_trusted(&self) -> bool {
        is_accessibility_trusted()
    }

    fn activate_allowlisted_app(&self, app_name: &'static str) -> Result<(), String> {
        // Defense-in-depth: re-verify strict allowlist even though type is `&'static str`.
        let validated = validate_allowlisted_app_name(app_name)
            .ok_or_else(|| format!("refusing to activate non-allowlisted app `{app_name}`"))?;
        #[cfg(target_os = "macos")]
        {
            run_command_with_timeout("/usr/bin/open", &["-a", validated], None, SUBPROCESS_TIMEOUT)
                .map_err(|e| format!("failed to activate {validated}: {e}"))
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = validated;
            Err("macOS application activation is only supported on macOS".to_string())
        }
    }

    fn run_antigravity_keystrokes(
        &self,
        app_name: &'static str,
        auto_send_enter: bool,
    ) -> Result<(), String> {
        let validated = validate_allowlisted_app_name(app_name)
            .ok_or_else(|| format!("refusing to automate non-allowlisted app `{app_name}`"))?;
        #[cfg(target_os = "macos")]
        {
            let script = if auto_send_enter {
                APPLESCRIPT_PASTE_AND_SEND
            } else {
                APPLESCRIPT_PASTE_ONLY
            };
            run_command_with_timeout(
                "/usr/bin/osascript",
                &["-e", script, validated],
                None,
                SUBPROCESS_TIMEOUT,
            )
            .map_err(|e| format!("AppleScript automation failed: {e}"))
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (validated, auto_send_enter);
            Err("AppleScript keystroke automation is only supported on macOS".to_string())
        }
    }
}

/// Validate a candidate app name against `ALLOWED_ANTIGRAVITY_APPS`, returning the
/// canonical `&'static str` entry if permitted.
pub fn validate_allowlisted_app_name(name: &str) -> Option<&'static str> {
    let trimmed = name.trim();
    ALLOWED_ANTIGRAVITY_APPS
        .iter()
        .copied()
        .find(|allowed| *allowed == trimmed)
}

/// Resolve the allowlisted Antigravity macOS application name (`"Antigravity"` or
/// `"Antigravity IDE"`), checking installed `.app` bundles under `/Applications` and
/// `~/Applications` when no valid preference is supplied.
pub fn resolve_antigravity_app_name(preferred: Option<&str>) -> &'static str {
    if let Some(pref) = preferred.and_then(validate_allowlisted_app_name) {
        return pref;
    }

    for candidate in ALLOWED_ANTIGRAVITY_APPS {
        if app_bundle_exists(candidate) {
            return candidate;
        }
    }

    ALLOWED_ANTIGRAVITY_APPS[0]
}

/// Returns `true` if either allowlisted Antigravity `.app` bundle exists on disk.
pub fn is_antigravity_app_installed() -> bool {
    ALLOWED_ANTIGRAVITY_APPS
        .iter()
        .any(|candidate| app_bundle_exists(candidate))
}

fn app_bundle_exists(app_name: &str) -> bool {
    let bundle_name = format!("{app_name}.app");
    if Path::new("/Applications").join(&bundle_name).exists() {
        return true;
    }
    if let Some(home) = dirs::home_dir() {
        if home.join("Applications").join(&bundle_name).exists() {
            return true;
        }
    }
    false
}

/// Compute token reduction percentage rounded to 1 decimal place (`0.0..=100.0`).
pub fn compute_saved_percent(previous_tokens: u64, compiled_tokens: usize) -> f64 {
    if previous_tokens == 0 {
        return 0.0;
    }
    let compiled = compiled_tokens as u64;
    if compiled >= previous_tokens {
        return 0.0;
    }
    let saved = previous_tokens - compiled;
    let raw_pct = (saved as f64 / previous_tokens as f64) * 100.0;
    ((raw_pct * 10.0).round() / 10.0).clamp(0.0, 100.0)
}

/// Resolve the most relevant pre-handoff `input_tokens` footprint strictly scoped to
/// `workspace_id` (NEVER leaking tokens from another workspace's sessions).
///
/// Priority:
/// 1. Active session in `workspace_id` matching `target.to_tool_kind()`.
/// 2. Any active session in `workspace_id`.
/// 3. Most recent inactive session in `workspace_id` matching `target.to_tool_kind()`.
/// 4. Any most recent session in `workspace_id`.
pub fn resolve_previous_tokens(
    store: &GraftStore,
    workspace_id: &str,
    target: HandoffTarget,
) -> u64 {
    let target_tool = target.to_tool_kind();

    if let Ok(active_ws_sessions) = store.list_sessions(Some(workspace_id), true, 20) {
        if let Some(tok) = active_ws_sessions
            .iter()
            .filter(|s| s.tool == target_tool)
            .map(session_token_footprint)
            .find(|&t| t > 0)
        {
            return tok;
        }
        if let Some(tok) = active_ws_sessions
            .iter()
            .map(session_token_footprint)
            .find(|&t| t > 0)
        {
            return tok;
        }
    }

    if let Ok(all_ws_sessions) = store.list_sessions(Some(workspace_id), false, 20) {
        if let Some(tok) = all_ws_sessions
            .iter()
            .filter(|s| s.tool == target_tool)
            .map(session_token_footprint)
            .find(|&t| t > 0)
        {
            return tok;
        }
        if let Some(tok) = all_ws_sessions
            .iter()
            .map(session_token_footprint)
            .find(|&t| t > 0)
        {
            return tok;
        }
    }

    0
}

/// Mark active sessions for `(workspace_id, target.to_tool_kind())` as inactive after a
/// successful handoff so stale bloated sessions do not remain active. (If the user continues
/// writing in an old session, `SessionWatcher` automatically flips `is_active` back to `true`.)
pub fn deactivate_handed_off_sessions(
    store: &GraftStore,
    workspace_id: &str,
    target: HandoffTarget,
) -> Result<usize, String> {
    let target_tool = target.to_tool_kind();
    let active_sessions = store
        .list_sessions(Some(workspace_id), true, 50)
        .map_err(|e| format!("failed to list active sessions for handoff deactivation: {e}"))?;

    let mut deactivated = 0usize;
    for sess in active_sessions {
        if sess.tool == target_tool {
            store
                .set_session_active(&sess.log_path, false)
                .map_err(|e| format!("failed to deactivate handed-off session: {e}"))?;
            deactivated += 1;
        }
    }
    Ok(deactivated)
}

fn session_token_footprint(session: &graft_core::Session) -> u64 {
    if session.input_tokens > 0 {
        session.input_tokens as u64
    } else if session.total_tokens > 0 {
        session.total_tokens as u64
    } else {
        0
    }
}

/// Step 1 (fast `<50ms` DB read): compile the deterministic brief and resolve pre-handoff tokens.
pub fn prepare_handoff_brief(
    store: &GraftStore,
    target: HandoffTarget,
    workspace_id: &str,
    topic_id: &str,
    focus_node_id: Option<&str>,
    token_budget: usize,
) -> Result<PreparedHandoff, String> {
    let brief = store
        .compile_brief(workspace_id, topic_id, focus_node_id, token_budget)
        .map_err(|e| format!("failed to compile brief: {e}"))?;
    let previous_tokens = resolve_previous_tokens(store, workspace_id, target);
    Ok(PreparedHandoff {
        target,
        brief,
        previous_tokens,
    })
}

/// Step 2 (OS automation; run inside `spawn_blocking` with no DB lock held): copy brief to
/// clipboard and perform target-specific handoff with graceful fallback.
pub fn run_handoff_action(
    prepared: PreparedHandoff,
    options: &HandoffOptions,
    executor: &dyn HandoffExecutor,
) -> Result<HandoffResult, String> {
    let PreparedHandoff {
        target,
        brief,
        previous_tokens,
    } = prepared;

    executor.copy_to_clipboard(&brief.rendered_markdown)?;

    let compiled_tokens = brief.estimated_tokens;
    let saved_percent = compute_saved_percent(previous_tokens, compiled_tokens);
    let accessibility_granted = executor.is_accessibility_trusted();

    match target {
        HandoffTarget::Antigravity => {
            let app_name =
                resolve_antigravity_app_name(options.preferred_antigravity_app.as_deref());

            let activated = match executor.activate_allowlisted_app(app_name) {
                Ok(()) => true,
                Err(err) => {
                    warn!(app = app_name, error = %err, "could not activate Antigravity; falling back to clipboard");
                    false
                }
            };

            if !activated {
                return Ok(HandoffResult {
                    target: target.as_str().to_string(),
                    mode: HandoffMode::ClipboardFallback,
                    workspace_id: brief.workspace_id,
                    topic_id: brief.topic_id,
                    topic_title: brief.topic_title,
                    revision: brief.revision,
                    previous_tokens,
                    compiled_tokens,
                    saved_percent,
                    accessibility_granted,
                    clipboard_copied: true,
                    activated_app: None,
                    hint: CLIPBOARD_ONLY_ANTIGRAVITY_HINT.to_string(),
                    rendered_markdown: brief.rendered_markdown,
                });
            }

            if accessibility_granted {
                match executor.run_antigravity_keystrokes(app_name, options.auto_send_enter) {
                    Ok(()) => {
                        let (mode, hint) = if options.auto_send_enter {
                            (HandoffMode::AutomatedSent, AUTOMATED_SENT_HINT)
                        } else {
                            (HandoffMode::Automated, AUTOMATED_PASTE_HINT)
                        };
                        return Ok(HandoffResult {
                            target: target.as_str().to_string(),
                            mode,
                            workspace_id: brief.workspace_id,
                            topic_id: brief.topic_id,
                            topic_title: brief.topic_title,
                            revision: brief.revision,
                            previous_tokens,
                            compiled_tokens,
                            saved_percent,
                            accessibility_granted: true,
                            clipboard_copied: true,
                            activated_app: Some(app_name.to_string()),
                            hint: hint.to_string(),
                            rendered_markdown: brief.rendered_markdown,
                        });
                    }
                    Err(err) => {
                        warn!(
                            app = app_name,
                            error = %err,
                            "Antigravity keystroke automation failed; gracefully degrading to clipboard_fallback"
                        );
                    }
                }
            }

            Ok(HandoffResult {
                target: target.as_str().to_string(),
                mode: HandoffMode::ClipboardFallback,
                workspace_id: brief.workspace_id,
                topic_id: brief.topic_id,
                topic_title: brief.topic_title,
                revision: brief.revision,
                previous_tokens,
                compiled_tokens,
                saved_percent,
                accessibility_granted,
                clipboard_copied: true,
                activated_app: Some(app_name.to_string()),
                hint: FALLBACK_HINT.to_string(),
                rendered_markdown: brief.rendered_markdown,
            })
        }
        HandoffTarget::Codex => Ok(HandoffResult {
            target: target.as_str().to_string(),
            mode: HandoffMode::ClipboardOnly,
            workspace_id: brief.workspace_id,
            topic_id: brief.topic_id,
            topic_title: brief.topic_title,
            revision: brief.revision,
            previous_tokens,
            compiled_tokens,
            saved_percent,
            accessibility_granted,
            clipboard_copied: true,
            activated_app: None,
            hint: "已复制简报到剪贴板 · 可直接粘贴到 Codex 或使用 `codex -p graft` 续跑"
                .to_string(),
            rendered_markdown: brief.rendered_markdown,
        }),
        HandoffTarget::Claude => Ok(HandoffResult {
            target: target.as_str().to_string(),
            mode: HandoffMode::ClipboardOnly,
            workspace_id: brief.workspace_id,
            topic_id: brief.topic_id,
            topic_title: brief.topic_title,
            revision: brief.revision,
            previous_tokens,
            compiled_tokens,
            saved_percent,
            accessibility_granted,
            clipboard_copied: true,
            activated_app: None,
            hint: "已复制简报到剪贴板 · 可直接粘贴到 Claude Code 新会话中".to_string(),
            rendered_markdown: brief.rendered_markdown,
        }),
    }
}

/// Combined helper for synchronous call sites and unit tests.
pub fn execute_handoff(
    store: &GraftStore,
    target: HandoffTarget,
    workspace_id: &str,
    topic_id: &str,
    focus_node_id: Option<&str>,
    options: &HandoffOptions,
    executor: &dyn HandoffExecutor,
) -> Result<HandoffResult, String> {
    let prepared = prepare_handoff_brief(
        store,
        target,
        workspace_id,
        topic_id,
        focus_node_id,
        options.token_budget,
    )?;
    run_handoff_action(prepared, options, executor)
}

/// Execute a subprocess directly (NO shell) with optional piped stdin and a strict wall-clock
/// timeout, killing and reaping the child process if it exceeds `timeout`.
#[cfg(target_os = "macos")]
fn run_command_with_timeout(
    program: &str,
    args: &[&str],
    stdin_bytes: Option<&[u8]>,
    timeout: Duration,
) -> Result<(), String> {
    let mut cmd = Command::new(program);
    cmd.args(args);
    run_prepared_command_with_timeout(cmd, program, stdin_bytes, timeout)
}

#[cfg(target_os = "macos")]
fn run_prepared_command_with_timeout(
    mut cmd: Command,
    program: &str,
    stdin_bytes: Option<&[u8]>,
    timeout: Duration,
) -> Result<(), String> {
    cmd.stdout(Stdio::null())
        .stderr(Stdio::piped())
        .stdin(if stdin_bytes.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        });

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn `{program}`: {e}"))?;

    // Drain stderr concurrently on a bounded helper thread so pipes never block.
    let stderr_handle = child.stderr.take().map(|stderr| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = stderr.take(MAX_STDERR_BYTES as u64).read_to_end(&mut buf);
            String::from_utf8_lossy(&buf).trim().to_string()
        })
    });

    // Write stdin on a helper thread so large briefs never deadlock pipe buffers.
    let stdin_handle = if let (Some(bytes), Some(mut stdin)) = (stdin_bytes, child.stdin.take()) {
        let payload = bytes.to_vec();
        Some(thread::spawn(move || {
            let res = stdin.write_all(&payload);
            drop(stdin);
            res
        }))
    } else {
        None
    };

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    if let Some(h) = stdin_handle {
                        let _ = h.join();
                    }
                    if let Some(h) = stderr_handle {
                        let _ = h.join();
                    }
                    return Err(format!("`{program}` timed out after {}s", timeout.as_secs()));
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("error waiting for `{program}`: {err}"));
            }
        }
    };

    let stdin_result = stdin_handle.and_then(|h| h.join().ok());
    let stderr_text = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    if !status.success() {
        if stderr_text.is_empty() {
            return Err(format!("`{program}` exited with status {status}"));
        }
        return Err(format!(
            "`{program}` exited with status {status}: {stderr_text}"
        ));
    }

    if let Some(Err(err)) = stdin_result {
        return Err(format!("failed writing stdin to `{program}`: {err}"));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use graft_core::{CreateNodeInput, NodeKind, NodeStatus, UpsertSessionInput, VerdictBy};

    use super::*;

    struct MockExecutor {
        trusted: bool,
        activate_ok: bool,
        keystrokes_ok: bool,
        clipboard_ok: bool,
        copied: Mutex<Option<String>>,
        activated: Mutex<Vec<String>>,
        keystroke_target_app: Mutex<Option<String>>,
        sent_enter: Mutex<Option<bool>>,
    }

    impl MockExecutor {
        fn new(trusted: bool) -> Self {
            Self {
                trusted,
                activate_ok: true,
                keystrokes_ok: true,
                clipboard_ok: true,
                copied: Mutex::new(None),
                activated: Mutex::new(Vec::new()),
                keystroke_target_app: Mutex::new(None),
                sent_enter: Mutex::new(None),
            }
        }
    }

    impl HandoffExecutor for MockExecutor {
        fn copy_to_clipboard(&self, text: &str) -> Result<(), String> {
            if !self.clipboard_ok {
                return Err("mock pbcopy error".to_string());
            }
            *self.copied.lock().unwrap() = Some(text.to_string());
            Ok(())
        }

        fn is_accessibility_trusted(&self) -> bool {
            self.trusted
        }

        fn activate_allowlisted_app(&self, app_name: &'static str) -> Result<(), String> {
            if !self.activate_ok {
                return Err("app not found".to_string());
            }
            self.activated.lock().unwrap().push(app_name.to_string());
            Ok(())
        }

        fn run_antigravity_keystrokes(
            &self,
            app_name: &'static str,
            auto_send_enter: bool,
        ) -> Result<(), String> {
            *self.keystroke_target_app.lock().unwrap() = Some(app_name.to_string());
            if !self.keystrokes_ok {
                return Err("target app did not become frontmost".to_string());
            }
            *self.sent_enter.lock().unwrap() = Some(auto_send_enter);
            Ok(())
        }
    }

    fn seed_store() -> (GraftStore, String, String) {
        let store = GraftStore::open_in_memory().unwrap();
        let ws = store
            .get_or_create_workspace("/tmp/graft-handoff-test", Some("graft-test"))
            .unwrap();
        let topic = store
            .create_topic(&ws.id, "Auth Refactor", "Switch to PKCE", true)
            .unwrap();
        let mut goal = CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Goal, "Ship PKCE flow");
        goal.status = NodeStatus::Accepted;
        goal.verdict_by = Some(VerdictBy::Human);
        store.create_node(goal).unwrap();

        let mut rl = CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::RedLine,
            "Never store tokens in localStorage",
        );
        rl.status = NodeStatus::Accepted;
        rl.is_global_redline = true;
        rl.verdict_by = Some(VerdictBy::Human);
        store.create_node(rl).unwrap();

        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws.id.clone()),
                topic_id: Some(topic.id.clone()),
                tool: ToolKind::Antigravity,
                external_session_id: Some("conv-1".to_string()),
                log_path: "/tmp/conv-1/transcript.jsonl".to_string(),
                cwd: Some("/tmp/graft-handoff-test".to_string()),
                input_tokens: 128_400,
                output_tokens: 4_200,
                cached_tokens: 40_000,
                total_tokens: 132_600,
                byte_offset: 1024,
                line_cursor: 20,
                epoch: 0,
                is_active: true,
                last_event_at: None,
            })
            .unwrap();

        (store, ws.id, topic.id)
    }

    #[test]
    fn allowlist_strictly_rejects_untrusted_app_names() {
        assert_eq!(
            validate_allowlisted_app_name("Antigravity"),
            Some("Antigravity")
        );
        assert_eq!(
            validate_allowlisted_app_name("  Antigravity IDE "),
            Some("Antigravity IDE")
        );
        assert_eq!(
            validate_allowlisted_app_name("Antigravity\"; do shell script \"id"),
            None
        );
        assert_eq!(validate_allowlisted_app_name("Terminal"), None);
        assert_eq!(validate_allowlisted_app_name(""), None);

        // Even with malicious preferred input, resolver returns an allowlisted static name.
        let resolved = resolve_antigravity_app_name(Some("evil; rm -rf /"));
        assert!(ALLOWED_ANTIGRAVITY_APPS.contains(&resolved));
    }

    #[test]
    fn saved_percent_handles_normal_zero_and_oversized_cases() {
        assert_eq!(compute_saved_percent(0, 1_400), 0.0);
        assert_eq!(compute_saved_percent(128_400, 1_400), 98.9);
        assert_eq!(compute_saved_percent(100_000, 15_000), 85.0);
        assert_eq!(compute_saved_percent(1_000, 1_000), 0.0);
        assert_eq!(compute_saved_percent(500, 1_200), 0.0);
        assert_eq!(compute_saved_percent(10_000, 0), 100.0);
    }

    #[test]
    fn handoff_antigravity_automated_pauses_in_input_box_by_default() {
        let (store, ws_id, topic_id) = seed_store();
        let exec = MockExecutor::new(true);
        let opts = HandoffOptions {
            auto_send_enter: false,
            preferred_antigravity_app: Some("Antigravity".to_string()),
            token_budget: 1_800,
        };

        let res = execute_handoff(
            &store,
            HandoffTarget::Antigravity,
            &ws_id,
            &topic_id,
            None,
            &opts,
            &exec,
        )
        .unwrap();

        assert_eq!(res.mode, HandoffMode::Automated);
        assert_eq!(res.target, "antigravity");
        assert_eq!(res.previous_tokens, 128_400);
        assert!(res.compiled_tokens > 0 && res.compiled_tokens <= 1_800);
        assert!(res.saved_percent > 98.0);
        assert!(res.accessibility_granted);
        assert!(res.clipboard_copied);
        assert_eq!(res.activated_app.as_deref(), Some("Antigravity"));
        assert_eq!(*exec.sent_enter.lock().unwrap(), Some(false));
        assert!(exec.copied.lock().unwrap().as_ref().unwrap().contains("Ship PKCE flow"));
    }

    #[test]
    fn handoff_antigravity_auto_send_enter_returns_automated_sent() {
        let (store, ws_id, topic_id) = seed_store();
        let exec = MockExecutor::new(true);
        let opts = HandoffOptions {
            auto_send_enter: true,
            preferred_antigravity_app: Some("Antigravity IDE".to_string()),
            token_budget: 1_800,
        };

        let res = execute_handoff(
            &store,
            HandoffTarget::Antigravity,
            &ws_id,
            &topic_id,
            None,
            &opts,
            &exec,
        )
        .unwrap();

        assert_eq!(res.mode, HandoffMode::AutomatedSent);
        assert_eq!(res.activated_app.as_deref(), Some("Antigravity IDE"));
        assert_eq!(
            exec.keystroke_target_app.lock().unwrap().as_deref(),
            Some("Antigravity IDE")
        );
        assert_eq!(*exec.sent_enter.lock().unwrap(), Some(true));
    }

    #[test]
    fn handoff_antigravity_falls_back_gracefully_when_accessibility_not_trusted() {
        let (store, ws_id, topic_id) = seed_store();
        let exec = MockExecutor::new(false);
        let opts = HandoffOptions {
            auto_send_enter: false,
            preferred_antigravity_app: Some("Antigravity".to_string()),
            token_budget: 1_800,
        };

        let res = execute_handoff(
            &store,
            HandoffTarget::Antigravity,
            &ws_id,
            &topic_id,
            None,
            &opts,
            &exec,
        )
        .unwrap();

        assert_eq!(res.mode, HandoffMode::ClipboardFallback);
        assert!(!res.accessibility_granted);
        assert!(res.clipboard_copied);
        assert_eq!(res.activated_app.as_deref(), Some("Antigravity"));
        assert_eq!(res.hint, FALLBACK_HINT);
        assert_eq!(*exec.sent_enter.lock().unwrap(), None);
    }

    #[test]
    fn handoff_antigravity_falls_back_when_applescript_or_activation_fails() {
        let (store, ws_id, topic_id) = seed_store();
        let mut exec = MockExecutor::new(true);
        exec.keystrokes_ok = false;
        let opts = HandoffOptions {
            auto_send_enter: false,
            preferred_antigravity_app: Some("Antigravity".to_string()),
            token_budget: 1_800,
        };

        let res = execute_handoff(
            &store,
            HandoffTarget::Antigravity,
            &ws_id,
            &topic_id,
            None,
            &opts,
            &exec,
        )
        .unwrap();
        assert_eq!(res.mode, HandoffMode::ClipboardFallback);
        assert_eq!(res.hint, FALLBACK_HINT);

        // If Antigravity isn't installed / activation fails, still returns clean ClipboardFallback.
        exec.activate_ok = false;
        let res2 = execute_handoff(
            &store,
            HandoffTarget::Antigravity,
            &ws_id,
            &topic_id,
            None,
            &opts,
            &exec,
        )
        .unwrap();
        assert_eq!(res2.mode, HandoffMode::ClipboardFallback);
        assert_eq!(res2.activated_app, None);
        assert_eq!(res2.hint, CLIPBOARD_ONLY_ANTIGRAVITY_HINT);
    }

    #[test]
    fn handoff_to_codex_and_claude_copies_brief_and_returns_clipboard_only() {
        let (store, ws_id, topic_id) = seed_store();
        let exec = MockExecutor::new(false);
        let opts = HandoffOptions {
            auto_send_enter: false,
            preferred_antigravity_app: None,
            token_budget: 1_800,
        };

        let codex = execute_handoff(
            &store,
            HandoffTarget::Codex,
            &ws_id,
            &topic_id,
            None,
            &opts,
            &exec,
        )
        .unwrap();
        assert_eq!(codex.target, "codex");
        assert_eq!(codex.mode, HandoffMode::ClipboardOnly);
        assert!(codex.clipboard_copied);
        assert!(exec.activated.lock().unwrap().is_empty());

        let claude = execute_handoff(
            &store,
            HandoffTarget::Claude,
            &ws_id,
            &topic_id,
            None,
            &opts,
            &exec,
        )
        .unwrap();
        assert_eq!(claude.target, "claude");
        assert_eq!(claude.mode, HandoffMode::ClipboardOnly);
        assert!(claude.clipboard_copied);
    }

    #[test]
    fn handoff_target_parser_supports_aliases_and_rejects_unknown() {
        assert_eq!(HandoffTarget::parse("antigravity").unwrap(), HandoffTarget::Antigravity);
        assert_eq!(HandoffTarget::parse("codex").unwrap(), HandoffTarget::Codex);
        assert_eq!(HandoffTarget::parse("claude").unwrap(), HandoffTarget::Claude);
        assert_eq!(HandoffTarget::parse("claude_code").unwrap(), HandoffTarget::Claude);
        assert!(HandoffTarget::parse("vim").is_err());
    }

    #[test]
    fn resolve_previous_tokens_isolates_workspaces_and_prefers_active_sessions() {
        let (store, ws_b_id, _topic_b_id) = seed_store();

        // Workspace A has NO sessions yet -> MUST NOT borrow Workspace B's 128,400 tokens.
        let ws_a = store
            .get_or_create_workspace("/tmp/graft-handoff-ws-a", Some("ws-a"))
            .unwrap();
        assert_eq!(
            resolve_previous_tokens(&store, &ws_a.id, HandoffTarget::Antigravity),
            0
        );

        // Add an inactive large session and a smaller active session in Workspace A.
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws_a.id.clone()),
                topic_id: None,
                tool: ToolKind::Antigravity,
                external_session_id: Some("old-inactive".to_string()),
                log_path: "/tmp/ws-a/old.jsonl".to_string(),
                cwd: Some(ws_a.root_path.clone()),
                input_tokens: 210_000,
                output_tokens: 2_000,
                cached_tokens: 0,
                total_tokens: 212_000,
                byte_offset: 512,
                line_cursor: 10,
                epoch: 0,
                is_active: false,
                last_event_at: Some("2026-12-29T20:00:00.000000Z".to_string()),
            })
            .unwrap();
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws_a.id.clone()),
                topic_id: None,
                tool: ToolKind::Antigravity,
                external_session_id: Some("live-active".to_string()),
                log_path: "/tmp/ws-a/live.jsonl".to_string(),
                cwd: Some(ws_a.root_path.clone()),
                input_tokens: 64_000,
                output_tokens: 1_000,
                cached_tokens: 0,
                total_tokens: 65_000,
                byte_offset: 1024,
                line_cursor: 12,
                epoch: 0,
                is_active: true,
                last_event_at: Some("2026-12-29T19:00:00.000000Z".to_string()),
            })
            .unwrap();

        // Active session (64,000) takes precedence over newer inactive session (210,000).
        assert_eq!(
            resolve_previous_tokens(&store, &ws_a.id, HandoffTarget::Antigravity),
            64_000
        );
        // Workspace B still resolves its own 128,400 tokens.
        assert_eq!(
            resolve_previous_tokens(&store, &ws_b_id, HandoffTarget::Antigravity),
            128_400
        );
    }

    #[test]
    fn deactivate_handed_off_sessions_only_deactivates_matching_workspace_and_tool() {
        let (store, ws_b_id, _) = seed_store();
        let ws_a = store
            .get_or_create_workspace("/tmp/graft-handoff-deact", Some("ws-deact"))
            .unwrap();

        // Active Antigravity session + active Codex session in ws_a.
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws_a.id.clone()),
                topic_id: None,
                tool: ToolKind::Antigravity,
                external_session_id: Some("ag-a".to_string()),
                log_path: "/tmp/ws-deact/ag.jsonl".to_string(),
                cwd: Some(ws_a.root_path.clone()),
                input_tokens: 90_000,
                output_tokens: 500,
                cached_tokens: 0,
                total_tokens: 90_500,
                byte_offset: 100,
                line_cursor: 5,
                epoch: 0,
                is_active: true,
                last_event_at: None,
            })
            .unwrap();
        store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws_a.id.clone()),
                topic_id: None,
                tool: ToolKind::Codex,
                external_session_id: Some("codex-a".to_string()),
                log_path: "/tmp/ws-deact/codex.jsonl".to_string(),
                cwd: Some(ws_a.root_path.clone()),
                input_tokens: 50_000,
                output_tokens: 500,
                cached_tokens: 0,
                total_tokens: 50_500,
                byte_offset: 100,
                line_cursor: 5,
                epoch: 0,
                is_active: true,
                last_event_at: None,
            })
            .unwrap();

        let count =
            deactivate_handed_off_sessions(&store, &ws_a.id, HandoffTarget::Antigravity).unwrap();
        assert_eq!(count, 1);

        let ag_a = store
            .get_session_by_log_path("/tmp/ws-deact/ag.jsonl")
            .unwrap()
            .unwrap();
        let codex_a = store
            .get_session_by_log_path("/tmp/ws-deact/codex.jsonl")
            .unwrap()
            .unwrap();
        let ag_b = store
            .get_session_by_log_path("/tmp/conv-1/transcript.jsonl")
            .unwrap()
            .unwrap();

        assert!(!ag_a.is_active, "handed-off Antigravity session must be inactive");
        assert!(codex_a.is_active, "Codex session in same workspace must stay active");
        assert!(ag_b.is_active, "Antigravity session in other workspace must stay active");
        let _ = ws_b_id;
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn pbcopy_command_forces_utf8_locale_and_strips_lc_all() {
        let cmd = build_pbcopy_command();
        let envs: Vec<(String, Option<String>)> = cmd
            .get_envs()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().to_string(),
                    v.map(|val| val.to_string_lossy().to_string()),
                )
            })
            .collect();

        assert!(
            envs.iter().any(|(k, v)| k == "LC_ALL" && v.is_none()),
            "pbcopy must explicitly remove LC_ALL so LC_ALL=C cannot break UTF-8: {envs:?}"
        );
        assert!(
            envs.iter()
                .any(|(k, v)| k == "LANG" && v.as_deref() == Some("en_US.UTF-8")),
            "pbcopy must set LANG=en_US.UTF-8: {envs:?}"
        );
        assert!(
            envs.iter()
                .any(|(k, v)| k == "LC_CTYPE" && v.as_deref() == Some("UTF-8")),
            "pbcopy must set LC_CTYPE=UTF-8: {envs:?}"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn applescript_constants_handle_app_extension_and_guarded_short_name() {
        for script in [APPLESCRIPT_PASTE_ONLY, APPLESCRIPT_PASTE_AND_SEND] {
            assert!(script.contains("on run argv"));
            assert!(script.contains("targetApp & \".app\""));
            assert!(script.contains("short name of frontProc"));
            assert!(script.contains("if not isFront then"));
        }
        assert!(!APPLESCRIPT_PASTE_ONLY.contains("key code 36"));
        assert!(APPLESCRIPT_PASTE_AND_SEND.contains("key code 36"));
    }
}
