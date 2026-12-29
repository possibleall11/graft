//! Tool integration detection, read-only config preview generation, and safe
//! opt-in registration/unregistration backed by `graft_core::config_bridge`.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use graft_core::config_bridge::{
    default_antigravity_mcp_config_path, default_claude_mcp_config_path,
    default_codex_config_path, detect_default_codex_upstream, preview_antigravity_mcp,
    preview_claude_mcp, preview_codex_graft_profile, preview_codex_mcp,
    register_antigravity_mcp_at, register_claude_mcp_at, register_codex_graft_profile_at,
    register_codex_mcp_at, unregister_antigravity_mcp_at, unregister_claude_mcp_at,
    unregister_codex_graft_profile_at, unregister_codex_mcp_at, CodexProfileOptions,
    CodexUpstreamInfo, ConfigSnippetPreview, ConfigWriteResult,
};
use graft_watcher::{detect_local_cli_distillers, CliDistillerStatus};
use serde::{Deserialize, Serialize};

use crate::handoff::{is_antigravity_app_installed, resolve_antigravity_app_name};

/// Process-wide mutex serializing external config file edits (`~/.codex/config.toml`,
/// `~/.gemini/antigravity/mcp_config.json`, `~/.claude.json`) so concurrent toggles
/// (e.g. Codex MCP + Codex `[profiles.graft]`) never overwrite each other.
static CONFIG_WRITE_LOCK: Mutex<()> = Mutex::new(());

/// Supported MCP tool registration targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpToolTarget {
    Antigravity,
    Codex,
    Claude,
}

impl McpToolTarget {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "antigravity" | "antigravity_mcp" => Ok(Self::Antigravity),
            "codex" | "codex_mcp" => Ok(Self::Codex),
            "claude" | "claude_code" | "claude-code" | "claude_mcp" => Ok(Self::Claude),
            other => Err(format!(
                "unsupported MCP integration tool `{other}`: expected `antigravity`, `codex`, or `claude`"
            )),
        }
    }
}

/// Detection & read-only snippet status for a single external integration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntegrationItem {
    pub id: String,
    pub label: String,
    pub installed: bool,
    pub configured: bool,
    pub config_path: String,
    pub preview_snippet: String,
    pub error: Option<String>,
}

/// Aggregated integration status returned by `detect_integrations()`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct IntegrationsStatus {
    pub mcp_binary_path: String,
    pub mcp_binary_found: bool,
    pub antigravity_app_installed: bool,
    pub antigravity_app_name: String,
    pub codex_upstream: Option<CodexUpstreamInfo>,
    pub antigravity_mcp: IntegrationItem,
    pub codex_mcp: IntegrationItem,
    pub claude_mcp: IntegrationItem,
    pub codex_profile: IntegrationItem,
    pub items: Vec<IntegrationItem>,
    pub cli_distillers: Vec<CliDistillerStatus>,
}

/// Pure helper for locating `graft-mcp` given candidate exe/workspace/env paths.
pub(crate) fn resolve_graft_mcp_binary_from(
    env_override: Option<&str>,
    exe_path: Option<&Path>,
    workspace_root: Option<&Path>,
    path_lookup: impl Fn(&str) -> Option<PathBuf>,
) -> (String, bool) {
    let bin_name = if cfg!(windows) {
        "graft-mcp.exe"
    } else {
        "graft-mcp"
    };

    if let Some(trimmed) = env_override.map(str::trim).filter(|s| !s.is_empty()) {
        let candidate = PathBuf::from(trimmed);
        if candidate.is_file() {
            let resolved = std::fs::canonicalize(&candidate).unwrap_or(candidate);
            return (resolved.to_string_lossy().to_string(), true);
        }
    }

    if let Some(dir) = exe_path.and_then(Path::parent) {
        for candidate in [
            dir.join(bin_name),
            dir.join("..").join("Resources").join(bin_name),
            dir.join("..").join("release").join(bin_name),
            dir.join("..").join("debug").join(bin_name),
        ] {
            if candidate.is_file() {
                let resolved = std::fs::canonicalize(&candidate).unwrap_or(candidate);
                return (resolved.to_string_lossy().to_string(), true);
            }
        }
    }

    if let Some(ws_root) = workspace_root {
        for profile in ["release", "debug"] {
            let candidate = ws_root.join("target").join(profile).join(bin_name);
            if candidate.is_file() {
                let resolved = std::fs::canonicalize(&candidate).unwrap_or(candidate);
                return (resolved.to_string_lossy().to_string(), true);
            }
        }
    }

    if let Some(found_in_path) = path_lookup(bin_name) {
        return (found_in_path.to_string_lossy().to_string(), true);
    }

    (bin_name.to_string(), false)
}

/// Locate the `graft-mcp` stdio binary cleanly:
/// 1. `GRAFT_MCP_BIN` environment override (when pointing to an existing file).
/// 2. Sibling of the running executable (or macOS `.app/Contents/Resources/graft-mcp`).
/// 3. Workspace `target/release/graft-mcp` or `target/debug/graft-mcp`.
/// 4. `$PATH` lookup.
/// 5. Fallback bare command `"graft-mcp"` with `found = false`.
pub fn resolve_graft_mcp_binary() -> (String, bool) {
    let env_override = std::env::var("GRAFT_MCP_BIN").ok();
    let exe_path = std::env::current_exe().ok();
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    resolve_graft_mcp_binary_from(
        env_override.as_deref(),
        exe_path.as_deref(),
        manifest_dir.parent(),
        find_in_path,
    )
}

fn find_in_path(executable: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(executable);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Inspect installed coding agents and generate read-only config preview snippets without
/// modifying any external config file.
pub fn detect_integrations(
    proxy_port: u16,
    preferred_antigravity_app: Option<&str>,
) -> IntegrationsStatus {
    let (mcp_binary_path, mcp_binary_found) = resolve_graft_mcp_binary();
    let home = dirs::home_dir();

    let antigravity_app_installed = is_antigravity_app_installed();
    let antigravity_app_name = resolve_antigravity_app_name(preferred_antigravity_app).to_string();

    let antigravity_dir_present = home
        .as_ref()
        .is_some_and(|h| h.join(".gemini").join("antigravity").exists() || h.join(".gemini").exists());
    let codex_installed = home.as_ref().is_some_and(|h| h.join(".codex").exists())
        || find_in_path("codex").is_some();
    let claude_installed = home
        .as_ref()
        .is_some_and(|h| h.join(".claude").exists() || h.join(".claude.json").exists())
        || find_in_path("claude").is_some();

    let codex_upstream = detect_default_codex_upstream().ok();

    let antigravity_mcp = build_item(
        "antigravity_mcp",
        "Antigravity MCP",
        antigravity_app_installed || antigravity_dir_present,
        default_antigravity_mcp_config_path()
            .ok()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default(),
        preview_antigravity_mcp(&mcp_binary_path, &[]),
    );

    let codex_mcp = build_item(
        "codex_mcp",
        "Codex MCP",
        codex_installed,
        default_codex_config_path()
            .ok()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default(),
        preview_codex_mcp(&mcp_binary_path, &[]),
    );

    let claude_mcp = build_item(
        "claude_mcp",
        "Claude Code MCP",
        claude_installed,
        default_claude_mcp_config_path()
            .ok()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default(),
        preview_claude_mcp(&mcp_binary_path, &[]),
    );

    let safe_port = if proxy_port == 0 { 7788 } else { proxy_port };
    let codex_profile = build_item(
        "codex_profile",
        "Codex Isolated Sawtooth Profile ([profiles.graft])",
        codex_installed,
        default_codex_config_path()
            .ok()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default(),
        preview_codex_graft_profile(safe_port, &CodexProfileOptions::default()),
    );

    let items = vec![
        antigravity_mcp.clone(),
        codex_mcp.clone(),
        claude_mcp.clone(),
        codex_profile.clone(),
    ];
    let cli_distillers = detect_local_cli_distillers();

    IntegrationsStatus {
        mcp_binary_path,
        mcp_binary_found,
        antigravity_app_installed,
        antigravity_app_name,
        codex_upstream,
        antigravity_mcp,
        codex_mcp,
        claude_mcp,
        codex_profile,
        items,
        cli_distillers,
    }
}

fn build_item(
    id: &str,
    label: &str,
    installed: bool,
    fallback_path: String,
    preview_res: graft_core::Result<ConfigSnippetPreview>,
) -> IntegrationItem {
    match preview_res {
        Ok(preview) => IntegrationItem {
            id: id.to_string(),
            label: label.to_string(),
            installed,
            configured: preview.already_configured,
            config_path: preview.config_path.to_string_lossy().to_string(),
            preview_snippet: preview.snippet,
            error: None,
        },
        Err(err) => IntegrationItem {
            id: id.to_string(),
            label: label.to_string(),
            installed,
            configured: false,
            config_path: fallback_path,
            preview_snippet: String::new(),
            error: Some(err.to_string()),
        },
    }
}

/// Pure helper enforcing missing-binary guard on enable while still permitting unregister,
/// serialized under `CONFIG_WRITE_LOCK` so concurrent edits to shared files never clobber.
pub(crate) fn toggle_mcp_integration_with_paths(
    tool_raw: &str,
    enable: bool,
    mcp_binary: &str,
    mcp_binary_found: bool,
    config_path: &Path,
) -> Result<ConfigWriteResult, String> {
    let target = McpToolTarget::parse(tool_raw)?;

    if enable && !mcp_binary_found {
        return Err(format!(
            "`graft-mcp` binary not found (`{mcp_binary}`); build `cargo build -p graft-mcp` or set `GRAFT_MCP_BIN` before enabling {} MCP",
            tool_raw.trim()
        ));
    }

    let _write_guard = CONFIG_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let res = match (target, enable) {
        (McpToolTarget::Antigravity, true) => {
            register_antigravity_mcp_at(config_path, mcp_binary, &[])
        }
        (McpToolTarget::Antigravity, false) => unregister_antigravity_mcp_at(config_path),
        (McpToolTarget::Codex, true) => register_codex_mcp_at(config_path, mcp_binary, &[]),
        (McpToolTarget::Codex, false) => unregister_codex_mcp_at(config_path),
        (McpToolTarget::Claude, true) => register_claude_mcp_at(config_path, mcp_binary, &[]),
        (McpToolTarget::Claude, false) => unregister_claude_mcp_at(config_path),
    };

    res.map_err(|e| format!("failed to update {} MCP config: {e}", tool_raw.trim()))
}

/// Enable or disable Graft MCP server registration for Antigravity, Codex, or Claude Code
/// via symlink-preserving atomic writes + timestamped `.bak` backups.
pub fn toggle_mcp_integration(tool_raw: &str, enable: bool) -> Result<ConfigWriteResult, String> {
    let target = McpToolTarget::parse(tool_raw)?;
    let config_path = match target {
        McpToolTarget::Antigravity => default_antigravity_mcp_config_path(),
        McpToolTarget::Codex => default_codex_config_path(),
        McpToolTarget::Claude => default_claude_mcp_config_path(),
    }
    .map_err(|e| format!("failed to resolve {} MCP config path: {e}", tool_raw.trim()))?;

    let (mcp_binary, mcp_binary_found) = resolve_graft_mcp_binary();
    toggle_mcp_integration_with_paths(
        tool_raw,
        enable,
        &mcp_binary,
        mcp_binary_found,
        &config_path,
    )
}

/// Serialized helper for registering or unregistering `[profiles.graft]` at a specific
/// Codex `config.toml` path.
pub(crate) fn toggle_codex_graft_profile_at(
    config_path: &Path,
    proxy_port: u16,
    enable: bool,
) -> Result<ConfigWriteResult, String> {
    let _write_guard = CONFIG_WRITE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let res = if enable {
        register_codex_graft_profile_at(config_path, proxy_port, &CodexProfileOptions::default())
    } else {
        unregister_codex_graft_profile_at(config_path)
    };
    res.map_err(|e| format!("failed to update Codex [profiles.graft]: {e}"))
}

/// Enable or disable the isolated Codex `[profiles.graft]` + `[model_providers.graft_sawtooth]`
/// configuration without ever mutating the user's existing default provider or profiles.
pub fn toggle_codex_graft_profile(
    proxy_port: u16,
    enable: bool,
) -> Result<ConfigWriteResult, String> {
    let config_path = default_codex_config_path()
        .map_err(|e| format!("failed to resolve Codex config path: {e}"))?;
    toggle_codex_graft_profile_at(&config_path, proxy_port, enable)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_tool_target_parser_accepts_expected_aliases() {
        assert_eq!(
            McpToolTarget::parse("antigravity").unwrap(),
            McpToolTarget::Antigravity
        );
        assert_eq!(
            McpToolTarget::parse("antigravity_mcp").unwrap(),
            McpToolTarget::Antigravity
        );
        assert_eq!(McpToolTarget::parse("codex").unwrap(), McpToolTarget::Codex);
        assert_eq!(
            McpToolTarget::parse("claude_code").unwrap(),
            McpToolTarget::Claude
        );
        assert_eq!(
            McpToolTarget::parse("claude").unwrap(),
            McpToolTarget::Claude
        );
        assert!(McpToolTarget::parse("unknown").is_err());
    }

    #[test]
    fn detect_integrations_returns_all_four_items_without_panicking() {
        let status = detect_integrations(7788, None);
        assert_eq!(status.items.len(), 4);
        assert!(!status.mcp_binary_path.is_empty());
        assert_eq!(status.antigravity_mcp.id, "antigravity_mcp");
        assert_eq!(status.codex_mcp.id, "codex_mcp");
        assert_eq!(status.claude_mcp.id, "claude_mcp");
        assert_eq!(status.codex_profile.id, "codex_profile");
        assert_eq!(status.cli_distillers.len(), 2);
        assert!(status
            .cli_distillers
            .iter()
            .any(|c| c.provider == graft_watcher::DistillerProvider::GeminiCli));
        assert!(status
            .cli_distillers
            .iter()
            .any(|c| c.provider == graft_watcher::DistillerProvider::AgyCli));
    }

    #[test]
    fn resolve_graft_mcp_binary_prefers_sibling_then_workspace_then_fallback() {
        let tmp = std::env::temp_dir().join(format!("graft-mcp-loc-{}", uuid::Uuid::new_v4()));
        let bin_dir = tmp.join("bin");
        let ws_debug = tmp.join("ws").join("target").join("debug");
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::create_dir_all(&ws_debug).unwrap();

        let bin_name = if cfg!(windows) {
            "graft-mcp.exe"
        } else {
            "graft-mcp"
        };
        let ws_bin = ws_debug.join(bin_name);
        std::fs::write(&ws_bin, b"stub").unwrap();

        let fake_exe = bin_dir.join("graft");
        // No sibling yet -> resolves workspace target/debug/graft-mcp.
        let (path1, found1) = resolve_graft_mcp_binary_from(
            None,
            Some(&fake_exe),
            Some(&tmp.join("ws")),
            |_| None,
        );
        assert!(found1);
        assert!(path1.ends_with(bin_name));
        assert!(path1.contains("debug"));

        // Sibling exists -> takes precedence over workspace target.
        let sibling_bin = bin_dir.join(bin_name);
        std::fs::write(&sibling_bin, b"stub").unwrap();
        let (path2, found2) = resolve_graft_mcp_binary_from(
            None,
            Some(&fake_exe),
            Some(&tmp.join("ws")),
            |_| None,
        );
        assert!(found2);
        assert_eq!(
            PathBuf::from(&path2),
            std::fs::canonicalize(&sibling_bin).unwrap()
        );

        // Nothing present -> clean fallback with found = false.
        let (path3, found3) = resolve_graft_mcp_binary_from(None, None, None, |_| None);
        assert!(!found3);
        assert_eq!(path3, bin_name);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn toggle_mcp_rejects_enable_when_binary_missing_but_allows_unregister() {
        let tmp = std::env::temp_dir().join(format!("graft-mcp-guard-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let cfg_path = tmp.join("mcp_config.json");

        // Enable with missing binary must fail without creating or mutating the file.
        let err = toggle_mcp_integration_with_paths(
            "antigravity",
            true,
            "graft-mcp",
            false,
            &cfg_path,
        )
        .unwrap_err();
        assert!(err.contains("not found"));
        assert!(!cfg_path.exists());

        // Enable with real binary writes entry cleanly.
        let enabled = toggle_mcp_integration_with_paths(
            "antigravity",
            true,
            "/opt/graft/bin/graft-mcp",
            true,
            &cfg_path,
        )
        .unwrap();
        assert!(enabled.changed);
        assert!(cfg_path.exists());

        // Disable succeeds even when binary is currently absent from disk.
        let disabled = toggle_mcp_integration_with_paths(
            "antigravity",
            false,
            "graft-mcp",
            false,
            &cfg_path,
        )
        .unwrap();
        assert!(disabled.changed);
        let content = std::fs::read_to_string(&cfg_path).unwrap();
        assert!(!content.contains("/opt/graft/bin/graft-mcp"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn concurrent_codex_mcp_and_profile_writes_never_clobber_each_other() {
        let tmp = std::env::temp_dir().join(format!("graft-codex-race-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let codex_cfg = tmp.join("config.toml");
        std::fs::write(
            &codex_cfg,
            "# user comment\nmodel_provider = \"custom\"\n\n[model_providers.custom]\nbase_url = \"https://relay.example/v1\"\nwire_api = \"responses\"\n",
        )
        .unwrap();

        for _ in 0..8 {
            let p1 = codex_cfg.clone();
            let p2 = codex_cfg.clone();
            let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
            let b1 = barrier.clone();
            let b2 = barrier.clone();

            let t1 = std::thread::spawn(move || {
                b1.wait();
                toggle_mcp_integration_with_paths("codex", true, "/opt/graft/graft-mcp", true, &p1)
                    .unwrap();
            });
            let t2 = std::thread::spawn(move || {
                b2.wait();
                toggle_codex_graft_profile_at(&p2, 7788, true).unwrap();
            });

            t1.join().unwrap();
            t2.join().unwrap();

            let rendered = std::fs::read_to_string(&codex_cfg).unwrap();
            assert!(
                rendered.contains("[mcp_servers.graft]"),
                "lost [mcp_servers.graft] under concurrent write:\n{rendered}"
            );
            assert!(
                rendered.contains("[profiles.graft]"),
                "lost [profiles.graft] under concurrent write:\n{rendered}"
            );
            assert!(
                rendered.contains("[model_providers.graft_sawtooth]"),
                "lost [model_providers.graft_sawtooth] under concurrent write:\n{rendered}"
            );
            assert!(rendered.contains("[model_providers.custom]"));
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
