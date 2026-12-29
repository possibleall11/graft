//! Safe, atomic configuration bridge with symlink preservation, mode-safe temp &
//! timestamped `.bak` backups for:
//! - Antigravity MCP (`~/.gemini/antigravity/mcp_config.json` -> `~/.gemini/config/mcp_config.json`)
//! - Codex MCP (`~/.codex/config.toml`)
//! - Claude Code MCP (`~/.claude.json`, root `"mcpServers"` with `"type": "stdio"`)
//! - Isolated Codex Sawtooth Proxy profile (`[profiles.graft]` + `[model_providers.graft_sawtooth]`)
//!
//! Invariants:
//! - Symlinks (including dangling symlinks) are resolved to their real target before backup/write,
//!   so atomic temp+rename NEVER severs a symlink.
//! - Every write creates a collision-free timestamped `.bak` copy (`create_new(true)`) with
//!   matching permissions when modifying an existing file.
//! - Temp files are created with owner-only or matching file mode atomically on Unix (zero
//!   world-readable window), flushed via `sync_all`, and renamed inside the target's parent dir.
//! - Codex config edits use `toml_edit` to preserve comments and NEVER mutate the user's
//!   existing `model_provider`, `[model_providers.custom]`, `[model_providers.OpenAI]`, etc.
//! - `detect_codex_upstream` extracts ONLY safe routing metadata (`base_url`, `wire_api`,
//!   `env_key` name, `model`) and NEVER logs or stores secret API keys or auth headers.

use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value as JsonValue};
use toml_edit::{Array, DocumentMut, Item, Table, Value as TomlValue};
use uuid::Uuid;

use crate::error::{GraftError, Result};

/// Default server key registered inside MCP configurations.
pub const GRAFT_MCP_SERVER_KEY: &str = "graft";

/// Default Codex profile name for isolated Sawtooth proxy routing.
pub const CODEX_GRAFT_PROFILE_NAME: &str = "graft";

/// Default Codex model provider table name for isolated Sawtooth proxy routing.
pub const CODEX_GRAFT_PROVIDER_NAME: &str = "graft_sawtooth";

const MAX_SYMLINK_DEPTH: usize = 40;
const SENSITIVE_CONFIG_MODE: u32 = 0o600;

/// Target configuration surface managed by `config_bridge`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfigTarget {
    AntigravityMcp,
    CodexMcp,
    ClaudeMcp,
    CodexProfile,
}

/// Result returned after atomically modifying a configuration file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigWriteResult {
    pub config_path: PathBuf,
    pub backup_path: Option<PathBuf>,
    pub changed: bool,
    pub preview: String,
}

/// Read-only snippet preview for UI inspection prior to writing any file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigSnippetPreview {
    pub target: ConfigTarget,
    pub config_path: PathBuf,
    pub snippet: String,
    pub already_configured: bool,
}

/// Safe non-secret routing metadata extracted from a Codex `config.toml` file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodexUpstreamInfo {
    /// Active provider key (`openai` if unset).
    pub active_provider: String,
    /// Upstream base URL (e.g. `https://api.openai.com/v1` or a custom gateway URL).
    pub base_url: Option<String>,
    /// Codex wire protocol (`responses` or `chat`).
    pub wire_api: String,
    /// Environment variable NAME holding credentials (never the secret value itself).
    pub env_key: Option<String>,
    /// Active default model configured in Codex, if present.
    pub model: Option<String>,
    /// `true` when routing through a non-default or custom upstream provider.
    pub is_custom: bool,
}

/// Optional overrides when registering the isolated `[profiles.graft]` Codex profile.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CodexProfileOptions {
    /// Override `wire_api` (defaults to detected upstream `wire_api` or `"responses"`).
    pub wire_api: Option<String>,
    /// Override `env_key` variable name (defaults to detected upstream `env_key` if any).
    pub env_key: Option<String>,
    /// Optional model pinned specifically for `[profiles.graft]`.
    pub model: Option<String>,
}

// =============================================================================
// Default Home Paths
// =============================================================================

fn resolve_home_dir() -> Result<PathBuf> {
    dirs::home_dir()
        .ok_or_else(|| GraftError::Config("could not resolve user home directory".to_string()))
}

/// Resolve Antigravity MCP config path under a given home directory.
///
/// Prefers `<home>/.gemini/antigravity/mcp_config.json` when it exists or is a symlink
/// (which symlink-preserving atomic writes write through to `~/.gemini/config/mcp_config.json`),
/// falling back to `<home>/.gemini/config/mcp_config.json` when only that exists.
pub fn resolve_antigravity_mcp_config_path_in(home: &Path) -> PathBuf {
    let antigravity_path = home
        .join(".gemini")
        .join("antigravity")
        .join("mcp_config.json");
    let config_path = home.join(".gemini").join("config").join("mcp_config.json");

    if fs::symlink_metadata(&antigravity_path).is_ok() {
        antigravity_path
    } else if fs::symlink_metadata(&config_path).is_ok() {
        config_path
    } else {
        antigravity_path
    }
}

/// Default Antigravity MCP config path (`~/.gemini/antigravity/mcp_config.json` or
/// fallback `~/.gemini/config/mcp_config.json`).
pub fn default_antigravity_mcp_config_path() -> Result<PathBuf> {
    let home = resolve_home_dir()?;
    Ok(resolve_antigravity_mcp_config_path_in(&home))
}

/// Default Codex config path: `~/.codex/config.toml`.
pub fn default_codex_config_path() -> Result<PathBuf> {
    Ok(resolve_home_dir()?.join(".codex").join("config.toml"))
}

/// Default Claude Code user-scoped MCP config path: `~/.claude.json`.
pub fn default_claude_mcp_config_path() -> Result<PathBuf> {
    Ok(resolve_home_dir()?.join(".claude.json"))
}

// =============================================================================
// Symlink-Preserving Atomic Write, Collision-Free .bak Backup & Rollback
// =============================================================================

/// Follow a symlink chain (including dangling symlinks) with a loop-depth guard, returning
/// the final real destination path so atomic renames never clobber a symlink.
pub(crate) fn resolve_write_target(path: &Path) -> Result<PathBuf> {
    let mut current = path.to_path_buf();
    for _ in 0..MAX_SYMLINK_DEPTH {
        match fs::symlink_metadata(&current) {
            Ok(meta) if meta.file_type().is_symlink() => {
                let link_target = fs::read_link(&current)?;
                current = if link_target.is_absolute() {
                    link_target
                } else {
                    current
                        .parent()
                        .unwrap_or_else(|| Path::new("."))
                        .join(link_target)
                };
            }
            Ok(_) => return Ok(current),
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(current),
            Err(err) => return Err(GraftError::Io(err)),
        }
    }
    Err(GraftError::Config(format!(
        "symlink loop detected while resolving `{}`",
        path.display()
    )))
}

fn open_new_file_with_mode(path: &Path, mode: u32) -> std::io::Result<fs::File> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        opts.mode(mode);
    }
    #[cfg(not(unix))]
    {
        let _ = mode;
    }
    opts.open(path)
}

fn existing_file_mode(path: &Path, default_mode: u32) -> u32 {
    #[cfg(unix)]
    {
        fs::metadata(path)
            .map(|m| m.permissions().mode() & 0o777)
            .unwrap_or(default_mode)
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        default_mode
    }
}

/// Write `bytes` to `path` atomically (resolving symlinks so symlinks stay intact,
/// creating a sibling temp file with explicit permissions, calling `sync_all`, and renaming).
pub(crate) fn atomic_write_bytes_with_mode(
    path: &Path,
    bytes: &[u8],
    default_new_mode: u32,
) -> Result<()> {
    let target = resolve_write_target(path)?;
    atomic_write_bytes_direct(&target, bytes, default_new_mode)
}

/// Write `bytes` to `path` atomically WITHOUT following symlinks (used by `export_to_project`
/// so untrusted repository symlinks can never redirect writes outside the target directory).
pub(crate) fn atomic_write_bytes_no_follow(
    path: &Path,
    bytes: &[u8],
    default_new_mode: u32,
) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(GraftError::InvalidInput(format!(
                "refusing to write through symlink `{}`",
                path.display()
            )));
        }
        Ok(meta) if meta.is_dir() => {
            return Err(GraftError::InvalidInput(format!(
                "cannot overwrite directory `{}`",
                path.display()
            )));
        }
        Ok(_) => {}
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Err(err) => return Err(GraftError::Io(err)),
    }
    atomic_write_bytes_direct(path, bytes, default_new_mode)
}

fn atomic_write_bytes_direct(target: &Path, bytes: &[u8], default_new_mode: u32) -> Result<()> {
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;

    let file_mode = existing_file_mode(target, default_new_mode);
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("graft-file");
    let tmp_path = parent.join(format!(".{file_name}.graft.tmp.{}", Uuid::new_v4()));

    let write_res = (|| -> Result<()> {
        let mut file = open_new_file_with_mode(&tmp_path, file_mode)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(GraftError::Io(err));
    }

    Ok(())
}

fn create_collision_free_backup(target: &Path) -> Result<Option<PathBuf>> {
    let existing_bytes = match fs::read(target) {
        Ok(b) => b,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(GraftError::Io(err)),
    };

    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("config");
    let mode = existing_file_mode(target, SENSITIVE_CONFIG_MODE);
    let stamp = Utc::now().format("%Y%m%dT%H%M%S%3fZ");

    for attempt in 0..8 {
        let candidate = if attempt == 0 {
            parent.join(format!("{file_name}.graft.{stamp}.bak"))
        } else {
            parent.join(format!(
                "{file_name}.graft.{stamp}.{}.bak",
                &Uuid::new_v4().to_string()[..8]
            ))
        };

        match open_new_file_with_mode(&candidate, mode) {
            Ok(mut bak_file) => {
                if let Err(err) = bak_file.write_all(&existing_bytes).and_then(|_| bak_file.sync_all()) {
                    let _ = fs::remove_file(&candidate);
                    return Err(GraftError::Io(err));
                }
                return Ok(Some(candidate));
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(GraftError::Io(err)),
        }
    }

    Err(GraftError::Config(format!(
        "failed to allocate unique backup path for `{}`",
        target.display()
    )))
}

/// Create a collision-free timestamped `.bak` copy of `path` (following symlinks to their real
/// target and preserving permissions) and atomically write `content`.
pub fn atomic_write_with_backup(path: &Path, content: &str) -> Result<Option<PathBuf>> {
    let target = resolve_write_target(path)?;
    let backup_path = create_collision_free_backup(&target)?;
    atomic_write_bytes_direct(&target, content.as_bytes(), SENSITIVE_CONFIG_MODE)?;
    Ok(backup_path)
}

/// Roll back a configuration file atomically from a previously created `.bak` backup,
/// preserving raw bytes, symlinks, and permissions.
pub fn restore_backup(backup_path: &Path, target_path: &Path) -> Result<()> {
    if !backup_path.exists() {
        return Err(GraftError::NotFound {
            entity: "backup",
            id: backup_path.to_string_lossy().to_string(),
        });
    }
    let bytes = fs::read(backup_path)?;
    let bak_mode = existing_file_mode(backup_path, SENSITIVE_CONFIG_MODE);
    atomic_write_bytes_with_mode(target_path, &bytes, bak_mode)
}

// =============================================================================
// JSON MCP Helpers (Antigravity & Claude Code)
// =============================================================================

fn build_json_mcp_entry(target: ConfigTarget, command: &str, args: &[String]) -> JsonValue {
    match target {
        ConfigTarget::ClaudeMcp => serde_json::json!({
            "type": "stdio",
            "command": command,
            "args": args
        }),
        _ => serde_json::json!({
            "command": command,
            "args": args
        }),
    }
}

fn build_json_mcp_snippet(target: ConfigTarget, command: &str, args: &[String]) -> String {
    let entry = build_json_mcp_entry(target, command, args);
    let snippet = serde_json::json!({
        "mcpServers": {
            GRAFT_MCP_SERVER_KEY: entry
        }
    });
    serde_json::to_string_pretty(&snippet).unwrap_or_default()
}

fn preview_json_mcp_at(
    target: ConfigTarget,
    config_path: &Path,
    command: &str,
    args: &[String],
) -> Result<ConfigSnippetPreview> {
    let trimmed_cmd = command.trim();
    if trimmed_cmd.is_empty() {
        return Err(GraftError::InvalidInput(
            "MCP command cannot be empty".to_string(),
        ));
    }

    let resolved = resolve_write_target(config_path)?;
    let root_obj = read_json_object_or_default(&resolved)?;
    let already_configured = match root_obj.get("mcpServers") {
        None => false,
        Some(val) => {
            let servers = val.as_object().ok_or_else(|| {
                GraftError::Config(format!(
                    "`mcpServers` in `{}` is not a JSON object",
                    config_path.display()
                ))
            })?;
            servers.contains_key(GRAFT_MCP_SERVER_KEY)
        }
    };

    Ok(ConfigSnippetPreview {
        target,
        config_path: config_path.to_path_buf(),
        snippet: build_json_mcp_snippet(target, trimmed_cmd, args),
        already_configured,
    })
}

fn register_json_mcp_at(
    target: ConfigTarget,
    config_path: &Path,
    command: &str,
    args: &[String],
) -> Result<ConfigWriteResult> {
    let trimmed_cmd = command.trim();
    if trimmed_cmd.is_empty() {
        return Err(GraftError::InvalidInput(
            "MCP command cannot be empty".to_string(),
        ));
    }

    let resolved = resolve_write_target(config_path)?;
    let mut root_obj = read_json_object_or_default(&resolved)?;
    let servers_val = root_obj
        .entry("mcpServers".to_string())
        .or_insert_with(|| JsonValue::Object(JsonMap::new()));
    let servers_obj = servers_val.as_object_mut().ok_or_else(|| {
        GraftError::Config(format!(
            "`mcpServers` in `{}` is not a JSON object",
            config_path.display()
        ))
    })?;

    let desired_entry = build_json_mcp_entry(target, trimmed_cmd, args);
    let changed = servers_obj.get(GRAFT_MCP_SERVER_KEY) != Some(&desired_entry);
    let preview = build_json_mcp_snippet(target, trimmed_cmd, args);

    if !changed && resolved.exists() {
        return Ok(ConfigWriteResult {
            config_path: config_path.to_path_buf(),
            backup_path: None,
            changed: false,
            preview,
        });
    }

    servers_obj.insert(GRAFT_MCP_SERVER_KEY.to_string(), desired_entry);
    let rendered = format!(
        "{}\n",
        serde_json::to_string_pretty(&JsonValue::Object(root_obj))?
    );
    let backup_path = atomic_write_with_backup(config_path, &rendered)?;

    Ok(ConfigWriteResult {
        config_path: config_path.to_path_buf(),
        backup_path,
        changed: true,
        preview,
    })
}

fn unregister_json_mcp_at(config_path: &Path) -> Result<ConfigWriteResult> {
    let resolved = resolve_write_target(config_path)?;
    if !resolved.exists() {
        return Ok(ConfigWriteResult {
            config_path: config_path.to_path_buf(),
            backup_path: None,
            changed: false,
            preview: String::new(),
        });
    }

    let mut root_obj = read_json_object_or_default(&resolved)?;
    let removed = root_obj
        .get_mut("mcpServers")
        .and_then(JsonValue::as_object_mut)
        .and_then(|servers| servers.remove(GRAFT_MCP_SERVER_KEY))
        .is_some();

    if !removed {
        return Ok(ConfigWriteResult {
            config_path: config_path.to_path_buf(),
            backup_path: None,
            changed: false,
            preview: String::new(),
        });
    }

    let rendered = format!(
        "{}\n",
        serde_json::to_string_pretty(&JsonValue::Object(root_obj))?
    );
    let backup_path = atomic_write_with_backup(config_path, &rendered)?;

    Ok(ConfigWriteResult {
        config_path: config_path.to_path_buf(),
        backup_path,
        changed: true,
        preview: String::new(),
    })
}

fn read_json_object_or_default(path: &Path) -> Result<JsonMap<String, JsonValue>> {
    if !path.exists() {
        return Ok(JsonMap::new());
    }
    let raw = fs::read_to_string(path)?;
    if raw.trim().is_empty() {
        return Ok(JsonMap::new());
    }
    let val: JsonValue = serde_json::from_str(&raw).map_err(|e| {
        GraftError::Config(format!("invalid JSON in `{}`: {e}", path.display()))
    })?;
    val.as_object().cloned().ok_or_else(|| {
        GraftError::Config(format!(
            "expected top-level JSON object in `{}`",
            path.display()
        ))
    })
}

// --- Antigravity public API ---

pub fn preview_antigravity_mcp(command: &str, args: &[String]) -> Result<ConfigSnippetPreview> {
    let path = default_antigravity_mcp_config_path()?;
    preview_antigravity_mcp_at(&path, command, args)
}

pub fn preview_antigravity_mcp_at(
    config_path: &Path,
    command: &str,
    args: &[String],
) -> Result<ConfigSnippetPreview> {
    preview_json_mcp_at(ConfigTarget::AntigravityMcp, config_path, command, args)
}

pub fn register_antigravity_mcp(command: &str, args: &[String]) -> Result<ConfigWriteResult> {
    let path = default_antigravity_mcp_config_path()?;
    register_antigravity_mcp_at(&path, command, args)
}

pub fn register_antigravity_mcp_at(
    config_path: &Path,
    command: &str,
    args: &[String],
) -> Result<ConfigWriteResult> {
    register_json_mcp_at(ConfigTarget::AntigravityMcp, config_path, command, args)
}

pub fn unregister_antigravity_mcp() -> Result<ConfigWriteResult> {
    let path = default_antigravity_mcp_config_path()?;
    unregister_antigravity_mcp_at(&path)
}

pub fn unregister_antigravity_mcp_at(config_path: &Path) -> Result<ConfigWriteResult> {
    unregister_json_mcp_at(config_path)
}

// --- Claude Code public API (`~/.claude.json`) ---

pub fn preview_claude_mcp(command: &str, args: &[String]) -> Result<ConfigSnippetPreview> {
    let path = default_claude_mcp_config_path()?;
    preview_claude_mcp_at(&path, command, args)
}

pub fn preview_claude_mcp_at(
    config_path: &Path,
    command: &str,
    args: &[String],
) -> Result<ConfigSnippetPreview> {
    preview_json_mcp_at(ConfigTarget::ClaudeMcp, config_path, command, args)
}

pub fn register_claude_mcp(command: &str, args: &[String]) -> Result<ConfigWriteResult> {
    let path = default_claude_mcp_config_path()?;
    register_claude_mcp_at(&path, command, args)
}

pub fn register_claude_mcp_at(
    config_path: &Path,
    command: &str,
    args: &[String],
) -> Result<ConfigWriteResult> {
    register_json_mcp_at(ConfigTarget::ClaudeMcp, config_path, command, args)
}

pub fn unregister_claude_mcp() -> Result<ConfigWriteResult> {
    let path = default_claude_mcp_config_path()?;
    unregister_claude_mcp_at(&path)
}

pub fn unregister_claude_mcp_at(config_path: &Path) -> Result<ConfigWriteResult> {
    unregister_json_mcp_at(config_path)
}

// =============================================================================
// Codex TOML MCP Helpers (comment- & inline-table-preserving via `toml_edit`)
// =============================================================================

/// Ensure `doc[key]` exists as a mutable standard `Table`, transparently upgrading an
/// inline table (e.g. `profiles = {}`) in place while preserving its entries.
fn ensure_mutable_table<'a>(
    doc: &'a mut DocumentMut,
    key: &str,
    config_path: &Path,
) -> Result<&'a mut Table> {
    if !doc.contains_key(key) {
        let mut tbl = Table::new();
        tbl.set_implicit(true);
        doc.insert(key, Item::Table(tbl));
    } else if let Some(inline) = doc.get(key).and_then(Item::as_inline_table) {
        let mut converted = inline.clone().into_table();
        if converted.is_empty() {
            converted.set_implicit(true);
        }
        doc.insert(key, Item::Table(converted));
    }

    doc[key].as_table_mut().ok_or_else(|| {
        GraftError::Config(format!(
            "`{key}` in `{}` is not a TOML table",
            config_path.display()
        ))
    })
}

fn remove_key_from_table_like(doc: &mut DocumentMut, section: &str, key: &str) -> bool {
    let mut removed = false;
    let mut remove_parent = false;
    if let Some(tbl) = doc.get_mut(section).and_then(Item::as_table_like_mut) {
        if tbl.remove(key).is_some() {
            removed = true;
            if tbl.is_empty() {
                remove_parent = true;
            }
        }
    }
    if remove_parent {
        doc.remove(section);
    }
    removed
}

fn build_codex_mcp_snippet(command: &str, args: &[String]) -> String {
    let mut doc = DocumentMut::new();
    let mut mcp_servers = Table::new();
    mcp_servers.set_implicit(true);

    let mut graft_tbl = Table::new();
    graft_tbl.insert("command", toml_edit::value(command));
    let mut arr = Array::new();
    for arg in args {
        arr.push(arg.as_str());
    }
    graft_tbl.insert("args", Item::Value(TomlValue::Array(arr)));

    mcp_servers.insert(GRAFT_MCP_SERVER_KEY, Item::Table(graft_tbl));
    doc.insert("mcp_servers", Item::Table(mcp_servers));
    doc.to_string().trim().to_string()
}

fn read_toml_doc_or_empty(path: &Path) -> Result<DocumentMut> {
    let resolved = resolve_write_target(path)?;
    if !resolved.exists() {
        return Ok(DocumentMut::new());
    }
    let raw = fs::read_to_string(&resolved)?;
    raw.parse::<DocumentMut>().map_err(GraftError::from)
}

pub fn preview_codex_mcp(command: &str, args: &[String]) -> Result<ConfigSnippetPreview> {
    let path = default_codex_config_path()?;
    preview_codex_mcp_at(&path, command, args)
}

pub fn preview_codex_mcp_at(
    config_path: &Path,
    command: &str,
    args: &[String],
) -> Result<ConfigSnippetPreview> {
    let trimmed_cmd = command.trim();
    if trimmed_cmd.is_empty() {
        return Err(GraftError::InvalidInput(
            "MCP command cannot be empty".to_string(),
        ));
    }

    let doc = read_toml_doc_or_empty(config_path)?;
    let already_configured = match doc.get("mcp_servers") {
        None => false,
        Some(item) => {
            let tbl = item.as_table_like().ok_or_else(|| {
                GraftError::Config(format!(
                    "`mcp_servers` in `{}` is not a TOML table",
                    config_path.display()
                ))
            })?;
            tbl.contains_key(GRAFT_MCP_SERVER_KEY)
        }
    };

    Ok(ConfigSnippetPreview {
        target: ConfigTarget::CodexMcp,
        config_path: config_path.to_path_buf(),
        snippet: build_codex_mcp_snippet(trimmed_cmd, args),
        already_configured,
    })
}

pub fn register_codex_mcp(command: &str, args: &[String]) -> Result<ConfigWriteResult> {
    let path = default_codex_config_path()?;
    register_codex_mcp_at(&path, command, args)
}

pub fn register_codex_mcp_at(
    config_path: &Path,
    command: &str,
    args: &[String],
) -> Result<ConfigWriteResult> {
    let trimmed_cmd = command.trim();
    if trimmed_cmd.is_empty() {
        return Err(GraftError::InvalidInput(
            "MCP command cannot be empty".to_string(),
        ));
    }

    let resolved = resolve_write_target(config_path)?;
    let before = if resolved.exists() {
        fs::read_to_string(&resolved)?
    } else {
        String::new()
    };
    let mut doc = if before.is_empty() {
        DocumentMut::new()
    } else {
        before.parse::<DocumentMut>()?
    };

    let servers_tbl = ensure_mutable_table(&mut doc, "mcp_servers", config_path)?;

    let mut graft_tbl = Table::new();
    graft_tbl.insert("command", toml_edit::value(trimmed_cmd));
    let mut arr = Array::new();
    for arg in args {
        arr.push(arg.as_str());
    }
    graft_tbl.insert("args", Item::Value(TomlValue::Array(arr)));
    servers_tbl.insert(GRAFT_MCP_SERVER_KEY, Item::Table(graft_tbl));

    let rendered = ensure_trailing_newline(doc.to_string());
    let preview = build_codex_mcp_snippet(trimmed_cmd, args);

    if resolved.exists() && rendered == before {
        return Ok(ConfigWriteResult {
            config_path: config_path.to_path_buf(),
            backup_path: None,
            changed: false,
            preview,
        });
    }

    let backup_path = atomic_write_with_backup(config_path, &rendered)?;
    Ok(ConfigWriteResult {
        config_path: config_path.to_path_buf(),
        backup_path,
        changed: true,
        preview,
    })
}

pub fn unregister_codex_mcp() -> Result<ConfigWriteResult> {
    let path = default_codex_config_path()?;
    unregister_codex_mcp_at(&path)
}

pub fn unregister_codex_mcp_at(config_path: &Path) -> Result<ConfigWriteResult> {
    let resolved = resolve_write_target(config_path)?;
    if !resolved.exists() {
        return Ok(ConfigWriteResult {
            config_path: config_path.to_path_buf(),
            backup_path: None,
            changed: false,
            preview: String::new(),
        });
    }

    let before = fs::read_to_string(&resolved)?;
    let mut doc = before.parse::<DocumentMut>()?;

    if !remove_key_from_table_like(&mut doc, "mcp_servers", GRAFT_MCP_SERVER_KEY) {
        return Ok(ConfigWriteResult {
            config_path: config_path.to_path_buf(),
            backup_path: None,
            changed: false,
            preview: String::new(),
        });
    }

    let rendered = ensure_trailing_newline(doc.to_string());
    let backup_path = atomic_write_with_backup(config_path, &rendered)?;
    Ok(ConfigWriteResult {
        config_path: config_path.to_path_buf(),
        backup_path,
        changed: true,
        preview: String::new(),
    })
}

// =============================================================================
// Isolated Codex Sawtooth Profile (`[profiles.graft]` + `[model_providers.graft_sawtooth]`)
// =============================================================================

/// Safely detect the active upstream Codex provider's `base_url`, `wire_api`, `env_key` name,
/// and default `model` from `config_path` without ever logging or storing secret tokens.
pub fn detect_codex_upstream(config_path: &Path) -> Result<CodexUpstreamInfo> {
    let resolved = resolve_write_target(config_path)?;
    if !resolved.exists() {
        return Ok(default_openai_upstream());
    }

    let doc = read_toml_doc_or_empty(&resolved)?;
    let model = doc
        .get("model")
        .and_then(Item::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let raw_provider = doc
        .get("model_provider")
        .and_then(Item::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "openai".to_string());

    // Prevent proxy self-loop if someone ever pointed root model_provider to `graft_sawtooth`.
    let active_provider = if raw_provider == CODEX_GRAFT_PROVIDER_NAME {
        find_fallback_provider_name(&doc).unwrap_or_else(|| "openai".to_string())
    } else {
        raw_provider
    };

    let provider_table = doc
        .get("model_providers")
        .and_then(Item::as_table_like)
        .and_then(|providers| {
            providers
                .get(&active_provider)
                .or_else(|| {
                    providers.iter().find_map(|(k, v)| {
                        if k.eq_ignore_ascii_case(&active_provider)
                            && k != CODEX_GRAFT_PROVIDER_NAME
                        {
                            Some(v)
                        } else {
                            None
                        }
                    })
                })
                .and_then(Item::as_table_like)
        });

    let mut base_url = provider_table
        .and_then(|t| t.get("base_url"))
        .and_then(Item::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let wire_api = provider_table
        .and_then(|t| t.get("wire_api"))
        .and_then(Item::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "responses".to_string());

    // Read ONLY the environment variable NAME (`env_key`), never any literal secret/header/token.
    let env_key = provider_table
        .and_then(|t| t.get("env_key"))
        .and_then(Item::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let is_openai = active_provider.eq_ignore_ascii_case("openai");
    if base_url.is_none() && is_openai {
        base_url = Some("https://api.openai.com/v1".to_string());
    }
    let resolved_env_key = if env_key.is_none() && is_openai {
        Some("OPENAI_API_KEY".to_string())
    } else {
        env_key
    };
    let is_custom = !is_openai
        || base_url
            .as_deref()
            .is_some_and(|u| !is_official_openai_url(u));

    Ok(CodexUpstreamInfo {
        active_provider,
        base_url,
        wire_api,
        env_key: resolved_env_key,
        model,
        is_custom,
    })
}

/// Detect the active Codex upstream from the default `~/.codex/config.toml`.
pub fn detect_default_codex_upstream() -> Result<CodexUpstreamInfo> {
    let path = default_codex_config_path()?;
    detect_codex_upstream(&path)
}

fn is_official_openai_url(url: &str) -> bool {
    let trimmed = url.trim().trim_end_matches('/');
    trimmed.eq_ignore_ascii_case("https://api.openai.com")
        || trimmed
            .get(.."https://api.openai.com/".len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https://api.openai.com/"))
}

fn default_openai_upstream() -> CodexUpstreamInfo {
    CodexUpstreamInfo {
        active_provider: "openai".to_string(),
        base_url: Some("https://api.openai.com/v1".to_string()),
        wire_api: "responses".to_string(),
        env_key: Some("OPENAI_API_KEY".to_string()),
        model: None,
        is_custom: false,
    }
}

fn find_fallback_provider_name(doc: &DocumentMut) -> Option<String> {
    let providers = doc.get("model_providers")?.as_table_like()?;
    for (k, _) in providers.iter() {
        if k != CODEX_GRAFT_PROVIDER_NAME {
            return Some(k.to_string());
        }
    }
    None
}

fn build_codex_profile_snippet(
    proxy_port: u16,
    wire_api: &str,
    env_key: Option<&str>,
    model: Option<&str>,
) -> String {
    let mut doc = DocumentMut::new();

    let mut providers = Table::new();
    providers.set_implicit(true);
    let mut sawtooth = Table::new();
    sawtooth.insert("name", toml_edit::value("Graft Sawtooth Proxy"));
    sawtooth.insert(
        "base_url",
        toml_edit::value(format!("http://127.0.0.1:{proxy_port}/v1")),
    );
    sawtooth.insert("wire_api", toml_edit::value(wire_api));
    if let Some(ek) = env_key {
        sawtooth.insert("env_key", toml_edit::value(ek));
    }
    providers.insert(CODEX_GRAFT_PROVIDER_NAME, Item::Table(sawtooth));
    doc.insert("model_providers", Item::Table(providers));

    let mut profiles = Table::new();
    profiles.set_implicit(true);
    let mut graft_prof = Table::new();
    graft_prof.insert("model_provider", toml_edit::value(CODEX_GRAFT_PROVIDER_NAME));
    if let Some(m) = model {
        graft_prof.insert("model", toml_edit::value(m));
    }
    profiles.insert(CODEX_GRAFT_PROFILE_NAME, Item::Table(graft_prof));
    doc.insert("profiles", Item::Table(profiles));

    doc.to_string().trim().to_string()
}

pub fn preview_codex_graft_profile(
    proxy_port: u16,
    options: &CodexProfileOptions,
) -> Result<ConfigSnippetPreview> {
    let path = default_codex_config_path()?;
    preview_codex_graft_profile_at(&path, proxy_port, options)
}

pub fn preview_codex_graft_profile_at(
    config_path: &Path,
    proxy_port: u16,
    options: &CodexProfileOptions,
) -> Result<ConfigSnippetPreview> {
    if proxy_port == 0 {
        return Err(GraftError::InvalidInput(
            "proxy port must be non-zero".to_string(),
        ));
    }

    let upstream = detect_codex_upstream(config_path)?;
    let wire_api = options
        .wire_api
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&upstream.wire_api);
    let env_key = options
        .env_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or(upstream.env_key.as_deref());
    let model = options
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let doc = read_toml_doc_or_empty(config_path)?;
    let has_profile = match doc.get("profiles") {
        None => false,
        Some(item) => {
            let tbl = item.as_table_like().ok_or_else(|| {
                GraftError::Config(format!(
                    "`profiles` in `{}` is not a TOML table",
                    config_path.display()
                ))
            })?;
            tbl.contains_key(CODEX_GRAFT_PROFILE_NAME)
        }
    };
    let has_provider = match doc.get("model_providers") {
        None => false,
        Some(item) => {
            let tbl = item.as_table_like().ok_or_else(|| {
                GraftError::Config(format!(
                    "`model_providers` in `{}` is not a TOML table",
                    config_path.display()
                ))
            })?;
            tbl.contains_key(CODEX_GRAFT_PROVIDER_NAME)
        }
    };

    Ok(ConfigSnippetPreview {
        target: ConfigTarget::CodexProfile,
        config_path: config_path.to_path_buf(),
        snippet: build_codex_profile_snippet(proxy_port, wire_api, env_key, model),
        already_configured: has_profile && has_provider,
    })
}

pub fn register_codex_graft_profile(
    proxy_port: u16,
    options: &CodexProfileOptions,
) -> Result<ConfigWriteResult> {
    let path = default_codex_config_path()?;
    register_codex_graft_profile_at(&path, proxy_port, options)
}

/// Register the isolated `[profiles.graft]` and `[model_providers.graft_sawtooth]`
/// tables in `config_path` via `toml_edit`.
///
/// Strictly preserves all comments, symlinks, and permissions, and NEVER modifies
/// top-level `model_provider` or any existing `[model_providers.*]` (such as `custom` or `OpenAI`).
pub fn register_codex_graft_profile_at(
    config_path: &Path,
    proxy_port: u16,
    options: &CodexProfileOptions,
) -> Result<ConfigWriteResult> {
    if proxy_port == 0 {
        return Err(GraftError::InvalidInput(
            "proxy port must be non-zero".to_string(),
        ));
    }

    let upstream = detect_codex_upstream(config_path)?;
    let wire_api = options
        .wire_api
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&upstream.wire_api)
        .to_string();
    let env_key = options
        .env_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or(upstream.env_key.as_deref())
        .map(str::to_string);
    let model = options
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let resolved = resolve_write_target(config_path)?;
    let before = if resolved.exists() {
        fs::read_to_string(&resolved)?
    } else {
        String::new()
    };
    let mut doc = if before.is_empty() {
        DocumentMut::new()
    } else {
        before.parse::<DocumentMut>()?
    };

    // 1. Insert/update ONLY `[model_providers.graft_sawtooth]`.
    let providers_tbl = ensure_mutable_table(&mut doc, "model_providers", config_path)?;
    let mut sawtooth_tbl = Table::new();
    sawtooth_tbl.insert("name", toml_edit::value("Graft Sawtooth Proxy"));
    sawtooth_tbl.insert(
        "base_url",
        toml_edit::value(format!("http://127.0.0.1:{proxy_port}/v1")),
    );
    sawtooth_tbl.insert("wire_api", toml_edit::value(wire_api.as_str()));
    if let Some(ref ek) = env_key {
        sawtooth_tbl.insert("env_key", toml_edit::value(ek.as_str()));
    }
    providers_tbl.insert(CODEX_GRAFT_PROVIDER_NAME, Item::Table(sawtooth_tbl));

    // 2. Insert/update ONLY `[profiles.graft]`.
    let profiles_tbl = ensure_mutable_table(&mut doc, "profiles", config_path)?;
    let mut graft_profile = Table::new();
    graft_profile.insert("model_provider", toml_edit::value(CODEX_GRAFT_PROVIDER_NAME));
    if let Some(ref m) = model {
        graft_profile.insert("model", toml_edit::value(m.as_str()));
    }
    profiles_tbl.insert(CODEX_GRAFT_PROFILE_NAME, Item::Table(graft_profile));

    let rendered = ensure_trailing_newline(doc.to_string());
    let preview = build_codex_profile_snippet(
        proxy_port,
        &wire_api,
        env_key.as_deref(),
        model.as_deref(),
    );

    if resolved.exists() && rendered == before {
        return Ok(ConfigWriteResult {
            config_path: config_path.to_path_buf(),
            backup_path: None,
            changed: false,
            preview,
        });
    }

    let backup_path = atomic_write_with_backup(config_path, &rendered)?;
    Ok(ConfigWriteResult {
        config_path: config_path.to_path_buf(),
        backup_path,
        changed: true,
        preview,
    })
}

pub fn unregister_codex_graft_profile() -> Result<ConfigWriteResult> {
    let path = default_codex_config_path()?;
    unregister_codex_graft_profile_at(&path)
}

/// Remove ONLY `[profiles.graft]` and `[model_providers.graft_sawtooth]` from `config_path`,
/// leaving all user profiles, providers, comments, symlinks, and top-level settings intact.
pub fn unregister_codex_graft_profile_at(config_path: &Path) -> Result<ConfigWriteResult> {
    let resolved = resolve_write_target(config_path)?;
    if !resolved.exists() {
        return Ok(ConfigWriteResult {
            config_path: config_path.to_path_buf(),
            backup_path: None,
            changed: false,
            preview: String::new(),
        });
    }

    let before = fs::read_to_string(&resolved)?;
    let mut doc = before.parse::<DocumentMut>()?;

    let removed_profile = remove_key_from_table_like(&mut doc, "profiles", CODEX_GRAFT_PROFILE_NAME);
    let removed_provider =
        remove_key_from_table_like(&mut doc, "model_providers", CODEX_GRAFT_PROVIDER_NAME);

    if !removed_profile && !removed_provider {
        return Ok(ConfigWriteResult {
            config_path: config_path.to_path_buf(),
            backup_path: None,
            changed: false,
            preview: String::new(),
        });
    }

    let rendered = ensure_trailing_newline(doc.to_string());
    let backup_path = atomic_write_with_backup(config_path, &rendered)?;
    Ok(ConfigWriteResult {
        config_path: config_path.to_path_buf(),
        backup_path,
        changed: true,
        preview: String::new(),
    })
}

fn ensure_trailing_newline(mut s: String) -> String {
    if !s.is_empty() && !s.ends_with('\n') {
        s.push('\n');
    }
    s
}
