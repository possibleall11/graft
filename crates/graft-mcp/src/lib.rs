//! `graft-mcp` — Minimal standalone stdio JSON-RPC 2.0 MCP server exposing the six
//! focused Graft reasoning graph tools:
//! `graft_hydrate`, `graft_propose`, `graft_verdict`, `graft_check_redlines`,
//! `graft_complete`, and `graft_status`.

pub mod protocol;
pub mod tools;

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use graft_core::GraftStore;
use serde_json::{json, Value};

use crate::protocol::{
    is_valid_jsonrpc_id, negotiate_protocol_version, read_bounded_line, write_json_line,
    JsonRpcResponse, ReadLineResult, ERR_INVALID_PARAMS, ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND, ERR_PARSE_ERROR, JSONRPC_VERSION, MAX_LINE_BYTES,
};
use crate::tools::{dispatch_tool, tool_definitions, ToolDispatchError};

/// MCP server identifier advertised during initialization.
pub const SERVER_NAME: &str = "graft-mcp";

/// Crate semantic version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Environment variable overriding the default SQLite DB path when `--db` is omitted.
pub const DB_PATH_ENV_VAR: &str = "GRAFT_DB_PATH";

const SERVER_INSTRUCTIONS: &str = "Graft externalizes reasoning state across coding sessions. Call graft_hydrate to load the active topic brief and redlines, graft_check_redlines before risky changes, graft_propose to record proposals/premises/subparts/gaps, graft_verdict to accept or reject nodes (respecting Human Authority Locks), graft_complete when finished, and graft_status for a compact tree overview.";

/// Parsed CLI flags for the `graft-mcp` binary.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CliArgs {
    /// Explicit SQLite database path passed via `--db <path>` or `--db=<path>`.
    pub db_path: Option<PathBuf>,
    /// Print CLI help and exit.
    pub show_help: bool,
    /// Print binary version and exit.
    pub show_version: bool,
}

/// Parse CLI arguments (excluding argv[0]).
pub fn parse_cli_args<I, S>(args: I) -> Result<CliArgs, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut parsed = CliArgs::default();
    let mut iter = args.into_iter();
    while let Some(raw) = iter.next() {
        let arg = raw.as_ref();
        match arg {
            "-h" | "--help" => parsed.show_help = true,
            "-V" | "--version" => parsed.show_version = true,
            "--db" => {
                let next = iter
                    .next()
                    .ok_or_else(|| "missing value for `--db <path>`".to_string())?;
                let val = next.as_ref().trim();
                if val.is_empty() {
                    return Err("`--db` path cannot be empty".to_string());
                }
                if val.starts_with('-') {
                    return Err(format!(
                        "missing value for `--db <path>` (got flag `{val}`; use `--db={val}` if passing a path starting with `-`)"
                    ));
                }
                if val.contains('\0') {
                    return Err("`--db` path cannot contain NUL bytes".to_string());
                }
                parsed.db_path = Some(PathBuf::from(val));
            }
            other if other.starts_with("--db=") => {
                let val = other.strip_prefix("--db=").unwrap_or("").trim();
                if val.is_empty() {
                    return Err("`--db` path cannot be empty".to_string());
                }
                if val.contains('\0') {
                    return Err("`--db` path cannot contain NUL bytes".to_string());
                }
                parsed.db_path = Some(PathBuf::from(val));
            }
            unknown => {
                return Err(format!(
                    "unrecognized argument `{unknown}` (run `graft-mcp --help` for usage)"
                ));
            }
        }
    }
    Ok(parsed)
}

/// Open `GraftStore` with precedence:
/// 1. Explicit `--db <path>` CLI argument
/// 2. `GRAFT_DB_PATH` environment variable (when non-empty)
/// 3. `GraftStore::open_default()` (`~/.graft/graft.db`)
pub fn open_store_from_config(
    cli_db_path: Option<&Path>,
    env_db_path: Option<&str>,
) -> graft_core::Result<GraftStore> {
    if let Some(path) = cli_db_path {
        if path == Path::new(":memory:") {
            return GraftStore::open_in_memory();
        }
        return GraftStore::open(path);
    }

    if let Some(env_raw) = env_db_path.map(str::trim).filter(|s| !s.is_empty()) {
        if env_raw == ":memory:" {
            return GraftStore::open_in_memory();
        }
        return GraftStore::open(env_raw);
    }

    GraftStore::open_default()
}

/// Standalone MCP JSON-RPC 2.0 server backed by a `GraftStore`.
pub struct McpServer {
    store: GraftStore,
    default_workspace_path: Option<PathBuf>,
    initialized: bool,
}

impl McpServer {
    /// Construct a new `McpServer` using process CWD as the fallback workspace path.
    pub fn new(store: GraftStore) -> Self {
        Self {
            store,
            default_workspace_path: None,
            initialized: false,
        }
    }

    /// Construct a new `McpServer` with an explicit fallback workspace path (useful for tests).
    pub fn with_default_workspace(store: GraftStore, workspace_path: impl Into<PathBuf>) -> Self {
        Self {
            store,
            default_workspace_path: Some(workspace_path.into()),
            initialized: false,
        }
    }

    /// Access the underlying `GraftStore`.
    pub fn store(&self) -> &GraftStore {
        &self.store
    }

    /// Returns `true` after the client has sent `notifications/initialized`.
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Serve newline-delimited JSON-RPC 2.0 messages on process stdin/stdout until EOF.
    pub fn serve_stdio(&mut self) -> std::io::Result<()> {
        let stdin = std::io::stdin();
        let stdout = std::io::stdout();
        self.serve_io(stdin.lock(), stdout.lock())
    }

    /// Serve newline-delimited JSON-RPC 2.0 messages over arbitrary `BufRead` / `Write` streams.
    pub fn serve_io<R: BufRead, W: Write>(
        &mut self,
        mut reader: R,
        mut writer: W,
    ) -> std::io::Result<()> {
        loop {
            match read_bounded_line(&mut reader, MAX_LINE_BYTES)? {
                ReadLineResult::Eof => break,
                ReadLineResult::TooLong => {
                    let resp = JsonRpcResponse::err(
                        Value::Null,
                        ERR_INVALID_REQUEST,
                        format!("message exceeds maximum line size of {MAX_LINE_BYTES} bytes"),
                        None,
                    );
                    write_json_line(&mut writer, &serde_json::to_value(resp).unwrap_or(Value::Null))?;
                }
                ReadLineResult::Line(raw_bytes) => {
                    if raw_bytes.iter().all(u8::is_ascii_whitespace) {
                        continue;
                    }
                    match std::str::from_utf8(&raw_bytes) {
                        Ok(line) => {
                            if let Some(reply) = self.handle_line(line) {
                                write_json_line(&mut writer, &reply)?;
                            }
                        }
                        Err(err) => {
                            let resp = JsonRpcResponse::err(
                                Value::Null,
                                ERR_PARSE_ERROR,
                                format!("invalid UTF-8 in JSON-RPC message: {err}"),
                                None,
                            );
                            write_json_line(
                                &mut writer,
                                &serde_json::to_value(resp).unwrap_or(Value::Null),
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Parse and handle a single newline-delimited JSON-RPC line.
    /// Returns `None` for notifications and blank lines.
    pub fn handle_line(&mut self, line: &str) -> Option<Value> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }
        match serde_json::from_str::<Value>(trimmed) {
            Ok(val) => self.handle_value(val),
            Err(err) => {
                tracing::debug!(error = %err, "received malformed JSON-RPC payload");
                let resp = JsonRpcResponse::err(
                    Value::Null,
                    ERR_PARSE_ERROR,
                    format!("Parse error: {err}"),
                    None,
                );
                Some(serde_json::to_value(resp).unwrap_or(Value::Null))
            }
        }
    }

    /// Handle an already-parsed JSON value (single JSON-RPC message or JSON-RPC batch).
    pub fn handle_value(&mut self, value: Value) -> Option<Value> {
        match value {
            Value::Array(items) => {
                if items.is_empty() {
                    let resp = JsonRpcResponse::err(
                        Value::Null,
                        ERR_INVALID_REQUEST,
                        "Invalid Request: empty JSON-RPC batch",
                        None,
                    );
                    return Some(serde_json::to_value(resp).unwrap_or(Value::Null));
                }
                let mut responses = Vec::new();
                for item in items {
                    if let Some(resp) = self.handle_single_message(item) {
                        responses.push(serde_json::to_value(resp).unwrap_or(Value::Null));
                    }
                }
                if responses.is_empty() {
                    None
                } else {
                    Some(Value::Array(responses))
                }
            }
            other => self
                .handle_single_message(other)
                .map(|resp| serde_json::to_value(resp).unwrap_or(Value::Null)),
        }
    }

    fn handle_single_message(&mut self, value: Value) -> Option<JsonRpcResponse> {
        let Some(mut obj) = value.as_object().cloned() else {
            return Some(JsonRpcResponse::err(
                Value::Null,
                ERR_INVALID_REQUEST,
                "Invalid Request: expected JSON object",
                None,
            ));
        };

        // Determine whether this message is a request (has `id`) or a notification (no `id`).
        let id_opt = obj.remove("id");
        let reply_id = match id_opt {
            Some(id) => {
                if !is_valid_jsonrpc_id(&id) {
                    return Some(JsonRpcResponse::err(
                        Value::Null,
                        ERR_INVALID_REQUEST,
                        "Invalid Request: `id` must be a string, number, or null",
                        None,
                    ));
                }
                Some(id)
            }
            None => None,
        };

        // Validate `jsonrpc == "2.0"`.
        match obj.get("jsonrpc").and_then(Value::as_str) {
            Some(JSONRPC_VERSION) => {}
            _ => {
                return Some(JsonRpcResponse::err(
                    reply_id.unwrap_or(Value::Null),
                    ERR_INVALID_REQUEST,
                    "Invalid Request: `jsonrpc` must be \"2.0\"",
                    None,
                ));
            }
        }

        // Ignore client-to-server JSON-RPC response objects (`result` or `error` without `method`).
        let Some(method_val) = obj.remove("method") else {
            if obj.contains_key("result") || obj.contains_key("error") {
                return None;
            }
            return Some(JsonRpcResponse::err(
                reply_id.unwrap_or(Value::Null),
                ERR_INVALID_REQUEST,
                "Invalid Request: missing `method`",
                None,
            ));
        };

        let Some(method) = method_val.as_str() else {
            return Some(JsonRpcResponse::err(
                reply_id.unwrap_or(Value::Null),
                ERR_INVALID_REQUEST,
                "Invalid Request: `method` must be a string",
                None,
            ));
        };

        let params = obj.remove("params");

        // Handle notifications cleanly (no response unless an `id` was supplied).
        match method {
            "notifications/initialized" => {
                self.initialized = true;
                return reply_id.map(|id| JsonRpcResponse::ok(id, json!({})));
            }
            "notifications/cancelled" | "notifications/roots/list_changed" => {
                return reply_id.map(|id| JsonRpcResponse::ok(id, json!({})));
            }
            _ => {}
        }

        // Per JSON-RPC 2.0, notifications (no `id`) MUST NOT receive a response.
        let Some(id) = reply_id else {
            tracing::debug!(method = method, "ignoring unhandled notification");
            return None;
        };

        Some(self.dispatch_request(id, method, params))
    }

    fn dispatch_request(
        &mut self,
        id: Value,
        method: &str,
        params: Option<Value>,
    ) -> JsonRpcResponse {
        match method {
            "initialize" => self.handle_initialize(id, params),
            "ping" => match validate_optional_object_params(params) {
                Ok(_) => JsonRpcResponse::ok(id, json!({})),
                Err(msg) => JsonRpcResponse::err(id, ERR_INVALID_PARAMS, msg, None),
            },
            "tools/list" => match validate_optional_object_params(params) {
                Ok(_) => JsonRpcResponse::ok(id, json!({ "tools": tool_definitions() })),
                Err(msg) => JsonRpcResponse::err(id, ERR_INVALID_PARAMS, msg, None),
            },
            "tools/call" => self.handle_tools_call(id, params),
            "resources/list" => match validate_optional_object_params(params) {
                Ok(_) => JsonRpcResponse::ok(id, json!({ "resources": [] })),
                Err(msg) => JsonRpcResponse::err(id, ERR_INVALID_PARAMS, msg, None),
            },
            "resources/templates/list" => match validate_optional_object_params(params) {
                Ok(_) => JsonRpcResponse::ok(id, json!({ "resourceTemplates": [] })),
                Err(msg) => JsonRpcResponse::err(id, ERR_INVALID_PARAMS, msg, None),
            },
            "prompts/list" => match validate_optional_object_params(params) {
                Ok(_) => JsonRpcResponse::ok(id, json!({ "prompts": [] })),
                Err(msg) => JsonRpcResponse::err(id, ERR_INVALID_PARAMS, msg, None),
            },
            other => JsonRpcResponse::err(
                id,
                ERR_METHOD_NOT_FOUND,
                format!("Method not found: `{other}`"),
                None,
            ),
        }
    }

    fn handle_initialize(&mut self, id: Value, params: Option<Value>) -> JsonRpcResponse {
        let requested_version = match validate_optional_object_params(params) {
            Ok(Some(obj)) => match obj.get("protocolVersion") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s.clone()),
                Some(_) => {
                    return JsonRpcResponse::err(
                        id,
                        ERR_INVALID_PARAMS,
                        "Invalid params: `protocolVersion` must be a string",
                        None,
                    );
                }
            },
            Ok(None) => None,
            Err(msg) => return JsonRpcResponse::err(id, ERR_INVALID_PARAMS, msg, None),
        };

        let protocol_version = negotiate_protocol_version(requested_version.as_deref());
        tracing::info!(
            server = SERVER_NAME,
            version = VERSION,
            protocol_version = protocol_version,
            "MCP client initialized"
        );

        JsonRpcResponse::ok(
            id,
            json!({
                "protocolVersion": protocol_version,
                "capabilities": {
                    "tools": {
                        "listChanged": false
                    }
                },
                "serverInfo": {
                    "name": SERVER_NAME,
                    "version": VERSION
                },
                "instructions": SERVER_INSTRUCTIONS
            }),
        )
    }

    fn handle_tools_call(&mut self, id: Value, params: Option<Value>) -> JsonRpcResponse {
        let Some(Value::Object(mut obj)) = params else {
            return JsonRpcResponse::err(
                id,
                ERR_INVALID_PARAMS,
                "Invalid params: `tools/call` requires a JSON object with `name`",
                None,
            );
        };

        let Some(name) = obj.remove("name").and_then(|v| match v {
            Value::String(s) if !s.is_empty() => Some(s),
            _ => None,
        }) else {
            return JsonRpcResponse::err(
                id,
                ERR_INVALID_PARAMS,
                "Invalid params: `tools/call` requires a non-empty string `name`",
                None,
            );
        };

        let arguments = match obj.remove("arguments") {
            None | Some(Value::Null) => Value::Object(serde_json::Map::new()),
            Some(v @ Value::Object(_)) => v,
            Some(_) => {
                return JsonRpcResponse::err(
                    id,
                    ERR_INVALID_PARAMS,
                    "Invalid params: `arguments` must be a JSON object",
                    None,
                );
            }
        };

        match dispatch_tool(
            &self.store,
            self.default_workspace_path.as_deref(),
            name.as_str(),
            arguments,
        ) {
            Ok(call_result) => {
                JsonRpcResponse::ok(id, serde_json::to_value(call_result).unwrap_or(Value::Null))
            }
            Err(ToolDispatchError::InvalidParams(msg)) => {
                JsonRpcResponse::err(id, ERR_INVALID_PARAMS, msg, None)
            }
        }
    }
}

fn validate_optional_object_params(
    params: Option<Value>,
) -> Result<Option<serde_json::Map<String, Value>>, String> {
    match params {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(map)) => Ok(Some(map)),
        Some(_) => Err("Invalid params: expected JSON object".to_string()),
    }
}
