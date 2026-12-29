//! Standard MCP JSON-RPC 2.0 wire types, error codes, protocol version negotiation,
//! and bounded newline-delimited stdio framing.

use std::io::{BufRead, Write};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Standard JSON-RPC 2.0 version string.
pub const JSONRPC_VERSION: &str = "2.0";

/// JSON-RPC 2.0 error codes.
pub const ERR_PARSE_ERROR: i64 = -32700;
pub const ERR_INVALID_REQUEST: i64 = -32600;
pub const ERR_METHOD_NOT_FOUND: i64 = -32601;
pub const ERR_INVALID_PARAMS: i64 = -32602;
pub const ERR_INTERNAL_ERROR: i64 = -32603;

/// Supported MCP protocol versions, newest first.
pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &[
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
];

/// Default MCP protocol version used when a client requests an unrecognized version or omits it.
pub const DEFAULT_PROTOCOL_VERSION: &str = "2025-03-26";

/// Maximum accepted JSON-RPC line length (16 MiB) to guard against unbounded memory growth.
pub const MAX_LINE_BYTES: usize = 16 * 1024 * 1024;

/// JSON-RPC 2.0 response envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

/// JSON-RPC 2.0 error object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcError {
    pub code: i64,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

impl JsonRpcResponse {
    /// Construct a successful JSON-RPC 2.0 response.
    pub fn ok(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_string(),
            id,
            result: Some(result),
            error: None,
        }
    }

    /// Construct an error JSON-RPC 2.0 response.
    pub fn err(id: Value, code: i64, message: impl Into<String>, data: Option<Value>) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_string(),
            id,
            result: None,
            error: Some(JsonRpcError {
                code,
                message: message.into(),
                data,
            }),
        }
    }
}

/// MCP tool definition returned in `tools/list`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

/// MCP content item returned inside `tools/call` results.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum ToolContent {
    Text { text: String },
}

impl ToolContent {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }
}

/// MCP `tools/call` result payload (`CallToolResult`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CallToolResult {
    pub content: Vec<ToolContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub structured_content: Option<Value>,
    pub is_error: bool,
}

impl CallToolResult {
    /// Construct a successful tool call result carrying concise text, compact JSON text,
    /// and MCP `structuredContent`.
    pub fn success(summary_text: String, payload: Value) -> Self {
        let json_text = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string());
        Self {
            content: vec![ToolContent::text(summary_text), ToolContent::text(json_text)],
            structured_content: Some(payload),
            is_error: false,
        }
    }

    /// Construct a successful tool call result with custom content blocks and `structuredContent`.
    pub fn success_with_content(content: Vec<ToolContent>, structured_content: Value) -> Self {
        Self {
            content,
            structured_content: Some(structured_content),
            is_error: false,
        }
    }

    /// Construct a domain/runtime tool error (`isError: true`) without crashing the server.
    pub fn tool_error(code: &str, message: impl Into<String>, details: Option<Value>) -> Self {
        let msg = message.into();
        let mut error_obj = json!({
            "code": code,
            "message": msg,
        });
        if let (Some(extra), Some(map)) = (details, error_obj.as_object_mut()) {
            map.insert("details".to_string(), extra);
        }
        let structured = json!({ "error": error_obj });
        Self {
            content: vec![ToolContent::text(format!("Error ({code}): {msg}"))],
            structured_content: Some(structured),
            is_error: true,
        }
    }
}

/// Outcome of reading a single bounded newline-delimited frame from a stream.
pub enum ReadLineResult {
    /// Clean EOF with no pending bytes.
    Eof,
    /// A single line (without trailing `\r`/`\n`).
    Line(Vec<u8>),
    /// Line exceeded `max_bytes`; remaining bytes up to the next `\n` (or EOF) were drained.
    TooLong,
}

/// Read one `\n`-delimited frame from `reader`, capping buffered content bytes at `max_bytes`
/// (excluding a single `\r` immediately preceding `\n`), retrying on `ErrorKind::Interrupted`,
/// and safely draining any oversized line so subsequent lines remain aligned.
pub fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> std::io::Result<ReadLineResult> {
    let mut buf = Vec::new();
    let mut overflowed = false;
    let mut pending_cr = false;

    loop {
        let available = loop {
            match reader.fill_buf() {
                Ok(slice) => break slice,
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err),
            }
        };

        if available.is_empty() {
            if overflowed || pending_cr {
                return Ok(ReadLineResult::TooLong);
            }
            if buf.is_empty() {
                return Ok(ReadLineResult::Eof);
            }
            return Ok(ReadLineResult::Line(buf));
        }

        if pending_cr {
            if available[0] == b'\n' {
                reader.consume(1);
                return Ok(ReadLineResult::Line(buf));
            }
            // The trailing `\r` was not followed by `\n`, so it counts as content (> max_bytes).
            overflowed = true;
            pending_cr = false;
            buf.clear();
        }

        if let Some(newline_idx) = available.iter().position(|&b| b == b'\n') {
            if overflowed {
                reader.consume(newline_idx + 1);
                return Ok(ReadLineResult::TooLong);
            }

            let mut chunk = &available[..newline_idx];
            if chunk.last() == Some(&b'\r') {
                chunk = &chunk[..chunk.len() - 1];
            } else if chunk.is_empty() && buf.last() == Some(&b'\r') {
                buf.pop();
            }

            let too_long = buf.len().saturating_add(chunk.len()) > max_bytes;
            if !too_long {
                buf.extend_from_slice(chunk);
            }
            reader.consume(newline_idx + 1);
            if too_long {
                return Ok(ReadLineResult::TooLong);
            }
            return Ok(ReadLineResult::Line(buf));
        }

        let len = available.len();
        if !overflowed {
            let total = buf.len().saturating_add(len);
            if total <= max_bytes {
                buf.extend_from_slice(available);
            } else if total == max_bytes.saturating_add(1) && available.last() == Some(&b'\r') {
                buf.extend_from_slice(&available[..len - 1]);
                pending_cr = true;
            } else {
                overflowed = true;
                buf.clear();
            }
        }
        reader.consume(len);
    }
}

/// Write a single-line JSON value terminated by `\n` and flush immediately.
pub fn write_json_line<W: Write>(writer: &mut W, value: &Value) -> std::io::Result<()> {
    serde_json::to_writer(&mut *writer, value)
        .map_err(|err| std::io::Error::other(format!("failed to serialize JSON-RPC message: {err}")))?;
    writer.write_all(b"\n")?;
    writer.flush()
}

/// Negotiate the MCP protocol version from `initialize` params.
pub fn negotiate_protocol_version(requested: Option<&str>) -> &'static str {
    if let Some(req) = requested {
        let trimmed = req.trim();
        for &supported in SUPPORTED_PROTOCOL_VERSIONS {
            if supported == trimmed {
                return supported;
            }
        }
    }
    DEFAULT_PROTOCOL_VERSION
}

/// Validate a JSON-RPC 2.0 `id` field value (`string | number | null`).
pub fn is_valid_jsonrpc_id(id: &Value) -> bool {
    matches!(id, Value::String(_) | Value::Number(_) | Value::Null)
}
