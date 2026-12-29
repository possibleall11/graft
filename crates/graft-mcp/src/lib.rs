//! `graft-mcp` — Minimal stdio JSON-RPC MCP server exposing the six core Graft
//! tools: `hydrate`, `propose`, `verdict`, `check_redlines`, `complete`, and `status`.

/// MCP server identifier advertised during initialization.
pub const SERVER_NAME: &str = "graft-mcp";

/// Crate semantic version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
