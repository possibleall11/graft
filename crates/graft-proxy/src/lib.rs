//! `graft-proxy` — Local `127.0.0.1:7788` isolated-profile sawtooth context-rewriting
//! proxy for OpenAI Responses, OpenAI Chat Completions, and Anthropic Messages APIs.
//!
//! Key guarantees:
//! - Loopback-only binding (`127.0.0.1` / `::1`) with clean graceful shutdown.
//! - Pure SSE streaming passthrough (`Body::from_stream`) without buffering or mutating chunks.
//! - Zero secret leakage (auth headers are forwarded upstream but never logged).
//! - Tool-pair-safe, role-alternation-safe, epoch-pinned sawtooth folding that preserves
//!   upstream KV Prompt Cache prefixes across consecutive turns and refreshes immediately
//!   when a human rejects or updates a reasoning node in `graft-core`.

pub mod sawtooth;
pub mod server;
pub mod telemetry;

use std::net::SocketAddr;

use thiserror::Error;

/// Default local listen address for the isolated-profile proxy.
pub const DEFAULT_BIND_ADDR: &str = "127.0.0.1:7788";

/// Default token threshold that triggers a sawtooth fold.
pub const DEFAULT_FOLD_TRIGGER_TOKENS: u64 = 45_000;

/// Default target token footprint after folding.
pub const DEFAULT_FOLD_TARGET_TOKENS: u64 = 15_000;

/// Crate semantic version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Unified error type for `graft-proxy`.
#[derive(Debug, Error)]
pub enum ProxyError {
    /// Refused to bind the local proxy on a non-loopback network interface.
    #[error("graft-proxy only permits loopback bind addresses, refusing `{0}`")]
    NonLoopbackBind(SocketAddr),

    /// Caller supplied an unparseable socket address.
    #[error("invalid bind address `{0}`")]
    InvalidBindAddr(String),

    /// Configured upstream base URL is invalid or would self-loop back to the proxy.
    #[error("invalid upstream URL: {0}")]
    InvalidUpstreamUrl(String),

    /// Underlying `graft-core` storage or brief-compilation error.
    #[error("graft-core error: {0}")]
    Core(#[from] graft_core::GraftError),

    /// Outbound HTTP client / upstream transport error.
    #[error("upstream HTTP error: {0}")]
    HttpClient(#[from] reqwest::Error),

    /// Local socket or I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization/deserialization error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Background server task join error.
    #[error("proxy server task failed: {0}")]
    TaskJoin(String),
}

/// Convenience result alias for `graft-proxy`.
pub type Result<T> = std::result::Result<T, ProxyError>;

pub use sawtooth::{
    estimate_json_tokens, ActiveTopicRef, ApiFormat, BriefProvider, BriefSnapshot, EpochState,
    GraftStoreBriefProvider, NoopBriefProvider, RewriteContext, RewriteOutcome, SawtoothRewriter,
};
pub use server::{
    build_upstream_url, is_self_loop_url, sanitize_headers_for_log, ProxyHandle, ProxyServer,
    ProxyServerConfig, MAX_REQUEST_BODY_BYTES,
};
pub use telemetry::{
    ProxyEvent, ProxyTelemetry, ProxyTelemetryState, SawtoothConfig, TelemetryPoint,
    DEFAULT_ANTHROPIC_UPSTREAM_BASE_URL, DEFAULT_BRIEF_TOKEN_BUDGET, DEFAULT_KEEP_RECENT_TURNS,
    DEFAULT_OPENAI_UPSTREAM_BASE_URL, MAX_KEEP_RECENT_TURNS, MAX_TELEMETRY_POINTS,
    MIN_KEEP_RECENT_TURNS,
};
