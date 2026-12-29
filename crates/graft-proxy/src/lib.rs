//! `graft-proxy` — Local `127.0.0.1:7788` sawtooth context-rewriting proxy for
//! OpenAI Responses/Chat Completions and Anthropic Messages with SSE passthrough
//! and epoch-anchored prefixes for Prompt Cache stability.

/// Default local listen address for the isolated-profile proxy.
pub const DEFAULT_BIND_ADDR: &str = "127.0.0.1:7788";

/// Default token threshold that triggers a sawtooth fold.
pub const DEFAULT_FOLD_TRIGGER_TOKENS: u64 = 45_000;

/// Default target token footprint after folding.
pub const DEFAULT_FOLD_TARGET_TOKENS: u64 = 15_000;

/// Crate semantic version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
