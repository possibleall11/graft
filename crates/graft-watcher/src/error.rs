//! Unified error types for `graft-watcher`.

use thiserror::Error;

/// Error type returned by `graft-watcher` parsing, watching, and distillation APIs.
#[derive(Debug, Error)]
pub enum WatcherError {
    /// Underlying `graft-core` storage or graph error.
    #[error("graft-core error: {0}")]
    Core(#[from] graft_core::GraftError),

    /// Filesystem or stream I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// Filesystem watcher (`notify`) error.
    #[error("file watcher error: {0}")]
    Notify(#[from] notify::Error),

    /// Upstream HTTP client error during async graph distillation.
    #[error("http error: {0}")]
    Http(#[from] reqwest::Error),

    /// Configuration or runtime state error.
    #[error("watcher config error: {0}")]
    Config(String),

    /// Distiller prompt/response or provider error.
    #[error("distiller error: {0}")]
    Distill(String),

    /// Internal lock or worker synchronization error.
    #[error("internal synchronization error: {0}")]
    Sync(String),
}

/// Convenience result alias for `graft-watcher`.
pub type Result<T> = std::result::Result<T, WatcherError>;
