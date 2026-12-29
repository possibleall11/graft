//! Error types for `graft-core`.

use thiserror::Error;

/// Unified error type returned by all `graft-core` operations.
#[derive(Debug, Error)]
pub enum GraftError {
    /// Underlying SQLite database error.
    #[error("database error: {0}")]
    Db(#[from] rusqlite::Error),

    /// Filesystem I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// TOML document parsing error.
    #[error("toml parse error: {0}")]
    TomlEdit(#[from] toml_edit::TomlError),

    /// Referenced entity could not be located.
    #[error("not found: {entity} `{id}`")]
    NotFound {
        entity: &'static str,
        id: String,
    },

    /// Adding a `BasedOn` or `PartOf` edge would introduce a cycle.
    #[error("cycle detected when adding `{kind}` edge from `{from_id}` to `{to_id}`")]
    CycleDetected {
        kind: String,
        from_id: String,
        to_id: String,
    },

    /// A non-human actor attempted to overwrite a human-locked node.
    #[error("human authority lock prevents modifying node `{node_id}`")]
    HumanLocked {
        node_id: String,
    },

    /// Caller supplied invalid input parameters.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Configuration bridge validation or format error.
    #[error("config bridge error: {0}")]
    Config(String),
}

/// Convenience result alias for `graft-core`.
pub type Result<T> = std::result::Result<T, GraftError>;
