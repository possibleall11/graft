//! `graft-core` — SQLite + FTS5 reasoning graph store, partial-rejection
//! cascade engine, `<50ms` deterministic brief compiler, and safe config bridge.

/// Default directory name under the user's home directory (`~/.graft`).
pub const GRAFT_HOME_DIR: &str = ".graft";

/// Default SQLite database filename inside `~/.graft`.
pub const DEFAULT_DB_FILENAME: &str = "graft.db";

/// Crate semantic version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
