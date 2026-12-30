//! `graft-core` — SQLite + FTS5 reasoning graph store, partial-rejection
//! cascade engine, `<50ms` deterministic brief compiler, and safe config bridge.

pub mod compiler;
pub mod config_bridge;
pub mod db;
pub mod error;
pub mod graph;
pub mod models;

/// Default directory name under the user's home directory (`~/.graft`).
pub const GRAFT_HOME_DIR: &str = ".graft";

/// Default SQLite database filename inside `~/.graft`.
pub const DEFAULT_DB_FILENAME: &str = "graft.db";

/// Default token budget used when compiling briefs for handoff or export.
pub const DEFAULT_BRIEF_TOKEN_BUDGET: usize = 1_800;

/// Crate semantic version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub use compiler::{estimate_tokens, parse_brief_routing_ref, BriefRoutingRef};
pub use config_bridge::{
    CodexProfileOptions, CodexUpstreamInfo, ConfigSnippetPreview, ConfigTarget, ConfigWriteResult,
};
pub use db::{canonicalize_workspace_path, default_db_path, GraftStore};
pub use error::{GraftError, Result};
pub use models::{
    compute_translation_source_hash, normalize_lang_code, AcceptOutcome, AutoNodeInput,
    AutoUpsertResult, BriefSectionStats, CausalChain, ClearAutoNodesOutcome, CompiledBrief,
    CreateNodeInput, Edge, EdgeKind, ExportResult, Node, NodeKind, NodeStatus, NodeTranslation,
    RedlineMatch, RejectionOutcome, Session, ToolKind, Topic, TopicGraph, TopicStatus,
    UpdateNodeInput, UpsertNodeTranslationInput, UpsertSessionInput, VerdictBy, Workspace,
};
