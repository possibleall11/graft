# Graft

> Lightweight Tauri 2 reasoning graph, isolated-profile sawtooth anti-compaction proxy, unified MCP server, and macOS Dynamic Micro-Pill for AI coding agents.

Graft keeps long-horizon engineering sessions with AI coding agents (**Antigravity**, **Codex**, and **Claude Code**) crisp and coherent without taking over your IDE, terminal, or Git worktrees.

## Why Graft

Long agent sessions degrade as context fills up and opaque compaction silently discards hard-won constraints, rejected dead ends, and subtle architectural premises. Graft separates **durable reasoning state** from **ephemeral chat transcripts**:

- **Structured Reasoning Graph (`graft-core`)**: Maintains a two-level `Workspace → Topic` graph plus a workspace-wide `RedLine` pool stored centrally in `~/.graft/graft.db` (SQLite + FTS5) — zero pollution in your repository's `git status`. Supports surgical **partial rejection**: rejecting a premise or proposal marks only that node `rejected` (with rationale), cascades `stale` status along `based_on` edges, preserves sibling branches, and optionally promotes the rule to a project-wide `RedLine`. Compiles deterministic, token-budgeted handoff briefs in `<50ms`.
- **Isolated-Profile Sawtooth Proxy (`graft-proxy`)**: Local `127.0.0.1:7788` anti-compaction proxy for Codex (OpenAI Responses / Chat Completions) and Claude Code (Anthropic Messages). Opt-in via an isolated `[profiles.graft]` profile — never mutates existing custom provider configs. Automatically folds context on a sawtooth schedule (default `45k → ~15k` tokens) while keeping the last 4–6 turns verbatim, preserving `tool_call` / `tool_output` pairing, anchoring generation prefixes for Prompt Cache stability, and immediately refreshing the prefix when a node is rejected.
- **Unified MCP + Passive Transcript Watcher (`graft-mcp`, `graft-watcher`)**: Dual-track ingestion combining a minimal 6-tool stdio MCP server (`hydrate`, `propose`, `verdict`, `check_redlines`, `complete`, `status`) with background JSONL transcript watchers across Antigravity, Codex, and Claude Code for exact `input_tokens` tracking and debounced async graph extraction protected by a **Human Authority Lock** (auto-extracted nodes never overwrite human verdicts).
- **macOS Dynamic Micro-Pill & Dual-View Companion (`src-tauri`, `src/`)**: Native lightweight Tauri 2 companion (~10 MB binary, ~50 MB RAM) with macOS translucent vibrancy. Features a compact `76×30px` floating Dynamic Micro-Pill (expanding to a `256px` action deck on hover/click for `<50ms` lossless Antigravity handoff) paired with a `440px ↔ 760px` sidebar switching seamlessly between a dense Linear-style Reasoning Tree and an engineering-blueprint DAG view.

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete system design, data model, sawtooth proxy mechanics, and module layout.

```text
graft/
├── crates/
│   ├── graft-core/     # SQLite + FTS5 store, graph CRUD, cascade rejection, <50ms brief compiler
│   ├── graft-proxy/    # Local sawtooth anti-compaction proxy (OpenAI & Anthropic SSE passthrough)
│   ├── graft-watcher/  # Multi-agent JSONL token parser, file watcher & debounced extractor
│   └── graft-mcp/      # Minimal stdio MCP server (6 tools)
├── src-tauri/          # Tauri 2 host: vibrancy, tray, dual-window orchestration, handoff bridge
├── src/                # React + TypeScript + Tailwind UI (Sidebar + Dynamic Micro-Pill)
└── docs/               # Public architecture documentation
```

## Development

### Prerequisites

- Rust toolchain (`rustc` / `cargo`, edition 2021)
- Node.js 20+ and `pnpm`
- macOS (for native vibrancy & Dynamic Micro-Pill desktop experience)

### Quick Start

```bash
# Install frontend dependencies
pnpm install

# Verify Rust workspace
cargo check --workspace

# Build frontend (main sidebar + floating pill bundles)
pnpm run build

# Run Tauri development shell
pnpm tauri dev
```

## License

[MIT](LICENSE)
