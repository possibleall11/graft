# Graft Architecture

Graft is a lightweight local companion built with **Tauri 2** (Rust backend + React/TypeScript/Tailwind frontend) that externalizes reasoning state for AI coding agents (**Antigravity**, **Codex**, and **Claude Code**) without hijacking the user's editor, shell, or Git workflow.

---

## 1. System Overview

```text
                     ┌──────────────────────────────────────────────┐
                     │        Tauri 2 Desktop Host (src-tauri)      │
                     │  • Dual windows: Sidebar (440↔760px) & Pill  │
                     │  • macOS NSGlassEffectView / vibrancy & tray │
                     │  • Semi-auto lossless Antigravity handoff    │
                     └───────────────┬──────────────┬───────────────┘
                                     │ IPC          │
             ┌───────────────────────▼──┐        ┌──▼───────────────────────┐
             │   graft-watcher (Rust)   │        │    graft-proxy (Rust)    │
             │  • Antigravity / Codex / │        │  • 127.0.0.1:7788        │
             │    Claude JSONL parsers  │        │  • OpenAI & Anthropic    │
             │  • Exact input_tokens    │        │  • Sawtooth fold 45k→15k │
             │  • Async extractor +     │        │  • Epoch-anchored prefix │
             │    Human Authority Lock  │        │    for Prompt Cache      │
             └───────────────┬──────────┘        └──────────┬───────────────┘
                             │                              │
                             ▼                              ▼
             ┌──────────────────────────────────────────────────────────────┐
             │                      graft-core (Rust)                       │
             │  • ~/.graft/graft.db (SQLite + FTS5)                         │
             │  • Workspace → Topic graph + Project-level RedLine pool      │
             │  • Partial rejection + based_on stale cascade                │
             │  • Deterministic <50ms Brief compiler + opt-in .graft export │
             └──────────────────────────────▲───────────────────────────────┘
                                            │
                             ┌──────────────┴──────────────┐
                             │       graft-mcp (Rust)      │
                             │  • Standalone stdio MCP     │
                             │  • 6 focused tools          │
                             └─────────────────────────────┘
```

---

## 2. Core Design Decisions

### 2.1 Storage & Zero Repository Pollution (`graft-core`)
- All runtime state is stored centrally under `~/.graft/graft.db` (SQLite with `bundled` engine and FTS5 full-text search), indexed by canonical workspace directory path.
- Target repositories remain completely clean (`git status` untouched). Users may explicitly trigger one-click export to `<workspace>/.graft/BRIEF.md` or `<workspace>/.graft/graph.json` when sharing context.

### 2.2 Two-Level Hierarchy & Reasoning Graph Model
- **Hierarchy**: `Workspace (project directory) → Topic (reasoning graph)`, paired with a workspace-scoped global **RedLine Pool**.
- Multiple tools (Antigravity, Codex, Claude Code) operating in the same workspace automatically resolve to that workspace's active Topic. The Dynamic Micro-Pill supports instant Topic switching, creation, and archiving.
- **Five Node Types**:
  1. `Goal` — Objective or acceptance target.
  2. `Premise` — Verified fact, assumption, or constraint underpinning proposals.
  3. `Proposal` — Candidate design or action (supports hierarchical decomposition via `part_of` edges).
  4. `RedLine` — Hard constraint / invariant (Topic-scoped or promoted to Workspace-global).
  5. `Gap` — Unresolved question, risk, or missing verification.
- **Surgical Partial Rejection**:
  - Rejecting a `Premise` or sub-`Proposal` marks only that node `rejected` with an explicit rationale.
  - Downstream nodes linked via `based_on` edges automatically cascade to `stale` status.
  - Sibling branches remain untouched.
  - A rejection tray allows promoting the rationale directly into the workspace `RedLine` pool in one step.

### 2.3 Deterministic `<50ms` Brief Compiler
- Rather than calling an LLM synchronously during window handoff or proxy folding, `graft-core` compiles an active Topic's confirmed `Goal`, `RedLine`, active `Premise`, accepted/pending `Proposal`, `rejected` (with reason), `stale`, and `Gap` nodes deterministically in `<50ms`.
- Output is structured Markdown sized to fit a tight token budget (`~1–2k` tokens) with clear distinction between human-locked verdicts and auto-extracted items.

### 2.4 Dual-Track Ingestion & Human Authority Lock (`graft-mcp` + `graft-watcher`)
- **Active Track (`graft-mcp`)**: Standalone stdio MCP server exposing 6 minimal tools:
  - `hydrate` — Fetch the compiled Topic brief and active workspace red lines.
  - `propose` — Record a structured proposal, premise, or gap into the active Topic.
  - `verdict` — Query or record verification outcomes without overriding human locks.
  - `check_redlines` — Validate a planned action against active workspace and topic red lines.
  - `complete` — Mark a milestone or archive a completed Topic.
  - `status` — Inspect current workspace/topic state and token health.
- **Passive Track (`graft-watcher`)**:
  - Uses `notify` to incrementally tail local agent JSONL logs (Antigravity `transcript.jsonl`, Codex `rollout-*.jsonl`, Claude Code session JSONL) to extract exact `input_tokens` usage and turn boundaries.
  - Runs debounced asynchronous extraction to populate `auto`-badged nodes in the background so handoff and folding require zero wait time.
  - **Human Authority Lock**: Any node created, edited, accepted, or rejected by the user is locked; background extractors and MCP writes can never overwrite human verdicts.

### 2.5 Isolated-Profile Sawtooth Anti-Compaction Proxy (`graft-proxy`)
- Runs locally on `127.0.0.1:7788` supporting OpenAI Responses / Chat Completions and Anthropic Messages with raw SSE passthrough.
- **Zero-risk opt-in**: Never edits a user's existing default or custom provider config. Configuration bridging backs up target files (`.bak`) and adds an isolated `[profiles.graft]` profile (with diff preview before writing).
- **Sawtooth Folding**:
  - When estimated or observed context crosses the configurable trigger threshold (default `45k` tokens), the proxy folds older turns into a deterministic Epoch Brief compiled from `graft-core`, bringing effective context back to `~15k` tokens.
  - Preserves the most recent 4–6 turns verbatim while strictly keeping `tool_call` and `tool_output` pairs intact so tool schemas never break.
  - **Prompt Cache Preservation**: Freezes the injected prefix per Epoch so consecutive turns remain byte-identical for upstream KV/Prompt Caching. A human node rejection immediately advances the Epoch and refreshes the prefix on the next turn.
  - Exposes configurable thresholds and a manual fold trigger from the UI.

### 2.6 Lossless Antigravity Handoff (`src-tauri`)
- Triggered from the Dynamic Micro-Pill or Sidebar:
  1. Compiles the Topic brief deterministically in `<50ms` and copies it to the system clipboard.
  2. Activates the Antigravity desktop application.
  3. Sends `⌘N` (new conversation) and `⌘V` (paste brief into the input box, pausing before submit by default; auto-send is an optional setting).
  4. **Graceful Degradation**: If macOS Accessibility permission is not granted, degrades cleanly to clipboard copy + window focus notification without failing.

### 2.7 Visual System & Dual-Window UX (`src/`)
- **Material & Typography**: Native macOS translucent glass (`window-vibrancy` / `NSGlassEffectView`) automatically adapting to light and dark appearances, paired with crisp `1px` hairline borders and tabular monospace figures. No emoji, neon glows, or decorative gradients.
- **Motion Stack**: `motion/react` (interruptible physics springs via `layout`/`layoutId`), `@number-flow/react` (mechanical odometer token transitions such as `128.4k → 1.4k`), and `@xyflow/react` + `elkjs` (orthogonal engineering-blueprint DAG).
- **Dynamic Micro-Pill (`pill.html` / `src/pill.tsx`)**:
  - Resting state: `76×30px` floating capsule displaying a `1.25px` geometric branch icon and monospace token count (only a `5px` left indicator shifts to warm amber above threshold).
  - Expanded state: Spring-expands to a `256px` Raycast-style action deck for Topic switching, manual fold, and one-click lossless handoff.
  - Handoff choreography: Capsule contraction → SVG `pathLength` branch merge → `NumberFlow` token roll-down → subtle press rebound launching Antigravity → `blur-fade` confirmation → return to resting state.
- **Main Companion Sidebar (`index.html` / `src/App.tsx`)**:
  - Default `440px` narrow sidebar hosting a dense structured Reasoning Tree with hover actions and a slide-up rejection tray.
  - One-click expansion to `760px` switches into the causal DAG view, isolating and highlighting upstream/downstream impact chains when a rejected node is selected.

---

## 3. Workspace Layout

| Crate / Directory | Role |
| :--- | :--- |
| `crates/graft-core` | SQLite/FTS5 storage, graph schema, partial-rejection cascade, `<50ms` brief compiler, safe config bridge |
| `crates/graft-proxy` | Local HTTP/SSE sawtooth proxy (`axum` + `reqwest`), Epoch caching, tool-pair-safe trimming |
| `crates/graft-watcher` | Cross-agent JSONL token parsers, `notify` watcher, debounced background extractor |
| `crates/graft-mcp` | Lightweight stdio JSON-RPC MCP server binary (`graft-mcp`) |
| `src-tauri` | Tauri 2 desktop host, native vibrancy, tray, dual-window sizing, macOS handoff bridge |
| `src` | React 19 + TypeScript + Tailwind frontend with Vite multi-entry (`index.html` & `pill.html`) |
