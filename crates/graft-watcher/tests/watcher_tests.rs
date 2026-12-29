use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::routing::post;
use axum::{Json, Router};
use graft_core::{
    AutoNodeInput, CreateNodeInput, EdgeKind, GraftStore, NodeKind, NodeStatus, ToolKind,
    UpdateNodeInput, UpsertSessionInput, VerdictBy,
};
use graft_watcher::{
    apply_distill_delta, build_gemini_url, build_ollama_url, build_openai_url, build_system_prompt,
    build_user_prompt_with_language, compute_session_status, detect_cli_binary,
    detect_local_cli_distillers, detect_system_language, distill_session_backfill,
    is_text_already_in_language, is_transcript_file, load_session_meta, parse_distill_delta_json,
    parse_transcript_incremental, parse_transcript_incremental_with_limit, resolve_display_language,
    strip_user_request_tags, translate_topic_nodes, AgentSource, DebouncedDistiller,
    DistillAcceptanceOp, DistillApplyStats, DistillBatch, DistillDelta, DistillEdgeOp,
    DistillNodeOp, DistillRejectionOp, Distiller, DistillerConfig, DistillerProvider,
    IncrementalCursor, SessionHealthStatus, SessionWatcher, TurnRecord, TurnRole, WatchRoot,
    WatcherConfig, WatcherEvent, DEFAULT_CLI_DISTILL_TIMEOUT_MS, INTERNAL_DISTILL_SENTINEL,
    MAX_CLI_DISTILL_TIMEOUT_MS, MAX_HTTP_RESPONSE_BYTES,
};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::broadcast;
use uuid::Uuid;

/// RAII temporary directory cleaned up automatically on drop.
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let path = std::env::temp_dir().join(format!("graft-watcher-{prefix}-{}", Uuid::new_v4()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn append_bytes(path: &Path, data: &[u8]) {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("open for append");
    file.write_all(data).expect("write bytes");
    file.flush().expect("flush");
}

// =============================================================================
// 1. Real-Format JSONL Parser Tests (Antigravity, Codex, Claude Code)
// =============================================================================

#[test]
fn antigravity_real_format_parsing_tokens_tags_and_workspace_heuristic() {
    let tmp = TempDir::new("ag-parser");

    // Create a fake repo with `.git` so workspace path heuristic resolves to repo root.
    let repo_root = tmp.path().join("demo-repo");
    fs::create_dir_all(repo_root.join(".git")).expect("create .git");
    fs::create_dir_all(repo_root.join("crates/core/src")).expect("create subdirs");
    let cargo_file = repo_root.join("crates/core/src/lib.rs");
    fs::write(&cargo_file, "// demo\n").expect("write dummy file");

    let conv_id = "61d3cee5-41b8-4022-af48-15e8568b418f";
    let logs_dir = tmp
        .path()
        .join("brain")
        .join(conv_id)
        .join(".system_generated")
        .join("logs");
    fs::create_dir_all(&logs_dir).expect("create logs dir");

    let transcript = logs_dir.join("transcript.jsonl");
    let full_transcript = logs_dir.join("transcript_full.jsonl");
    assert!(is_transcript_file(AgentSource::Antigravity, &transcript));
    assert!(!is_transcript_file(
        AgentSource::Antigravity,
        &full_transcript
    ));

    let escaped_tool_path = format!("\"{}\"", cargo_file.display());
    let lines = [
        json!({
            "step_index": 0,
            "source": "SYSTEM",
            "type": "SYSTEM_MESSAGE",
            "status": "DONE",
            "created_at": "2026-12-29T10:00:00Z",
            "content": "System instructions"
        }),
        json!({
            "step_index": 1,
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "status": "DONE",
            "created_at": "2026-12-29T10:00:05Z",
            "content": "<USER_REQUEST>\nImplement WAL persistence and never break human locks.\n</USER_REQUEST>"
        }),
        json!({
            "step_index": 2,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "created_at": "2026-12-29T10:00:10Z",
            "model": "gemini-4-neon-xhigh",
            "input_tokens": 14214,
            "cache_read_tokens": 0,
            "output_tokens": 612,
            "thinking": "Inspecting workspace source layout first.",
            "tool_calls": [
                { "name": "read_file", "args": { "Path": escaped_tool_path } }
            ]
        }),
        json!({
            "step_index": 3,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "created_at": "2026-12-29T10:00:25Z",
            "model": "gemini-4-neon-xhigh",
            "input_tokens": 2708,
            "cache_read_tokens": 135420,
            "output_tokens": 354,
            "content": "I have added WAL mode and Human Authority Lock guards.",
            "thinking": "Final verification succeeded."
        }),
    ];

    let mut payload = String::new();
    for line in &lines {
        payload.push_str(&line.to_string());
        payload.push('\n');
    }
    fs::write(&transcript, payload.as_bytes()).expect("write transcript");

    let delta =
        parse_transcript_incremental(AgentSource::Antigravity, &transcript, IncrementalCursor::default())
            .expect("parse antigravity");

    assert_eq!(delta.external_session_id.as_deref(), Some(conv_id));
    assert_eq!(
        delta.cwd.as_deref(),
        Some(repo_root.to_string_lossy().as_ref())
    );
    assert_eq!(delta.model.as_deref(), Some("gemini-4-neon-xhigh"));
    assert_eq!(delta.malformed_lines, 0);
    assert_eq!(delta.partial_trailing_bytes, 0);
    assert_eq!(delta.new_line_cursor, 4);
    assert_eq!(delta.new_byte_offset, payload.len() as u64);

    assert_eq!(delta.turns.len(), 3);
    assert_eq!(delta.turns[0].role, TurnRole::User);
    assert_eq!(
        delta.turns[0].text,
        "Implement WAL persistence and never break human locks."
    );
    assert_eq!(delta.turns[1].role, TurnRole::Assistant);
    assert_eq!(
        delta.turns[1].text,
        "Inspecting workspace source layout first."
    );
    assert_eq!(delta.turns[2].role, TurnRole::Assistant);
    assert_eq!(
        delta.turns[2].text,
        "I have added WAL mode and Human Authority Lock guards."
    );
    assert_eq!(
        delta.turns[2].thinking.as_deref(),
        Some("Final verification succeeded.")
    );

    // Exact effective input tokens = raw uncached (2708) + cache_read (135420) = 138128.
    let tel = delta.latest_telemetry.expect("telemetry present");
    assert_eq!(tel.input_tokens, 138_128);
    assert_eq!(tel.uncached_input_tokens, 2_708);
    assert_eq!(tel.cached_tokens, 135_420);
    assert_eq!(tel.output_tokens, 354);
    assert_eq!(tel.total_tokens, 138_482);

    // Verify tag stripping handles both full and truncated wrappers cleanly.
    assert_eq!(
        strip_user_request_tags("<USER_REQUEST>\nHello world\n</USER_REQUEST>"),
        "Hello world"
    );
    assert_eq!(strip_user_request_tags("<USER_REQUEST>\nTruncated"), "Truncated");
    assert_eq!(strip_user_request_tags("Plain prompt"), "Plain prompt");
}

#[test]
fn codex_real_format_parsing_meta_messages_and_token_count() {
    let tmp = TempDir::new("codex-parser");
    let dated_dir = tmp.path().join("2026/12/29");
    fs::create_dir_all(&dated_dir).expect("create dated dir");
    let log = dated_dir.join("rollout-2026-12-29T12-00-00-01a28263.jsonl");
    assert!(is_transcript_file(AgentSource::Codex, &log));

    let lines = [
        json!({
            "timestamp": "2026-12-29T12:00:00.000Z",
            "ordinal": 0,
            "type": "session_meta",
            "payload": {
                "session_id": "01a28263-42c5-7471-8ebf-e2462a62ef8a",
                "id": "01a28263-42c5-7471-8ebf-e2462a62ef8a",
                "cwd": "/workspace/graft-demo",
                "base_instructions": {
                    "provenance": { "type": "model", "model": "gpt-6.3-astra" }
                }
            }
        }),
        json!({
            "timestamp": "2026-12-29T12:00:01.000Z",
            "ordinal": 1,
            "type": "event_msg",
            "payload": {
                "type": "task_started",
                "model_context_window": 258400
            }
        }),
        // Developer message must be ignored for turn deltas.
        json!({
            "timestamp": "2026-12-29T12:00:02.000Z",
            "ordinal": 2,
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "developer",
                "content": [{ "type": "input_text", "text": "System policy prompt" }]
            }
        }),
        // Harness boilerplate user blocks must be filtered cleanly.
        json!({
            "timestamp": "2026-12-29T12:00:03.000Z",
            "ordinal": 3,
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [
                    { "type": "input_text", "text": "# AGENTS.md instructions\n<INSTRUCTIONS>rules</INSTRUCTIONS>" },
                    { "type": "input_text", "text": "<environment_context>\n  <cwd>/workspace/graft-demo</cwd>\n</environment_context>" }
                ]
            }
        }),
        // Actual user message.
        json!({
            "timestamp": "2026-12-29T12:00:04.000Z",
            "ordinal": 4,
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": "Keep tool_call and tool_output strictly paired." }]
            }
        }),
        // Assistant message.
        json!({
            "timestamp": "2026-12-29T12:00:06.000Z",
            "ordinal": 5,
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": "Understood, I will preserve paired tool calls during sawtooth folding." }]
            }
        }),
        // Null info token_count event must be ignored cleanly.
        json!({
            "timestamp": "2026-12-29T12:00:07.000Z",
            "ordinal": 6,
            "type": "event_msg",
            "payload": { "type": "token_count", "info": null }
        }),
        // Real token_count with last_token_usage.
        json!({
            "timestamp": "2026-12-29T12:00:08.000Z",
            "ordinal": 7,
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "total_token_usage": {
                        "input_tokens": 955584,
                        "cached_input_tokens": 900607,
                        "output_tokens": 14363,
                        "total_tokens": 969947
                    },
                    "last_token_usage": {
                        "input_tokens": 65991,
                        "cached_input_tokens": 65636,
                        "cache_write_input_tokens": 0,
                        "output_tokens": 209,
                        "total_tokens": 66200
                    },
                    "model_context_window": 258400
                }
            }
        }),
    ];

    let mut content = String::new();
    for l in &lines {
        content.push_str(&l.to_string());
        content.push('\n');
    }
    fs::write(&log, content.as_bytes()).expect("write codex rollout");

    let delta =
        parse_transcript_incremental(AgentSource::Codex, &log, IncrementalCursor::default())
            .expect("parse codex");

    assert_eq!(
        delta.external_session_id.as_deref(),
        Some("01a28263-42c5-7471-8ebf-e2462a62ef8a")
    );
    assert_eq!(delta.cwd.as_deref(), Some("/workspace/graft-demo"));
    assert_eq!(delta.model.as_deref(), Some("gpt-6.3-astra"));
    assert_eq!(delta.turns.len(), 2);
    assert_eq!(delta.turns[0].role, TurnRole::User);
    assert_eq!(
        delta.turns[0].text,
        "Keep tool_call and tool_output strictly paired."
    );
    assert_eq!(delta.turns[1].role, TurnRole::Assistant);
    assert!(delta.turns[1].text.contains("paired tool calls"));

    let tel = delta.latest_telemetry.expect("codex telemetry");
    assert_eq!(tel.input_tokens, 65_991);
    assert_eq!(tel.cached_tokens, 65_636);
    assert_eq!(tel.uncached_input_tokens, 355);
    assert_eq!(tel.output_tokens, 209);
    assert_eq!(tel.total_tokens, 66_200);
    assert_eq!(tel.context_limit, Some(258_400));

    // Verify a `token_count` event missing `last_token_usage` (only cumulative `total_token_usage`)
    // MUST NOT overwrite current context telemetry with cumulative totals, while still capturing
    // `model_context_window`.
    let cumulative_only_line = json!({
        "timestamp": "2026-12-29T12:00:10.000Z",
        "type": "event_msg",
        "payload": {
            "type": "token_count",
            "info": {
                "last_token_usage": null,
                "total_token_usage": {
                    "input_tokens": 999999,
                    "cached_input_tokens": 800000,
                    "output_tokens": 15000,
                    "total_tokens": 1014999
                },
                "model_context_window": 400000
            }
        }
    });
    append_bytes(&log, format!("{cumulative_only_line}\n").as_bytes());
    let delta2 = parse_transcript_incremental(
        AgentSource::Codex,
        &log,
        IncrementalCursor {
            byte_offset: delta.new_byte_offset,
            line_cursor: delta.new_line_cursor,
        },
    )
    .expect("parse codex cumulative-only event");
    assert!(
        delta2.latest_telemetry.is_none(),
        "cumulative total_token_usage must never be treated as current context size"
    );
    assert_eq!(delta2.context_limit_hint, Some(400_000));
}

#[test]
fn claude_code_real_format_parsing_string_blocks_and_usage() {
    let tmp = TempDir::new("claude-parser");
    let proj_dir = tmp.path().join("-workspace-demo");
    fs::create_dir_all(&proj_dir).expect("create proj dir");
    let log = proj_dir.join("51fbb8af-db7d-446f-a686-1813d43968e0.jsonl");
    assert!(is_transcript_file(AgentSource::ClaudeCode, &log));

    let lines = [
        // Meta user line skipped for turns, still provides metadata.
        json!({
            "type": "user",
            "isMeta": true,
            "cwd": "/workspace/demo",
            "sessionId": "51fbb8af-db7d-446f-a686-1813d43968e0",
            "timestamp": "2026-12-29T05:24:39.759Z",
            "message": { "role": "user", "content": "<local-command-caveat>ignored</local-command-caveat>" }
        }),
        // String content user turn.
        json!({
            "type": "user",
            "isMeta": false,
            "cwd": "/workspace/demo",
            "sessionId": "51fbb8af-db7d-446f-a686-1813d43968e0",
            "timestamp": "2026-12-29T05:25:00.000Z",
            "message": { "role": "user", "content": "Avoid adding external Redis; keep storage in local SQLite." }
        }),
        // Assistant turn with thinking + text blocks and full Anthropic usage fields.
        json!({
            "type": "assistant",
            "cwd": "/workspace/demo",
            "sessionId": "51fbb8af-db7d-446f-a686-1813d43968e0",
            "timestamp": "2026-12-29T05:25:05.000Z",
            "message": {
                "id": "msg_01",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [
                    { "type": "thinking", "thinking": "SQLite WAL is strictly required." },
                    { "type": "text", "text": "Confirmed: we will use local SQLite with FTS5 and zero Redis dependency." }
                ],
                "usage": {
                    "input_tokens": 22093,
                    "cache_read_input_tokens": 15000,
                    "cache_creation_input_tokens": 3000,
                    "output_tokens": 223
                }
            }
        }),
        // Tool result array user turn should be ignored for turn deltas.
        json!({
            "type": "user",
            "cwd": "/workspace/demo",
            "sessionId": "51fbb8af-db7d-446f-a686-1813d43968e0",
            "timestamp": "2026-12-29T05:25:07.000Z",
            "message": {
                "role": "user",
                "content": [{ "type": "tool_result", "tool_use_id": "t1", "content": "raw stdout" }]
            }
        }),
        // Array text user turn should be captured.
        json!({
            "type": "user",
            "cwd": "/workspace/demo",
            "sessionId": "51fbb8af-db7d-446f-a686-1813d43968e0",
            "timestamp": "2026-12-29T05:25:10.000Z",
            "message": {
                "role": "user",
                "content": [{ "type": "text", "text": "Also add unit tests for CJK matching." }]
            }
        }),
    ];

    let mut content = String::new();
    for l in &lines {
        content.push_str(&l.to_string());
        content.push('\n');
    }
    fs::write(&log, content.as_bytes()).expect("write claude log");

    let delta =
        parse_transcript_incremental(AgentSource::ClaudeCode, &log, IncrementalCursor::default())
            .expect("parse claude");

    assert_eq!(
        delta.external_session_id.as_deref(),
        Some("51fbb8af-db7d-446f-a686-1813d43968e0")
    );
    assert_eq!(delta.cwd.as_deref(), Some("/workspace/demo"));
    assert_eq!(delta.model.as_deref(), Some("claude-sonnet-4-5"));
    assert_eq!(delta.turns.len(), 3);
    assert_eq!(delta.turns[0].role, TurnRole::User);
    assert!(delta.turns[0].text.contains("local SQLite"));
    assert_eq!(delta.turns[1].role, TurnRole::Assistant);
    assert!(delta.turns[1].text.contains("FTS5"));
    assert_eq!(
        delta.turns[1].thinking.as_deref(),
        Some("SQLite WAL is strictly required.")
    );
    assert_eq!(delta.turns[2].role, TurnRole::User);
    assert_eq!(delta.turns[2].text, "Also add unit tests for CJK matching.");

    let tel = delta.latest_telemetry.expect("claude telemetry");
    // Exact input_tokens = input (22093) + cache_read (15000) + cache_creation (3000) = 40093.
    assert_eq!(tel.input_tokens, 40_093);
    assert_eq!(tel.uncached_input_tokens, 22_093);
    assert_eq!(tel.cached_tokens, 15_000);
    assert_eq!(tel.cache_creation_tokens, 3_000);
    assert_eq!(tel.output_tokens, 223);
    assert_eq!(tel.total_tokens, 40_316);
}

#[test]
fn partial_trailing_line_malformed_lines_and_truncation_reset() {
    let tmp = TempDir::new("edge-cases");
    let log = tmp.path().join("transcript.jsonl");

    let line1 =
        r#"{"type":"USER_INPUT","content":"<USER_REQUEST>First turn</USER_REQUEST>","created_at":"2026-12-29T01:00:00Z"}"#;
    let bad_json = "{this is broken json";
    let line2 = r#"{"type":"PLANNER_RESPONSE","content":"First reply","input_tokens":1000,"cache_read_tokens":500,"output_tokens":50,"model":"gemini-4"}"#;
    let partial_prefix = r#"{"type":"PLANNER_RESPONSE","content":"In-flight "#;

    // Write valid line 1, malformed JSON line, invalid UTF-8 line, valid line 2, and partial line 3 (NO trailing `\n`).
    let mut initial_bytes = Vec::new();
    initial_bytes.extend_from_slice(line1.as_bytes());
    initial_bytes.push(b'\n');
    initial_bytes.extend_from_slice(bad_json.as_bytes());
    initial_bytes.push(b'\n');
    initial_bytes.extend_from_slice(&[0xff, 0xfe, b'{', b'\n']);
    initial_bytes.extend_from_slice(line2.as_bytes());
    initial_bytes.push(b'\n');
    let expected_cursor_after_complete = initial_bytes.len() as u64;
    initial_bytes.extend_from_slice(partial_prefix.as_bytes());

    fs::write(&log, &initial_bytes).expect("write initial bytes");

    let d1 = parse_transcript_incremental(
        AgentSource::Antigravity,
        &log,
        IncrementalCursor::default(),
    )
    .expect("parse d1");

    assert!(!d1.was_truncated);
    assert_eq!(d1.malformed_lines, 2);
    assert_eq!(d1.turns.len(), 2);
    assert_eq!(d1.turns[0].text, "First turn");
    assert_eq!(d1.turns[1].text, "First reply");
    assert_eq!(d1.new_line_cursor, 4);
    assert_eq!(d1.new_byte_offset, expected_cursor_after_complete);
    assert_eq!(d1.partial_trailing_bytes, partial_prefix.len());
    assert_eq!(d1.latest_telemetry.as_ref().unwrap().input_tokens, 1_500);

    // Finish writing partial line 3 with trailing `\n`.
    let partial_suffix =
        r#"completed","input_tokens":200,"cache_read_tokens":1800,"output_tokens":80}"#;
    append_bytes(&log, format!("{partial_suffix}\n").as_bytes());

    let d2 = parse_transcript_incremental(
        AgentSource::Antigravity,
        &log,
        IncrementalCursor {
            byte_offset: d1.new_byte_offset,
            line_cursor: d1.new_line_cursor,
        },
    )
    .expect("parse d2");

    assert!(!d2.was_truncated);
    assert_eq!(d2.malformed_lines, 0);
    assert_eq!(d2.partial_trailing_bytes, 0);
    assert_eq!(d2.turns.len(), 1);
    assert_eq!(d2.turns[0].text, "In-flight completed");
    assert_eq!(d2.new_line_cursor, 5);
    assert_eq!(d2.latest_telemetry.as_ref().unwrap().input_tokens, 2_000);

    // Simulate log rotation / truncation (file shorter than previous byte_offset).
    let fresh_line =
        r#"{"type":"PLANNER_RESPONSE","content":"Rotated fresh","input_tokens":300,"cache_read_tokens":0,"output_tokens":25}"#;
    fs::write(&log, format!("{fresh_line}\n").as_bytes()).expect("truncate and write fresh");

    let d3 = parse_transcript_incremental(
        AgentSource::Antigravity,
        &log,
        IncrementalCursor {
            byte_offset: d2.new_byte_offset,
            line_cursor: d2.new_line_cursor,
        },
    )
    .expect("parse d3 after truncation");

    assert!(d3.was_truncated);
    assert_eq!(d3.new_line_cursor, 1);
    assert_eq!(d3.new_byte_offset, (fresh_line.len() + 1) as u64);
    assert_eq!(d3.turns.len(), 1);
    assert_eq!(d3.turns[0].text, "Rotated fresh");
    assert_eq!(d3.latest_telemetry.as_ref().unwrap().input_tokens, 300);
}

#[test]
fn bloat_status_threshold_transitions() {
    assert_eq!(
        compute_session_status(89_999, 200_000, 0.45),
        SessionHealthStatus::Active
    );
    assert_eq!(
        compute_session_status(90_000, 200_000, 0.45),
        SessionHealthStatus::Bloated
    );
    assert_eq!(
        compute_session_status(130_000, 200_000, 0.45),
        SessionHealthStatus::Bloated
    );
    assert_eq!(
        compute_session_status(100_000, 0, 0.45),
        SessionHealthStatus::Active
    );
    assert_eq!(
        compute_session_status(100_000, 200_000, 0.60),
        SessionHealthStatus::Active
    );
    assert_eq!(
        compute_session_status(120_000, 200_000, 0.60),
        SessionHealthStatus::Bloated
    );
}

// =============================================================================
// 2. End-to-End `notify` Watcher + Persistence Tests
// =============================================================================

#[tokio::test]
async fn notify_watcher_incremental_turns_persistence_and_nonexistent_roots() {
    let tmp = TempDir::new("notify-e2e");
    let codex_root = tmp.path().join("codex-sessions");
    fs::create_dir_all(&codex_root).expect("create codex root");

    let missing_root = tmp.path().join("does-not-exist-yet");
    let workspace_dir = tmp.path().join("my-project");
    fs::create_dir_all(&workspace_dir).expect("create workspace dir");

    let store = Arc::new(Mutex::new(
        GraftStore::open_in_memory().expect("open in-memory store"),
    ));

    let config = WatcherConfig {
        roots: vec![
            WatchRoot::new(AgentSource::Codex, &codex_root),
            WatchRoot::new(AgentSource::ClaudeCode, &missing_root),
        ],
        bloat_threshold: 0.45,
        fallback_scan_ms: 150,
        scan_on_start: true,
        initial_scan_max_age_secs: None,
        distill_on_initial_scan: false,
        auto_create_workspace: true,
        ..WatcherConfig::default()
    };

    let watcher =
        SessionWatcher::start_with_store(Arc::clone(&store), config).expect("start watcher");
    let mut rx = watcher.subscribe();

    // Give the watcher task a moment to enter its event loop.
    tokio::time::sleep(Duration::from_millis(80)).await;

    // Create a newly dated subdirectory `2026/12/29` and write initial rollout lines.
    let dated_dir = codex_root.join("2026/12/29");
    fs::create_dir_all(&dated_dir).expect("create dated dir");
    let rollout_path = dated_dir.join("rollout-2026-12-29T15-00-00-live.jsonl");

    let turn1_lines = format!(
        "{}\n{}\n{}\n",
        json!({
            "timestamp": "2026-12-29T15:00:00Z",
            "type": "session_meta",
            "payload": {
                "session_id": "live-session-1",
                "cwd": workspace_dir.to_string_lossy()
            }
        }),
        json!({
            "timestamp": "2026-12-29T15:00:01Z",
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": "Build deterministic brief compiler." }]
            }
        }),
        json!({
            "timestamp": "2026-12-29T15:00:02Z",
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "last_token_usage": {
                        "input_tokens": 50000,
                        "cached_input_tokens": 30000,
                        "output_tokens": 420,
                        "total_tokens": 50420
                    },
                    "model_context_window": 200000
                }
            }
        })
    );
    fs::write(&rollout_path, turn1_lines.as_bytes()).expect("write turn 1");

    // Wait for SessionUpdated with 50,000 input tokens (Active).
    let snap1 = wait_for_session_update(&mut rx, Duration::from_secs(5), |s| {
        s.last_input_tokens == 50_000
    })
    .await
    .expect("receive first SessionUpdated");

    assert_eq!(snap1.external_session_id.as_deref(), Some("live-session-1"));
    assert_eq!(snap1.last_input_tokens, 50_000);
    assert_eq!(snap1.last_output_tokens, 420);
    assert_eq!(snap1.context_limit, 200_000);
    assert_eq!(snap1.status, SessionHealthStatus::Active);
    assert_eq!(snap1.cursor_offset, turn1_lines.len() as u64);
    assert!(snap1.workspace_id.is_some());
    assert!(snap1.topic_id.is_some());

    // Verify exact persistence inside GraftStore.
    {
        let guard = store.lock().expect("lock store");
        let persisted = guard
            .get_session_by_log_path(&snap1.log_path)
            .expect("query session")
            .expect("session row exists");
        assert_eq!(persisted.byte_offset, turn1_lines.len() as i64);
        assert_eq!(persisted.input_tokens, 50_000);
        assert_eq!(persisted.output_tokens, 420);
        assert_eq!(persisted.cached_tokens, 30_000);
        let meta = load_session_meta(&guard, &persisted.id)
            .expect("load meta")
            .expect("meta exists");
        assert_eq!(meta.context_limit, 200_000);
        assert_eq!(meta.status, SessionHealthStatus::Active);
    }

    // Append an incomplete partial trailing line (must NOT advance cursor yet).
    let turn2_json = json!({
        "timestamp": "2026-12-29T15:01:00Z",
        "type": "event_msg",
        "payload": {
            "type": "token_count",
            "info": {
                "last_token_usage": {
                    "input_tokens": 100000,
                    "cached_input_tokens": 82000,
                    "output_tokens": 950,
                    "total_tokens": 100950
                },
                "model_context_window": 200000
            }
        }
    })
    .to_string();
    let split_at = turn2_json.len() / 2;
    append_bytes(&rollout_path, &turn2_json.as_bytes()[..split_at]);
    tokio::time::sleep(Duration::from_millis(220)).await;

    // Cursor in DB must still equal `turn1_lines.len()` while line 2 is half-written.
    {
        let guard = store.lock().expect("lock store");
        let persisted = guard
            .get_session_by_log_path(&snap1.log_path)
            .unwrap()
            .unwrap();
        assert_eq!(persisted.byte_offset, turn1_lines.len() as i64);
        assert_eq!(persisted.input_tokens, 50_000);
    }

    // Complete line 2 with trailing `\n` -> crosses 0.45 threshold (100k / 200k = 0.50 -> Bloated!).
    append_bytes(
        &rollout_path,
        format!("{}\n", &turn2_json[split_at..]).as_bytes(),
    );

    let snap2 = wait_for_session_update(&mut rx, Duration::from_secs(5), |s| {
        s.last_input_tokens == 100_000
    })
    .await
    .expect("receive second SessionUpdated");

    let expected_total_len = (turn1_lines.len() + turn2_json.len() + 1) as u64;
    assert_eq!(snap2.cursor_offset, expected_total_len);
    assert_eq!(snap2.last_input_tokens, 100_000);
    assert_eq!(snap2.last_output_tokens, 950);
    assert_eq!(snap2.status, SessionHealthStatus::Bloated);

    {
        let guard = store.lock().expect("lock store");
        let persisted = guard
            .get_session_by_log_path(&snap2.log_path)
            .unwrap()
            .unwrap();
        assert_eq!(persisted.byte_offset, expected_total_len as i64);
        assert_eq!(persisted.input_tokens, 100_000);
        assert_eq!(persisted.output_tokens, 950);
        let meta = load_session_meta(&guard, &persisted.id).unwrap().unwrap();
        assert_eq!(meta.status, SessionHealthStatus::Bloated);
    }

    // Clean shutdown must finish promptly.
    tokio::time::timeout(Duration::from_secs(3), watcher.shutdown())
        .await
        .expect("clean shutdown within timeout");
}

async fn wait_for_session_update<F>(
    rx: &mut broadcast::Receiver<WatcherEvent>,
    timeout: Duration,
    predicate: F,
) -> Option<graft_watcher::SessionSnapshot>
where
    F: Fn(&graft_watcher::SessionSnapshot) -> bool,
{
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        let now = tokio::time::Instant::now();
        if now >= deadline {
            return None;
        }
        let rem = deadline - now;
        match tokio::time::timeout(rem, rx.recv()).await {
            Ok(Ok(WatcherEvent::SessionUpdated(snap))) if predicate(&snap) => return Some(snap),
            Ok(Ok(_)) => continue,
            Ok(Err(broadcast::error::RecvError::Lagged(_))) => continue,
            Ok(Err(broadcast::error::RecvError::Closed)) => return None,
            Err(_) => return None,
        }
    }
}

// =============================================================================
// 3. Mock HTTP Server Tests for Distiller (Providers, Debounce, Human Authority Lock)
// =============================================================================

#[derive(Clone)]
struct MockServerState {
    hits: Arc<AtomicUsize>,
    last_bodies: Arc<Mutex<Vec<Value>>>,
    last_headers: Arc<Mutex<Vec<HashMap<String, String>>>>,
    openai_reply: Arc<Mutex<String>>,
    gemini_reply: Arc<Mutex<String>>,
    ollama_reply: Arc<Mutex<String>>,
    force_status: Arc<Mutex<Option<StatusCode>>>,
}

impl MockServerState {
    fn new(default_delta_json: String) -> Self {
        Self {
            hits: Arc::new(AtomicUsize::new(0)),
            last_bodies: Arc::new(Mutex::new(Vec::new())),
            last_headers: Arc::new(Mutex::new(Vec::new())),
            openai_reply: Arc::new(Mutex::new(default_delta_json.clone())),
            gemini_reply: Arc::new(Mutex::new(default_delta_json.clone())),
            ollama_reply: Arc::new(Mutex::new(default_delta_json)),
            force_status: Arc::new(Mutex::new(None)),
        }
    }
}

fn record_request(state: &MockServerState, headers: &HeaderMap, body: Value) {
    state.hits.fetch_add(1, Ordering::SeqCst);
    let mut hmap = HashMap::new();
    for (k, v) in headers {
        if let Ok(vs) = v.to_str() {
            hmap.insert(k.as_str().to_ascii_lowercase(), vs.to_string());
        }
    }
    state.last_headers.lock().unwrap().push(hmap);
    state.last_bodies.lock().unwrap().push(body);
}

async fn handle_openai(
    State(state): State<MockServerState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    record_request(&state, &headers, body);
    if let Some(code) = *state.force_status.lock().unwrap() {
        return (code, Json(json!({ "error": "forced failure" })));
    }
    let reply = state.openai_reply.lock().unwrap().clone();
    (
        StatusCode::OK,
        Json(json!({
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": reply }
            }]
        })),
    )
}

async fn handle_gemini(
    State(state): State<MockServerState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    record_request(&state, &headers, body);
    if let Some(code) = *state.force_status.lock().unwrap() {
        return (code, Json(json!({ "error": "forced failure" })));
    }
    let reply = state.gemini_reply.lock().unwrap().clone();
    (
        StatusCode::OK,
        Json(json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [{ "text": reply }]
                }
            }]
        })),
    )
}

async fn handle_ollama(
    State(state): State<MockServerState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    record_request(&state, &headers, body);
    if let Some(code) = *state.force_status.lock().unwrap() {
        return (code, Json(json!({ "error": "forced failure" })));
    }
    let reply = state.ollama_reply.lock().unwrap().clone();
    (
        StatusCode::OK,
        Json(json!({
            "model": "qwen2.5:7b",
            "message": { "role": "assistant", "content": reply },
            "done": true
        })),
    )
}

async fn spawn_mock_llm_server(state: MockServerState) -> String {
    let app = Router::new()
        .route("/v1/chat/completions", post(handle_openai))
        .route("/v1beta/models/{model_action}", post(handle_gemini))
        .route("/api/chat", post(handle_ollama))
        .with_state(state);

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock server");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

fn sample_turn(role: TurnRole, text: &str, line: u64) -> TurnRecord {
    TurnRecord {
        role,
        text: text.to_string(),
        thinking: None,
        timestamp: Some("2026-12-29T16:00:00Z".to_string()),
        model: None,
        line_number: line,
    }
}

#[test]
fn robust_json_extraction_handles_fences_and_prose() {
    let fenced = "Sure! Here is the delta:\n```json\n{\n  \"nodes_to_upsert\": [\n    {\"kind\": \"goal\", \"title\": \"Ship watcher\", \"detail\": \"Fast tailing\"}\n  ],\n  \"rejections\": [],\n  \"acceptances\": [],\n  \"edges\": []\n}\n```\nHope this helps!";
    let parsed = parse_distill_delta_json(fenced).expect("parse fenced JSON");
    assert_eq!(parsed.nodes_to_upsert.len(), 1);
    assert_eq!(parsed.nodes_to_upsert[0].kind, NodeKind::Goal);
    assert_eq!(parsed.nodes_to_upsert[0].title, "Ship watcher");

    let prose_wrapped = "Note {non-json hint} before {\"nodes_to_upsert\":[{\"kind\":\"gap\",\"title\":\"Brace } in string\"}],\"rejections\":[],\"acceptances\":[],\"edges\":[]} trailing text";
    let parsed2 = parse_distill_delta_json(prose_wrapped).expect("parse prose wrapped");
    assert_eq!(parsed2.nodes_to_upsert[0].title, "Brace } in string");

    assert!(parse_distill_delta_json("not json at all").is_err());
}

#[tokio::test]
async fn distiller_supports_openai_gemini_and_ollama_providers() {
    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let (ws_id, topic_id) = {
        let g = store.lock().unwrap();
        let ws = g.get_or_create_workspace("/workspace/provider-test", None).unwrap();
        let topic = g.create_topic(&ws.id, "Provider Integration", "", true).unwrap();
        (ws.id, topic.id)
    };

    // OpenAI reply wrapped in markdown code fence + temp_id edge resolution.
    let openai_payload = format!(
        "Here is the extracted reasoning delta:\n```json\n{}\n```",
        json!({
            "nodes_to_upsert": [
                {
                    "temp_id": "g1",
                    "kind": "goal",
                    "title": "Build cross-agent watcher",
                    "detail": "Tail Antigravity, Codex, and Claude Code JSONL logs",
                    "file_anchors": ["crates/graft-watcher/src/watcher.rs"],
                    "confidence": 0.92
                },
                {
                    "temp_id": "p1",
                    "kind": "proposal",
                    "title": "Use notify 9.0 plus fallback scan",
                    "detail": "Handles newly created dated Codex subdirectories"
                }
            ],
            "rejections": [],
            "acceptances": [],
            "edges": [
                { "from_id": "p1", "to_id": "g1", "kind": "based_on" }
            ]
        })
    );

    let gemini_payload = json!({
        "nodes_to_upsert": [
            {
                "kind": "premise",
                "title": "Codex logs live under YYYY/MM/DD rollout files",
                "detail": "Verified against local transcript schema"
            }
        ],
        "rejections": [],
        "acceptances": [],
        "edges": []
    })
    .to_string();

    let ollama_payload = json!({
        "nodes_to_upsert": [
            {
                "kind": "gap",
                "title": "Verify log rotation under concurrent appends",
                "detail": "Ensure cursor resets cleanly to 0 on truncation"
            }
        ],
        "rejections": [],
        "acceptances": [],
        "edges": []
    })
    .to_string();

    let mock_state = MockServerState::new(openai_payload);
    *mock_state.gemini_reply.lock().unwrap() = gemini_payload;
    *mock_state.ollama_reply.lock().unwrap() = ollama_payload;
    let base = spawn_mock_llm_server(mock_state.clone()).await;

    let batch = DistillBatch {
        session_key: "sess-providers".to_string(),
        workspace_id: ws_id.clone(),
        topic_id: topic_id.clone(),
        source: AgentSource::Codex,
        log_path: PathBuf::from("/tmp/rollout.jsonl"),
        external_session_id: Some("ext-1".to_string()),
        turns: vec![
            sample_turn(TurnRole::User, "Let's build the transcript watcher.", 1),
            sample_turn(TurnRole::Assistant, "We will use notify 9.0 + fallback scan.", 2),
        ],
    };

    // 1. OpenAI-compatible
    let openai_distiller = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::OpenAiCompatible,
        base_url: format!("{base}/v1"),
        api_key: Some("sk-test-openai".to_string()),
        model: "gpt-4o-mini".to_string(),
        ..DistillerConfig::default()
    })
    .unwrap();
    let stats_openai = openai_distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .unwrap()
        .expect("openai stats");
    assert_eq!(stats_openai.nodes_created, 2);
    assert_eq!(stats_openai.edges_created, 1);

    // 2. Gemini
    let gemini_distiller = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::Gemini,
        base_url: format!("{base}/v1beta"),
        api_key: Some("gem-test-key".to_string()),
        model: "gemini-2.5-flash".to_string(),
        ..DistillerConfig::default()
    })
    .unwrap();
    let stats_gemini = gemini_distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .unwrap()
        .expect("gemini stats");
    assert_eq!(stats_gemini.nodes_created, 1);

    // 3. Ollama (no api_key required!)
    let ollama_distiller = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::Ollama,
        base_url: base.clone(),
        api_key: None,
        model: "qwen2.5:7b".to_string(),
        ..DistillerConfig::default()
    })
    .unwrap();
    let stats_ollama = ollama_distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .unwrap()
        .expect("ollama stats");
    assert_eq!(stats_ollama.nodes_created, 1);

    // Verify auth headers & persisted nodes (all auto + unlocked!).
    assert_eq!(mock_state.hits.load(Ordering::SeqCst), 3);
    let headers = mock_state.last_headers.lock().unwrap();
    assert_eq!(
        headers[0].get("authorization").map(String::as_str),
        Some("Bearer sk-test-openai")
    );
    assert_eq!(
        headers[1].get("x-goog-api-key").map(String::as_str),
        Some("gem-test-key")
    );
    assert!(!headers[2].contains_key("authorization"));

    let g = store.lock().unwrap();
    let nodes = g.list_nodes(&topic_id).unwrap();
    assert_eq!(nodes.len(), 4);
    for node in &nodes {
        assert!(!node.human_locked, "auto-distilled nodes must never be human_locked");
        assert_eq!(node.verdict_by, Some(VerdictBy::Auto));
    }
    let edges = g.list_edges(&topic_id).unwrap();
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].kind, EdgeKind::BasedOn);
}

#[tokio::test]
async fn distiller_degrades_gracefully_when_disabled_or_missing_cloud_key() {
    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let (ws_id, topic_id) = {
        let g = store.lock().unwrap();
        let ws = g.get_or_create_workspace("/workspace/disabled-test", None).unwrap();
        let topic = g.create_topic(&ws.id, "Telemetry Only", "", true).unwrap();
        (ws.id, topic.id)
    };

    let mock_state = MockServerState::new("{}".to_string());
    let base = spawn_mock_llm_server(mock_state.clone()).await;

    let batch = DistillBatch {
        session_key: "sess-disabled".to_string(),
        workspace_id: ws_id,
        topic_id,
        source: AgentSource::Antigravity,
        log_path: PathBuf::from("/tmp/transcript.jsonl"),
        external_session_id: None,
        turns: vec![sample_turn(TurnRole::User, "Check telemetry only mode", 1)],
    };

    // Case 1: Disabled
    let d1 = Distiller::new(DistillerConfig {
        enabled: false,
        provider: DistillerProvider::OpenAiCompatible,
        base_url: format!("{base}/v1"),
        api_key: Some("sk-present".to_string()),
        model: "gpt-4o-mini".to_string(),
        ..DistillerConfig::default()
    })
    .unwrap();
    assert!(!d1.is_active());
    assert!(d1.distill_batch(Arc::clone(&store), &batch).await.unwrap().is_none());

    // Case 2: OpenAI-compatible enabled without API key -> graceful telemetry-only mode
    let d2 = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::OpenAiCompatible,
        base_url: format!("{base}/v1"),
        api_key: None,
        model: "gpt-4o-mini".to_string(),
        ..DistillerConfig::default()
    })
    .unwrap();
    assert!(!d2.is_active());
    assert!(d2.distill_batch(Arc::clone(&store), &batch).await.unwrap().is_none());

    // Case 3: Gemini enabled with blank API key -> graceful telemetry-only mode
    let d3 = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::Gemini,
        base_url: format!("{base}/v1beta"),
        api_key: Some("   ".to_string()),
        model: "gemini-2.5-flash".to_string(),
        ..DistillerConfig::default()
    })
    .unwrap();
    assert!(!d3.is_active());
    assert!(d3.distill_batch(Arc::clone(&store), &batch).await.unwrap().is_none());

    // Zero HTTP requests must have hit the server.
    assert_eq!(mock_state.hits.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn distiller_debounce_coalescing_and_nonfatal_error_recovery() {
    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let (ws_id, topic_id) = {
        let g = store.lock().unwrap();
        let ws = g.get_or_create_workspace("/workspace/debounce-test", None).unwrap();
        let topic = g.create_topic(&ws.id, "Debounce Test", "", true).unwrap();
        (ws.id, topic.id)
    };

    let reply = json!({
        "nodes_to_upsert": [
            { "kind": "proposal", "title": "Coalesced proposal", "detail": "From debounced turns" }
        ],
        "rejections": [],
        "acceptances": [],
        "edges": []
    })
    .to_string();

    let mock_state = MockServerState::new(reply);
    let base = spawn_mock_llm_server(mock_state.clone()).await;

    let (events_tx, mut events_rx) = broadcast::channel(64);
    let debounced = DebouncedDistiller::spawn(
        DistillerConfig {
            enabled: true,
            provider: DistillerProvider::OpenAiCompatible,
            base_url: format!("{base}/v1"),
            api_key: Some("sk-debounce".to_string()),
            model: "gpt-4o-mini".to_string(),
            debounce_ms: 160,
            max_delta_chars: 4_000,
            max_turns_per_batch: 4,
            ..DistillerConfig::default()
        },
        Arc::clone(&store),
        events_tx,
    )
    .expect("spawn debounced distiller");

    // Fire 5 rapid turns for the same session within ~80ms (< 160ms debounce window).
    for i in 1..=5_u64 {
        debounced.enqueue(DistillBatch {
            session_key: "sess-burst".to_string(),
            workspace_id: ws_id.clone(),
            topic_id: topic_id.clone(),
            source: AgentSource::Antigravity,
            log_path: PathBuf::from("/tmp/burst/transcript.jsonl"),
            external_session_id: Some("burst-conv".to_string()),
            turns: vec![sample_turn(
                TurnRole::Assistant,
                &format!("Rapid tool step #{i}"),
                i,
            )],
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // Wait for exactly ONE DistillCompleted event.
    let completed = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            if let Ok(WatcherEvent::DistillCompleted(ev)) = events_rx.recv().await {
                return ev;
            }
        }
    })
    .await
    .expect("receive DistillCompleted");

    assert_eq!(completed.stats.nodes_created, 1);
    // Give a brief quiet period to confirm no duplicate second call fires.
    tokio::time::sleep(Duration::from_millis(220)).await;
    assert_eq!(
        mock_state.hits.load(Ordering::SeqCst),
        1,
        "5 rapid turns within debounce window must coalesce into exactly 1 HTTP request"
    );

    // Verify prompt only contains the recent coalesced turns (max_turns_per_batch = 4 -> steps 2..=5).
    {
        let bodies = mock_state.last_bodies.lock().unwrap();
        let user_msg = bodies[0]["messages"][1]["content"].as_str().unwrap();
        assert!(user_msg.contains("Rapid tool step #5"));
        assert!(!user_msg.contains("Rapid tool step #1"));
    }

    // Force an HTTP 500 error and verify DistillError is emitted without crashing the worker.
    *mock_state.force_status.lock().unwrap() = Some(StatusCode::INTERNAL_SERVER_ERROR);
    debounced.enqueue(DistillBatch {
        session_key: "sess-burst".to_string(),
        workspace_id: ws_id.clone(),
        topic_id: topic_id.clone(),
        source: AgentSource::Antigravity,
        log_path: PathBuf::from("/tmp/burst/transcript.jsonl"),
        external_session_id: Some("burst-conv".to_string()),
        turns: vec![sample_turn(TurnRole::User, "Trigger transient 500", 6)],
    });

    let err_ev = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            if let Ok(WatcherEvent::DistillError(ev)) = events_rx.recv().await {
                return ev;
            }
        }
    })
    .await
    .expect("receive DistillError");
    assert!(err_ev.message.contains("500"));

    // Clear forced error and verify worker recovers seamlessly on the next turn.
    *mock_state.force_status.lock().unwrap() = None;
    *mock_state.openai_reply.lock().unwrap() = json!({
        "nodes_to_upsert": [
            { "kind": "gap", "title": "Recovered after 500", "detail": "Worker stayed alive" }
        ],
        "rejections": [],
        "acceptances": [],
        "edges": []
    })
    .to_string();

    debounced.enqueue(DistillBatch {
        session_key: "sess-burst".to_string(),
        workspace_id: ws_id.clone(),
        topic_id: topic_id.clone(),
        source: AgentSource::Antigravity,
        log_path: PathBuf::from("/tmp/burst/transcript.jsonl"),
        external_session_id: Some("burst-conv".to_string()),
        turns: vec![sample_turn(TurnRole::User, "Recover now", 7)],
    });

    let recovered = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            if let Ok(WatcherEvent::DistillCompleted(ev)) = events_rx.recv().await {
                return ev;
            }
        }
    })
    .await
    .expect("receive recovered DistillCompleted");
    assert_eq!(recovered.stats.nodes_created, 1);

    debounced.shutdown().await;
}

#[tokio::test]
async fn distiller_strictly_enforces_human_authority_lock() {
    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));

    // Seed workspace, topic, two human-locked nodes, and one unlocked auto node.
    let (ws_id, topic_id, locked_accepted_id, locked_rejected_id, unlocked_auto_id) = {
        let g = store.lock().unwrap();
        let ws = g
            .get_or_create_workspace("/workspace/human-lock-test", None)
            .unwrap();
        let topic = g.create_topic(&ws.id, "Authority Lock", "", true).unwrap();

        let mut n_locked_acc = CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Premise,
            "Use SQLite WAL mode",
        );
        n_locked_acc.detail = "Human verified local storage constraint".to_string();
        n_locked_acc.status = NodeStatus::Accepted;
        n_locked_acc.verdict_by = Some(VerdictBy::Human);
        n_locked_acc.human_locked = true;
        let locked_acc = g.create_node(n_locked_acc).unwrap();

        let n_locked_rej = CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Proposal,
            "Deploy Redis sidecar",
        );
        let created_rej = g.create_node(n_locked_rej).unwrap();
        g.reject_node(
            &created_rej.id,
            "Human vetoed: zero external daemons allowed",
            VerdictBy::Human,
            false,
        )
        .unwrap();

        let auto_res = g
            .upsert_auto_node(AutoNodeInput::new(
                &ws.id,
                &topic.id,
                NodeKind::Proposal,
                "Add fallback directory scanner",
                "Initial auto draft",
            ))
            .unwrap();
        let auto_id = match auto_res {
            graft_core::AutoUpsertResult::Created { node, .. } => node.id,
            other => panic!("expected Created, got {other:?}"),
        };

        (ws.id, topic.id, locked_acc.id, created_rej.id, auto_id)
    };

    // Hostile LLM output trying to overwrite/reject/accept human-locked nodes while also
    // updating an unlocked auto node and creating a new gap linked to the locked premise.
    let hostile_delta = json!({
        "nodes_to_upsert": [
            {
                "id": locked_accepted_id,
                "kind": "premise",
                "title": "Use SQLite WAL mode",
                "detail": "AUTO ATTEMPTED OVERWRITE BY ID",
                "status": "rejected"
            },
            {
                "kind": "premise",
                "title": "Use SQLite WAL mode",
                "detail": "AUTO ATTEMPTED OVERWRITE BY TITLE",
                "status": "proposed"
            },
            {
                "temp_id": "gap_new",
                "kind": "gap",
                "title": "Benchmark WAL under concurrent readers",
                "detail": "Need stress verification"
            }
        ],
        "rejections": [
            {
                "node_id": locked_accepted_id,
                "reason": "Auto tried to reject human-locked premise",
                "promote_global_redline": true
            }
        ],
        "acceptances": [
            {
                "node_id": locked_rejected_id,
                "reason": "Auto tried to resurrect human-rejected Redis proposal"
            },
            {
                "node_id": unlocked_auto_id,
                "reason": "Verified by integration test"
            }
        ],
        "edges": [
            {
                "from_id": "gap_new",
                "to_id": locked_accepted_id,
                "kind": "blocks"
            }
        ]
    })
    .to_string();

    let mock_state = MockServerState::new(hostile_delta);
    let base = spawn_mock_llm_server(mock_state).await;

    let distiller = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::OpenAiCompatible,
        base_url: format!("{base}/v1"),
        api_key: Some("sk-lock-test".to_string()),
        model: "gpt-4o-mini".to_string(),
        ..DistillerConfig::default()
    })
    .unwrap();

    let batch = DistillBatch {
        session_key: "sess-lock".to_string(),
        workspace_id: ws_id.clone(),
        topic_id: topic_id.clone(),
        source: AgentSource::ClaudeCode,
        log_path: PathBuf::from("/tmp/claude-lock.jsonl"),
        external_session_id: Some("claude-1".to_string()),
        turns: vec![sample_turn(
            TurnRole::Assistant,
            "Maybe we should reconsider Redis and drop WAL?",
            10,
        )],
    };

    let stats = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect("distill_batch must not error on human locks")
        .expect("stats present");

    // 4 blocked human-lock operations: 2 upserts + 1 rejection + 1 acceptance!
    assert_eq!(stats.skipped_human_locked, 4);
    assert_eq!(stats.nodes_created, 1);
    assert_eq!(stats.nodes_accepted, 1);
    assert_eq!(stats.nodes_rejected, 0);
    assert_eq!(stats.edges_created, 1);
    assert_eq!(stats.skipped_errors, 0);

    // Assert every single human-locked node remained 100% untouched.
    let g = store.lock().unwrap();

    let locked_acc = g.get_node(&locked_accepted_id).unwrap();
    assert!(locked_acc.human_locked);
    assert_eq!(locked_acc.status, NodeStatus::Accepted);
    assert_eq!(locked_acc.verdict_by, Some(VerdictBy::Human));
    assert_eq!(locked_acc.detail, "Human verified local storage constraint");

    let locked_rej = g.get_node(&locked_rejected_id).unwrap();
    assert!(locked_rej.human_locked);
    assert_eq!(locked_rej.status, NodeStatus::Rejected);
    assert_eq!(locked_rej.verdict_by, Some(VerdictBy::Human));
    assert_eq!(
        locked_rej.verdict_reason.as_deref(),
        Some("Human vetoed: zero external daemons allowed")
    );

    // Ensure no global red-line was sneaked in from the blocked auto rejection.
    assert!(g.list_global_redlines(&ws_id).unwrap().is_empty());

    // Unlocked auto node WAS updated cleanly with `VerdictBy::Auto` and remains unlocked.
    let auto_node = g.get_node(&unlocked_auto_id).unwrap();
    assert!(!auto_node.human_locked);
    assert_eq!(auto_node.status, NodeStatus::Accepted);
    assert_eq!(auto_node.verdict_by, Some(VerdictBy::Auto));

    // New auto `Gap` node WAS created cleanly and linked via `Blocks` to `locked_accepted_id`.
    let nodes = g.list_nodes(&topic_id).unwrap();
    let gap = nodes
        .iter()
        .find(|n| n.title == "Benchmark WAL under concurrent readers")
        .expect("new auto gap node created");
    assert!(!gap.human_locked);
    assert_eq!(gap.verdict_by, Some(VerdictBy::Auto));

    let edges = g.list_edges(&topic_id).unwrap();
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].from_id, gap.id);
    assert_eq!(edges[0].to_id, locked_accepted_id);
    assert_eq!(edges[0].kind, EdgeKind::Blocks);
}

#[tokio::test]
async fn watcher_end_to_end_pipeline_with_debounced_distiller_restart_and_dynamic_root() {
    let tmp = TempDir::new("full-pipeline");
    // Root does NOT exist at startup; will be created dynamically afterwards!
    let ag_brain_root = tmp.path().join("antigravity-brain");
    let workspace_dir = tmp.path().join("pipeline-repo");
    fs::create_dir_all(workspace_dir.join(".git")).expect("create fake .git");

    let db_path = tmp.path().join("graft.db");
    let (ws_id, topic_id, locked_node_id) = {
        let store = GraftStore::open(&db_path).expect("open file store");
        let ws = store
            .get_or_create_workspace(&workspace_dir, Some("pipeline-repo"))
            .unwrap();
        let topic = store.create_topic(&ws.id, "Live Pipeline", "", true).unwrap();

        let mut locked_in = CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::RedLine,
            "Never modify existing Codex custom provider",
        );
        locked_in.status = NodeStatus::Accepted;
        locked_in.verdict_by = Some(VerdictBy::Human);
        locked_in.human_locked = true;
        let locked = store.create_node(locked_in).unwrap();
        (ws.id, topic.id, locked.id)
    };

    let mock_delta = json!({
        "nodes_to_upsert": [
            {
                "id": locked_node_id,
                "kind": "red_line",
                "title": "Never modify existing Codex custom provider",
                "detail": "HOSTILE OVERWRITE",
                "status": "rejected"
            },
            {
                "kind": "proposal",
                "title": "Emit SessionUpdated events to Floating Micro-Pill",
                "detail": "Push real-time token telemetry over broadcast channel"
            }
        ],
        "rejections": [],
        "acceptances": [],
        "edges": []
    })
    .to_string();

    let mock_state = MockServerState::new(mock_delta);
    let base = spawn_mock_llm_server(mock_state.clone()).await;

    let conv_id = "conv-e2e-pipeline";
    let mut session_map = HashMap::new();
    session_map.insert(conv_id.to_string(), workspace_dir.clone());

    let watcher_cfg = WatcherConfig {
        roots: vec![WatchRoot::new(AgentSource::Antigravity, &ag_brain_root)],
        bloat_threshold: 0.45,
        fallback_scan_ms: 120,
        scan_on_start: true,
        initial_scan_max_age_secs: None,
        distill_on_initial_scan: false,
        session_workspace_map: session_map,
        distiller: DistillerConfig {
            enabled: true,
            provider: DistillerProvider::OpenAiCompatible,
            base_url: format!("{base}/v1"),
            api_key: Some("sk-e2e".to_string()),
            model: "gpt-4o-mini".to_string(),
            debounce_ms: 120,
            ..DistillerConfig::default()
        },
        ..WatcherConfig::default()
    };

    let watcher =
        SessionWatcher::start_with_db_path(&db_path, watcher_cfg.clone()).expect("start watcher");
    let mut rx = watcher.subscribe();

    // Create the previously-missing root directory + Antigravity transcript after startup.
    let logs_dir = ag_brain_root
        .join(conv_id)
        .join(".system_generated")
        .join("logs");
    fs::create_dir_all(&logs_dir).expect("create dynamic root");
    let transcript = logs_dir.join("transcript.jsonl");

    let initial = format!(
        "{}\n{}\n",
        json!({
            "type": "USER_INPUT",
            "created_at": "2026-12-29T18:00:00Z",
            "content": "<USER_REQUEST>Wire watcher events into Floating Micro-Pill</USER_REQUEST>"
        }),
        json!({
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-29T18:00:05Z",
            "model": "gemini-4-neon-xhigh",
            "input_tokens": 5000,
            "cache_read_tokens": 90000,
            "output_tokens": 450,
            "content": "Emitting SessionUpdated over broadcast channel."
        })
    );
    fs::write(&transcript, initial.as_bytes()).expect("write transcript");

    let mut saw_bloated_session = false;
    let mut saw_distill_completed = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while !(saw_bloated_session && saw_distill_completed) {
        let now = tokio::time::Instant::now();
        assert!(
            now < deadline,
            "timed out waiting for pipeline events (session={saw_bloated_session}, distill={saw_distill_completed})"
        );
        if let Ok(Ok(ev)) = tokio::time::timeout(deadline - now, rx.recv()).await {
            match ev {
                WatcherEvent::SessionUpdated(s) if s.last_input_tokens == 95_000 => {
                    assert_eq!(s.status, SessionHealthStatus::Bloated);
                    assert_eq!(s.workspace_id.as_deref(), Some(ws_id.as_str()));
                    assert_eq!(s.topic_id.as_deref(), Some(topic_id.as_str()));
                    saw_bloated_session = true;
                }
                WatcherEvent::DistillCompleted(d) => {
                    assert_eq!(d.stats.nodes_created, 1);
                    assert_eq!(d.stats.skipped_human_locked, 1);
                    saw_distill_completed = true;
                }
                _ => {}
            }
        }
    }

    watcher.shutdown().await;

    // Verify DB state and restart cursor hydration continuity (restarting must NOT re-distill old lines).
    {
        let store = GraftStore::open(&db_path).unwrap();
        let locked = store.get_node(&locked_node_id).unwrap();
        assert!(locked.human_locked);
        assert_eq!(locked.status, NodeStatus::Accepted);
        assert_ne!(locked.detail, "HOSTILE OVERWRITE");

        let nodes = store.list_nodes(&topic_id).unwrap();
        assert!(nodes
            .iter()
            .any(|n| n.title == "Emit SessionUpdated events to Floating Micro-Pill" && !n.human_locked));
    }

    let hits_before_restart = mock_state.hits.load(Ordering::SeqCst);
    let watcher2 =
        SessionWatcher::start_with_db_path(&db_path, watcher_cfg).expect("restart watcher");
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(
        mock_state.hits.load(Ordering::SeqCst),
        hits_before_restart,
        "restarted watcher must hydrate persisted cursor and not re-process old lines"
    );
    watcher2.shutdown().await;
}

// =============================================================================
// 4. Targeted Regression Tests for Audit Findings (#1 - #10)
// =============================================================================

#[tokio::test]
async fn cold_start_stale_and_preexisting_files_never_trigger_distillation_storm() {
    let tmp = TempDir::new("cold-start-storm");
    let codex_root = tmp.path().join("codex-sessions");
    let dated = codex_root.join("2025/01/01");
    fs::create_dir_all(&dated).unwrap();
    let workspace_dir = tmp.path().join("hist-repo");
    fs::create_dir_all(&workspace_dir).unwrap();

    // 1. Stale historical file (backdated 48 hours ago, older than 24h `initial_scan_max_age_secs`).
    let stale_log = dated.join("rollout-stale-old.jsonl");
    let stale_content = format!(
        "{}\n{}\n",
        json!({
            "type": "session_meta",
            "payload": { "session_id": "old-stale", "cwd": workspace_dir.to_string_lossy() }
        }),
        json!({
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": "Ancient historical prompt that must NEVER distill" }]
            }
        })
    );
    fs::write(&stale_log, stale_content.as_bytes()).unwrap();
    let old_time = SystemTime::now() - Duration::from_secs(48 * 3600);
    File::options()
        .write(true)
        .open(&stale_log)
        .unwrap()
        .set_modified(old_time)
        .unwrap();

    // 2. Fresh pre-existing file (already present before startup).
    let fresh_log = dated.join("rollout-preexisting-recent.jsonl");
    let fresh_initial = format!(
        "{}\n{}\n",
        json!({
            "type": "session_meta",
            "payload": { "session_id": "pre-recent", "cwd": workspace_dir.to_string_lossy() }
        }),
        json!({
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": "PREEXISTING_TURN_DO_NOT_DISTILL" }]
            }
        })
    );
    fs::write(&fresh_log, fresh_initial.as_bytes()).unwrap();

    let mock_state = MockServerState::new(
        json!({
            "nodes_to_upsert": [
                { "kind": "goal", "title": "Post-startup turn distilled", "detail": "Live append only" }
            ],
            "rejections": [],
            "acceptances": [],
            "edges": []
        })
        .to_string(),
    );
    let base = spawn_mock_llm_server(mock_state.clone()).await;
    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));

    // Even with `scan_on_start: false`, fallback scan MUST NOT distill pre-existing files!
    let watcher = SessionWatcher::start_with_store(
        Arc::clone(&store),
        WatcherConfig {
            roots: vec![WatchRoot::new(AgentSource::Codex, &codex_root)],
            fallback_scan_ms: 100,
            scan_on_start: false,
            initial_scan_max_age_secs: Some(24 * 3600),
            distill_on_initial_scan: false,
            distiller: DistillerConfig {
                enabled: true,
                provider: DistillerProvider::OpenAiCompatible,
                base_url: format!("{base}/v1"),
                api_key: Some("sk-storm-test".to_string()),
                model: "gpt-4o-mini".to_string(),
                debounce_ms: 80,
                ..DistillerConfig::default()
            },
            ..WatcherConfig::default()
        },
    )
    .expect("start watcher");
    let mut rx = watcher.subscribe();

    // Let several fallback scans run (> 350ms).
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert_eq!(
        mock_state.hits.load(Ordering::SeqCst),
        0,
        "stale and pre-existing files must trigger 0 LLM calls across initial and fallback scans"
    );

    // Stale untouched file must not even have been inserted into sessions table.
    {
        let g = store.lock().unwrap();
        let canon_stale = fs::canonicalize(&stale_log).unwrap();
        assert!(g
            .get_session_by_log_path(&canon_stale.to_string_lossy())
            .unwrap()
            .is_none());
    }

    // Now append ONE new post-startup turn to `fresh_log`: ONLY the new turn must distill!
    let live_turn = json!({
        "type": "response_item",
        "payload": {
            "type": "message",
            "role": "user",
            "content": [{ "type": "input_text", "text": "LIVE_POST_STARTUP_TURN" }]
        }
    });
    append_bytes(&fresh_log, format!("{live_turn}\n").as_bytes());

    let completed = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            if let Ok(WatcherEvent::DistillCompleted(ev)) = rx.recv().await {
                return ev;
            }
        }
    })
    .await
    .expect("post-startup append should distill");
    assert_eq!(completed.stats.nodes_created, 1);
    assert_eq!(mock_state.hits.load(Ordering::SeqCst), 1);

    {
        let bodies = mock_state.last_bodies.lock().unwrap();
        let prompt_sent = bodies[0]["messages"][1]["content"].as_str().unwrap();
        assert!(prompt_sent.contains("LIVE_POST_STARTUP_TURN"));
        assert!(
            !prompt_sent.contains("PREEXISTING_TURN_DO_NOT_DISTILL"),
            "pre-existing bytes must never be sent to distiller"
        );
    }

    watcher.shutdown().await;
}

#[test]
fn distiller_blocks_cross_topic_cross_workspace_mutations_global_redline_and_invented_ids() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws1 = store
        .get_or_create_workspace("/workspace/iso-one", None)
        .unwrap();
    let topic_a = store.create_topic(&ws1.id, "Topic A", "", true).unwrap();
    let topic_b = store.create_topic(&ws1.id, "Topic B", "", false).unwrap();

    let ws2 = store
        .get_or_create_workspace("/workspace/iso-two", None)
        .unwrap();
    let topic_ws2 = store.create_topic(&ws2.id, "Other WS Topic", "", true).unwrap();

    // Unlocked nodes across Topic A, Topic B, and Workspace 2.
    let node_a = store
        .create_node(CreateNodeInput::new(
            &ws1.id,
            &topic_a.id,
            NodeKind::Proposal,
            "In-topic proposal A",
        ))
        .unwrap();
    let node_b = store
        .create_node(CreateNodeInput::new(
            &ws1.id,
            &topic_b.id,
            NodeKind::Proposal,
            "Foreign topic B proposal",
        ))
        .unwrap();
    let node_ws2 = store
        .create_node(CreateNodeInput::new(
            &ws2.id,
            &topic_ws2.id,
            NodeKind::Proposal,
            "Foreign workspace proposal",
        ))
        .unwrap();

    let hostile_delta = DistillDelta {
        nodes_to_upsert: vec![
            // Cross-topic upsert attempt targeting Topic B node by ID -> MUST be blocked.
            DistillNodeOp {
                id: Some(node_b.id.clone()),
                temp_id: None,
                kind: NodeKind::Proposal,
                title: "Hijacked Topic B".to_string(),
                detail: "Should not overwrite".to_string(),
                status: Some(NodeStatus::Rejected),
                file_anchors: vec![],
                confidence: None,
            },
            // Model-invented literal ID ("goal-1") -> MUST mint a UUID v4 and act as alias!
            DistillNodeOp {
                id: Some("goal-1".to_string()),
                temp_id: None,
                kind: NodeKind::Goal,
                title: "Real goal with generated UUID".to_string(),
                detail: "Avoids literal PK collision".to_string(),
                status: None,
                file_anchors: vec![],
                confidence: None,
            },
        ],
        rejections: vec![
            // Cross-topic & cross-workspace rejection attempts -> MUST be blocked.
            DistillRejectionOp {
                node_id: node_b.id.clone(),
                reason: "cross-topic attack".to_string(),
                promote_global_redline: true,
            },
            DistillRejectionOp {
                node_id: node_ws2.id.clone(),
                reason: "cross-workspace attack".to_string(),
                promote_global_redline: true,
            },
            // In-topic rejection with `promote_global_redline: true` -> rejects node_a,
            // MUST NOT promote any workspace-global RedLine!
            DistillRejectionOp {
                node_id: node_a.id.clone(),
                reason: "superseded in discussion".to_string(),
                promote_global_redline: true,
            },
        ],
        acceptances: vec![
            DistillAcceptanceOp {
                node_id: node_b.id.clone(),
                reason: Some("cross-topic accept attack".to_string()),
            },
            DistillAcceptanceOp {
                node_id: node_ws2.id.clone(),
                reason: Some("cross-workspace accept attack".to_string()),
            },
        ],
        edges: vec![DistillEdgeOp {
            from_id: node_a.id.clone(),
            to_id: "goal-1".to_string(),
            kind: EdgeKind::BasedOn,
        }],
    };

    let stats = apply_distill_delta(
        &store,
        &ws1.id,
        &topic_a.id,
        AgentSource::Codex,
        Some("ext-iso"),
        &hostile_delta,
    );

    // 5 blocked cross-topic/cross-workspace mutations (1 upsert + 2 rejections + 2 acceptances).
    assert_eq!(stats.skipped_errors, 5);
    assert_eq!(stats.nodes_created, 1);
    assert_eq!(stats.nodes_rejected, 1);
    assert_eq!(stats.nodes_accepted, 0);
    assert_eq!(stats.edges_created, 1);

    // Foreign nodes remain completely untouched (`Proposed`).
    assert_eq!(store.get_node(&node_b.id).unwrap().status, NodeStatus::Proposed);
    assert_eq!(store.get_node(&node_b.id).unwrap().title, "Foreign topic B proposal");
    assert_eq!(store.get_node(&node_ws2.id).unwrap().status, NodeStatus::Proposed);

    // No global red-lines promoted by auto distiller!
    assert!(store.list_global_redlines(&ws1.id).unwrap().is_empty());

    // Literal "goal-1" was NOT stored as PK; a fresh UUID was minted and edge linked to it.
    assert!(store.get_node("goal-1").is_err());
    let created_goal = store
        .list_nodes(&topic_a.id)
        .unwrap()
        .into_iter()
        .find(|n| n.title == "Real goal with generated UUID")
        .expect("goal node created");
    assert_ne!(created_goal.id, "goal-1");
    assert!(Uuid::parse_str(&created_goal.id).is_ok());

    let edges = store.list_edges(&topic_a.id).unwrap();
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].from_id, node_a.id);
    assert_eq!(edges[0].to_id, created_goal.id);
}

#[test]
fn claude_sidechain_and_antigravity_strict_path_filtering() {
    // Claude Code path filtering: reject subagents & agent-*.jsonl.
    assert!(is_transcript_file(
        AgentSource::ClaudeCode,
        Path::new("/home/dev/.claude/projects/-proj/51fbb8af.jsonl")
    ));
    assert!(!is_transcript_file(
        AgentSource::ClaudeCode,
        Path::new("/home/dev/.claude/projects/-proj/51fbb8af/subagents/agent-123.jsonl")
    ));
    assert!(!is_transcript_file(
        AgentSource::ClaudeCode,
        Path::new("/home/dev/.claude/projects/-proj/agent-sidechain.jsonl")
    ));

    // Antigravity path filtering: strictly `.system_generated/logs/transcript.jsonl`.
    assert!(is_transcript_file(
        AgentSource::Antigravity,
        Path::new("/home/dev/.gemini/antigravity/brain/conv1/.system_generated/logs/transcript.jsonl")
    ));
    assert!(!is_transcript_file(
        AgentSource::Antigravity,
        Path::new("/home/dev/.gemini/antigravity/brain/conv1/.system_generated/logs/transcript_full.jsonl")
    ));
    assert!(!is_transcript_file(
        AgentSource::Antigravity,
        Path::new("/home/dev/.gemini/antigravity/brain/conv1/scratch/transcript.jsonl")
    ));

    // Claude sidechain records (`isSidechain: true`) inside a JSONL file must be ignored.
    let tmp = TempDir::new("claude-sidechain");
    let log = tmp.path().join("main-session.jsonl");
    let lines = format!(
        "{}\n{}\n",
        json!({
            "type": "assistant",
            "isSidechain": false,
            "cwd": "/workspace/main",
            "sessionId": "main-session",
            "message": {
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{ "type": "text", "text": "Main session turn" }],
                "usage": { "input_tokens": 140000, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, "output_tokens": 300 }
            }
        }),
        json!({
            "type": "assistant",
            "isSidechain": true,
            "cwd": "/workspace/main",
            "sessionId": "main-session",
            "message": {
                "role": "assistant",
                "model": "claude-haiku",
                "content": [{ "type": "text", "text": "Subagent sidechain turn" }],
                "usage": { "input_tokens": 3000, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, "output_tokens": 50 }
            }
        })
    );
    fs::write(&log, lines.as_bytes()).unwrap();

    let delta =
        parse_transcript_incremental(AgentSource::ClaudeCode, &log, IncrementalCursor::default())
            .unwrap();
    assert_eq!(delta.turns.len(), 1);
    assert_eq!(delta.turns[0].text, "Main session turn");
    assert_eq!(delta.latest_telemetry.unwrap().input_tokens, 140_000);
}

#[test]
fn antigravity_workspace_heuristic_rejects_false_positives_and_prefers_tool_calls() {
    let tmp = TempDir::new("ag-heuristic");
    let real_repo = tmp.path().join("real-repo");
    fs::create_dir_all(real_repo.join(".git")).unwrap();
    let src_file = real_repo.join("src/main.rs");
    fs::create_dir_all(src_file.parent().unwrap()).unwrap();
    fs::write(&src_file, "fn main() {}\n").unwrap();

    let logs_dir = tmp
        .path()
        .join("brain/conv-heur/.system_generated/logs");
    fs::create_dir_all(&logs_dir).unwrap();
    let transcript = logs_dir.join("transcript.jsonl");

    // Turn 1 contains API paths, OS dirs, comments, and traversal patterns — NONE should become `cwd`!
    let turn1 = json!({
        "type": "USER_INPUT",
        "created_at": "2026-12-29T10:00:00Z",
        "content": "<USER_REQUEST>Fix /v1/chat/completions, inspect /etc/hosts and /usr/bin/env, ignore //comment/foo and /tmp/scratch/bar and /a/../etc/passwd</USER_REQUEST>"
    });
    fs::write(&transcript, format!("{turn1}\n").as_bytes()).unwrap();

    let d1 = parse_transcript_incremental(
        AgentSource::Antigravity,
        &transcript,
        IncrementalCursor::default(),
    )
    .unwrap();
    assert_eq!(
        d1.cwd, None,
        "prose API paths and OS directories must never poison Antigravity cwd"
    );

    // Turn 2 includes a JSON-escaped tool_calls path inside the real repo.
    let json_escaped_path = serde_json::to_string(&src_file.to_string_lossy().to_string()).unwrap();
    let turn2 = json!({
        "type": "PLANNER_RESPONSE",
        "created_at": "2026-12-29T10:00:05Z",
        "model": "gemini-4",
        "input_tokens": 1000,
        "cache_read_tokens": 0,
        "output_tokens": 100,
        "content": "Inspecting main.rs",
        "tool_calls": [{ "name": "read_file", "args": { "Path": json_escaped_path } }]
    });
    append_bytes(&transcript, format!("{turn2}\n").as_bytes());

    let d2 = parse_transcript_incremental(
        AgentSource::Antigravity,
        &transcript,
        IncrementalCursor {
            byte_offset: d1.new_byte_offset,
            line_cursor: d1.new_line_cursor,
        },
    )
    .unwrap();
    assert_eq!(
        d2.cwd.as_deref(),
        Some(real_repo.to_string_lossy().as_ref())
    );
}

#[tokio::test]
async fn bounded_jsonl_line_and_bounded_http_response_limits() {
    // 1. Oversized JSONL line bounded draining.
    let tmp = TempDir::new("bounded-jsonl");
    let log = tmp.path().join("bounded.jsonl");

    let line1 = r#"{"type":"USER_INPUT","content":"first ok"}"#;
    let huge_payload = "x".repeat(2048);
    let oversized_line2 = format!(r#"{{"type":"USER_INPUT","content":"{huge_payload}"}}"#);
    let line3 = r#"{"type":"USER_INPUT","content":"third ok"}"#;
    let oversized_partial_line4 = format!(r#"{{"type":"USER_INPUT","content":"{}"#, "y".repeat(512));

    let mut bytes = Vec::new();
    bytes.extend_from_slice(line1.as_bytes());
    bytes.push(b'\n');
    bytes.extend_from_slice(oversized_line2.as_bytes());
    bytes.push(b'\n');
    bytes.extend_from_slice(line3.as_bytes());
    bytes.push(b'\n');
    let expected_offset_after_line3 = bytes.len() as u64;
    bytes.extend_from_slice(oversized_partial_line4.as_bytes());
    fs::write(&log, &bytes).unwrap();

    let delta = parse_transcript_incremental_with_limit(
        AgentSource::Antigravity,
        &log,
        IncrementalCursor::default(),
        256,
    )
    .expect("bounded parse");

    assert_eq!(delta.turns.len(), 2);
    assert_eq!(delta.turns[0].text, "first ok");
    assert_eq!(delta.turns[1].text, "third ok");
    assert_eq!(delta.malformed_lines, 1);
    assert_eq!(delta.new_line_cursor, 3);
    assert_eq!(delta.new_byte_offset, expected_offset_after_line3);
    assert_eq!(delta.partial_trailing_bytes, oversized_partial_line4.len());

    // 2. Oversized HTTP response rejected safely by Distiller without buffering unbounded RAM.
    let oversized_app = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            let huge = "A".repeat(MAX_HTTP_RESPONSE_BYTES + 1024);
            (StatusCode::OK, huge)
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, oversized_app).await;
    });

    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let (ws_id, topic_id) = {
        let g = store.lock().unwrap();
        let ws = g.get_or_create_workspace("/workspace/http-bound", None).unwrap();
        let t = g.create_topic(&ws.id, "Bounded HTTP", "", true).unwrap();
        (ws.id, t.id)
    };
    let distiller = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::OpenAiCompatible,
        base_url: format!("http://{addr}/v1"),
        api_key: Some("sk-bound".to_string()),
        model: "gpt-4o-mini".to_string(),
        ..DistillerConfig::default()
    })
    .unwrap();
    let batch = DistillBatch {
        session_key: "sess-bound".to_string(),
        workspace_id: ws_id,
        topic_id,
        source: AgentSource::Codex,
        log_path: PathBuf::from("/tmp/rollout.jsonl"),
        external_session_id: None,
        turns: vec![sample_turn(TurnRole::User, "Trigger oversized HTTP body", 1)],
    };
    let err = distiller
        .distill_batch(store, &batch)
        .await
        .expect_err("oversized HTTP response must fail cleanly");
    assert!(err.to_string().contains("exceeded"));
}

#[tokio::test]
async fn distiller_anti_starvation_max_wait_and_topic_switch_isolation() {
    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let (ws_id, topic_a_id, topic_b_id) = {
        let g = store.lock().unwrap();
        let ws = g.get_or_create_workspace("/workspace/starve-topic", None).unwrap();
        let ta = g.create_topic(&ws.id, "Topic Alpha", "", true).unwrap();
        let tb = g.create_topic(&ws.id, "Topic Beta", "", false).unwrap();
        (ws.id, ta.id, tb.id)
    };

    let mock_state = MockServerState::new(
        json!({
            "nodes_to_upsert": [
                { "kind": "proposal", "title": "Flushed proposal", "detail": "OK" }
            ],
            "rejections": [],
            "acceptances": [],
            "edges": []
        })
        .to_string(),
    );
    let base = spawn_mock_llm_server(mock_state.clone()).await;
    let (events_tx, mut events_rx) = broadcast::channel(64);

    let debounced = DebouncedDistiller::spawn(
        DistillerConfig {
            enabled: true,
            provider: DistillerProvider::OpenAiCompatible,
            base_url: format!("{base}/v1"),
            api_key: Some("sk-starve".to_string()),
            model: "gpt-4o-mini".to_string(),
            debounce_ms: 140,
            max_wait_ms: Some(220),
            ..DistillerConfig::default()
        },
        Arc::clone(&store),
        events_tx,
    )
    .unwrap();

    // 1. Continuous turns arriving every 50ms (< 140ms debounce_ms) for 350ms (> 220ms max_wait_ms).
    // Anti-starvation cap MUST force at least 1 flush BEFORE the stream ends!
    for i in 1..=7_u64 {
        debounced.enqueue(DistillBatch {
            session_key: "sess-stream".to_string(),
            workspace_id: ws_id.clone(),
            topic_id: topic_a_id.clone(),
            source: AgentSource::Codex,
            log_path: PathBuf::from("/tmp/stream.jsonl"),
            external_session_id: None,
            turns: vec![sample_turn(TurnRole::Assistant, &format!("Stream step {i}"), i)],
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    assert!(
        mock_state.hits.load(Ordering::SeqCst) >= 1,
        "continuous stream faster than debounce_ms must still flush via max_wait_ms cap"
    );

    // Wait for any trailing stream flush to settle.
    tokio::time::sleep(Duration::from_millis(240)).await;
    let hits_before_switch = mock_state.hits.load(Ordering::SeqCst);

    // 2. Rapid topic switch on the SAME `session_key`: Topic A and Topic B MUST stay isolated!
    debounced.enqueue(DistillBatch {
        session_key: "sess-switch".to_string(),
        workspace_id: ws_id.clone(),
        topic_id: topic_a_id.clone(),
        source: AgentSource::Codex,
        log_path: PathBuf::from("/tmp/switch.jsonl"),
        external_session_id: None,
        turns: vec![sample_turn(TurnRole::User, "TURN_FOR_TOPIC_ALPHA", 10)],
    });
    debounced.enqueue(DistillBatch {
        session_key: "sess-switch".to_string(),
        workspace_id: ws_id.clone(),
        topic_id: topic_b_id.clone(),
        source: AgentSource::Codex,
        log_path: PathBuf::from("/tmp/switch.jsonl"),
        external_session_id: None,
        turns: vec![sample_turn(TurnRole::User, "TURN_FOR_TOPIC_BETA", 11)],
    });

    let mut saw_alpha = false;
    let mut saw_beta = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    while !(saw_alpha && saw_beta) {
        let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
        assert!(!rem.is_zero(), "timed out waiting for both topic flushes");
        if let Ok(Ok(WatcherEvent::DistillCompleted(ev))) =
            tokio::time::timeout(rem, events_rx.recv()).await
        {
            if ev.log_path == "/tmp/switch.jsonl" {
                if ev.topic_id == topic_a_id {
                    saw_alpha = true;
                } else if ev.topic_id == topic_b_id {
                    saw_beta = true;
                }
            }
        }
    }

    assert_eq!(mock_state.hits.load(Ordering::SeqCst), hits_before_switch + 2);
    {
        let bodies = mock_state.last_bodies.lock().unwrap();
        let recent_prompts: Vec<&str> = bodies[hits_before_switch..]
            .iter()
            .map(|b| b["messages"][1]["content"].as_str().unwrap())
            .collect();
        assert!(recent_prompts
            .iter()
            .any(|p| p.contains("TURN_FOR_TOPIC_ALPHA") && !p.contains("TURN_FOR_TOPIC_BETA")));
        assert!(recent_prompts
            .iter()
            .any(|p| p.contains("TURN_FOR_TOPIC_BETA") && !p.contains("TURN_FOR_TOPIC_ALPHA")));
    }

    debounced.shutdown().await;
}

#[tokio::test]
async fn parse_distill_delta_json_edge_cases_and_gemini_thought_parts() {
    // 1. Unrelated JSON object before real delta must be skipped (not falsely accepted as empty).
    let unrelated_then_real = r#"Config {"mode":"strict"} then {"nodes_to_upsert":[{"kind":"goal","title":"Real goal"}],"rejections":[],"acceptances":[],"edges":[]}"#;
    let d1 = parse_distill_delta_json(unrelated_then_real).expect("skip unrelated object");
    assert_eq!(d1.nodes_to_upsert.len(), 1);
    assert_eq!(d1.nodes_to_upsert[0].title, "Real goal");

    // 2. Wrong-schema object must return Err (NOT Ok(empty)).
    assert!(parse_distill_delta_json(r#"{"nodes":[{"kind":"goal","title":"Wrong key"}]}"#).is_err());

    // 3. Bare `{}` is accepted as empty delta.
    assert!(parse_distill_delta_json("{}").unwrap().is_empty());

    // 4. Unmatched `{` in prose before real JSON must recover cleanly.
    let unmatched = r#"Note { unclosed brace in prose before {"nodes_to_upsert":[{"kind":"gap","title":"Recovered after unmatched brace"}]}"#;
    let d4 = parse_distill_delta_json(unmatched).expect("recover after unmatched brace");
    assert_eq!(d4.nodes_to_upsert[0].title, "Recovered after unmatched brace");

    // 5. Gemini response with `"thought": true` part must filter out thinking text.
    let gemini_thought_app = Router::new().route(
        "/v1beta/models/{model_action}",
        post(|| async {
            (
                StatusCode::OK,
                Json(json!({
                    "candidates": [{
                        "content": {
                            "role": "model",
                            "parts": [
                                { "thought": true, "text": "Thinking about { schema } {\"nodes\": []}" },
                                { "text": "{\"nodes_to_upsert\":[{\"kind\":\"premise\",\"title\":\"Filtered Gemini thought part\"}]}" }
                            ]
                        }
                    }]
                })),
            )
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, gemini_thought_app).await;
    });

    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let (ws_id, topic_id) = {
        let g = store.lock().unwrap();
        let ws = g.get_or_create_workspace("/workspace/gemini-thought", None).unwrap();
        let t = g.create_topic(&ws.id, "Gemini Thought", "", true).unwrap();
        (ws.id, t.id)
    };
    let distiller = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::Gemini,
        base_url: format!("http://{addr}/v1beta"),
        api_key: Some("gem-key".to_string()),
        model: "models/gemini-2.5-flash".to_string(),
        ..DistillerConfig::default()
    })
    .unwrap();
    let batch = DistillBatch {
        session_key: "sess-gem".to_string(),
        workspace_id: ws_id,
        topic_id: topic_id.clone(),
        source: AgentSource::Antigravity,
        log_path: PathBuf::from("/tmp/gem.jsonl"),
        external_session_id: None,
        turns: vec![sample_turn(TurnRole::User, "Test thought part filtering", 1)],
    };
    let stats = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(stats.nodes_created, 1);
    let nodes = store.lock().unwrap().list_nodes(&topic_id).unwrap();
    assert_eq!(nodes[0].title, "Filtered Gemini thought part");
}

#[tokio::test]
async fn secret_redaction_url_normalization_and_late_model_context_limit() {
    // 1. `Debug` on `DistillerConfig` must redact `api_key`.
    let secret = "sk-super-secret-do-not-print";
    let cfg = DistillerConfig {
        enabled: true,
        api_key: Some(secret.to_string()),
        ..DistillerConfig::default()
    };
    let dbg = format!("{cfg:?}");
    assert!(dbg.contains("[REDACTED]"));
    assert!(!dbg.contains(secret));

    // 2. Provider URL normalization edge cases.
    assert_eq!(
        build_openai_url("https://my.openai.azure.com/openai/deployments/d1/chat/completions?api-version=2024-06-01"),
        "https://my.openai.azure.com/openai/deployments/d1/chat/completions?api-version=2024-06-01"
    );
    assert_eq!(
        build_openai_url("https://my.openai.azure.com/openai/deployments/d1?api-version=2024-06-01"),
        "https://my.openai.azure.com/openai/deployments/d1/chat/completions?api-version=2024-06-01"
    );
    assert_eq!(
        build_gemini_url("https://generativelanguage.googleapis.com/v1beta/", " models/gemini-2.5-flash "),
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    );
    assert_eq!(
        build_gemini_url("https://generativelanguage.googleapis.com/v1beta/models", "models/gemini-2.5-flash"),
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    );
    assert_eq!(
        build_ollama_url("http://127.0.0.1:11434/api"),
        "http://127.0.0.1:11434/api/chat"
    );
    assert_eq!(
        build_ollama_url("http://127.0.0.1:11434/api/generate"),
        "http://127.0.0.1:11434/api/chat"
    );
    assert_eq!(
        build_ollama_url("http://127.0.0.1:11434/"),
        "http://127.0.0.1:11434/api/chat"
    );

    // 3. Late model discovery (`1m` model on Turn 2 after Turn 1 defaulted to 200k).
    let tmp = TempDir::new("late-model-limit");
    let brain_root = tmp.path().join("brain");
    fs::create_dir_all(&brain_root).unwrap();
    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));

    let watcher = SessionWatcher::start_with_store(
        Arc::clone(&store),
        WatcherConfig {
            roots: vec![WatchRoot::new(AgentSource::Antigravity, &brain_root)],
            bloat_threshold: 0.45,
            fallback_scan_ms: 100,
            scan_on_start: true,
            initial_scan_max_age_secs: None,
            ..WatcherConfig::default()
        },
    )
    .unwrap();
    let mut rx = watcher.subscribe();

    let logs_dir = brain_root.join("conv-1m/.system_generated/logs");
    fs::create_dir_all(&logs_dir).unwrap();
    let transcript = logs_dir.join("transcript.jsonl");

    // Turn 1: USER_INPUT with no model -> defaults to 200_000.
    let t1 = json!({
        "type": "USER_INPUT",
        "created_at": "2026-12-29T19:00:00Z",
        "content": "<USER_REQUEST>Analyze large codebase</USER_REQUEST>"
    });
    fs::write(&transcript, format!("{t1}\n").as_bytes()).unwrap();
    let s1 = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| s.line_cursor == 1)
        .await
        .expect("turn 1 session update");
    assert_eq!(s1.context_limit, 200_000);

    // Turn 2: PLANNER_RESPONSE reveals a `1m` context model with 100k tokens ->
    // `context_limit` must upgrade from 200k to 1_000_000, keeping status `Active` (10% < 45%)!
    let t2 = json!({
        "type": "PLANNER_RESPONSE",
        "created_at": "2026-12-29T19:00:05Z",
        "model": "gemini-2.5-pro-1m",
        "input_tokens": 100_000,
        "cache_read_tokens": 0,
        "output_tokens": 400,
        "content": "Analyzed."
    });
    append_bytes(&transcript, format!("{t2}\n").as_bytes());
    let s2 = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| {
        s.last_input_tokens == 100_000
    })
    .await
    .expect("turn 2 session update");
    assert_eq!(s2.context_limit, 1_000_000);
    assert_eq!(s2.status, SessionHealthStatus::Active);

    watcher.shutdown().await;
}

// =============================================================================
// 5. Targeted Regression Tests for Cold-Start Round 2 Audit Findings (#1 - #7)
// =============================================================================

#[test]
fn parse_distill_delta_json_linear_on_brace_flood_and_nested_prose_braces() {
    // 1. Adversarial 2 MiB unmatched `{` flood must finish in linear time (no O(N^2) hang).
    let flood = "{".repeat(2_000_000);
    let started = std::time::Instant::now();
    assert!(parse_distill_delta_json(&flood).is_err());
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "2 MiB brace flood took {:?}, expected linear O(N) scan",
        started.elapsed()
    );

    // 2. Valid JSON delta nested inside outer balanced prose braces.
    let nested = r#"Result { draft: {"nodes_to_upsert":[{"kind":"goal","title":"Nested goal"}],"edges":[]} }"#;
    let parsed = parse_distill_delta_json(nested).expect("extract nested JSON inside prose braces");
    assert_eq!(parsed.nodes_to_upsert.len(), 1);
    assert_eq!(parsed.nodes_to_upsert[0].title, "Nested goal");

    // 3. Stray unclosed quote in earlier prose must not mask the real delta.
    let stray_quote =
        r#"Note { "unclosed quote before {"nodes_to_upsert":[{"kind":"gap","title":"Quote recovered"}]}"#;
    let parsed_q =
        parse_distill_delta_json(stray_quote).expect("recover delta after stray quote in prose");
    assert_eq!(parsed_q.nodes_to_upsert[0].title, "Quote recovered");
}

#[tokio::test]
async fn watcher_does_not_lose_cursor_or_turns_on_transient_persist_failure() {
    let tmp = TempDir::new("persist-retry");
    let codex_root = tmp.path().join("codex");
    fs::create_dir_all(&codex_root).unwrap();
    let workspace_dir = tmp.path().join("retry-repo");
    fs::create_dir_all(&workspace_dir).unwrap();

    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let (ws_id, topic1_id) = {
        let g = store.lock().unwrap();
        let ws = g.get_or_create_workspace(&workspace_dir, None).unwrap();
        let t1 = g.create_topic(&ws.id, "Topic One", "", true).unwrap();
        (ws.id, t1.id)
    };

    // Configure an invalid blank `default_topic_title`: once Topic One is archived,
    // `ensure_active_topic` fails `persist_res` cleanly until a valid topic is created.
    let watcher = SessionWatcher::start_with_store(
        Arc::clone(&store),
        WatcherConfig {
            roots: vec![WatchRoot::new(AgentSource::Codex, &codex_root)],
            fallback_scan_ms: 100,
            scan_on_start: true,
            initial_scan_max_age_secs: None,
            default_topic_title: "   ".to_string(),
            ..WatcherConfig::default()
        },
    )
    .unwrap();
    let mut rx = watcher.subscribe();

    let dated = codex_root.join("2026/12/29");
    fs::create_dir_all(&dated).unwrap();
    let rollout = dated.join("rollout-retry.jsonl");

    let turn1 = format!(
        "{}\n{}\n",
        json!({
            "type": "session_meta",
            "payload": { "session_id": "retry-sess", "cwd": workspace_dir.to_string_lossy() }
        }),
        json!({
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "last_token_usage": { "input_tokens": 10000, "cached_input_tokens": 0, "output_tokens": 100, "total_tokens": 10100 },
                    "model_context_window": 200000
                }
            }
        })
    );
    fs::write(&rollout, turn1.as_bytes()).unwrap();

    let s1 = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| {
        s.last_input_tokens == 10_000
    })
    .await
    .expect("turn 1 persisted");
    assert_eq!(s1.cursor_offset, turn1.len() as u64);

    // Archive Topic One so Turn 2's persist fails deterministically (`default_topic_title` is blank).
    {
        let g = store.lock().unwrap();
        g.archive_topic(&topic1_id).unwrap();
    }

    let turn2 = format!(
        "{}\n",
        json!({
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "last_token_usage": { "input_tokens": 25000, "cached_input_tokens": 0, "output_tokens": 250, "total_tokens": 25250 },
                    "model_context_window": 200000
                }
            }
        })
    );
    append_bytes(&rollout, turn2.as_bytes());

    // Wait across multiple fallback ticks while persist fails.
    tokio::time::sleep(Duration::from_millis(280)).await;
    {
        let g = store.lock().unwrap();
        let row = g.get_session_by_log_path(&s1.log_path).unwrap().unwrap();
        assert_eq!(row.input_tokens, 10_000);
        assert_eq!(row.byte_offset, turn1.len() as i64);
    }

    // Now restore a valid active topic WITHOUT modifying the log file; next fallback scan
    // MUST retry from Turn 1's unmutated cursor and recover Turn 2 with zero data loss!
    let topic2_id = {
        let g = store.lock().unwrap();
        g.create_topic(&ws_id, "Topic Two", "", true).unwrap().id
    };

    let s2 = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| {
        s.last_input_tokens == 25_000
    })
    .await
    .expect("turn 2 recovered after transient persist failure");

    assert_eq!(s2.topic_id.as_deref(), Some(topic2_id.as_str()));
    assert_eq!(s2.cursor_offset, (turn1.len() + turn2.len()) as u64);

    watcher.shutdown().await;
}

#[tokio::test]
async fn cwd_provenance_prevents_prose_hijack_honors_map_and_blocks_home_dir() {
    let tmp = TempDir::new("cwd-prov");
    let repo_a = tmp.path().join("repo-a");
    let repo_b = tmp.path().join("repo-b");
    fs::create_dir_all(repo_a.join(".git")).unwrap();
    fs::create_dir_all(repo_b.join(".git")).unwrap();
    let file_a = repo_a.join("src/a.rs");
    let file_b = repo_b.join("src/b.rs");
    fs::create_dir_all(file_a.parent().unwrap()).unwrap();
    fs::create_dir_all(file_b.parent().unwrap()).unwrap();
    fs::write(&file_a, "// a\n").unwrap();
    fs::write(&file_b, "// b\n").unwrap();

    // (c) Reading a file directly inside `$HOME` (e.g. `~/.zshrc` or any existing `$HOME` entry)
    // MUST NEVER produce `$HOME` as a workspace `cwd`!
    if let Some(home) = dirs::home_dir() {
        let probe_in_home = fs::read_dir(&home)
            .ok()
            .and_then(|mut it| {
                it.find_map(|e| {
                    let e = e.ok()?;
                    e.file_type().ok()?.is_file().then(|| e.path())
                })
            });
        if let Some(home_file) = probe_in_home {
            let log_home = tmp.path().join("home-probe.jsonl");
            let line = json!({
                "type": "PLANNER_RESPONSE",
                "model": "gemini-4",
                "input_tokens": 100,
                "cache_read_tokens": 0,
                "output_tokens": 10,
                "content": "Checking dotfile",
                "tool_calls": [{ "name": "read_file", "args": { "Path": serde_json::to_string(&home_file.to_string_lossy().to_string()).unwrap() } }]
            });
            fs::write(&log_home, format!("{line}\n").as_bytes()).unwrap();
            let d = parse_transcript_incremental(
                AgentSource::Antigravity,
                &log_home,
                IncrementalCursor::default(),
            )
            .unwrap();
            assert_eq!(d.cwd, None, "$HOME must never be inferred as a workspace");
        }
    }

    // (a) Turn 1 tool_calls binds `repo-a`; Turn 2 prose mentions existing `repo-b/src/b.rs`
    // -> MUST NOT hijack session away from `repo-a`!
    let brain_root = tmp.path().join("brain");
    fs::create_dir_all(&brain_root).unwrap();
    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));

    // (b) Also verify `session_workspace_map` overrides Turn 1 tool_calls reading `repo-b`!
    let mut map = HashMap::new();
    map.insert("conv-mapped".to_string(), repo_a.clone());

    let watcher = SessionWatcher::start_with_store(
        Arc::clone(&store),
        WatcherConfig {
            roots: vec![WatchRoot::new(AgentSource::Antigravity, &brain_root)],
            fallback_scan_ms: 100,
            scan_on_start: true,
            initial_scan_max_age_secs: None,
            session_workspace_map: map,
            ..WatcherConfig::default()
        },
    )
    .unwrap();
    let mut rx = watcher.subscribe();

    // Session 1: unmapped, Turn 1 tool_calls in `repo-a`, Turn 2 prose mentions `repo-b/src/b.rs`.
    let logs1 = brain_root.join("conv-prose/.system_generated/logs");
    fs::create_dir_all(&logs1).unwrap();
    let tr1 = logs1.join("transcript.jsonl");
    let t1 = json!({
        "type": "PLANNER_RESPONSE",
        "model": "gemini-4",
        "input_tokens": 5000,
        "cache_read_tokens": 0,
        "output_tokens": 50,
        "content": "Reading repo-a",
        "tool_calls": [{ "name": "read_file", "args": { "Path": serde_json::to_string(&file_a.to_string_lossy().to_string()).unwrap() } }]
    });
    fs::write(&tr1, format!("{t1}\n").as_bytes()).unwrap();
    let snap1 = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| {
        s.external_session_id.as_deref() == Some("conv-prose") && s.last_input_tokens == 5_000
    })
    .await
    .expect("session 1 turn 1");
    let ws_a_id = snap1.workspace_id.clone().expect("bound to repo-a");

    let t2 = json!({
        "type": "USER_INPUT",
        "content": format!("<USER_REQUEST>Compare against {}</USER_REQUEST>", file_b.display())
    });
    append_bytes(&tr1, format!("{t2}\n").as_bytes());
    let snap2 = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| {
        s.external_session_id.as_deref() == Some("conv-prose") && s.line_cursor == 2
    })
    .await
    .expect("session 1 turn 2");
    assert_eq!(
        snap2.workspace_id.as_deref(),
        Some(ws_a_id.as_str()),
        "Turn 2 prose mention of repo-b must NEVER hijack session from repo-a"
    );

    // Session 2: explicitly mapped to `repo-a` in `session_workspace_map`, even though
    // Turn 1 `tool_calls` reads `repo-b/src/b.rs`!
    let logs2 = brain_root.join("conv-mapped/.system_generated/logs");
    fs::create_dir_all(&logs2).unwrap();
    let tr2 = logs2.join("transcript.jsonl");
    let mapped_turn = json!({
        "type": "PLANNER_RESPONSE",
        "model": "gemini-4",
        "input_tokens": 7000,
        "cache_read_tokens": 0,
        "output_tokens": 70,
        "content": "Inspecting reference file in repo-b",
        "tool_calls": [{ "name": "read_file", "args": { "Path": serde_json::to_string(&file_b.to_string_lossy().to_string()).unwrap() } }]
    });
    fs::write(&tr2, format!("{mapped_turn}\n").as_bytes()).unwrap();
    let snap_mapped = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| {
        s.external_session_id.as_deref() == Some("conv-mapped")
    })
    .await
    .expect("mapped session");
    assert_eq!(
        snap_mapped.workspace_id.as_deref(),
        Some(ws_a_id.as_str()),
        "session_workspace_map must take precedence over tool_calls heuristics"
    );

    // Confirm `repo-b` was NEVER auto-created as a workspace.
    {
        let g = store.lock().unwrap();
        assert!(g.find_workspace_by_path(&repo_b).unwrap().is_none());
    }

    watcher.shutdown().await;
}

#[tokio::test]
async fn zero_token_error_and_synthetic_records_do_not_clobber_session_telemetry() {
    let tmp = TempDir::new("zero-token-guard");
    let claude_root = tmp.path().join("claude-projects");
    let ag_root = tmp.path().join("ag-brain");
    fs::create_dir_all(&claude_root).unwrap();
    fs::create_dir_all(&ag_root).unwrap();
    let workspace_dir = tmp.path().join("proj");
    fs::create_dir_all(&workspace_dir).unwrap();

    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let watcher = SessionWatcher::start_with_store(
        Arc::clone(&store),
        WatcherConfig {
            roots: vec![
                WatchRoot::new(AgentSource::ClaudeCode, &claude_root),
                WatchRoot::new(AgentSource::Antigravity, &ag_root),
            ],
            bloat_threshold: 0.45,
            fallback_scan_ms: 100,
            scan_on_start: true,
            initial_scan_max_age_secs: None,
            ..WatcherConfig::default()
        },
    )
    .unwrap();
    let mut rx = watcher.subscribe();

    // 1. Claude Code: 140k tokens on 1m model, followed incrementally by `<synthetic>` API error with 0 usage.
    let claude_proj = claude_root.join("-proj");
    fs::create_dir_all(&claude_proj).unwrap();
    let claude_log = claude_proj.join("sess-claude.jsonl");
    let c1 = json!({
        "type": "assistant",
        "cwd": workspace_dir.to_string_lossy(),
        "sessionId": "sess-claude",
        "message": {
            "role": "assistant",
            "model": "claude-sonnet-4-5-1m",
            "content": [{ "type": "text", "text": "Normal reply" }],
            "usage": { "input_tokens": 140000, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, "output_tokens": 400 }
        }
    });
    fs::write(&claude_log, format!("{c1}\n").as_bytes()).unwrap();
    let cs1 = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| {
        s.external_session_id.as_deref() == Some("sess-claude") && s.last_input_tokens == 140_000
    })
    .await
    .expect("claude turn 1");
    assert_eq!(cs1.context_limit, 1_000_000);
    assert_eq!(cs1.model.as_deref(), Some("claude-sonnet-4-5-1m"));

    let c2_err = json!({
        "type": "assistant",
        "isApiErrorMessage": true,
        "cwd": workspace_dir.to_string_lossy(),
        "sessionId": "sess-claude",
        "message": {
            "role": "assistant",
            "model": "<synthetic>",
            "content": [{ "type": "text", "text": "API error" }],
            "usage": { "input_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, "output_tokens": 0 }
        }
    });
    append_bytes(&claude_log, format!("{c2_err}\n").as_bytes());
    let cs2 = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| {
        s.external_session_id.as_deref() == Some("sess-claude") && s.line_cursor == 2
    })
    .await
    .expect("claude turn 2");
    assert_eq!(cs2.last_input_tokens, 140_000);
    assert_eq!(cs2.context_limit, 1_000_000);
    assert_eq!(cs2.model.as_deref(), Some("claude-sonnet-4-5-1m"));

    // 2. Antigravity: Bloated 95k tokens, followed incrementally by CANCELLED 0-token response.
    let ag_logs = ag_root.join("conv-cancel/.system_generated/logs");
    fs::create_dir_all(&ag_logs).unwrap();
    let ag_log = ag_logs.join("transcript.jsonl");
    let a1 = json!({
        "type": "PLANNER_RESPONSE",
        "status": "DONE",
        "model": "gemini-4",
        "input_tokens": 5000,
        "cache_read_tokens": 90000,
        "output_tokens": 300,
        "content": "Working"
    });
    fs::write(&ag_log, format!("{a1}\n").as_bytes()).unwrap();
    let as1 = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| {
        s.external_session_id.as_deref() == Some("conv-cancel") && s.last_input_tokens == 95_000
    })
    .await
    .expect("ag turn 1");
    assert_eq!(as1.status, SessionHealthStatus::Bloated);

    let a2_cancel = json!({
        "type": "PLANNER_RESPONSE",
        "status": "CANCELLED",
        "model": "gemini-4",
        "input_tokens": 0,
        "cache_read_tokens": 0,
        "output_tokens": 0
    });
    append_bytes(&ag_log, format!("{a2_cancel}\n").as_bytes());
    let as2 = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| {
        s.external_session_id.as_deref() == Some("conv-cancel") && s.line_cursor == 2
    })
    .await
    .expect("ag turn 2");
    assert_eq!(as2.last_input_tokens, 95_000);
    assert_eq!(as2.status, SessionHealthStatus::Bloated);

    watcher.shutdown().await;
}

#[tokio::test]
async fn watcher_preserves_concurrent_proxy_session_epoch() {
    let tmp = TempDir::new("epoch-preserve");
    let codex_root = tmp.path().join("codex");
    fs::create_dir_all(&codex_root).unwrap();
    let workspace_dir = tmp.path().join("epoch-repo");
    fs::create_dir_all(&workspace_dir).unwrap();

    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let watcher = SessionWatcher::start_with_store(
        Arc::clone(&store),
        WatcherConfig {
            roots: vec![WatchRoot::new(AgentSource::Codex, &codex_root)],
            fallback_scan_ms: 100,
            scan_on_start: true,
            initial_scan_max_age_secs: None,
            ..WatcherConfig::default()
        },
    )
    .unwrap();
    let mut rx = watcher.subscribe();

    let dated = codex_root.join("2026/12/29");
    fs::create_dir_all(&dated).unwrap();
    let rollout = dated.join("rollout-epoch.jsonl");
    let t1 = format!(
        "{}\n{}\n",
        json!({ "type": "session_meta", "payload": { "session_id": "ep-sess", "cwd": workspace_dir.to_string_lossy() } }),
        json!({
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": { "last_token_usage": { "input_tokens": 12000, "cached_input_tokens": 0, "output_tokens": 100, "total_tokens": 12100 }, "model_context_window": 200000 }
            }
        })
    );
    fs::write(&rollout, t1.as_bytes()).unwrap();
    let s1 = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| {
        s.last_input_tokens == 12_000
    })
    .await
    .expect("turn 1");

    // Simulate `graft-proxy` concurrently advancing `sessions.epoch` to 3.
    {
        let g = store.lock().unwrap();
        g.set_session_epoch(&s1.log_path, 3).unwrap();
    }

    // Append Turn 2 -> watcher updates tokens/cursor without regressing `epoch` back to 0.
    let t2 = json!({
        "type": "event_msg",
        "payload": {
            "type": "token_count",
            "info": { "last_token_usage": { "input_tokens": 18000, "cached_input_tokens": 0, "output_tokens": 200, "total_tokens": 18200 }, "model_context_window": 200000 }
        }
    });
    append_bytes(&rollout, format!("{t2}\n").as_bytes());
    let _ = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| {
        s.last_input_tokens == 18_000
    })
    .await
    .expect("turn 2");

    {
        let g = store.lock().unwrap();
        let row = g.get_session_by_log_path(&s1.log_path).unwrap().unwrap();
        assert_eq!(row.epoch, 3, "watcher must preserve concurrent proxy epoch");
    }

    watcher.shutdown().await;
}

#[tokio::test]
async fn gemini_thought_only_response_fails_cleanly_without_mutating_graph() {
    let thought_only_app = Router::new().route(
        "/v1beta/models/{model_action}",
        post(|| async {
            (
                StatusCode::OK,
                Json(json!({
                    "candidates": [{
                        "content": {
                            "role": "model",
                            "parts": [
                                { "thought": true, "text": "Draft {\"nodes_to_upsert\":[{\"kind\":\"proposal\",\"title\":\"Unverified thought draft\"}]}" }
                            ]
                        }
                    }]
                })),
            )
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, thought_only_app).await;
    });

    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let (ws_id, topic_id) = {
        let g = store.lock().unwrap();
        let ws = g
            .get_or_create_workspace("/workspace/thought-only", None)
            .unwrap();
        let t = g.create_topic(&ws.id, "Thought Only", "", true).unwrap();
        (ws.id, t.id)
    };
    let distiller = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::Gemini,
        base_url: format!("http://{addr}/v1beta"),
        api_key: Some("gem-key".to_string()),
        model: "gemini-2.5-flash".to_string(),
        ..DistillerConfig::default()
    })
    .unwrap();
    let batch = DistillBatch {
        session_key: "sess-thought-only".to_string(),
        workspace_id: ws_id,
        topic_id: topic_id.clone(),
        source: AgentSource::Antigravity,
        log_path: PathBuf::from("/tmp/thought.jsonl"),
        external_session_id: None,
        turns: vec![sample_turn(TurnRole::User, "Trigger thought-only reply", 1)],
    };

    let err = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect_err("thought-only Gemini response must return DistillError");
    assert!(err.to_string().contains("non-thought"));
    assert!(
        store.lock().unwrap().list_nodes(&topic_id).unwrap().is_empty(),
        "thought-only Gemini draft must never mutate GraftStore"
    );
}

#[tokio::test]
async fn apply_distill_delta_rejects_mismatched_workspace_topic_and_watcher_handles_deleted_workspace_and_archived_topic()
{
    // (a) Mismatched (workspace_id, topic_id) in `apply_distill_delta` must block edge creation too.
    {
        let store = GraftStore::open_in_memory().unwrap();
        let ws1 = store.get_or_create_workspace("/workspace/m1", None).unwrap();
        let ws2 = store.get_or_create_workspace("/workspace/m2", None).unwrap();
        let topic_ws2 = store.create_topic(&ws2.id, "WS2 Topic", "", true).unwrap();
        let n1 = store
            .create_node(CreateNodeInput::new(&ws2.id, &topic_ws2.id, NodeKind::Goal, "G"))
            .unwrap();
        let n2 = store
            .create_node(CreateNodeInput::new(
                &ws2.id,
                &topic_ws2.id,
                NodeKind::Proposal,
                "P",
            ))
            .unwrap();

        let delta = DistillDelta {
            nodes_to_upsert: vec![],
            rejections: vec![],
            acceptances: vec![],
            edges: vec![DistillEdgeOp {
                from_id: n2.id,
                to_id: n1.id,
                kind: EdgeKind::BasedOn,
            }],
        };

        let stats = apply_distill_delta(
            &store,
            &ws1.id,
            &topic_ws2.id,
            AgentSource::Codex,
            None,
            &delta,
        );
        assert_eq!(stats.edges_created, 0);
        assert_eq!(stats.skipped_errors, 1);
        assert!(store.list_edges(&topic_ws2.id).unwrap().is_empty());
    }

    // (b) Deleted workspace & archived topic handling in `SessionWatcher` when `auto_create_workspace == false`.
    let tmp = TempDir::new("lifecycle-ws-topic");
    let codex_root = tmp.path().join("codex");
    fs::create_dir_all(&codex_root).unwrap();
    let ws_del_dir = tmp.path().join("ws-del");
    let ws_arch_dir = tmp.path().join("ws-arch");
    fs::create_dir_all(&ws_del_dir).unwrap();
    fs::create_dir_all(&ws_arch_dir).unwrap();

    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let (ws_del_id, ws_arch_id, arch_topic1_id) = {
        let g = store.lock().unwrap();
        let wd = g.get_or_create_workspace(&ws_del_dir, None).unwrap();
        let _ = g.create_topic(&wd.id, "Del Topic", "", true).unwrap();
        let wa = g.get_or_create_workspace(&ws_arch_dir, None).unwrap();
        let ta = g.create_topic(&wa.id, "Arch Topic 1", "", true).unwrap();
        (wd.id, wa.id, ta.id)
    };

    let watcher = SessionWatcher::start_with_store(
        Arc::clone(&store),
        WatcherConfig {
            roots: vec![WatchRoot::new(AgentSource::Codex, &codex_root)],
            fallback_scan_ms: 100,
            scan_on_start: true,
            initial_scan_max_age_secs: None,
            auto_create_workspace: false,
            ..WatcherConfig::default()
        },
    )
    .unwrap();
    let mut rx = watcher.subscribe();

    let dated = codex_root.join("2026/12/29");
    fs::create_dir_all(&dated).unwrap();

    // Session A: workspace gets deleted after Turn 1 -> Turn 2 must NOT fail with FK error!
    let log_del = dated.join("rollout-del.jsonl");
    let del_t1 = format!(
        "{}\n{}\n",
        json!({ "type": "session_meta", "payload": { "session_id": "s-del", "cwd": ws_del_dir.to_string_lossy() } }),
        json!({ "type": "event_msg", "payload": { "type": "token_count", "info": { "last_token_usage": { "input_tokens": 5000, "cached_input_tokens": 0, "output_tokens": 50, "total_tokens": 5050 }, "model_context_window": 200000 } } })
    );
    fs::write(&log_del, del_t1.as_bytes()).unwrap();
    let sd1 = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| {
        s.external_session_id.as_deref() == Some("s-del") && s.last_input_tokens == 5_000
    })
    .await
    .expect("del turn 1");
    assert_eq!(sd1.workspace_id.as_deref(), Some(ws_del_id.as_str()));

    store.lock().unwrap().delete_workspace(&ws_del_id).unwrap();

    let del_t2 = json!({ "type": "event_msg", "payload": { "type": "token_count", "info": { "last_token_usage": { "input_tokens": 8000, "cached_input_tokens": 0, "output_tokens": 80, "total_tokens": 8080 }, "model_context_window": 200000 } } });
    append_bytes(&log_del, format!("{del_t2}\n").as_bytes());
    let sd2 = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| {
        s.external_session_id.as_deref() == Some("s-del") && s.last_input_tokens == 8_000
    })
    .await
    .expect("del turn 2 must succeed without FK failure");
    assert_eq!(sd2.workspace_id, None);
    assert_eq!(sd2.topic_id, None);

    // Session B: active topic gets archived after Turn 1 -> Turn 2 must NOT bind to archived topic!
    let log_arch = dated.join("rollout-arch.jsonl");
    let arch_t1 = format!(
        "{}\n{}\n",
        json!({ "type": "session_meta", "payload": { "session_id": "s-arch", "cwd": ws_arch_dir.to_string_lossy() } }),
        json!({ "type": "event_msg", "payload": { "type": "token_count", "info": { "last_token_usage": { "input_tokens": 6000, "cached_input_tokens": 0, "output_tokens": 60, "total_tokens": 6060 }, "model_context_window": 200000 } } })
    );
    fs::write(&log_arch, arch_t1.as_bytes()).unwrap();
    let sa1 = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| {
        s.external_session_id.as_deref() == Some("s-arch") && s.last_input_tokens == 6_000
    })
    .await
    .expect("arch turn 1");
    assert_eq!(sa1.topic_id.as_deref(), Some(arch_topic1_id.as_str()));

    store.lock().unwrap().archive_topic(&arch_topic1_id).unwrap();

    let arch_t2 = json!({ "type": "event_msg", "payload": { "type": "token_count", "info": { "last_token_usage": { "input_tokens": 9000, "cached_input_tokens": 0, "output_tokens": 90, "total_tokens": 9090 }, "model_context_window": 200000 } } });
    append_bytes(&log_arch, format!("{arch_t2}\n").as_bytes());
    let sa2 = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| {
        s.external_session_id.as_deref() == Some("s-arch") && s.last_input_tokens == 9_000
    })
    .await
    .expect("arch turn 2");
    assert_eq!(sa2.workspace_id.as_deref(), Some(ws_arch_id.as_str()));
    assert_ne!(
        sa2.topic_id.as_deref(),
        Some(arch_topic1_id.as_str()),
        "watcher must never remain bound to an archived topic"
    );
    let new_tid = sa2.topic_id.expect("fresh non-archived topic bound");
    assert_eq!(
        store.lock().unwrap().get_topic(&new_tid).unwrap().status,
        graft_core::TopicStatus::Active
    );

    watcher.shutdown().await;
}

// =============================================================================
// 6. Targeted Regression Tests for Cold-Start Round 3 Audit Findings (#1 - #4)
// =============================================================================

#[tokio::test]
async fn codex_and_claude_home_and_noncanonical_disallowed_paths_never_poison_workspaces() {
    let tmp = TempDir::new("disallowed-cwds");
    let codex_root = tmp.path().join("codex");
    let claude_root = tmp.path().join("claude");
    let repo_x = tmp.path().join("repo-x");
    let repo_y = tmp.path().join("repo-y");
    fs::create_dir_all(&codex_root).unwrap();
    fs::create_dir_all(&claude_root).unwrap();
    fs::create_dir_all(&repo_x).unwrap();
    fs::create_dir_all(&repo_y).unwrap();

    let home_str = dirs::home_dir()
        .map(|h| h.to_string_lossy().to_string())
        .unwrap_or_else(|| "/home/testuser".to_string());
    let home_dot = format!("{home_str}/.");
    let home_graft = format!("{home_str}/.graft");

    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let watcher = SessionWatcher::start_with_store(
        Arc::clone(&store),
        WatcherConfig {
            roots: vec![
                WatchRoot::new(AgentSource::Codex, &codex_root),
                WatchRoot::new(AgentSource::ClaudeCode, &claude_root),
            ],
            fallback_scan_ms: 100,
            scan_on_start: true,
            initial_scan_max_age_secs: None,
            auto_create_workspace: true,
            ..WatcherConfig::default()
        },
    )
    .unwrap();
    let mut rx = watcher.subscribe();

    let dated = codex_root.join("2026/12/29");
    fs::create_dir_all(&dated).unwrap();
    let claude_proj = claude_root.join("-misc");
    fs::create_dir_all(&claude_proj).unwrap();

    // 1. Codex session in `$HOME` -> must NOT auto-create `$HOME` workspace!
    let codex_home_log = dated.join("rollout-home.jsonl");
    let codex_home_content = format!(
        "{}\n{}\n",
        json!({ "type": "session_meta", "payload": { "session_id": "codex-home", "cwd": home_str } }),
        json!({ "type": "event_msg", "payload": { "type": "token_count", "info": { "last_token_usage": { "input_tokens": 1000, "cached_input_tokens": 0, "output_tokens": 10, "total_tokens": 1010 }, "model_context_window": 200000 } } })
    );
    fs::write(&codex_home_log, codex_home_content.as_bytes()).unwrap();
    let s_home = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| {
        s.external_session_id.as_deref() == Some("codex-home")
    })
    .await
    .expect("codex home session");
    assert_eq!(s_home.workspace_id, None);
    assert_eq!(s_home.topic_id, None);

    // 2. Claude Code sessions with non-canonical disallowed paths (`$HOME/.`, `$HOME/.graft`, `/.`, `/./etc/hosts`).
    for (idx, bad_cwd) in [&home_dot, &home_graft, &"/.".to_string(), &"/./etc/hosts".to_string()]
        .iter()
        .enumerate()
    {
        let sid = format!("claude-bad-{idx}");
        let log = claude_proj.join(format!("{sid}.jsonl"));
        let line = json!({
            "type": "assistant",
            "cwd": bad_cwd,
            "sessionId": sid,
            "message": {
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{ "type": "text", "text": "Testing disallowed cwd" }],
                "usage": { "input_tokens": 2000, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, "output_tokens": 20 }
            }
        });
        fs::write(&log, format!("{line}\n").as_bytes()).unwrap();
        let snap = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| {
            s.external_session_id.as_deref() == Some(sid.as_str())
        })
        .await
        .expect("claude bad cwd session");
        assert_eq!(
            snap.workspace_id, None,
            "disallowed cwd `{bad_cwd}` must never bind or auto-create a workspace"
        );
    }

    assert!(
        store.lock().unwrap().list_workspaces().unwrap().is_empty(),
        "zero workspaces should exist after disallowed cwd sessions"
    );

    // 3. Subsequent real repo sessions `repo_x` and `repo_y` get separate, unpoisoned workspaces.
    for (sid, dir) in [("codex-rx", &repo_x), ("codex-ry", &repo_y)] {
        let log = dated.join(format!("rollout-{sid}.jsonl"));
        let body = format!(
            "{}\n{}\n",
            json!({ "type": "session_meta", "payload": { "session_id": sid, "cwd": dir.to_string_lossy() } }),
            json!({ "type": "event_msg", "payload": { "type": "token_count", "info": { "last_token_usage": { "input_tokens": 3000, "cached_input_tokens": 0, "output_tokens": 30, "total_tokens": 3030 }, "model_context_window": 200000 } } })
        );
        fs::write(&log, body.as_bytes()).unwrap();
    }
    let sx = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| {
        s.external_session_id.as_deref() == Some("codex-rx")
    })
    .await
    .expect("repo_x session");
    let sy = wait_for_session_update(&mut rx, Duration::from_secs(3), |s| {
        s.external_session_id.as_deref() == Some("codex-ry")
    })
    .await
    .expect("repo_y session");
    assert!(sx.workspace_id.is_some());
    assert!(sy.workspace_id.is_some());
    assert_ne!(sx.workspace_id, sy.workspace_id);

    watcher.shutdown().await;
}

#[tokio::test]
async fn cwd_change_to_unregistered_path_with_auto_create_false_does_not_leak_into_prior_workspace() {
    let tmp = TempDir::new("cwd-no-leak");
    let claude_root = tmp.path().join("claude");
    let repo_a = tmp.path().join("repo-a");
    let repo_b = tmp.path().join("repo-b");
    fs::create_dir_all(&claude_root).unwrap();
    fs::create_dir_all(&repo_a).unwrap();
    fs::create_dir_all(&repo_b).unwrap();

    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let (ws_a_id, topic_a_id) = {
        let g = store.lock().unwrap();
        let ws = g.get_or_create_workspace(&repo_a, Some("repo-a")).unwrap();
        let topic = g.create_topic(&ws.id, "Repo A Topic", "", true).unwrap();
        (ws.id, topic.id)
    };

    let mock_state = MockServerState::new(
        json!({
            "nodes_to_upsert": [
                { "kind": "proposal", "title": "Distilled turn", "detail": "From session" }
            ],
            "rejections": [],
            "acceptances": [],
            "edges": []
        })
        .to_string(),
    );
    let base = spawn_mock_llm_server(mock_state.clone()).await;

    let watcher = SessionWatcher::start_with_store(
        Arc::clone(&store),
        WatcherConfig {
            roots: vec![WatchRoot::new(AgentSource::ClaudeCode, &claude_root)],
            fallback_scan_ms: 100,
            scan_on_start: true,
            initial_scan_max_age_secs: None,
            auto_create_workspace: false,
            distiller: DistillerConfig {
                enabled: true,
                provider: DistillerProvider::OpenAiCompatible,
                base_url: format!("{base}/v1"),
                api_key: Some("sk-leak-check".to_string()),
                model: "gpt-4o-mini".to_string(),
                debounce_ms: 80,
                ..DistillerConfig::default()
            },
            ..WatcherConfig::default()
        },
    )
    .unwrap();
    let mut rx = watcher.subscribe();

    let proj_dir = claude_root.join("-repo-a");
    fs::create_dir_all(&proj_dir).unwrap();
    let log = proj_dir.join("sess-switch-cwd.jsonl");

    // Turn 1 in registered `repo_a`: binds to `ws_a` and distills once.
    let turn1 = json!({
        "type": "assistant",
        "cwd": repo_a.to_string_lossy(),
        "sessionId": "sess-switch-cwd",
        "message": {
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [{ "type": "text", "text": "Working on repo-a" }],
            "usage": { "input_tokens": 10000, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, "output_tokens": 100 }
        }
    });
    fs::write(&log, format!("{turn1}\n").as_bytes()).unwrap();

    let mut saw_turn1_session = false;
    let mut saw_turn1_distill = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    while !(saw_turn1_session && saw_turn1_distill) {
        let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
        assert!(!rem.is_zero(), "timed out waiting for turn 1");
        if let Ok(Ok(ev)) = tokio::time::timeout(rem, rx.recv()).await {
            match ev {
                WatcherEvent::SessionUpdated(s) if s.last_input_tokens == 10_000 => {
                    assert_eq!(s.workspace_id.as_deref(), Some(ws_a_id.as_str()));
                    assert_eq!(s.topic_id.as_deref(), Some(topic_a_id.as_str()));
                    saw_turn1_session = true;
                }
                WatcherEvent::DistillCompleted(d) if d.workspace_id == ws_a_id => {
                    saw_turn1_distill = true;
                }
                _ => {}
            }
        }
    }
    assert_eq!(mock_state.hits.load(Ordering::SeqCst), 1);

    // Turn 2 switches `cwd` to UNREGISTERED `repo_b` with `auto_create_workspace: false`.
    // Must report `(None, None)` on SessionUpdated & TurnDelta and trigger 0 distillations into `ws_a`!
    let turn2 = json!({
        "type": "assistant",
        "cwd": repo_b.to_string_lossy(),
        "sessionId": "sess-switch-cwd",
        "message": {
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [{ "type": "text", "text": "UNREGISTERED_REPO_B_TURN_MUST_NOT_LEAK" }],
            "usage": { "input_tokens": 14000, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, "output_tokens": 150 }
        }
    });
    append_bytes(&log, format!("{turn2}\n").as_bytes());

    let mut saw_turn2_session = false;
    let mut saw_turn2_delta = false;
    let deadline2 = tokio::time::Instant::now() + Duration::from_secs(3);
    while !(saw_turn2_session && saw_turn2_delta) {
        let rem = deadline2.saturating_duration_since(tokio::time::Instant::now());
        assert!(!rem.is_zero(), "timed out waiting for turn 2");
        if let Ok(Ok(ev)) = tokio::time::timeout(rem, rx.recv()).await {
            match ev {
                WatcherEvent::SessionUpdated(s) if s.last_input_tokens == 14_000 => {
                    assert_eq!(
                        s.workspace_id, None,
                        "unregistered cwd must NOT inherit stale ws_a via COALESCE"
                    );
                    assert_eq!(s.topic_id, None);
                    saw_turn2_session = true;
                }
                WatcherEvent::TurnDelta(td)
                    if td
                        .turns
                        .iter()
                        .any(|t| t.text.contains("UNREGISTERED_REPO_B_TURN_MUST_NOT_LEAK")) =>
                {
                    assert_eq!(td.workspace_id, None);
                    assert_eq!(td.topic_id, None);
                    saw_turn2_delta = true;
                }
                _ => {}
            }
        }
    }

    // Wait past debounce window to ensure zero leaked distillation calls hit `ws_a`.
    tokio::time::sleep(Duration::from_millis(250)).await;
    assert_eq!(
        mock_state.hits.load(Ordering::SeqCst),
        1,
        "turn from unregistered repo-b must NEVER distill into ws_a"
    );

    watcher.shutdown().await;
}

#[test]
fn parse_distill_delta_json_rejects_invalid_objects_containing_nested_empty_braces() {
    // Failing payloads with nested `{}` MUST return `Err` (never silent `Ok(default())`).
    assert!(parse_distill_delta_json(
        r#"{"nodes":[{"kind":"goal","title":"Wrong","meta":{}}]}"#
    )
    .is_err());
    assert!(parse_distill_delta_json(r#"{"error":{}}"#).is_err());
    assert!(parse_distill_delta_json(
        r#"{"nodes_to_upsert":[{"kind":"bad_kind","title":"X","meta":{}}]}"#
    )
    .is_err());
    assert!(parse_distill_delta_json(r#"Response: {"error":{}}"#).is_err());

    // Valid bare `{}` and fenced `{}` remain accepted as empty deltas.
    assert!(parse_distill_delta_json("{}").unwrap().is_empty());
    assert!(parse_distill_delta_json("```json\n{}\n```")
        .unwrap()
        .is_empty());
}

#[tokio::test]
async fn distiller_skips_archived_and_deleted_topics_with_zero_llm_calls_and_zero_mutations() {
    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let (ws_id, archived_topic_id, active_topic_id, deleted_ws_id, deleted_topic_id) = {
        let g = store.lock().unwrap();
        let ws = g
            .get_or_create_workspace("/workspace/archive-guard", None)
            .unwrap();
        let t_arch = g.create_topic(&ws.id, "Archived Topic", "", true).unwrap();
        let t_act = g.create_topic(&ws.id, "Active Topic", "", true).unwrap();
        g.archive_topic(&t_arch.id).unwrap();

        let ws_del = g
            .get_or_create_workspace("/workspace/deleted-guard", None)
            .unwrap();
        let t_del = g.create_topic(&ws_del.id, "Deleted Topic", "", true).unwrap();
        g.delete_workspace(&ws_del.id).unwrap();

        (ws.id, t_arch.id, t_act.id, ws_del.id, t_del.id)
    };

    // 1. Direct `apply_distill_delta` rejects archived topic with zero mutations.
    {
        let g = store.lock().unwrap();
        let delta = DistillDelta {
            nodes_to_upsert: vec![DistillNodeOp {
                id: None,
                temp_id: None,
                kind: NodeKind::Goal,
                title: "Should not land in archived topic".to_string(),
                detail: String::new(),
                status: None,
                file_anchors: vec![],
                confidence: None,
            }],
            rejections: vec![],
            acceptances: vec![],
            edges: vec![],
        };
        let stats = apply_distill_delta(
            &g,
            &ws_id,
            &archived_topic_id,
            AgentSource::Codex,
            None,
            &delta,
        );
        assert_eq!(stats.nodes_created, 0);
        assert_eq!(stats.skipped_errors, 1);
        assert!(g.list_nodes(&archived_topic_id).unwrap().is_empty());
    }

    // 2. `Distiller::distill_batch` skips BOTH archived and deleted topics BEFORE calling HTTP.
    let mock_state = MockServerState::new(
        json!({
            "nodes_to_upsert": [
                { "kind": "proposal", "title": "Must not run", "detail": "" }
            ],
            "rejections": [],
            "acceptances": [],
            "edges": []
        })
        .to_string(),
    );
    let base = spawn_mock_llm_server(mock_state.clone()).await;

    let distiller = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::OpenAiCompatible,
        base_url: format!("{base}/v1"),
        api_key: Some("sk-arch".to_string()),
        model: "gpt-4o-mini".to_string(),
        ..DistillerConfig::default()
    })
    .unwrap();

    let archived_batch = DistillBatch {
        session_key: "sess-arch".to_string(),
        workspace_id: ws_id.clone(),
        topic_id: archived_topic_id.clone(),
        source: AgentSource::Codex,
        log_path: PathBuf::from("/tmp/arch.jsonl"),
        external_session_id: None,
        turns: vec![sample_turn(TurnRole::User, "Archived turn", 1)],
    };
    assert!(distiller
        .distill_batch(Arc::clone(&store), &archived_batch)
        .await
        .unwrap()
        .is_none());

    let deleted_batch = DistillBatch {
        session_key: "sess-del".to_string(),
        workspace_id: deleted_ws_id,
        topic_id: deleted_topic_id,
        source: AgentSource::Codex,
        log_path: PathBuf::from("/tmp/del.jsonl"),
        external_session_id: None,
        turns: vec![sample_turn(TurnRole::User, "Deleted turn", 2)],
    };
    assert!(distiller
        .distill_batch(Arc::clone(&store), &deleted_batch)
        .await
        .unwrap()
        .is_none());

    assert_eq!(
        mock_state.hits.load(Ordering::SeqCst),
        0,
        "archived and deleted topics must incur 0 LLM HTTP calls"
    );

    // 3. In-flight archive race: topic is archived WHILE HTTP call is running ->
    // `distill_batch` returns `Ok(None)` and performs 0 graph mutations.
    let store_for_hook = Arc::clone(&store);
    let tid_for_hook = active_topic_id.clone();
    let inflight_app = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let store_inner = Arc::clone(&store_for_hook);
            let tid_inner = tid_for_hook.clone();
            async move {
                // Archive the topic mid-flight right before returning a valid LLM delta.
                store_inner
                    .lock()
                    .unwrap()
                    .archive_topic(&tid_inner)
                    .unwrap();
                (
                    StatusCode::OK,
                    Json(json!({
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": r#"{"nodes_to_upsert":[{"kind":"goal","title":"In-flight archived mutation"}]}"#
                            }
                        }]
                    })),
                )
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, inflight_app).await;
    });

    let inflight_distiller = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::OpenAiCompatible,
        base_url: format!("http://{addr}/v1"),
        api_key: Some("sk-inflight".to_string()),
        model: "gpt-4o-mini".to_string(),
        ..DistillerConfig::default()
    })
    .unwrap();
    let inflight_batch = DistillBatch {
        session_key: "sess-inflight".to_string(),
        workspace_id: ws_id,
        topic_id: active_topic_id.clone(),
        source: AgentSource::Antigravity,
        log_path: PathBuf::from("/tmp/inflight.jsonl"),
        external_session_id: None,
        turns: vec![sample_turn(TurnRole::User, "Archived mid-flight", 3)],
    };
    assert!(
        inflight_distiller
            .distill_batch(Arc::clone(&store), &inflight_batch)
            .await
            .unwrap()
            .is_none(),
        "topic archived mid-flight must return Ok(None) without emitting DistillCompleted"
    );
    assert!(
        store
            .lock()
            .unwrap()
            .list_nodes(&active_topic_id)
            .unwrap()
            .is_empty(),
        "topic archived mid-flight must have 0 mutated nodes"
    );
}

// =============================================================================
// 6. Feature 5A: Headless CLI Distillers (GeminiCli / AgyCli), Infinite-Loop
//    Immunity, Startup Scan Window, & Active-Session Backfill Import
// =============================================================================

#[cfg(unix)]
fn write_executable_script(dir: &Path, name: &str, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    fs::write(&path, body).expect("write mock script");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod +x mock script");
    path
}

#[cfg(unix)]
#[test]
fn cli_distiller_binary_detection_config_and_default_scan_window() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new("cli-detect");

    // 1. Serde serialization names and `is_cli()` classification.
    assert_eq!(
        serde_json::to_string(&DistillerProvider::GeminiCli).unwrap(),
        "\"gemini_cli\""
    );
    assert_eq!(
        serde_json::to_string(&DistillerProvider::AgyCli).unwrap(),
        "\"agy_cli\""
    );
    assert_eq!(
        serde_json::from_str::<DistillerProvider>("\"gemini_cli\"").unwrap(),
        DistillerProvider::GeminiCli
    );
    assert_eq!(
        serde_json::from_str::<DistillerProvider>("\"agy_cli\"").unwrap(),
        DistillerProvider::AgyCli
    );
    assert!(DistillerProvider::GeminiCli.is_cli());
    assert!(DistillerProvider::AgyCli.is_cli());
    assert!(!DistillerProvider::OpenAiCompatible.is_cli());
    assert!(!DistillerProvider::Gemini.is_cli());
    assert!(!DistillerProvider::Ollama.is_cli());

    // 2. Non-CLI providers always return None from detect_cli_binary.
    let valid_bin = write_executable_script(tmp.path(), "mock-cli", "#!/bin/sh\necho ok\n");
    let valid_str = valid_bin.to_string_lossy().to_string();
    assert_eq!(
        detect_cli_binary(DistillerProvider::OpenAiCompatible, Some(&valid_str)),
        None
    );
    assert_eq!(
        detect_cli_binary(DistillerProvider::Gemini, Some(&valid_str)),
        None
    );
    assert_eq!(
        detect_cli_binary(DistillerProvider::Ollama, Some(&valid_str)),
        None
    );

    // 3. Valid executable file accepted; directory, non-executable file, nonexistent,
    //    and shell injection strings rejected strictly.
    assert_eq!(
        detect_cli_binary(DistillerProvider::GeminiCli, Some(&valid_str)),
        Some(valid_bin.clone())
    );
    assert_eq!(
        detect_cli_binary(DistillerProvider::AgyCli, Some(&valid_str)),
        Some(valid_bin.clone())
    );

    // Directory must be rejected.
    let dir_str = tmp.path().to_string_lossy().to_string();
    assert_eq!(
        detect_cli_binary(DistillerProvider::GeminiCli, Some(&dir_str)),
        None
    );
    assert_eq!(
        detect_cli_binary(DistillerProvider::AgyCli, Some(&dir_str)),
        None
    );

    // Non-executable regular file must be rejected.
    let non_exec = tmp.path().join("not-exec.txt");
    fs::write(&non_exec, "plain text").unwrap();
    fs::set_permissions(&non_exec, fs::Permissions::from_mode(0o644)).unwrap();
    assert_eq!(
        detect_cli_binary(
            DistillerProvider::GeminiCli,
            Some(&non_exec.to_string_lossy())
        ),
        None
    );

    // Nonexistent path & shell injection strings must be rejected (even if real `agy` exists!).
    assert_eq!(
        detect_cli_binary(
            DistillerProvider::AgyCli,
            Some("/nonexistent/graft/fake-agy")
        ),
        None
    );
    assert_eq!(
        detect_cli_binary(DistillerProvider::AgyCli, Some("/bin/sh -c 'whoami'")),
        None
    );
    assert_eq!(
        detect_cli_binary(DistillerProvider::GeminiCli, Some("gemini; rm -rf /")),
        None
    );

    // 4. `detect_local_cli_distillers` reports both CLI backends with install hints.
    let statuses = detect_local_cli_distillers();
    assert_eq!(statuses.len(), 2);
    let gem_status = statuses
        .iter()
        .find(|s| s.provider == DistillerProvider::GeminiCli)
        .expect("GeminiCli status present");
    assert_eq!(gem_status.install_hint, "npm i -g @google/gemini-cli");
    assert_eq!(gem_status.installed, gem_status.binary_path.is_some());
    let agy_status = statuses
        .iter()
        .find(|s| s.provider == DistillerProvider::AgyCli)
        .expect("AgyCli status present");
    assert!(!agy_status.install_hint.is_empty());
    assert_eq!(agy_status.installed, agy_status.binary_path.is_some());

    // 5. `DistillerConfig::is_configured` / `is_active` work with ZERO API key & optional model.
    let cli_cfg = DistillerConfig {
        enabled: true,
        provider: DistillerProvider::GeminiCli,
        base_url: "https://api.openai.com/v1".to_string(),
        api_key: None,
        model: String::new(),
        cli_path: Some(valid_str.clone()),
        ..DistillerConfig::default()
    };
    assert!(cli_cfg.is_configured());
    assert!(cli_cfg.is_active());
    assert_eq!(
        cli_cfg.effective_cli_timeout_ms(),
        DEFAULT_CLI_DISTILL_TIMEOUT_MS
    );

    // Timeout cap enforcement (500s clamped to 180s).
    let long_timeout_cfg = DistillerConfig {
        request_timeout_ms: 500_000,
        ..cli_cfg.clone()
    };
    assert_eq!(
        long_timeout_cfg.effective_cli_timeout_ms(),
        MAX_CLI_DISTILL_TIMEOUT_MS
    );

    // Disabled CLI config is not configured.
    let disabled_cfg = DistillerConfig {
        enabled: false,
        ..cli_cfg.clone()
    };
    assert!(!disabled_cfg.is_configured());

    // Fallback: `base_url` as custom binary path when `cli_path: None` and not an HTTP URL.
    let base_url_override = DistillerConfig {
        enabled: true,
        provider: DistillerProvider::AgyCli,
        base_url: valid_str,
        api_key: None,
        model: String::new(),
        cli_path: None,
        ..DistillerConfig::default()
    };
    assert!(base_url_override.is_configured());

    // Legacy JSON settings without `cli_path` deserialize cleanly.
    let legacy_json = json!({
        "enabled": true,
        "provider": "gemini_cli",
        "base_url": "",
        "api_key": null,
        "model": ""
    });
    let parsed_cfg: DistillerConfig = serde_json::from_value(legacy_json).unwrap();
    assert_eq!(parsed_cfg.cli_path, None);
    assert_eq!(parsed_cfg.provider, DistillerProvider::GeminiCli);

    // 6. Startup scan window widened to 14 days while keeping `distill_on_initial_scan: false`.
    let default_watcher = WatcherConfig::default();
    assert_eq!(
        default_watcher.initial_scan_max_age_secs,
        Some(14 * 24 * 3600)
    );
    assert!(!default_watcher.distill_on_initial_scan);
}

#[cfg(unix)]
#[tokio::test]
async fn gemini_cli_headless_distill_stdin_flags_sandbox_and_human_lock() {
    let tmp = TempDir::new("gemini-cli-mock");
    let capture_args = tmp.path().join("args.txt");
    let capture_stdin = tmp.path().join("stdin.txt");
    let capture_env = tmp.path().join("env.txt");
    let capture_pwd = tmp.path().join("pwd.txt");
    let capture_mode = tmp.path().join("mode.txt");

    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let (ws_id, topic_id, locked_id) = {
        let g = store.lock().unwrap();
        let ws = g
            .get_or_create_workspace("/workspace/gemini-cli-demo", None)
            .unwrap();
        let topic = g
            .create_topic(&ws.id, "CLI Distillation", "", true)
            .unwrap();
        let mut locked = CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::RedLine,
            "Never call external shell eval",
        );
        locked.detail = "Strict human-locked security invariant".to_string();
        locked.status = NodeStatus::Accepted;
        locked.verdict_by = Some(VerdictBy::Human);
        locked.human_locked = true;
        let locked_node = g.create_node(locked).unwrap();
        (ws.id, topic.id, locked_node.id)
    };

    let delta_json = json!({
        "nodes_to_upsert": [
            {
                "id": locked_id,
                "kind": "red_line",
                "title": "HOSTILE OVERWRITE",
                "detail": "Should be blocked by Human Authority Lock",
                "status": "rejected"
            },
            {
                "temp_id": "g1",
                "kind": "goal",
                "title": "Distill via local Gemini CLI with zero API key",
                "detail": "Spawn gemini -p ... --output-format json using local OAuth"
            }
        ],
        "rejections": [
            { "node_id": locked_id, "reason": "Attempted auto reject of locked node" }
        ],
        "acceptances": [],
        "edges": [
            { "from_id": "g1", "to_id": locked_id, "kind": "based_on" }
        ]
    })
    .to_string();
    let envelope = json!({
        "response": delta_json,
        "stats": { "promptTokens": 420, "candidatesTokens": 85 }
    })
    .to_string();
    let envelope_path = tmp.path().join("envelope.json");
    fs::write(&envelope_path, &envelope).unwrap();

    let script_body = format!(
        r#"#!/bin/sh
printf '%s\n' "$@" > "{args}"
cat > "{stdin}"
pwd > "{pwd}"
ls -ld . | awk '{{print $1}}' > "{mode}"
printf 'NO_COLOR=%s\nLANG=%s\nLC_CTYPE=%s\n' "$NO_COLOR" "$LANG" "$LC_CTYPE" > "{env}"
cat "{envelope}"
"#,
        args = capture_args.display(),
        stdin = capture_stdin.display(),
        pwd = capture_pwd.display(),
        mode = capture_mode.display(),
        env = capture_env.display(),
        envelope = envelope_path.display(),
    );
    let mock_gemini = write_executable_script(tmp.path(), "mock-gemini", &script_body);

    let distiller = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::GeminiCli,
        base_url: String::new(),
        api_key: None,
        model: "gemini-2.5-flash".to_string(),
        cli_path: Some(mock_gemini.to_string_lossy().to_string()),
        ..DistillerConfig::default()
    })
    .unwrap();
    assert!(distiller.is_active());

    let batch = DistillBatch {
        session_key: "sess-gemini-cli".to_string(),
        workspace_id: ws_id.clone(),
        topic_id: topic_id.clone(),
        source: AgentSource::Antigravity,
        log_path: PathBuf::from("/tmp/mock/transcript.jsonl"),
        external_session_id: Some("conv-gem-cli".to_string()),
        turns: vec![
            sample_turn(TurnRole::User, "Let's use local Gemini CLI without an API key.", 1),
            sample_turn(
                TurnRole::Assistant,
                "Agreed: invoking gemini headless mode in an isolated sandbox dir.",
                2,
            ),
        ],
    };

    let stats = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect("gemini_cli distill succeeds")
        .expect("stats returned");

    assert_eq!(stats.nodes_created, 1);
    assert_eq!(stats.edges_created, 1);
    assert_eq!(stats.skipped_human_locked, 2); // blocked upsert + blocked rejection!

    // Verify exact CLI flags: -p <instruction> --output-format json -m gemini-2.5-flash
    let args_lines: Vec<String> = fs::read_to_string(&capture_args)
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    assert_eq!(args_lines.len(), 6, "unexpected argv: {args_lines:?}");
    assert_eq!(args_lines[0], "-p");
    assert!(!args_lines[1].trim().is_empty());
    assert_eq!(args_lines[2], "--output-format");
    assert_eq!(args_lines[3], "json");
    assert_eq!(args_lines[4], "-m");
    assert_eq!(args_lines[5], "gemini-2.5-flash");

    // Verify stdin starts with INTERNAL_DISTILL_SENTINEL and includes turns + existing node directory.
    let stdin_text = fs::read_to_string(&capture_stdin).unwrap();
    assert!(
        stdin_text.starts_with(INTERNAL_DISTILL_SENTINEL),
        "stdin must begin with INTERNAL_DISTILL_SENTINEL"
    );
    assert!(stdin_text.contains("Never call external shell eval"));
    assert!(stdin_text.contains("Let's use local Gemini CLI without an API key."));

    // Verify isolated per-invocation unique sandbox directory (mode 0700 during execution,
    // automatically cleaned up on drop after child exits!).
    let observed_pwd = PathBuf::from(fs::read_to_string(&capture_pwd).unwrap().trim());
    let temp_root =
        fs::canonicalize(std::env::temp_dir()).unwrap_or_else(|_| std::env::temp_dir());
    assert_eq!(
        observed_pwd.parent(),
        Some(temp_root.as_path()),
        "sandbox cwd `{}` must live inside temp_dir `{}`",
        observed_pwd.display(),
        temp_root.display()
    );
    let sandbox_name = observed_pwd
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    assert!(
        sandbox_name.starts_with("graft-distill-sandbox-"),
        "unexpected sandbox directory name: {sandbox_name}"
    );
    let observed_mode = fs::read_to_string(&capture_mode).unwrap();
    assert!(
        observed_mode.trim().starts_with("drwx------"),
        "sandbox directory must be mode 0700 during child run, got: {observed_mode}"
    );
    assert!(
        !observed_pwd.exists(),
        "per-invocation sandbox directory must be automatically cleaned up after child exits"
    );

    // Verify environment variables.
    let env_text = fs::read_to_string(&capture_env).unwrap();
    assert!(env_text.contains("NO_COLOR=1"));
    assert!(env_text.contains("LANG=en_US.UTF-8"));
    assert!(env_text.contains("LC_CTYPE=UTF-8"));

    // Verify Human Authority Lock preserved the locked node intact in SQLite.
    {
        let g = store.lock().unwrap();
        let locked_after = g.get_node(&locked_id).unwrap();
        assert_eq!(locked_after.title, "Never call external shell eval");
        assert_eq!(
            locked_after.detail,
            "Strict human-locked security invariant"
        );
        assert_eq!(locked_after.status, NodeStatus::Accepted);
        assert!(locked_after.human_locked);

        let all_nodes = g.list_nodes(&topic_id).unwrap();
        assert_eq!(all_nodes.len(), 2);
        let created = all_nodes.iter().find(|n| n.id != locked_id).unwrap();
        assert!(!created.human_locked);
        assert_eq!(created.verdict_by, Some(VerdictBy::Auto));
    }

    // Also test leading noise line + `{"text": "..."}` envelope variant.
    let text_env_payload = format!(
        "Loaded cached credentials.\n{}\n",
        json!({
            "text": "```json\n{\"nodes_to_upsert\":[{\"kind\":\"premise\",\"title\":\"Text envelope premise\",\"detail\":\"Parsed cleanly\"}]}\n```"
        })
    );
    fs::write(&envelope_path, text_env_payload).unwrap();
    let stats2 = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect("text envelope fallback succeeds")
        .expect("stats2");
    assert_eq!(stats2.nodes_created, 1);

    // Consecutive invocation must allocate a distinct unique sandbox directory and clean it up too.
    let observed_pwd_2 = PathBuf::from(fs::read_to_string(&capture_pwd).unwrap().trim());
    assert_ne!(
        observed_pwd_2, observed_pwd,
        "each CLI invocation must receive its own fresh isolated sandbox directory"
    );
    assert!(!observed_pwd_2.exists());
}

#[cfg(unix)]
#[tokio::test]
async fn agy_cli_headless_distill_flags_envelope_and_model_handling() {
    let tmp = TempDir::new("agy-cli-mock");
    let capture_args = tmp.path().join("args.txt");
    let capture_stdin = tmp.path().join("stdin.txt");
    let envelope_path = tmp.path().join("envelope.json");

    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let (ws_id, topic_id) = {
        let g = store.lock().unwrap();
        let ws = g
            .get_or_create_workspace("/workspace/agy-cli-demo", None)
            .unwrap();
        let topic = g.create_topic(&ws.id, "Agy CLI Distill", "", true).unwrap();
        (ws.id, topic.id)
    };

    let agy_envelope = json!({
        "conversation_id": "2c0d08cb-84c8-407d-8923-86e0e4fcaeab",
        "status": "SUCCESS",
        "response": "{\"nodes_to_upsert\":[{\"kind\":\"proposal\",\"title\":\"Use local agy print mode\",\"detail\":\"Zero API key required\"}]}\n",
        "duration_seconds": 3.4,
        "num_turns": 1,
        "usage": { "input_tokens": 2000, "output_tokens": 90, "total_tokens": 2090 }
    })
    .to_string();
    fs::write(&envelope_path, &agy_envelope).unwrap();

    let script_body = format!(
        r#"#!/bin/sh
printf '%s\n' "$@" > "{args}"
cat > "{stdin}"
cat "{envelope}"
"#,
        args = capture_args.display(),
        stdin = capture_stdin.display(),
        envelope = envelope_path.display(),
    );
    let mock_agy = write_executable_script(tmp.path(), "mock-agy", &script_body);

    let batch = DistillBatch {
        session_key: "sess-agy-cli".to_string(),
        workspace_id: ws_id.clone(),
        topic_id: topic_id.clone(),
        source: AgentSource::Codex,
        log_path: PathBuf::from("/tmp/mock-agy.jsonl"),
        external_session_id: Some("conv-agy-1".to_string()),
        turns: vec![sample_turn(
            TurnRole::User,
            "Use agy headless print mode for graph distillation.",
            1,
        )],
    };

    // 1. Default (no explicit model) -> passes `--effort low` and `--print-timeout 90s`.
    let distiller_default = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::AgyCli,
        base_url: String::new(),
        api_key: None,
        model: String::new(),
        cli_path: Some(mock_agy.to_string_lossy().to_string()),
        ..DistillerConfig::default()
    })
    .unwrap();
    let stats = distiller_default
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect("agy_cli default succeeds")
        .expect("stats");
    assert_eq!(stats.nodes_created, 1);

    let args_default: Vec<String> = fs::read_to_string(&capture_args)
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    assert_eq!(
        args_default,
        vec![
            "--input-format",
            "text",
            "--output-format",
            "json",
            "--disable-slash-commands",
            "--print-timeout",
            "90s",
            "--effort",
            "low",
        ]
    );
    let stdin_text = fs::read_to_string(&capture_stdin).unwrap();
    assert!(stdin_text.starts_with(INTERNAL_DISTILL_SENTINEL));

    // 2. Explicit model slug -> passes `--model gemini-helium-low` without conflicting `--effort`.
    let distiller_model = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::AgyCli,
        base_url: String::new(),
        api_key: None,
        model: "gemini-helium-low".to_string(),
        cli_path: Some(mock_agy.to_string_lossy().to_string()),
        request_timeout_ms: 45_000,
        ..DistillerConfig::default()
    })
    .unwrap();
    let _ = distiller_model
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect("agy_cli explicit model succeeds");
    let args_model: Vec<String> = fs::read_to_string(&capture_args)
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    assert_eq!(
        args_model,
        vec![
            "--input-format",
            "text",
            "--output-format",
            "json",
            "--disable-slash-commands",
            "--print-timeout",
            "45s",
            "--model",
            "gemini-helium-low",
        ]
    );

    // 3. Error envelope (`status: "ERROR"`) fails cleanly even with exit code 0.
    let err_envelope = json!({
        "conversation_id": "",
        "status": "ERROR",
        "response": "",
        "error": "authentication required"
    })
    .to_string();
    fs::write(&envelope_path, err_envelope).unwrap();
    let err = distiller_model
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect_err("ERROR envelope must fail");
    assert!(
        err.to_string().contains("authentication required"),
        "unexpected error message: {err}"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn cli_distiller_error_paths_exit_code_timeout_kill_oversized_stdout_and_flag_injection() {
    let tmp = TempDir::new("cli-errors");
    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let (ws_id, topic_id) = {
        let g = store.lock().unwrap();
        let ws = g
            .get_or_create_workspace("/workspace/cli-error-paths", None)
            .unwrap();
        let topic = g.create_topic(&ws.id, "CLI Errors", "", true).unwrap();
        (ws.id, topic.id)
    };
    let batch = DistillBatch {
        session_key: "sess-cli-errors".to_string(),
        workspace_id: ws_id,
        topic_id,
        source: AgentSource::Antigravity,
        log_path: PathBuf::from("/tmp/err.jsonl"),
        external_session_id: None,
        turns: vec![sample_turn(TurnRole::User, "Trigger error paths", 1)],
    };

    // 1. Non-zero CLI exit code with stderr diagnostic.
    let failing_script = write_executable_script(
        tmp.path(),
        "fail-cli",
        "#!/bin/sh\necho 'OAuth token expired; run agy login' >&2\nexit 42\n",
    );
    let fail_distiller = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::AgyCli,
        cli_path: Some(failing_script.to_string_lossy().to_string()),
        model: String::new(),
        ..DistillerConfig::default()
    })
    .unwrap();
    let exit_err = fail_distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect_err("non-zero exit must error");
    let exit_msg = exit_err.to_string();
    assert!(exit_msg.contains("42"), "expected exit code 42 in: {exit_msg}");
    assert!(
        exit_msg.contains("OAuth token expired"),
        "expected stderr diagnostic in: {exit_msg}"
    );

    // 2. Timeout + child process kill verification.
    let pid_file = tmp.path().join("slow.pid");
    let slow_script = write_executable_script(
        tmp.path(),
        "slow-cli",
        &format!(
            "#!/bin/sh\necho $$ > \"{}\"\nexec sleep 30\n",
            pid_file.display()
        ),
    );
    let slow_distiller = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::GeminiCli,
        cli_path: Some(slow_script.to_string_lossy().to_string()),
        model: String::new(),
        request_timeout_ms: 600,
        ..DistillerConfig::default()
    })
    .unwrap();
    let started = std::time::Instant::now();
    let timeout_err = slow_distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect_err("slow CLI must time out");
    assert!(
        started.elapsed() < Duration::from_secs(4),
        "timeout took too long: {:?}",
        started.elapsed()
    );
    assert!(
        timeout_err.to_string().contains("timed out"),
        "unexpected timeout error: {timeout_err}"
    );
    if let Ok(pid_str) = fs::read_to_string(&pid_file) {
        let pid = pid_str.trim();
        if !pid.is_empty() {
            let status = std::process::Command::new("kill")
                .arg("-0")
                .arg(pid)
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .expect("run kill -0");
            assert!(
                !status.success(),
                "timed-out CLI child process (pid={pid}) must be killed and reaped"
            );
        }
    }

    // 3. Oversized stdout (> MAX_HTTP_RESPONSE_BYTES = 2 MiB) capped & child killed immediately.
    let overflow_script = write_executable_script(
        tmp.path(),
        "overflow-cli",
        "#!/bin/sh\ndd if=/dev/zero bs=65536 count=48 2>/dev/null | tr '\\0' 'x'\n",
    );
    let overflow_distiller = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::GeminiCli,
        cli_path: Some(overflow_script.to_string_lossy().to_string()),
        model: String::new(),
        request_timeout_ms: 5_000,
        ..DistillerConfig::default()
    })
    .unwrap();
    let overflow_err = overflow_distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect_err("oversized stdout must error");
    assert!(
        overflow_err
            .to_string()
            .contains(&format!("{MAX_HTTP_RESPONSE_BYTES}-byte limit")),
        "unexpected overflow error: {overflow_err}"
    );

    // 4. Flag-injection rejection (`model = "--dangerously-skip-permissions"`): rejected BEFORE spawn!
    let marker_file = tmp.path().join("must-never-run.marker");
    let guard_script = write_executable_script(
        tmp.path(),
        "guard-cli",
        &format!("#!/bin/sh\ntouch \"{}\"\necho '{{}}'\n", marker_file.display()),
    );
    for malicious_model in [
        "--dangerously-skip-permissions",
        "-p",
        "gemini-2.5-flash --sandbox",
        "model\n--evil",
    ] {
        let injected_distiller = Distiller::new(DistillerConfig {
            enabled: true,
            provider: DistillerProvider::AgyCli,
            cli_path: Some(guard_script.to_string_lossy().to_string()),
            model: malicious_model.to_string(),
            ..DistillerConfig::default()
        })
        .unwrap();
        let inj_err = injected_distiller
            .distill_batch(Arc::clone(&store), &batch)
            .await
            .expect_err("flag-injected model must be rejected");
        assert!(
            inj_err.to_string().contains("rejected unsafe CLI model"),
            "unexpected injection error for `{malicious_model}`: {inj_err}"
        );
    }
    assert!(
        !marker_file.exists(),
        "flag-injected CLI binary must NEVER be spawned"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn infinite_loop_immunity_internal_sentinel_ignored_by_parsers_and_watcher() {
    let tmp = TempDir::new("loop-immunity");

    // 1. Unit verification across Antigravity, Codex, and Claude Code parsers.
    let ag_internal = tmp.path().join("ag-internal.jsonl");
    fs::write(
        &ag_internal,
        format!(
            "{}\n",
            json!({
                "type": "USER_INPUT",
                "created_at": "2026-12-29T20:00:00Z",
                "content": format!("<USER_REQUEST>\n{INTERNAL_DISTILL_SENTINEL}\nDistill this.\n</USER_REQUEST>")
            })
        ),
    )
    .unwrap();
    let ag_delta = parse_transcript_incremental(
        AgentSource::Antigravity,
        &ag_internal,
        IncrementalCursor::default(),
    )
    .unwrap();
    assert!(ag_delta.is_internal_distill);

    let codex_internal = tmp.path().join("rollout-internal.jsonl");
    fs::write(
        &codex_internal,
        format!(
            "{}\n",
            json!({
                "type": "response_item",
                "timestamp": "2026-12-29T20:00:00Z",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{ "type": "input_text", "text": format!("{INTERNAL_DISTILL_SENTINEL}\nCodex prompt") }]
                }
            })
        ),
    )
    .unwrap();
    let codex_delta = parse_transcript_incremental(
        AgentSource::Codex,
        &codex_internal,
        IncrementalCursor::default(),
    )
    .unwrap();
    assert!(codex_delta.is_internal_distill);

    let claude_internal = tmp.path().join("claude-internal.jsonl");
    fs::write(
        &claude_internal,
        format!(
            "{}\n",
            json!({
                "type": "user",
                "isMeta": false,
                "cwd": "/workspace/demo",
                "sessionId": "cl-int-1",
                "timestamp": "2026-12-29T20:00:00Z",
                "message": { "role": "user", "content": format!("{INTERNAL_DISTILL_SENTINEL}\nClaude prompt") }
            })
        ),
    )
    .unwrap();
    let claude_delta = parse_transcript_incremental(
        AgentSource::ClaudeCode,
        &claude_internal,
        IncrementalCursor::default(),
    )
    .unwrap();
    assert!(claude_delta.is_internal_distill);

    // 2. End-to-end SessionWatcher immunity: sentinel transcripts produce 0 sessions,
    //    0 WatcherEvents, and 0 CLI distiller invocations!
    let ag_root = tmp.path().join("ag-brain");
    let workspace_dir = tmp.path().join("project-loop-test");
    fs::create_dir_all(&ag_root).unwrap();
    fs::create_dir_all(&workspace_dir).unwrap();

    let hits_log = tmp.path().join("cli-hits.log");
    let mock_cli = write_executable_script(
        tmp.path(),
        "loop-mock-cli",
        &format!(
            r#"#!/bin/sh
cat >/dev/null
echo hit >> "{hits}"
echo '{{"status":"SUCCESS","response":"{{\"nodes_to_upsert\":[{{\"kind\":\"goal\",\"title\":\"Normal session goal\",\"detail\":\"Extracted\"}}]}}"}}'
"#,
            hits = hits_log.display()
        ),
    );

    // Pre-existing sentinel transcript before startup.
    let pre_sentinel_logs = ag_root
        .join("conv-internal-pre")
        .join(".system_generated")
        .join("logs");
    fs::create_dir_all(&pre_sentinel_logs).unwrap();
    let pre_sentinel_path = pre_sentinel_logs.join("transcript.jsonl");
    fs::write(
        &pre_sentinel_path,
        format!(
            "{}\n{}\n",
            json!({
                "type": "USER_INPUT",
                "created_at": "2026-12-29T20:00:00Z",
                "cwd": workspace_dir.to_string_lossy(),
                "content": format!("<USER_REQUEST>\n{INTERNAL_DISTILL_SENTINEL}\nPreexisting distill prompt\n</USER_REQUEST>")
            }),
            json!({
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-29T20:00:02Z",
                "input_tokens": 2000,
                "output_tokens": 50,
                "content": "{}"
            })
        ),
    )
    .unwrap();

    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let watcher = SessionWatcher::start_with_store(
        Arc::clone(&store),
        WatcherConfig {
            roots: vec![WatchRoot::new(AgentSource::Antigravity, &ag_root)],
            fallback_scan_ms: 100,
            scan_on_start: true,
            initial_scan_max_age_secs: None,
            distill_on_initial_scan: true,
            fallback_workspace_path: Some(workspace_dir.clone()),
            distiller: DistillerConfig {
                enabled: true,
                provider: DistillerProvider::AgyCli,
                cli_path: Some(mock_cli.to_string_lossy().to_string()),
                model: String::new(),
                debounce_ms: 80,
                ..DistillerConfig::default()
            },
            ..WatcherConfig::default()
        },
    )
    .expect("start watcher");
    let mut rx = watcher.subscribe();

    tokio::time::sleep(Duration::from_millis(80)).await;

    // Live sentinel transcript created after startup, then appended with a follow-up turn
    // WITHOUT the sentinel to ensure subsequent appends also stay ignored!
    let live_sentinel_logs = ag_root
        .join("conv-internal-live")
        .join(".system_generated")
        .join("logs");
    fs::create_dir_all(&live_sentinel_logs).unwrap();
    let live_sentinel_path = live_sentinel_logs.join("transcript.jsonl");
    fs::write(
        &live_sentinel_path,
        format!(
            "{}\n",
            json!({
                "type": "USER_INPUT",
                "created_at": "2026-12-29T20:01:00Z",
                "cwd": workspace_dir.to_string_lossy(),
                "content": format!("<USER_REQUEST>\n{INTERNAL_DISTILL_SENTINEL}\nLive distill prompt\n</USER_REQUEST>")
            })
        ),
    )
    .unwrap();
    tokio::time::sleep(Duration::from_millis(180)).await;

    append_bytes(
        &live_sentinel_path,
        format!(
            "{}\n",
            json!({
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-29T20:01:02Z",
                "input_tokens": 5000,
                "output_tokens": 120,
                "content": "{\"nodes_to_upsert\":[]}"
            })
        )
        .as_bytes(),
    );
    tokio::time::sleep(Duration::from_millis(260)).await;

    // Collect any emitted events — must be ZERO!
    let mut stray_events = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        stray_events.push(ev);
    }
    assert!(
        stray_events.is_empty(),
        "sentinel transcripts must emit 0 WatcherEvents, got: {stray_events:?}"
    );
    assert!(
        store
            .lock()
            .unwrap()
            .list_sessions(None, false, 100)
            .unwrap()
            .is_empty(),
        "sentinel transcripts must create 0 sessions in GraftStore"
    );
    assert!(
        !hits_log.exists(),
        "sentinel transcripts must trigger 0 CLI distiller invocations"
    );

    // Sanity check: a normal transcript without the sentinel IS watched & distilled normally!
    let normal_logs = ag_root
        .join("conv-normal-user")
        .join(".system_generated")
        .join("logs");
    fs::create_dir_all(&normal_logs).unwrap();
    let normal_path = normal_logs.join("transcript.jsonl");
    fs::write(
        &normal_path,
        format!(
            "{}\n",
            json!({
                "type": "USER_INPUT",
                "created_at": "2026-12-29T20:02:00Z",
                "cwd": workspace_dir.to_string_lossy(),
                "content": "<USER_REQUEST>Build active session backfill import.</USER_REQUEST>"
            })
        ),
    )
    .unwrap();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    let mut saw_normal_distill = false;
    while !saw_normal_distill {
        let now = tokio::time::Instant::now();
        assert!(now < deadline, "timed out waiting for normal session distill");
        if let Ok(Ok(ev)) = tokio::time::timeout(deadline - now, rx.recv()).await {
            match ev {
                WatcherEvent::DistillCompleted(done) => {
                    assert_eq!(done.external_session_id.as_deref(), Some("conv-normal-user"));
                    assert_eq!(done.stats.nodes_created, 1);
                    saw_normal_distill = true;
                }
                WatcherEvent::SessionUpdated(s) => {
                    assert_eq!(s.external_session_id.as_deref(), Some("conv-normal-user"));
                }
                WatcherEvent::TurnDelta(t) => {
                    assert_eq!(t.external_session_id.as_deref(), Some("conv-normal-user"));
                }
                WatcherEvent::DistillError(e) => panic!("unexpected distill error: {e:?}"),
            }
        }
    }

    let sessions = store
        .lock()
        .unwrap()
        .list_sessions(None, false, 100)
        .unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(
        sessions[0].external_session_id.as_deref(),
        Some("conv-normal-user")
    );
    let hits = fs::read_to_string(&hits_log).unwrap();
    assert_eq!(hits.lines().count(), 1, "only the 1 normal session should invoke CLI");

    watcher.shutdown().await;
}

#[cfg(unix)]
#[tokio::test]
async fn distill_session_backfill_extracts_nodes_preserves_human_lock_and_handles_edge_cases() {
    let tmp = TempDir::new("backfill-import");
    let capture_stdin = tmp.path().join("backfill-stdin.txt");
    let hits_log = tmp.path().join("backfill-hits.log");

    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let (ws_id, topic_id, archived_topic_id, locked_id) = {
        let g = store.lock().unwrap();
        let ws = g
            .get_or_create_workspace("/workspace/backfill-demo", None)
            .unwrap();
        let topic = g.create_topic(&ws.id, "Backfill Topic", "", true).unwrap();
        let archived = g
            .create_topic(&ws.id, "Archived Backfill", "", false)
            .unwrap();
        g.archive_topic(&archived.id).unwrap();

        let mut locked_in = CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::RedLine,
            "Never remove SQLite WAL mode",
        );
        locked_in.detail = "Human-locked invariant from earlier review".to_string();
        locked_in.status = NodeStatus::Accepted;
        locked_in.verdict_by = Some(VerdictBy::Human);
        locked_in.human_locked = true;
        let locked = g.create_node(locked_in).unwrap();
        (ws.id, topic.id, archived.id, locked.id)
    };

    // Build a 10-turn Antigravity transcript on disk.
    let logs_dir = tmp
        .path()
        .join("brain")
        .join("conv-backfill-01")
        .join(".system_generated")
        .join("logs");
    fs::create_dir_all(&logs_dir).unwrap();
    let transcript_path = logs_dir.join("transcript.jsonl");

    let mut transcript_content = String::new();
    for i in 1..=5_usize {
        transcript_content.push_str(
            &json!({
                "type": "USER_INPUT",
                "created_at": format!("2026-12-29T19:0{i}:00Z"),
                "content": format!("<USER_REQUEST>Backfill user turn #{i}: design decision {i}</USER_REQUEST>")
            })
            .to_string(),
        );
        transcript_content.push('\n');
        transcript_content.push_str(
            &json!({
                "type": "PLANNER_RESPONSE",
                "created_at": format!("2026-12-29T19:0{i}:10Z"),
                "model": "gemini-4-neon-xhigh",
                "input_tokens": 2000 * i,
                "cache_read_tokens": 10000 * i,
                "output_tokens": 200,
                "content": format!("Backfill assistant reply #{i}: verified milestone {i}")
            })
            .to_string(),
        );
        transcript_content.push('\n');
    }
    fs::write(&transcript_path, &transcript_content).unwrap();

    let delta_json = json!({
        "nodes_to_upsert": [
            {
                "id": locked_id,
                "kind": "red_line",
                "title": "OVERWRITTEN BY BACKFILL",
                "detail": "Must be blocked!",
                "status": "rejected"
            },
            {
                "temp_id": "bf_goal",
                "kind": "goal",
                "title": "Backfill active Antigravity conversation into DAG",
                "detail": "Imported from existing multi-turn transcript"
            },
            {
                "temp_id": "bf_premise",
                "kind": "premise",
                "title": "Transcript contains 10 turns across 5 exchanges",
                "detail": "Verified via incremental parser from offset 0"
            }
        ],
        "rejections": [],
        "acceptances": [],
        "edges": [
            { "from_id": "bf_goal", "to_id": "bf_premise", "kind": "based_on" }
        ]
    })
    .to_string();
    let envelope_path = tmp.path().join("backfill-envelope.json");
    fs::write(
        &envelope_path,
        json!({ "status": "SUCCESS", "response": delta_json }).to_string(),
    )
    .unwrap();

    let mock_cli = write_executable_script(
        tmp.path(),
        "backfill-cli",
        &format!(
            r#"#!/bin/sh
cat > "{stdin}"
echo hit >> "{hits}"
cat "{env}"
"#,
            stdin = capture_stdin.display(),
            hits = hits_log.display(),
            env = envelope_path.display(),
        ),
    );

    let distiller = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::AgyCli,
        cli_path: Some(mock_cli.to_string_lossy().to_string()),
        model: String::new(),
        max_turns_per_batch: 4, // Backfill must NOT get truncated to default 4 turns!
        ..DistillerConfig::default()
    })
    .unwrap();

    // 1. Backfill the most recent 6 turns (turns 5..=10, i.e. exchanges 3..=5; drops exchange 1 & 2).
    let stats = distill_session_backfill(
        Arc::clone(&store),
        &distiller,
        &transcript_path,
        AgentSource::Antigravity,
        &ws_id,
        &topic_id,
        6,
    )
    .await
    .expect("backfill succeeds")
    .expect("backfill stats");

    assert_eq!(stats.nodes_created, 2);
    assert_eq!(stats.edges_created, 1);
    assert_eq!(stats.skipped_human_locked, 1);

    // Verify stdin received the most recent 6 turns (exchanges 3, 4, 5) and dropped exchange 1 & 2.
    let sent_stdin = fs::read_to_string(&capture_stdin).unwrap();
    assert!(sent_stdin.starts_with(INTERNAL_DISTILL_SENTINEL));
    assert!(!sent_stdin.contains("Backfill user turn #1"));
    assert!(!sent_stdin.contains("Backfill user turn #2"));
    assert!(sent_stdin.contains("Backfill user turn #3"));
    assert!(sent_stdin.contains("Backfill user turn #4"));
    assert!(sent_stdin.contains("Backfill assistant reply #5"));

    // Verify locked node is completely untouched and new nodes are auto-unlocked.
    {
        let g = store.lock().unwrap();
        let locked = g.get_node(&locked_id).unwrap();
        assert_eq!(locked.title, "Never remove SQLite WAL mode");
        assert_eq!(locked.detail, "Human-locked invariant from earlier review");
        assert_eq!(locked.status, NodeStatus::Accepted);
        assert!(locked.human_locked);

        let nodes = g.list_nodes(&topic_id).unwrap();
        assert_eq!(nodes.len(), 3);
        let auto_nodes: Vec<_> = nodes.iter().filter(|n| n.id != locked_id).collect();
        assert_eq!(auto_nodes.len(), 2);
        for n in auto_nodes {
            assert!(!n.human_locked);
            assert_eq!(n.verdict_by, Some(VerdictBy::Auto));
            assert_eq!(n.source_session_id.as_deref(), Some("conv-backfill-01"));
        }
        assert_eq!(g.list_edges(&topic_id).unwrap().len(), 1);
    }

    // 2. Empty transcript (no user/assistant turns) -> returns default stats with 0 CLI calls.
    let empty_transcript = tmp.path().join("empty.jsonl");
    fs::write(
        &empty_transcript,
        format!(
            "{}\n",
            json!({ "type": "SYSTEM_MESSAGE", "content": "No user turns yet" })
        ),
    )
    .unwrap();
    let empty_stats = distill_session_backfill(
        Arc::clone(&store),
        &distiller,
        &empty_transcript,
        AgentSource::Antigravity,
        &ws_id,
        &topic_id,
        20,
    )
    .await
    .expect("empty backfill succeeds")
    .expect("empty backfill returns default stats");
    assert_eq!(empty_stats, DistillApplyStats::default());

    // 3. Internal distill transcript -> skipped (`Ok(None)`) with 0 CLI calls.
    let internal_transcript = tmp.path().join("internal.jsonl");
    fs::write(
        &internal_transcript,
        format!(
            "{}\n",
            json!({
                "type": "USER_INPUT",
                "content": format!("<USER_REQUEST>{INTERNAL_DISTILL_SENTINEL}\nInternal</USER_REQUEST>")
            })
        ),
    )
    .unwrap();
    let internal_res = distill_session_backfill(
        Arc::clone(&store),
        &distiller,
        &internal_transcript,
        AgentSource::Antigravity,
        &ws_id,
        &topic_id,
        20,
    )
    .await
    .expect("internal backfill check succeeds");
    assert!(internal_res.is_none());

    // 4. Archived topic -> guarded cleanly (`Ok(None)`) with 0 CLI calls.
    let archived_res = distill_session_backfill(
        Arc::clone(&store),
        &distiller,
        &transcript_path,
        AgentSource::Antigravity,
        &ws_id,
        &archived_topic_id,
        10,
    )
    .await
    .expect("archived backfill check succeeds");
    assert!(archived_res.is_none());

    // Confirm mock CLI was invoked ONLY ONCE (for step 1)!
    let total_hits = fs::read_to_string(&hits_log).unwrap().lines().count();
    assert_eq!(
        total_hits, 1,
        "empty, internal, and archived backfills must invoke CLI 0 times"
    );
}

// =============================================================================
// 7. Round 1 Audit Regression Tests (Findings 1–4)
// =============================================================================

#[cfg(unix)]
#[tokio::test]
async fn turn0_sentinel_no_false_positives_and_split_flush_restart_immunity() {
    let tmp = TempDir::new("r1-sentinel-precision");

    // 1. Mid-sentence sentinel in Turn 1 user prose + assistant/thinking/tool/SYSTEM_MESSAGE
    //    mentions MUST NEVER set `is_internal_distill` across Antigravity, Codex, & Claude Code.
    let ag_normal = tmp.path().join("ag-normal.jsonl");
    let mut ag_lines = vec![
        json!({
            "type": "SYSTEM_MESSAGE",
            "created_at": "2026-12-29T21:00:00Z",
            "content": format!("Internal docs mention {INTERNAL_DISTILL_SENTINEL} as sentinel.")
        }),
        json!({
            "type": "USER_INPUT",
            "created_at": "2026-12-29T21:00:01Z",
            "content": format!("<USER_REQUEST>\nPlease audit how {INTERNAL_DISTILL_SENTINEL} works in parsers.rs.\n</USER_REQUEST>")
        }),
        json!({
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-29T21:00:02Z",
            "input_tokens": 3000,
            "output_tokens": 120,
            "thinking": format!("{INTERNAL_DISTILL_SENTINEL} should only match Turn 0."),
            "response": format!("{INTERNAL_DISTILL_SENTINEL} is checked at Turn 0 only."),
            "tool_calls": [
                { "name": "grep", "args": { "Query": INTERNAL_DISTILL_SENTINEL } }
            ]
        }),
    ];
    for i in 2..=19_u64 {
        ag_lines.push(json!({
            "type": "USER_INPUT",
            "created_at": format!("2026-12-29T21:00:{i:02}Z"),
            "content": format!("<USER_REQUEST>Regular turn #{i}</USER_REQUEST>")
        }));
    }
    let prefix_payload: String = ag_lines.iter().map(|v| format!("{v}\n")).collect();
    fs::write(&ag_normal, prefix_payload.as_bytes()).unwrap();

    let d_prefix = parse_transcript_incremental(
        AgentSource::Antigravity,
        &ag_normal,
        IncrementalCursor::default(),
    )
    .unwrap();
    assert!(
        !d_prefix.is_internal_distill,
        "Turn 1 mid-sentence prose, SYSTEM_MESSAGE, assistant, thinking, and tool mentions must NOT flag is_internal_distill"
    );

    // Append Turn 20 LITERALLY starting with `INTERNAL_DISTILL_SENTINEL`!
    // Must stay `is_internal_distill == false` BOTH on incremental read (`cursor > 0`) AND from offset 0!
    let turn20 = format!(
        "{}\n",
        json!({
            "type": "USER_INPUT",
            "created_at": "2026-12-29T21:01:00Z",
            "content": format!("<USER_REQUEST>\n{INTERNAL_DISTILL_SENTINEL} appears at the start of Turn 20 while discussing Graft!\n</USER_REQUEST>")
        })
    );
    append_bytes(&ag_normal, turn20.as_bytes());

    let d_turn20_inc = parse_transcript_incremental(
        AgentSource::Antigravity,
        &ag_normal,
        IncrementalCursor {
            byte_offset: d_prefix.new_byte_offset,
            line_cursor: d_prefix.new_line_cursor,
        },
    )
    .unwrap();
    assert!(
        !d_turn20_inc.is_internal_distill,
        "Turn 20 starting with sentinel on incremental cursor > 0 must NOT kill normal session"
    );
    let d_turn20_full = parse_transcript_incremental(
        AgentSource::Antigravity,
        &ag_normal,
        IncrementalCursor::default(),
    )
    .unwrap();
    assert!(
        !d_turn20_full.is_internal_distill,
        "Turn 20 starting with sentinel parsed from offset 0 must NOT kill normal session"
    );

    // Codex & Claude Code: Turn 1 mid-sentence + Turn 2 starting with sentinel -> false!
    let codex_normal = tmp.path().join("rollout-normal.jsonl");
    let codex_turn1 = format!(
        "{}\n{}\n",
        json!({
            "type": "session_meta",
            "timestamp": "2026-12-29T21:00:00Z",
            "payload": { "session_id": "cx-1", "cwd": "/workspace/graft" }
        }),
        json!({
            "type": "response_item",
            "timestamp": "2026-12-29T21:00:01Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": format!("Explain {INTERNAL_DISTILL_SENTINEL} loop guard") }]
            }
        })
    );
    fs::write(&codex_normal, codex_turn1.as_bytes()).unwrap();
    let cx1 =
        parse_transcript_incremental(AgentSource::Codex, &codex_normal, IncrementalCursor::default())
            .unwrap();
    assert!(!cx1.is_internal_distill);
    append_bytes(
        &codex_normal,
        format!(
            "{}\n",
            json!({
                "type": "response_item",
                "timestamp": "2026-12-29T21:00:05Z",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{ "type": "input_text", "text": format!("{INTERNAL_DISTILL_SENTINEL} quoted at start of Turn 2") }]
                }
            })
        )
        .as_bytes(),
    );
    let cx2 = parse_transcript_incremental(
        AgentSource::Codex,
        &codex_normal,
        IncrementalCursor {
            byte_offset: cx1.new_byte_offset,
            line_cursor: cx1.new_line_cursor,
        },
    )
    .unwrap();
    assert!(!cx2.is_internal_distill);

    // Codex split flush: Flush 1 = session_meta + boilerplate AGENTS.md/environment_context,
    // Flush 2 = Turn 0 starting with sentinel -> MUST detect `is_internal_distill == true` even at cursor > 0!
    let codex_split = tmp.path().join("rollout-split-internal.jsonl");
    let codex_flush1 = format!(
        "{}\n{}\n",
        json!({
            "type": "session_meta",
            "timestamp": "2026-12-29T21:00:00Z",
            "payload": { "session_id": "cx-int", "cwd": "/workspace/graft" }
        }),
        json!({
            "type": "response_item",
            "timestamp": "2026-12-29T21:00:01Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [
                    { "type": "input_text", "text": "# AGENTS.md instructions\n<INSTRUCTIONS>rules</INSTRUCTIONS>" },
                    { "type": "input_text", "text": "<environment_context><cwd>/workspace/graft</cwd></environment_context>" }
                ]
            }
        })
    );
    fs::write(&codex_split, codex_flush1.as_bytes()).unwrap();
    let cxs1 =
        parse_transcript_incremental(AgentSource::Codex, &codex_split, IncrementalCursor::default())
            .unwrap();
    assert!(!cxs1.is_internal_distill);
    assert!(cxs1.turns.is_empty());
    append_bytes(
        &codex_split,
        format!(
            "{}\n",
            json!({
                "type": "response_item",
                "timestamp": "2026-12-29T21:00:02Z",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{ "type": "input_text", "text": format!("{INTERNAL_DISTILL_SENTINEL}\nReal Turn 0 distill prompt") }]
                }
            })
        )
        .as_bytes(),
    );
    let cxs2 = parse_transcript_incremental(
        AgentSource::Codex,
        &codex_split,
        IncrementalCursor {
            byte_offset: cxs1.new_byte_offset,
            line_cursor: cxs1.new_line_cursor,
        },
    )
    .unwrap();
    assert!(
        cxs2.is_internal_distill,
        "Turn 0 sentinel arriving after session_meta + boilerplate must still set is_internal_distill"
    );

    // Claude Code: isMeta user message before Turn 0 sentinel -> still caught!
    let claude_split = tmp.path().join("claude-split-internal.jsonl");
    let claude_f1 = format!(
        "{}\n",
        json!({
            "type": "user",
            "isMeta": true,
            "cwd": "/workspace/graft",
            "sessionId": "cl-int",
            "timestamp": "2026-12-29T21:00:00Z",
            "message": { "role": "user", "content": "<local-command-caveat>meta</local-command-caveat>" }
        })
    );
    fs::write(&claude_split, claude_f1.as_bytes()).unwrap();
    let cls1 = parse_transcript_incremental(
        AgentSource::ClaudeCode,
        &claude_split,
        IncrementalCursor::default(),
    )
    .unwrap();
    assert!(!cls1.is_internal_distill);
    append_bytes(
        &claude_split,
        format!(
            "{}\n",
            json!({
                "type": "user",
                "isMeta": false,
                "cwd": "/workspace/graft",
                "sessionId": "cl-int",
                "timestamp": "2026-12-29T21:00:01Z",
                "message": { "role": "user", "content": format!("{INTERNAL_DISTILL_SENTINEL}\nDistill prompt") }
            })
        )
        .as_bytes(),
    );
    let cls2 = parse_transcript_incremental(
        AgentSource::ClaudeCode,
        &claude_split,
        IncrementalCursor {
            byte_offset: cls1.new_byte_offset,
            line_cursor: cls1.new_line_cursor,
        },
    )
    .unwrap();
    assert!(cls2.is_internal_distill);

    // 2. End-to-end SessionWatcher split flush (Flush 1 SYSTEM_MESSAGE -> Flush 2 Turn 0 sentinel
    //    -> Flush 3 PLANNER_RESPONSE -> Watcher Restart!) + normal session discussing sentinel!
    let db_path = tmp.path().join("split-restart.db");
    let ag_root = tmp.path().join("ag-brain");
    let workspace_dir = tmp.path().join("graft-self-repo");
    fs::create_dir_all(&ag_root).unwrap();
    fs::create_dir_all(&workspace_dir).unwrap();

    let hits_log = tmp.path().join("hits.log");
    let mock_cli = write_executable_script(
        tmp.path(),
        "split-mock-cli",
        &format!(
            r#"#!/bin/sh
cat >/dev/null
echo hit >> "{hits}"
echo '{{"status":"SUCCESS","response":"{{\"nodes_to_upsert\":[{{\"kind\":\"premise\",\"title\":\"Discussing sentinel stays watched\",\"detail\":\"OK\"}}]}}"}}'
"#,
            hits = hits_log.display()
        ),
    );

    let make_watcher_cfg = || WatcherConfig {
        roots: vec![WatchRoot::new(AgentSource::Antigravity, &ag_root)],
        fallback_scan_ms: 80,
        scan_on_start: true,
        initial_scan_max_age_secs: None,
        distill_on_initial_scan: true,
        fallback_workspace_path: Some(workspace_dir.clone()),
        distiller: DistillerConfig {
            enabled: true,
            provider: DistillerProvider::AgyCli,
            cli_path: Some(mock_cli.to_string_lossy().to_string()),
            model: String::new(),
            debounce_ms: 80,
            ..DistillerConfig::default()
        },
        ..WatcherConfig::default()
    };

    let watcher1 = SessionWatcher::start_with_db_path(&db_path, make_watcher_cfg()).unwrap();
    let mut rx1 = watcher1.subscribe();
    tokio::time::sleep(Duration::from_millis(60)).await;

    let internal_logs = ag_root
        .join("conv-split-internal")
        .join(".system_generated")
        .join("logs");
    fs::create_dir_all(&internal_logs).unwrap();
    let internal_path = internal_logs.join("transcript.jsonl");

    // Flush 1: SYSTEM_MESSAGE only.
    fs::write(
        &internal_path,
        format!(
            "{}\n",
            json!({
                "type": "SYSTEM_MESSAGE",
                "created_at": "2026-12-29T21:10:00Z",
                "content": "System prompt without sentinel"
            })
        ),
    )
    .unwrap();
    tokio::time::sleep(Duration::from_millis(150)).await;

    // Flush 2: Turn 0 with INTERNAL_DISTILL_SENTINEL.
    append_bytes(
        &internal_path,
        format!(
            "{}\n",
            json!({
                "type": "USER_INPUT",
                "created_at": "2026-12-29T21:10:01Z",
                "cwd": workspace_dir.to_string_lossy(),
                "content": format!("<USER_REQUEST>\n{INTERNAL_DISTILL_SENTINEL}\nDistill prompt\n</USER_REQUEST>")
            })
        )
        .as_bytes(),
    );
    tokio::time::sleep(Duration::from_millis(150)).await;

    // Flush 3: PLANNER_RESPONSE without sentinel.
    append_bytes(
        &internal_path,
        format!(
            "{}\n",
            json!({
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-29T21:10:02Z",
                "input_tokens": 4000,
                "output_tokens": 90,
                "content": "{}"
            })
        )
        .as_bytes(),
    );
    tokio::time::sleep(Duration::from_millis(200)).await;

    assert!(
        rx1.try_recv().is_err(),
        "split-flush internal distill transcript must emit 0 events before restart"
    );
    watcher1.shutdown().await;

    // Restart Watcher #2 on the SAME DB and watch root -> must STILL ignore internal transcript!
    let watcher2 = SessionWatcher::start_with_db_path(&db_path, make_watcher_cfg()).unwrap();
    let mut rx2 = watcher2.subscribe();
    tokio::time::sleep(Duration::from_millis(220)).await;
    assert!(
        rx2.try_recv().is_err(),
        "restarted watcher must still emit 0 events for internal distill transcript"
    );
    {
        let store_check = GraftStore::open(&db_path).unwrap();
        assert!(
            store_check.list_sessions(None, false, 100).unwrap().is_empty(),
            "0 sessions must exist for split-flush internal transcript even after restart"
        );
    }
    assert!(!hits_log.exists(), "0 CLI distill calls for internal transcript");

    // Now write a normal coding session discussing `INTERNAL_DISTILL_SENTINEL` in Turn 1 & Turn 2!
    let normal_logs = ag_root
        .join("conv-graft-dev")
        .join(".system_generated")
        .join("logs");
    fs::create_dir_all(&normal_logs).unwrap();
    let normal_path = normal_logs.join("transcript.jsonl");
    fs::write(
        &normal_path,
        format!(
            "{}\n{}\n{}\n",
            json!({
                "type": "USER_INPUT",
                "created_at": "2026-12-29T21:11:00Z",
                "cwd": workspace_dir.to_string_lossy(),
                "content": format!("<USER_REQUEST>Let's fix {INTERNAL_DISTILL_SENTINEL} false positives in Graft.</USER_REQUEST>")
            }),
            json!({
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-29T21:11:02Z",
                "input_tokens": 2500,
                "output_tokens": 80,
                "thinking": format!("{INTERNAL_DISTILL_SENTINEL} must only trigger on Turn 0."),
                "response": format!("Fixed {INTERNAL_DISTILL_SENTINEL} detection.")
            }),
            json!({
                "type": "USER_INPUT",
                "created_at": "2026-12-29T21:11:05Z",
                "content": format!("<USER_REQUEST>{INTERNAL_DISTILL_SENTINEL} quoted at start of Turn 2 too!</USER_REQUEST>")
            })
        ),
    )
    .unwrap();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    let mut saw_distill = false;
    while !saw_distill {
        let now = tokio::time::Instant::now();
        assert!(
            now < deadline,
            "normal conversation discussing sentinel must remain watched and distilled"
        );
        if let Ok(Ok(WatcherEvent::DistillCompleted(done))) =
            tokio::time::timeout(deadline - now, rx2.recv()).await
        {
            assert_eq!(done.external_session_id.as_deref(), Some("conv-graft-dev"));
            assert_eq!(done.stats.nodes_created, 1);
            saw_distill = true;
        }
    }

    watcher2.shutdown().await;
}

#[cfg(unix)]
#[tokio::test]
async fn cli_json_envelope_multiline_chatter_ansi_is_error_and_non_utf8_failure() {
    let tmp = TempDir::new("r1-cli-envelope");
    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let (ws_id, topic_id) = {
        let g = store.lock().unwrap();
        let ws = g
            .get_or_create_workspace("/workspace/r1-envelope-demo", None)
            .unwrap();
        let topic = g.create_topic(&ws.id, "Envelope Tests", "", true).unwrap();
        (ws.id, topic.id)
    };
    let batch = DistillBatch {
        session_key: "sess-env".to_string(),
        workspace_id: ws_id.clone(),
        topic_id: topic_id.clone(),
        source: AgentSource::Antigravity,
        log_path: PathBuf::from("/tmp/env.jsonl"),
        external_session_id: None,
        turns: vec![sample_turn(TurnRole::User, "Test CLI envelope parsing", 1)],
    };

    let stdout_file = tmp.path().join("stdout.bin");
    let stderr_file = tmp.path().join("stderr.txt");
    let exit_file = tmp.path().join("exit.txt");
    fs::write(&stderr_file, "").unwrap();
    fs::write(&exit_file, "0").unwrap();

    let mock_cli = write_executable_script(
        tmp.path(),
        "envelope-cli",
        &format!(
            r#"#!/bin/sh
cat >/dev/null
cat "{out}"
cat "{err}" >&2
exit "$(cat "{code}")"
"#,
            out = stdout_file.display(),
            err = stderr_file.display(),
            code = exit_file.display(),
        ),
    );

    let distiller = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::GeminiCli,
        cli_path: Some(mock_cli.to_string_lossy().to_string()),
        model: String::new(),
        ..DistillerConfig::default()
    })
    .unwrap();

    // 1. Leading chatter + pretty-printed multi-line `gemini --output-format json` envelope!
    let pretty_gemini = format!(
        "Loaded cached credentials.\n{}\n",
        serde_json::to_string_pretty(&json!({
            "response": "{\"nodes_to_upsert\":[{\"kind\":\"goal\",\"title\":\"Pretty multiline Gemini envelope\",\"detail\":\"Parsed cleanly after chatter\"}]}",
            "stats": { "promptTokens": 120, "candidatesTokens": 45 }
        }))
        .unwrap()
    );
    fs::write(&stdout_file, pretty_gemini.as_bytes()).unwrap();
    let s1 = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect("multiline pretty gemini envelope after chatter succeeds")
        .expect("stats");
    assert_eq!(s1.nodes_created, 1);

    // 2. ANSI escape sequences + `\r` spinner prefix before JSON envelope!
    let ansi_spinner = "\x1b[36m⠋ Fetching model...\x1b[0m\r\x1b[2K\x1b]0;agy\x07{\"conversation_id\":\"c1\",\"status\":\"SUCCESS\",\"response\":\"{\\\"nodes_to_upsert\\\":[{\\\"kind\\\":\\\"premise\\\",\\\"title\\\":\\\"ANSI spinner prefix handled\\\",\\\"detail\\\":\\\"OK\\\"}]}\"}";
    fs::write(&stdout_file, ansi_spinner.as_bytes()).unwrap();
    let s2 = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect("ANSI + CR spinner prefix succeeds")
        .expect("stats");
    assert_eq!(s2.nodes_created, 1);

    // 3. Unmatched `{` in leading chatter before JSON envelope + JSON-object `response`!
    let unmatched_and_obj = format!(
        "Warning: ignoring malformed {{cache entry\n{}\n",
        serde_json::to_string_pretty(&json!({
            "response": {
                "nodes_to_upsert": [
                    { "kind": "proposal", "title": "Object response after unmatched brace", "detail": "OK" }
                ]
            }
        }))
        .unwrap()
    );
    fs::write(&stdout_file, unmatched_and_obj.as_bytes()).unwrap();
    let s3 = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect("unmatched brace chatter + object response succeeds")
        .expect("stats");
    assert_eq!(s3.nodes_created, 1);

    // 4. Multi-line error envelope after chatter (exit 0 AND non-zero exit with empty stderr)!
    let multiline_err = format!(
        "Loaded cached credentials.\n{}\n",
        serde_json::to_string_pretty(&json!({
            "error": { "code": 429, "message": "Resource exhausted: daily quota hit" }
        }))
        .unwrap()
    );
    fs::write(&stdout_file, multiline_err.as_bytes()).unwrap();
    let e4a = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect_err("multiline error envelope on exit 0 must fail");
    assert!(
        e4a.to_string().contains("Resource exhausted"),
        "unexpected error: {e4a}"
    );

    fs::write(&exit_file, "1").unwrap();
    let e4b = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect_err("multiline error envelope on exit 1 must surface message");
    assert!(
        e4b.to_string().contains("Resource exhausted"),
        "unexpected error: {e4b}"
    );

    // 5. `{"is_error": true, "result": "..."}` with exit 0 MUST fail (never treated as valid output)!
    fs::write(&exit_file, "0").unwrap();
    fs::write(
        &stdout_file,
        json!({
            "is_error": true,
            "result": "rate limit exceeded on CLI backend"
        })
        .to_string()
        .as_bytes(),
    )
    .unwrap();
    let e5 = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect_err("is_error=true must fail");
    assert!(
        e5.to_string().contains("rate limit exceeded"),
        "unexpected is_error message: {e5}"
    );

    // 6. Non-zero exit with non-UTF-8 raw bytes on stdout + diagnostic on stderr ->
    //    MUST report exit code + stderr (NOT masked by UTF-8 decode error)!
    fs::write(&stdout_file, [0xff_u8, 0xfe, 0x80, 0x00, b'x']).unwrap();
    fs::write(&stderr_file, "\x1b[31mFatal CLI auth failure\x1b[0m\n").unwrap();
    fs::write(&exit_file, "7").unwrap();
    let e6 = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect_err("non-zero exit with non-UTF-8 stdout must report exit code & stderr");
    let e6_msg = e6.to_string();
    assert!(e6_msg.contains("7"), "expected exit code 7 in: {e6_msg}");
    assert!(
        e6_msg.contains("Fatal CLI auth failure"),
        "expected stderr diagnostic in: {e6_msg}"
    );
    assert!(
        !e6_msg.contains("valid UTF-8"),
        "UTF-8 decode must not mask non-zero exit status: {e6_msg}"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn distill_session_backfill_config_errors_topic_guards_and_500_turn_cjk_truncation() {
    let tmp = TempDir::new("r1-backfill-guards");
    let capture_stdin = tmp.path().join("stdin-500.txt");
    let hits_log = tmp.path().join("hits-500.log");

    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let (ws_a, topic_a, archived_a, ws_b, topic_b) = {
        let g = store.lock().unwrap();
        let wa = g.get_or_create_workspace("/workspace/bf-a", None).unwrap();
        let ta = g.create_topic(&wa.id, "Active A", "", true).unwrap();
        let arch = g.create_topic(&wa.id, "Archived A", "", false).unwrap();
        g.archive_topic(&arch.id).unwrap();

        let wb = g.get_or_create_workspace("/workspace/bf-b", None).unwrap();
        let tb = g.create_topic(&wb.id, "Active B", "", true).unwrap();
        (wa.id, ta.id, arch.id, wb.id, tb.id)
    };

    let mock_cli = write_executable_script(
        tmp.path(),
        "bf-500-cli",
        &format!(
            r#"#!/bin/sh
cat > "{stdin}"
echo hit >> "{hits}"
echo '{{"status":"SUCCESS","response":"{{\"nodes_to_upsert\":[{{\"kind\":\"goal\",\"title\":\"500-turn CJK backfill ok\",\"detail\":\"Clamped safely\"}}]}}"}}'
"#,
            stdin = capture_stdin.display(),
            hits = hits_log.display(),
        ),
    );

    let missing_log = tmp.path().join("does-not-exist.jsonl");

    // 1. Disabled distiller -> returns Err(WatcherError::Config) BEFORE any file I/O!
    let disabled = Distiller::new(DistillerConfig {
        enabled: false,
        provider: DistillerProvider::AgyCli,
        cli_path: Some(mock_cli.to_string_lossy().to_string()),
        ..DistillerConfig::default()
    })
    .unwrap();
    let err_disabled = distill_session_backfill(
        Arc::clone(&store),
        &disabled,
        &missing_log,
        AgentSource::Antigravity,
        &ws_a,
        &topic_a,
        20,
    )
    .await
    .expect_err("disabled distiller must return clear error");
    assert!(
        err_disabled.to_string().contains("disabled"),
        "unexpected error: {err_disabled}"
    );

    // 2. Unconfigured CLI distiller -> returns Err(WatcherError::Config) BEFORE any file I/O!
    let uncfg_cli = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::GeminiCli,
        cli_path: Some("/nonexistent/graft/missing-gemini".to_string()),
        ..DistillerConfig::default()
    })
    .unwrap();
    let err_cli = distill_session_backfill(
        Arc::clone(&store),
        &uncfg_cli,
        &missing_log,
        AgentSource::Antigravity,
        &ws_a,
        &topic_a,
        20,
    )
    .await
    .expect_err("unconfigured CLI distiller must return clear error");
    assert!(
        err_cli.to_string().contains("not found") || err_cli.to_string().contains("invalid"),
        "unexpected error: {err_cli}"
    );

    // 3. Unconfigured HTTP distiller (missing API key) -> returns Err(WatcherError::Config)!
    let uncfg_http = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::OpenAiCompatible,
        api_key: None,
        ..DistillerConfig::default()
    })
    .unwrap();
    let err_http = distill_session_backfill(
        Arc::clone(&store),
        &uncfg_http,
        &missing_log,
        AgentSource::Antigravity,
        &ws_a,
        &topic_a,
        20,
    )
    .await
    .expect_err("unconfigured HTTP distiller must return clear error");
    assert!(
        err_http.to_string().contains("not configured"),
        "unexpected error: {err_http}"
    );

    // Active CLI distiller for guard & 500-turn tests.
    let active = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::AgyCli,
        cli_path: Some(mock_cli.to_string_lossy().to_string()),
        model: String::new(),
        ..DistillerConfig::default()
    })
    .unwrap();

    // 4. Empty transcript on archived, cross-workspace, and missing topics MUST return Ok(None)
    //    (never bypassing topic guards to return Ok(Some(default))!).
    let empty_log = tmp.path().join("empty-guard.jsonl");
    fs::write(
        &empty_log,
        format!("{}\n", json!({ "type": "SYSTEM_MESSAGE", "content": "empty" })),
    )
    .unwrap();
    assert!(
        distill_session_backfill(
            Arc::clone(&store),
            &active,
            &empty_log,
            AgentSource::Antigravity,
            &ws_a,
            &archived_a,
            10,
        )
        .await
        .unwrap()
        .is_none(),
        "empty transcript on archived topic must return Ok(None)"
    );
    assert!(
        distill_session_backfill(
            Arc::clone(&store),
            &active,
            &empty_log,
            AgentSource::Antigravity,
            &ws_a,
            &topic_b, // belongs to ws_b, NOT ws_a!
            10,
        )
        .await
        .unwrap()
        .is_none(),
        "empty transcript on cross-workspace topic must return Ok(None)"
    );
    assert!(
        distill_session_backfill(
            Arc::clone(&store),
            &active,
            &empty_log,
            AgentSource::Antigravity,
            &ws_b,
            "missing-topic-id",
            10,
        )
        .await
        .unwrap()
        .is_none(),
        "empty transcript on missing topic must return Ok(None)"
    );
    assert!(!hits_log.exists(), "guarded empty checks must invoke CLI 0 times");

    // 5. 500-turn multi-byte UTF-8 (CJK + emoji) transcript exceeding MAX_BACKFILL_DELTA_CHARS:
    //    verifies `max_turns` clamping to 60 and UTF-8-safe tail truncation keeping NEWEST turns!
    let huge_log = tmp.path().join("huge-500-cjk.jsonl");
    let mut huge_content = String::new();
    let filler = "测试中文字符🚀架构决策与边界条件检查".repeat(40); // ~760 chars per turn -> 60 turns > 45k chars!
    for i in 1..=250_usize {
        let user_turn = i * 2 - 1;
        let asst_turn = i * 2;
        huge_content.push_str(
            &json!({
                "type": "USER_INPUT",
                "created_at": "2026-12-29T22:00:00Z",
                "content": format!("<USER_REQUEST>第{user_turn:03}轮用户需求🚀 {filler}</USER_REQUEST>")
            })
            .to_string(),
        );
        huge_content.push('\n');
        huge_content.push_str(
            &json!({
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-29T22:00:01Z",
                "input_tokens": 1000,
                "output_tokens": 100,
                "content": format!("第{asst_turn:03}轮助手回复🎯 {filler}")
            })
            .to_string(),
        );
        huge_content.push('\n');
    }
    fs::write(&huge_log, huge_content.as_bytes()).unwrap();

    let stats_500 = distill_session_backfill(
        Arc::clone(&store),
        &active,
        &huge_log,
        AgentSource::Antigravity,
        &ws_a,
        &topic_a,
        200, // exceeds 60 -> must clamp cleanly to 60 most recent turns
    )
    .await
    .expect("500-turn CJK backfill succeeds without UTF-8 panic")
    .expect("stats");
    assert_eq!(stats_500.nodes_created, 1);

    let sent = fs::read_to_string(&capture_stdin).unwrap();
    assert!(sent.starts_with(INTERNAL_DISTILL_SENTINEL));
    // Oldest turns must be dropped; newest turn #500 must be preserved!
    assert!(!sent.contains("第001轮用户需求"));
    assert!(!sent.contains("第440轮助手回复"));
    assert!(
        sent.contains("第500轮助手回复🎯"),
        "tail truncation must preserve the newest turn #500"
    );
    assert!(
        sent.contains("第499轮用户需求🚀"),
        "tail truncation must preserve recent user turn #499"
    );
    // Delta portion must stay cleanly bounded (within backfill 24k–48k char cap + prompt overhead).
    assert!(
        sent.chars().count() < 54_000,
        "backfill prompt must stay strictly bounded, got {} chars",
        sent.chars().count()
    );
}

// =============================================================================
// 8. Cold-Start Round 2 Audit Regression Tests (CLI Envelope Extraction)
// =============================================================================

#[cfg(unix)]
#[tokio::test]
async fn cli_envelope_r2_nested_status_ring_buffer_trailing_braces_and_adversarial_flood() {
    let tmp = TempDir::new("r2-cli-envelope");
    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let (ws_id, topic_id) = {
        let g = store.lock().unwrap();
        let ws = g
            .get_or_create_workspace("/workspace/r2-envelope-demo", None)
            .unwrap();
        let topic = g.create_topic(&ws.id, "R2 Envelope", "", true).unwrap();
        (ws.id, topic.id)
    };
    let batch = DistillBatch {
        session_key: "sess-r2-env".to_string(),
        workspace_id: ws_id.clone(),
        topic_id: topic_id.clone(),
        source: AgentSource::Antigravity,
        log_path: PathBuf::from("/tmp/r2-env.jsonl"),
        external_session_id: None,
        turns: vec![sample_turn(TurnRole::User, "Verify R2 CLI envelope fixes", 1)],
    };

    let stdout_file = tmp.path().join("stdout.txt");
    let mock_cli = write_executable_script(
        tmp.path(),
        "r2-envelope-cli",
        &format!(
            "#!/bin/sh\ncat >/dev/null\ncat \"{}\"\n",
            stdout_file.display()
        ),
    );
    let distiller = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::GeminiCli,
        cli_path: Some(mock_cli.to_string_lossy().to_string()),
        model: String::new(),
        ..DistillerConfig::default()
    })
    .unwrap();

    // Finding 1a: Leading chatter + pretty-printed JSON envelope with object `response`
    // containing a node with `"status": "proposed"`.
    let case_1a = format!(
        "Loaded cached credentials.\n{}\n",
        serde_json::to_string_pretty(&json!({
            "response": {
                "nodes_to_upsert": [
                    {
                        "kind": "proposal",
                        "title": "R2-1a Use WAL mode",
                        "detail": "ok",
                        "status": "proposed"
                    }
                ]
            }
        }))
        .unwrap()
    );
    fs::write(&stdout_file, case_1a.as_bytes()).unwrap();
    let s1a = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect("1a must not false-error on inner node status=proposed")
        .expect("stats 1a");
    assert_eq!(s1a.nodes_created, 1);

    // Finding 1b: Markdown-fenced pretty-printed DistillDelta with node status fields.
    let case_1b = format!(
        "Here is the extracted graph delta:\n```json\n{}\n```\n",
        serde_json::to_string_pretty(&json!({
            "nodes_to_upsert": [
                { "kind": "proposal", "title": "R2-1b Proposed node", "detail": "ok", "status": "proposed" },
                { "kind": "premise", "title": "R2-1b Accepted node", "detail": "ok", "status": "accepted" },
                { "kind": "gap", "title": "R2-1b Stale node", "detail": "ok", "status": "stale" }
            ]
        }))
        .unwrap()
    );
    fs::write(&stdout_file, case_1b.as_bytes()).unwrap();
    let s1b = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect("1b markdown-fenced pretty DistillDelta with node statuses must succeed")
        .expect("stats 1b");
    assert_eq!(s1b.nodes_created, 3);

    // Finding 1c: Leading chatter + pretty-printed envelope whose `stats` contains indented
    // `{}` and `{"status":"skipped"}` array items on their own lines.
    let case_1c = format!(
        "Loaded cached credentials.\n{}\n",
        serde_json::to_string_pretty(&json!({
            "response": "{\"nodes_to_upsert\":[{\"kind\":\"goal\",\"title\":\"R2-1c Outer envelope beats nested stats\",\"detail\":\"ok\"}]}",
            "stats": {
                "steps": [
                    { "status": "skipped" },
                    {}
                ]
            }
        }))
        .unwrap()
    );
    fs::write(&stdout_file, case_1c.as_bytes()).unwrap();
    let s1c = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect("1c nested stats objects must never shadow outer envelope")
        .expect("stats 1c");
    assert_eq!(s1c.nodes_created, 1);

    // Finding 2a: 80 preceding `{...}` NDJSON chatter lines followed by terminal success
    // envelope (and separately, terminal error envelope).
    let mut chatter_prefix = String::new();
    for i in 0..80_usize {
        chatter_prefix.push_str(&format!("{{\"event\":\"progress\",\"step\":{i}}}\n"));
    }
    let case_2a_ok = format!(
        "{chatter_prefix}{}\n",
        json!({
            "status": "SUCCESS",
            "response": "{\"nodes_to_upsert\":[{\"kind\":\"goal\",\"title\":\"R2-2a Terminal after 80 chatter objects\",\"detail\":\"ok\"}]}"
        })
    );
    fs::write(&stdout_file, case_2a_ok.as_bytes()).unwrap();
    let s2a = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect("2a ring buffer must preserve terminal success envelope after 80 chatter lines")
        .expect("stats 2a");
    assert_eq!(s2a.nodes_created, 1);

    let case_2a_err = format!(
        "{chatter_prefix}{}\n",
        json!({ "is_error": true, "result": "R2-2a quota hit after 80 progress lines" })
    );
    fs::write(&stdout_file, case_2a_err.as_bytes()).unwrap();
    let e2a = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect_err("2a ring buffer must preserve terminal error envelope after 80 chatter lines");
    assert!(
        e2a.to_string().contains("R2-2a quota hit"),
        "unexpected 2a error: {e2a}"
    );

    // Finding 2b: Leading chatter + single pretty-printed envelope containing 300 inner `{...}` objects.
    let inner_items: Vec<Value> = (0..300_usize)
        .map(|i| json!({ "idx": i, "status": "skipped" }))
        .collect();
    let case_2b = format!(
        "Loaded cached credentials.\n{}\n",
        serde_json::to_string_pretty(&json!({
            "status": "SUCCESS",
            "response": "{\"nodes_to_upsert\":[{\"kind\":\"premise\",\"title\":\"R2-2b Survives 300 inner objects\",\"detail\":\"ok\"}]}",
            "stats": { "tools": inner_items }
        }))
        .unwrap()
    );
    fs::write(&stdout_file, case_2b.as_bytes()).unwrap();
    let s2b = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect("2b 300 inner objects must never evict depth-0 outer envelope")
        .expect("stats 2b");
    assert_eq!(s2b.nodes_created, 1);

    // Finding 2c: Trailing unmatched `{` after valid closed depth-0 envelope.
    let case_2c = format!(
        "Result: {}\nWarning: {{unclosed trailing brace\n",
        json!({
            "status": "SUCCESS",
            "response": "{\"nodes_to_upsert\":[{\"kind\":\"goal\",\"title\":\"R2-2c Survives trailing unmatched brace\",\"detail\":\"ok\"}]}"
        })
    );
    fs::write(&stdout_file, case_2c.as_bytes()).unwrap();
    let s2c = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect("2c trailing unmatched brace must not discard closed depth-0 envelope")
        .expect("stats 2c");
    assert_eq!(s2c.nodes_created, 1);

    // Finding 3a: Trailing bare `{}` in debug chatter must NOT shadow preceding valid envelope.
    let case_3a = format!(
        "{}\ndebug: cleanup={{}}\n",
        json!({
            "status": "SUCCESS",
            "response": "{\"nodes_to_upsert\":[{\"kind\":\"goal\",\"title\":\"R2-3a Keep me despite trailing empty braces\",\"detail\":\"ok\"}]}"
        })
    );
    fs::write(&stdout_file, case_3a.as_bytes()).unwrap();
    let s3a = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect("3a trailing bare {} must not drop extracted nodes")
        .expect("stats 3a");
    assert_eq!(s3a.nodes_created, 1);

    // Finding 3b: Trailing bare `{}` must NOT turn a preceding CLI error envelope into empty success.
    let case_3b = format!(
        "{}\ndebug: cleanup={{}}\n",
        json!({ "is_error": true, "result": "R2-3b quota exceeded" })
    );
    fs::write(&stdout_file, case_3b.as_bytes()).unwrap();
    let e3b = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect_err("3b trailing bare {} must not hide preceding error envelope");
    assert!(
        e3b.to_string().contains("R2-3b quota exceeded"),
        "unexpected 3b error: {e3b}"
    );

    // Finding 3c: `"error": false` must NOT be misclassified as an error envelope.
    let case_3c = json!({
        "error": false,
        "response": "{\"nodes_to_upsert\":[{\"kind\":\"premise\",\"title\":\"R2-3c error=false is non-error\",\"detail\":\"ok\"}]}"
    })
    .to_string();
    fs::write(&stdout_file, case_3c.as_bytes()).unwrap();
    let s3c = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect("3c error=false must be treated as non-error")
        .expect("stats 3c");
    assert_eq!(s3c.nodes_created, 1);

    // Adversarial O(N) performance test: ~1.2 MiB of `{}` + `{` floods followed by a valid
    // terminal envelope must parse cleanly in linear time without quadratic blowup.
    let mut flood = String::with_capacity(1_300_000);
    for _ in 0..200_000 {
        flood.push_str("{}\n");
    }
    flood.push_str(&"{".repeat(100_000));
    flood.push('\n');
    flood.push_str(
        &json!({
            "status": "SUCCESS",
            "response": "{\"nodes_to_upsert\":[{\"kind\":\"goal\",\"title\":\"R2 adversarial flood survived\",\"detail\":\"O(N)\"}]}"
        })
        .to_string(),
    );
    flood.push('\n');
    fs::write(&stdout_file, flood.as_bytes()).unwrap();

    let started = std::time::Instant::now();
    let s_flood = distiller
        .distill_batch(Arc::clone(&store), &batch)
        .await
        .expect("adversarial 1.2 MiB brace flood must still extract terminal envelope")
        .expect("stats flood");
    assert_eq!(s_flood.nodes_created, 1);
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "adversarial flood took too long (expected linear O(N)): {:?}",
        started.elapsed()
    );
}

// =============================================================================
// 9. Feature 6B: Antigravity Subagent Filter, Locale/Single-Root Distiller,
//    and Hermetic Batch Display Translation Layer
// =============================================================================

#[cfg(unix)]
#[tokio::test]
async fn antigravity_subagent_and_swarm_worker_transcripts_filtered_end_to_end() {
    let tmp = TempDir::new("feature6b-subagent");
    let ag_root = tmp.path().join("ag-brain");
    let workspace_dir = tmp.path().join("project-repo");
    fs::create_dir_all(&ag_root).unwrap();
    fs::create_dir_all(workspace_dir.join(".git")).unwrap();

    // 1. Direct parser verification (cursor == 0 AND incremental cursor > 0):
    //    Swarm worker transcript starting with step_index:0 SYSTEM_MESSAGE & 0 USER_EXPLICIT.
    let sub_logs = ag_root.join("swarm-worker-01/.system_generated/logs");
    fs::create_dir_all(&sub_logs).unwrap();
    let sub_path = sub_logs.join("transcript.jsonl");
    let sub_step0 = json!({
        "step_index": 0,
        "source": "SYSTEM",
        "type": "SYSTEM_MESSAGE",
        "status": "DONE",
        "created_at": "2026-12-30T00:00:00Z",
        "cwd": workspace_dir.to_string_lossy(),
        "content": "You have just started. Your assignment on the board as #138..."
    });
    let sub_step1 = json!({
        "step_index": 1,
        "source": "MODEL",
        "type": "PLANNER_RESPONSE",
        "status": "DONE",
        "created_at": "2026-12-30T00:00:05Z",
        "input_tokens": 12000,
        "cache_read_tokens": 0,
        "output_tokens": 350,
        "content": "Reading files for Swarm slice."
    });
    fs::write(&sub_path, format!("{sub_step0}\n{sub_step1}\n")).unwrap();

    let d0 = parse_transcript_incremental(
        AgentSource::Antigravity,
        &sub_path,
        IncrementalCursor::default(),
    )
    .unwrap();
    assert!(
        d0.is_subagent,
        "step_index:0 SYSTEM_MESSAGE with 0 USER_EXPLICIT must set is_subagent=true"
    );

    // Append another PLANNER_RESPONSE and parse from cursor > 0 -> must STILL be subagent!
    let sub_step2 = json!({
        "step_index": 2,
        "source": "MODEL",
        "type": "PLANNER_RESPONSE",
        "status": "DONE",
        "created_at": "2026-12-30T00:00:10Z",
        "input_tokens": 14000,
        "output_tokens": 200,
        "content": "Running tests for Swarm worker."
    });
    append_bytes(&sub_path, format!("{sub_step2}\n").as_bytes());
    let d1 = parse_transcript_incremental(
        AgentSource::Antigravity,
        &sub_path,
        IncrementalCursor {
            byte_offset: d0.new_byte_offset,
            line_cursor: d0.new_line_cursor,
        },
    )
    .unwrap();
    assert!(
        d1.is_subagent,
        "incremental read (cursor > 0) of Swarm worker transcript must remain is_subagent=true"
    );

    // Also verify a transcript where step_index:0 is non-USER_INPUT non-USER_EXPLICIT.
    let agent_only_path = tmp.path().join("agent-only.jsonl");
    fs::write(
        &agent_only_path,
        format!(
            "{}\n",
            json!({
                "step_index": 0,
                "source": "AGENT",
                "type": "PLANNER_RESPONSE",
                "content": "Autonomous background sweep"
            })
        ),
    )
    .unwrap();
    let d_agent = parse_transcript_incremental(
        AgentSource::Antigravity,
        &agent_only_path,
        IncrementalCursor::default(),
    )
    .unwrap();
    assert!(d_agent.is_subagent);

    // Verify real interactive user transcript (`step_index: 0` USER_EXPLICIT USER_INPUT) is NOT subagent.
    let user_logs = ag_root.join("interactive-user-01/.system_generated/logs");
    fs::create_dir_all(&user_logs).unwrap();
    let user_path = user_logs.join("transcript.jsonl");
    let u_step0 = json!({
        "step_index": 0,
        "source": "USER_EXPLICIT",
        "type": "USER_INPUT",
        "status": "DONE",
        "created_at": "2026-12-30T00:01:00Z",
        "cwd": workspace_dir.to_string_lossy(),
        "content": "<USER_REQUEST>Build Feature 6B cleanly</USER_REQUEST>"
    });
    let u_step1 = json!({
        "step_index": 1,
        "source": "MODEL",
        "type": "PLANNER_RESPONSE",
        "status": "DONE",
        "created_at": "2026-12-30T00:01:05Z",
        "input_tokens": 5000,
        "output_tokens": 180,
        "content": "Implementing subagent filter and display translator."
    });
    fs::write(&user_path, format!("{u_step0}\n{u_step1}\n")).unwrap();
    let d_user0 = parse_transcript_incremental(
        AgentSource::Antigravity,
        &user_path,
        IncrementalCursor::default(),
    )
    .unwrap();
    assert!(!d_user0.is_subagent);

    // Incremental read after another MODEL turn on a real user transcript -> must stay NOT subagent!
    append_bytes(
        &user_path,
        format!(
            "{}\n",
            json!({
                "step_index": 2,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "input_tokens": 6000,
                "output_tokens": 100,
                "content": "Follow-up response."
            })
        )
        .as_bytes(),
    );
    let d_user1 = parse_transcript_incremental(
        AgentSource::Antigravity,
        &user_path,
        IncrementalCursor {
            byte_offset: d_user0.new_byte_offset,
            line_cursor: d_user0.new_line_cursor,
        },
    )
    .unwrap();
    assert!(!d_user1.is_subagent);

    // 2. `distill_session_backfill`: subagent returns Ok(None) with 0 CLI calls,
    //    while USER_EXPLICIT interactive transcript distills normally!
    let hits_log = tmp.path().join("backfill-hits.log");
    let mock_cli = write_executable_script(
        tmp.path(),
        "subagent-test-cli",
        &format!(
            r#"#!/bin/sh
cat >/dev/null
echo hit >> "{hits}"
echo '{{"status":"SUCCESS","response":"{{\"nodes_to_upsert\":[{{\"kind\":\"goal\",\"title\":\"Interactive session distilled\",\"detail\":\"OK\"}}]}}"}}'
"#,
            hits = hits_log.display()
        ),
    );
    let distiller = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::AgyCli,
        cli_path: Some(mock_cli.to_string_lossy().to_string()),
        model: String::new(),
        ..DistillerConfig::default()
    })
    .unwrap();

    let backfill_store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let (ws_id, topic_id) = {
        let g = backfill_store.lock().unwrap();
        let ws = g
            .get_or_create_workspace(&workspace_dir, None)
            .unwrap();
        let topic = g.create_topic(&ws.id, "Subagent Test", "", true).unwrap();
        (ws.id, topic.id)
    };

    let sub_bf = distill_session_backfill(
        Arc::clone(&backfill_store),
        &distiller,
        &sub_path,
        AgentSource::Antigravity,
        &ws_id,
        &topic_id,
        20,
    )
    .await
    .expect("subagent backfill check succeeds");
    assert!(sub_bf.is_none(), "subagent backfill must return Ok(None)");
    assert!(!hits_log.exists(), "subagent backfill must make 0 CLI calls");

    let user_bf = distill_session_backfill(
        Arc::clone(&backfill_store),
        &distiller,
        &user_path,
        AgentSource::Antigravity,
        &ws_id,
        &topic_id,
        20,
    )
    .await
    .expect("interactive backfill succeeds")
    .expect("interactive backfill returns stats");
    assert_eq!(user_bf.nodes_created, 1);

    // 3. End-to-end `SessionWatcher`:
    //    - Pre-existing legacy DB row for `sub_path` (`is_active = true`) is deactivated cleanly.
    //    - Newly spawned Swarm worker transcript produces 0 DB rows, 0 events, 0 distill calls.
    //    - Real `USER_EXPLICIT` transcript is tracked & distilled normally.
    //    - Split-flush transcript that starts with `SYSTEM_MESSAGE` and later receives a
    //      `USER_EXPLICIT` turn is un-ignored cleanly and tracked!
    let watcher_hits = tmp.path().join("watcher-hits.log");
    let watcher_cli = write_executable_script(
        tmp.path(),
        "watcher-subagent-cli",
        &format!(
            r#"#!/bin/sh
cat >/dev/null
echo hit >> "{hits}"
echo '{{"status":"SUCCESS","response":"{{\"nodes_to_upsert\":[{{\"kind\":\"proposal\",\"title\":\"Tracked real user session\",\"detail\":\"OK\"}}]}}"}}'
"#,
            hits = watcher_hits.display()
        ),
    );

    let db_path = tmp.path().join("watcher-subagent.db");
    let canon_sub_path = fs::canonicalize(&sub_path).unwrap_or_else(|_| sub_path.clone());
    {
        let store_init = GraftStore::open(&db_path).unwrap();
        let ws = store_init
            .get_or_create_workspace(&workspace_dir, None)
            .unwrap();
        let topic = store_init.ensure_active_topic(&ws.id, "Main").unwrap();
        // Simulate a legacy DB session row left over from an earlier Graft version.
        store_init
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws.id),
                topic_id: Some(topic.id),
                tool: ToolKind::Antigravity,
                external_session_id: Some("swarm-worker-01".to_string()),
                log_path: canon_sub_path.to_string_lossy().to_string(),
                cwd: Some(workspace_dir.to_string_lossy().to_string()),
                input_tokens: 14_000,
                output_tokens: 200,
                cached_tokens: 0,
                total_tokens: 14_200,
                byte_offset: d0.new_byte_offset as i64,
                line_cursor: d0.new_line_cursor as i64,
                epoch: 0,
                is_active: true,
                last_event_at: None,
            })
            .unwrap();
    }

    // Remove interactive-user-01 before startup so we only observe live post-startup events.
    fs::remove_dir_all(ag_root.join("interactive-user-01")).unwrap();

    let watcher = SessionWatcher::start_with_db_path(
        &db_path,
        WatcherConfig {
            roots: vec![WatchRoot::new(AgentSource::Antigravity, &ag_root)],
            fallback_scan_ms: 80,
            scan_on_start: true,
            initial_scan_max_age_secs: None,
            distill_on_initial_scan: false,
            distiller: DistillerConfig {
                enabled: true,
                provider: DistillerProvider::AgyCli,
                cli_path: Some(watcher_cli.to_string_lossy().to_string()),
                model: String::new(),
                debounce_ms: 80,
                ..DistillerConfig::default()
            },
            ..WatcherConfig::default()
        },
    )
    .unwrap();
    let mut rx = watcher.subscribe();
    tokio::time::sleep(Duration::from_millis(180)).await;

    // Legacy pre-existing subagent row must now be marked `is_active = false`!
    {
        let store_check = GraftStore::open(&db_path).unwrap();
        let legacy_row = store_check
            .get_session_by_log_path(&canon_sub_path.to_string_lossy())
            .unwrap()
            .expect("legacy row exists");
        assert!(
            !legacy_row.is_active,
            "pre-existing subagent DB session row must be deactivated cleanly"
        );
    }

    // Create a brand-new Swarm worker transcript after startup and stream multiple lines.
    let sub2_logs = ag_root.join("swarm-worker-02/.system_generated/logs");
    fs::create_dir_all(&sub2_logs).unwrap();
    let sub2_path = sub2_logs.join("transcript.jsonl");
    fs::write(
        &sub2_path,
        format!(
            "{}\n{}\n",
            json!({
                "step_index": 0,
                "source": "SYSTEM",
                "type": "SYSTEM_MESSAGE",
                "cwd": workspace_dir.to_string_lossy(),
                "content": "Swarm worker #2 assignment"
            }),
            json!({
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "input_tokens": 18000,
                "output_tokens": 400,
                "content": "Working on audit..."
            })
        ),
    )
    .unwrap();
    tokio::time::sleep(Duration::from_millis(160)).await;
    append_bytes(
        &sub2_path,
        format!(
            "{}\n",
            json!({
                "step_index": 2,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "input_tokens": 22000,
                "output_tokens": 300,
                "content": "Audit finished."
            })
        )
        .as_bytes(),
    );
    tokio::time::sleep(Duration::from_millis(220)).await;

    assert!(
        rx.try_recv().is_err(),
        "Swarm worker transcripts must emit 0 WatcherEvents"
    );
    assert!(
        !watcher_hits.exists(),
        "Swarm worker transcripts must trigger 0 distiller CLI calls"
    );
    {
        let canon_sub2 = fs::canonicalize(&sub2_path).unwrap_or_else(|_| sub2_path.clone());
        let store_check = GraftStore::open(&db_path).unwrap();
        assert!(
            store_check
                .get_session_by_log_path(&canon_sub2.to_string_lossy())
                .unwrap()
                .is_none(),
            "new Swarm worker transcript must create 0 DB session rows"
        );
        // Active session count must be 0!
        assert!(store_check.list_sessions(None, true, 100).unwrap().is_empty());
    }

    // Create a split-flush transcript that begins with `step_index: 0 SYSTEM_MESSAGE`
    // (temporarily ignored as subagent) and then receives a `USER_EXPLICIT` turn later!
    let split_logs = ag_root.join("interactive-late-user/.system_generated/logs");
    fs::create_dir_all(&split_logs).unwrap();
    let split_path = split_logs.join("transcript.jsonl");
    fs::write(
        &split_path,
        format!(
            "{}\n",
            json!({
                "step_index": 0,
                "source": "SYSTEM",
                "type": "SYSTEM_MESSAGE",
                "cwd": workspace_dir.to_string_lossy(),
                "content": "Session system prelude"
            })
        ),
    )
    .unwrap();
    tokio::time::sleep(Duration::from_millis(160)).await;
    assert!(rx.try_recv().is_err());

    append_bytes(
        &split_path,
        format!(
            "{}\n{}\n",
            json!({
                "step_index": 1,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "created_at": "2026-12-30T00:02:00Z",
                "cwd": workspace_dir.to_string_lossy(),
                "content": "<USER_REQUEST>Now the human explicitly prompts!</USER_REQUEST>"
            }),
            json!({
                "step_index": 2,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-30T00:02:05Z",
                "input_tokens": 7500,
                "output_tokens": 250,
                "content": "Handling explicit user request."
            })
        )
        .as_bytes(),
    );

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    let mut saw_session = false;
    let mut saw_distill = false;
    while !(saw_session && saw_distill) {
        let now = tokio::time::Instant::now();
        assert!(
            now < deadline,
            "timed out waiting for late USER_EXPLICIT session (session={saw_session}, distill={saw_distill})"
        );
        if let Ok(Ok(ev)) = tokio::time::timeout(deadline - now, rx.recv()).await {
            match ev {
                WatcherEvent::SessionUpdated(s)
                    if s.external_session_id.as_deref() == Some("interactive-late-user") =>
                {
                    assert_eq!(s.last_input_tokens, 7_500);
                    saw_session = true;
                }
                WatcherEvent::DistillCompleted(d)
                    if d.external_session_id.as_deref() == Some("interactive-late-user") =>
                {
                    assert_eq!(d.stats.nodes_created, 1);
                    saw_distill = true;
                }
                _ => {}
            }
        }
    }

    watcher.shutdown().await;
}

#[cfg(unix)]
#[tokio::test]
async fn display_language_resolution_prompt_contract_and_single_root_auto_anchoring() {
    // 1. Locale resolution checks.
    assert_eq!(resolve_display_language(Some("zh-CN")), "zh-CN");
    assert_eq!(resolve_display_language(Some("zh_CN.UTF-8")), "zh-CN");
    assert_eq!(resolve_display_language(Some("zh-Hans-CN")), "zh-CN");
    assert_eq!(resolve_display_language(Some("zh_TW.UTF-8")), "zh-TW");
    assert_eq!(resolve_display_language(Some("en_US.UTF-8")), "en");
    assert_eq!(resolve_display_language(Some("ja_JP.UTF-8")), "ja-JP");

    let sys_lang = detect_system_language();
    assert!(!sys_lang.is_empty());
    assert_eq!(resolve_display_language(None), sys_lang);
    assert_eq!(resolve_display_language(Some("auto")), sys_lang);
    assert_eq!(resolve_display_language(Some("AUTO")), sys_lang);
    assert_eq!(resolve_display_language(Some("C")), sys_lang);
    assert_eq!(resolve_display_language(Some("UTF-8")), sys_lang);
    assert_eq!(resolve_display_language(Some("invalid!!locale")), sys_lang);

    // 2. Single-root primary Goal selection precedence + deterministic Proposal -> Goal auto-anchoring.
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store
        .get_or_create_workspace("/workspace/single-root-demo", None)
        .unwrap();
    let topic = store
        .create_topic(&ws.id, "Single Root Hierarchy", "", true)
        .unwrap();

    // Create multiple Goals to verify precedence:
    // Rejected human-locked Goal MUST be ignored; human-locked non-rejected Goal wins over
    // Accepted Goal, which wins over oldest Proposed Goal.
    let mut g_rejected_locked = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Goal,
        "Rejected locked goal (must not anchor)",
    );
    g_rejected_locked.status = NodeStatus::Rejected;
    g_rejected_locked.human_locked = true;
    let _g_rej = store.create_node(g_rejected_locked).unwrap();

    let g_oldest = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Goal,
            "Oldest proposed goal",
        ))
        .unwrap();

    let mut g_accepted_in = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Goal,
        "Accepted goal",
    );
    g_accepted_in.status = NodeStatus::Accepted;
    let g_accepted = store.create_node(g_accepted_in).unwrap();

    let mut g_locked_in = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Goal,
        "Human-locked primary goal",
    );
    g_locked_in.human_locked = true;
    let g_locked = store.create_node(g_locked_in).unwrap();

    // Create an existing parent Proposal for sub-proposal anchoring test.
    let parent_proposal = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Proposal,
            "Existing parent proposal",
        ))
        .unwrap();

    // Prompt checks: system prompt & user prompt carry target language AND primary goal ID!
    let topic_nodes = store.list_nodes(&topic.id).unwrap();
    let sys_prompt = build_system_prompt("zh-CN");
    assert!(sys_prompt.contains("Simplified Chinese (zh-CN)"));
    assert!(sys_prompt.contains("AT MOST ONE primary `goal` root"));
    assert!(sys_prompt.contains("part_of"));
    assert!(sys_prompt.contains("based_on"));

    let user_prompt = build_user_prompt_with_language(
        &topic_nodes,
        &[],
        &[sample_turn(TurnRole::User, "Add caching proposal", 1)],
        4,
        4_000,
        "zh-CN",
    );
    assert!(user_prompt.contains("Simplified Chinese (zh-CN)"));
    assert!(
        user_prompt.contains(&g_locked.id),
        "user prompt must identify the human-locked primary goal root"
    );

    // Apply a delta containing:
    // - `p_orphan`: Proposal with NO edges -> MUST auto-anchor `p_orphan --part_of--> g_locked`!
    // - `p_with_premise`: Proposal with `based_on` a Premise (no `part_of`) -> MUST ALSO auto-anchor `p_with_premise --part_of--> g_locked`!
    // - `p_nested`: Proposal with explicit `p_nested --part_of--> parent_proposal` -> MUST NOT get a second `part_of` to `g_locked`!
    // - `p_cycle`: Proposal where model linked `g_locked --based_on--> p_cycle` -> auto-anchor cycle MUST be safely ignored (0 errors)!
    let delta = DistillDelta {
        nodes_to_upsert: vec![
            DistillNodeOp {
                id: None,
                temp_id: Some("p_orphan".to_string()),
                kind: NodeKind::Proposal,
                title: "Orphan proposal needing anchor".to_string(),
                detail: "Should automatically attach to primary goal".to_string(),
                status: None,
                file_anchors: vec![],
                confidence: Some(0.9),
            },
            DistillNodeOp {
                id: None,
                temp_id: Some("m1".to_string()),
                kind: NodeKind::Premise,
                title: "SQLite WAL supports concurrent readers".to_string(),
                detail: "Verified premise".to_string(),
                status: None,
                file_anchors: vec![],
                confidence: Some(0.95),
            },
            DistillNodeOp {
                id: None,
                temp_id: Some("p_with_premise".to_string()),
                kind: NodeKind::Proposal,
                title: "Proposal backed by premise".to_string(),
                detail: "Needs both based_on premise and part_of primary goal".to_string(),
                status: None,
                file_anchors: vec![],
                confidence: Some(0.9),
            },
            DistillNodeOp {
                id: None,
                temp_id: Some("p_nested".to_string()),
                kind: NodeKind::Proposal,
                title: "Nested sub-proposal".to_string(),
                detail: "Already part_of parent_proposal".to_string(),
                status: None,
                file_anchors: vec![],
                confidence: Some(0.85),
            },
            DistillNodeOp {
                id: None,
                temp_id: Some("p_cycle".to_string()),
                kind: NodeKind::Proposal,
                title: "Reverse-linked proposal".to_string(),
                detail: "Primary goal depends on this; cycle must be skipped safely".to_string(),
                status: None,
                file_anchors: vec![],
                confidence: Some(0.8),
            },
        ],
        rejections: vec![],
        acceptances: vec![],
        edges: vec![
            DistillEdgeOp {
                from_id: "p_with_premise".to_string(),
                to_id: "m1".to_string(),
                kind: EdgeKind::BasedOn,
            },
            DistillEdgeOp {
                from_id: "p_nested".to_string(),
                to_id: parent_proposal.id.clone(),
                kind: EdgeKind::PartOf,
            },
            DistillEdgeOp {
                from_id: g_locked.id.clone(),
                to_id: "p_cycle".to_string(),
                kind: EdgeKind::BasedOn,
            },
        ],
    };

    let stats = apply_distill_delta(
        &store,
        &ws.id,
        &topic.id,
        AgentSource::Antigravity,
        Some("conv-anchor"),
        &delta,
    );
    assert_eq!(stats.nodes_created, 5);
    assert_eq!(stats.skipped_errors, 0);
    // 3 explicit edges + 2 auto-anchored `part_of` edges (`p_orphan`, `p_with_premise`) = 5!
    assert_eq!(stats.edges_created, 5);

    let all_nodes = store.list_nodes(&topic.id).unwrap();
    let find_id = |title: &str| {
        all_nodes
            .iter()
            .find(|n| n.title == title)
            .unwrap_or_else(|| panic!("missing node `{title}`"))
            .id
            .clone()
    };
    let p_orphan_id = find_id("Orphan proposal needing anchor");
    let p_with_premise_id = find_id("Proposal backed by premise");
    let p_nested_id = find_id("Nested sub-proposal");
    let p_cycle_id = find_id("Reverse-linked proposal");

    let edges = store.list_edges(&topic.id).unwrap();
    assert!(edges.iter().any(|e| {
        e.from_id == p_orphan_id && e.to_id == g_locked.id && e.kind == EdgeKind::PartOf
    }));
    assert!(edges.iter().any(|e| {
        e.from_id == p_with_premise_id && e.to_id == g_locked.id && e.kind == EdgeKind::PartOf
    }));
    // `p_nested` must ONLY have its existing `part_of` to `parent_proposal`, NOT to `g_locked`.
    assert!(!edges.iter().any(|e| {
        e.from_id == p_nested_id && e.to_id == g_locked.id && e.kind == EdgeKind::PartOf
    }));
    // `p_cycle` must NOT have created a cycle edge to `g_locked`.
    assert!(!edges.iter().any(|e| {
        e.from_id == p_cycle_id && e.to_id == g_locked.id && e.kind == EdgeKind::PartOf
    }));
    // Neither `g_accepted` nor `g_oldest` should have received the auto-anchored edges.
    assert!(!edges.iter().any(|e| e.to_id == g_accepted.id || e.to_id == g_oldest.id));

    // 3. End-to-end `Distiller::distill_batch` with `display_language: Some("zh-CN")` passes
    //    `Simplified Chinese (zh-CN)` into the model prompt!
    let tmp = TempDir::new("feature6b-lang-prompt");
    let capture_stdin = tmp.path().join("distill-stdin.txt");
    let mock_cli = write_executable_script(
        tmp.path(),
        "lang-prompt-cli",
        &format!(
            r#"#!/bin/sh
cat > "{stdin}"
echo '{{"status":"SUCCESS","response":"{{\"nodes_to_upsert\":[{{\"kind\":\"proposal\",\"title\":\"使用批量翻译缓存\",\"detail\":\"写入 node_translations 表\"}}]}}"}}'
"#,
            stdin = capture_stdin.display()
        ),
    );
    let distiller = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::AgyCli,
        cli_path: Some(mock_cli.to_string_lossy().to_string()),
        model: String::new(),
        display_language: Some("zh-CN".to_string()),
        ..DistillerConfig::default()
    })
    .unwrap();
    let store_arc = Arc::new(Mutex::new(store));
    let batch = DistillBatch {
        session_key: "sess-lang".to_string(),
        workspace_id: ws.id.clone(),
        topic_id: topic.id.clone(),
        source: AgentSource::Antigravity,
        log_path: PathBuf::from("/tmp/lang.jsonl"),
        external_session_id: Some("conv-lang".to_string()),
        turns: vec![sample_turn(
            TurnRole::User,
            "Add batch translation cache in node_translations",
            1,
        )],
    };
    let batch_stats = distiller
        .distill_batch(Arc::clone(&store_arc), &batch)
        .await
        .expect("distill_batch with display_language succeeds")
        .expect("stats");
    assert_eq!(batch_stats.nodes_created, 1);
    assert_eq!(
        batch_stats.edges_created, 1,
        "new proposal must auto-anchor to primary goal via part_of"
    );
    let sent = fs::read_to_string(&capture_stdin).unwrap();
    assert!(
        sent.contains("Simplified Chinese (zh-CN)"),
        "distiller stdin must include resolved target display language"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn translate_topic_nodes_hermetic_mock_cli_caching_human_lock_and_retranslation() {
    // 1. Unit checks for `is_text_already_in_language`.
    assert!(is_text_already_in_language("", "zh-CN"));
    assert!(is_text_already_in_language("   ", "zh-CN"));
    assert!(is_text_already_in_language("v1.2.3 / #42", "zh-CN"));
    assert!(is_text_already_in_language("使用 SQLite WAL 模式持久化", "zh-CN"));
    assert!(is_text_already_in_language("中文标题", "zh-CN"));
    assert!(is_text_already_in_language("使用 SQLite WAL 模式", "zh-TW"));
    assert!(!is_text_already_in_language(
        "Use SQLite WAL mode for local persistence",
        "zh-CN"
    ));
    assert!(!is_text_already_in_language(
        "Enforce Human Authority Lock across all automated writes (锁)",
        "zh-CN"
    ));
    assert!(!is_text_already_in_language("日本語のテスト文字列", "zh-CN"));

    assert!(is_text_already_in_language(
        "Use SQLite WAL mode — <50ms → fast",
        "en"
    ));
    assert!(is_text_already_in_language("naïve résumé", "en"));
    assert!(!is_text_already_in_language("使用 SQLite WAL 模式", "en"));
    assert!(!is_text_already_in_language("Mixed 混合 text", "en"));
    assert!(!is_text_already_in_language("Привет мир", "en"));

    // 2. Setup store with English unlocked Goal, English human-locked RedLine (with verdict_reason),
    //    already-Chinese Proposal, and an active workspace Global RedLine from a sibling topic!
    let tmp = TempDir::new("feature6b-translator");
    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));
    let (topic_id, en_goal_id, en_locked_id, zh_prop_id, global_rl_id) = {
        let g = store.lock().unwrap();
        let ws = g
            .get_or_create_workspace("/workspace/i18n-translate-demo", None)
            .unwrap();
        let topic = g.create_topic(&ws.id, "Translation Topic", "", true).unwrap();
        let other_topic = g.create_topic(&ws.id, "Other Topic", "", false).unwrap();

        let mut en_goal_in = CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Goal,
            "Build local reasoning graph",
        );
        en_goal_in.detail = "Persist topics and edges in SQLite WAL mode".to_string();
        let en_goal = g.create_node(en_goal_in).unwrap();

        let mut en_locked_in = CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::RedLine,
            "Never depend on external Redis",
        );
        en_locked_in.detail = "All storage must stay local in SQLite".to_string();
        en_locked_in.status = NodeStatus::Accepted;
        en_locked_in.verdict_by = Some(VerdictBy::Human);
        en_locked_in.verdict_reason = Some("Human vetoed external daemons".to_string());
        en_locked_in.human_locked = true;
        let en_locked = g.create_node(en_locked_in).unwrap();

        let mut zh_prop_in = CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Proposal,
            "使用 SQLite WAL 模式持久化",
        );
        zh_prop_in.detail = "采用本地 WAL 存储，无需外部守护进程".to_string();
        let zh_prop = g.create_node(zh_prop_in).unwrap();

        let mut global_rl_in = CreateNodeInput::new(
            &ws.id,
            &other_topic.id,
            NodeKind::RedLine,
            "Never break Human Authority Lock",
        );
        global_rl_in.detail = "Automated jobs must never mutate locked nodes".to_string();
        global_rl_in.status = NodeStatus::Accepted;
        global_rl_in.is_global_redline = true;
        global_rl_in.human_locked = true;
        let global_rl = g.create_node(global_rl_in).unwrap();

        (topic.id, en_goal.id, en_locked.id, zh_prop.id, global_rl.id)
    };

    // 3. Fail-fast config errors when disabled or unconfigured.
    let disabled = Distiller::new(DistillerConfig {
        enabled: false,
        provider: DistillerProvider::AgyCli,
        ..DistillerConfig::default()
    })
    .unwrap();
    let err_dis = translate_topic_nodes(Arc::clone(&store), &disabled, &topic_id, "zh-CN")
        .await
        .expect_err("disabled distiller must return WatcherError::Config");
    assert!(err_dis.to_string().contains("disabled"));

    let uncfg = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::OpenAiCompatible,
        api_key: None,
        ..DistillerConfig::default()
    })
    .unwrap();
    let err_uncfg = translate_topic_nodes(Arc::clone(&store), &uncfg, &topic_id, "zh-CN")
        .await
        .expect_err("unconfigured distiller must return WatcherError::Config");
    assert!(err_uncfg.to_string().contains("not configured"));

    // 4. Hermetic mock CLI translating English nodes into zh-CN (plus testing foreign ID skip
    //    and `null` detail handling in response!).
    let capture_stdin = tmp.path().join("tr-stdin.txt");
    let hits_log = tmp.path().join("tr-hits.log");
    let reply_file = tmp.path().join("tr-reply.json");

    let run1_translations = json!({
        "translations": [
            {
                "id": en_goal_id,
                "title": "构建本地推理图谱",
                "detail": "使用 SQLite WAL 模式持久化主题与边",
                "verdict_reason": null
            },
            {
                "id": en_locked_id,
                "title": "禁止依赖外部 Redis",
                "detail": "所有存储必须保留在本地 SQLite 中",
                "verdict_reason": "人工否决外部守护进程"
            },
            {
                "id": global_rl_id,
                "title": "绝不破坏人工权威锁",
                "detail": "自动化任务绝不能修改已锁定节点",
                "verdict_reason": null
            },
            {
                "id": "hallucinated-foreign-id",
                "title": "Should be ignored and counted in skipped_errors",
                "detail": null,
                "verdict_reason": null
            }
        ]
    });
    fs::write(
        &reply_file,
        json!({
            "status": "SUCCESS",
            "response": run1_translations
        })
        .to_string(),
    )
    .unwrap();

    let mock_cli = write_executable_script(
        tmp.path(),
        "mock-translator-cli",
        &format!(
            r#"#!/bin/sh
cat > "{stdin}"
echo hit >> "{hits}"
cat "{reply}"
"#,
            stdin = capture_stdin.display(),
            hits = hits_log.display(),
            reply = reply_file.display(),
        ),
    );

    let distiller = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::AgyCli,
        cli_path: Some(mock_cli.to_string_lossy().to_string()),
        model: String::new(),
        ..DistillerConfig::default()
    })
    .unwrap();

    // Run 1: translate with POSIX tag `zh_CN.UTF-8` -> normalized `zh-CN`.
    let stats1 = translate_topic_nodes(Arc::clone(&store), &distiller, &topic_id, "zh_CN.UTF-8")
        .await
        .expect("run 1 translation succeeds");
    assert_eq!(stats1.target_lang, "zh-CN");
    assert_eq!(stats1.skipped_already_localized, 1);
    assert_eq!(stats1.translated, 3);
    assert_eq!(stats1.skipped_errors, 1); // 1 hallucinated-foreign-id rejected!

    // Stdin must start with INTERNAL_DISTILL_SENTINEL and exclude the already-Chinese node.
    let sent1 = fs::read_to_string(&capture_stdin).unwrap();
    assert!(sent1.starts_with(INTERNAL_DISTILL_SENTINEL));
    assert!(sent1.contains(&en_goal_id));
    assert!(sent1.contains(&en_locked_id));
    assert!(sent1.contains(&global_rl_id));
    assert!(
        !sent1.contains(&zh_prop_id),
        "already-Chinese node must be skipped without sending to LLM"
    );

    // Verify canonical `nodes` table (including `human_locked`) is 100% UNTOUCHED,
    // and `node_translations` contains all 4 hash-fresh zh-CN rows!
    {
        let g = store.lock().unwrap();
        let locked_canonical = g.get_node(&en_locked_id).unwrap();
        assert_eq!(locked_canonical.title, "Never depend on external Redis");
        assert_eq!(locked_canonical.detail, "All storage must stay local in SQLite");
        assert_eq!(
            locked_canonical.verdict_reason.as_deref(),
            Some("Human vetoed external daemons")
        );
        assert!(locked_canonical.human_locked);
        assert_eq!(locked_canonical.verdict_by, Some(VerdictBy::Human));

        let goal_canonical = g.get_node(&en_goal_id).unwrap();
        assert_eq!(goal_canonical.title, "Build local reasoning graph");

        let cached = g.list_translations_for_topic(&topic_id, "zh-CN").unwrap();
        assert_eq!(cached.len(), 4);
        assert_eq!(cached[&en_goal_id].title, "构建本地推理图谱");
        assert_eq!(cached[&en_goal_id].source_hash, goal_canonical.translation_source_hash());
        assert_eq!(cached[&en_locked_id].title, "禁止依赖外部 Redis");
        assert_eq!(
            cached[&en_locked_id].verdict_reason.as_deref(),
            Some("人工否决外部守护进程")
        );
        assert_eq!(cached[&zh_prop_id].title, "使用 SQLite WAL 模式持久化");
        assert_eq!(cached[&global_rl_id].title, "绝不破坏人工权威锁");
        assert!(g.list_untranslated_nodes_for_topic(&topic_id, "zh-CN").unwrap().is_empty());
    }
    assert_eq!(fs::read_to_string(&hits_log).unwrap().lines().count(), 1);

    // Run 2: immediate re-call must hit cache in O(1) with ZERO additional CLI invocations!
    let stats2 = translate_topic_nodes(Arc::clone(&store), &distiller, &topic_id, "zh-CN")
        .await
        .expect("run 2 cached translation succeeds");
    assert_eq!(stats2.translated, 0);
    assert_eq!(stats2.skipped_already_localized, 0);
    assert_eq!(stats2.skipped_errors, 0);
    assert_eq!(fs::read_to_string(&hits_log).unwrap().lines().count(), 1);

    // Run 3: edit canonical `en_goal_id` -> invalidates `source_hash` -> re-translates ONLY that node!
    {
        let g = store.lock().unwrap();
        g.update_node(
            &en_goal_id,
            UpdateNodeInput {
                title: Some("Build local reasoning graph v2".to_string()),
                actor: Some(VerdictBy::Human),
                ..UpdateNodeInput::default()
            },
        )
        .unwrap();
        // Stale translation is automatically excluded from fresh translations.
        let cached_after_edit = g.list_translations_for_topic(&topic_id, "zh-CN").unwrap();
        assert!(!cached_after_edit.contains_key(&en_goal_id));
        assert_eq!(cached_after_edit.len(), 3);
    }

    fs::write(
        &reply_file,
        json!({
            "status": "SUCCESS",
            "response": json!({
                "translations": [
                    {
                        "id": en_goal_id,
                        "title": "构建本地推理图谱 v2",
                        "detail": "使用 SQLite WAL 模式持久化主题与边",
                        "verdict_reason": null
                    }
                ]
            })
            .to_string()
        })
        .to_string(),
    )
    .unwrap();

    let stats3 = translate_topic_nodes(Arc::clone(&store), &distiller, &topic_id, "zh-CN")
        .await
        .expect("run 3 re-translation after edit succeeds");
    assert_eq!(stats3.translated, 1);
    assert_eq!(stats3.skipped_already_localized, 0);
    assert_eq!(stats3.skipped_errors, 0);
    assert_eq!(fs::read_to_string(&hits_log).unwrap().lines().count(), 2);

    let sent3 = fs::read_to_string(&capture_stdin).unwrap();
    assert!(sent3.contains(&en_goal_id));
    assert!(!sent3.contains(&en_locked_id));
    assert!(!sent3.contains(&global_rl_id));

    {
        let g = store.lock().unwrap();
        let goal_v2 = g.get_node(&en_goal_id).unwrap();
        assert_eq!(goal_v2.title, "Build local reasoning graph v2");
        let cached = g.list_translations_for_topic(&topic_id, "zh-CN").unwrap();
        assert_eq!(cached.len(), 4);
        assert_eq!(cached[&en_goal_id].title, "构建本地推理图谱 v2");
        assert_eq!(cached[&en_goal_id].source_hash, goal_v2.translation_source_hash());
    }

    // 5. Verify batch chunking (> 16 nodes -> 2 CLI calls: 16 + 4) using a dynamic mock script!
    let chunk_hits = tmp.path().join("chunk-hits.log");
    let (chunk_topic_id, chunk_node_ids) = {
        let g = store.lock().unwrap();
        let ws = g
            .get_or_create_workspace("/workspace/i18n-chunk-demo", None)
            .unwrap();
        let topic = g.create_topic(&ws.id, "Chunk Topic", "", true).unwrap();
        let mut ids = Vec::new();
        for i in 0..20_usize {
            let mut input = CreateNodeInput::new(
                &ws.id,
                &topic.id,
                NodeKind::Proposal,
                format!("English proposal number {i}"),
            );
            input.detail = format!("Technical architecture detail for item {i}");
            ids.push(g.create_node(input).unwrap().id);
        }
        (topic.id, ids)
    };

    // Python/sh hermetic script that reads JSON node IDs from stdin and returns translated entries
    // for every node in the chunk.
    let chunk_cli = write_executable_script(
        tmp.path(),
        "chunk-translator-cli",
        &format!(
            r#"#!/usr/bin/env python3
import json, sys
data = sys.stdin.read()
with open("{hits}", "a") as f:
    f.write("hit\n")
idx = data.rfind("{{\"nodes\":")
if idx < 0:
    idx = data.rfind("{{")
payload = json.loads(data[idx:])
out = []
for n in payload["nodes"]:
    out.append({{
        "id": n["id"],
        "title": "翻译-" + n["title"],
        "detail": "详情-" + n["detail"],
        "verdict_reason": None
    }})
print(json.dumps({{"status": "SUCCESS", "response": json.dumps({{"translations": out}})}}))
"#,
            hits = chunk_hits.display()
        ),
    );
    let chunk_distiller = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::AgyCli,
        cli_path: Some(chunk_cli.to_string_lossy().to_string()),
        model: String::new(),
        ..DistillerConfig::default()
    })
    .unwrap();

    let chunk_stats =
        translate_topic_nodes(Arc::clone(&store), &chunk_distiller, &chunk_topic_id, "zh-CN")
            .await
            .expect("20-node chunked translation succeeds");
    assert_eq!(chunk_stats.translated, 20);
    assert_eq!(chunk_stats.skipped_errors, 0);
    assert_eq!(
        fs::read_to_string(&chunk_hits).unwrap().lines().count(),
        2,
        "20 nodes must be split into 2 chunks of <= 16 nodes each"
    );
    {
        let g = store.lock().unwrap();
        let cached = g.list_translations_for_topic(&chunk_topic_id, "zh-CN").unwrap();
        assert_eq!(cached.len(), 20);
        for nid in &chunk_node_ids {
            assert!(cached[nid].title.starts_with("翻译-English proposal number "));
        }
    }
}

#[cfg(unix)]
#[tokio::test]
async fn feature6b_r1_audit_regressions_goal_lifecycle_tier_and_subagent_partial_truncation() {
    // 1. `select_primary_goal` lifecycle tier regression:
    //    - Active `Proposed`/`Accepted` Goal must beat older/human-locked `Completed` & `Stale` Goals.
    //    - Same-batch new `Goal` + `Proposal` auto-anchors `Proposal --part_of--> new Goal` even when
    //      an older `human_locked` `Completed` Goal already exists in the topic!
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store
        .get_or_create_workspace("/workspace/r1-goal-tier-demo", None)
        .unwrap();
    let topic = store.create_topic(&ws.id, "Goal Tier", "", true).unwrap();

    let mut completed_locked_in = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Goal,
        "Old completed locked goal",
    );
    completed_locked_in.status = NodeStatus::Completed;
    completed_locked_in.human_locked = true;
    let completed_locked = store.create_node(completed_locked_in).unwrap();

    let mut stale_locked_in = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Goal,
        "Old stale locked goal",
    );
    stale_locked_in.status = NodeStatus::Stale;
    stale_locked_in.human_locked = true;
    let stale_locked = store.create_node(stale_locked_in).unwrap();

    // (a) Same-batch new active `Proposed` Goal + `Proposal` (no explicit edge) ->
    //     Proposal MUST auto-anchor to the new active Goal (tier 0), NOT `completed_locked` (tier 1)
    //     or `stale_locked` (tier 2)!
    let same_batch_delta = DistillDelta {
        nodes_to_upsert: vec![
            DistillNodeOp {
                id: None,
                temp_id: None,
                kind: NodeKind::Goal,
                title: "New active phase goal".to_string(),
                detail: "Current active sprint objective".to_string(),
                status: Some(NodeStatus::Proposed),
                file_anchors: vec![],
                confidence: Some(0.95),
            },
            DistillNodeOp {
                id: None,
                temp_id: None,
                kind: NodeKind::Proposal,
                title: "Same-batch proposal under new goal".to_string(),
                detail: "Must attach to new active phase goal".to_string(),
                status: None,
                file_anchors: vec![],
                confidence: Some(0.9),
            },
        ],
        rejections: vec![],
        acceptances: vec![],
        edges: vec![],
    };
    let s1 = apply_distill_delta(
        &store,
        &ws.id,
        &topic.id,
        AgentSource::Antigravity,
        Some("conv-tier-1"),
        &same_batch_delta,
    );
    assert_eq!(s1.nodes_created, 2);
    assert_eq!(s1.edges_created, 1);
    assert_eq!(s1.skipped_errors, 0);

    let nodes = store.list_nodes(&topic.id).unwrap();
    let new_goal_id = nodes
        .iter()
        .find(|n| n.title == "New active phase goal")
        .unwrap()
        .id
        .clone();
    let new_prop_id = nodes
        .iter()
        .find(|n| n.title == "Same-batch proposal under new goal")
        .unwrap()
        .id
        .clone();
    let edges = store.list_edges(&topic.id).unwrap();
    assert!(
        edges.iter().any(|e| {
            e.from_id == new_prop_id && e.to_id == new_goal_id && e.kind == EdgeKind::PartOf
        }),
        "same-batch proposal must auto-anchor to active new goal, not completed/stale locked goals"
    );
    assert!(
        !edges
            .iter()
            .any(|e| e.to_id == completed_locked.id || e.to_id == stale_locked.id)
    );

    // (b) When ONLY `Completed` and `Stale` goals exist in a topic, `Completed` (tier 1) beats `Stale` (tier 2).
    let topic2 = store
        .create_topic(&ws.id, "Completed vs Stale", "", false)
        .unwrap();
    let mut t2_stale = CreateNodeInput::new(&ws.id, &topic2.id, NodeKind::Goal, "Stale locked goal");
    t2_stale.status = NodeStatus::Stale;
    t2_stale.human_locked = true;
    let t2_stale_node = store.create_node(t2_stale).unwrap();

    let mut t2_completed =
        CreateNodeInput::new(&ws.id, &topic2.id, NodeKind::Goal, "Completed goal");
    t2_completed.status = NodeStatus::Completed;
    let t2_completed_node = store.create_node(t2_completed).unwrap();

    let p2_delta = DistillDelta {
        nodes_to_upsert: vec![DistillNodeOp {
            id: None,
            temp_id: None,
            kind: NodeKind::Proposal,
            title: "Follow-up proposal".to_string(),
            detail: "Should prefer completed over stale".to_string(),
            status: None,
            file_anchors: vec![],
            confidence: Some(0.85),
        }],
        ..DistillDelta::default()
    };
    let s2 = apply_distill_delta(
        &store,
        &ws.id,
        &topic2.id,
        AgentSource::Antigravity,
        None,
        &p2_delta,
    );
    assert_eq!(s2.edges_created, 1);
    let edges2 = store.list_edges(&topic2.id).unwrap();
    assert_eq!(edges2[0].to_id, t2_completed_node.id);
    assert_ne!(edges2[0].to_id, t2_stale_node.id);

    // 2. Truncating/rotating a partially-written ignored subagent file into a `USER_EXPLICIT`
    //    interactive transcript where `cursor.byte_offset <= new_len < last_observed_file_len`
    //    MUST un-ignore the file and track the interactive session cleanly!
    let tmp = TempDir::new("r1-subagent-trunc");
    let ag_root = tmp.path().join("ag-brain");
    let workspace_dir = tmp.path().join("trunc-repo");
    fs::create_dir_all(&ag_root).unwrap();
    fs::create_dir_all(workspace_dir.join(".git")).unwrap();

    let db_path = tmp.path().join("trunc.db");
    let watcher = SessionWatcher::start_with_db_path(
        &db_path,
        WatcherConfig {
            roots: vec![WatchRoot::new(AgentSource::Antigravity, &ag_root)],
            fallback_scan_ms: 80,
            scan_on_start: true,
            initial_scan_max_age_secs: None,
            distill_on_initial_scan: false,
            fallback_workspace_path: Some(workspace_dir.clone()),
            ..WatcherConfig::default()
        },
    )
    .unwrap();
    let mut rx = watcher.subscribe();
    tokio::time::sleep(Duration::from_millis(60)).await;

    let logs_dir = ag_root.join("conv-trunc-subagent/.system_generated/logs");
    fs::create_dir_all(&logs_dir).unwrap();
    let transcript = logs_dir.join("transcript.jsonl");

    // Step A: Write complete line 0 (`step_index: 0 SYSTEM_MESSAGE`, ~105 bytes) + a LONG partial
    // trailing line (~260 bytes, NO `\n`), so `cursor.byte_offset` (~105) << `last_observed_file_len` (~365).
    let line0 = format!(
        "{}\n",
        json!({
            "step_index": 0,
            "source": "SYSTEM",
            "type": "SYSTEM_MESSAGE",
            "content": "Swarm worker init"
        })
    );
    let partial_tail = format!(
        "{{\"step_index\":1,\"source\":\"MODEL\",\"type\":\"PLANNER_RESPONSE\",\"content\":\"{}",
        "x".repeat(220)
    );
    let initial_subagent = format!("{line0}{partial_tail}");
    fs::write(&transcript, initial_subagent.as_bytes()).unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(
        rx.try_recv().is_err(),
        "partial subagent file must be ignored with 0 events"
    );

    // Step B: Truncate/replace the file with a complete `USER_EXPLICIT` transcript whose total
    // length satisfies `line0.len() <= rotated.len() < initial_subagent.len()`!
    let rotated = format!(
        "{}\n",
        json!({
            "step_index": 0,
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "created_at": "2026-12-30T01:00:00Z",
            "content": "<USER_REQUEST>Rotated into real user chat!</USER_REQUEST>"
        })
    );
    assert!(
        rotated.len() >= line0.len() && rotated.len() < initial_subagent.len(),
        "expected {} <= {} < {}",
        line0.len(),
        rotated.len(),
        initial_subagent.len()
    );
    fs::write(&transcript, rotated.as_bytes()).unwrap();

    let snap = wait_for_session_update(&mut rx, Duration::from_secs(4), |s| {
        s.external_session_id.as_deref() == Some("conv-trunc-subagent")
    })
    .await
    .expect("rotated USER_EXPLICIT transcript between cursor and last_observed_file_len must be tracked");
    assert_eq!(snap.cursor_offset, rotated.len() as u64);
    assert_eq!(snap.line_cursor, 1);

    watcher.shutdown().await;
}

#[cfg(unix)]
#[tokio::test]
async fn feature6b_r2_audit_regressions_subagent_step0_multichunk_errors_and_latin_extended() {
    // 1. Finding 3: Latin Extended words (e.g. "naïve", "déjà vu", "Été") must NOT be
    //    misclassified as already localized for CJK / Japanese / Korean targets, while
    //    remaining `true` for English (`"en"`).
    assert!(!is_text_already_in_language("naïve", "zh-CN"));
    assert!(!is_text_already_in_language("déjà vu", "zh-CN"));
    assert!(!is_text_already_in_language("naïve résumé", "zh-TW"));
    assert!(!is_text_already_in_language("Été", "ja-JP"));
    assert!(!is_text_already_in_language("naïve résumé", "ko-KR"));
    assert!(is_text_already_in_language("naïve résumé", "en"));
    assert!(is_text_already_in_language("v1.2.3 / #42", "zh-CN"));

    let tmp = TempDir::new("feature6b-r2-regs");

    // 2. Finding 1a: `step_index: 0` with `type: "USER_INPUT"` and non-explicit `source`
    //    (`"SYSTEM"`, `"USER_IMPLICIT"`, `"SUBAGENT"`) must set `is_subagent = true` at BOTH
    //    `cursor == 0` AND `cursor > 0`, while legacy `source: None` `USER_INPUT` stays `false`.
    for non_explicit_source in ["SYSTEM", "USER_IMPLICIT", "SUBAGENT"] {
        let p = tmp.path().join(format!("sub-{non_explicit_source}.jsonl"));
        let line0 = json!({
            "step_index": 0,
            "source": non_explicit_source,
            "type": "USER_INPUT",
            "content": "Automated worker prompt"
        });
        let line1 = json!({
            "step_index": 1,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "content": "Working..."
        });
        fs::write(&p, format!("{line0}\n{line1}\n")).unwrap();
        let d0 = parse_transcript_incremental(
            AgentSource::Antigravity,
            &p,
            IncrementalCursor::default(),
        )
        .unwrap();
        assert!(
            d0.is_subagent,
            "step_index:0 USER_INPUT with source={non_explicit_source} must be is_subagent=true at cursor=0"
        );

        append_bytes(
            &p,
            format!(
                "{}\n",
                json!({
                    "step_index": 2,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "content": "Still working..."
                })
            )
            .as_bytes(),
        );
        let d1 = parse_transcript_incremental(
            AgentSource::Antigravity,
            &p,
            IncrementalCursor {
                byte_offset: d0.new_byte_offset,
                line_cursor: d0.new_line_cursor,
            },
        )
        .unwrap();
        assert!(
            d1.is_subagent,
            "step_index:0 USER_INPUT with source={non_explicit_source} must remain is_subagent=true at cursor>0"
        );
    }

    let legacy_user_path = tmp.path().join("legacy-step0-user.jsonl");
    fs::write(
        &legacy_user_path,
        format!(
            "{}\n",
            json!({
                "step_index": 0,
                "type": "USER_INPUT",
                "content": "<USER_REQUEST>Legacy fixture without source field</USER_REQUEST>"
            })
        ),
    )
    .unwrap();
    let d_legacy = parse_transcript_incremental(
        AgentSource::Antigravity,
        &legacy_user_path,
        IncrementalCursor::default(),
    )
    .unwrap();
    assert!(!d_legacy.is_subagent);

    // 3. Finding 1b: Non-`step_index` header line (e.g. `SESSION_META`) followed by
    //    `step_index: 0` `SYSTEM_MESSAGE` must behave identically across `cursor == 0`,
    //    `cursor > 0`, AND `SessionWatcher` legacy DB hydration!
    let ag_root = tmp.path().join("ag-brain");
    let ws_dir = tmp.path().join("hdr-repo");
    fs::create_dir_all(ws_dir.join(".git")).unwrap();
    let hdr_logs = ag_root.join("conv-hdr-subagent/.system_generated/logs");
    fs::create_dir_all(&hdr_logs).unwrap();
    let hdr_path = hdr_logs.join("transcript.jsonl");

    let hdr_lines = format!(
        "{}\n{}\n{}\n",
        json!({ "type": "SESSION_META", "created_at": "2026-12-30T01:10:00Z" }),
        json!({
            "step_index": 0,
            "source": "SYSTEM",
            "type": "SYSTEM_MESSAGE",
            "content": "Swarm worker after SESSION_META header"
        }),
        json!({
            "step_index": 1,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "content": "Executing background task"
        })
    );
    fs::write(&hdr_path, hdr_lines.as_bytes()).unwrap();

    let hdr_d0 = parse_transcript_incremental(
        AgentSource::Antigravity,
        &hdr_path,
        IncrementalCursor::default(),
    )
    .unwrap();
    assert!(
        hdr_d0.is_subagent,
        "SESSION_META header + step_index:0 SYSTEM_MESSAGE must be is_subagent=true at cursor=0"
    );

    append_bytes(
        &hdr_path,
        format!(
            "{}\n",
            json!({
                "step_index": 2,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "content": "More background work"
            })
        )
        .as_bytes(),
    );
    let hdr_d1 = parse_transcript_incremental(
        AgentSource::Antigravity,
        &hdr_path,
        IncrementalCursor {
            byte_offset: hdr_d0.new_byte_offset,
            line_cursor: hdr_d0.new_line_cursor,
        },
    )
    .unwrap();
    assert!(
        hdr_d1.is_subagent,
        "SESSION_META header + step_index:0 SYSTEM_MESSAGE must stay is_subagent=true at cursor>0"
    );

    // Watcher hydration with a legacy active DB row pointing to `hdr_path` must deactivate it!
    let db_path = tmp.path().join("hdr-hydrate.db");
    let canon_hdr = fs::canonicalize(&hdr_path).unwrap_or_else(|_| hdr_path.clone());
    {
        let s = GraftStore::open(&db_path).unwrap();
        let ws = s.get_or_create_workspace(&ws_dir, None).unwrap();
        let topic = s.ensure_active_topic(&ws.id, "Main").unwrap();
        s.upsert_session(UpsertSessionInput {
            workspace_id: Some(ws.id),
            topic_id: Some(topic.id),
            tool: ToolKind::Antigravity,
            external_session_id: Some("conv-hdr-subagent".to_string()),
            log_path: canon_hdr.to_string_lossy().to_string(),
            cwd: Some(ws_dir.to_string_lossy().to_string()),
            input_tokens: 4000,
            output_tokens: 100,
            cached_tokens: 0,
            total_tokens: 4100,
            byte_offset: hdr_d1.new_byte_offset as i64,
            line_cursor: hdr_d1.new_line_cursor as i64,
            epoch: 0,
            is_active: true,
            last_event_at: None,
        })
        .unwrap();
    }
    let watcher = SessionWatcher::start_with_db_path(
        &db_path,
        WatcherConfig {
            roots: vec![WatchRoot::new(AgentSource::Antigravity, &ag_root)],
            fallback_scan_ms: 80,
            scan_on_start: true,
            initial_scan_max_age_secs: None,
            ..WatcherConfig::default()
        },
    )
    .unwrap();
    tokio::time::sleep(Duration::from_millis(160)).await;
    {
        let s = GraftStore::open(&db_path).unwrap();
        let row = s
            .get_session_by_log_path(&canon_hdr.to_string_lossy())
            .unwrap()
            .expect("legacy row exists");
        assert!(
            !row.is_active,
            "watcher hydration must deactivate header+step0 subagent session cleanly"
        );
    }
    watcher.shutdown().await;

    // 4. Finding 2: Multi-chunk translation error handling:
    //    (a) Chunk 1 succeeds + Chunk 2 fails -> Ok(partial stats: 16 translated, 4 skipped_errors).
    //    (b) Chunk 1 fails + Chunk 2 returns empty/invalid entries (0 translated) -> Err!
    //    (c) All chunks fail -> Err!
    let make_20_node_topic = |store: &Arc<Mutex<GraftStore>>, name: &str| -> String {
        let g = store.lock().unwrap();
        let ws = g
            .get_or_create_workspace(format!("/workspace/r2-chunk-{name}"), None)
            .unwrap();
        let topic = g.create_topic(&ws.id, name, "", true).unwrap();
        for i in 0..20_usize {
            let mut input = CreateNodeInput::new(
                &ws.id,
                &topic.id,
                NodeKind::Proposal,
                format!("English proposal {name}-{i}"),
            );
            input.detail = format!("Detailed English rationale {i}");
            g.create_node(input).unwrap();
        }
        topic.id
    };

    let store = Arc::new(Mutex::new(GraftStore::open_in_memory().unwrap()));

    // (a) Chunk 1 succeeds (16 nodes), Chunk 2 exits with code 1 -> Ok partial progress!
    let topic_a = make_20_node_topic(&store, "partial-ok");
    let count_a = tmp.path().join("count-a.txt");
    let cli_a = write_executable_script(
        tmp.path(),
        "cli-chunk-partial",
        &format!(
            r#"#!/usr/bin/env python3
import json, os, sys
data = sys.stdin.read()
n = int(open("{cnt}").read().strip()) if os.path.exists("{cnt}") else 0
open("{cnt}", "w").write(str(n + 1))
if n == 1:
    sys.stderr.write("chunk 2 transient rate limit\n")
    sys.exit(1)
idx = data.rfind("{{\"nodes\":")
payload = json.loads(data[idx:])
out = [{{"id": item["id"], "title": "译-" + item["title"], "detail": "详-" + item["detail"], "verdict_reason": None}} for item in payload["nodes"]]
print(json.dumps({{"status": "SUCCESS", "response": json.dumps({{"translations": out}})}}))
"#,
            cnt = count_a.display()
        ),
    );
    let distiller_a = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::AgyCli,
        cli_path: Some(cli_a.to_string_lossy().to_string()),
        model: String::new(),
        ..DistillerConfig::default()
    })
    .unwrap();
    let stats_a = translate_topic_nodes(Arc::clone(&store), &distiller_a, &topic_a, "zh-CN")
        .await
        .expect("partial progress (chunk 1 ok, chunk 2 failed) must return Ok(stats)");
    assert_eq!(stats_a.translated, 16);
    assert_eq!(stats_a.skipped_errors, 4);
    assert_eq!(
        store
            .lock()
            .unwrap()
            .list_translations_for_topic(&topic_a, "zh-CN")
            .unwrap()
            .len(),
        16
    );

    // (b) Chunk 1 fails (exit 1), Chunk 2 returns valid JSON with 0 valid persisted entries
    //     (empty list / unknown IDs / empty title) -> MUST return Err (never swallow error)!
    let topic_b = make_20_node_topic(&store, "fail-plus-empty");
    let count_b = tmp.path().join("count-b.txt");
    let cli_b = write_executable_script(
        tmp.path(),
        "cli-chunk-fail-empty",
        &format!(
            r#"#!/usr/bin/env python3
import json, os, sys
_ = sys.stdin.read()
n = int(open("{cnt}").read().strip()) if os.path.exists("{cnt}") else 0
open("{cnt}", "w").write(str(n + 1))
if n == 0:
    sys.stderr.write("chunk 1 backend unavailable\n")
    sys.exit(1)
print(json.dumps({{"status": "SUCCESS", "response": json.dumps({{"translations": [{{"id": "bogus-id", "title": "Ignored"}}]}} )}}))
"#,
            cnt = count_b.display()
        ),
    );
    let distiller_b = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::AgyCli,
        cli_path: Some(cli_b.to_string_lossy().to_string()),
        model: String::new(),
        ..DistillerConfig::default()
    })
    .unwrap();
    let err_b = translate_topic_nodes(Arc::clone(&store), &distiller_b, &topic_b, "zh-CN")
        .await
        .expect_err("chunk 1 failure + chunk 2 zero persisted translations must return Err");
    assert!(
        err_b.to_string().contains("chunk 1 backend unavailable"),
        "expected chunk 1 failure message, got: {err_b}"
    );

    // (c) All chunks fail -> MUST return Err!
    let topic_c = make_20_node_topic(&store, "all-fail");
    let cli_c = write_executable_script(
        tmp.path(),
        "cli-chunk-all-fail",
        "#!/bin/sh\ncat >/dev/null\necho 'all chunks offline' >&2\nexit 1\n",
    );
    let distiller_c = Distiller::new(DistillerConfig {
        enabled: true,
        provider: DistillerProvider::AgyCli,
        cli_path: Some(cli_c.to_string_lossy().to_string()),
        model: String::new(),
        ..DistillerConfig::default()
    })
    .unwrap();
    let err_c = translate_topic_nodes(Arc::clone(&store), &distiller_c, &topic_c, "zh-CN")
        .await
        .expect_err("all chunks failing must return Err");
    assert!(
        err_c.to_string().contains("all chunks offline"),
        "expected failure message, got: {err_c}"
    );
}
