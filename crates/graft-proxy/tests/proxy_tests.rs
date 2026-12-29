//! Comprehensive unit & end-to-end integration tests for `graft-proxy`:
//! - OpenAI Responses API (`/v1/responses`) tool-pair & `previous_response_id` delta safety
//! - OpenAI Chat Completions (`/v1/chat/completions`) `tool_calls`/`tool` pairing safety
//! - Anthropic Messages API (`/v1/messages`) `tool_use`/`tool_result` pairing & strict role alternation
//! - Epoch-pinned KV Prompt Cache prefix byte-identity, instant human-rejection revision refresh,
//!   empty-graph handling, manual fold trigger, conversation isolation, rewind recovery, & Epoch 2 sawtooth wave
//! - End-to-end loopback HTTP/SSE proxy against a mock Axum upstream verifying real incremental
//!   SSE streaming passthrough, header forwarding, secret redaction, telemetry & clean shutdown.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use futures_util::StreamExt;
use graft_core::{CreateNodeInput, GraftStore, NodeKind, NodeStatus, VerdictBy};
use graft_proxy::{
    build_upstream_url, estimate_json_tokens, is_self_loop_url, sanitize_headers_for_log,
    ApiFormat, GraftStoreBriefProvider, NoopBriefProvider, ProxyError, ProxyEvent, ProxyServer,
    ProxyServerConfig, ProxyTelemetryState, RewriteContext, SawtoothConfig, SawtoothRewriter,
    MAX_KEEP_RECENT_TURNS, MAX_TELEMETRY_POINTS, MIN_KEEP_RECENT_TURNS,
};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::mpsc;

// =============================================================================
// Test Helpers
// =============================================================================

struct PopulatedStore {
    store: Arc<Mutex<GraftStore>>,
    workspace_id: String,
    workspace_path: String,
    proposal_node_id: String,
}

fn setup_populated_store(workspace_path: &str) -> PopulatedStore {
    let store = GraftStore::open_in_memory().expect("in-memory GraftStore");
    let ws = store
        .get_or_create_workspace(workspace_path, Some("graft-test"))
        .expect("workspace");
    let topic = store
        .create_topic(
            &ws.id,
            "Sawtooth Proxy Rollout",
            "Keep long agent windows fast without compacting",
            true,
        )
        .expect("topic");

    let mut goal = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Goal,
        "Preserve 200-turn coding windows with zero compaction",
    );
    goal.status = NodeStatus::Accepted;
    goal.human_locked = true;
    goal.verdict_by = Some(VerdictBy::Human);
    store.create_node(goal).expect("goal node");

    let mut redline = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::RedLine,
        "Never modify existing user Codex default model_provider",
    );
    redline.status = NodeStatus::Accepted;
    redline.is_global_redline = true;
    redline.human_locked = true;
    redline.verdict_by = Some(VerdictBy::Human);
    redline.verdict_reason = Some("Must remain strictly isolated under [profiles.graft]".into());
    store.create_node(redline).expect("redline node");

    let mut proposal = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Proposal,
        "Buffer full SSE responses before forwarding",
    );
    proposal.status = NodeStatus::Proposed;
    proposal.detail = "Candidate design to parse SSE deltas on the fly".into();
    let prop_node = store.create_node(proposal).expect("proposal node");

    PopulatedStore {
        store: Arc::new(Mutex::new(store)),
        workspace_id: ws.id,
        workspace_path: ws.root_path,
        proposal_node_id: prop_node.id,
    }
}

fn padding(label: &str, words: usize) -> String {
    let mut s = format!("[{label}] ");
    for i in 0..words {
        s.push_str("context_token_");
        s.push_str(&i.to_string());
        s.push(' ');
    }
    s
}

fn to_bytes(val: &Value) -> Bytes {
    Bytes::from(serde_json::to_vec(val).expect("serialize test json"))
}

fn from_bytes(bytes: &Bytes) -> Value {
    serde_json::from_slice(bytes).expect("parse rewritten json")
}

fn assert_anthropic_invariants(messages: &[Value]) {
    assert!(!messages.is_empty(), "Anthropic messages must be non-empty");
    assert_eq!(
        messages[0].get("role").and_then(Value::as_str),
        Some("user"),
        "Anthropic messages must start with role=user"
    );

    // 1. Strict alternating roles user/assistant/user/assistant...
    for (idx, pair) in messages.windows(2).enumerate() {
        let r0 = pair[0].get("role").and_then(Value::as_str).unwrap_or("");
        let r1 = pair[1].get("role").and_then(Value::as_str).unwrap_or("");
        assert_ne!(
            r0, r1,
            "Anthropic role alternation violated at index {idx}->{}: both `{r0}`",
            idx + 1
        );
    }

    // 2. Every tool_use in assistant[i] must have matching tool_result in user[i+1],
    //    and every tool_result in user[j] must match a tool_use in assistant[j-1].
    for (idx, msg) in messages.iter().enumerate() {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        let Some(blocks) = msg.get("content").and_then(Value::as_array) else {
            continue;
        };
        if role == "assistant" {
            let tool_use_ids: Vec<&str> = blocks
                .iter()
                .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_use"))
                .filter_map(|b| b.get("id").and_then(Value::as_str))
                .collect();
            if !tool_use_ids.is_empty() {
                let next = messages
                    .get(idx + 1)
                    .expect("assistant tool_use must be followed by user tool_result");
                assert_eq!(next.get("role").and_then(Value::as_str), Some("user"));
                let next_blocks = next
                    .get("content")
                    .and_then(Value::as_array)
                    .expect("tool_result content array");
                for tu_id in tool_use_ids {
                    let matched = next_blocks.iter().any(|b| {
                        b.get("type").and_then(Value::as_str) == Some("tool_result")
                            && b.get("tool_use_id").and_then(Value::as_str) == Some(tu_id)
                    });
                    assert!(matched, "missing tool_result for tool_use `{tu_id}`");
                }
            }
        } else if role == "user" {
            let tool_result_ids: Vec<&str> = blocks
                .iter()
                .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
                .filter_map(|b| b.get("tool_use_id").and_then(Value::as_str))
                .collect();
            if !tool_result_ids.is_empty() {
                assert!(idx > 0, "user tool_result cannot be at index 0");
                let prev = &messages[idx - 1];
                assert_eq!(prev.get("role").and_then(Value::as_str), Some("assistant"));
                let prev_blocks = prev
                    .get("content")
                    .and_then(Value::as_array)
                    .expect("preceding assistant content array");
                for tr_id in tool_result_ids {
                    let matched = prev_blocks.iter().any(|b| {
                        b.get("type").and_then(Value::as_str) == Some("tool_use")
                            && b.get("id").and_then(Value::as_str) == Some(tr_id)
                    });
                    assert!(matched, "orphaned tool_result `{tr_id}` without preceding tool_use");
                }
            }
        }
    }
}

fn assert_responses_tool_pairs_intact(input: &[Value]) {
    let mut seen_calls = std::collections::HashSet::new();
    for item in input {
        let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
        match item_type {
            "function_call" | "custom_tool_call" | "local_shell_call" | "computer_call" => {
                if let Some(cid) = item.get("call_id").and_then(Value::as_str) {
                    seen_calls.insert(cid.to_string());
                }
            }
            "function_call_output"
            | "custom_tool_call_output"
            | "local_shell_call_output"
            | "computer_call_output" => {
                let cid = item
                    .get("call_id")
                    .and_then(Value::as_str)
                    .expect("output has call_id");
                assert!(
                    seen_calls.contains(cid),
                    "orphaned {item_type} with call_id `{cid}` in rewritten Responses input!"
                );
            }
            _ => {}
        }
    }

    // Also verify every kept call has its output present.
    let mut seen_outputs = std::collections::HashSet::new();
    for item in input {
        let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
        if matches!(
            item_type,
            "function_call_output"
                | "custom_tool_call_output"
                | "local_shell_call_output"
                | "computer_call_output"
        ) {
            if let Some(cid) = item.get("call_id").and_then(Value::as_str) {
                seen_outputs.insert(cid.to_string());
            }
        }
    }
    for cid in &seen_calls {
        assert!(
            seen_outputs.contains(cid),
            "call `{cid}` kept without its matching output!"
        );
    }
}

fn assert_chat_tool_pairs_intact(messages: &[Value]) {
    let mut declared_ids = std::collections::HashSet::new();
    let mut answered_ids = std::collections::HashSet::new();
    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "assistant" {
            if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    if let Some(id) = tc.get("id").and_then(Value::as_str) {
                        declared_ids.insert(id.to_string());
                    }
                }
            }
        } else if role == "tool" {
            let cid = msg
                .get("tool_call_id")
                .and_then(Value::as_str)
                .expect("tool message has tool_call_id");
            assert!(
                declared_ids.contains(cid),
                "orphaned chat tool message for `{cid}` without preceding assistant.tool_calls!"
            );
            answered_ids.insert(cid.to_string());
        }
    }
    assert_eq!(
        declared_ids, answered_ids,
        "all kept assistant.tool_calls must have matching tool responses"
    );
}

// =============================================================================
// 1. OpenAI Responses API Tests
// =============================================================================

#[test]
fn openai_responses_preserves_function_and_custom_tool_pairs_and_reasoning() {
    let env = setup_populated_store("/tmp/graft-test-responses");
    let provider = Arc::new(GraftStoreBriefProvider::new(Arc::clone(&env.store)));
    let rewriter = SawtoothRewriter::new(provider);

    let config = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 600,
        keep_recent_turns: 3,
        brief_token_budget: 600,
        active_workspace_path: Some(env.workspace_path.clone()),
        ..SawtoothConfig::default()
    };

    let payload = json!({
        "model": "gpt-5-codex",
        "instructions": "You are Codex. Follow workspace redlines strictly.",
        "prompt_cache_key": "codex-conv-001",
        "input": [
            // Leading developer message (must be preserved before synthetic brief)
            { "type": "message", "role": "developer", "content": [{ "type": "input_text", "text": "Workspace root: /tmp/graft-test-responses" }] },
            // Older turns (will be folded)
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": padding("old_u1", 100) }] },
            { "type": "reasoning", "id": "rs_old", "summary": [{ "type": "summary_text", "text": padding("old_reason", 80) }] },
            { "type": "function_call", "call_id": "call_old_1", "name": "shell", "arguments": "{\"cmd\":\"ls\"}" },
            { "type": "function_call_output", "call_id": "call_old_1", "output": padding("old_out", 100) },
            { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": padding("old_a1", 80) }] },
            // Recent atomic unit #1: reasoning + parallel function_call + custom_tool_call with out-of-order outputs!
            { "type": "reasoning", "id": "rs_keep_1", "summary": [{ "type": "summary_text", "text": "Planning parallel edit + test" }] },
            { "type": "function_call", "call_id": "call_keep_fn", "name": "read_file", "arguments": "{\"path\":\"src/lib.rs\"}" },
            { "type": "custom_tool_call", "call_id": "call_keep_custom", "name": "apply_patch", "input": "*** Begin Patch\n*** End Patch" },
            { "type": "custom_tool_call_output", "call_id": "call_keep_custom", "output": "Patch applied cleanly" },
            { "type": "function_call_output", "call_id": "call_keep_fn", "output": "pub fn lib() {}" },
            // Recent atomic unit #2: assistant summary
            { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": "Applied patch and inspected lib.rs." }] },
            // Recent atomic unit #3: user follow-up
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "Now run cargo clippy." }] }
        ]
    });

    let outcome = rewriter
        .rewrite_request(
            to_bytes(&payload),
            RewriteContext {
                format: ApiFormat::OpenAiResponses,
                session_hint: None,
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .expect("rewrite responses");

    assert!(outcome.rewritten);
    assert!(outcome.folded);
    assert_eq!(outcome.epoch_number, 1);
    assert!(outcome.sent_tokens < outcome.raw_tokens);

    let rewritten = from_bytes(&outcome.body);
    assert_eq!(
        rewritten["instructions"],
        "You are Codex. Follow workspace redlines strictly."
    );
    let out_input = rewritten["input"].as_array().expect("input array");

    // Index 0: leading developer message preserved verbatim
    assert_eq!(out_input[0]["role"], "developer");
    // Index 1: synthetic Graft brief containing compiled goal & redline
    assert_eq!(out_input[1]["role"], "user");
    let brief_text = out_input[1]["content"][0]["text"].as_str().expect("brief text");
    assert!(brief_text.contains("[GRAFT CONTEXT BRIEF — EPOCH 1"));
    assert!(brief_text.contains("Never modify existing user Codex default model_provider"));
    assert!(brief_text.contains("Preserve 200-turn coding windows"));

    // Index 2: MUST start cleanly at `rs_keep_1` (reasoning stays attached to its calls!)
    assert_eq!(out_input[2]["type"], "reasoning");
    assert_eq!(out_input[2]["id"], "rs_keep_1");

    // Verify all kept function_call / custom_tool_call pairs are 100% intact and old ones folded.
    assert_responses_tool_pairs_intact(out_input);
    let serialized = serde_json::to_string(out_input).unwrap();
    assert!(!serialized.contains("call_old_1"));
    assert!(serialized.contains("call_keep_fn"));
    assert!(serialized.contains("call_keep_custom"));
}

#[test]
fn openai_responses_never_mutates_previous_response_id_delta() {
    let rewriter = SawtoothRewriter::new(Arc::new(NoopBriefProvider));
    let config = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 10, // Very low threshold to guarantee fold would trigger if allowed
        keep_recent_turns: 2,
        ..SawtoothConfig::default()
    };

    let delta_payload = json!({
        "model": "gpt-5-codex",
        "previous_response_id": "resp_01JXYZ_STATEFUL_THREAD",
        "input": [
            { "type": "function_call_output", "call_id": "call_prev_1", "output": padding("big_tool_out", 120) },
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "Continue" }] }
        ]
    });
    let original_bytes = to_bytes(&delta_payload);

    let outcome = rewriter
        .rewrite_request(
            original_bytes.clone(),
            RewriteContext {
                format: ApiFormat::OpenAiResponses,
                session_hint: Some("sess-delta"),
                workspace_hint: None,
                force_manual_fold: true, // Even manual fold must NEVER corrupt a delta!
            },
            &config,
        )
        .expect("passthrough delta");

    assert!(!outcome.rewritten);
    assert!(!outcome.folded);
    assert!(!outcome.manual_fold_consumed);
    assert_eq!(outcome.epoch_number, 0);
    assert_eq!(outcome.passthrough_reason, Some("previous_response_id_delta"));
    assert_eq!(
        outcome.body, original_bytes,
        "previous_response_id delta must be 100% byte-untouched"
    );
}

#[test]
fn below_threshold_passthrough_is_byte_for_byte_identical() {
    let rewriter = SawtoothRewriter::new(Arc::new(NoopBriefProvider));
    let config = SawtoothConfig::default(); // 45_000 threshold

    // Intentionally quirky whitespace & key ordering to prove literally zero re-serialization occurs.
    let raw_str = r#"{  "z_custom": true,   "model": "gpt-5", "messages": [ {"role": "user", "content": "hi"} ] }"#;
    let raw_bytes = Bytes::from_static(raw_str.as_bytes());

    let outcome = rewriter
        .rewrite_request(
            raw_bytes.clone(),
            RewriteContext {
                format: ApiFormat::OpenAiChatCompletions,
                session_hint: None,
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .expect("passthrough");

    assert!(!outcome.rewritten);
    assert_eq!(outcome.epoch_number, 0);
    assert_eq!(outcome.passthrough_reason, Some("below_threshold"));
    assert_eq!(outcome.body, raw_bytes);
}

// =============================================================================
// 2. OpenAI Chat Completions Tests
// =============================================================================

#[test]
fn openai_chat_completions_preserves_leading_system_and_tool_call_pairs() {
    let env = setup_populated_store("/tmp/graft-test-chat");
    let provider = Arc::new(GraftStoreBriefProvider::new(Arc::clone(&env.store)));
    let rewriter = SawtoothRewriter::new(provider);

    let config = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 550,
        keep_recent_turns: 3,
        brief_token_budget: 600,
        active_workspace_path: Some(env.workspace_path.clone()),
        ..SawtoothConfig::default()
    };

    let payload = json!({
        "model": "gpt-4.1",
        "messages": [
            { "role": "system", "content": "You are a disciplined Rust engineer." },
            { "role": "developer", "content": "Always run clippy -D warnings." },
            // Old turns to fold
            { "role": "user", "content": padding("chat_u1", 100) },
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    { "id": "tc_old_1", "type": "function", "function": { "name": "grep", "arguments": "{}" } }
                ]
            },
            { "role": "tool", "tool_call_id": "tc_old_1", "content": padding("old_grep", 100) },
            { "role": "assistant", "content": padding("chat_a1", 100) },
            // Kept unit #1: parallel tool_calls with out-of-order tool results
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    { "id": "tc_keep_a", "type": "function", "function": { "name": "read", "arguments": "{\"p\":\"a.rs\"}" } },
                    { "id": "tc_keep_b", "type": "function", "function": { "name": "read", "arguments": "{\"p\":\"b.rs\"}" } }
                ]
            },
            { "role": "tool", "tool_call_id": "tc_keep_b", "content": "contents of b.rs" },
            { "role": "tool", "tool_call_id": "tc_keep_a", "content": "contents of a.rs" },
            // Kept unit #2
            { "role": "assistant", "content": "Both files checked." },
            // Kept unit #3
            { "role": "user", "content": "Proceed with refactor." }
        ]
    });

    let outcome = rewriter
        .rewrite_request(
            to_bytes(&payload),
            RewriteContext {
                format: ApiFormat::OpenAiChatCompletions,
                session_hint: Some("chat-sess-1"),
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .expect("rewrite chat");

    assert!(outcome.rewritten);
    assert_eq!(outcome.epoch_number, 1);

    let rewritten = from_bytes(&outcome.body);
    let msgs = rewritten["messages"].as_array().expect("messages array");

    // Both leading system & developer messages must remain intact at indices 0 and 1.
    assert_eq!(msgs[0]["role"], "system");
    assert_eq!(msgs[1]["role"], "developer");
    // Index 2: pinned Graft brief
    assert_eq!(msgs[2]["role"], "user");
    assert!(msgs[2]["content"]
        .as_str()
        .unwrap()
        .contains("Never modify existing user Codex default model_provider"));
    // Index 3: kept parallel assistant tool_calls followed by both tool outputs
    assert_eq!(msgs[3]["role"], "assistant");
    assert_eq!(msgs[4]["role"], "tool");
    assert_eq!(msgs[5]["role"], "tool");

    assert_chat_tool_pairs_intact(msgs);
    let s = serde_json::to_string(msgs).unwrap();
    assert!(!s.contains("tc_old_1"));
    assert!(s.contains("tc_keep_a"));
    assert!(s.contains("tc_keep_b"));
}

// =============================================================================
// 3. Anthropic Messages API Tests (tool_use/tool_result + Strict Alternation)
// =============================================================================

#[test]
fn anthropic_messages_preserves_tool_use_pairs_and_strict_role_alternation() {
    let env = setup_populated_store("/tmp/graft-test-anthropic");
    let provider = Arc::new(GraftStoreBriefProvider::new(Arc::clone(&env.store)));
    let rewriter = SawtoothRewriter::new(provider);

    // Case A: Cutoff lands on an `assistant(tool_use)` inside an autonomous tool loop!
    // Expected: [user(brief), assistant(tool_use), user(tool_result), assistant(text), user(prompt)]
    let config_a = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 500,
        keep_recent_turns: 3,
        brief_token_budget: 500,
        active_workspace_path: Some(env.workspace_path.clone()),
        ..SawtoothConfig::default()
    };

    let payload_a = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 4096,
        "system": [{ "type": "text", "text": "You are Claude Code." }],
        "metadata": { "user_id": "user_abc_session_loop_a" },
        "messages": [
            { "role": "user", "content": padding("anth_u1", 90) },
            {
                "role": "assistant",
                "content": [
                    { "type": "text", "text": padding("anth_t1", 60) },
                    { "type": "tool_use", "id": "toolu_old_1", "name": "Bash", "input": { "command": "ls" } }
                ]
            },
            {
                "role": "user",
                "content": [
                    { "type": "tool_result", "tool_use_id": "toolu_old_1", "content": padding("anth_res1", 90) }
                ]
            },
            // Kept unit #1: multi-tool_use assistant + multi-tool_result user
            {
                "role": "assistant",
                "content": [
                    { "type": "tool_use", "id": "toolu_keep_1", "name": "Read", "input": { "path": "a.rs" } },
                    { "type": "tool_use", "id": "toolu_keep_2", "name": "Read", "input": { "path": "b.rs" } }
                ]
            },
            {
                "role": "user",
                "content": [
                    { "type": "tool_result", "tool_use_id": "toolu_keep_1", "content": "fn a() {}" },
                    { "type": "tool_result", "tool_use_id": "toolu_keep_2", "content": "fn b() {}" }
                ]
            },
            // Kept unit #2
            { "role": "assistant", "content": "Read both files cleanly." },
            // Kept unit #3
            { "role": "user", "content": "Now write unit tests." }
        ]
    });

    let outcome_a = rewriter
        .rewrite_request(
            to_bytes(&payload_a),
            RewriteContext {
                format: ApiFormat::AnthropicMessages,
                session_hint: None,
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config_a,
        )
        .expect("rewrite anthropic case A");

    assert!(outcome_a.rewritten);
    let rewritten_a = from_bytes(&outcome_a.body);
    assert_eq!(rewritten_a["system"], payload_a["system"]);
    let msgs_a = rewritten_a["messages"].as_array().unwrap();
    assert_anthropic_invariants(msgs_a);
    // Starts directly with [user(brief), assistant(tool_use_keep), user(tool_result_keep), assistant, user]
    assert_eq!(msgs_a.len(), 5);
    assert_eq!(msgs_a[0]["role"], "user");
    assert_eq!(msgs_a[1]["role"], "assistant");
    let dumped_a = serde_json::to_string(msgs_a).unwrap();
    assert!(!dumped_a.contains("toolu_old_1"));
    assert!(dumped_a.contains("toolu_keep_1"));
    assert!(dumped_a.contains("toolu_keep_2"));

    // Case B: Cutoff lands on a plain `user` message!
    // Expected: [user(brief), assistant(synthetic_ack), user(kept), assistant(kept), user(kept)]
    let config_b = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 450,
        keep_recent_turns: 3,
        brief_token_budget: 500,
        active_workspace_path: Some(env.workspace_path.clone()),
        ..SawtoothConfig::default()
    };

    let payload_b = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 4096,
        "metadata": { "user_id": "user_abc_session_plain_b" },
        "messages": [
            { "role": "user", "content": padding("u0", 90) },
            { "role": "assistant", "content": padding("a0", 90) },
            { "role": "user", "content": padding("u1", 90) },
            { "role": "assistant", "content": padding("a1", 90) },
            // Last 3 units start on a `user` message:
            { "role": "user", "content": "Focus on proxy tests now." },
            { "role": "assistant", "content": "Writing proxy tests." },
            { "role": "user", "content": "Make sure alternation is verified." }
        ]
    });

    let outcome_b = rewriter
        .rewrite_request(
            to_bytes(&payload_b),
            RewriteContext {
                format: ApiFormat::AnthropicMessages,
                session_hint: None,
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config_b,
        )
        .expect("rewrite anthropic case B");

    assert!(outcome_b.rewritten);
    let rewritten_b = from_bytes(&outcome_b.body);
    let msgs_b = rewritten_b["messages"].as_array().unwrap();
    assert_anthropic_invariants(msgs_b);
    // [user(brief), assistant(ack), user("Focus..."), assistant("Writing..."), user("Make sure...")]
    assert_eq!(msgs_b.len(), 5);
    assert_eq!(msgs_b[0]["role"], "user");
    assert_eq!(msgs_b[1]["role"], "assistant");
    assert_eq!(msgs_b[2]["role"], "user");
    assert_eq!(msgs_b[2]["content"], "Focus on proxy tests now.");
}

// =============================================================================
// 4. Epoch KV Prompt Cache Byte-Identity, Instant Human-Rejection Refresh,
//    and Second-Epoch Sawtooth Wave Advance
// =============================================================================

#[test]
fn epoch_prefix_byte_identity_instant_rejection_refresh_and_second_epoch_sawtooth() {
    let env = setup_populated_store("/tmp/graft-test-kv-cache");
    let provider = Arc::new(GraftStoreBriefProvider::new(Arc::clone(&env.store)));
    let rewriter = SawtoothRewriter::new(provider);

    let config = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 900,
        keep_recent_turns: 2,
        brief_token_budget: 400,
        active_workspace_path: Some(env.workspace_path.clone()),
        ..SawtoothConfig::default()
    };

    let mut messages = vec![
        json!({ "role": "system", "content": "System prompt stays pinned." }),
        json!({ "role": "user", "content": padding("t1_u", 20) }),
        json!({ "role": "assistant", "content": padding("t1_a", 20) }),
    ];

    let send = |msgs: &[Value]| {
        let req = json!({
            "model": "gpt-5",
            "messages": msgs
        });
        rewriter
            .rewrite_request(
                to_bytes(&req),
                RewriteContext {
                    format: ApiFormat::OpenAiChatCompletions,
                    session_hint: Some("kv-cache-session"),
                    workspace_hint: None,
                    force_manual_fold: false,
                },
                &config,
            )
            .expect("rewrite turn")
    };

    // Turn 1: below threshold -> untouched passthrough, Epoch 0.
    let t1 = send(&messages);
    assert!(!t1.rewritten);
    assert_eq!(t1.epoch_number, 0);

    // Grow conversation past 900-token threshold, ending with short recent turns so post-fold
    // footprint sits around ~250 tokens (classic 3x sawtooth headroom).
    for i in 2..=6 {
        messages.push(json!({ "role": "user", "content": padding(&format!("t{i}_u"), 45) }));
        messages.push(json!({ "role": "assistant", "content": padding(&format!("t{i}_a"), 45) }));
    }
    messages.push(json!({ "role": "assistant", "content": "Ready for turn 7." }));
    messages.push(json!({ "role": "user", "content": "Turn 7 prompt" }));

    // Turn 2: crosses threshold -> Epoch 1 fold!
    let t2 = send(&messages);
    assert!(t2.rewritten);
    assert_eq!(t2.epoch_number, 1);
    assert!(!t2.brief_refreshed);
    let cutoff_e1 = t2.cutoff_index.expect("epoch 1 cutoff");
    assert!(t2.sent_tokens < config.fold_threshold_tokens);
    let t2_msgs = from_bytes(&t2.body)["messages"].as_array().unwrap().clone();

    // Turn 3: append 1 exchange (stays below threshold) -> MUST reuse exact byte-identical prefix!
    messages.push(json!({ "role": "assistant", "content": "Turn 7 reply" }));
    messages.push(json!({ "role": "user", "content": "Turn 8 prompt" }));
    let t3 = send(&messages);
    assert!(t3.rewritten);
    assert_eq!(t3.epoch_number, 1);
    assert_eq!(t3.cutoff_index, Some(cutoff_e1));
    assert!(!t3.brief_refreshed);
    let t3_msgs = from_bytes(&t3.body)["messages"].as_array().unwrap().clone();

    // KV Prompt Cache Proof: EVERY message in `0..t2_msgs.len()` MUST serialize identically!
    assert_eq!(t3_msgs.len(), t2_msgs.len() + 2);
    for idx in 0..t2_msgs.len() {
        let b2 = serde_json::to_vec(&t2_msgs[idx]).unwrap();
        let b3 = serde_json::to_vec(&t3_msgs[idx]).unwrap();
        assert_eq!(
            b2, b3,
            "KV Cache prefix drifted at message index {idx} between consecutive turns in Epoch 1!"
        );
    }

    // Human clicks REJECT on the Proposal node in Graft UI -> bumps `topic.revision`!
    {
        let store = env.store.lock().unwrap();
        let outcome = store
            .reject_node(
                &env.proposal_node_id,
                "Buffering SSE violates zero-latency streaming requirement",
                VerdictBy::Human,
                true,
            )
            .expect("reject proposal node");
        assert!(outcome.topic_revision > 1);
    }

    // Turn 4: immediately picks up the human rejection redline on the VERY NEXT TURN!
    messages.push(json!({ "role": "assistant", "content": "Turn 8 reply" }));
    messages.push(json!({ "role": "user", "content": "Turn 9 prompt" }));
    let t4 = send(&messages);
    assert!(t4.rewritten);
    assert!(
        t4.brief_refreshed,
        "topic.revision bump must trigger instant brief refresh"
    );
    assert_eq!(t4.cutoff_index, Some(cutoff_e1));
    let t4_msgs = from_bytes(&t4.body)["messages"].as_array().unwrap().clone();
    let refreshed_brief = t4_msgs[1]["content"].as_str().unwrap();
    assert!(
        refreshed_brief.contains("Buffer full SSE responses before forwarding")
            && refreshed_brief.contains("Buffering SSE violates zero-latency streaming requirement"),
        "refreshed brief must immediately carry human rejection rationale; got:\n{refreshed_brief}"
    );
    assert_ne!(t4_msgs[1], t3_msgs[1]);

    // Turn 5: with no further revision changes, prefix re-locks byte-identically to Turn 4!
    messages.push(json!({ "role": "assistant", "content": "Turn 9 reply" }));
    messages.push(json!({ "role": "user", "content": "Turn 10 prompt" }));
    let t5 = send(&messages);
    assert!(!t5.brief_refreshed);
    let t5_msgs = from_bytes(&t5.body)["messages"].as_array().unwrap().clone();
    for idx in 0..t4_msgs.len() {
        assert_eq!(
            serde_json::to_vec(&t4_msgs[idx]).unwrap(),
            serde_json::to_vec(&t5_msgs[idx]).unwrap(),
            "KV Cache must re-lock byte-identically immediately after revision refresh"
        );
    }

    // Grow conversation again so rewritten `history[cutoff_e1..]` crosses 450 tokens -> Epoch 2!
    for i in 11..=16 {
        messages.push(json!({ "role": "assistant", "content": padding(&format!("e2_a{i}"), 45) }));
        messages.push(json!({ "role": "user", "content": padding(&format!("e2_u{i}"), 45) }));
    }
    let t6 = send(&messages);
    assert!(t6.rewritten);
    assert_eq!(
        t6.epoch_number, 2,
        "crossing threshold again must advance cleanly to Epoch 2"
    );
    let cutoff_e2 = t6.cutoff_index.expect("epoch 2 cutoff");
    assert!(
        cutoff_e2 > cutoff_e1,
        "Epoch 2 cutoff ({cutoff_e2}) must advance strictly past Epoch 1 cutoff ({cutoff_e1})"
    );
    assert!(
        t6.sent_tokens < t6.raw_tokens / 2,
        "Epoch 2 fold should produce sharp sawtooth drop (raw={}, sent={})",
        t6.raw_tokens,
        t6.sent_tokens
    );
}

#[test]
fn empty_graph_folds_gracefully_and_upgrades_when_first_node_arrives() {
    let store = Arc::new(Mutex::new(
        GraftStore::open_in_memory().expect("in-memory store"),
    ));
    let (ws_id, ws_path, topic_id) = {
        let s = store.lock().unwrap();
        let ws = s
            .get_or_create_workspace("/tmp/graft-empty-graph", Some("empty"))
            .unwrap();
        let t = s.create_topic(&ws.id, "Fresh Topic", "", true).unwrap();
        (ws.id, ws.root_path, t.id)
    };

    let rewriter = SawtoothRewriter::new(Arc::new(GraftStoreBriefProvider::new(Arc::clone(&store))));
    let config = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 450,
        keep_recent_turns: 2,
        brief_token_budget: 400,
        active_workspace_path: Some(ws_path),
        ..SawtoothConfig::default()
    };

    let mut msgs = vec![
        json!({ "role": "user", "content": padding("u1", 60) }),
        json!({ "role": "assistant", "content": padding("a1", 60) }),
        json!({ "role": "user", "content": padding("u2", 60) }),
        json!({ "role": "assistant", "content": "Short recent reply" }),
        json!({ "role": "user", "content": "Current question" }),
    ];

    // Turn 1: empty graph still folds safely with deterministic placeholder anchor.
    let o1 = rewriter
        .rewrite_request(
            to_bytes(&json!({ "model": "gpt-5", "messages": msgs })),
            RewriteContext {
                format: ApiFormat::OpenAiChatCompletions,
                session_hint: Some("empty-graph-sess"),
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(o1.rewritten);
    assert_eq!(o1.epoch_number, 1);
    let m1 = from_bytes(&o1.body)["messages"].as_array().unwrap().clone();
    assert!(m1[0]["content"]
        .as_str()
        .unwrap()
        .contains("[GRAFT CONTEXT ANCHOR — EPOCH 1"));

    // Turn 2: placeholder stays byte-identical on consecutive turn.
    msgs.push(json!({ "role": "assistant", "content": "Ack" }));
    let o2 = rewriter
        .rewrite_request(
            to_bytes(&json!({ "model": "gpt-5", "messages": msgs })),
            RewriteContext {
                format: ApiFormat::OpenAiChatCompletions,
                session_hint: Some("empty-graph-sess"),
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(!o2.brief_refreshed);
    let m2 = from_bytes(&o2.body)["messages"].as_array().unwrap().clone();
    assert_eq!(m1[0], m2[0]);

    // First node added to the previously empty graph!
    {
        let s = store.lock().unwrap();
        let mut redline = CreateNodeInput::new(
            &ws_id,
            &topic_id,
            NodeKind::RedLine,
            "Do not use unwrap() in production request path",
        );
        redline.status = NodeStatus::Accepted;
        redline.human_locked = true;
        redline.verdict_by = Some(VerdictBy::Human);
        s.create_node(redline).unwrap();
    }

    // Turn 3: immediately upgrades placeholder -> real compiled brief!
    msgs.push(json!({ "role": "user", "content": "Next step" }));
    let o3 = rewriter
        .rewrite_request(
            to_bytes(&json!({ "model": "gpt-5", "messages": msgs })),
            RewriteContext {
                format: ApiFormat::OpenAiChatCompletions,
                session_hint: Some("empty-graph-sess"),
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(o3.brief_refreshed);
    let m3 = from_bytes(&o3.body)["messages"].as_array().unwrap().clone();
    let brief_text = m3[0]["content"].as_str().unwrap();
    assert!(brief_text.contains("[GRAFT CONTEXT BRIEF — EPOCH 1"));
    assert!(brief_text.contains("Do not use unwrap() in production request path"));
}

#[test]
fn conversation_rewind_and_base64_image_token_estimation_safety() {
    // 1. Base64 image payload should NOT inflate text tokens to 100k+.
    let huge_b64 = "A".repeat(400_000);
    let vision_req = json!({
        "model": "claude-sonnet-4-5",
        "messages": [
            {
                "role": "user",
                "content": [
                    { "type": "text", "text": "Describe this screenshot." },
                    { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": huge_b64 } }
                ]
            }
        ]
    });
    let est = estimate_json_tokens(&vision_req);
    assert!(
        est < 5_000,
        "base64 image must not blow up token estimate; got {est}"
    );

    // 2. Rewind safety: if client shrinks history below `pinned_cutoff_index`, rewriter resets cleanly.
    let rewriter = SawtoothRewriter::new(Arc::new(NoopBriefProvider));
    let config = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 300,
        keep_recent_turns: 2,
        ..SawtoothConfig::default()
    };

    let long_msgs = json!({
        "model": "gpt-5",
        "messages": [
            { "role": "user", "content": padding("r1", 60) },
            { "role": "assistant", "content": padding("r2", 60) },
            { "role": "user", "content": padding("r3", 60) },
            { "role": "assistant", "content": "short recent reply" },
            { "role": "user", "content": "latest" }
        ]
    });
    let o1 = rewriter
        .rewrite_request(
            to_bytes(&long_msgs),
            RewriteContext {
                format: ApiFormat::OpenAiChatCompletions,
                session_hint: Some("rewind-sess"),
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(o1.rewritten);
    assert_eq!(o1.cutoff_index, Some(3));

    // User rewinds conversation back to 2 tiny messages -> no panic, clean passthrough!
    let rewound_msgs = json!({
        "model": "gpt-5",
        "messages": [
            { "role": "user", "content": "Short edited prompt" },
            { "role": "assistant", "content": "Short reply" }
        ]
    });
    let o2 = rewriter
        .rewrite_request(
            to_bytes(&rewound_msgs),
            RewriteContext {
                format: ApiFormat::OpenAiChatCompletions,
                session_hint: Some("rewind-sess"),
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(!o2.rewritten);
    assert_eq!(o2.epoch_number, 0);
}

// =============================================================================
// 5. Telemetry Ring Buffer, Config Sanitization & URL Normalization Tests
// =============================================================================

#[test]
fn telemetry_ring_buffer_caps_at_60_and_config_sanitizes_bounds() {
    let raw_cfg = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 0,
        keep_recent_turns: 99,
        brief_token_budget: 1_800,
        active_workspace_path: Some("   ".into()),
        openai_upstream_base_url: " https://api.openai.com/v1/ ".into(),
        anthropic_upstream_base_url: "".into(),
    };
    let clean = raw_cfg.sanitized();
    assert_eq!(clean.fold_threshold_tokens, 1);
    assert_eq!(clean.keep_recent_turns, MAX_KEEP_RECENT_TURNS);
    assert_eq!(clean.active_workspace_path, None);
    assert_eq!(clean.openai_upstream_base_url, "https://api.openai.com/v1");
    assert_eq!(clean.anthropic_upstream_base_url, "https://api.anthropic.com");

    let low = SawtoothConfig {
        keep_recent_turns: 0,
        ..SawtoothConfig::default()
    }
    .sanitized();
    assert_eq!(low.keep_recent_turns, MIN_KEEP_RECENT_TURNS);

    let telemetry = ProxyTelemetryState::new("127.0.0.1:7788", SawtoothConfig::default());
    for i in 1..=75u64 {
        telemetry.record_request(i * 1000, i * 400, i % 3, i % 2 == 0, false);
    }

    let snap = telemetry.snapshot();
    assert_eq!(snap.total_requests, 75);
    assert_eq!(snap.folded_requests, 37);
    assert_eq!(snap.recent_points.len(), MAX_TELEMETRY_POINTS);
    assert_eq!(snap.recent_points.front().unwrap().raw_tokens, 16_000);
    assert_eq!(snap.recent_points.back().unwrap().raw_tokens, 75_000);
    assert_eq!(snap.last_raw_tokens, 75_000);
    assert_eq!(snap.last_sent_tokens, 30_000);
    assert!(snap.total_tokens_saved > 0);
}

#[test]
fn upstream_url_builder_and_header_redaction() {
    assert_eq!(
        build_upstream_url("https://api.openai.com", "/v1/responses").unwrap(),
        "https://api.openai.com/v1/responses"
    );
    assert_eq!(
        build_upstream_url("https://api.openai.com/v1", "/v1/responses").unwrap(),
        "https://api.openai.com/v1/responses"
    );
    assert_eq!(
        build_upstream_url("https://custom.gateway.dev/openai/v1/", "/v1/chat/completions?foo=1")
            .unwrap(),
        "https://custom.gateway.dev/openai/v1/chat/completions?foo=1"
    );
    assert_eq!(
        build_upstream_url("https://api.anthropic.com/v1", "/v1/messages").unwrap(),
        "https://api.anthropic.com/v1/messages"
    );
    assert!(build_upstream_url("ftp://bad.host", "/v1/models").is_err());

    let mut headers = HeaderMap::new();
    headers.insert(
        HeaderName::from_static("authorization"),
        HeaderValue::from_static("Bearer sk-top-secret-12345"),
    );
    headers.insert(
        HeaderName::from_static("x-api-key"),
        HeaderValue::from_static("sk-ant-top-secret-99999"),
    );
    headers.insert(
        HeaderName::from_static("anthropic-version"),
        HeaderValue::from_static("2023-06-01"),
    );
    headers.insert(
        HeaderName::from_static("cookie"),
        HeaderValue::from_static("session=abc"),
    );

    let safe = sanitize_headers_for_log(&headers);
    let dumped = format!("{safe:?}");
    assert!(!dumped.contains("sk-top-secret-12345"));
    assert!(!dumped.contains("sk-ant-top-secret-99999"));
    assert!(!dumped.contains("session=abc"));
    assert!(dumped.contains("2023-06-01"));
    assert!(dumped.contains("[REDACTED]"));
}

// =============================================================================
// 6. End-to-End Local HTTP Proxy + Mock Upstream SSE Axum Server Tests
// =============================================================================

#[derive(Clone)]
struct MockUpstreamState {
    captured_requests: Arc<Mutex<Vec<CapturedUpstreamRequest>>>,
    /// Optional barrier to prove true incremental SSE streaming (chunk 1 reaches client
    /// BEFORE chunk 2 is even emitted by upstream!).
    chunk_gate: Arc<tokio::sync::Notify>,
}

#[derive(Debug, Clone)]
struct CapturedUpstreamRequest {
    path: String,
    authorization: Option<String>,
    x_api_key: Option<String>,
    had_graft_workspace_header: bool,
    body_json: Option<Value>,
}

async fn mock_sse_responses(
    State(state): State<MockUpstreamState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response<Body> {
    let body_json = serde_json::from_slice::<Value>(&body).ok();
    state.captured_requests.lock().unwrap().push(CapturedUpstreamRequest {
        path: "/v1/responses".to_string(),
        authorization: headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string),
        x_api_key: headers
            .get("x-api-key")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string),
        had_graft_workspace_header: headers.contains_key("x-graft-workspace"),
        body_json,
    });

    let (tx, rx) = mpsc::channel::<std::result::Result<Bytes, std::io::Error>>(8);
    let gate = Arc::clone(&state.chunk_gate);
    tokio::spawn(async move {
        let _ = tx
            .send(Ok(Bytes::from_static(
                b"event: response.created\ndata: {\"id\":\"resp_1\"}\n\n",
            )))
            .await;
        // Wait for client to prove it received chunk 1 BEFORE emitting chunk 2!
        let _ = tokio::time::timeout(Duration::from_secs(5), gate.notified()).await;
        let _ = tx
            .send(Ok(Bytes::from_static(
                b"event: response.output_text.delta\ndata: {\"delta\":\"hello \"}\n\n",
            )))
            .await;
        let _ = tx
            .send(Ok(Bytes::from_static(
                b"event: response.output_text.delta\ndata: {\"delta\":\"sawtooth\"}\n\n",
            )))
            .await;
        let _ = tx
            .send(Ok(Bytes::from_static(
                b"event: response.completed\ndata: {\"status\":\"completed\"}\n\n",
            )))
            .await;
    });

    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .header("x-upstream-trace", "mock-sse-ok")
        .body(Body::from_stream(stream))
        .unwrap()
}

async fn mock_anthropic_messages(
    State(state): State<MockUpstreamState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response<Body> {
    let body_json = serde_json::from_slice::<Value>(&body).ok();
    state.captured_requests.lock().unwrap().push(CapturedUpstreamRequest {
        path: "/v1/messages".to_string(),
        authorization: headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string),
        x_api_key: headers
            .get("x-api-key")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string),
        had_graft_workspace_header: headers.contains_key("x-graft-workspace"),
        body_json,
    });

    let sse = concat!(
        "event: message_start\ndata: {\"type\":\"message_start\"}\n\n",
        "event: content_block_delta\ndata: {\"delta\":{\"text\":\"ok\"}}\n\n",
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
    );
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .body(Body::from(sse))
        .unwrap()
}

async fn mock_models(
    State(state): State<MockUpstreamState>,
    headers: HeaderMap,
) -> Json<Value> {
    state.captured_requests.lock().unwrap().push(CapturedUpstreamRequest {
        path: "/v1/models".to_string(),
        authorization: headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string),
        x_api_key: None,
        had_graft_workspace_header: headers.contains_key("x-graft-workspace"),
        body_json: None,
    });
    Json(json!({ "object": "list", "data": [{ "id": "gpt-5-codex" }] }))
}

async fn start_mock_upstream() -> (SocketAddr, MockUpstreamState, tokio::task::JoinHandle<()>) {
    let state = MockUpstreamState {
        captured_requests: Arc::new(Mutex::new(Vec::new())),
        chunk_gate: Arc::new(tokio::sync::Notify::new()),
    };
    let app = Router::new()
        .route("/v1/responses", post(mock_sse_responses))
        .route("/v1/messages", post(mock_anthropic_messages))
        .route("/v1/models", get(mock_models))
        .with_state(state.clone());

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (addr, state, handle)
}

#[tokio::test]
async fn server_rejects_non_loopback_bind_address() {
    let cfg = ProxyServerConfig {
        bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 7788),
        sawtooth: SawtoothConfig::default(),
        ..ProxyServerConfig::default()
    };
    let err = match ProxyServer::start_standalone(cfg).await {
        Ok(_) => panic!("expected non-loopback bind rejection"),
        Err(e) => e,
    };
    assert!(matches!(err, ProxyError::NonLoopbackBind(_)));
}

#[tokio::test]
async fn end_to_end_http_sse_streaming_passthrough_folding_headers_and_telemetry() {
    let env = setup_populated_store("/tmp/graft-e2e-workspace");
    let (upstream_addr, upstream_state, upstream_task) = start_mock_upstream().await;
    let upstream_base = format!("http://{upstream_addr}/v1");

    let sawtooth_cfg = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 300,
        keep_recent_turns: 2,
        brief_token_budget: 500,
        active_workspace_path: Some(env.workspace_path.clone()),
        openai_upstream_base_url: upstream_base.clone(),
        anthropic_upstream_base_url: format!("http://{upstream_addr}"),
    };

    let proxy = ProxyServer::start(
        ProxyServerConfig {
            bind_addr: "127.0.0.1:0".parse().unwrap(),
            sawtooth: sawtooth_cfg,
            ..ProxyServerConfig::default()
        },
        Arc::new(GraftStoreBriefProvider::new(Arc::clone(&env.store))),
        None,
    )
    .await
    .expect("start proxy");

    let mut events_rx = proxy.telemetry().subscribe().expect("events receiver");
    let client = reqwest::Client::new();

    // 1. Health endpoint
    let health: Value = client
        .get(format!("{}/_graft/health", proxy.base_url()))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["running"], true);
    assert_eq!(health["total_requests"], 0);

    // 2. Transparent passthrough `/v1/models` with auth forwarding
    let models_resp = client
        .get(format!("{}/v1/models?limit=1", proxy.base_url()))
        .header("authorization", "Bearer sk-e2e-openai-secret")
        .header("x-graft-workspace", &env.workspace_path)
        .send()
        .await
        .unwrap();
    assert_eq!(models_resp.status(), StatusCode::OK);
    let models_json: Value = models_resp.json().await.unwrap();
    assert_eq!(models_json["data"][0]["id"], "gpt-5-codex");

    {
        let captured = upstream_state.captured_requests.lock().unwrap();
        assert_eq!(captured.len(), 1);
        assert_eq!(
            captured[0].authorization.as_deref(),
            Some("Bearer sk-e2e-openai-secret")
        );
        assert!(
            !captured[0].had_graft_workspace_header,
            "x-graft-workspace must be stripped before reaching upstream"
        );
    }

    // 3. True unbuffered SSE streaming + Sawtooth folding on `/v1/responses`
    let large_responses_req = json!({
        "model": "gpt-5-codex",
        "stream": true,
        "instructions": "Be concise.",
        "prompt_cache_key": "e2e-codex-sse",
        "input": [
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": padding("e2e_u1", 80) }] },
            { "type": "function_call", "call_id": "c1", "name": "shell", "arguments": "{\"cmd\":\"pwd\"}" },
            { "type": "function_call_output", "call_id": "c1", "output": padding("e2e_o1", 80) },
            { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": padding("e2e_a1", 80) }] },
            { "type": "custom_tool_call", "call_id": "c2", "name": "apply_patch", "input": "patch" },
            { "type": "custom_tool_call_output", "call_id": "c2", "output": "applied" },
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "Stream response now" }] }
        ]
    });

    let sse_resp = client
        .post(format!("{}/v1/responses", proxy.base_url()))
        .header("authorization", "Bearer sk-e2e-stream-secret")
        .header("x-graft-workspace", &env.workspace_path)
        .json(&large_responses_req)
        .send()
        .await
        .unwrap();

    assert_eq!(sse_resp.status(), StatusCode::OK);
    assert_eq!(
        sse_resp.headers().get("content-type").and_then(|v| v.to_str().ok()),
        Some("text/event-stream")
    );
    assert_eq!(
        sse_resp.headers().get("x-upstream-trace").and_then(|v| v.to_str().ok()),
        Some("mock-sse-ok")
    );

    let mut stream = sse_resp.bytes_stream();
    // Chunk 1 MUST arrive immediately while upstream is still blocked on `chunk_gate`!
    let first_chunk = tokio::time::timeout(Duration::from_secs(2), stream.next())
        .await
        .expect("chunk 1 must stream without buffering full response")
        .expect("stream item")
        .expect("chunk bytes");
    let first_str = std::str::from_utf8(&first_chunk).unwrap();
    assert!(
        first_str.contains("event: response.created"),
        "expected first SSE event immediately, got: {first_str:?}"
    );

    // Release gate so upstream emits the remaining 3 SSE chunks!
    upstream_state.chunk_gate.notify_one();

    let mut collected_sse = first_str.to_string();
    while let Some(next_item) = stream.next().await {
        let bytes = next_item.expect("sse chunk");
        collected_sse.push_str(std::str::from_utf8(&bytes).unwrap());
    }
    assert_eq!(
        collected_sse,
        concat!(
            "event: response.created\ndata: {\"id\":\"resp_1\"}\n\n",
            "event: response.output_text.delta\ndata: {\"delta\":\"hello \"}\n\n",
            "event: response.output_text.delta\ndata: {\"delta\":\"sawtooth\"}\n\n",
            "event: response.completed\ndata: {\"status\":\"completed\"}\n\n"
        )
    );

    // Inspect what upstream actually received: folded with compiled Graft brief + intact c2 pair!
    {
        let captured = upstream_state.captured_requests.lock().unwrap();
        let req = &captured[1];
        assert_eq!(req.path, "/v1/responses");
        assert_eq!(
            req.authorization.as_deref(),
            Some("Bearer sk-e2e-stream-secret")
        );
        assert!(!req.had_graft_workspace_header);
        let body = req.body_json.as_ref().unwrap();
        let out_input = body["input"].as_array().unwrap();
        assert_responses_tool_pairs_intact(out_input);
        let brief = out_input[0]["content"][0]["text"].as_str().unwrap();
        assert!(brief.contains("Never modify existing user Codex default model_provider"));
    }

    // 4. Manual fold trigger on a short Anthropic `/v1/messages` request (below threshold)
    proxy.trigger_manual_fold();
    let short_anthropic = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 1024,
        "messages": [
            { "role": "user", "content": "First short message" },
            { "role": "assistant", "content": "First short reply" },
            { "role": "user", "content": "Second short message" },
            { "role": "assistant", "content": "Second short reply" },
            { "role": "user", "content": "Third short message" }
        ]
    });
    let anth_resp = client
        .post(format!("{}/v1/messages", proxy.base_url()))
        .header("x-api-key", "sk-ant-e2e-secret")
        .header("anthropic-version", "2023-06-01")
        .json(&short_anthropic)
        .send()
        .await
        .unwrap();
    assert_eq!(anth_resp.status(), StatusCode::OK);
    let anth_sse = anth_resp.text().await.unwrap();
    assert!(anth_sse.contains("event: message_stop"));

    {
        let captured = upstream_state.captured_requests.lock().unwrap();
        let req = &captured[2];
        assert_eq!(req.path, "/v1/messages");
        assert_eq!(req.x_api_key.as_deref(), Some("sk-ant-e2e-secret"));
        let msgs = req.body_json.as_ref().unwrap()["messages"].as_array().unwrap();
        assert_anthropic_invariants(msgs);
        assert!(msgs[0]["content"]
            .as_str()
            .unwrap()
            .contains("[GRAFT CONTEXT BRIEF — EPOCH 1"));
    }

    // 5. Verify live telemetry & broadcast events
    let snap = proxy.telemetry().snapshot();
    assert!(snap.running);
    assert_eq!(snap.total_requests, 2); // `/v1/models` did not pollute LLM sparkline!
    assert_eq!(snap.folded_requests, 2);
    assert_eq!(snap.recent_points.len(), 2);
    assert!(snap.total_tokens_saved > 0);

    // Confirm broadcast events arrived (RequestRecorded, ManualFoldRequested, RequestRecorded)
    let mut saw_request_recorded = 0;
    let mut saw_manual_fold = false;
    while let Ok(evt) = events_rx.try_recv() {
        match evt {
            ProxyEvent::RequestRecorded { .. } => saw_request_recorded += 1,
            ProxyEvent::ManualFoldRequested => saw_manual_fold = true,
            _ => {}
        }
    }
    assert_eq!(saw_request_recorded, 2);
    assert!(saw_manual_fold);

    // 6. Verify upstream-error response never leaks secrets
    let mut bad_cfg = proxy.telemetry().config();
    bad_cfg.openai_upstream_base_url = "http://127.0.0.1:1".to_string(); // closed port
    proxy.telemetry().update_config(bad_cfg);

    let err_resp = client
        .post(format!("{}/v1/chat/completions", proxy.base_url()))
        .header("authorization", "Bearer sk-NEVER-LEAK-THIS-SECRET")
        .json(&json!({ "model": "gpt-5", "messages": [{ "role": "user", "content": "hi" }] }))
        .send()
        .await
        .unwrap();
    assert_eq!(err_resp.status(), StatusCode::BAD_GATEWAY);
    let err_body = err_resp.text().await.unwrap();
    assert!(
        !err_body.contains("sk-NEVER-LEAK-THIS-SECRET"),
        "upstream error body must never leak auth secrets"
    );

    // 7. Clean graceful shutdown updates `running = false`
    let telemetry_ref = proxy.telemetry().clone();
    proxy.shutdown().await.expect("graceful shutdown");
    assert!(!telemetry_ref.snapshot().running);

    upstream_task.abort();
}

#[test]
fn topic_switch_same_revision_triggers_instant_refresh_and_sessions_stay_isolated() {
    let env = setup_populated_store("/tmp/graft-topic-switch");
    let provider = Arc::new(GraftStoreBriefProvider::new(Arc::clone(&env.store)));
    let rewriter = SawtoothRewriter::new(provider);

    let config = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 450,
        keep_recent_turns: 2,
        brief_token_budget: 500,
        active_workspace_path: Some(env.workspace_path.clone()),
        ..SawtoothConfig::default()
    };

    let mut conv_a = vec![
        json!({ "role": "user", "content": padding("conv_a_u1", 60) }),
        json!({ "role": "assistant", "content": padding("conv_a_a1", 60) }),
        json!({ "role": "user", "content": padding("conv_a_u2", 60) }),
        json!({ "role": "assistant", "content": "A short reply" }),
        json!({ "role": "user", "content": "A question" }),
    ];

    let conv_b = vec![
        json!({ "role": "user", "content": "B short start" }),
        json!({ "role": "assistant", "content": "B short reply" }),
    ];

    // Conv A crosses threshold -> Epoch 1
    let a1 = rewriter
        .rewrite_request(
            to_bytes(&json!({ "model": "gpt-5", "messages": conv_a })),
            RewriteContext {
                format: ApiFormat::OpenAiChatCompletions,
                session_hint: None,
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(a1.rewritten);
    assert_eq!(a1.epoch_number, 1);

    // Conv B (distinct first user prompt, below threshold) MUST stay completely unaffected!
    let b1 = rewriter
        .rewrite_request(
            to_bytes(&json!({ "model": "gpt-5", "messages": conv_b })),
            RewriteContext {
                format: ApiFormat::OpenAiChatCompletions,
                session_hint: None,
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(!b1.rewritten);
    assert_eq!(b1.epoch_number, 0);
    assert_ne!(a1.conversation_key, b1.conversation_key);

    // Switch active topic in the same workspace to a brand-new Topic B!
    {
        let store = env.store.lock().unwrap();
        let topic_b = store
            .create_topic(&env.workspace_id, "Topic B Auth Migration", "", true)
            .unwrap();
        let mut goal_b = CreateNodeInput::new(
            &env.workspace_id,
            &topic_b.id,
            NodeKind::Goal,
            "Migrate OAuth token storage to macOS Keychain",
        );
        goal_b.status = NodeStatus::Accepted;
        store.create_node(goal_b).unwrap();
    }

    // Next turn of Conv A immediately picks up Topic B's compiled brief!
    conv_a.push(json!({ "role": "assistant", "content": "Continuing" }));
    let a2 = rewriter
        .rewrite_request(
            to_bytes(&json!({ "model": "gpt-5", "messages": conv_a })),
            RewriteContext {
                format: ApiFormat::OpenAiChatCompletions,
                session_hint: None,
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(a2.rewritten);
    assert!(a2.brief_refreshed);
    let brief_a2 = from_bytes(&a2.body)["messages"][0]["content"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(brief_a2.contains("Migrate OAuth token storage to macOS Keychain"));
}

#[test]
fn global_redline_applies_even_when_active_topic_has_zero_local_nodes() {
    let env = setup_populated_store("/tmp/graft-global-redline-empty-topic");
    {
        // Create and activate a brand-new topic with ZERO local nodes;
        // workspace still has the global redline created in Topic 1!
        let store = env.store.lock().unwrap();
        store
            .create_topic(&env.workspace_id, "Fresh Empty Topic", "", true)
            .unwrap();
    }

    let rewriter = SawtoothRewriter::new(Arc::new(GraftStoreBriefProvider::new(Arc::clone(
        &env.store,
    ))));
    let config = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 100,
        keep_recent_turns: 2,
        brief_token_budget: 500,
        active_workspace_path: Some(env.workspace_path.clone()),
        ..SawtoothConfig::default()
    };

    let req = json!({
        "model": "gpt-5",
        "messages": [
            { "role": "user", "content": padding("gr_u1", 40) },
            { "role": "assistant", "content": padding("gr_a1", 40) },
            { "role": "user", "content": "Next" }
        ]
    });

    let outcome = rewriter
        .rewrite_request(
            to_bytes(&req),
            RewriteContext {
                format: ApiFormat::OpenAiChatCompletions,
                session_hint: Some("gr-empty-topic"),
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(outcome.rewritten);
    let brief = from_bytes(&outcome.body)["messages"][0]["content"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(brief.contains("[GRAFT CONTEXT BRIEF — EPOCH 1"));
    assert!(brief.contains("Never modify existing user Codex default model_provider"));
}

#[tokio::test]
async fn previous_response_id_delta_does_not_swallow_armed_manual_fold() {
    let (upstream_addr, upstream_state, upstream_task) = start_mock_upstream().await;
    let sawtooth_cfg = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 45_000,
        keep_recent_turns: 2,
        openai_upstream_base_url: format!("http://{upstream_addr}"),
        anthropic_upstream_base_url: format!("http://{upstream_addr}"),
        ..SawtoothConfig::default()
    };

    let proxy = ProxyServer::start_standalone(ProxyServerConfig {
        bind_addr: "127.0.0.1:0".parse().unwrap(),
        sawtooth: sawtooth_cfg,
        ..ProxyServerConfig::default()
    })
    .await
    .unwrap();

    let client = reqwest::Client::new();
    proxy.trigger_manual_fold();
    assert!(proxy.telemetry().is_manual_fold_pending());

    // 1. Send a stateful `previous_response_id` delta request: must pass through untouched
    //    AND leave `manual_fold_pending` armed!
    upstream_state.chunk_gate.notify_one();
    let delta_resp = client
        .post(format!("{}/v1/responses", proxy.base_url()))
        .json(&json!({
            "model": "gpt-5-codex",
            "previous_response_id": "resp_keep_state",
            "input": [
                { "type": "function_call_output", "call_id": "c_prev", "output": "ok" }
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(delta_resp.status(), StatusCode::OK);
    let _ = delta_resp.text().await.unwrap();
    assert!(
        proxy.telemetry().is_manual_fold_pending(),
        "previous_response_id delta must NOT swallow an armed manual fold"
    );

    // 2. Next stateless foldable request consumes the armed manual fold!
    let stateless_resp = client
        .post(format!("{}/v1/messages", proxy.base_url()))
        .json(&json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 256,
            "messages": [
                { "role": "user", "content": "u1" },
                { "role": "assistant", "content": "a1" },
                { "role": "user", "content": "u2" },
                { "role": "assistant", "content": "a2" },
                { "role": "user", "content": "u3" }
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(stateless_resp.status(), StatusCode::OK);
    let _ = stateless_resp.text().await.unwrap();
    assert!(!proxy.telemetry().is_manual_fold_pending());
    assert_eq!(proxy.telemetry().snapshot().folded_requests, 1);

    proxy.shutdown().await.unwrap();
    upstream_task.abort();
}

// =============================================================================
// 7. Audit-R1 Regression Tests (All 6 Findings)
// =============================================================================

#[test]
fn audit_r1_responses_multi_item_reasoning_shell_apply_patch_and_item_reference_stay_atomic() {
    let rewriter = SawtoothRewriter::new(Arc::new(NoopBriefProvider));
    let config = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 450,
        keep_recent_turns: 2,
        ..SawtoothConfig::default()
    };

    // Case (a) + (b): Old turn with `reasoning` + `shell_call`/`shell_call_output` gets folded,
    // while kept turn has `[reasoning, assistant commentary, web_search_call, apply_patch_call,
    // custom_future_call, apply_patch_call_output, custom_future_call_output]` as ONE atomic unit!
    let payload_ab = json!({
        "model": "gpt-5-codex",
        "prompt_cache_key": "r1-responses-ab",
        "input": [
            // Older foldable turn 1
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": padding("old_u", 100) }] },
            // Older foldable turn 2: reasoning + shell_call + shell_call_output (separate atomic unit!)
            { "type": "reasoning", "id": "rs_old_shell", "summary": [{ "type": "summary_text", "text": padding("old_r", 80) }] },
            { "type": "shell_call", "call_id": "sh_old_1", "action": { "commands": ["ls"] } },
            { "type": "shell_call_output", "call_id": "sh_old_1", "output": padding("old_sh_out", 80) },
            // Kept atomic unit #1: reasoning -> assistant commentary -> web_search_call -> apply_patch_call -> future_tool_call -> outputs
            { "type": "reasoning", "id": "rs_keep_multi", "summary": [{ "type": "summary_text", "text": "Think before commentary + tools" }] },
            { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": "Checking docs and patching." }] },
            { "type": "web_search_call", "id": "ws_1", "status": "completed" },
            { "type": "apply_patch_call", "call_id": "ap_keep_1", "operation": { "type": "update_file" } },
            { "type": "future_tool_call", "call_id": "ft_keep_1", "arguments": "{}" },
            { "type": "apply_patch_call_output", "call_id": "ap_keep_1", "output": "patched" },
            { "type": "future_tool_call_output", "call_id": "ft_keep_1", "output": "ok" },
            // Kept atomic unit #2: final user prompt
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "Verify patch." }] }
        ]
    });

    let out_ab = rewriter
        .rewrite_request(
            to_bytes(&payload_ab),
            RewriteContext {
                format: ApiFormat::OpenAiResponses,
                session_hint: None,
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(out_ab.rewritten);
    let in_ab = from_bytes(&out_ab.body)["input"].as_array().unwrap().clone();
    // Index 0 is synthetic brief; index 1 MUST be `rs_keep_multi` (NOT detached from ap_keep_1!)
    assert_eq!(in_ab[1]["type"], "reasoning");
    assert_eq!(in_ab[1]["id"], "rs_keep_multi");
    let dumped_ab = serde_json::to_string(&in_ab).unwrap();
    assert!(!dumped_ab.contains("sh_old_1"), "old shell turn must fold cleanly");
    assert!(dumped_ab.contains("ap_keep_1"));
    assert!(dumped_ab.contains("ft_keep_1"));
    assert!(dumped_ab.contains("web_search_call"));

    // Case (c): `item_reference` binds to (i) an earlier item matching `id` AND (ii) following
    // `function_call`/`function_call_output` items so neither gets orphaned!
    let payload_c = json!({
        "model": "gpt-5-codex",
        "prompt_cache_key": "r1-responses-c",
        "input": [
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": padding("old_c1", 100) }] },
            { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": padding("old_c2", 100) }] },
            // Earlier item referenced later by `item_reference` with matching `id`:
            { "type": "reasoning", "id": "rs_target_42", "summary": [{ "type": "summary_text", "text": "Target reasoning" }] },
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "Mid user note" }] },
            { "type": "item_reference", "id": "rs_target_42" },
            { "type": "function_call", "call_id": "fc_ref_1", "name": "test", "arguments": "{}" },
            { "type": "function_call_output", "call_id": "fc_ref_1", "output": "passed" },
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "Done?" }] }
        ]
    });

    let out_c = rewriter
        .rewrite_request(
            to_bytes(&payload_c),
            RewriteContext {
                format: ApiFormat::OpenAiResponses,
                session_hint: None,
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(out_c.rewritten);
    let in_c = from_bytes(&out_c.body)["input"].as_array().unwrap().clone();
    // Index 1 MUST start at `rs_target_42` because `item_reference` references it AND binds to `fc_ref_1`!
    assert_eq!(in_c[1]["type"], "reasoning");
    assert_eq!(in_c[1]["id"], "rs_target_42");
    assert_responses_tool_pairs_intact(&in_c);
}

#[test]
fn audit_r1_anthropic_sliding_cache_control_preserves_epoch_and_kv_prefix() {
    let env = setup_populated_store("/tmp/graft-r1-cache-control");
    let rewriter = SawtoothRewriter::new(Arc::new(GraftStoreBriefProvider::new(Arc::clone(
        &env.store,
    ))));
    let config = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 450,
        keep_recent_turns: 2,
        brief_token_budget: 400,
        active_workspace_path: Some(env.workspace_path.clone()),
        ..SawtoothConfig::default()
    };

    // Turn 1: crosses threshold; `messages[cutoff_index]` carries Anthropic's sliding `cache_control`!
    let turn1 = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 4096,
        "metadata": { "user_id": "user_static_123" },
        "messages": [
            {
                "role": "user",
                "content": [{ "type": "text", "text": padding("anth_cc_u1", 60), "cache_control": { "type": "ephemeral" } }]
            },
            { "role": "assistant", "content": padding("anth_cc_a1", 60) },
            { "role": "user", "content": padding("anth_cc_u2", 60) },
            // cutoff_index lands here (last 2 units): HAS cache_control on Turn 1!
            {
                "role": "assistant",
                "content": [{ "type": "text", "text": "Cutoff assistant turn", "cache_control": { "type": "ephemeral" } }]
            },
            {
                "role": "user",
                "content": [{ "type": "text", "text": "Follow-up prompt 1", "cache_control": { "type": "ephemeral" } }]
            }
        ]
    });

    let o1 = rewriter
        .rewrite_request(
            to_bytes(&turn1),
            RewriteContext {
                format: ApiFormat::AnthropicMessages,
                session_hint: None,
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(o1.rewritten);
    assert_eq!(o1.epoch_number, 1);
    let cutoff_1 = o1.cutoff_index.expect("cutoff 1");
    let m1 = from_bytes(&o1.body)["messages"].as_array().unwrap().clone();
    assert_anthropic_invariants(&m1);
    // Synthetic brief MUST NOT inject extra cache_control blocks.
    assert!(m1[0].get("cache_control").is_none());

    // Turn 2: Client slides `cache_control` OFF `messages[0]` and OFF `messages[cutoff_1]` onto
    // the newest turn (standard Claude Code / Anthropic 4-breakpoint sliding window behavior).
    let turn2 = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 4096,
        "metadata": { "user_id": "user_static_123" },
        "messages": [
            { "role": "user", "content": [{ "type": "text", "text": padding("anth_cc_u1", 60) }] },
            { "role": "assistant", "content": padding("anth_cc_a1", 60) },
            { "role": "user", "content": padding("anth_cc_u2", 60) },
            // cache_control REMOVED from `cutoff_1`!
            { "role": "assistant", "content": [{ "type": "text", "text": "Cutoff assistant turn" }] },
            { "role": "user", "content": [{ "type": "text", "text": "Follow-up prompt 1" }] },
            { "role": "assistant", "content": "Reply 1" },
            {
                "role": "user",
                "content": [{ "type": "text", "text": "Follow-up prompt 2", "cache_control": { "type": "ephemeral" } }]
            }
        ]
    });

    let o2 = rewriter
        .rewrite_request(
            to_bytes(&turn2),
            RewriteContext {
                format: ApiFormat::AnthropicMessages,
                session_hint: None,
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(o2.rewritten);
    assert_eq!(o2.conversation_key, o1.conversation_key);
    assert_eq!(o2.epoch_number, 1, "sliding cache_control must NOT wipe Epoch 1");
    assert_eq!(
        o2.cutoff_index,
        Some(cutoff_1),
        "sliding cache_control must preserve pinned_cutoff_index!"
    );
    assert!(!o2.brief_refreshed);
    let m2 = from_bytes(&o2.body)["messages"].as_array().unwrap().clone();
    assert_anthropic_invariants(&m2);
    assert_eq!(m1[0], m2[0], "pinned brief prefix must stay 100% byte-identical");
}

#[test]
fn audit_r1_conversation_key_isolates_static_user_id_and_resists_mutable_system_drift() {
    let rewriter = SawtoothRewriter::new(Arc::new(NoopBriefProvider));
    let config = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 350,
        keep_recent_turns: 2,
        ..SawtoothConfig::default()
    };

    // (a) Two concurrent Anthropic conversations sharing the exact same static `metadata.user_id`
    let sess_a = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 1024,
        "metadata": { "user_id": "shared_user_42" },
        "messages": [
            { "role": "user", "content": padding("sess_a_first", 60) },
            { "role": "assistant", "content": padding("sess_a_r1", 60) },
            { "role": "user", "content": padding("sess_a_u2", 60) },
            { "role": "assistant", "content": "A short" },
            { "role": "user", "content": "A now" }
        ]
    });
    let sess_b = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 1024,
        "metadata": { "user_id": "shared_user_42" },
        "messages": [
            { "role": "user", "content": "Session B brand new question" },
            { "role": "assistant", "content": "Session B short reply" }
        ]
    });

    let oa = rewriter
        .rewrite_request(
            to_bytes(&sess_a),
            RewriteContext {
                format: ApiFormat::AnthropicMessages,
                session_hint: None,
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    let ob = rewriter
        .rewrite_request(
            to_bytes(&sess_b),
            RewriteContext {
                format: ApiFormat::AnthropicMessages,
                session_hint: None,
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(oa.rewritten);
    assert!(!ob.rewritten);
    assert_ne!(
        oa.conversation_key, ob.conversation_key,
        "concurrent Anthropic sessions sharing static metadata.user_id must NOT collide"
    );
    // Session A's epoch MUST still be intact!
    assert!(rewriter
        .epoch_state(oa.conversation_key.as_deref().unwrap())
        .is_some());

    // (b) Dynamic `system` / `instructions` timestamps across turns MUST NOT drift conversation_key!
    let turn1_sys = json!({
        "model": "gpt-5",
        "instructions": "Current time: 2026-12-29T10:00:00Z | branch: main",
        "input": [
            { "type": "message", "role": "developer", "content": [{ "type": "input_text", "text": "git dirty: 1 file" }] },
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": padding("stable_first", 60) }] },
            { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": padding("stable_r1", 60) }] },
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": padding("stable_u2", 60) }] },
            { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": "Short reply" }] },
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "Short prompt" }] }
        ]
    });
    let turn2_sys = json!({
        "model": "gpt-5",
        "instructions": "Current time: 2026-12-29T10:05:30Z | branch: feat/fix",
        "input": [
            { "type": "message", "role": "developer", "content": [{ "type": "input_text", "text": "git dirty: 3 files" }] },
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": padding("stable_first", 60) }] },
            { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": padding("stable_r1", 60) }] },
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": padding("stable_u2", 60) }] },
            { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": "Short reply" }] },
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "Short prompt" }] },
            { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": "Next reply" }] }
        ]
    });

    let os1 = rewriter
        .rewrite_request(
            to_bytes(&turn1_sys),
            RewriteContext {
                format: ApiFormat::OpenAiResponses,
                session_hint: None,
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    let os2 = rewriter
        .rewrite_request(
            to_bytes(&turn2_sys),
            RewriteContext {
                format: ApiFormat::OpenAiResponses,
                session_hint: None,
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert_eq!(
        os1.conversation_key, os2.conversation_key,
        "mutable instructions/developer prompts must NOT drift conversation_key"
    );
    assert_eq!(os1.cutoff_index, os2.cutoff_index);
    assert_eq!(os2.epoch_number, 1);
}

#[test]
fn audit_r1_upstream_url_query_fragment_and_self_loop_aliases() {
    // Base URL with query string + `/v1` + incoming path with `/v1` and query string:
    assert_eq!(
        build_upstream_url(
            "https://gw.openai.azure.com/openai/v1?api-version=2025-03-01",
            "/v1/responses?stream=true"
        )
        .unwrap(),
        "https://gw.openai.azure.com/openai/v1/responses?api-version=2025-03-01&stream=true"
    );
    // Base URL with fragment must strip fragment before joining path:
    assert_eq!(
        build_upstream_url("https://api.openai.com/v1#section", "/v1/responses").unwrap(),
        "https://api.openai.com/v1/responses"
    );
    // Base URL ending in `/v10` must NOT falsely strip `/v1`:
    assert_eq!(
        build_upstream_url("https://api.example.com/api/v10", "/v1/responses").unwrap(),
        "https://api.example.com/api/v10/v1/responses"
    );
    // Scheme-only URL with empty host MUST fail:
    assert!(build_upstream_url("https://", "/v1/responses").is_err());

    // Self-loop SSRF alias detection:
    let bind_7788: SocketAddr = "127.0.0.1:7788".parse().unwrap();
    for blocked in [
        "http://127.0.0.1:7788/v1/responses",
        "http://0.0.0.0:7788/v1/responses",
        "http://[::]:7788/v1/responses",
        "http://localhost:7788/v1/responses",
        "http://localhost.:7788/v1/responses",
        "http://sub.localhost:7788/v1/responses",
        "http://127.1:7788/v1/responses",
        "http://2130706433:7788/v1/responses",
        "http://[::ffff:127.0.0.1]:7788/v1/responses",
    ] {
        assert!(
            is_self_loop_url(blocked, bind_7788),
            "expected self-loop block for `{blocked}`"
        );
    }

    // Default HTTP port 80 check:
    let bind_80: SocketAddr = "127.0.0.1:80".parse().unwrap();
    assert!(is_self_loop_url("http://127.0.0.1/v1/responses", bind_80));
    assert!(is_self_loop_url("http://localhost./v1/responses", bind_80));

    // Legitimate other ports & external hosts MUST remain allowed:
    assert!(!is_self_loop_url("http://127.0.0.1:54321/v1/responses", bind_7788));
    assert!(!is_self_loop_url("https://api.openai.com/v1/responses", bind_7788));
}

#[tokio::test]
async fn audit_r1_enforces_body_size_limit_413_and_blocks_live_self_loop_alias() {
    let (upstream_addr, _upstream_state, upstream_task) = start_mock_upstream().await;
    let proxy = ProxyServer::start_standalone(ProxyServerConfig {
        bind_addr: "127.0.0.1:0".parse().unwrap(),
        sawtooth: SawtoothConfig {
            openai_upstream_base_url: format!("http://{upstream_addr}"),
            anthropic_upstream_base_url: format!("http://{upstream_addr}"),
            ..SawtoothConfig::default()
        },
        max_request_body_bytes: 512,
    })
    .await
    .unwrap();

    let client = reqwest::Client::new();
    let oversized = "x".repeat(2048);

    // 1. Rewritable endpoint rejects > 512 bytes with 413 Payload Too Large:
    let resp1 = client
        .post(format!("{}/v1/responses", proxy.base_url()))
        .body(oversized.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(resp1.status(), StatusCode::PAYLOAD_TOO_LARGE);
    let json1: Value = resp1.json().await.unwrap();
    assert_eq!(json1["error"]["type"], "payload_too_large");

    // 2. Transparent passthrough `/v1/*` endpoint ALSO enforces 413 Payload Too Large:
    let resp2 = client
        .post(format!("{}/v1/embeddings", proxy.base_url()))
        .body(oversized)
        .send()
        .await
        .unwrap();
    assert_eq!(resp2.status(), StatusCode::PAYLOAD_TOO_LARGE);

    // 3. Self-loop alias `http://0.0.0.0:<proxy_port>` returns 502 proxy_self_loop cleanly:
    let mut loop_cfg = proxy.telemetry().config();
    loop_cfg.openai_upstream_base_url = format!("http://0.0.0.0:{}", proxy.bind_addr().port());
    proxy.telemetry().update_config(loop_cfg);

    let loop_resp = client
        .get(format!("{}/v1/models", proxy.base_url()))
        .send()
        .await
        .unwrap();
    assert_eq!(loop_resp.status(), StatusCode::BAD_GATEWAY);
    let loop_json: Value = loop_resp.json().await.unwrap();
    assert_eq!(loop_json["error"]["type"], "proxy_self_loop");

    proxy.shutdown().await.unwrap();
    upstream_task.abort();
}

#[tokio::test]
async fn audit_r1_concurrent_manual_fold_is_never_dropped_and_consumed_strictly_once() {
    let (upstream_addr, upstream_state, upstream_task) = start_mock_upstream().await;
    let proxy = ProxyServer::start_standalone(ProxyServerConfig {
        bind_addr: "127.0.0.1:0".parse().unwrap(),
        sawtooth: SawtoothConfig {
            enabled: true,
            fold_threshold_tokens: 45_000,
            keep_recent_turns: 2,
            openai_upstream_base_url: format!("http://{upstream_addr}"),
            anthropic_upstream_base_url: format!("http://{upstream_addr}"),
            ..SawtoothConfig::default()
        },
        ..ProxyServerConfig::default()
    })
    .await
    .unwrap();

    let client = reqwest::Client::new();
    proxy.trigger_manual_fold();

    // Release gate for `/v1/responses` mock so it returns promptly.
    let gate = Arc::clone(&upstream_state.chunk_gate);
    let gate_task = tokio::spawn(async move {
        for _ in 0..8 {
            gate.notify_waiters();
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    });

    // Fire an ineligible delta + an ineligible 1-turn request + TWO eligible foldable requests
    // concurrently: manual fold MUST NOT be lost to the ineligible requests AND MUST be consumed
    // strictly ONCE across the two eligible requests!
    let base = proxy.base_url();
    let ineligible_delta = client
        .post(format!("{base}/v1/responses"))
        .json(&json!({
            "model": "gpt-5-codex",
            "previous_response_id": "resp_race_delta",
            "input": [{ "type": "function_call_output", "call_id": "c1", "output": "ok" }]
        }))
        .send();
    let ineligible_single = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 128,
            "messages": [{ "role": "user", "content": "Only 1 turn" }]
        }))
        .send();
    let eligible_1 = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 128,
            "messages": [
                { "role": "user", "content": "e1 u1" },
                { "role": "assistant", "content": "e1 a1" },
                { "role": "user", "content": "e1 u2" },
                { "role": "assistant", "content": "e1 a2" },
                { "role": "user", "content": "e1 u3" }
            ]
        }))
        .send();
    let eligible_2 = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 128,
            "messages": [
                { "role": "user", "content": "e2 u1" },
                { "role": "assistant", "content": "e2 a1" },
                { "role": "user", "content": "e2 u2" },
                { "role": "assistant", "content": "e2 a2" },
                { "role": "user", "content": "e2 u3" }
            ]
        }))
        .send();

    let (r_delta, r_single, r_e1, r_e2) =
        tokio::join!(ineligible_delta, ineligible_single, eligible_1, eligible_2);
    for r in [r_delta, r_single, r_e1, r_e2] {
        let resp = r.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let _ = resp.text().await.unwrap();
    }

    assert!(!proxy.telemetry().is_manual_fold_pending());
    let snap = proxy.telemetry().snapshot();
    assert_eq!(snap.total_requests, 4);
    assert_eq!(
        snap.folded_requests, 1,
        "manual fold must be consumed strictly once by an eligible request and never dropped by concurrent ineligible requests"
    );

    gate_task.abort();
    proxy.shutdown().await.unwrap();
    upstream_task.abort();
}

// =============================================================================
// 8. Audit-R2 Cold-Audit Regression Tests (All 5 Findings)
// =============================================================================

#[test]
fn audit_r2_token_aware_cutoff_prevents_kv_cache_thrashing_on_large_recent_turns() {
    let env = setup_populated_store("/tmp/graft-r2-token-aware");
    let rewriter = SawtoothRewriter::new(Arc::new(GraftStoreBriefProvider::new(Arc::clone(
        &env.store,
    ))));
    // Exact repro of Audit-R2 Finding #1 (scaled cleanly):
    // `keep_recent_turns = 5`, `U0` = short user prompt, `U1..U5` = 5 large tool units summing
    // past `fold_threshold_tokens`. Token-aware cutoff MUST trim older large units so
    // `sent_tokens < fold_threshold_tokens`, allowing Turn 2 ("continue") to stay in Epoch 1
    // with 100% KV Prompt Cache byte-identity instead of thrashing to Epoch 2!
    let config = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 1_500,
        keep_recent_turns: 5,
        brief_token_budget: 300,
        active_workspace_path: Some(env.workspace_path.clone()),
        ..SawtoothConfig::default()
    };

    let mut input = vec![json!({
        "type": "message",
        "role": "user",
        "content": [{ "type": "input_text", "text": "Fix bug" }]
    })];
    for i in 1..=5 {
        let cid = format!("big_call_{i}");
        input.push(json!({
            "type": "function_call",
            "call_id": cid,
            "name": "read_file",
            "arguments": "{}"
        }));
        input.push(json!({
            "type": "function_call_output",
            "call_id": format!("big_call_{i}"),
            "output": padding(&format!("big_unit_{i}"), 110)
        }));
    }

    let o1 = rewriter
        .rewrite_request(
            to_bytes(&json!({ "model": "gpt-5-codex", "input": input })),
            RewriteContext {
                format: ApiFormat::OpenAiResponses,
                session_hint: Some("r2-no-thrash"),
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(o1.rewritten);
    assert_eq!(o1.epoch_number, 1);
    assert!(
        o1.sent_tokens < config.fold_threshold_tokens,
        "token-aware fold MUST bring sent_tokens ({}) strictly below threshold ({})",
        o1.sent_tokens,
        config.fold_threshold_tokens
    );
    let in1 = from_bytes(&o1.body)["input"].as_array().unwrap().clone();
    assert_responses_tool_pairs_intact(&in1);

    // Turn 2: tiny "continue" prompt MUST stay in Epoch 1 with identical cutoff & byte-identical prefix!
    input.push(json!({
        "type": "message",
        "role": "user",
        "content": [{ "type": "input_text", "text": "continue" }]
    }));
    let o2 = rewriter
        .rewrite_request(
            to_bytes(&json!({ "model": "gpt-5-codex", "input": input })),
            RewriteContext {
                format: ApiFormat::OpenAiResponses,
                session_hint: Some("r2-no-thrash"),
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(o2.rewritten);
    assert_eq!(o2.epoch_number, 1, "must stay pinned in Epoch 1 without thrashing");
    assert_eq!(o2.cutoff_index, o1.cutoff_index);
    let in2 = from_bytes(&o2.body)["input"].as_array().unwrap().clone();
    for idx in 0..in1.len() {
        assert_eq!(
            serde_json::to_vec(&in1[idx]).unwrap(),
            serde_json::to_vec(&in2[idx]).unwrap(),
            "KV cache prefix must stay 100% byte-identical on Turn 2"
        );
    }
}

#[test]
fn audit_r2_responses_conversation_delta_tool_search_output_and_mcp_list_tools() {
    let rewriter = SawtoothRewriter::new(Arc::new(NoopBriefProvider));
    let config = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 10,
        keep_recent_turns: 2,
        ..SawtoothConfig::default()
    };
    let manual_flag = std::sync::atomic::AtomicBool::new(true);

    // (a) Stateful `conversation` as string AND as object MUST pass through untouched
    //     and MUST NOT consume an armed manual fold!
    for conv_val in [json!("conv_01J_STATEFUL"), json!({ "id": "conv_01J_OBJ" })] {
        let req = json!({
            "model": "gpt-5-codex",
            "conversation": conv_val,
            "input": [
                { "type": "function_call_output", "call_id": "c_prev", "output": padding("delta", 80) },
                { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "Go on" }] }
            ]
        });
        let raw = to_bytes(&req);
        let out = rewriter
            .rewrite_request_with_shared_manual_fold(
                raw.clone(),
                RewriteContext {
                    format: ApiFormat::OpenAiResponses,
                    session_hint: None,
                    workspace_hint: None,
                    force_manual_fold: false,
                },
                &config,
                Some(&manual_flag),
            )
            .unwrap();
        assert!(!out.rewritten);
        assert_eq!(out.body, raw);
        assert_eq!(out.passthrough_reason, Some("conversation_delta"));
        assert!(
            manual_flag.load(std::sync::atomic::Ordering::Acquire),
            "stateful conversation delta must NOT consume armed manual fold"
        );
    }

    // (b) `tool_search_call` <-> `tool_search_output` paired by `call_id` AND `mcp_list_tools`
    //     attached to `reasoning` must NEVER be split across cutoff!
    let cfg_pair = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 500,
        keep_recent_turns: 2,
        ..SawtoothConfig::default()
    };
    let pair_req = json!({
        "model": "gpt-5-codex",
        "input": [
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": padding("ts_old_u", 120) }] },
            { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": padding("ts_old_a", 120) }] },
            // Kept atomic unit #1: reasoning -> mcp_list_tools -> tool_search_call -> tool_search_output
            { "type": "reasoning", "id": "rs_mcp_search", "summary": [{ "type": "summary_text", "text": "Discover tools" }] },
            { "type": "mcp_list_tools", "id": "mlt_1", "server_label": "graft", "tools": [] },
            { "type": "tool_search_call", "call_id": "ts_1", "arguments": "{\"query\":\"redlines\"}" },
            { "type": "tool_search_output", "call_id": "ts_1", "output": "{\"matches\":[]}" },
            // Kept atomic unit #2
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "Use graft_check_redlines" }] }
        ]
    });

    let pair_out = rewriter
        .rewrite_request(
            to_bytes(&pair_req),
            RewriteContext {
                format: ApiFormat::OpenAiResponses,
                session_hint: Some("r2-tool-search"),
                workspace_hint: None,
                force_manual_fold: false,
            },
            &cfg_pair,
        )
        .unwrap();
    assert!(pair_out.rewritten);
    let kept = from_bytes(&pair_out.body)["input"].as_array().unwrap().clone();
    // Index 0 = brief; index 1 MUST be `rs_mcp_search` keeping `mcp_list_tools`, `tool_search_call`, `tool_search_output` intact!
    assert_eq!(kept[1]["type"], "reasoning");
    assert_eq!(kept[1]["id"], "rs_mcp_search");
    assert_eq!(kept[2]["type"], "mcp_list_tools");
    assert_eq!(kept[3]["type"], "tool_search_call");
    assert_eq!(kept[4]["type"], "tool_search_output");
}

#[test]
fn audit_r2_shared_prompt_cache_key_isolation_and_zero_brief_budget_no_loop() {
    let env = setup_populated_store("/tmp/graft-r2-pck-and-budget");
    let rewriter = SawtoothRewriter::new(Arc::new(GraftStoreBriefProvider::new(Arc::clone(
        &env.store,
    ))));

    // 1. `brief_token_budget == 0` sanitizes to DEFAULT_BRIEF_TOKEN_BUDGET and NEVER loops `brief_refreshed = true`!
    let sanitized = SawtoothConfig {
        brief_token_budget: 0,
        ..SawtoothConfig::default()
    }
    .sanitized();
    assert_eq!(
        sanitized.brief_token_budget,
        graft_proxy::DEFAULT_BRIEF_TOKEN_BUDGET
    );

    // Also test passing raw `brief_token_budget: 0` directly into `rewrite_request`!
    let config = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 550,
        keep_recent_turns: 2,
        brief_token_budget: 0,
        active_workspace_path: Some(env.workspace_path.clone()),
        ..SawtoothConfig::default()
    };

    let mut main_input = vec![
        json!({ "type": "message", "role": "user", "content": [{ "type": "input_text", "text": padding("main_u1", 100) }] }),
        json!({ "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": padding("main_a1", 100) }] }),
        json!({ "type": "message", "role": "user", "content": [{ "type": "input_text", "text": padding("main_u2", 100) }] }),
        json!({ "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": "Short reply" }] }),
        json!({ "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "Short follow-up" }] }),
    ];

    let m1 = rewriter
        .rewrite_request(
            to_bytes(&json!({
                "model": "gpt-5-codex",
                "prompt_cache_key": "shared-workspace-pck",
                "input": main_input
            })),
            RewriteContext {
                format: ApiFormat::OpenAiResponses,
                session_hint: None,
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(m1.rewritten);
    assert_eq!(m1.epoch_number, 1);

    // 2. Short sidecar call sharing the EXACT SAME `prompt_cache_key` MUST NOT clobber main session's epoch!
    let sidecar = rewriter
        .rewrite_request(
            to_bytes(&json!({
                "model": "gpt-5-codex",
                "prompt_cache_key": "shared-workspace-pck",
                "input": [
                    { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "Summarize commit title" }] }
                ]
            })),
            RewriteContext {
                format: ApiFormat::OpenAiResponses,
                session_hint: None,
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(!sidecar.rewritten);
    assert_ne!(
        m1.conversation_key, sidecar.conversation_key,
        "shared prompt_cache_key with different first turn must not collide"
    );

    // Main session Turn 2: epoch STILL intact AND `brief_refreshed == false` (no infinite refresh loop)!
    main_input.push(json!({ "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": "Done" }] }));
    let m2 = rewriter
        .rewrite_request(
            to_bytes(&json!({
                "model": "gpt-5-codex",
                "prompt_cache_key": "shared-workspace-pck",
                "input": main_input
            })),
            RewriteContext {
                format: ApiFormat::OpenAiResponses,
                session_hint: None,
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(m2.rewritten);
    assert_eq!(m2.epoch_number, 1);
    assert_eq!(m2.cutoff_index, m1.cutoff_index);
    assert!(
        !m2.brief_refreshed,
        "brief_token_budget == 0 must not cause per-turn brief_refreshed loop"
    );
}

#[tokio::test]
async fn audit_r2_path_traversal_blocked_multi_hop_via_loop_broken_and_no_state_mutation_on_502() {
    // 1. Unit assertions for base-path traversal escape attacks
    let gw = "https://gw.corp/team-a/v1";
    for attack in [
        "/v1/models/../../../admin",
        "/v1/%2e%2e/%2e%2e/admin",
        "/v1/%2E./admin",
        "/v1/.%2e/admin",
        "/v1/..\\..\\admin",
        "/v1/%5c..%5cadmin",
        "/v1/models/..%2f..%2fadmin",
    ] {
        assert!(
            build_upstream_url(gw, attack).is_err(),
            "expected base-path traversal rejection for `{attack}`"
        );
    }
    // Legitimate paths (including dots in model names & encoded slash in provider/model IDs) still pass:
    assert_eq!(
        build_upstream_url(gw, "/v1/models/gpt-4.1").unwrap(),
        "https://gw.corp/team-a/v1/models/gpt-4.1"
    );
    assert_eq!(
        build_upstream_url(gw, "/v1/models/anthropic%2Fclaude-3.5-sonnet").unwrap(),
        "https://gw.corp/team-a/v1/models/anthropic%2Fclaude-3.5-sonnet"
    );

    // 2. Multi-hop proxy loop (`proxy -> relay -> proxy`) MUST break cleanly on first re-entry via RFC 9110 `Via`!
    //    AND a 502/loop failure on `/v1/messages` MUST NOT mutate telemetry or consume armed manual fold!
    let relay_target: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let relay_target_clone = Arc::clone(&relay_target);
    let relay_client = reqwest::Client::new();

    let relay_app = Router::new().fallback(move |req: axum::http::Request<Body>| {
        let target_lock = Arc::clone(&relay_target_clone);
        let client = relay_client.clone();
        async move {
            let target_base = target_lock.lock().unwrap().clone().unwrap();
            let path = req.uri().path_and_query().map(|pq| pq.as_str()).unwrap_or("/");
            let url = format!("{target_base}{path}");
            let mut rb = client.request(req.method().clone(), url);
            // Forward incoming Via header back to proxy (simulating intermediate gateway/DNS alias loop)
            if let Some(via) = req.headers().get("via") {
                rb = rb.header("via", via.clone());
            }
            let body = http_body_util::BodyExt::collect(req.into_body())
                .await
                .unwrap()
                .to_bytes();
            let resp = rb.body(body).send().await.unwrap();
            let status = resp.status();
            let bytes = resp.bytes().await.unwrap();
            Response::builder()
                .status(status)
                .header("content-type", "application/json")
                .body(Body::from(bytes))
                .unwrap()
        }
    });

    let relay_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let relay_addr = relay_listener.local_addr().unwrap();
    let relay_task = tokio::spawn(async move {
        let _ = axum::serve(relay_listener, relay_app).await;
    });

    let proxy = ProxyServer::start_standalone(ProxyServerConfig {
        bind_addr: "127.0.0.1:0".parse().unwrap(),
        sawtooth: SawtoothConfig {
            enabled: true,
            fold_threshold_tokens: 45_000,
            keep_recent_turns: 2,
            // Point proxy at relay (different port, so direct `is_self_loop_url` does not trigger!)
            openai_upstream_base_url: format!("http://{relay_addr}"),
            anthropic_upstream_base_url: format!("http://{relay_addr}"),
            ..SawtoothConfig::default()
        },
        ..ProxyServerConfig::default()
    })
    .await
    .unwrap();

    // Close the multi-hop loop: relay forwards right back to `proxy`!
    *relay_target.lock().unwrap() = Some(proxy.base_url());

    let client = reqwest::Client::new();
    let loop_resp = client
        .get(format!("{}/v1/models", proxy.base_url()))
        .send()
        .await
        .unwrap();
    assert_eq!(loop_resp.status(), StatusCode::BAD_GATEWAY);
    let loop_json: Value = loop_resp.json().await.unwrap();
    assert_eq!(loop_json["error"]["type"], "proxy_self_loop");

    // 3. Premature state/telemetry mutation check: configure direct self-loop, arm manual fold,
    //    send a foldable `/v1/messages` request -> gets 502 WITHOUT consuming manual fold OR
    //    incrementing `total_requests` / `folded_requests`!
    let mut direct_loop_cfg = proxy.telemetry().config();
    direct_loop_cfg.anthropic_upstream_base_url =
        format!("http://0.0.0.0:{}", proxy.bind_addr().port());
    proxy.telemetry().update_config(direct_loop_cfg);
    proxy.trigger_manual_fold();

    let failed_resp = client
        .post(format!("{}/v1/messages", proxy.base_url()))
        .json(&json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 128,
            "messages": [
                { "role": "user", "content": "u1" },
                { "role": "assistant", "content": "a1" },
                { "role": "user", "content": "u2" },
                { "role": "assistant", "content": "a2" },
                { "role": "user", "content": "u3" }
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(failed_resp.status(), StatusCode::BAD_GATEWAY);
    assert!(
        proxy.telemetry().is_manual_fold_pending(),
        "502 self-loop rejection must NOT consume armed manual fold"
    );
    let snap = proxy.telemetry().snapshot();
    assert_eq!(
        snap.total_requests, 0,
        "502 pre-forward rejection must NOT pollute telemetry total_requests"
    );
    assert_eq!(snap.folded_requests, 0);

    proxy.shutdown().await.unwrap();
    relay_task.abort();
}

// =============================================================================
// 9. Audit-R3 Cold-Audit Regression Tests (All 4 Findings)
// =============================================================================

#[test]
fn audit_r3_anthropic_extended_thinking_non_interleaved_and_interleaved_tool_loops() {
    let rewriter = SawtoothRewriter::new(Arc::new(NoopBriefProvider));
    let config = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 450,
        keep_recent_turns: 2,
        ..SawtoothConfig::default()
    };

    // Case A: Non-interleaved extended thinking multi-step tool loop.
    // Older completed turn [0..2) folds away, while the multi-step tool loop [2..6) MUST stay
    // anchored at assistant(2) which carries the opening `thinking` block — NEVER starting on
    // assistant(4) (`tool_use` without leading `thinking` -> HTTP 400)!
    let non_interleaved = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 8192,
        "thinking": { "type": "enabled", "budget_tokens": 4096 },
        "messages": [
            { "role": "user", "content": padding("older_u", 100) },
            { "role": "assistant", "content": padding("older_a", 100) },
            { "role": "user", "content": "Fix failing test" },
            {
                "role": "assistant",
                "content": [
                    { "type": "thinking", "thinking": "Plan fix step 1", "signature": "sig_1" },
                    { "type": "tool_use", "id": "tu_1", "name": "Read", "input": { "path": "a.rs" } }
                ]
            },
            {
                "role": "user",
                "content": [{ "type": "tool_result", "tool_use_id": "tu_1", "content": "fn a() {}" }]
            },
            {
                "role": "assistant",
                "content": [
                    { "type": "tool_use", "id": "tu_2", "name": "Edit", "input": { "path": "a.rs" } }
                ]
            },
            {
                "role": "user",
                "content": [{ "type": "tool_result", "tool_use_id": "tu_2", "content": "edited" }]
            }
        ]
    });

    let out_ni = rewriter
        .rewrite_request(
            to_bytes(&non_interleaved),
            RewriteContext {
                format: ApiFormat::AnthropicMessages,
                session_hint: Some("r3-thinking-non-interleaved"),
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(out_ni.rewritten);
    let msgs_ni = from_bytes(&out_ni.body)["messages"].as_array().unwrap().clone();
    assert_anthropic_invariants(&msgs_ni);
    // The first assistant message in the kept tool loop MUST begin with `thinking` (not bare `tool_use`!)
    let first_asst = msgs_ni
        .iter()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("assistant") && m["content"].is_array())
        .expect("kept assistant tool loop");
    assert_eq!(
        first_asst["content"][0]["type"], "thinking",
        "non-interleaved thinking loop must retain its opening thinking block"
    );
    let dumped_ni = serde_json::to_string(&msgs_ni).unwrap();
    assert!(dumped_ni.contains("tu_1") && dumped_ni.contains("tu_2"));

    // Case B: Interleaved thinking (each step starts with its own `thinking` block) MUST remain
    // foldable between steps so older steps can be reclaimed cleanly!
    let interleaved = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 8192,
        "thinking": { "type": "adaptive" },
        "messages": [
            { "role": "user", "content": "Investigate latency" },
            {
                "role": "assistant",
                "content": [
                    { "type": "thinking", "thinking": padding("step1_think", 100), "signature": "sig_a" },
                    { "type": "tool_use", "id": "il_1", "name": "Bash", "input": { "cmd": "bench" } }
                ]
            },
            {
                "role": "user",
                "content": [{ "type": "tool_result", "tool_use_id": "il_1", "content": padding("step1_res", 100) }]
            },
            {
                "role": "assistant",
                "content": [
                    { "type": "thinking", "thinking": "Step 2 analysis", "signature": "sig_b" },
                    { "type": "tool_use", "id": "il_2", "name": "Read", "input": { "path": "b.rs" } }
                ]
            },
            {
                "role": "user",
                "content": [{ "type": "tool_result", "tool_use_id": "il_2", "content": "fn b() {}" }]
            },
            {
                "role": "assistant",
                "content": [
                    { "type": "thinking", "thinking": "Step 3 final check", "signature": "sig_c" },
                    { "type": "tool_use", "id": "il_3", "name": "Bash", "input": { "cmd": "test" } }
                ]
            },
            {
                "role": "user",
                "content": [{ "type": "tool_result", "tool_use_id": "il_3", "content": "ok" }]
            }
        ]
    });

    let out_il = rewriter
        .rewrite_request(
            to_bytes(&interleaved),
            RewriteContext {
                format: ApiFormat::AnthropicMessages,
                session_hint: Some("r3-thinking-interleaved"),
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(out_il.rewritten);
    let msgs_il = from_bytes(&out_il.body)["messages"].as_array().unwrap().clone();
    assert_anthropic_invariants(&msgs_il);
    let dumped_il = serde_json::to_string(&msgs_il).unwrap();
    assert!(!dumped_il.contains("il_1"), "interleaved step 1 should fold cleanly");
    assert!(dumped_il.contains("il_2") && dumped_il.contains("il_3"));
    assert_eq!(msgs_il[1]["content"][0]["type"], "thinking");
    assert_eq!(msgs_il[1]["content"][0]["signature"], "sig_b");
}

#[test]
fn audit_r3_anthropic_wrapped_unwrapped_string_cache_control_preserves_epoch_and_key() {
    let rewriter = SawtoothRewriter::new(Arc::new(NoopBriefProvider));
    let config = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 450,
        keep_recent_turns: 2,
        ..SawtoothConfig::default()
    };

    // Turn 1: both `messages[0]` and `messages[cutoff_index]` are wrapped as 1-element text arrays
    // with `cache_control: {"type": "ephemeral"}` (Cline / Roo Code / Aider pattern).
    let turn1 = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 4096,
        "messages": [
            {
                "role": "user",
                "content": [{ "type": "text", "text": padding("wrap_u0", 90), "cache_control": { "type": "ephemeral" } }]
            },
            { "role": "assistant", "content": padding("wrap_a0", 90) },
            { "role": "user", "content": padding("wrap_u1", 90) },
            {
                "role": "assistant",
                "content": [{ "type": "text", "text": "Cutoff wrapped msg", "cache_control": { "type": "ephemeral" } }]
            },
            { "role": "user", "content": "Prompt 1" }
        ]
    });

    let o1 = rewriter
        .rewrite_request(
            to_bytes(&turn1),
            RewriteContext {
                format: ApiFormat::AnthropicMessages,
                session_hint: None,
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(o1.rewritten);
    assert_eq!(o1.epoch_number, 1);
    let m1 = from_bytes(&o1.body)["messages"].as_array().unwrap().clone();

    // Turn 2: client slides breakpoints forward and UNWRAPS both `messages[0]` and
    // `messages[cutoff_index]` back to plain strings `"..."`!
    let turn2 = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 4096,
        "messages": [
            { "role": "user", "content": padding("wrap_u0", 90) },
            { "role": "assistant", "content": padding("wrap_a0", 90) },
            { "role": "user", "content": padding("wrap_u1", 90) },
            { "role": "assistant", "content": "Cutoff wrapped msg" },
            { "role": "user", "content": "Prompt 1" },
            { "role": "assistant", "content": "Reply 1" },
            {
                "role": "user",
                "content": [{ "type": "text", "text": "Prompt 2", "cache_control": { "type": "ephemeral" } }]
            }
        ]
    });

    let o2 = rewriter
        .rewrite_request(
            to_bytes(&turn2),
            RewriteContext {
                format: ApiFormat::AnthropicMessages,
                session_hint: None,
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(o2.rewritten);
    assert_eq!(
        o2.conversation_key, o1.conversation_key,
        "unwrapping messages[0] from text+cache_control block to string must preserve conversation_key"
    );
    assert_eq!(
        o2.epoch_number, 1,
        "unwrapping messages[cutoff] from text+cache_control block to string must preserve Epoch 1"
    );
    assert_eq!(o2.cutoff_index, o1.cutoff_index);
    let m2 = from_bytes(&o2.body)["messages"].as_array().unwrap().clone();
    assert_eq!(m1[0], m2[0], "pinned brief prefix must remain 100% byte-identical");
}

#[test]
fn audit_r3_immovable_tools_overhead_prevents_turn1_inflation_and_epoch_runaway() {
    let rewriter = SawtoothRewriter::new(Arc::new(NoopBriefProvider));
    // Large static MCP `tools` + `system` overhead (~950 tokens) EXCEEDING `fold_threshold_tokens` (600)!
    let config = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 600,
        keep_recent_turns: 2,
        ..SawtoothConfig::default()
    };

    let big_tools = json!([
        { "name": "mcp_tool_1", "description": padding("mcp_schema_1", 150) },
        { "name": "mcp_tool_2", "description": padding("mcp_schema_2", 150) }
    ]);

    // 1. Short conversation with huge static tools: MUST pass through untouched (no pointless Turn-1 inflation!)
    let mut messages = vec![
        json!({ "role": "user", "content": "Hi 1" }),
        json!({ "role": "assistant", "content": "Hello 1" }),
        json!({ "role": "user", "content": "Hi 2" }),
        json!({ "role": "assistant", "content": "Hello 2" }),
        json!({ "role": "user", "content": "Hi 3" }),
    ];

    let o_short = rewriter
        .rewrite_request(
            to_bytes(&json!({
                "model": "gpt-5",
                "tools": big_tools,
                "messages": messages
            })),
            RewriteContext {
                format: ApiFormat::OpenAiChatCompletions,
                session_hint: Some("r3-big-tools"),
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(
        !o_short.rewritten,
        "short history must pass through when only immovable tools overhead exceeds threshold"
    );

    // 2. Manual fold MUST still work unconditionally even when below effective_threshold!
    let o_manual = rewriter
        .rewrite_request(
            to_bytes(&json!({
                "model": "gpt-5",
                "tools": big_tools,
                "messages": messages
            })),
            RewriteContext {
                format: ApiFormat::OpenAiChatCompletions,
                session_hint: Some("r3-big-tools"),
                workspace_hint: None,
                force_manual_fold: true,
            },
            &config,
        )
        .unwrap();
    assert!(o_manual.rewritten);
    assert_eq!(o_manual.epoch_number, 1);
    let m1 = from_bytes(&o_manual.body)["messages"].as_array().unwrap().clone();

    // 3. Subsequent short turns MUST stay pinned in Epoch 1 with 100% byte-identical prefix
    //    instead of thrashing Epoch 1 -> Epoch 2 -> Epoch 3 -> Epoch 4 on every turn!
    for step in 1..=3 {
        messages.push(json!({ "role": "assistant", "content": format!("Reply {step}") }));
        messages.push(json!({ "role": "user", "content": format!("Follow-up {step}") }));
        let o_next = rewriter
            .rewrite_request(
                to_bytes(&json!({
                    "model": "gpt-5",
                    "tools": big_tools,
                    "messages": messages
                })),
                RewriteContext {
                    format: ApiFormat::OpenAiChatCompletions,
                    session_hint: Some("r3-big-tools"),
                    workspace_hint: None,
                    force_manual_fold: false,
                },
                &config,
            )
            .unwrap();
        assert!(o_next.rewritten);
        assert_eq!(
            o_next.epoch_number, 1,
            "step {step} must stay pinned in Epoch 1 instead of thrashing epochs per turn"
        );
        assert_eq!(o_next.cutoff_index, o_manual.cutoff_index);
        let mn = from_bytes(&o_next.body)["messages"].as_array().unwrap().clone();
        assert_eq!(m1[0], mn[0], "brief prefix must stay byte-identical at step {step}");
    }
}

#[test]
fn audit_r3_responses_sequential_item_reference_turns_fold_cleanly_while_parallel_batch_stays_atomic()
{
    let rewriter = SawtoothRewriter::new(Arc::new(NoopBriefProvider));
    let config = SawtoothConfig {
        enabled: true,
        fold_threshold_tokens: 450,
        keep_recent_turns: 2,
        ..SawtoothConfig::default()
    };

    // Multi-turn sequential `item_reference` tool loop, where Turn 3 is a parallel batch
    // `[item_ref_rs3, item_ref_fc3a, item_ref_fc3b, fco_3a, fco_3b]`.
    // Turn 1 & Turn 2 MUST be cleanly separable/foldable (NOT fused into Turn 3!), while
    // Turn 3's entire parallel batch MUST remain 100% atomic!
    let req = json!({
        "model": "gpt-5-codex",
        "input": [
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "Fix" }] },
            // Turn 1 (should fold!)
            { "type": "item_reference", "id": "rs_1" },
            { "type": "item_reference", "id": "fc_1" },
            { "type": "function_call_output", "call_id": "c1", "output": padding("out_1", 100) },
            // Turn 2 (should fold!)
            { "type": "item_reference", "id": "rs_2" },
            { "type": "item_reference", "id": "fc_2" },
            { "type": "function_call_output", "call_id": "c2", "output": padding("out_2", 100) },
            // Turn 3 (kept atomic unit #1: parallel batch!)
            { "type": "item_reference", "id": "rs_3" },
            { "type": "item_reference", "id": "fc_3a" },
            { "type": "item_reference", "id": "fc_3b" },
            { "type": "function_call_output", "call_id": "c3a", "output": "ok_3a" },
            { "type": "function_call_output", "call_id": "c3b", "output": "ok_3b" },
            // Turn 4 (kept atomic unit #2)
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "Continue" }] }
        ]
    });

    let outcome = rewriter
        .rewrite_request(
            to_bytes(&req),
            RewriteContext {
                format: ApiFormat::OpenAiResponses,
                session_hint: Some("r3-item-ref-turns"),
                workspace_hint: None,
                force_manual_fold: false,
            },
            &config,
        )
        .unwrap();
    assert!(outcome.rewritten);
    assert_eq!(outcome.epoch_number, 1);
    let kept = from_bytes(&outcome.body)["input"].as_array().unwrap().clone();
    let dumped = serde_json::to_string(&kept).unwrap();

    // Turns 1 & 2 folded cleanly!
    assert!(!dumped.contains("rs_1") && !dumped.contains("out_1"));
    assert!(!dumped.contains("rs_2") && !dumped.contains("out_2"));

    // Turn 3's ENTIRE parallel batch `[rs_3, fc_3a, fc_3b, c3a, c3b]` kept intact!
    assert_eq!(kept[1]["type"], "item_reference");
    assert_eq!(kept[1]["id"], "rs_3");
    assert_eq!(kept[2]["id"], "fc_3a");
    assert_eq!(kept[3]["id"], "fc_3b");
    assert_eq!(kept[4]["call_id"], "c3a");
    assert_eq!(kept[5]["call_id"], "c3b");
    assert_eq!(kept[6]["role"], "user");
}
