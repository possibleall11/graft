use std::io::{BufRead, BufReader, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use graft_core::{
    CreateNodeInput, Edge, EdgeKind, GraftError, GraftStore, Node, NodeKind, NodeStatus,
    UpdateNodeInput, VerdictBy,
};
use graft_mcp::protocol::{
    read_bounded_line, ReadLineResult, ERR_INVALID_PARAMS, ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND, ERR_PARSE_ERROR,
};
use graft_mcp::tools::{build_concise_tree, tool_error_from_graft_error};
use graft_mcp::{
    open_store_from_config, parse_cli_args, McpServer, DB_PATH_ENV_VAR, SERVER_NAME, VERSION,
};
use serde_json::{json, Value};
use uuid::Uuid;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let path = std::env::temp_dir().join(format!("graft-mcp-{prefix}-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

struct McpChild {
    child: std::process::Child,
    stdin: Option<std::process::ChildStdin>,
    stdout: BufReader<std::process::ChildStdout>,
}

impl McpChild {
    fn spawn(args: &[&str], env_vars: &[(&str, &str)], cwd: Option<&Path>) -> Self {
        let bin = env!("CARGO_BIN_EXE_graft-mcp");
        let mut cmd = Command::new(bin);
        cmd.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env_remove(DB_PATH_ENV_VAR);
        for (k, v) in env_vars {
            cmd.env(k, v);
        }
        if let Some(dir) = cwd {
            cmd.current_dir(dir);
        }
        let mut child = cmd.spawn().expect("spawn graft-mcp binary");
        let stdin = child.stdin.take().expect("take child stdin");
        let stdout = BufReader::new(child.stdout.take().expect("take child stdout"));
        Self {
            child,
            stdin: Some(stdin),
            stdout,
        }
    }

    fn send_raw(&mut self, line: &str) {
        let stdin = self.stdin.as_mut().expect("stdin still open");
        stdin.write_all(line.as_bytes()).expect("write stdin");
        stdin.write_all(b"\n").expect("write newline");
        stdin.flush().expect("flush stdin");
    }

    fn send_json(&mut self, msg: &Value) {
        self.send_raw(&serde_json::to_string(msg).expect("serialize request"));
    }

    fn read_response(&mut self) -> Value {
        let mut line = String::new();
        let n = self.stdout.read_line(&mut line).expect("read stdout line");
        assert!(n > 0, "unexpected EOF waiting for JSON-RPC response");
        assert!(
            line.ends_with('\n'),
            "expected newline-terminated JSON-RPC response: {line:?}"
        );
        serde_json::from_str(line.trim_end()).expect("stdout line must be pure valid JSON")
    }

    fn request(&mut self, id: i64, method: &str, params: Value) -> Value {
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        self.send_json(&msg);
        let resp = self.read_response();
        assert_eq!(resp["jsonrpc"], "2.0");
        assert_eq!(resp["id"], id);
        resp
    }

    fn call_tool(&mut self, id: i64, name: &str, arguments: Value) -> Value {
        self.request(
            id,
            "tools/call",
            json!({
                "name": name,
                "arguments": arguments,
            }),
        )
    }

    fn shutdown_and_verify(mut self) -> (std::process::ExitStatus, String) {
        drop(self.stdin.take());
        let mut leftover = String::new();
        let bytes = self
            .stdout
            .read_line(&mut leftover)
            .expect("check stdout EOF");
        assert_eq!(
            bytes, 0,
            "unexpected trailing bytes on stdout after shutdown: {leftover:?}"
        );
        let status = self.child.wait().expect("wait for graft-mcp");
        let mut stderr = String::new();
        if let Some(mut err_pipe) = self.child.stderr.take() {
            let _ = std::io::Read::read_to_string(&mut err_pipe, &mut stderr);
        }
        (status, stderr)
    }
}

#[test]
fn test_full_stdio_binary_roundtrip_all_six_tools() {
    let tmp = TempDir::new("full-roundtrip");
    let db_path = tmp.path().join("graft.db");
    let repo_dir = tmp.path().join("my-repo");
    let sub_dir = repo_dir.join("crates").join("engine");
    std::fs::create_dir_all(&sub_dir).expect("create repo subdirs");

    let db_str = db_path.to_string_lossy().to_string();
    let repo_str = repo_dir.to_string_lossy().to_string();
    let sub_str = sub_dir.to_string_lossy().to_string();

    let mut proc = McpChild::spawn(&["--db", &db_str], &[], Some(&repo_dir));

    // 1. initialize
    let init = proc.request(
        1,
        "initialize",
        json!({
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": { "name": "integration-test", "version": "0.1" }
        }),
    );
    assert!(init.get("error").is_none(), "init error: {init}");
    assert_eq!(init["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(init["result"]["serverInfo"]["name"], SERVER_NAME);
    assert_eq!(init["result"]["serverInfo"]["version"], VERSION);
    assert_eq!(init["result"]["capabilities"]["tools"]["listChanged"], false);

    // 2. notifications/initialized (must produce NO response)
    proc.send_json(&json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    }));

    // 3. ping, resources/list, resources/templates/list, prompts/list
    let ping = proc.request(2, "ping", json!({}));
    assert_eq!(ping["result"], json!({}));

    let resources = proc.request(3, "resources/list", json!({}));
    assert_eq!(resources["result"], json!({ "resources": [] }));

    let templates = proc.request(4, "resources/templates/list", json!({}));
    assert_eq!(templates["result"], json!({ "resourceTemplates": [] }));

    let prompts = proc.request(5, "prompts/list", json!({}));
    assert_eq!(prompts["result"], json!({ "prompts": [] }));

    // 4. tools/list — exactly 6 focused tools with strict schemas
    let tools_resp = proc.request(6, "tools/list", json!({}));
    let tools = tools_resp["result"]["tools"]
        .as_array()
        .expect("tools array");
    assert_eq!(tools.len(), 6);
    let tools_list_bytes = serde_json::to_string(&tools_resp["result"]).unwrap().len();
    assert!(
        tools_list_bytes < 6000,
        "tools/list schema should remain low-prompt-overhead, got {tools_list_bytes} bytes"
    );
    let tool_names: Vec<&str> = tools
        .iter()
        .map(|t| t["name"].as_str().expect("tool name"))
        .collect();
    assert_eq!(
        tool_names,
        vec![
            "graft_hydrate",
            "graft_propose",
            "graft_verdict",
            "graft_check_redlines",
            "graft_complete",
            "graft_status",
        ]
    );
    for tool in tools {
        let schema = &tool["inputSchema"];
        assert_eq!(schema["type"], "object");
        assert_eq!(schema["additionalProperties"], false);
        assert!(schema["properties"]["workspace_path"].is_object());
        assert!(schema["properties"]["topic_id"].is_object());
    }

    // 5. graft_propose Goal
    let goal_resp = proc.call_tool(
        7,
        "graft_propose",
        json!({
            "workspace_path": repo_str,
            "kind": "goal",
            "title": "Build fast local cache layer",
            "detail": "Zero external daemons, deterministic sub-50ms reads.",
            "source_tool": "codex",
            "source_session_id": "sess-001"
        }),
    );
    assert_eq!(goal_resp["result"]["isError"], false);
    let goal_sc = &goal_resp["result"]["structuredContent"];
    let topic_id = goal_sc["topic_id"].as_str().expect("topic_id").to_string();
    let goal_id = goal_sc["node"]["id"].as_str().expect("goal_id").to_string();
    assert_eq!(goal_sc["node"]["kind"], "goal");
    assert_eq!(goal_sc["node"]["human_locked"], false);

    // 6. graft_propose Proposal with premises + subparts + parent_id + file_anchors
    //    Notice we pass `sub_str` (a subdirectory) to verify `find_workspace_for_path` reuse!
    let prop1_resp = proc.call_tool(
        8,
        "graft_propose",
        json!({
            "workspace_path": sub_str,
            "kind": "proposal",
            "title": "Use Redis cluster for local session cache",
            "detail": "Run a Redis instance alongside the desktop app for session lookups.",
            "parent_id": goal_id,
            "premises": [
                "External Redis daemon is acceptable locally",
                "Local IPC latency under 5ms"
            ],
            "subparts": [
                "Add Redis client connection pool",
                "Add fallback SQLite cache table"
            ],
            "file_anchors": ["crates/engine/src/cache.rs"],
            "source_tool": "antigravity"
        }),
    );
    assert_eq!(prop1_resp["result"]["isError"], false);
    let prop1_sc = &prop1_resp["result"]["structuredContent"];
    assert_eq!(prop1_sc["topic_id"], topic_id);
    let prop1_id = prop1_sc["node"]["id"].as_str().unwrap().to_string();
    assert!(prop1_sc["parent_edge_id"].as_str().is_some());

    let premises = prop1_sc["premises"].as_array().unwrap();
    assert_eq!(premises.len(), 2);
    let redis_premise_id = premises[0]["node"]["id"].as_str().unwrap().to_string();
    assert_eq!(premises[0]["reused"], false);
    assert_eq!(premises[0]["node"]["kind"], "premise");

    let subparts = prop1_sc["subparts"].as_array().unwrap();
    assert_eq!(subparts.len(), 2);
    let sub1_id = subparts[0]["node"]["id"].as_str().unwrap().to_string();
    let sub2_id = subparts[1]["node"]["id"].as_str().unwrap().to_string();
    assert_eq!(subparts[0]["node"]["kind"], "proposal");
    assert_eq!(subparts[1]["node"]["kind"], "proposal");

    // 7. Second proposal reusing the same premise text + a Gap node
    let prop2_resp = proc.call_tool(
        9,
        "graft_propose",
        json!({
            "topic_id": topic_id,
            "title": "Add Redis pubsub invalidation",
            "detail": "Broadcast cache invalidation through Redis pubsub channels.",
            "premises": ["External Redis daemon is acceptable locally"]
        }),
    );
    let prop2_sc = &prop2_resp["result"]["structuredContent"];
    let prop2_id = prop2_sc["node"]["id"].as_str().unwrap().to_string();
    assert_eq!(prop2_sc["premises"][0]["reused"], true);
    assert_eq!(prop2_sc["premises"][0]["node"]["id"], redis_premise_id);

    let gap_resp = proc.call_tool(
        10,
        "graft_propose",
        json!({
            "topic_id": topic_id,
            "kind": "gap",
            "title": "Benchmark SQLite WAL read throughput under 500 nodes"
        }),
    );
    let gap_id = gap_resp["result"]["structuredContent"]["node"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    // 8. Partial rejection via graft_verdict on the shared Redis premise (promote_global_redline = true)
    let reject_resp = proc.call_tool(
        11,
        "graft_verdict",
        json!({
            "node_id": redis_premise_id,
            "status": "reject",
            "reason": "禁止引入外部 Redis 进程；必须保持单二进制零外部依赖 (no external Redis daemon)",
            "promote_global_redline": true
        }),
    );
    assert_eq!(reject_resp["result"]["isError"], false);
    let reject_sc = &reject_resp["result"]["structuredContent"];
    assert_eq!(reject_sc["action"], "reject");
    let staled: Vec<&str> = reject_sc["outcome"]["staled_node_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(staled.contains(&prop1_id.as_str()), "prop1 must be staled: {staled:?}");
    assert!(staled.contains(&prop2_id.as_str()), "prop2 must be staled: {staled:?}");
    assert!(
        !staled.contains(&sub2_id.as_str()),
        "PartOf subpart must NOT be staled when parent's premise is rejected directly"
    );
    assert_eq!(reject_sc["outcome"]["global_redline_created"], true);
    assert!(reject_sc["outcome"]["global_redline"]["is_global_redline"]
        .as_bool()
        .unwrap());

    // 9. Partial rejection of sub1 leaves PartOf sibling sub2 untouched
    let sub1_reject = proc.call_tool(
        12,
        "graft_verdict",
        json!({
            "node_id": sub1_id,
            "status": "reject",
            "reason": "Redis client pool is unnecessary without Redis"
        }),
    );
    assert_eq!(sub1_reject["result"]["isError"], false);
    let untouched: Vec<&str> = sub1_reject["result"]["structuredContent"]["outcome"]
        ["untouched_sibling_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(untouched, vec![sub2_id.as_str()]);

    // 10. Proposing a colliding Redis idea automatically surfaces redline_warnings!
    let collide_resp = proc.call_tool(
        13,
        "graft_propose",
        json!({
            "topic_id": topic_id,
            "title": "Embed Redis daemon wrapper",
            "detail": "Spawn an external Redis daemon for caching."
        }),
    );
    assert_eq!(collide_resp["result"]["isError"], false);
    let collide_sc = &collide_resp["result"]["structuredContent"];
    let warnings = collide_sc["redline_warnings"].as_array().unwrap();
    assert!(
        !warnings.is_empty(),
        "expected automatic redline_warnings on Redis collision"
    );
    let summary_text = collide_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(
        summary_text.contains("WARNING:"),
        "expected warning banner in summary text: {summary_text}"
    );

    // 11. graft_check_redlines (English & CJK Chinese)
    let rl_en = proc.call_tool(
        14,
        "graft_check_redlines",
        json!({
            "workspace_path": repo_str,
            "text": "Should we deploy an external Redis daemon for session caching?",
            "limit": 5
        }),
    );
    assert_eq!(rl_en["result"]["isError"], false);
    let rl_en_sc = &rl_en["result"]["structuredContent"];
    assert_eq!(rl_en_sc["has_collisions"], true);
    let first_match = &rl_en_sc["matches"][0];
    assert!(
        first_match["verdict_reason"]
            .as_str()
            .unwrap_or("")
            .contains("Redis"),
        "expected exact verdict_reason in match: {first_match}"
    );

    let rl_zh = proc.call_tool(
        15,
        "graft_check_redlines",
        json!({
            "topic_id": topic_id,
            "text": "我们能否引入外部 Redis 进程来做本地缓存"
        }),
    );
    assert_eq!(rl_zh["result"]["isError"], false);
    assert_eq!(rl_zh["result"]["structuredContent"]["has_collisions"], true);

    // 12. graft_verdict accept + graft_complete on sub2
    let accept_sub2 = proc.call_tool(
        16,
        "graft_verdict",
        json!({
            "node_id": sub2_id,
            "status": "accept",
            "reason": "SQLite embedded cache table fits zero-daemon requirement",
            "verdict_by": "evidence"
        }),
    );
    assert_eq!(accept_sub2["result"]["isError"], false);
    assert_eq!(
        accept_sub2["result"]["structuredContent"]["outcome"]["accepted_node"]["status"],
        "accepted"
    );

    let complete_sub2 = proc.call_tool(
        17,
        "graft_complete",
        json!({
            "workspace_path": repo_str,
            "topic_id": topic_id,
            "node_id": sub2_id,
            "file_anchors": ["crates/engine/src/sqlite_cache.rs", "crates/engine/tests/cache.rs"],
            "note": "Implemented embedded SQLite cache with WAL benchmarks passing."
        }),
    );
    assert_eq!(complete_sub2["result"]["isError"], false);
    let completed_node = &complete_sub2["result"]["structuredContent"]["node"];
    assert_eq!(completed_node["status"], "completed");
    assert_eq!(
        completed_node["verdict_reason"],
        "Implemented embedded SQLite cache with WAL benchmarks passing."
    );
    assert_eq!(
        completed_node["file_anchors"],
        json!(["crates/engine/src/sqlite_cache.rs", "crates/engine/tests/cache.rs"])
    );

    // 13. graft_hydrate with focus_node_id + token_budget
    let hydrate = proc.call_tool(
        18,
        "graft_hydrate",
        json!({
            "workspace_path": repo_str,
            "focus_node_id": sub2_id,
            "token_budget": 1200
        }),
    );
    assert_eq!(hydrate["result"]["isError"], false);
    let hydrate_content = hydrate["result"]["content"].as_array().unwrap();
    assert_eq!(hydrate_content.len(), 2);
    let brief_md = hydrate_content[0]["text"].as_str().unwrap();
    let meta_text = hydrate_content[1]["text"].as_str().unwrap();
    let meta_json: Value = serde_json::from_str(meta_text).expect("compact metadata json");
    assert!(meta_json.get("rendered_markdown").is_none(), "metadata block must not duplicate brief markdown");
    assert_eq!(meta_json["topic_id"], topic_id);
    assert!(meta_json["estimated_tokens"].as_u64().unwrap() <= 1200);

    assert!(brief_md.contains("[GOAL]"));
    assert!(brief_md.contains("[REJECTED & RED-LINES — DO NOT RE-PROPOSE]"));
    assert!(brief_md.contains("[ACCEPTED SPINE]"));
    assert!(brief_md.contains("[COMPLETED]"));
    assert!(brief_md.contains("[STALE — NEEDS RE-THINK]"));
    assert!(brief_md.contains("[OPEN FRONTIER — NEXT FOCUS]"));

    // 14. graft_status concise tree summary
    let status = proc.call_tool(
        19,
        "graft_status",
        json!({
            "workspace_path": repo_str
        }),
    );
    assert_eq!(status["result"]["isError"], false);
    let status_sc = &status["result"]["structuredContent"];
    assert_eq!(status_sc["topic"]["id"], topic_id);
    assert_eq!(status_sc["goals"].as_array().unwrap().len(), 1);
    assert_eq!(status_sc["stale_nodes"].as_array().unwrap().len(), 2);
    assert_eq!(status_sc["open_gaps"].as_array().unwrap().len(), 1);
    assert_eq!(status_sc["open_gaps"][0]["id"], gap_id);
    assert!(status_sc["counts_by_status"]["completed"].as_u64().unwrap() >= 1);
    assert!(status_sc["counts_by_status"]["rejected"].as_u64().unwrap() >= 2);
    assert!(!status_sc["active_redlines"].as_array().unwrap().is_empty());
    assert!(!status_sc["tree"].as_array().unwrap().is_empty());

    // 15. Clean shutdown on EOF
    let (exit, _stderr) = proc.shutdown_and_verify();
    assert!(exit.success(), "graft-mcp exited non-zero: {exit}");

    // Verify only ONE workspace was created despite calling from both repo_dir and sub_dir!
    let store = GraftStore::open(&db_path).expect("reopen db");
    assert_eq!(store.list_workspaces().unwrap().len(), 1);
}

#[test]
fn test_human_authority_lock_enforcement_and_no_human_spoofing() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace("/tmp/graft-human-lock-ws", Some("lock-ws")).unwrap();
    let topic = store.create_topic(&ws.id, "Lock Topic", "", true).unwrap();

    let mut locked_input = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Premise,
        "Never mutate user default Codex provider",
    );
    locked_input.detail = "User manually locked this constraint.".to_string();
    locked_input.status = NodeStatus::Accepted;
    locked_input.verdict_by = Some(VerdictBy::Human);
    locked_input.human_locked = true;
    let locked_node = store.create_node(locked_input).unwrap();

    let mut server = McpServer::with_default_workspace(store, "/tmp/graft-human-lock-ws");

    // 1. Agent verdict reject on human-locked node -> MCP isError: true (`human_locked`)
    let reject_locked = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "graft_verdict",
                "arguments": {
                    "node_id": locked_node.id,
                    "status": "reject",
                    "reason": "Agent wants to override"
                }
            }
        }))
        .unwrap();
    assert!(reject_locked.get("error").is_none());
    assert_eq!(reject_locked["result"]["isError"], true);
    assert_eq!(
        reject_locked["result"]["structuredContent"]["error"]["code"],
        "human_locked"
    );

    // 2. Agent verdict accept on human-locked node -> MCP isError: true (`human_locked`)
    let accept_locked = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "graft_verdict",
                "arguments": {
                    "node_id": locked_node.id,
                    "status": "accept",
                    "verdict_by": "evidence"
                }
            }
        }))
        .unwrap();
    assert_eq!(accept_locked["result"]["isError"], true);
    assert_eq!(
        accept_locked["result"]["structuredContent"]["error"]["code"],
        "human_locked"
    );

    // 3. Attempting to spoof `verdict_by: "human"` over MCP -> JSON-RPC -32602 Invalid params
    let spoof = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "graft_verdict",
                "arguments": {
                    "node_id": locked_node.id,
                    "status": "reject",
                    "reason": "Trying to spoof human",
                    "verdict_by": "human"
                }
            }
        }))
        .unwrap();
    assert_eq!(spoof["error"]["code"], ERR_INVALID_PARAMS);

    // 4. graft_complete on human-locked node -> MCP isError: true (`human_locked`)
    let complete_locked = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "graft_complete",
                "arguments": {
                    "node_id": locked_node.id,
                    "note": "Attempting to complete locked node"
                }
            }
        }))
        .unwrap();
    assert_eq!(complete_locked["result"]["isError"], true);
    assert_eq!(
        complete_locked["result"]["structuredContent"]["error"]["code"],
        "human_locked"
    );

    // 5. graft_propose reusing a human-locked premise by title links BasedOn WITHOUT mutating it
    let propose_using_locked = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "graft_propose",
                "arguments": {
                    "title": "Add isolated [profiles.graft] entry",
                    "premises": ["Never mutate user default Codex provider"]
                }
            }
        }))
        .unwrap();
    assert_eq!(propose_using_locked["result"]["isError"], false);
    assert_eq!(
        propose_using_locked["result"]["structuredContent"]["premises"][0]["reused"],
        true
    );
    assert_eq!(
        propose_using_locked["result"]["structuredContent"]["premises"][0]["node"]["id"],
        locked_node.id
    );

    // Confirm the human-locked node remained completely intact in SQLite
    let refreshed = server.store().get_node(&locked_node.id).unwrap();
    assert_eq!(refreshed.status, NodeStatus::Accepted);
    assert!(refreshed.human_locked);
    assert_eq!(refreshed.verdict_by, Some(VerdictBy::Human));
    assert_eq!(refreshed.detail, "User manually locked this constraint.");
}

#[test]
fn test_protocol_errors_malformed_json_invalid_params_and_recovery() {
    let store = GraftStore::open_in_memory().unwrap();
    let mut server = McpServer::with_default_workspace(store, "/tmp/graft-err-ws");

    // Stream containing blank lines, malformed JSON, invalid UTF-8, unknown method,
    // unknown notification, invalid request, invalid params, batch, and valid ping!
    let mut input: Vec<u8> = Vec::new();
    input.extend_from_slice(b"\n   \r\n");
    input.extend_from_slice(b"{not valid json\n");
    input.extend_from_slice(&[0xff, 0xfe, b'\n']);
    input.extend_from_slice(b"{\"jsonrpc\":\"1.0\",\"id\":1,\"method\":\"ping\"}\r\n");
    input.extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":true,\"method\":\"ping\"}\n");
    input.extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"method\":\"unknown/notification\"}\n");
    input.extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":\"req-u\",\"method\":\"no/such/method\"}\n");
    input.extend_from_slice(b"[]\n");
    input.extend_from_slice(
        b"[{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"ping\"},{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"},{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"ping\"}]\n",
    );
    input.extend_from_slice(
        b"{\"jsonrpc\":\"2.0\",\"id\":12,\"method\":\"tools/call\",\"params\":{\"name\":\"graft_unknown\",\"arguments\":{}}}\n",
    );
    input.extend_from_slice(
        b"{\"jsonrpc\":\"2.0\",\"id\":13,\"method\":\"tools/call\",\"params\":{\"name\":\"graft_propose\",\"arguments\":{\"title\":\"x\",\"unexpected_field\":1}}}\n",
    );
    input.extend_from_slice(
        b"{\"jsonrpc\":\"2.0\",\"id\":14,\"method\":\"tools/call\",\"params\":{\"name\":\"graft_verdict\",\"arguments\":{\"node_id\":\"n1\",\"status\":\"reject\"}}}\n",
    );
    input.extend_from_slice(
        b"{\"jsonrpc\":\"2.0\",\"id\":15,\"method\":\"tools/call\",\"params\":{\"name\":\"graft_verdict\",\"arguments\":{\"node_id\":\"n1\",\"status\":\"accept\",\"promote_global_redline\":true}}}\n",
    );
    input.extend_from_slice(
        b"{\"jsonrpc\":\"2.0\",\"id\":16,\"method\":\"tools/call\",\"params\":{\"name\":\"graft_hydrate\",\"arguments\":{\"token_budget\":0}}}\n",
    );
    input.extend_from_slice(
        b"{\"jsonrpc\":\"2.0\",\"id\":17,\"method\":\"tools/call\",\"params\":{\"name\":\"graft_check_redlines\",\"arguments\":{\"text\":\"hi\",\"limit\":999}}}\n",
    );
    input.extend_from_slice(
        b"{\"jsonrpc\":\"2.0\",\"id\":18,\"method\":\"tools/call\",\"params\":{\"name\":\"graft_propose\",\"arguments\":{\"title\":\"x\",\"kind\":\"red_line\"}}}\n",
    );
    input.extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":99,\"method\":\"ping\"}"); // no trailing newline

    let mut output: Vec<u8> = Vec::new();
    server
        .serve_io(Cursor::new(input), &mut output)
        .expect("serve_io should survive all malformed inputs");

    assert!(server.is_initialized());

    let lines: Vec<Value> = String::from_utf8(output)
        .expect("valid UTF-8 stdout")
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid JSON line"))
        .collect();

    assert_eq!(lines.len(), 15, "responses: {lines:#?}");
    assert_eq!(lines[0]["error"]["code"], ERR_PARSE_ERROR);
    assert_eq!(lines[0]["id"], Value::Null);
    assert_eq!(lines[1]["error"]["code"], ERR_PARSE_ERROR);
    assert_eq!(lines[2]["error"]["code"], ERR_INVALID_REQUEST);
    assert_eq!(lines[2]["id"], 1);
    assert_eq!(lines[3]["error"]["code"], ERR_INVALID_REQUEST);
    assert_eq!(lines[3]["id"], Value::Null);
    // unknown/notification produced NO response
    assert_eq!(lines[4]["error"]["code"], ERR_METHOD_NOT_FOUND);
    assert_eq!(lines[4]["id"], "req-u");
    assert_eq!(lines[5]["error"]["code"], ERR_INVALID_REQUEST); // empty batch []
    // batch response array with 2 replies (notification omitted)
    let batch = lines[6].as_array().expect("batch response array");
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0]["id"], 10);
    assert_eq!(batch[1]["id"], 11);
    // tool call invalid params (-32602)
    assert_eq!(lines[7]["error"]["code"], ERR_INVALID_PARAMS);
    assert_eq!(lines[8]["error"]["code"], ERR_INVALID_PARAMS);
    assert_eq!(lines[9]["error"]["code"], ERR_INVALID_PARAMS);
    assert_eq!(lines[10]["error"]["code"], ERR_INVALID_PARAMS);
    assert_eq!(lines[11]["error"]["code"], ERR_INVALID_PARAMS);
    assert_eq!(lines[12]["error"]["code"], ERR_INVALID_PARAMS);
    assert_eq!(lines[13]["error"]["code"], ERR_INVALID_PARAMS);
    // server recovered cleanly and answered final ping
    assert_eq!(lines[14]["id"], 99);
    assert_eq!(lines[14]["result"], json!({}));
}

#[test]
fn test_domain_errors_atomicity_and_cycle_detected_mapping() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws1 = store.get_or_create_workspace("/tmp/graft-ws-1", Some("ws1")).unwrap();
    let ws2 = store.get_or_create_workspace("/tmp/graft-ws-2", Some("ws2")).unwrap();
    let t1 = store.create_topic(&ws1.id, "T1", "", true).unwrap();
    let t2 = store.create_topic(&ws2.id, "T2", "", true).unwrap();

    let n_a = store
        .create_node(CreateNodeInput::new(&ws1.id, &t1.id, NodeKind::Proposal, "Node A"))
        .unwrap();
    let n_b = store
        .create_node(CreateNodeInput::new(&ws1.id, &t1.id, NodeKind::Proposal, "Node B"))
        .unwrap();
    store
        .create_edge(&t1.id, &n_b.id, &n_a.id, EdgeKind::BasedOn)
        .unwrap();
    // Directly exercise GraftError::CycleDetected -> CallToolResult mapping
    let cycle_err = store
        .create_edge(&t1.id, &n_a.id, &n_b.id, EdgeKind::BasedOn)
        .unwrap_err();
    assert!(matches!(cycle_err, GraftError::CycleDetected { .. }));
    let mapped_cycle = tool_error_from_graft_error(&cycle_err);
    assert!(mapped_cycle.is_error);
    assert_eq!(
        mapped_cycle.structured_content.unwrap()["error"]["code"],
        "cycle_detected"
    );

    // Reject a node so we can verify graft_complete blocks completing a rejected node
    store
        .reject_node(&n_b.id, "Superseded design", VerdictBy::Agent, false)
        .unwrap();

    let mut server = McpServer::with_default_workspace(store, "/tmp/graft-ws-1");

    // 1. NotFound on verdict
    let nf = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "graft_verdict",
                "arguments": { "node_id": "does-not-exist", "status": "accept" }
            }
        }))
        .unwrap();
    assert_eq!(nf["result"]["isError"], true);
    assert_eq!(nf["result"]["structuredContent"]["error"]["code"], "not_found");

    // 2. Failed graft_propose with bad parent_id leaves ZERO orphan nodes or premises
    let before_count = server.store().list_nodes(&t1.id).unwrap().len();
    let bad_parent = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "graft_propose",
                "arguments": {
                    "topic_id": t1.id,
                    "title": "Should not be left behind",
                    "parent_id": "nonexistent-parent",
                    "premises": ["Orphan premise should not be created"],
                    "subparts": ["Orphan subpart should not be created"]
                }
            }
        }))
        .unwrap();
    assert_eq!(bad_parent["result"]["isError"], true);
    assert_eq!(
        bad_parent["result"]["structuredContent"]["error"]["code"],
        "not_found"
    );
    assert_eq!(server.store().list_nodes(&t1.id).unwrap().len(), before_count);

    // 3. Cross-workspace topic mismatch creates ZERO spurious workspaces
    let ws_count_before = server.store().list_workspaces().unwrap().len();
    let cross_ws = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "graft_status",
                "arguments": {
                    "workspace_path": "/tmp/never-registered-path",
                    "topic_id": t2.id
                }
            }
        }))
        .unwrap();
    assert_eq!(cross_ws["result"]["isError"], true);
    assert_eq!(
        cross_ws["result"]["structuredContent"]["error"]["code"],
        "invalid_input"
    );
    assert_eq!(
        server.store().list_workspaces().unwrap().len(),
        ws_count_before
    );

    // 4. graft_complete on a Rejected node -> clean isError: true (`invalid_input`)
    let complete_rejected = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "graft_complete",
                "arguments": {
                    "node_id": n_b.id,
                    "note": "Should not complete a rejected node"
                }
            }
        }))
        .unwrap();
    assert_eq!(complete_rejected["result"]["isError"], true);
    assert_eq!(
        complete_rejected["result"]["structuredContent"]["error"]["code"],
        "invalid_input"
    );

    // 5. graft_hydrate with nonexistent focus_node_id -> clean isError: true (`not_found`)
    let bad_focus = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "graft_hydrate",
                "arguments": {
                    "topic_id": t1.id,
                    "focus_node_id": "missing-focus-node"
                }
            }
        }))
        .unwrap();
    assert_eq!(bad_focus["result"]["isError"], true);
    assert_eq!(
        bad_focus["result"]["structuredContent"]["error"]["code"],
        "not_found"
    );

    // 6. Proposing based on an already-rejected premise surfaces rejected_premise_warnings,
    //    and re-accepting an unlocked rejected premise restores stale dependents!
    let prop_on_rejected = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "graft_propose",
                "arguments": {
                    "topic_id": t1.id,
                    "title": "Followup depending on B",
                    "premises": [n_b.id]
                }
            }
        }))
        .unwrap();
    assert_eq!(prop_on_rejected["result"]["isError"], false);
    assert_eq!(
        prop_on_rejected["result"]["structuredContent"]["rejected_premise_warnings"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    // Reject n_a -> stale dependent -> re-accept n_a -> verify restored_node_ids
    let p_dep = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "graft_propose",
                "arguments": {
                    "topic_id": t1.id,
                    "title": "Depends on Node A",
                    "premises": [n_a.id]
                }
            }
        }))
        .unwrap();
    let dep_id = p_dep["result"]["structuredContent"]["node"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    let rej_a = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "graft_verdict",
                "arguments": {
                    "node_id": n_a.id,
                    "status": "reject",
                    "reason": "Temporarily invalidated"
                }
            }
        }))
        .unwrap();
    assert!(rej_a["result"]["structuredContent"]["outcome"]["staled_node_ids"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v.as_str() == Some(dep_id.as_str())));

    let reaccept_a = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "graft_verdict",
                "arguments": {
                    "node_id": n_a.id,
                    "status": "accept",
                    "reason": "Re-verified after fix"
                }
            }
        }))
        .unwrap();
    assert_eq!(reaccept_a["result"]["isError"], false);
    assert!(reaccept_a["result"]["structuredContent"]["outcome"]["restored_node_ids"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v.as_str() == Some(dep_id.as_str())));
}

#[test]
fn test_initialize_protocol_version_negotiation() {
    let store = GraftStore::open_in_memory().unwrap();
    let mut server = McpServer::new(store);

    let r_2024 = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2024-11-05" }
        }))
        .unwrap();
    assert_eq!(r_2024["result"]["protocolVersion"], "2024-11-05");

    let r_unknown = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "initialize",
            "params": { "protocolVersion": "2099-99-99" }
        }))
        .unwrap();
    assert_eq!(
        r_unknown["result"]["protocolVersion"],
        graft_mcp::protocol::DEFAULT_PROTOCOL_VERSION
    );

    let r_bad = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "initialize",
            "params": { "protocolVersion": 123 }
        }))
        .unwrap();
    assert_eq!(r_bad["error"]["code"], ERR_INVALID_PARAMS);
}

#[test]
fn test_workspace_path_rejects_files_nonexistent_dirs_and_nul_bytes() {
    let tmp = TempDir::new("ws-validation");
    let repo_dir = tmp.path().join("repo");
    std::fs::create_dir_all(&repo_dir).unwrap();
    let readme_file = repo_dir.join("README.md");
    std::fs::write(&readme_file, "# hello\n").unwrap();
    let missing_dir = tmp.path().join("does-not-exist");

    let store = GraftStore::open_in_memory().unwrap();
    let mut server = McpServer::with_default_workspace(store, &repo_dir);

    // 1. Existing file in unregistered repo must NOT create a corrupted workspace
    let file_res = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "graft_status",
                "arguments": { "workspace_path": readme_file.to_string_lossy() }
            }
        }))
        .unwrap();
    assert_eq!(file_res["result"]["isError"], true);
    assert_eq!(
        file_res["result"]["structuredContent"]["error"]["code"],
        "invalid_input"
    );
    assert_eq!(server.store().list_workspaces().unwrap().len(), 0);

    // 2. Nonexistent unregistered directory must NOT create a phantom workspace
    for tool in ["graft_status", "graft_hydrate", "graft_check_redlines"] {
        let args = if tool == "graft_check_redlines" {
            json!({ "workspace_path": missing_dir.to_string_lossy(), "text": "redis" })
        } else {
            json!({ "workspace_path": missing_dir.to_string_lossy() })
        };
        let resp = server
            .handle_value(json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": { "name": tool, "arguments": args }
            }))
            .unwrap();
        assert_eq!(resp["result"]["isError"], true, "{tool} should reject missing dir");
        assert_eq!(
            resp["result"]["structuredContent"]["error"]["code"],
            "invalid_input"
        );
    }
    assert_eq!(server.store().list_workspaces().unwrap().len(), 0);

    // 3. Path with embedded NUL byte must be rejected cleanly
    let nul_res = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "graft_status",
                "arguments": { "workspace_path": format!("{}\0bad", repo_dir.display()) }
            }
        }))
        .unwrap();
    assert_eq!(nul_res["result"]["isError"], true);
    assert_eq!(
        nul_res["result"]["structuredContent"]["error"]["code"],
        "invalid_input"
    );
    assert_eq!(server.store().list_workspaces().unwrap().len(), 0);

    // 4. Register repo cleanly via valid directory -> empty topic status succeeds!
    let ok_empty = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "graft_status",
                "arguments": { "workspace_path": repo_dir.to_string_lossy() }
            }
        }))
        .unwrap();
    assert_eq!(ok_empty["result"]["isError"], false);
    let sc = &ok_empty["result"]["structuredContent"];
    assert_eq!(sc["total_nodes"], 0);
    assert_eq!(sc["total_edges"], 0);
    assert_eq!(sc["revision"], 1);
    assert_eq!(sc["goals"].as_array().unwrap().len(), 0);
    assert_eq!(sc["active_redlines"].as_array().unwrap().len(), 0);
    assert_eq!(sc["stale_nodes"].as_array().unwrap().len(), 0);
    assert_eq!(sc["open_gaps"].as_array().unwrap().len(), 0);
    assert_eq!(sc["tree"].as_array().unwrap().len(), 0);
    let topic_id = sc["topic"]["id"].as_str().unwrap().to_string();

    // 5. File path inside an ALREADY registered workspace is still rejected (both with topic_id and in validate_node_scope)
    let file_with_topic = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "graft_status",
                "arguments": {
                    "workspace_path": readme_file.to_string_lossy(),
                    "topic_id": topic_id
                }
            }
        }))
        .unwrap();
    assert_eq!(file_with_topic["result"]["isError"], true);
    assert_eq!(
        file_with_topic["result"]["structuredContent"]["error"]["code"],
        "invalid_input"
    );

    let prop = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "graft_propose",
                "arguments": {
                    "workspace_path": repo_dir.to_string_lossy(),
                    "title": "Check file path rejection on verdict"
                }
            }
        }))
        .unwrap();
    let node_id = prop["result"]["structuredContent"]["node"]["id"]
        .as_str()
        .unwrap()
        .to_string();

    let verdict_file_ws = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "graft_verdict",
                "arguments": {
                    "workspace_path": readme_file.to_string_lossy(),
                    "node_id": node_id,
                    "status": "accept"
                }
            }
        }))
        .unwrap();
    assert_eq!(verdict_file_ws["result"]["isError"], true);
    assert_eq!(
        verdict_file_ws["result"]["structuredContent"]["error"]["code"],
        "invalid_input"
    );
}

#[test]
fn test_complete_blocks_stale_superseded_and_redline_nodes() {
    let tmp = TempDir::new("complete-guards");
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store
        .get_or_create_workspace(tmp.path(), Some("complete-ws"))
        .unwrap();
    let topic = store.create_topic(&ws.id, "Complete Topic", "", true).unwrap();

    let premise = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Premise,
            "Use external daemon",
        ))
        .unwrap();
    let dependent = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Proposal,
            "Build daemon connector",
        ))
        .unwrap();
    store
        .create_edge(&topic.id, &dependent.id, &premise.id, EdgeKind::BasedOn)
        .unwrap();
    // Human rejects premise -> dependent cascades to Stale, global RedLine is promoted
    let rej = store
        .reject_node(&premise.id, "Zero external daemons", VerdictBy::Human, true)
        .unwrap();
    let redline_id = rej.global_redline.unwrap().id;
    assert_eq!(
        store.get_node(&dependent.id).unwrap().status,
        NodeStatus::Stale
    );

    // Create a Superseded proposal
    let superseded = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Proposal,
            "Old v1 architecture",
        ))
        .unwrap();
    store
        .update_node(
            &superseded.id,
            UpdateNodeInput {
                status: Some(NodeStatus::Superseded),
                actor: Some(VerdictBy::Agent),
                ..Default::default()
            },
        )
        .unwrap();

    // Also create an unlocked topic RedLine so we test promote_global_redline on a RedLine
    let unlocked_rl = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::RedLine,
            "Do not use unsafe FFI",
        ))
        .unwrap();

    let mut server = McpServer::with_default_workspace(store, tmp.path());

    // 1. Completing Stale node fails with invalid_input
    let stale_res = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "graft_complete",
                "arguments": { "node_id": dependent.id, "note": "Trying to bypass stale" }
            }
        }))
        .unwrap();
    assert_eq!(stale_res["result"]["isError"], true);
    assert_eq!(
        stale_res["result"]["structuredContent"]["error"]["code"],
        "invalid_input"
    );
    assert_eq!(
        server.store().get_node(&dependent.id).unwrap().status,
        NodeStatus::Stale
    );

    // 2. Completing Superseded node fails with invalid_input
    let sup_res = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "graft_complete",
                "arguments": { "node_id": superseded.id }
            }
        }))
        .unwrap();
    assert_eq!(sup_res["result"]["isError"], true);
    assert_eq!(
        sup_res["result"]["structuredContent"]["error"]["code"],
        "invalid_input"
    );

    // 3. Completing unlocked RedLine fails with invalid_input (locked RedLine fails with human_locked)
    let rl_complete = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "graft_complete",
                "arguments": { "node_id": unlocked_rl.id }
            }
        }))
        .unwrap();
    assert_eq!(rl_complete["result"]["isError"], true);
    assert_eq!(
        rl_complete["result"]["structuredContent"]["error"]["code"],
        "invalid_input"
    );
    let locked_rl_complete = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "graft_complete",
                "arguments": { "node_id": redline_id }
            }
        }))
        .unwrap();
    assert_eq!(locked_rl_complete["result"]["isError"], true);
    assert_eq!(
        locked_rl_complete["result"]["structuredContent"]["error"]["code"],
        "human_locked"
    );

    // 4. Rejecting a RedLine with promote_global_redline: true -> isError: true (`invalid_input`)
    let promote_rl = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "graft_verdict",
                "arguments": {
                    "node_id": unlocked_rl.id,
                    "status": "reject",
                    "reason": "Revoking redline",
                    "promote_global_redline": true
                }
            }
        }))
        .unwrap();
    assert_eq!(promote_rl["result"]["isError"], true);
    assert_eq!(
        promote_rl["result"]["structuredContent"]["error"]["code"],
        "invalid_input"
    );

    // 5. Whitespace-only rejection reason -> JSON-RPC -32602 Invalid params
    let ws_reason = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "graft_verdict",
                "arguments": {
                    "node_id": unlocked_rl.id,
                    "status": "reject",
                    "reason": "   \t\n  "
                }
            }
        }))
        .unwrap();
    assert_eq!(ws_reason["error"]["code"], ERR_INVALID_PARAMS);
}

#[test]
fn test_propose_dangling_uuid_self_premise_and_subpart_premise_redlines() {
    let tmp = TempDir::new("propose-guards");
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store
        .get_or_create_workspace(tmp.path(), Some("propose-ws"))
        .unwrap();
    let topic = store.create_topic(&ws.id, "Propose Topic", "", true).unwrap();

    // Seed an active global redline about External Redis daemon
    let bad = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Proposal,
            "External Redis daemon",
        ))
        .unwrap();
    store
        .reject_node(&bad.id, "Zero external services allowed", VerdictBy::Human, true)
        .unwrap();

    let mut server = McpServer::with_default_workspace(store, tmp.path());
    let before_count = server.store().list_nodes(&topic.id).unwrap().len();

    // 1. Dangling UUID in `premises` fails atomically with `not_found` (0 nodes created)
    let dangling = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "graft_propose",
                "arguments": {
                    "topic_id": topic.id,
                    "title": "Design with bad UUID premise",
                    "premises": ["550e8400-e29b-41d4-a716-446655440000"]
                }
            }
        }))
        .unwrap();
    assert_eq!(dangling["result"]["isError"], true);
    assert_eq!(
        dangling["result"]["structuredContent"]["error"]["code"],
        "not_found"
    );
    assert_eq!(
        server.store().list_nodes(&topic.id).unwrap().len(),
        before_count
    );

    // 2. Self-duplicate premise (`kind: "premise"`, `title: "X"`, `premises: ["X"]`) fails atomically
    let self_prem = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "graft_propose",
                "arguments": {
                    "topic_id": topic.id,
                    "kind": "premise",
                    "title": "Local SQLite is single-file",
                    "premises": ["  local   sqlite is single-file "]
                }
            }
        }))
        .unwrap();
    assert_eq!(self_prem["result"]["isError"], true);
    assert_eq!(
        self_prem["result"]["structuredContent"]["error"]["code"],
        "invalid_input"
    );
    assert_eq!(
        server.store().list_nodes(&topic.id).unwrap().len(),
        before_count
    );

    // 3. Redline collision ONLY inside `subparts` is caught immediately
    let sub_collide = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "graft_propose",
                "arguments": {
                    "topic_id": topic.id,
                    "title": "Speed up lookup table",
                    "subparts": ["Deploy external Redis daemon for lookups"]
                }
            }
        }))
        .unwrap();
    assert_eq!(sub_collide["result"]["isError"], false);
    assert!(
        !sub_collide["result"]["structuredContent"]["redline_warnings"]
            .as_array()
            .unwrap()
            .is_empty(),
        "expected redline collision warning from subpart text"
    );

    // 4. Redline collision ONLY inside `premises` is caught immediately
    let prem_collide = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "graft_propose",
                "arguments": {
                    "topic_id": topic.id,
                    "title": "Alternative lookup optimization",
                    "premises": ["Background external Redis daemon runs on localhost"]
                }
            }
        }))
        .unwrap();
    assert_eq!(prem_collide["result"]["isError"], false);
    assert!(
        !prem_collide["result"]["structuredContent"]["redline_warnings"]
            .as_array()
            .unwrap()
            .is_empty(),
        "expected redline collision warning from premise text"
    );
}

#[test]
fn test_id_null_vs_omitted_id_cli_flags_bounded_reader_eintr_crlf_and_cycle_tree() {
    // 1. Explicit `id: null` gets a response with `id: null`; omitted `id` is a notification (None)
    let store = GraftStore::open_in_memory().unwrap();
    let mut server = McpServer::new(store);

    let with_null_id = server
        .handle_value(json!({
            "jsonrpc": "2.0",
            "id": null,
            "method": "ping"
        }))
        .expect("explicit id: null must receive a response");
    assert_eq!(with_null_id["id"], Value::Null);
    assert_eq!(with_null_id["result"], json!({}));

    let omitted_id = server.handle_value(json!({
        "jsonrpc": "2.0",
        "method": "ping"
    }));
    assert!(omitted_id.is_none(), "notification without id must not receive a response");

    // 2. CLI arg flag protection & strip_prefix behavior
    assert!(parse_cli_args(["--db", "--help"]).is_err());
    assert!(parse_cli_args(["--db", "-V"]).is_err());
    assert!(parse_cli_args(["--db", "/tmp/bad\0path.db"]).is_err());
    assert!(parse_cli_args(["--db=/tmp/bad\0path.db"]).is_err());
    assert_eq!(
        parse_cli_args(["--db=--db=foo.db"]).unwrap().db_path,
        Some(PathBuf::from("--db=foo.db"))
    );
    assert_eq!(
        parse_cli_args(["--db=-leading-dash.db"]).unwrap().db_path,
        Some(PathBuf::from("-leading-dash.db"))
    );

    // 3. read_bounded_line: exact max_bytes with CRLF (contiguous and split across chunks) + EINTR retry
    struct ScriptedBufRead {
        steps: std::collections::VecDeque<std::io::Result<Vec<u8>>>,
        current: Vec<u8>,
        pos: usize,
    }

    impl ScriptedBufRead {
        fn new(steps: Vec<std::io::Result<Vec<u8>>>) -> Self {
            Self {
                steps: steps.into(),
                current: Vec::new(),
                pos: 0,
            }
        }
    }

    impl Read for ScriptedBufRead {
        fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
            unimplemented!()
        }
    }

    impl BufRead for ScriptedBufRead {
        fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
            while self.pos >= self.current.len() {
                match self.steps.pop_front() {
                    Some(Ok(chunk)) => {
                        self.current = chunk;
                        self.pos = 0;
                    }
                    Some(Err(err)) => return Err(err),
                    None => return Ok(&[]),
                }
            }
            Ok(&self.current[self.pos..])
        }

        fn consume(&mut self, amt: usize) {
            self.pos = (self.pos + amt).min(self.current.len());
        }
    }

    // Contiguous CRLF of exact length 8 + split CRLF (`12345678\r` then `\n`) + EINTR + oversized `\r\r\n` + aligned next line
    let mut scripted = ScriptedBufRead::new(vec![
        Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "EINTR 1")),
        Ok(b"12345678\r\n".to_vec()),
        Ok(b"abcd".to_vec()),
        Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "EINTR 2")),
        Ok(b"efgh\r".to_vec()),
        Ok(b"\n".to_vec()),
        Ok(b"12345678\r".to_vec()),
        Ok(b"x\n".to_vec()),
        Ok(b"12345678\r\r\n".to_vec()),
        Ok(b"aligned\r\n".to_vec()),
    ]);

    match read_bounded_line(&mut scripted, 8).unwrap() {
        ReadLineResult::Line(b) => assert_eq!(b, b"12345678"),
        _ => panic!("expected exact-length CRLF line"),
    }
    match read_bounded_line(&mut scripted, 8).unwrap() {
        ReadLineResult::Line(b) => assert_eq!(b, b"abcdefgh"),
        _ => panic!("expected chunk-split exact-length CRLF line"),
    }
    assert!(matches!(
        read_bounded_line(&mut scripted, 8).unwrap(),
        ReadLineResult::TooLong
    ));
    assert!(matches!(
        read_bounded_line(&mut scripted, 8).unwrap(),
        ReadLineResult::TooLong
    ));
    match read_bounded_line(&mut scripted, 8).unwrap() {
        ReadLineResult::Line(b) => assert_eq!(b, b"aligned"),
        _ => panic!("expected aligned line after TooLong"),
    }
    assert!(matches!(
        read_bounded_line(&mut scripted, 8).unwrap(),
        ReadLineResult::Eof
    ));

    // 4. build_concise_tree renders disconnected PartOf cycle nodes even when another root exists
    let make_node = |id: &str, title: &str| Node {
        id: id.to_string(),
        workspace_id: "ws".to_string(),
        topic_id: "t".to_string(),
        kind: NodeKind::Proposal,
        title: title.to_string(),
        detail: String::new(),
        status: NodeStatus::Proposed,
        verdict_reason: None,
        verdict_by: None,
        is_global_redline: false,
        human_locked: false,
        source_tool: None,
        source_session_id: None,
        file_anchors: Vec::new(),
        confidence: None,
        created_at: "2026-01-01T00:00:00Z".to_string(),
        updated_at: "2026-01-01T00:00:00Z".to_string(),
    };
    let nodes = vec![
        make_node("root", "Root Proposal"),
        make_node("cyc-a", "Cycle A"),
        make_node("cyc-b", "Cycle B"),
    ];
    let edges = vec![
        Edge {
            id: "e1".to_string(),
            topic_id: "t".to_string(),
            from_id: "cyc-a".to_string(),
            to_id: "cyc-b".to_string(),
            kind: EdgeKind::PartOf,
            created_at: "2026-01-01T00:00:00Z".to_string(),
        },
        Edge {
            id: "e2".to_string(),
            topic_id: "t".to_string(),
            from_id: "cyc-b".to_string(),
            to_id: "cyc-a".to_string(),
            kind: EdgeKind::PartOf,
            created_at: "2026-01-01T00:00:00Z".to_string(),
        },
    ];
    let tree = build_concise_tree(&nodes, &edges);
    assert!(tree.iter().any(|l| l.contains("Root Proposal")), "tree: {tree:#?}");
    assert!(tree.iter().any(|l| l.contains("Cycle A")), "tree: {tree:#?}");
    assert!(tree.iter().any(|l| l.contains("Cycle B")), "tree: {tree:#?}");
}

#[test]
fn test_failed_hydrate_and_propose_never_create_spurious_workspace_or_default_topic() {
    let tmp = TempDir::new("no-spurious-writes");
    let fresh_dir = tmp.path().join("fresh-unregistered");
    let other_dir = tmp.path().join("other-registered");
    let archived_ws_dir = tmp.path().join("archived-only-ws");
    std::fs::create_dir_all(&fresh_dir).unwrap();
    std::fs::create_dir_all(&other_dir).unwrap();
    std::fs::create_dir_all(&archived_ws_dir).unwrap();

    // Case A: Empty DB (0 workspaces) + existing unregistered dir `fresh_dir`
    {
        let store = GraftStore::open_in_memory().unwrap();
        let mut server = McpServer::with_default_workspace(store, &fresh_dir);

        // 1. Failed graft_hydrate with missing focus_node_id -> 0 workspaces created
        let r1 = server
            .handle_value(json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "graft_hydrate",
                    "arguments": {
                        "workspace_path": fresh_dir.to_string_lossy(),
                        "focus_node_id": "missing-focus-id"
                    }
                }
            }))
            .unwrap();
        assert_eq!(r1["result"]["isError"], true);
        assert_eq!(r1["result"]["structuredContent"]["error"]["code"], "not_found");
        assert_eq!(server.store().list_workspaces().unwrap().len(), 0);

        // 2. Failed graft_propose with missing parent_id -> 0 workspaces created
        let r2 = server
            .handle_value(json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "graft_propose",
                    "arguments": {
                        "workspace_path": fresh_dir.to_string_lossy(),
                        "title": "Should not create workspace",
                        "parent_id": "missing-parent-id"
                    }
                }
            }))
            .unwrap();
        assert_eq!(r2["result"]["isError"], true);
        assert_eq!(r2["result"]["structuredContent"]["error"]["code"], "not_found");
        assert_eq!(server.store().list_workspaces().unwrap().len(), 0);

        // 3. Failed graft_propose with dangling UUID premise -> 0 workspaces created
        let r3 = server
            .handle_value(json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "graft_propose",
                    "arguments": {
                        "workspace_path": fresh_dir.to_string_lossy(),
                        "title": "Dangling UUID premise",
                        "premises": ["550e8400-e29b-41d4-a716-446655440000"]
                    }
                }
            }))
            .unwrap();
        assert_eq!(r3["result"]["isError"], true);
        assert_eq!(r3["result"]["structuredContent"]["error"]["code"], "not_found");
        assert_eq!(server.store().list_workspaces().unwrap().len(), 0);

        // 4. Failed graft_propose with self-duplicate premise -> 0 workspaces created
        let r4 = server
            .handle_value(json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "graft_propose",
                    "arguments": {
                        "workspace_path": fresh_dir.to_string_lossy(),
                        "kind": "premise",
                        "title": "Self premise",
                        "premises": ["Self premise"]
                    }
                }
            }))
            .unwrap();
        assert_eq!(r4["result"]["isError"], true);
        assert_eq!(r4["result"]["structuredContent"]["error"]["code"], "invalid_input");
        assert_eq!(server.store().list_workspaces().unwrap().len(), 0);
    }

    // Case B: Existing node in `other_dir` referenced from unregistered `fresh_dir`
    //         AND registered `archived_ws_dir` whose only topic is Archived (0 active topics)
    {
        let store = GraftStore::open_in_memory().unwrap();
        let other_ws = store.get_or_create_workspace(&other_dir, Some("other")).unwrap();
        let other_topic = store.create_topic(&other_ws.id, "Other Topic", "", true).unwrap();
        let foreign_node = store
            .create_node(CreateNodeInput::new(
                &other_ws.id,
                &other_topic.id,
                NodeKind::Premise,
                "Foreign premise",
            ))
            .unwrap();

        let arch_ws = store
            .get_or_create_workspace(&archived_ws_dir, Some("archived-ws"))
            .unwrap();
        let arch_topic = store.create_topic(&arch_ws.id, "Old Topic", "", true).unwrap();
        let arch_node = store
            .create_node(CreateNodeInput::new(
                &arch_ws.id,
                &arch_topic.id,
                NodeKind::Proposal,
                "Archived proposal",
            ))
            .unwrap();
        store.archive_topic(&arch_topic.id).unwrap();
        assert_eq!(store.list_topics(&arch_ws.id, true).unwrap().len(), 1);
        assert_eq!(store.list_topics(&arch_ws.id, false).unwrap().len(), 0);

        let mut server = McpServer::with_default_workspace(store, &fresh_dir);

        // Cross-workspace focus_node_id / parent_id / premise ID on unregistered `fresh_dir` -> still only 2 workspaces!
        let cross_hydrate = server
            .handle_value(json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "graft_hydrate",
                    "arguments": {
                        "workspace_path": fresh_dir.to_string_lossy(),
                        "focus_node_id": foreign_node.id
                    }
                }
            }))
            .unwrap();
        assert_eq!(cross_hydrate["result"]["isError"], true);
        assert_eq!(
            cross_hydrate["result"]["structuredContent"]["error"]["code"],
            "invalid_input"
        );
        assert_eq!(server.store().list_workspaces().unwrap().len(), 2);

        let cross_premise = server
            .handle_value(json!({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "graft_propose",
                    "arguments": {
                        "workspace_path": fresh_dir.to_string_lossy(),
                        "title": "Cross-workspace premise ref",
                        "premises": [foreign_node.id]
                    }
                }
            }))
            .unwrap();
        assert_eq!(cross_premise["result"]["isError"], true);
        assert_eq!(
            cross_premise["result"]["structuredContent"]["error"]["code"],
            "invalid_input"
        );
        assert_eq!(server.store().list_workspaces().unwrap().len(), 2);

        // Registered `archived_ws_dir` (0 active topics): failed hydrate & propose must NOT create a spurious Default Topic!
        let arch_hydrate = server
            .handle_value(json!({
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "graft_hydrate",
                    "arguments": {
                        "workspace_path": archived_ws_dir.to_string_lossy(),
                        "focus_node_id": arch_node.id
                    }
                }
            }))
            .unwrap();
        assert_eq!(arch_hydrate["result"]["isError"], true);
        assert_eq!(
            arch_hydrate["result"]["structuredContent"]["error"]["code"],
            "invalid_input"
        );
        assert_eq!(server.store().list_topics(&arch_ws.id, true).unwrap().len(), 1);

        let arch_propose_bad_parent = server
            .handle_value(json!({
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {
                    "name": "graft_propose",
                    "arguments": {
                        "workspace_path": archived_ws_dir.to_string_lossy(),
                        "title": "Bad parent in archived-only ws",
                        "parent_id": arch_node.id
                    }
                }
            }))
            .unwrap();
        assert_eq!(arch_propose_bad_parent["result"]["isError"], true);
        assert_eq!(
            arch_propose_bad_parent["result"]["structuredContent"]["error"]["code"],
            "invalid_input"
        );
        assert_eq!(server.store().list_topics(&arch_ws.id, true).unwrap().len(), 1);

        let arch_propose_self = server
            .handle_value(json!({
                "jsonrpc": "2.0",
                "id": 14,
                "method": "tools/call",
                "params": {
                    "name": "graft_propose",
                    "arguments": {
                        "workspace_path": archived_ws_dir.to_string_lossy(),
                        "kind": "premise",
                        "title": "Dup",
                        "premises": ["dup"]
                    }
                }
            }))
            .unwrap();
        assert_eq!(arch_propose_self["result"]["isError"], true);
        assert_eq!(
            arch_propose_self["result"]["structuredContent"]["error"]["code"],
            "invalid_input"
        );
        assert_eq!(server.store().list_topics(&arch_ws.id, true).unwrap().len(), 1);
    }
}

#[test]
fn test_cross_topic_global_redlines_and_env_db_path() {
    let tmp = TempDir::new("env-db");
    let db_path = tmp.path().join("env_graft.db");
    let ws_dir = tmp.path().join("project");
    std::fs::create_dir_all(&ws_dir).unwrap();

    // Seed workspace with two topics; promote a global redline in Topic A
    let (topic_b_id, db_str, ws_str) = {
        let store = GraftStore::open(&db_path).unwrap();
        let ws = store.get_or_create_workspace(&ws_dir, Some("proj")).unwrap();
        let topic_a = store.create_topic(&ws.id, "Topic A", "", true).unwrap();
        let topic_b = store.create_topic(&ws.id, "Topic B", "", true).unwrap();

        let bad_node = store
            .create_node(CreateNodeInput::new(
                &ws.id,
                &topic_a.id,
                NodeKind::Proposal,
                "Store API keys in plaintext JSON",
            ))
            .unwrap();
        store
            .reject_node(
                &bad_node.id,
                "Never persist plaintext API keys on disk",
                VerdictBy::Human,
                true,
            )
            .unwrap();

        (
            topic_b.id,
            db_path.to_string_lossy().to_string(),
            ws_dir.to_string_lossy().to_string(),
        )
    };

    // Launch binary WITHOUT `--db`, relying solely on `GRAFT_DB_PATH`
    let mut proc = McpChild::spawn(&[], &[(DB_PATH_ENV_VAR, &db_str)], Some(&ws_dir));

    let rl = proc.call_tool(
        1,
        "graft_check_redlines",
        json!({
            "workspace_path": ws_str,
            "topic_id": topic_b_id,
            "text": "Save plaintext API keys into config JSON"
        }),
    );
    assert_eq!(rl["result"]["isError"], false);
    assert_eq!(rl["result"]["structuredContent"]["has_collisions"], true);
    assert_eq!(rl["result"]["structuredContent"]["matches"][0]["is_global"], true);

    let status = proc.call_tool(
        2,
        "graft_status",
        json!({
            "topic_id": topic_b_id
        }),
    );
    assert_eq!(status["result"]["isError"], false);
    let active_rls = status["result"]["structuredContent"]["active_redlines"]
        .as_array()
        .unwrap();
    assert_eq!(active_rls.len(), 1);
    assert_eq!(active_rls[0]["is_global"], true);

    let (exit, _stderr) = proc.shutdown_and_verify();
    assert!(exit.success());
}

#[test]
fn test_cli_arg_parsing_bounded_reader_and_cli_flags() {
    // parse_cli_args unit tests
    assert_eq!(parse_cli_args(["--db", "/tmp/a.db"]).unwrap().db_path, Some(PathBuf::from("/tmp/a.db")));
    assert_eq!(parse_cli_args(["--db=/tmp/b.db"]).unwrap().db_path, Some(PathBuf::from("/tmp/b.db")));
    assert!(parse_cli_args(["--help"]).unwrap().show_help);
    assert!(parse_cli_args(["--version"]).unwrap().show_version);
    assert!(parse_cli_args(["--db"]).is_err());
    assert!(parse_cli_args(["--db="]).is_err());
    assert!(parse_cli_args(["--db", "   "]).is_err());
    assert!(parse_cli_args(["--unknown-flag"]).is_err());

    // open_store_from_config precedence (`:memory:` works)
    let mem_store = open_store_from_config(Some(Path::new(":memory:")), None).unwrap();
    assert!(mem_store.list_workspaces().unwrap().is_empty());

    // read_bounded_line enforces limit and stays aligned on next line
    let mut reader = Cursor::new(b"0123456789abcdef\nok\r\n");
    assert!(matches!(
        read_bounded_line(&mut reader, 8).unwrap(),
        ReadLineResult::TooLong
    ));
    match read_bounded_line(&mut reader, 8).unwrap() {
        ReadLineResult::Line(bytes) => assert_eq!(bytes, b"ok"),
        _ => panic!("expected aligned second line"),
    }
    assert!(matches!(
        read_bounded_line(&mut reader, 8).unwrap(),
        ReadLineResult::Eof
    ));

    // Binary --help and --version exit 0 and write NOTHING to stdout (pure stderr)
    let bin = env!("CARGO_BIN_EXE_graft-mcp");
    for flag in ["--help", "--version"] {
        let out = Command::new(bin).arg(flag).output().expect("run binary");
        assert!(out.status.success());
        assert!(out.stdout.is_empty(), "{flag} must not write to stdout");
        assert!(!out.stderr.is_empty());
    }
    let bad = Command::new(bin)
        .arg("--bogus")
        .output()
        .expect("run binary with invalid arg");
    assert!(!bad.status.success());
    assert!(bad.stdout.is_empty(), "invalid arg must not write to stdout");
}
