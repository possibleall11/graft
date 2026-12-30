use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

use graft_core::config_bridge::{
    default_claude_mcp_config_path, detect_codex_upstream, preview_antigravity_mcp_at,
    preview_claude_mcp_at, preview_codex_graft_profile_at, preview_codex_mcp_at,
    register_antigravity_mcp_at, register_claude_mcp_at, register_codex_graft_profile_at,
    register_codex_mcp_at, resolve_antigravity_mcp_config_path_in, restore_backup,
    unregister_antigravity_mcp_at, unregister_claude_mcp_at, unregister_codex_graft_profile_at,
    unregister_codex_mcp_at, CodexProfileOptions,
};
use graft_core::{
    compute_translation_source_hash, estimate_tokens, normalize_lang_code,
    parse_brief_routing_ref, AutoNodeInput, AutoUpsertResult, BriefRoutingRef,
    ClearAutoNodesOutcome, CreateNodeInput, EdgeKind, GraftError, GraftStore, NodeKind,
    NodeStatus, ToolKind, TopicGraph, TopicStatus, UpdateNodeInput, UpsertNodeTranslationInput,
    UpsertSessionInput, VerdictBy,
};
use uuid::Uuid;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let path = std::env::temp_dir().join(format!("graft-core-test-{prefix}-{}", Uuid::new_v4()));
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

#[test]
fn test_on_disk_store_wal_persistence_and_pragmas() {
    let dir = TempDir::new("wal");
    let db_path = dir.path().join("nested").join("graft.db");
    let project_dir = dir.path().join("repo");
    fs::create_dir_all(&project_dir).unwrap();

    {
        let store = GraftStore::open(&db_path).expect("open on-disk store");
        let ws = store
            .get_or_create_workspace(&project_dir, Some("demo-repo"))
            .unwrap();
        let topic = store
            .create_topic(&ws.id, "Storage Architecture", "Verify WAL persistence", true)
            .unwrap();
        let mut goal = CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Goal, "Zero repo pollution");
        goal.status = NodeStatus::Accepted;
        goal.verdict_by = Some(VerdictBy::Human);
        store.create_node(goal).unwrap();
        store.set_setting("proxy_fold_trigger", "45000").unwrap();
    }

    // Reopen and verify WAL journal mode, foreign_keys, FTS5 integrity, and persisted state.
    let conn = rusqlite::Connection::open(&db_path).unwrap();
    let journal_mode: String = conn
        .query_row("PRAGMA journal_mode;", [], |r| r.get(0))
        .unwrap();
    assert_eq!(journal_mode.to_ascii_lowercase(), "wal");
    conn.execute("INSERT INTO nodes_fts(nodes_fts) VALUES('integrity-check')", [])
        .expect("FTS5 index passes integrity-check");
    drop(conn);

    // Compile-time check that GraftStore is Send (for Mutex<GraftStore> in Tauri/proxy/watcher).
    fn assert_send<T: Send>() {}
    assert_send::<GraftStore>();

    let store = GraftStore::open(&db_path).expect("reopen on-disk store");
    let ws = store
        .find_workspace_by_path(&project_dir)
        .unwrap()
        .expect("workspace persisted");
    assert_eq!(ws.name, "demo-repo");
    let topic = store.get_active_topic(&ws.id).unwrap().expect("active topic");
    assert_eq!(topic.title, "Storage Architecture");
    assert_eq!(store.list_nodes(&topic.id).unwrap().len(), 1);
    assert_eq!(
        store.get_setting("proxy_fold_trigger").unwrap().as_deref(),
        Some("45000")
    );
}

#[test]
fn test_workspace_canonicalization_and_ancestor_lookup() {
    let dir = TempDir::new("canon");
    let repo = dir.path().join("my-project");
    let nested = repo.join("crates").join("engine");
    fs::create_dir_all(&nested).unwrap();

    let store = GraftStore::open_in_memory().unwrap();
    let ws1 = store.get_or_create_workspace(&repo, None).unwrap();
    let dotdot_path = repo.join("crates").join("..");
    let ws2 = store.get_or_create_workspace(&dotdot_path, None).unwrap();
    assert_eq!(ws1.id, ws2.id);
    assert_eq!(ws1.root_path, ws2.root_path);
    assert_eq!(ws1.name, "my-project");

    // Ancestor resolution from a deeply nested path inside the repo.
    let found = store
        .find_workspace_for_path(nested.join("src").join("lib.rs"))
        .unwrap()
        .expect("resolve ancestor workspace");
    assert_eq!(found.id, ws1.id);
}

#[test]
fn test_topics_switching_archiving_and_monotonic_revision() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store
        .get_or_create_workspace("/tmp/graft-topic-test", Some("graft-test"))
        .unwrap();

    let t1 = store.create_topic(&ws.id, "Topic One", "Initial", true).unwrap();
    assert_eq!(t1.revision, 1);
    assert_eq!(store.get_active_topic(&ws.id).unwrap().unwrap().id, t1.id);

    let t2 = store.create_topic(&ws.id, "Topic Two", "Second", false).unwrap();
    assert_eq!(store.get_active_topic(&ws.id).unwrap().unwrap().id, t1.id);

    store.set_active_topic(&ws.id, &t2.id).unwrap();
    assert_eq!(store.get_active_topic(&ws.id).unwrap().unwrap().id, t2.id);

    let t2_updated = store
        .update_topic(&t2.id, Some("Topic Two Renamed"), Some("Updated summary"))
        .unwrap();
    assert!(t2_updated.revision > t2.revision);

    // Archiving active Topic Two should automatically switch active topic back to Topic One.
    let archived = store.archive_topic(&t2.id).unwrap();
    assert_eq!(archived.status, TopicStatus::Archived);
    assert!(archived.revision > t2_updated.revision);
    assert_eq!(store.get_active_topic(&ws.id).unwrap().unwrap().id, t1.id);

    let active_only = store.list_topics(&ws.id, false).unwrap();
    assert_eq!(active_only.len(), 1);
    assert_eq!(store.list_topics(&ws.id, true).unwrap().len(), 2);
}

#[test]
fn test_edge_dag_cycle_detection_and_idempotency() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace("/tmp/graft-dag", None).unwrap();
    let topic = store.create_topic(&ws.id, "DAG", "", true).unwrap();

    let a = store
        .create_node(CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Premise, "A"))
        .unwrap();
    let b = store
        .create_node(CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Proposal, "B"))
        .unwrap();
    let c = store
        .create_node(CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Proposal, "C"))
        .unwrap();

    // Self-loop rejected.
    assert!(matches!(
        store.create_edge(&topic.id, &a.id, &a.id, EdgeKind::BasedOn),
        Err(GraftError::CycleDetected { .. })
    ));

    // Valid chain: C --BasedOn--> B --PartOf--> A.
    let e1 = store
        .create_edge(&topic.id, &b.id, &a.id, EdgeKind::PartOf)
        .unwrap();
    // Idempotent duplicate returns same edge ID.
    let e1_dup = store
        .create_edge(&topic.id, &b.id, &a.id, EdgeKind::PartOf)
        .unwrap();
    assert_eq!(e1.id, e1_dup.id);

    store
        .create_edge(&topic.id, &c.id, &b.id, EdgeKind::BasedOn)
        .unwrap();

    // Closing the cycle A --BasedOn--> C must fail.
    assert!(matches!(
        store.create_edge(&topic.id, &a.id, &c.id, EdgeKind::BasedOn),
        Err(GraftError::CycleDetected { .. })
    ));
    // Mixed direct cycle A --BasedOn--> B must also fail.
    assert!(matches!(
        store.create_edge(&topic.id, &a.id, &b.id, EdgeKind::BasedOn),
        Err(GraftError::CycleDetected { .. })
    ));

    // Non-DAG edges (`Refutes`, `Blocks`, `Supersedes`) are permitted freely.
    store
        .create_edge(&topic.id, &a.id, &c.id, EdgeKind::Refutes)
        .unwrap();
}

#[test]
fn test_sessions_upsert_cursor_updates_and_kv_settings() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace("/tmp/graft-sess", None).unwrap();
    let topic = store.create_topic(&ws.id, "Sessions", "", true).unwrap();

    let log_path = "/tmp/fake-codex/rollout-001.jsonl";
    let s1 = store
        .upsert_session(UpsertSessionInput {
            workspace_id: Some(ws.id.clone()),
            topic_id: Some(topic.id.clone()),
            tool: ToolKind::Codex,
            external_session_id: Some("codex-001".to_string()),
            log_path: log_path.to_string(),
            cwd: Some(ws.root_path.clone()),
            input_tokens: 12_000,
            output_tokens: 800,
            cached_tokens: 9_000,
            total_tokens: 12_800,
            byte_offset: 4096,
            line_cursor: 24,
            epoch: 0,
            is_active: true,
            last_event_at: None,
        })
        .unwrap();

    // Upserting same log_path updates in place (preserving session row id).
    let s2 = store
        .upsert_session(UpsertSessionInput {
            workspace_id: Some(ws.id.clone()),
            topic_id: Some(topic.id.clone()),
            tool: ToolKind::Codex,
            external_session_id: None,
            log_path: log_path.to_string(),
            cwd: None,
            input_tokens: 46_500,
            output_tokens: 2_100,
            cached_tokens: 30_000,
            total_tokens: 48_600,
            byte_offset: 16_384,
            line_cursor: 88,
            epoch: 1,
            is_active: true,
            last_event_at: None,
        })
        .unwrap();
    assert_eq!(s1.id, s2.id);
    assert_eq!(s2.external_session_id.as_deref(), Some("codex-001"));
    assert_eq!(s2.input_tokens, 46_500);
    assert_eq!(s2.epoch, 1);

    let updated = store
        .update_session_usage(log_path, 15_200, 900, 11_000, 16_100, 20_000, 102)
        .unwrap();
    assert_eq!(updated.input_tokens, 15_200);
    assert_eq!(updated.byte_offset, 20_000);
    assert_eq!(updated.line_cursor, 102);

    store.set_session_epoch(log_path, 2).unwrap();
    store.set_session_active(log_path, false).unwrap();

    assert!(store.list_sessions(Some(&ws.id), true, 10).unwrap().is_empty());
    let recent = store.list_sessions(Some(&ws.id), false, 10).unwrap();
    assert_eq!(recent.len(), 1);
    assert_eq!(recent[0].epoch, 2);

    // kv_settings typed JSON roundtrip
    #[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
    struct ProxyCfg {
        trigger: u64,
        target: u64,
    }
    let cfg = ProxyCfg {
        trigger: 45_000,
        target: 15_000,
    };
    store.set_setting_json("sawtooth_cfg", &cfg).unwrap();
    assert_eq!(store.get_setting_json::<ProxyCfg>("sawtooth_cfg").unwrap(), Some(cfg));
    assert!(store.delete_setting("sawtooth_cfg").unwrap());
    assert!(store.get_setting("sawtooth_cfg").unwrap().is_none());
}

#[test]
fn test_partial_rejection_cascade_stale_and_sibling_preservation() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace("/tmp/graft-reject", None).unwrap();
    let topic = store.create_topic(&ws.id, "Partial Reject", "", true).unwrap();

    // Parent proposal P with two PartOf sub-proposals: S1 (to reject) and S2 (sibling).
    let mut parent_in = CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Proposal, "Proxy Architecture");
    parent_in.status = NodeStatus::Accepted;
    let parent = store.create_node(parent_in).unwrap();

    let mut s1_in = CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Premise, "Rewrite user custom provider");
    s1_in.status = NodeStatus::Accepted;
    let s1 = store.create_node(s1_in).unwrap();

    let mut s2_in = CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Proposal, "Keep SSE passthrough zero-copy");
    s2_in.status = NodeStatus::Accepted;
    let s2 = store.create_node(s2_in).unwrap();

    store.create_edge(&topic.id, &s1.id, &parent.id, EdgeKind::PartOf).unwrap();
    store.create_edge(&topic.id, &s2.id, &parent.id, EdgeKind::PartOf).unwrap();

    // Transitive BasedOn chain from S1: D1 (Accepted) -> S1, D2 (Proposed) -> D1.
    let mut d1_in = CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Proposal, "Patch ~/.codex/config.toml root provider");
    d1_in.status = NodeStatus::Accepted;
    let d1 = store.create_node(d1_in).unwrap();

    let d2 = store
        .create_node(CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Proposal, "Auto-restart codex with overwritten root"))
        .unwrap();

    // Downstream Completed and already-Rejected nodes must stay intact!
    let mut d_done_in = CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Proposal, "Already shipped telemetry");
    d_done_in.status = NodeStatus::Completed;
    let d_done = store.create_node(d_done_in).unwrap();

    let mut d_rej_in = CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Proposal, "Previously discarded hack");
    d_rej_in.status = NodeStatus::Rejected;
    let d_rej = store.create_node(d_rej_in).unwrap();

    // Branch depending on sibling S2 must stay untouched!
    let mut d_sib_in = CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Proposal, "Stream SSE chunks verbatim");
    d_sib_in.status = NodeStatus::Accepted;
    let d_sib = store.create_node(d_sib_in).unwrap();

    store.create_edge(&topic.id, &d1.id, &s1.id, EdgeKind::BasedOn).unwrap();
    store.create_edge(&topic.id, &d2.id, &d1.id, EdgeKind::BasedOn).unwrap();
    store.create_edge(&topic.id, &d_done.id, &d1.id, EdgeKind::BasedOn).unwrap();
    store.create_edge(&topic.id, &d_rej.id, &d1.id, EdgeKind::BasedOn).unwrap();
    store.create_edge(&topic.id, &d_sib.id, &s2.id, EdgeKind::BasedOn).unwrap();

    let rev_before = store.get_topic(&topic.id).unwrap().revision;
    let outcome = store
        .reject_node(
            &s1.id,
            "Never mutate user's existing custom provider",
            VerdictBy::Human,
            false,
        )
        .unwrap();

    assert_eq!(outcome.rejected_node.status, NodeStatus::Rejected);
    assert_eq!(
        outcome.rejected_node.verdict_reason.as_deref(),
        Some("Never mutate user's existing custom provider")
    );
    assert_eq!(outcome.rejected_node.verdict_by, Some(VerdictBy::Human));
    assert!(outcome.rejected_node.human_locked);
    assert!(outcome.global_redline.is_none());
    assert_eq!(outcome.topic_revision, rev_before + 1);

    // Transitive BasedOn dependents D1 and D2 cascaded to Stale.
    assert_eq!(outcome.staled_node_ids.len(), 2);
    assert!(outcome.staled_node_ids.contains(&d1.id));
    assert!(outcome.staled_node_ids.contains(&d2.id));
    assert_eq!(store.get_node(&d1.id).unwrap().status, NodeStatus::Stale);
    assert_eq!(store.get_node(&d2.id).unwrap().status, NodeStatus::Stale);

    // Sibling S2, sibling dependent D_sib, and PartOf parent remain untouched!
    assert_eq!(outcome.untouched_sibling_ids, vec![s2.id.clone()]);
    assert_eq!(store.get_node(&parent.id).unwrap().status, NodeStatus::Accepted);
    assert_eq!(store.get_node(&s2.id).unwrap().status, NodeStatus::Accepted);
    assert_eq!(store.get_node(&d_sib.id).unwrap().status, NodeStatus::Accepted);

    // Already Completed and Rejected nodes stay intact!
    assert_eq!(store.get_node(&d_done.id).unwrap().status, NodeStatus::Completed);
    assert_eq!(store.get_node(&d_rej.id).unwrap().status, NodeStatus::Rejected);
}

#[test]
fn test_accept_node_restores_direct_stale_dependents_only_when_all_parents_accepted() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace("/tmp/graft-accept", None).unwrap();
    let topic = store.create_topic(&ws.id, "Accept Restore", "", true).unwrap();

    let p1 = store
        .create_node(CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Premise, "Premise 1"))
        .unwrap();
    let p2 = store
        .create_node(CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Premise, "Premise 2"))
        .unwrap();
    let child = store
        .create_node(CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Proposal, "Child Proposal"))
        .unwrap();
    let grandchild = store
        .create_node(CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Proposal, "Grandchild"))
        .unwrap();

    store.create_edge(&topic.id, &child.id, &p1.id, EdgeKind::BasedOn).unwrap();
    store.create_edge(&topic.id, &child.id, &p2.id, EdgeKind::BasedOn).unwrap();
    store.create_edge(&topic.id, &grandchild.id, &child.id, EdgeKind::BasedOn).unwrap();

    // Reject p1 -> child and grandchild become Stale.
    store.reject_node(&p1.id, "temp doubt", VerdictBy::Human, false).unwrap();
    assert_eq!(store.get_node(&child.id).unwrap().status, NodeStatus::Stale);
    assert_eq!(store.get_node(&grandchild.id).unwrap().status, NodeStatus::Stale);

    // Accept p1 while p2 is still Proposed -> child must remain Stale!
    let a1 = store
        .accept_node(&p1.id, Some("verified benchmark"), VerdictBy::Human)
        .unwrap();
    assert_eq!(a1.accepted_node.status, NodeStatus::Accepted);
    assert!(a1.accepted_node.human_locked);
    assert!(a1.restored_node_ids.is_empty());
    assert_eq!(store.get_node(&child.id).unwrap().status, NodeStatus::Stale);

    // Accept p2 -> now ALL BasedOn parents of child are Accepted -> child restores to Proposed!
    let a2 = store.accept_node(&p2.id, None, VerdictBy::Human).unwrap();
    assert_eq!(a2.restored_node_ids, vec![child.id.clone()]);
    assert_eq!(store.get_node(&child.id).unwrap().status, NodeStatus::Proposed);
    // Grandchild stays Stale until child itself is Accepted.
    assert_eq!(store.get_node(&grandchild.id).unwrap().status, NodeStatus::Stale);

    // Accepting child now restores grandchild to Proposed.
    let a3 = store.accept_node(&child.id, None, VerdictBy::Human).unwrap();
    assert_eq!(a3.restored_node_ids, vec![grandchild.id.clone()]);
    assert_eq!(store.get_node(&grandchild.id).unwrap().status, NodeStatus::Proposed);
}

#[test]
fn test_global_redline_cross_topic_propagation_and_deduplication() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace("/tmp/graft-global-rl", Some("Graft")).unwrap();

    let topic_a = store.create_topic(&ws.id, "Topic A — Proxy", "", true).unwrap();
    let topic_b = store.create_topic(&ws.id, "Topic B — MCP", "", false).unwrap();
    let topic_c = store.create_topic(&ws.id, "Topic C — Archived", "", false).unwrap();
    store.archive_topic(&topic_c.id).unwrap();

    let prop_a = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic_a.id,
            NodeKind::Proposal,
            "Write SQLite inside target git repository",
        ))
        .unwrap();
    let prop_b = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic_b.id,
            NodeKind::Proposal,
            "Store runtime DB in repo root",
        ))
        .unwrap();

    let rev_a_before = store.get_topic(&topic_a.id).unwrap().revision;
    let rev_b_before = store.get_topic(&topic_b.id).unwrap().revision;
    let rev_c_before = store.get_topic(&topic_c.id).unwrap().revision;

    // Reject in Topic A with promote_global_redline = true.
    let out_a = store
        .reject_node(
            &prop_a.id,
            "Zero repo pollution: store state only in ~/.graft/graft.db",
            VerdictBy::Human,
            true,
        )
        .unwrap();

    assert!(out_a.global_redline_created);
    let global_rl = out_a.global_redline.expect("global redline created");
    assert!(global_rl.is_global_redline);
    assert_eq!(global_rl.kind, NodeKind::RedLine);
    assert_eq!(global_rl.status, NodeStatus::Accepted);
    assert!(global_rl.human_locked);

    // Refutes edge exists: global_rl --Refutes--> prop_a.
    let edges_a = store.list_edges(&topic_a.id).unwrap();
    assert!(edges_a
        .iter()
        .any(|e| e.from_id == global_rl.id && e.to_id == prop_a.id && e.kind == EdgeKind::Refutes));

    // Both active Topic A and active Topic B bumped; archived Topic C untouched!
    assert_eq!(store.get_topic(&topic_a.id).unwrap().revision, rev_a_before + 1);
    assert_eq!(store.get_topic(&topic_b.id).unwrap().revision, rev_b_before + 1);
    assert_eq!(store.get_topic(&topic_c.id).unwrap().revision, rev_c_before);

    // Cross-topic propagation: Topic B brief and check_redlines immediately surface the global RedLine!
    let brief_b = store.compile_brief(&ws.id, &topic_b.id, None, 1200).unwrap();
    assert!(brief_b.rendered_markdown.contains("[GLOBAL RED-LINE]"));
    assert!(brief_b
        .rendered_markdown
        .contains("Zero repo pollution: store state only in ~/.graft/graft.db"));

    let hits_b = store
        .check_redlines(&ws.id, Some(&topic_b.id), "Store graft.db inside git repo", 5)
        .unwrap();
    assert!(!hits_b.is_empty());
    assert!(hits_b[0].is_global);
    assert_eq!(hits_b[0].node.id, global_rl.id);

    // Deduplication: rejecting in Topic B with same rationale reuses the existing global RedLine.
    let out_b = store
        .reject_node(
            &prop_b.id,
            "  zero repo pollution:   store state only in ~/.graft/graft.db ",
            VerdictBy::Human,
            true,
        )
        .unwrap();
    assert!(!out_b.global_redline_created);
    assert_eq!(out_b.global_redline.unwrap().id, global_rl.id);
    assert_eq!(store.list_global_redlines(&ws.id).unwrap().len(), 1);
}

#[test]
fn test_human_authority_lock_blocks_auto_and_agent_overwrites() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace("/tmp/graft-lock", None).unwrap();
    let topic = store.create_topic(&ws.id, "Authority Lock", "", true).unwrap();

    // 1. Human creates and locks a Proposal.
    let mut human_in = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Proposal,
        "Use Isolated Codex Profile",
    );
    human_in.detail = "Strictly isolate via [profiles.graft]".to_string();
    human_in.status = NodeStatus::Accepted;
    human_in.verdict_by = Some(VerdictBy::Human);
    human_in.human_locked = true;
    let human_node = store.create_node(human_in).unwrap();
    let rev_after_human = store.get_topic(&topic.id).unwrap().revision;

    // 2. Auto upsert matching by normalized (topic_id, kind, title) is BLOCKED.
    let blocked_by_title = store
        .upsert_auto_node(AutoNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Proposal,
            "  use   isolated   codex profile ",
            "Agent wants to overwrite this!",
        ))
        .unwrap();
    match blocked_by_title {
        AutoUpsertResult::BlockedByHumanLock { existing_node, .. } => {
            assert_eq!(existing_node.id, human_node.id);
        }
        other => panic!("expected BlockedByHumanLock, got {other:?}"),
    }

    // 3. Auto upsert matching by explicit ID (even with different title) is BLOCKED.
    let mut by_id = AutoNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Proposal,
        "Totally different title",
        "Overwrite attempt",
    );
    by_id.id = Some(human_node.id.clone());
    assert!(matches!(
        store.upsert_auto_node(by_id).unwrap(),
        AutoUpsertResult::BlockedByHumanLock { .. }
    ));

    // Verify DB and revision were untouched.
    let reloaded = store.get_node(&human_node.id).unwrap();
    assert_eq!(reloaded.detail, "Strictly isolate via [profiles.graft]");
    assert_eq!(store.get_topic(&topic.id).unwrap().revision, rev_after_human);

    // 4. Non-human reject_node, accept_node, and update_node are also rejected.
    assert!(matches!(
        store.reject_node(&human_node.id, "agent disagrees", VerdictBy::Agent, false),
        Err(GraftError::HumanLocked { .. })
    ));
    assert!(matches!(
        store.accept_node(&human_node.id, Some("auto"), VerdictBy::Auto),
        Err(GraftError::HumanLocked { .. })
    ));
    assert!(matches!(
        store.update_node(
            &human_node.id,
            UpdateNodeInput {
                detail: Some("hijack".to_string()),
                actor: Some(VerdictBy::Agent),
                ..Default::default()
            }
        ),
        Err(GraftError::HumanLocked { .. })
    ));

    // 5. Unlocked auto node can be created and updated smoothly, merging file anchors.
    let mut auto_in = AutoNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Premise,
        "SSE stream uses text/event-stream",
        "Initial auto detail",
    );
    auto_in.source_tool = Some(ToolKind::Codex);
    auto_in.file_anchors = vec!["crates/graft-proxy/src/lib.rs".to_string()];
    let created = store.upsert_auto_node(auto_in).unwrap();
    let auto_id = match created {
        AutoUpsertResult::Created { node, .. } => {
            assert!(!node.human_locked);
            node.id
        }
        other => panic!("expected Created, got {other:?}"),
    };

    let mut auto_upd = AutoNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Premise,
        "sse stream uses text/event-stream",
        "Refined auto detail",
    );
    auto_upd.file_anchors = vec![
        "crates/graft-proxy/src/lib.rs".to_string(),
        "crates/graft-proxy/src/sse.rs".to_string(),
    ];
    match store.upsert_auto_node(auto_upd).unwrap() {
        AutoUpsertResult::Updated { node, .. } => {
            assert_eq!(node.id, auto_id);
            assert_eq!(node.detail, "Refined auto detail");
            assert_eq!(node.file_anchors.len(), 2);
        }
        other => panic!("expected Updated, got {other:?}"),
    }
}

#[test]
fn test_cjk_and_english_redline_detection_plus_fts5_safety() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace("/tmp/graft-redlines", None).unwrap();
    let topic = store.create_topic(&ws.id, "Bilingual Redlines", "", true).unwrap();

    // Global CJK + English RedLine
    let mut rl_cjk = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::RedLine,
        "禁止修改用户 custom 配置",
    );
    rl_cjk.detail = "必须使用独立 profiles.graft，严禁覆盖现有 provider 配置".to_string();
    rl_cjk.status = NodeStatus::Accepted;
    rl_cjk.is_global_redline = true;
    rl_cjk.human_locked = true;
    let rl_cjk = store.create_node(rl_cjk).unwrap();

    // Topic English Rejected proposal
    let prop_en = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Proposal,
            "Call synchronous LLM during handoff",
        ))
        .unwrap();
    store
        .reject_node(
            &prop_en.id,
            "Violates 50ms latency budget; brief compiler must stay deterministic",
            VerdictBy::Human,
            false,
        )
        .unwrap();

    // Topic pure CJK Rejected proposal
    let prop_zh = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Proposal,
            "把数据库文件写入目标业务仓库",
        ))
        .unwrap();
    store
        .reject_node(
            &prop_zh.id,
            "严禁污染业务仓库的 git status",
            VerdictBy::Human,
            false,
        )
        .unwrap();

    // 1. Pure Chinese proposal hits CJK global redline.
    let zh_hits = store
        .check_redlines(&ws.id, Some(&topic.id), "直接覆盖现有配置文件来接入代理", 5)
        .unwrap();
    assert!(!zh_hits.is_empty());
    assert_eq!(zh_hits[0].node.id, rl_cjk.id);

    // 2. Short 2-char Chinese phrase hits pure CJK rejected node.
    let short_zh_hits = store
        .check_redlines(&ws.id, Some(&topic.id), "污染仓库", 5)
        .unwrap();
    assert!(short_zh_hits.iter().any(|m| m.node.id == prop_zh.id));

    // 3. Mixed Chinese+English without spaces hits cleanly.
    let mixed_hits = store
        .check_redlines(&ws.id, Some(&topic.id), "修改custom配置", 5)
        .unwrap();
    assert!(!mixed_hits.is_empty());
    assert_eq!(mixed_hits[0].node.id, rl_cjk.id);

    // 4. English proposal hits English rejected node.
    let en_hits = store
        .check_redlines(
            &ws.id,
            Some(&topic.id),
            "Use synchronous LLM summarization in brief compiler",
            5,
        )
        .unwrap();
    assert!(!en_hits.is_empty());
    assert_eq!(en_hits[0].node.id, prop_en.id);

    // 5. Hostile FTS5 punctuation / operators never error and still match safely.
    let hostile = r#"custom: (provider*) "unclosed OR NOT AND -^~ [brackets]"#;
    let hostile_hits = store
        .check_redlines(&ws.id, Some(&topic.id), hostile, 5)
        .unwrap();
    assert!(hostile_hits.iter().any(|m| m.node.id == rl_cjk.id));

    // 6. General search_nodes works on both CJK and hostile queries, and survives updates/deletes.
    let search_zh = store
        .search_nodes(&ws.id, Some(&topic.id), "污染业务仓库", 10)
        .unwrap();
    assert!(search_zh.iter().any(|n| n.id == prop_zh.id));
    let _ = store.search_nodes(&ws.id, Some(&topic.id), hostile, 10).unwrap();

    // Verify FTS5 stays clean across update (verdict_reason Some -> None) and delete.
    store
        .update_node(
            &prop_zh.id,
            UpdateNodeInput {
                verdict_reason: Some(None),
                actor: Some(VerdictBy::Human),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(store.delete_node(&prop_zh.id, VerdictBy::Human).unwrap());

    // 7. Unrelated text returns empty.
    let none = store
        .check_redlines(&ws.id, Some(&topic.id), "quantum banana smoothie", 5)
        .unwrap();
    assert!(none.is_empty());
}

#[test]
fn test_get_causal_chain_ancestors_dependents_and_edges() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace("/tmp/graft-chain", None).unwrap();
    let topic = store.create_topic(&ws.id, "Causal Chain", "", true).unwrap();

    let goal = store
        .create_node(CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Goal, "Root Goal"))
        .unwrap();
    let parent = store
        .create_node(CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Proposal, "Parent Proposal"))
        .unwrap();
    let premise = store
        .create_node(CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Premise, "Core Premise"))
        .unwrap();
    let focus = store
        .create_node(CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Proposal, "Focus Subproposal"))
        .unwrap();
    let downstream = store
        .create_node(CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Proposal, "Downstream Impl"))
        .unwrap();
    let unrelated = store
        .create_node(CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Gap, "Unrelated Gap"))
        .unwrap();

    store.create_edge(&topic.id, &parent.id, &goal.id, EdgeKind::PartOf).unwrap();
    store.create_edge(&topic.id, &focus.id, &parent.id, EdgeKind::PartOf).unwrap();
    store.create_edge(&topic.id, &focus.id, &premise.id, EdgeKind::BasedOn).unwrap();
    store.create_edge(&topic.id, &downstream.id, &focus.id, EdgeKind::BasedOn).unwrap();
    store.create_edge(&topic.id, &unrelated.id, &goal.id, EdgeKind::Blocks).unwrap();

    let chain = store.get_causal_chain(&focus.id).unwrap();
    assert_eq!(chain.focus_node.id, focus.id);

    let anc_ids: Vec<&str> = chain.ancestors.iter().map(|n| n.id.as_str()).collect();
    assert!(anc_ids.contains(&parent.id.as_str()));
    assert!(anc_ids.contains(&goal.id.as_str()));
    assert!(anc_ids.contains(&premise.id.as_str()));
    assert!(!anc_ids.contains(&unrelated.id.as_str()));

    let dep_ids: Vec<&str> = chain.dependents.iter().map(|n| n.id.as_str()).collect();
    assert_eq!(dep_ids, vec![downstream.id.as_str()]);

    // Exactly the 4 edges internal to {goal, parent, premise, focus, downstream}.
    assert_eq!(chain.edges.len(), 4);
    assert!(!chain
        .edges
        .iter()
        .any(|e| e.from_id == unrelated.id || e.to_id == unrelated.id));
}

#[test]
fn test_cjk_aware_token_estimator_and_compiler_priority_and_budget() {
    assert_eq!(estimate_tokens(""), 0);
    let en = "Hello world from Graft compiler";
    let zh = "禁止修改用户的现有自定义代理配置";
    // 16 CJK chars -> 24 tokens (not 4 tokens as naive chars/4 would estimate!).
    assert!(estimate_tokens(zh) >= 20);
    assert!(estimate_tokens(en) >= 7 && estimate_tokens(en) <= 12);

    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace("/tmp/graft-compiler", Some("Graft")).unwrap();
    let topic = store
        .create_topic(&ws.id, "Sawtooth Proxy", "Keep prompt cache byte-identical", true)
        .unwrap();

    let mut goal_in = CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Goal, "Sub-50ms lossless handoff");
    goal_in.status = NodeStatus::Accepted;
    goal_in.verdict_by = Some(VerdictBy::Human);
    store.create_node(goal_in).unwrap();

    let mut gl_rl = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::RedLine,
        "禁止覆盖用户 ~/.codex/config.toml 默认 provider",
    );
    gl_rl.verdict_reason = Some("Must only add isolated [profiles.graft]".to_string());
    gl_rl.status = NodeStatus::Accepted;
    gl_rl.is_global_redline = true;
    gl_rl.human_locked = true;
    store.create_node(gl_rl).unwrap();

    let bad_premise = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Premise,
            "Compress prompt using GPT-4o mini synchronously",
        ))
        .unwrap();
    let stale_child = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Proposal,
            "Wait for LLM summary before opening Antigravity",
        ))
        .unwrap();
    store
        .create_edge(&topic.id, &stale_child.id, &bad_premise.id, EdgeKind::BasedOn)
        .unwrap();
    store
        .reject_node(
            &bad_premise.id,
            "Adds 2s latency and violates 0-LLM deterministic rule",
            VerdictBy::Human,
            false,
        )
        .unwrap();

    // Accepted spine: one focus branch node with file anchors, plus filler nodes.
    let mut focus_acc = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Premise,
        "Epoch-anchored prefix keeps KV cache warm",
    );
    focus_acc.status = NodeStatus::Accepted;
    focus_acc.file_anchors = vec!["crates/graft-proxy/src/epoch.rs".to_string()];
    let focus_acc = store.create_node(focus_acc).unwrap();

    let focus_prop = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Proposal,
            "Implement tool_call/tool_output pair preserving trim",
        ))
        .unwrap();
    store
        .create_edge(&topic.id, &focus_prop.id, &focus_acc.id, EdgeKind::BasedOn)
        .unwrap();

    for i in 0..12 {
        let mut p = CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Proposal,
            format!("Background accepted component #{i}"),
        );
        p.detail = "Additional architectural detail for budget pressure testing.".to_string();
        p.status = NodeStatus::Accepted;
        store.create_node(p).unwrap();
    }

    store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Gap,
            "Verify macOS Accessibility fallback behavior",
        ))
        .unwrap();

    // Full compile checks exact section ordering, stale causal citation, focus prioritization, & determinism.
    let full1 = store
        .compile_brief(&ws.id, &topic.id, Some(&focus_prop.id), 2_000)
        .unwrap();
    let full2 = store
        .compile_brief(&ws.id, &topic.id, Some(&focus_prop.id), 2_000)
        .unwrap();
    assert_eq!(full1.rendered_markdown, full2.rendered_markdown);
    assert!(full1.estimated_tokens <= 2_000);

    let md = &full1.rendered_markdown;
    let idx_goal = md.find("## [GOAL]").expect("[GOAL] missing");
    let idx_rl = md
        .find("## [REJECTED & RED-LINES — DO NOT RE-PROPOSE]")
        .expect("[REJECTED & RED-LINES] missing");
    let idx_acc = md.find("## [ACCEPTED SPINE]").expect("[ACCEPTED SPINE] missing");
    let idx_stale = md
        .find("## [STALE — NEEDS RE-THINK]")
        .expect("[STALE] missing");
    let idx_open = md
        .find("## [OPEN FRONTIER — NEXT FOCUS]")
        .expect("[OPEN FRONTIER] missing");
    assert!(idx_goal < idx_rl && idx_rl < idx_acc && idx_acc < idx_stale && idx_stale < idx_open);

    // Stale item cites exact rejected upstream title and reason.
    assert!(md.contains("Compress prompt using GPT-4o mini synchronously"));
    assert!(md.contains("Adds 2s latency and violates 0-LLM deterministic rule"));
    // Focus accepted node includes file anchor and appears before background nodes.
    let idx_focus_acc = md.find("Epoch-anchored prefix keeps KV cache warm").unwrap();
    let idx_bg = md.find("Background accepted component #").unwrap();
    assert!(idx_focus_acc < idx_bg);
    assert!(md.contains("`crates/graft-proxy/src/epoch.rs`"));

    // Tight budget compile: retains GOAL + REJECTED & RED-LINES over lower-priority sections!
    let tight = store
        .compile_brief(&ws.id, &topic.id, Some(&focus_prop.id), 240)
        .unwrap();
    assert!(
        tight.estimated_tokens <= 240,
        "estimated {} exceeded budget 240",
        tight.estimated_tokens
    );
    assert!(tight.truncated_count > 0);
    assert!(tight.rendered_markdown.contains("## [GOAL]"));
    assert!(tight
        .rendered_markdown
        .contains("## [REJECTED & RED-LINES — DO NOT RE-PROPOSE]"));
    assert!(tight
        .rendered_markdown
        .contains("禁止覆盖用户 ~/.codex/config.toml 默认 provider"));
}

#[test]
fn test_compiler_500_nodes_under_50ms_and_deterministic() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace("/tmp/graft-perf", Some("PerfRepo")).unwrap();
    let topic = store.create_topic(&ws.id, "500-Node Stress Graph", "", true).unwrap();

    let mut goal = CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Goal, "Deliver sub-50ms deterministic brief");
    goal.status = NodeStatus::Accepted;
    goal.human_locked = true;
    store.create_node(goal).unwrap();

    let mut rejected_ids = Vec::new();
    for i in 0..10 {
        let mut r = CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Premise,
            format!("Rejected assumption #{i} — 废弃方案"),
        );
        r.status = NodeStatus::Rejected;
        r.verdict_reason = Some(format!("Failed verification benchmark #{i}"));
        r.human_locked = true;
        rejected_ids.push(store.create_node(r).unwrap().id);
    }

    let mut global_rl = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::RedLine,
        "Never block UI thread with synchronous LLM calls",
    );
    global_rl.status = NodeStatus::Accepted;
    global_rl.is_global_redline = true;
    global_rl.human_locked = true;
    store.create_node(global_rl).unwrap();

    // Populate remaining nodes up to 500 total.
    let mut focus_id = String::new();
    for i in 0..488 {
        let (kind, status) = match i % 5 {
            0 => (NodeKind::Premise, NodeStatus::Accepted),
            1 => (NodeKind::Proposal, NodeStatus::Accepted),
            2 => (NodeKind::Proposal, NodeStatus::Stale),
            3 => (NodeKind::Proposal, NodeStatus::Proposed),
            _ => (NodeKind::Gap, NodeStatus::Proposed),
        };
        let mut inp = CreateNodeInput::new(
            &ws.id,
            &topic.id,
            kind,
            format!("Reasoning node #{i} — 推理节点说明"),
        );
        inp.detail = format!("Detailed rationale and constraints for node #{i} in the reasoning graph.");
        inp.status = status;
        if i % 3 == 0 {
            inp.file_anchors = vec![format!("crates/graft-core/src/mod_{}.rs", i % 20)];
        }
        let n = store.create_node(inp).unwrap();
        if status == NodeStatus::Stale {
            let parent = &rejected_ids[i % rejected_ids.len()];
            store
                .create_edge(&topic.id, &n.id, parent, EdgeKind::BasedOn)
                .unwrap();
        }
        if i == 100 {
            focus_id = n.id;
        }
    }

    assert_eq!(store.list_nodes(&topic.id).unwrap().len(), 500);

    let t0 = Instant::now();
    let b1 = store
        .compile_brief(&ws.id, &topic.id, Some(&focus_id), 1_800)
        .unwrap();
    let elapsed_ms = t0.elapsed().as_millis();

    let b2 = store
        .compile_brief(&ws.id, &topic.id, Some(&focus_id), 1_800)
        .unwrap();

    assert!(
        elapsed_ms < 50,
        "compile_brief on 500 nodes took {elapsed_ms}ms (must be < 50ms)"
    );
    assert!(b1.estimated_tokens <= 1_800);
    assert!(b1.truncated_count > 0);
    assert_eq!(b1.rendered_markdown, b2.rendered_markdown);
}

#[test]
fn test_export_to_project_is_explicit_and_atomic() {
    let repo_dir = TempDir::new("export-repo");
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace(repo_dir.path(), Some("CleanRepo")).unwrap();
    let topic = store.create_topic(&ws.id, "Export Check", "", true).unwrap();

    let mut n = CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Goal, "Keep repo clean until export");
    n.status = NodeStatus::Accepted;
    store.create_node(n).unwrap();
    store.compile_brief(&ws.id, &topic.id, None, 1000).unwrap();

    // Target repo must remain untouched before explicit export!
    assert!(!repo_dir.path().join(".graft").exists());

    let res = store
        .export_to_project(&ws.id, &topic.id, repo_dir.path())
        .unwrap();
    let brief_path = PathBuf::from(&res.brief_path);
    let graph_path = PathBuf::from(&res.graph_path);
    assert!(brief_path.exists());
    assert!(graph_path.exists());
    assert_eq!(res.node_count, 1);

    let brief_md = fs::read_to_string(&brief_path).unwrap();
    assert!(brief_md.contains("Keep repo clean until export"));

    let graph_raw = fs::read_to_string(&graph_path).unwrap();
    let parsed_graph: TopicGraph = serde_json::from_str(&graph_raw).unwrap();
    assert_eq!(parsed_graph.topic.id, topic.id);
    assert_eq!(parsed_graph.nodes.len(), 1);

    // No leftover temp files in .graft/
    let entries: Vec<String> = fs::read_dir(repo_dir.path().join(".graft"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .collect();
    assert_eq!(entries.len(), 2);
}

#[test]
fn test_config_bridge_antigravity_and_claude_json_atomic_and_rollback() {
    let dir = TempDir::new("json-bridge");

    for is_claude in [false, true] {
        let cfg_path = dir.path().join(if is_claude {
            "settings.json"
        } else {
            "mcp_config.json"
        });
        let original = r#"{
  "theme": "system",
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem"]
    }
  }
}
"#;
        fs::write(&cfg_path, original).unwrap();

        let args = vec!["--stdio".to_string()];
        let preview_before = if is_claude {
            preview_claude_mcp_at(&cfg_path, "graft-mcp", &args).unwrap()
        } else {
            preview_antigravity_mcp_at(&cfg_path, "graft-mcp", &args).unwrap()
        };
        assert!(!preview_before.already_configured);
        assert!(preview_before.snippet.contains("graft-mcp"));

        let reg = if is_claude {
            register_claude_mcp_at(&cfg_path, "graft-mcp", &args).unwrap()
        } else {
            register_antigravity_mcp_at(&cfg_path, "graft-mcp", &args).unwrap()
        };
        assert!(reg.changed);
        let bak = reg.backup_path.expect("timestamped backup created");
        assert!(bak.exists());
        assert_eq!(fs::read_to_string(&bak).unwrap(), original);

        // Verify existing keys & other MCP servers preserved.
        let val: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert_eq!(val["theme"], "system");
        assert_eq!(val["mcpServers"]["filesystem"]["command"], "npx");
        assert_eq!(val["mcpServers"]["graft"]["command"], "graft-mcp");

        // Idempotent second call creates no backup and reports changed == false.
        let reg2 = if is_claude {
            register_claude_mcp_at(&cfg_path, "graft-mcp", &args).unwrap()
        } else {
            register_antigravity_mcp_at(&cfg_path, "graft-mcp", &args).unwrap()
        };
        assert!(!reg2.changed);
        assert!(reg2.backup_path.is_none());

        // Unregister removes only `graft`.
        let unreg = if is_claude {
            unregister_claude_mcp_at(&cfg_path).unwrap()
        } else {
            unregister_antigravity_mcp_at(&cfg_path).unwrap()
        };
        assert!(unreg.changed);
        let after_unreg: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert!(after_unreg["mcpServers"].get("graft").is_none());
        assert_eq!(after_unreg["mcpServers"]["filesystem"]["command"], "npx");

        // Rollback from initial .bak restores exact original text.
        restore_backup(&bak, &cfg_path).unwrap();
        assert_eq!(fs::read_to_string(&cfg_path).unwrap(), original);
    }

    // Invalid JSON must error without corrupting the file.
    let broken_path = dir.path().join("broken.json");
    fs::write(&broken_path, "{ not valid json").unwrap();
    assert!(register_antigravity_mcp_at(&broken_path, "graft-mcp", &[]).is_err());
    assert_eq!(fs::read_to_string(&broken_path).unwrap(), "{ not valid json");
}

#[test]
fn test_config_bridge_codex_isolated_profile_preserves_comments_and_providers() {
    let dir = TempDir::new("codex-bridge");
    let cfg_path = dir.path().join("config.toml");

    let original = r#"# Personal Codex configuration — DO NOT OVERWRITE
model_provider = "custom" # active default provider
model = "gpt-5.4"

# Existing custom relay provider
[model_providers.custom]
name = "Custom Relay"
base_url = "https://relay.example.com/v1"
wire_api = "responses"
env_key = "CUSTOM_API_KEY"
experimental_bearer_token = "sk-secret-must-never-be-copied"

[model_providers.OpenAI]
name = "Official OpenAI"
base_url = "https://api.openai.com/v1"
wire_api = "responses"

[profiles.fast]
model = "gpt-5.4-mini"

[mcp_servers.docs]
command = "docs-mcp"
args = []
"#;
    fs::write(&cfg_path, original).unwrap();

    // 1. Safe upstream detection never exposes secret tokens.
    let upstream = detect_codex_upstream(&cfg_path).unwrap();
    assert_eq!(upstream.active_provider, "custom");
    assert_eq!(
        upstream.base_url.as_deref(),
        Some("https://relay.example.com/v1")
    );
    assert_eq!(upstream.wire_api, "responses");
    assert_eq!(upstream.env_key.as_deref(), Some("CUSTOM_API_KEY"));
    assert_eq!(upstream.model.as_deref(), Some("gpt-5.4"));
    assert!(upstream.is_custom);
    let upstream_json = serde_json::to_string(&upstream).unwrap();
    assert!(!upstream_json.contains("sk-secret-must-never-be-copied"));

    // 2. Preview read-only before writing.
    let prev_mcp = preview_codex_mcp_at(&cfg_path, "graft-mcp", &[]).unwrap();
    assert!(!prev_mcp.already_configured);
    assert!(prev_mcp.snippet.contains("[mcp_servers.graft]"));

    let opts = CodexProfileOptions::default();
    let prev_prof = preview_codex_graft_profile_at(&cfg_path, 7788, &opts).unwrap();
    assert!(!prev_prof.already_configured);
    assert!(prev_prof.snippet.contains("[profiles.graft]"));
    assert!(prev_prof
        .snippet
        .contains("http://127.0.0.1:7788/v1"));

    // 3. Register isolated Codex profile & Codex MCP.
    let prof_res = register_codex_graft_profile_at(&cfg_path, 7788, &opts).unwrap();
    assert!(prof_res.changed);
    let first_bak = prof_res.backup_path.expect("profile backup created");
    assert_eq!(fs::read_to_string(&first_bak).unwrap(), original);

    // Idempotent second profile register produces no spurious diff or backup.
    let prof_res2 = register_codex_graft_profile_at(&cfg_path, 7788, &opts).unwrap();
    assert!(!prof_res2.changed);
    assert!(prof_res2.backup_path.is_none());

    let mcp_res = register_codex_mcp_at(&cfg_path, "graft-mcp", &[]).unwrap();
    assert!(mcp_res.changed);
    assert!(mcp_res.backup_path.is_some());

    // Verify comments, existing providers, existing profiles, and root model_provider are 100% preserved!
    let updated_raw = fs::read_to_string(&cfg_path).unwrap();
    assert!(updated_raw.contains("# Personal Codex configuration — DO NOT OVERWRITE"));
    assert!(updated_raw.contains("# active default provider"));
    assert!(updated_raw.contains("# Existing custom relay provider"));

    let parsed: toml_edit::DocumentMut = updated_raw.parse().unwrap();
    assert_eq!(parsed["model_provider"].as_str(), Some("custom"));
    assert_eq!(parsed["model"].as_str(), Some("gpt-5.4"));
    assert_eq!(
        parsed["model_providers"]["custom"]["base_url"].as_str(),
        Some("https://relay.example.com/v1")
    );
    assert_eq!(
        parsed["model_providers"]["OpenAI"]["base_url"].as_str(),
        Some("https://api.openai.com/v1")
    );
    assert_eq!(parsed["profiles"]["fast"]["model"].as_str(), Some("gpt-5.4-mini"));
    assert_eq!(
        parsed["model_providers"]["graft_sawtooth"]["base_url"].as_str(),
        Some("http://127.0.0.1:7788/v1")
    );
    assert_eq!(
        parsed["model_providers"]["graft_sawtooth"]["wire_api"].as_str(),
        Some("responses")
    );
    assert_eq!(
        parsed["model_providers"]["graft_sawtooth"]["env_key"].as_str(),
        Some("CUSTOM_API_KEY")
    );
    assert!(parsed["model_providers"]["graft_sawtooth"]
        .get("experimental_bearer_token")
        .is_none());
    assert_eq!(
        parsed["profiles"]["graft"]["model_provider"].as_str(),
        Some("graft_sawtooth")
    );
    assert_eq!(parsed["mcp_servers"]["docs"]["command"].as_str(), Some("docs-mcp"));
    assert_eq!(parsed["mcp_servers"]["graft"]["command"].as_str(), Some("graft-mcp"));

    // 4. Unregister removes ONLY Graft sections while preserving all user config & comments.
    assert!(unregister_codex_graft_profile_at(&cfg_path).unwrap().changed);
    assert!(unregister_codex_mcp_at(&cfg_path).unwrap().changed);

    let after_unreg_raw = fs::read_to_string(&cfg_path).unwrap();
    assert!(after_unreg_raw.contains("# Personal Codex configuration — DO NOT OVERWRITE"));
    let parsed_after: toml_edit::DocumentMut = after_unreg_raw.parse().unwrap();
    assert_eq!(parsed_after["model_provider"].as_str(), Some("custom"));
    assert!(parsed_after["profiles"].get("graft").is_none());
    assert!(parsed_after["model_providers"].get("graft_sawtooth").is_none());
    assert!(parsed_after["mcp_servers"].get("graft").is_none());
    assert_eq!(
        parsed_after["model_providers"]["custom"]["base_url"].as_str(),
        Some("https://relay.example.com/v1")
    );
    assert_eq!(
        parsed_after["model_providers"]["OpenAI"]["base_url"].as_str(),
        Some("https://api.openai.com/v1")
    );
    assert_eq!(
        parsed_after["mcp_servers"]["docs"]["command"].as_str(),
        Some("docs-mcp")
    );

    // 5. Rollback restores original config.toml byte-for-byte.
    restore_backup(&first_bak, &cfg_path).unwrap();
    assert_eq!(fs::read_to_string(&cfg_path).unwrap(), original);
}

#[test]
fn test_detect_codex_upstream_missing_file_and_openai_provider() {
    let dir = TempDir::new("codex-upstream");
    let missing = dir.path().join("does-not-exist.toml");
    let def = detect_codex_upstream(&missing).unwrap();
    assert_eq!(def.active_provider, "openai");
    assert_eq!(def.base_url.as_deref(), Some("https://api.openai.com/v1"));
    assert_eq!(def.wire_api, "responses");
    assert_eq!(def.env_key.as_deref(), Some("OPENAI_API_KEY"));
    assert!(!def.is_custom);

    let openai_cfg = dir.path().join("openai.toml");
    fs::write(
        &openai_cfg,
        r#"
model_provider = "OpenAI"
model = "o3"

[model_providers.OpenAI]
wire_api = "chat"
"#,
    )
    .unwrap();
    let info = detect_codex_upstream(&openai_cfg).unwrap();
    assert_eq!(info.active_provider, "OpenAI");
    assert_eq!(info.base_url.as_deref(), Some("https://api.openai.com/v1"));
    assert_eq!(info.wire_api, "chat");
    assert_eq!(info.model.as_deref(), Some("o3"));
    assert!(!info.is_custom);
}

// =============================================================================
// Round 1 Audit Regression Tests
// =============================================================================

#[test]
fn test_concurrent_multi_connection_wal_writes_no_sqlite_busy() {
    let dir = TempDir::new("wal-concurrency");
    let db_path = dir.path().join("concurrent.db");
    let repo_dir = dir.path().join("repo");
    fs::create_dir_all(&repo_dir).unwrap();

    let thread_count = 6;
    let ops_per_thread = 15;
    let barrier = Arc::new(Barrier::new(thread_count));
    let mut handles = Vec::new();

    for tid in 0..thread_count {
        let db = db_path.clone();
        let repo = repo_dir.clone();
        let bar = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            bar.wait();
            let store = GraftStore::open(&db).expect("concurrent open with busy_timeout");
            let ws = store
                .get_or_create_workspace(&repo, Some("shared-repo"))
                .expect("concurrent get_or_create_workspace");
            let topic = store
                .ensure_active_topic(&ws.id, "Shared Topic")
                .expect("concurrent ensure_active_topic");

            for i in 0..ops_per_thread {
                let n = store
                    .create_node(CreateNodeInput::new(
                        &ws.id,
                        &topic.id,
                        NodeKind::Proposal,
                        format!("Thread {tid} node {i}"),
                    ))
                    .expect("concurrent create_node must not SQLITE_BUSY");
                if i % 3 == 0 {
                    store
                        .reject_node(&n.id, "contention check", VerdictBy::Agent, false)
                        .expect("concurrent reject_node");
                    store
                        .accept_node(&n.id, None, VerdictBy::Agent)
                        .expect("concurrent accept_node");
                }
                if i % 5 == 0 {
                    let brief = store
                        .compile_brief(&ws.id, &topic.id, None, 600)
                        .expect("concurrent compile_brief");
                    assert!(brief.estimated_tokens <= 600);
                }
            }
        }));
    }

    for h in handles {
        h.join().expect("worker thread panicked");
    }

    let store = GraftStore::open(&db_path).unwrap();
    let ws = store.find_workspace_by_path(&repo_dir).unwrap().unwrap();
    let topic = store.get_active_topic(&ws.id).unwrap().unwrap();
    let nodes = store.list_nodes(&topic.id).unwrap();
    assert_eq!(nodes.len(), thread_count * ops_per_thread);
}

#[cfg(unix)]
#[test]
fn test_config_bridge_symlink_preservation_dangling_permissions_and_claude_json() {
    use std::os::unix::fs::{symlink, PermissionsExt};

    let dir = TempDir::new("symlinks-perms");

    // 1. Default Antigravity path resolution rules under a mock home directory.
    let mock_home = dir.path().join("home");
    let config_mcp = mock_home.join(".gemini").join("config").join("mcp_config.json");
    let agy_mcp = mock_home
        .join(".gemini")
        .join("antigravity")
        .join("mcp_config.json");
    fs::create_dir_all(config_mcp.parent().unwrap()).unwrap();
    fs::write(&config_mcp, "{\n  \"mcpServers\": {}\n}\n").unwrap();
    fs::set_permissions(&config_mcp, fs::Permissions::from_mode(0o600)).unwrap();

    // Only config/mcp_config.json exists -> falls back to it.
    assert_eq!(
        resolve_antigravity_mcp_config_path_in(&mock_home),
        config_mcp
    );

    // Create symlink antigravity/mcp_config.json -> config/mcp_config.json.
    fs::create_dir_all(agy_mcp.parent().unwrap()).unwrap();
    symlink(&config_mcp, &agy_mcp).unwrap();
    assert_eq!(resolve_antigravity_mcp_config_path_in(&mock_home), agy_mcp);

    // Register through symlink: symlink MUST remain a symlink, real target updated with 0600!
    let res = register_antigravity_mcp_at(&agy_mcp, "graft-mcp", &[]).unwrap();
    assert!(res.changed);
    assert!(
        fs::symlink_metadata(&agy_mcp)
            .unwrap()
            .file_type()
            .is_symlink(),
        "atomic write must NEVER clobber symlink"
    );
    let real_target_raw = fs::read_to_string(&config_mcp).unwrap();
    assert!(real_target_raw.contains("graft-mcp"));
    assert_eq!(
        fs::metadata(&config_mcp).unwrap().permissions().mode() & 0o777,
        0o600
    );
    let bak = res.backup_path.expect("backup created next to real target");
    assert_eq!(bak.parent(), config_mcp.parent());
    assert_eq!(
        fs::metadata(&bak).unwrap().permissions().mode() & 0o777,
        0o600
    );

    // Restore backup through symlink keeps symlink intact and restores original target.
    restore_backup(&bak, &agy_mcp).unwrap();
    assert!(fs::symlink_metadata(&agy_mcp)
        .unwrap()
        .file_type()
        .is_symlink());
    assert!(!fs::read_to_string(&config_mcp).unwrap().contains("graft-mcp"));

    // 2. Dangling symlink: creates target file cleanly while preserving symlink!
    let dangling_target = dir.path().join("future_dir").join("mcp_config.json");
    let dangling_link = dir.path().join("dangling_mcp_config.json");
    symlink(&dangling_target, &dangling_link).unwrap();
    assert!(!dangling_target.exists());

    let dangling_res = register_antigravity_mcp_at(&dangling_link, "graft-mcp", &[]).unwrap();
    assert!(dangling_res.changed);
    assert!(dangling_res.backup_path.is_none());
    assert!(fs::symlink_metadata(&dangling_link)
        .unwrap()
        .file_type()
        .is_symlink());
    assert!(dangling_target.exists());
    assert!(fs::read_to_string(&dangling_target)
        .unwrap()
        .contains("graft-mcp"));
    assert_eq!(
        fs::metadata(&dangling_target).unwrap().permissions().mode() & 0o777,
        0o600
    );

    // 3. Claude Code default path is ~/.claude.json, preserving all top-level keys + "type": "stdio".
    let default_claude = default_claude_mcp_config_path().unwrap();
    assert_eq!(
        default_claude.file_name().and_then(|n| n.to_str()),
        Some(".claude.json")
    );

    let claude_json = dir.path().join(".claude.json");
    let claude_orig = r#"{
  "numStartups": 42,
  "projects": {
    "/Users/demo/app": { "allowedTools": ["Read"] }
  },
  "mcpServers": {
    "existing": {
      "type": "stdio",
      "command": "npx",
      "args": ["-y", "example-mcp"]
    }
  }
}
"#;
    fs::write(&claude_json, claude_orig).unwrap();
    fs::set_permissions(&claude_json, fs::Permissions::from_mode(0o600)).unwrap();

    let claude_res = register_claude_mcp_at(&claude_json, "graft-mcp", &[]).unwrap();
    assert!(claude_res.changed);
    let parsed: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&claude_json).unwrap()).unwrap();
    assert_eq!(parsed["numStartups"], 42);
    assert_eq!(
        parsed["projects"]["/Users/demo/app"]["allowedTools"][0],
        "Read"
    );
    assert_eq!(parsed["mcpServers"]["existing"]["command"], "npx");
    assert_eq!(parsed["mcpServers"]["graft"]["type"], "stdio");
    assert_eq!(parsed["mcpServers"]["graft"]["command"], "graft-mcp");
    assert_eq!(
        fs::metadata(&claude_json).unwrap().permissions().mode() & 0o777,
        0o600
    );

    // 4. Codex inline tables (`profiles = {}`, `mcp_servers = {}`) work consistently across preview/register/unregister.
    let inline_codex = dir.path().join("inline_config.toml");
    fs::write(
        &inline_codex,
        r#"model_provider = "openai"
profiles = { fast = { model = "gpt-5.4-mini" } }
model_providers = {}
mcp_servers = {}
"#,
    )
    .unwrap();
    assert!(!preview_codex_mcp_at(&inline_codex, "graft-mcp", &[])
        .unwrap()
        .already_configured);
    assert!(register_codex_mcp_at(&inline_codex, "graft-mcp", &[])
        .unwrap()
        .changed);
    assert!(
        register_codex_graft_profile_at(&inline_codex, 7788, &CodexProfileOptions::default())
            .unwrap()
            .changed
    );
    let inline_after: toml_edit::DocumentMut =
        fs::read_to_string(&inline_codex).unwrap().parse().unwrap();
    assert_eq!(
        inline_after["profiles"]["graft"]["model_provider"].as_str(),
        Some("graft_sawtooth")
    );
    assert_eq!(
        inline_after["profiles"]["fast"]["model"].as_str(),
        Some("gpt-5.4-mini")
    );
    assert!(unregister_codex_graft_profile_at(&inline_codex)
        .unwrap()
        .changed);
    assert!(unregister_codex_mcp_at(&inline_codex).unwrap().changed);
}

#[test]
fn test_cross_topic_and_cross_workspace_edge_and_node_invariants() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws1 = store.get_or_create_workspace("/tmp/graft-edge-ws1", None).unwrap();
    let ws2 = store.get_or_create_workspace("/tmp/graft-edge-ws2", None).unwrap();

    let t1 = store.create_topic(&ws1.id, "Topic 1", "", true).unwrap();
    let t2 = store.create_topic(&ws1.id, "Topic 2", "", false).unwrap();
    let t_other_ws = store.create_topic(&ws2.id, "Other WS Topic", "", true).unwrap();

    let n1 = store
        .create_node(CreateNodeInput::new(&ws1.id, &t1.id, NodeKind::Proposal, "N1"))
        .unwrap();
    let n2 = store
        .create_node(CreateNodeInput::new(&ws1.id, &t2.id, NodeKind::Proposal, "N2"))
        .unwrap();
    let n_ws2 = store
        .create_node(CreateNodeInput::new(
            &ws2.id,
            &t_other_ws.id,
            NodeKind::Proposal,
            "Other WS Node",
        ))
        .unwrap();

    let mut global_rl_in = CreateNodeInput::new(
        &ws1.id,
        &t1.id,
        NodeKind::RedLine,
        "Workspace Global Invariant",
    );
    global_rl_in.status = NodeStatus::Accepted;
    global_rl_in.is_global_redline = true;
    let global_rl = store.create_node(global_rl_in).unwrap();

    // Cross-workspace edges must fail.
    assert!(matches!(
        store.create_edge(&t1.id, &n1.id, &n_ws2.id, EdgeKind::BasedOn),
        Err(GraftError::InvalidInput(_))
    ));
    assert!(matches!(
        store.create_edge(&t1.id, &global_rl.id, &n_ws2.id, EdgeKind::Refutes),
        Err(GraftError::InvalidInput(_))
    ));

    // Cross-topic BasedOn / PartOf / Supersedes must fail.
    for kind in [EdgeKind::BasedOn, EdgeKind::PartOf, EdgeKind::Supersedes] {
        assert!(matches!(
            store.create_edge(&t1.id, &n1.id, &n2.id, kind),
            Err(GraftError::InvalidInput(_))
        ));
    }

    // Cross-topic Refutes/Blocks with a regular (non-global-redline) node must fail.
    assert!(matches!(
        store.create_edge(&t2.id, &n1.id, &n2.id, EdgeKind::Refutes),
        Err(GraftError::InvalidInput(_))
    ));
    assert!(matches!(
        store.create_edge(&t2.id, &n1.id, &n2.id, EdgeKind::Blocks),
        Err(GraftError::InvalidInput(_))
    ));

    // Cross-topic Refutes from workspace global RedLine into Topic 2 MUST succeed!
    let refutes_edge = store
        .create_edge(&t2.id, &global_rl.id, &n2.id, EdgeKind::Refutes)
        .unwrap();
    assert_eq!(refutes_edge.topic_id, t2.id);

    // Non-RedLine node cannot be marked is_global_redline (create, update, auto upsert).
    let mut bad_global = CreateNodeInput::new(&ws1.id, &t1.id, NodeKind::Proposal, "Bad global");
    bad_global.is_global_redline = true;
    assert!(matches!(
        store.create_node(bad_global),
        Err(GraftError::InvalidInput(_))
    ));
    assert!(matches!(
        store.update_node(
            &n1.id,
            UpdateNodeInput {
                is_global_redline: Some(true),
                actor: Some(VerdictBy::Human),
                ..Default::default()
            }
        ),
        Err(GraftError::InvalidInput(_))
    ));
    let mut bad_auto = AutoNodeInput::new(&ws1.id, &t1.id, NodeKind::Premise, "Bad auto", "");
    bad_auto.is_global_redline = true;
    assert!(matches!(
        store.upsert_auto_node(bad_auto),
        Err(GraftError::InvalidInput(_))
    ));

    // Archived topic cannot be set active.
    store.archive_topic(&t2.id).unwrap();
    assert!(matches!(
        store.set_active_topic(&ws1.id, &t2.id),
        Err(GraftError::InvalidInput(_))
    ));
}

#[test]
fn test_compile_brief_tiny_budgets_and_huge_cjk_redline_utf8_safety() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store
        .get_or_create_workspace(
            "/tmp/graft-tiny-budget",
            Some("超长中文项目工作区名称用于测试极小预算截断安全性"),
        )
        .unwrap();
    let topic = store
        .create_topic(
            &ws.id,
            "超长中文议题标题测试确定性简报编译器在极限预算下永不超限且绝不触发UTF8边界崩溃",
            "超长摘要内容说明",
            true,
        )
        .unwrap();

    // Huge CJK Goal (attempts to starve redlines if goal_allowance is broken).
    let mut goal = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Goal,
        "实现毫秒级确定性无损交接并支持跨工具状态同步与自动防压缩锯齿折叠代理引擎架构目标超长描述文本",
    );
    goal.detail = "目标详细说明：".repeat(25);
    goal.status = NodeStatus::Accepted;
    goal.human_locked = true;
    store.create_node(goal).unwrap();

    // Huge single CJK global RedLine (>200 tokens raw).
    let mut huge_rl = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::RedLine,
        "严禁在任何情况下直接覆写用户原有配置文件中的默认模型提供方与鉴权密钥字段并且必须严格隔离到独立配置文件节中",
    );
    huge_rl.verdict_reason = Some(
        "必须通过带时间戳的原子备份和独立隔离配置节实现零风险回滚，绝对禁止破坏用户已有的生产环境自定义代理路由配置。".repeat(3),
    );
    huge_rl.status = NodeStatus::Accepted;
    huge_rl.is_global_redline = true;
    huge_rl.human_locked = true;
    store.create_node(huge_rl).unwrap();

    // Evidence node with multiline file anchor to test badge + anchor sanitization.
    let mut ev_node = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Premise,
        "Benchmark verified sub-10ms compile",
    );
    ev_node.status = NodeStatus::Accepted;
    ev_node.verdict_by = Some(VerdictBy::Evidence);
    ev_node.file_anchors = vec!["crates/graft-core/src/compiler.rs\nline 42".to_string()];
    store.create_node(ev_node).unwrap();

    // Strict `estimated_tokens <= token_budget` for ALL budgets including 0, 1, 20, 50, 80, 120!
    for budget in [0_usize, 1, 20, 50, 80, 120, 200] {
        let brief = store.compile_brief(&ws.id, &topic.id, None, budget).unwrap();
        assert!(
            brief.estimated_tokens <= budget,
            "budget={budget} violated: estimated_tokens={} md={:?}",
            brief.estimated_tokens,
            brief.rendered_markdown
        );
        if budget == 0 {
            assert!(brief.rendered_markdown.is_empty());
            assert_eq!(brief.included_node_ids.len(), 0);
            assert_eq!(brief.truncated_count, 3);
        }
        // Even on tight budgets (80, 120, 200) with a huge CJK goal AND huge CJK redline,
        // the redline section MUST survive via char-boundary-safe dynamic truncation!
        if budget >= 80 {
            assert!(
                brief
                    .rendered_markdown
                    .contains("## [REJECTED & RED-LINES — DO NOT RE-PROPOSE]"),
                "budget={budget} dropped all redlines! md={}",
                brief.rendered_markdown
            );
            assert!(
                brief.rendered_markdown.contains("严禁"),
                "budget={budget} failed to retain truncated CJK redline content"
            );
        }
    }

    // Verify [evidence] badge and sanitized single-line anchor at generous budget.
    let generous = store.compile_brief(&ws.id, &topic.id, None, 2_000).unwrap();
    assert!(generous.rendered_markdown.contains("[evidence]"));
    assert!(generous
        .rendered_markdown
        .contains("`crates/graft-core/src/compiler.rs line 42`"));
}

#[test]
fn test_diamond_dag_non_human_lock_cascade_and_accept_edge_cases() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace("/tmp/graft-diamond", None).unwrap();
    let topic = store.create_topic(&ws.id, "Diamond & Locks", "", true).unwrap();

    // 1. Diamond DAG: Bottom -> {Left, Right} -> Root.
    let root = store
        .create_node(CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Premise, "Root"))
        .unwrap();
    let left = store
        .create_node(CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Proposal, "Left"))
        .unwrap();
    let right = store
        .create_node(CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Proposal, "Right"))
        .unwrap();
    let bottom = store
        .create_node(CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Proposal, "Bottom"))
        .unwrap();

    store.create_edge(&topic.id, &left.id, &root.id, EdgeKind::BasedOn).unwrap();
    store.create_edge(&topic.id, &right.id, &root.id, EdgeKind::BasedOn).unwrap();
    store.create_edge(&topic.id, &bottom.id, &left.id, EdgeKind::BasedOn).unwrap();
    store.create_edge(&topic.id, &bottom.id, &right.id, EdgeKind::BasedOn).unwrap();

    let diamond_out = store
        .reject_node(&root.id, "root assumption disproven", VerdictBy::Human, false)
        .unwrap();
    assert_eq!(diamond_out.staled_node_ids.len(), 3);
    assert_eq!(store.get_node(&left.id).unwrap().status, NodeStatus::Stale);
    assert_eq!(store.get_node(&right.id).unwrap().status, NodeStatus::Stale);
    assert_eq!(store.get_node(&bottom.id).unwrap().status, NodeStatus::Stale);

    // Re-accepting Root with `reason = None` MUST clear the stale rejection verdict_reason!
    let reaccepted = store.accept_node(&root.id, None, VerdictBy::Human).unwrap();
    assert_eq!(reaccepted.accepted_node.status, NodeStatus::Accepted);
    assert_eq!(reaccepted.accepted_node.verdict_reason, None);
    assert_eq!(reaccepted.restored_node_ids.len(), 2); // Left and Right restored

    // Mark Left = Completed and accept Right -> Bottom MUST restore because Completed is a ready co-parent!
    store
        .update_node(
            &left.id,
            UpdateNodeInput {
                status: Some(NodeStatus::Completed),
                actor: Some(VerdictBy::Human),
                ..Default::default()
            },
        )
        .unwrap();
    let right_acc = store.accept_node(&right.id, None, VerdictBy::Human).unwrap();
    assert_eq!(right_acc.restored_node_ids, vec![bottom.id.clone()]);
    assert_eq!(store.get_node(&bottom.id).unwrap().status, NodeStatus::Proposed);

    // 2. Non-human reject_node must NOT stale human_locked downstream or cascade past it.
    let unlocked_base = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Premise,
            "Auto Premise",
        ))
        .unwrap();
    let mut locked_mid_in = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Proposal,
        "Human Locked Mid",
    );
    locked_mid_in.status = NodeStatus::Accepted;
    locked_mid_in.human_locked = true;
    let locked_mid = store.create_node(locked_mid_in).unwrap();

    let unlocked_leaf = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Proposal,
            "Leaf Behind Human Lock",
        ))
        .unwrap();

    store
        .create_edge(&topic.id, &locked_mid.id, &unlocked_base.id, EdgeKind::BasedOn)
        .unwrap();
    store
        .create_edge(&topic.id, &unlocked_leaf.id, &locked_mid.id, EdgeKind::BasedOn)
        .unwrap();

    let agent_rej = store
        .reject_node(&unlocked_base.id, "agent re-eval", VerdictBy::Agent, false)
        .unwrap();
    assert!(agent_rej.staled_node_ids.is_empty());
    assert_eq!(
        store.get_node(&locked_mid.id).unwrap().status,
        NodeStatus::Accepted
    );
    assert_eq!(
        store.get_node(&unlocked_leaf.id).unwrap().status,
        NodeStatus::Proposed
    );

    // 3. Non-human accept_node must NOT mutate a human_locked Stale dependent.
    // First have Human mark locked_mid Stale, then let Agent accept unlocked_base.
    store
        .update_node(
            &locked_mid.id,
            UpdateNodeInput {
                status: Some(NodeStatus::Stale),
                actor: Some(VerdictBy::Human),
                ..Default::default()
            },
        )
        .unwrap();
    let agent_acc = store
        .accept_node(&unlocked_base.id, None, VerdictBy::Agent)
        .unwrap();
    assert!(agent_acc.restored_node_ids.is_empty());
    assert_eq!(
        store.get_node(&locked_mid.id).unwrap().status,
        NodeStatus::Stale
    );
}

#[test]
fn test_upsert_auto_node_duplicate_title_lock_precedence_and_guards() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace("/tmp/graft-auto-guards", None).unwrap();
    let t1 = store.create_topic(&ws.id, "Topic 1", "", true).unwrap();
    let t2 = store.create_topic(&ws.id, "Topic 2", "", false).unwrap();

    // Create an older UNLOCKED node and a newer HUMAN-LOCKED node with identical normalized title.
    let _older_unlocked = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &t1.id,
            NodeKind::Proposal,
            "Duplicate Title",
        ))
        .unwrap();
    let mut newer_locked_in = CreateNodeInput::new(
        &ws.id,
        &t1.id,
        NodeKind::Proposal,
        "  duplicate   title ",
    );
    newer_locked_in.human_locked = true;
    let newer_locked = store.create_node(newer_locked_in).unwrap();

    // upsert_auto_node MUST select the human-locked duplicate and return BlockedByHumanLock!
    match store
        .upsert_auto_node(AutoNodeInput::new(
            &ws.id,
            &t1.id,
            NodeKind::Proposal,
            "DUPLICATE TITLE",
            "Should be blocked",
        ))
        .unwrap()
    {
        AutoUpsertResult::BlockedByHumanLock { existing_node, .. } => {
            assert_eq!(existing_node.id, newer_locked.id);
        }
        other => panic!("expected BlockedByHumanLock, got {other:?}"),
    }

    // Explicit `input.id` belonging to another topic MUST be rejected with InvalidInput.
    let n_in_t2 = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &t2.id,
            NodeKind::Proposal,
            "Topic 2 Node",
        ))
        .unwrap();
    let mut cross_topic = AutoNodeInput::new(
        &ws.id,
        &t1.id,
        NodeKind::Proposal,
        "Attempt hijack",
        "detail",
    );
    cross_topic.id = Some(n_in_t2.id.clone());
    assert!(matches!(
        store.upsert_auto_node(cross_topic),
        Err(GraftError::InvalidInput(_))
    ));

    // Spoofing VerdictBy::Human in upsert_auto_node MUST be rejected.
    let mut spoof = AutoNodeInput::new(&ws.id, &t1.id, NodeKind::Premise, "Spoof", "detail");
    spoof.verdict_by = VerdictBy::Human;
    assert!(matches!(
        store.upsert_auto_node(spoof),
        Err(GraftError::InvalidInput(_))
    ));
}

#[test]
fn test_revoking_existing_global_redline_bumps_active_topics_and_clears_enforcement() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace("/tmp/graft-revoke-rl", None).unwrap();
    let t_home = store.create_topic(&ws.id, "Home Topic", "", true).unwrap();
    let t_peer = store.create_topic(&ws.id, "Peer Active Topic", "", false).unwrap();
    let t_arch = store.create_topic(&ws.id, "Archived Topic", "", false).unwrap();
    store.archive_topic(&t_arch.id).unwrap();

    let mut gr_in = CreateNodeInput::new(
        &ws.id,
        &t_home.id,
        NodeKind::RedLine,
        "Forbid WebSockets in companion app",
    );
    gr_in.detail = "Avoid WebSockets transport".to_string();
    gr_in.status = NodeStatus::Accepted;
    gr_in.is_global_redline = true;
    gr_in.human_locked = true;
    let gr = store.create_node(gr_in).unwrap();

    let rev_home_before = store.get_topic(&t_home.id).unwrap().revision;
    let rev_peer_before = store.get_topic(&t_peer.id).unwrap().revision;
    let rev_arch_before = store.get_topic(&t_arch.id).unwrap().revision;

    // Revoke (reject) the existing global RedLine without promoting another.
    let out = store
        .reject_node(
            &gr.id,
            "Requirements changed: WebSockets are now permitted",
            VerdictBy::Human,
            false,
        )
        .unwrap();

    // Both active topics MUST bump revision; archived topic unchanged.
    assert_eq!(store.get_topic(&t_home.id).unwrap().revision, rev_home_before + 1);
    assert_eq!(store.get_topic(&t_peer.id).unwrap().revision, rev_peer_before + 1);
    assert_eq!(store.get_topic(&t_arch.id).unwrap().revision, rev_arch_before);
    assert!(out.bumped_topic_ids.contains(&t_home.id));
    assert!(out.bumped_topic_ids.contains(&t_peer.id));
    assert!(store.list_global_redlines(&ws.id).unwrap().is_empty());

    // Neither home topic nor peer topic should enforce the revoked RedLine or label it [GLOBAL RED-LINE].
    let brief_home = store.compile_brief(&ws.id, &t_home.id, None, 1_500).unwrap();
    let brief_peer = store.compile_brief(&ws.id, &t_peer.id, None, 1_500).unwrap();
    assert!(!brief_home.rendered_markdown.contains("[GLOBAL RED-LINE]"));
    assert!(!brief_home.rendered_markdown.contains("Forbid WebSockets"));
    assert!(!brief_peer.rendered_markdown.contains("[GLOBAL RED-LINE]"));

    assert!(store
        .check_redlines(&ws.id, Some(&t_home.id), "Add WebSockets transport", 5)
        .unwrap()
        .is_empty());
    assert!(store
        .check_redlines(&ws.id, Some(&t_peer.id), "Add WebSockets transport", 5)
        .unwrap()
        .is_empty());
}

// =============================================================================
// Round 2 Cold-Audit Regression Tests
// =============================================================================

#[cfg(unix)]
#[test]
fn test_export_to_project_refuses_symlinks_and_invalid_targets() {
    use std::os::unix::fs::symlink;

    let store = GraftStore::open_in_memory().unwrap();
    let dir = TempDir::new("export-sec");
    let repo = dir.path().join("repo");
    fs::create_dir_all(&repo).unwrap();
    let ws = store.get_or_create_workspace(&repo, Some("SecRepo")).unwrap();
    let topic = store.create_topic(&ws.id, "Sec", "", true).unwrap();
    store
        .create_node(CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Goal, "Safe export"))
        .unwrap();

    // 1. Empty, whitespace, nonexistent, or non-dir targets must be rejected.
    assert!(matches!(
        store.export_to_project(&ws.id, &topic.id, ""),
        Err(GraftError::InvalidInput(_))
    ));
    assert!(matches!(
        store.export_to_project(&ws.id, &topic.id, "   "),
        Err(GraftError::InvalidInput(_))
    ));
    assert!(matches!(
        store.export_to_project(&ws.id, &topic.id, dir.path().join("does-not-exist")),
        Err(GraftError::InvalidInput(_))
    ));
    let regular_file = dir.path().join("not_a_dir.txt");
    fs::write(&regular_file, "hello").unwrap();
    assert!(matches!(
        store.export_to_project(&ws.id, &topic.id, &regular_file),
        Err(GraftError::InvalidInput(_))
    ));

    // 2. Symlinked `.graft/graph.json -> ../outside_secret.txt` refuses export without writing BRIEF.md or secret.
    let outside_secret = dir.path().join("outside_secret.txt");
    fs::write(&outside_secret, "TOP SECRET").unwrap();
    let dot_graft = repo.join(".graft");
    fs::create_dir_all(&dot_graft).unwrap();
    symlink(&outside_secret, dot_graft.join("graph.json")).unwrap();

    assert!(matches!(
        store.export_to_project(&ws.id, &topic.id, &repo),
        Err(GraftError::InvalidInput(_))
    ));
    assert_eq!(fs::read_to_string(&outside_secret).unwrap(), "TOP SECRET");
    assert!(
        !dot_graft.join("BRIEF.md").exists(),
        "must not partially write BRIEF.md when graph.json is a symlink"
    );

    // 3. Symlinked `.graft/BRIEF.md -> ../outside_secret.txt` also refused.
    fs::remove_file(dot_graft.join("graph.json")).unwrap();
    symlink(&outside_secret, dot_graft.join("BRIEF.md")).unwrap();
    assert!(matches!(
        store.export_to_project(&ws.id, &topic.id, &repo),
        Err(GraftError::InvalidInput(_))
    ));
    assert_eq!(fs::read_to_string(&outside_secret).unwrap(), "TOP SECRET");

    // 4. Symlinked `.graft -> ../outside_dir` refused.
    fs::remove_dir_all(&dot_graft).unwrap();
    let outside_dir = dir.path().join("outside_dir");
    fs::create_dir_all(&outside_dir).unwrap();
    symlink(&outside_dir, &dot_graft).unwrap();
    assert!(matches!(
        store.export_to_project(&ws.id, &topic.id, &repo),
        Err(GraftError::InvalidInput(_))
    ));
    assert_eq!(fs::read_dir(&outside_dir).unwrap().count(), 0);
}

#[test]
fn test_update_delete_and_auto_upsert_lock_and_stale_cascade_invariants() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace("/tmp/graft-inv-r2", None).unwrap();
    let topic = store.create_topic(&ws.id, "Invariants", "", true).unwrap();

    let unlocked = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Premise,
            "Base Premise",
        ))
        .unwrap();

    // Non-human actors CANNOT spoof human_locked = true or VerdictBy::Human via update_node.
    assert!(matches!(
        store.update_node(
            &unlocked.id,
            UpdateNodeInput {
                human_locked: Some(true),
                actor: Some(VerdictBy::Agent),
                ..Default::default()
            }
        ),
        Err(GraftError::InvalidInput(_))
    ));
    assert!(matches!(
        store.update_node(
            &unlocked.id,
            UpdateNodeInput {
                verdict_by: Some(Some(VerdictBy::Human)),
                actor: Some(VerdictBy::Auto),
                ..Default::default()
            }
        ),
        Err(GraftError::InvalidInput(_))
    ));

    // Dependent nodes: one unlocked, one human-locked.
    let mut dep_unlocked_in = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Proposal,
        "Unlocked Dependent",
    );
    dep_unlocked_in.status = NodeStatus::Accepted;
    let dep_unlocked = store.create_node(dep_unlocked_in).unwrap();

    let mut dep_locked_in = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Proposal,
        "Locked Dependent",
    );
    dep_locked_in.status = NodeStatus::Accepted;
    dep_locked_in.human_locked = true;
    let dep_locked = store.create_node(dep_locked_in).unwrap();

    store
        .create_edge(&topic.id, &dep_unlocked.id, &unlocked.id, EdgeKind::BasedOn)
        .unwrap();
    store
        .create_edge(&topic.id, &dep_locked.id, &unlocked.id, EdgeKind::BasedOn)
        .unwrap();

    // delete_node enforces human_locked for non-human actors.
    assert!(matches!(
        store.delete_node(&dep_locked.id, VerdictBy::Agent),
        Err(GraftError::HumanLocked { .. })
    ));
    assert!(store.get_node(&dep_locked.id).is_ok());

    // update_node transitioning unlocked -> Rejected cascades Stale to dep_unlocked,
    // while non-human actor preserves dep_locked!
    store
        .update_node(
            &unlocked.id,
            UpdateNodeInput {
                status: Some(NodeStatus::Rejected),
                actor: Some(VerdictBy::Agent),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        store.get_node(&dep_unlocked.id).unwrap().status,
        NodeStatus::Stale
    );
    assert_eq!(
        store.get_node(&dep_locked.id).unwrap().status,
        NodeStatus::Accepted
    );

    // Same invariant via upsert_auto_node transitioning an unlocked node to Rejected.
    let base2 = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Premise,
            "Auto Rejectable Base",
        ))
        .unwrap();
    let mut child2_in = CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Proposal, "Child 2");
    child2_in.status = NodeStatus::Accepted;
    let child2 = store.create_node(child2_in).unwrap();
    store
        .create_edge(&topic.id, &child2.id, &base2.id, EdgeKind::BasedOn)
        .unwrap();

    let mut auto_rej = AutoNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Premise,
        "Auto Rejectable Base",
        "Auto marked rejected",
    );
    auto_rej.status = Some(NodeStatus::Rejected);
    store.upsert_auto_node(auto_rej).unwrap();
    assert_eq!(store.get_node(&child2.id).unwrap().status, NodeStatus::Stale);

    // Human can delete a human_locked node cleanly.
    assert!(store.delete_node(&dep_locked.id, VerdictBy::Human).unwrap());
    assert!(matches!(
        store.get_node(&dep_locked.id),
        Err(GraftError::NotFound { .. })
    ));
}

#[test]
fn test_check_redlines_no_false_positives_on_do_not_and_cjk_prohibition_prefixes() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace("/tmp/graft-fp-check", None).unwrap();
    let topic = store.create_topic(&ws.id, "Precision Check", "", true).unwrap();

    // Promote an English global redline (auto-synthesizes `"Do not: ..."` prefix).
    let prop = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Proposal,
            "Rewrite user custom provider",
        ))
        .unwrap();
    let out = store
        .reject_node(
            &prop.id,
            "Isolate via profiles.graft instead",
            VerdictBy::Human,
            true,
        )
        .unwrap();
    let en_rl = out.global_redline.unwrap();
    assert!(en_rl.title.starts_with("Do not: "));

    // Create a CJK global redline with `"不要"` prefix.
    let mut zh_rl_in = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::RedLine,
        "不要修改用户主目录默认设置",
    );
    zh_rl_in.detail = "禁止覆盖原有环境变量脚本".to_string();
    zh_rl_in.status = NodeStatus::Accepted;
    zh_rl_in.is_global_redline = true;
    let zh_rl = store.create_node(zh_rl_in).unwrap();

    // Unrelated proposals containing `"do"`, `"not"`, `"avoid"`, `"禁止"`, `"不要"` MUST NOT false-match!
    for benign in [
        "Ensure the sidebar animation does not flicker during resize",
        "Do refactor button padding and spacing",
        "Never avoid clean typography",
        "避免动画卡顿，不要让窗口闪烁，禁止掉帧",
    ] {
        let hits = store
            .check_redlines(&ws.id, Some(&topic.id), benign, 10)
            .unwrap();
        assert!(
            hits.is_empty(),
            "benign proposal `{benign}` falsely matched redlines: {hits:?}"
        );
    }

    // Real matching proposals still hit accurately.
    let real_en = store
        .check_redlines(
            &ws.id,
            Some(&topic.id),
            "Directly rewrite custom provider config",
            5,
        )
        .unwrap();
    assert!(real_en.iter().any(|m| m.node.id == en_rl.id));

    let real_zh = store
        .check_redlines(&ws.id, Some(&topic.id), "修改默认设置", 5)
        .unwrap();
    assert!(real_zh.iter().any(|m| m.node.id == zh_rl.id));
}

#[test]
fn test_canonicalize_workspace_path_parent_dir_and_empty_rejection() {
    let dir = TempDir::new("canon-dotdot");
    let real_sub = dir.path().join("real_sub");
    fs::create_dir_all(&real_sub).unwrap();

    let expected_root = fs::canonicalize(dir.path()).unwrap();
    let expected_sub = fs::canonicalize(&real_sub).unwrap();

    assert_eq!(
        graft_core::canonicalize_workspace_path(dir.path().join("nonexistent").join("..")),
        expected_root
    );
    assert_eq!(
        graft_core::canonicalize_workspace_path(
            dir.path().join("nonexistent").join("..").join("real_sub")
        ),
        expected_sub
    );
    assert_eq!(
        graft_core::canonicalize_workspace_path(
            dir.path()
                .join("nonexistent")
                .join("..")
                .join("still_missing")
        ),
        expected_root.join("still_missing")
    );

    let store = GraftStore::open_in_memory().unwrap();
    assert!(matches!(
        store.get_or_create_workspace("", None),
        Err(GraftError::InvalidInput(_))
    ));
    assert!(matches!(
        store.get_or_create_workspace("   ", None),
        Err(GraftError::InvalidInput(_))
    ));
    assert_eq!(store.find_workspace_by_path("").unwrap(), None);
    assert_eq!(store.find_workspace_for_path("").unwrap(), None);
}

#[test]
fn test_global_redline_dedup_upgrades_proposed_status_and_blocks_invalid_redline_promote_and_self_loops() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace("/tmp/graft-rl-upgrade", None).unwrap();
    let t1 = store.create_topic(&ws.id, "T1", "", true).unwrap();
    let t2 = store.create_topic(&ws.id, "T2", "", false).unwrap();

    // Existing global RedLine starts as `Proposed` and unlocked.
    let mut existing_rl_in = CreateNodeInput::new(
        &ws.id,
        &t1.id,
        NodeKind::RedLine,
        "Do not: Mutate default provider",
    );
    existing_rl_in.detail = "Keep provider isolated".to_string();
    existing_rl_in.status = NodeStatus::Proposed;
    existing_rl_in.is_global_redline = true;
    let existing_rl = store.create_node(existing_rl_in).unwrap();
    assert_eq!(existing_rl.status, NodeStatus::Proposed);

    let prop = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &t1.id,
            NodeKind::Proposal,
            "Mutate default provider",
        ))
        .unwrap();

    let rev_t2_before = store.get_topic(&t2.id).unwrap().revision;
    let out = store
        .reject_node(&prop.id, "Keep provider isolated", VerdictBy::Human, true)
        .unwrap();
    assert!(!out.global_redline_created);
    let deduped = out.global_redline.unwrap();
    assert_eq!(deduped.id, existing_rl.id);
    assert_eq!(deduped.status, NodeStatus::Accepted);
    assert!(deduped.human_locked);
    // Active peer topic MUST bump revision because global redline status/lock changed!
    assert_eq!(store.get_topic(&t2.id).unwrap().revision, rev_t2_before + 1);

    // Rejecting a RedLine with promote_global_redline = true MUST be rejected.
    assert!(matches!(
        store.reject_node(&existing_rl.id, "allow now", VerdictBy::Human, true),
        Err(GraftError::InvalidInput(_))
    ));

    // Self-loops on non-DAG edge kinds MUST be rejected.
    for kind in [EdgeKind::Refutes, EdgeKind::Supersedes, EdgeKind::Blocks] {
        assert!(matches!(
            store.create_edge(&t1.id, &prop.id, &prop.id, kind),
            Err(GraftError::InvalidInput(_))
        ));
    }
}

#[test]
fn test_compile_brief_primary_goal_priority_and_long_anchor_retention() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace("/tmp/graft-goal-retry", Some("G")).unwrap();
    let topic = store.create_topic(&ws.id, "T", "", true).unwrap();

    // Primary human-locked goal (verbose) + tiny secondary proposed goal "Sub".
    let mut g1 = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Goal,
        "Primary Human Locked Objective With Very Detailed Architectural Specification",
    );
    g1.status = NodeStatus::Accepted;
    g1.human_locked = true;
    store.create_node(g1).unwrap();

    let g2 = CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Goal, "Sub");
    store.create_node(g2).unwrap();

    // At tight budgets (15, 25, 40), primary Goal #1 must NEVER be skipped in favor of secondary "Sub".
    for b in [15_usize, 25, 40] {
        let tight = store.compile_brief(&ws.id, &topic.id, None, b).unwrap();
        assert!(tight.estimated_tokens <= b);
        if tight.rendered_markdown.contains("## [GOAL]") {
            assert!(
                tight.rendered_markdown.contains("Primary"),
                "budget={b}: secondary goal emitted without primary goal: {}",
                tight.rendered_markdown
            );
        }
    }

    // Accepted human-locked premise with a 550-char file anchor MUST survive budget = 150!
    let mut acc = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Premise,
        "Critical Accepted Premise",
    );
    acc.status = NodeStatus::Accepted;
    acc.human_locked = true;
    acc.file_anchors = vec![format!("crates/{}/lib.rs", "deep_nested_segment/".repeat(28))];
    store.create_node(acc).unwrap();

    let brief = store.compile_brief(&ws.id, &topic.id, None, 150).unwrap();
    assert!(brief.estimated_tokens <= 150);
    assert!(
        brief.rendered_markdown.contains("Critical Accepted Premise"),
        "long anchor caused accepted premise to be dropped: {}",
        brief.rendered_markdown
    );
}

#[test]
fn test_config_bridge_trimming_openai_origin_preview_parity_and_raw_bytes_restore() {
    let dir = TempDir::new("bridge-r2");

    // 1. Trimmed CodexProfileOptions in both preview and register.
    let codex_cfg = dir.path().join("config.toml");
    fs::write(&codex_cfg, "model_provider = \"openai\"\n").unwrap();
    let messy_opts = CodexProfileOptions {
        wire_api: Some("  responses  ".to_string()),
        env_key: Some("  MY_API_KEY  ".to_string()),
        model: Some("  gpt-5.4  ".to_string()),
    };
    let prev = preview_codex_graft_profile_at(&codex_cfg, 7788, &messy_opts).unwrap();
    assert!(prev.snippet.contains("wire_api = \"responses\""));
    assert!(prev.snippet.contains("env_key = \"MY_API_KEY\""));
    assert!(prev.snippet.contains("model = \"gpt-5.4\""));

    let reg = register_codex_graft_profile_at(&codex_cfg, 7788, &messy_opts).unwrap();
    assert!(reg.changed);
    let parsed: toml_edit::DocumentMut = fs::read_to_string(&codex_cfg).unwrap().parse().unwrap();
    assert_eq!(
        parsed["model_providers"]["graft_sawtooth"]["wire_api"].as_str(),
        Some("responses")
    );
    assert_eq!(
        parsed["model_providers"]["graft_sawtooth"]["env_key"].as_str(),
        Some("MY_API_KEY")
    );
    assert_eq!(parsed["profiles"]["graft"]["model"].as_str(), Some("gpt-5.4"));

    // 2. Exact OpenAI origin check: spoofed prefix domain MUST be flagged `is_custom = true`.
    let evil_cfg = dir.path().join("evil.toml");
    fs::write(
        &evil_cfg,
        r#"
model_provider = "openai"

[model_providers.openai]
base_url = "https://api.openai.com.evil.example/v1"
wire_api = "responses"
"#,
    )
    .unwrap();
    let evil_up = detect_codex_upstream(&evil_cfg).unwrap();
    assert!(evil_up.is_custom);

    // 3. Preview/register validation parity.
    let arr_json = dir.path().join("arr.json");
    fs::write(&arr_json, "[]").unwrap();
    assert!(preview_antigravity_mcp_at(&arr_json, "graft-mcp", &[]).is_err());

    let bad_servers = dir.path().join("bad_servers.json");
    fs::write(&bad_servers, r#"{"mcpServers": 123}"#).unwrap();
    assert!(preview_claude_mcp_at(&bad_servers, "graft-mcp", &[]).is_err());
    assert!(preview_claude_mcp_at(&dir.path().join("missing.json"), "   ", &[]).is_err());
    assert!(preview_codex_mcp_at(&codex_cfg, "   ", &[]).is_err());
    assert!(preview_codex_graft_profile_at(&codex_cfg, 0, &CodexProfileOptions::default()).is_err());

    // 4. restore_backup preserves raw non-UTF-8 bytes faithfully.
    let raw_bak = dir.path().join("raw.bak");
    let raw_target = dir.path().join("raw.bin");
    let raw_bytes: &[u8] = &[0xFF, 0xFE, 0x00, 0x42, 0x80];
    fs::write(&raw_bak, raw_bytes).unwrap();
    restore_backup(&raw_bak, &raw_target).unwrap();
    assert_eq!(fs::read(&raw_target).unwrap(), raw_bytes);
}

#[test]
fn test_input_validation_whitespace_id_bump_topic_check_and_limit_bounds() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws1 = store.get_or_create_workspace("/tmp/graft-val-1", None).unwrap();
    let ws2 = store.get_or_create_workspace("/tmp/graft-val-2", None).unwrap();
    let t1 = store.create_topic(&ws1.id, "T1", "", true).unwrap();
    let t2 = store.create_topic(&ws2.id, "T2", "", true).unwrap();

    // Whitespace explicit node IDs rejected in both create_node and upsert_auto_node.
    let mut bad_create = CreateNodeInput::new(&ws1.id, &t1.id, NodeKind::Proposal, "Title");
    bad_create.id = Some("   ".to_string());
    assert!(matches!(
        store.create_node(bad_create),
        Err(GraftError::InvalidInput(_))
    ));

    let mut bad_auto = AutoNodeInput::new(&ws1.id, &t1.id, NodeKind::Proposal, "Title", "");
    bad_auto.id = Some("\t\n".to_string());
    assert!(matches!(
        store.upsert_auto_node(bad_auto),
        Err(GraftError::InvalidInput(_))
    ));

    // bump_active_topics_revision validates `always_include_topic_id`.
    assert!(matches!(
        store.bump_active_topics_revision(&ws1.id, Some("nonexistent-topic")),
        Err(GraftError::NotFound { .. })
    ));
    assert!(matches!(
        store.bump_active_topics_revision(&ws1.id, Some(&t2.id)),
        Err(GraftError::InvalidInput(_))
    ));

    // Huge `usize::MAX` limits clamp safely without wrapping negative in SQLite.
    store
        .create_node(CreateNodeInput::new(
            &ws1.id,
            &t1.id,
            NodeKind::Premise,
            "Searchable Limit Test",
        ))
        .unwrap();
    let found = store
        .search_nodes(&ws1.id, Some(&t1.id), "Searchable", usize::MAX)
        .unwrap();
    assert_eq!(found.len(), 1);

    let sessions = store.list_sessions(Some(&ws1.id), false, usize::MAX).unwrap();
    assert!(sessions.is_empty());
}

// =============================================================================
// Round 3 Cold-Audit Regression Tests
// =============================================================================

#[test]
fn test_compile_brief_huge_budgets_no_arithmetic_overflow() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace("/tmp/graft-huge-budget", Some("Graft")).unwrap();
    let topic = store.create_topic(&ws.id, "Huge Budget", "Overflow check", true).unwrap();

    let mut goal = CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Goal, "No overflow on usize::MAX");
    goal.status = NodeStatus::Accepted;
    goal.human_locked = true;
    store.create_node(goal).unwrap();

    let mut rl = CreateNodeInput::new(&ws.id, &topic.id, NodeKind::RedLine, "Avoid integer overflow");
    rl.status = NodeStatus::Accepted;
    rl.is_global_redline = true;
    rl.human_locked = true;
    store.create_node(rl).unwrap();

    for budget in [usize::MAX, usize::MAX / 30 + 1, usize::MAX / 60 + 1] {
        let brief = store.compile_brief(&ws.id, &topic.id, None, budget).unwrap();
        assert!(brief.estimated_tokens <= budget);
        assert_eq!(brief.truncated_count, 0);
        assert!(brief.rendered_markdown.contains("No overflow on usize::MAX"));
        assert!(brief.rendered_markdown.contains("Avoid integer overflow"));
    }
}

#[test]
fn test_failed_export_leaves_target_repo_completely_clean() {
    let store = GraftStore::open_in_memory().unwrap();
    let dir = TempDir::new("clean-failed-export");
    let clean_repo = dir.path().join("clean-repo");
    fs::create_dir_all(&clean_repo).unwrap();

    let ws1 = store.get_or_create_workspace(&clean_repo, Some("CleanRepo")).unwrap();
    let ws2 = store.get_or_create_workspace("/tmp/graft-other-ws", Some("Other")).unwrap();
    let other_topic = store.create_topic(&ws2.id, "Other Topic", "", true).unwrap();

    // Nonexistent topic must fail WITHOUT creating `<clean_repo>/.graft`.
    assert!(matches!(
        store.export_to_project(&ws1.id, "nonexistent-topic", &clean_repo),
        Err(GraftError::NotFound { .. })
    ));
    assert!(
        !clean_repo.join(".graft").exists(),
        "failed export with missing topic polluted repo with .graft/"
    );

    // Cross-workspace topic must fail WITHOUT creating `<clean_repo>/.graft`.
    assert!(matches!(
        store.export_to_project(&ws1.id, &other_topic.id, &clean_repo),
        Err(GraftError::InvalidInput(_))
    ));
    assert!(
        !clean_repo.join(".graft").exists(),
        "failed export with cross-workspace topic polluted repo with .graft/"
    );
}

// =============================================================================
// Feature 6A: Display Translation Layer (Schema v2) & Safe Auto-Node Cleanup
// =============================================================================

#[test]
fn test_schema_v1_to_v2_seamless_migration_preserves_existing_data() {
    let dir = TempDir::new("migrate-v1-v2");
    let db_path = dir.path().join("graft.db");
    let repo_dir = dir.path().join("legacy-repo");
    fs::create_dir_all(&repo_dir).unwrap();
    let canon_repo = fs::canonicalize(&repo_dir)
        .unwrap()
        .to_string_lossy()
        .to_string();

    // 1. Initialize an exact v1 database manually (without `node_translations`).
    {
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        conn.execute_batch(
            r#"
            PRAGMA foreign_keys = ON;
            CREATE TABLE schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            );
            CREATE TABLE workspaces (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                root_path TEXT NOT NULL UNIQUE,
                active_topic_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE topics (
                id TEXT PRIMARY KEY,
                workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                summary TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'active',
                revision INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE nodes (
                id TEXT PRIMARY KEY,
                workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                topic_id TEXT NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                detail TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'proposed',
                verdict_reason TEXT,
                verdict_by TEXT,
                is_global_redline INTEGER NOT NULL DEFAULT 0,
                human_locked INTEGER NOT NULL DEFAULT 0,
                source_tool TEXT,
                source_session_id TEXT,
                file_anchors_json TEXT NOT NULL DEFAULT '[]',
                confidence REAL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE edges (
                id TEXT PRIMARY KEY,
                topic_id TEXT NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
                from_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
                to_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
                kind TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(from_id, to_id, kind)
            );
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                workspace_id TEXT REFERENCES workspaces(id) ON DELETE SET NULL,
                topic_id TEXT REFERENCES topics(id) ON DELETE SET NULL,
                tool TEXT NOT NULL,
                external_session_id TEXT,
                log_path TEXT NOT NULL UNIQUE,
                cwd TEXT,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                cached_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                byte_offset INTEGER NOT NULL DEFAULT 0,
                line_cursor INTEGER NOT NULL DEFAULT 0,
                epoch INTEGER NOT NULL DEFAULT 0,
                is_active INTEGER NOT NULL DEFAULT 1,
                last_event_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE kv_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE nodes_fts USING fts5(
                title, detail, verdict_reason,
                content='nodes', content_rowid='rowid',
                tokenize='unicode61 remove_diacritics 2'
            );
            CREATE TRIGGER nodes_ai AFTER INSERT ON nodes BEGIN
                INSERT INTO nodes_fts(rowid, title, detail, verdict_reason)
                VALUES (new.rowid, new.title, new.detail, COALESCE(new.verdict_reason, ''));
            END;
            CREATE TRIGGER nodes_ad AFTER DELETE ON nodes BEGIN
                INSERT INTO nodes_fts(nodes_fts, rowid, title, detail, verdict_reason)
                VALUES ('delete', old.rowid, old.title, old.detail, COALESCE(old.verdict_reason, ''));
            END;
            CREATE TRIGGER nodes_au AFTER UPDATE ON nodes BEGIN
                INSERT INTO nodes_fts(nodes_fts, rowid, title, detail, verdict_reason)
                VALUES ('delete', old.rowid, old.title, old.detail, COALESCE(old.verdict_reason, ''));
                INSERT INTO nodes_fts(rowid, title, detail, verdict_reason)
                VALUES (new.rowid, new.title, new.detail, COALESCE(new.verdict_reason, ''));
            END;
            INSERT INTO schema_migrations (version, applied_at)
            VALUES (1, '2026-01-01T00:00:00.000000Z');
            "#,
        )
        .unwrap();

        conn.execute(
            "INSERT INTO workspaces (id, name, root_path, active_topic_id, created_at, updated_at)
             VALUES ('ws-1', 'legacy-repo', ?1, 'topic-1', '2026-01-01T00:00:00.000000Z', '2026-01-01T00:00:00.000000Z')",
            rusqlite::params![canon_repo],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO topics (id, workspace_id, title, summary, status, revision, created_at, updated_at)
             VALUES ('topic-1', 'ws-1', 'Legacy Topic', 'Pre-v2 data', 'active', 7, '2026-01-01T00:00:00.000000Z', '2026-01-01T00:00:00.000000Z')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO nodes (
                id, workspace_id, topic_id, kind, title, detail, status,
                verdict_reason, verdict_by, is_global_redline, human_locked,
                source_tool, source_session_id, file_anchors_json, confidence,
                created_at, updated_at
             ) VALUES (
                'node-1', 'ws-1', 'topic-1', 'goal', 'Zero repo pollution',
                'Keep all database files under ~/.graft', 'accepted',
                'Verified invariant', 'human', 0, 1,
                'codex', 'sess-1', '[\"crates/graft-core/src/db.rs\"]', 0.95,
                '2026-01-01T00:00:00.000000Z', '2026-01-01T00:00:00.000000Z'
             )",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO kv_settings (key, value, updated_at)
             VALUES ('display_lang', 'zh-CN', '2026-01-01T00:00:00.000000Z')",
            [],
        )
        .unwrap();

        let has_translations_before: bool = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'node_translations')",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert!(!has_translations_before);
    }

    // 2. Reopen with GraftStore::open — must upgrade seamlessly to v2 without losing any data.
    {
        let store = GraftStore::open(&db_path).expect("seamlessly migrate v1 -> v2");
        let ws = store.get_workspace("ws-1").unwrap();
        assert_eq!(ws.name, "legacy-repo");
        assert_eq!(ws.root_path, canon_repo);

        let topic = store.get_topic("topic-1").unwrap();
        assert_eq!(topic.title, "Legacy Topic");
        assert_eq!(topic.revision, 7);

        let node = store.get_node("node-1").unwrap();
        assert_eq!(node.title, "Zero repo pollution");
        assert!(node.human_locked);
        assert_eq!(store.get_setting("display_lang").unwrap().as_deref(), Some("zh-CN"));

        // FTS5 search still works on migrated v1 rows.
        let search = store
            .search_nodes("ws-1", Some("topic-1"), "pollution", 10)
            .unwrap();
        assert_eq!(search.len(), 1);
        assert_eq!(search[0].id, "node-1");

        // Can immediately persist and retrieve a translation for the migrated v1 node.
        let tr = store
            .upsert_node_translation(UpsertNodeTranslationInput {
                node_id: node.id.clone(),
                lang: "zh_CN.UTF-8".to_string(),
                source_hash: node.translation_source_hash(),
                title: "零仓库污染".to_string(),
                detail: "所有数据库文件仅保存在 ~/.graft 下".to_string(),
                verdict_reason: Some("已验证的不变量".to_string()),
            })
            .unwrap();
        assert_eq!(tr.lang, "zh-CN");
        assert_eq!(store.get_topic("topic-1").unwrap().revision, 7);
    }

    // 3. Inspect raw SQLite metadata and verify second reopen is cleanly idempotent.
    {
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        let max_version: i64 = conn
            .query_row("SELECT MAX(version) FROM schema_migrations", [], |r| r.get(0))
            .unwrap();
        assert_eq!(max_version, 2);

        let version_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM schema_migrations", [], |r| r.get(0))
            .unwrap();
        assert_eq!(version_count, 2);

        let has_index: bool = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'idx_node_translations_lang')",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert!(has_index);

        conn.execute("INSERT INTO nodes_fts(nodes_fts) VALUES('integrity-check')", [])
            .expect("FTS5 index healthy after v1 -> v2 migration");
    }

    let reopened = GraftStore::open(&db_path).unwrap();
    let fresh = reopened
        .list_translations_for_topic("topic-1", "zh-CN")
        .unwrap();
    assert_eq!(fresh.len(), 1);
    assert_eq!(fresh["node-1"].title, "零仓库污染");
}

#[test]
fn test_normalize_lang_code_and_translation_source_hash() {
    // Simplified Chinese canonicalization
    for raw in [
        "zh",
        "ZH",
        "zh-cn",
        "zh-CN",
        "zh_CN",
        "zh_CN.UTF-8",
        "zh_CN.utf8",
        "zh-Hans",
        "zh-Hans-CN",
        "zh_Hans_CN",
        "zh-SG",
        "zh-Hans-HK",
        "  zh_CN.UTF-8  ",
    ] {
        assert_eq!(normalize_lang_code(raw), "zh-CN", "input={raw:?}");
    }

    // Traditional Chinese canonicalization
    for raw in [
        "zh-TW",
        "zh_TW",
        "zh_TW.UTF-8",
        "zh-Hant",
        "zh-Hant-TW",
        "zh_Hant_TW",
        "zh-HK",
        "zh-Hant-HK",
        "zh-MO",
        "  zh-Hant  ",
    ] {
        assert_eq!(normalize_lang_code(raw), "zh-TW", "input={raw:?}");
    }

    // English canonicalization
    for raw in [
        "en",
        "EN",
        "en-US",
        "en_US",
        "en_US.UTF-8",
        "en-GB",
        "en_AU.UTF-8@euro",
        "  en-US ",
    ] {
        assert_eq!(normalize_lang_code(raw), "en", "input={raw:?}");
    }

    // Other BCP-47 / POSIX locales
    assert_eq!(normalize_lang_code("ja"), "ja");
    assert_eq!(normalize_lang_code("ja_JP.UTF-8"), "ja-JP");
    assert_eq!(normalize_lang_code("ko_kr"), "ko-KR");
    assert_eq!(normalize_lang_code("pt_br"), "pt-BR");
    assert_eq!(normalize_lang_code("fr_FR.UTF-8@euro"), "fr-FR");
    assert_eq!(normalize_lang_code("es-419"), "es-419");
    assert_eq!(normalize_lang_code("sr_cyrl_rs.UTF-8"), "sr-Cyrl-RS");

    // Idempotency
    for canonical in ["zh-CN", "zh-TW", "en", "ja-JP", "sr-Cyrl-RS"] {
        assert_eq!(normalize_lang_code(canonical), canonical);
    }

    // Empty, control characters, and malformed inputs rejected (`""`)
    for invalid in [
        "",
        "   ",
        "\n",
        "\t",
        "\r",
        "zh-CN\n",
        "zh\0CN",
        "en\r\n",
        "\x1b[31mzh",
        "zh\x7fCN",
        "zh CN",
        "zh/CN",
        "../zh",
        "zh;DROP",
        "zh--CN",
        "-zh",
        "zh-",
        "zh_",
        "en.",
        "en@",
        ".UTF-8",
        "@euro",
        "123",
        "a",
        "C",
        "POSIX",
        "toolonglang",
        "zh-123456789",
        "中文",
    ] {
        assert_eq!(normalize_lang_code(invalid), "", "expected rejection for {invalid:?}");
    }

    // Deterministic 32-hex-char 128-bit translation source hash
    let h1 = compute_translation_source_hash("Title", "Detail", Some("Reason"));
    let h2 = compute_translation_source_hash("Title", "Detail", Some("Reason"));
    assert_eq!(h1, h2);
    assert_eq!(h1.len(), 32);
    assert!(h1.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));

    // Single-char edit to any field invalidates hash
    assert_ne!(h1, compute_translation_source_hash("Title!", "Detail", Some("Reason")));
    assert_ne!(h1, compute_translation_source_hash("Title", "Detail!", Some("Reason")));
    assert_ne!(h1, compute_translation_source_hash("Title", "Detail", Some("Reason!")));
    assert_ne!(h1, compute_translation_source_hash("Title", "Detail", None));

    // Distinguishes None vs Some("") and prevents field-boundary concatenation collisions
    assert_ne!(
        compute_translation_source_hash("A", "B", None),
        compute_translation_source_hash("A", "B", Some(""))
    );
    assert_ne!(
        compute_translation_source_hash("ab", "c", None),
        compute_translation_source_hash("a", "bc", None)
    );
    assert_ne!(
        compute_translation_source_hash("a", "bc", None),
        compute_translation_source_hash("a", "b", Some("c"))
    );
}

#[test]
fn test_node_translations_crud_batch_invalidation_cascade_and_global_redline_visibility() {
    let dir = TempDir::new("i18n-crud");
    let db_path = dir.path().join("graft.db");
    let store = GraftStore::open(&db_path).unwrap();
    let ws = store
        .get_or_create_workspace(dir.path().join("repo"), Some("demo"))
        .unwrap();
    let topic_a = store.create_topic(&ws.id, "Topic A", "", true).unwrap();
    let topic_b = store.create_topic(&ws.id, "Topic B", "", false).unwrap();

    let mut n1_in = CreateNodeInput::new(
        &ws.id,
        &topic_a.id,
        NodeKind::Goal,
        "Keep brief compiler deterministic",
    );
    n1_in.detail = "No synchronous LLM calls during brief compilation".to_string();
    n1_in.verdict_reason = Some("Latency budget is 50ms".to_string());
    let n1 = store.create_node(n1_in).unwrap();

    let mut n2_in = CreateNodeInput::new(
        &ws.id,
        &topic_a.id,
        NodeKind::Proposal,
        "Cache translations in SQLite",
    );
    n2_in.detail = "Keyed by (node_id, lang)".to_string();
    let n2 = store.create_node(n2_in).unwrap();

    // Global active RedLine living in topic_a (must be visible from topic_b too!)
    let mut rl_in = CreateNodeInput::new(
        &ws.id,
        &topic_a.id,
        NodeKind::RedLine,
        "Never write state into target repo",
    );
    rl_in.detail = "Store everything in ~/.graft/graft.db".to_string();
    rl_in.status = NodeStatus::Accepted;
    rl_in.is_global_redline = true;
    rl_in.human_locked = true;
    let global_rl = store.create_node(rl_in).unwrap();

    // Revoked (Rejected) global RedLine in topic_a — must NOT leak into topic_b.
    let mut revoked_rl_in = CreateNodeInput::new(
        &ws.id,
        &topic_a.id,
        NodeKind::RedLine,
        "Deprecated temporary ban",
    );
    revoked_rl_in.status = NodeStatus::Rejected;
    revoked_rl_in.is_global_redline = true;
    let revoked_rl = store.create_node(revoked_rl_in).unwrap();

    let b_node = store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic_b.id,
            NodeKind::Premise,
            "Topic B premise",
        ))
        .unwrap();

    // 1. Validation checks on single upsert & listing
    assert!(matches!(
        store.upsert_node_translation(UpsertNodeTranslationInput {
            node_id: "   ".to_string(),
            lang: "zh-CN".to_string(),
            source_hash: "abc".to_string(),
            title: "标题".to_string(),
            detail: String::new(),
            verdict_reason: None,
        }),
        Err(GraftError::InvalidInput(_))
    ));
    assert!(matches!(
        store.upsert_node_translation(UpsertNodeTranslationInput {
            node_id: n1.id.clone(),
            lang: "zh\0CN".to_string(),
            source_hash: "abc".to_string(),
            title: "标题".to_string(),
            detail: String::new(),
            verdict_reason: None,
        }),
        Err(GraftError::InvalidInput(_))
    ));
    assert!(matches!(
        store.upsert_node_translation(UpsertNodeTranslationInput {
            node_id: n1.id.clone(),
            lang: "zh-CN".to_string(),
            source_hash: "  ".to_string(),
            title: "标题".to_string(),
            detail: String::new(),
            verdict_reason: None,
        }),
        Err(GraftError::InvalidInput(_))
    ));
    assert!(matches!(
        store.upsert_node_translation(UpsertNodeTranslationInput {
            node_id: n1.id.clone(),
            lang: "zh-CN".to_string(),
            source_hash: "abc".to_string(),
            title: "   ".to_string(),
            detail: String::new(),
            verdict_reason: None,
        }),
        Err(GraftError::InvalidInput(_))
    ));
    assert!(matches!(
        store.upsert_node_translation(UpsertNodeTranslationInput {
            node_id: "missing-node-id".to_string(),
            lang: "zh-CN".to_string(),
            source_hash: "abc".to_string(),
            title: "标题".to_string(),
            detail: String::new(),
            verdict_reason: None,
        }),
        Err(GraftError::NotFound { entity: "node", .. })
    ));
    assert!(matches!(
        store.list_translations_for_topic("missing-topic", "zh-CN"),
        Err(GraftError::NotFound { entity: "topic", .. })
    ));
    assert!(matches!(
        store.list_translations_for_topic(&topic_a.id, ""),
        Err(GraftError::InvalidInput(_))
    ));
    assert!(matches!(
        store.list_untranslated_nodes_for_topic(&topic_a.id, "en\n"),
        Err(GraftError::InvalidInput(_))
    ));

    // 2. Initially all nodes visible in topic_a (4, deduplicated) and topic_b (b_node + global_rl = 2) are untranslated.
    let unt_a0 = store
        .list_untranslated_nodes_for_topic(&topic_a.id, "zh_CN.UTF-8")
        .unwrap();
    assert_eq!(unt_a0.len(), 4);
    let unt_b0 = store
        .list_untranslated_nodes_for_topic(&topic_b.id, "zh-CN")
        .unwrap();
    let unt_b0_ids: Vec<&str> = unt_b0.iter().map(|n| n.id.as_str()).collect();
    assert_eq!(unt_b0_ids, vec![b_node.id.as_str(), global_rl.id.as_str()]);
    assert!(!unt_b0_ids.contains(&revoked_rl.id.as_str()));

    // 3. Single upsert normalizes lang, updates in place on conflict, and does NOT bump topic revision.
    let rev_a_before = store.get_topic(&topic_a.id).unwrap().revision;
    let t1 = store
        .upsert_node_translation(UpsertNodeTranslationInput {
            node_id: n1.id.clone(),
            lang: "zh_CN.UTF-8".to_string(),
            source_hash: n1.translation_source_hash(),
            title: "  保持简报编译器确定性  ".to_string(),
            detail: "  简报编译期间不调用同步 LLM  ".to_string(),
            verdict_reason: Some("  延迟预算为 50ms  ".to_string()),
        })
        .unwrap();
    assert_eq!(t1.lang, "zh-CN");
    assert_eq!(t1.title, "保持简报编译器确定性");
    assert_eq!(t1.detail, "简报编译期间不调用同步 LLM");
    assert_eq!(t1.verdict_reason.as_deref(), Some("延迟预算为 50ms"));
    assert_eq!(store.get_topic(&topic_a.id).unwrap().revision, rev_a_before);

    // Updating same (node_id, lang) via alias "zh-Hans-CN" overwrites cleanly.
    let t1_v2 = store
        .upsert_node_translation(UpsertNodeTranslationInput {
            node_id: n1.id.clone(),
            lang: "zh-Hans-CN".to_string(),
            source_hash: n1.translation_source_hash(),
            title: "保持简报编译器完全确定性".to_string(),
            detail: "编译期间禁止同步 LLM 调用".to_string(),
            verdict_reason: Some("延迟预算 50ms".to_string()),
        })
        .unwrap();
    assert_eq!(t1_v2.lang, "zh-CN");
    assert_eq!(t1_v2.title, "保持简报编译器完全确定性");

    // 4. Atomic batch upsert: invalid entry fails the whole batch without partial writes.
    assert!(matches!(
        store.upsert_node_translations_batch(vec![
            UpsertNodeTranslationInput {
                node_id: n2.id.clone(),
                lang: "zh-CN".to_string(),
                source_hash: n2.translation_source_hash(),
                title: "在 SQLite 中缓存翻译".to_string(),
                detail: "按 (node_id, lang) 作为主键".to_string(),
                verdict_reason: None,
            },
            UpsertNodeTranslationInput {
                node_id: global_rl.id.clone(),
                lang: "".to_string(), // invalid!
                source_hash: global_rl.translation_source_hash(),
                title: "严禁向目标仓库写入状态".to_string(),
                detail: String::new(),
                verdict_reason: None,
            },
        ]),
        Err(GraftError::InvalidInput(_))
    ));
    assert!(!store
        .list_translations_for_topic(&topic_a.id, "zh-CN")
        .unwrap()
        .contains_key(&n2.id));

    // Empty batch returns 0.
    assert_eq!(store.upsert_node_translations_batch(Vec::new()).unwrap(), 0);

    // Valid batch skips missing nodes gracefully and returns exact distinct upserted count.
    let batch_count = store
        .upsert_node_translations_batch(vec![
            UpsertNodeTranslationInput {
                node_id: n2.id.clone(),
                lang: "zh-CN".to_string(),
                source_hash: n2.translation_source_hash(),
                title: "在 SQLite 中缓存翻译".to_string(),
                detail: "按 (node_id, lang) 作为主键".to_string(),
                verdict_reason: Some("   ".to_string()),
            },
            UpsertNodeTranslationInput {
                node_id: "ghost-deleted-node".to_string(),
                lang: "zh-CN".to_string(),
                source_hash: "00000000000000000000000000000000".to_string(),
                title: "幽灵节点".to_string(),
                detail: String::new(),
                verdict_reason: None,
            },
            UpsertNodeTranslationInput {
                node_id: global_rl.id.clone(),
                lang: "zh".to_string(),
                source_hash: global_rl.translation_source_hash(),
                title: "严禁向目标仓库写入状态".to_string(),
                detail: "所有状态统一存于 ~/.graft/graft.db".to_string(),
                verdict_reason: None,
            },
            // Duplicate key alias in same batch updates cleanly without inflating count.
            UpsertNodeTranslationInput {
                node_id: global_rl.id.clone(),
                lang: "zh_CN.UTF-8".to_string(),
                source_hash: global_rl.translation_source_hash(),
                title: "禁止向目标仓库写入任何状态".to_string(),
                detail: "所有状态统一存于 ~/.graft/graft.db".to_string(),
                verdict_reason: None,
            },
            // Also translate revoked_rl in topic_a to verify it does NOT appear in topic_b.
            UpsertNodeTranslationInput {
                node_id: revoked_rl.id.clone(),
                lang: "zh-CN".to_string(),
                source_hash: revoked_rl.translation_source_hash(),
                title: "已废弃的临时禁令".to_string(),
                detail: String::new(),
                verdict_reason: None,
            },
        ])
        .unwrap();
    assert_eq!(batch_count, 3);

    // 5. Cross-topic global RedLine visibility in topic_b!
    let map_b = store
        .list_translations_for_topic(&topic_b.id, "zh-Hans-CN")
        .unwrap();
    assert_eq!(map_b.len(), 1);
    assert_eq!(map_b[&global_rl.id].title, "禁止向目标仓库写入任何状态");
    assert!(!map_b.contains_key(&revoked_rl.id));

    let unt_b1 = store
        .list_untranslated_nodes_for_topic(&topic_b.id, "zh-CN")
        .unwrap();
    assert_eq!(unt_b1.len(), 1);
    assert_eq!(unt_b1[0].id, b_node.id);

    // Whitespace-only verdict_reason normalized to None on n2.
    let map_a = store
        .list_translations_for_topic(&topic_a.id, "zh-CN")
        .unwrap();
    assert_eq!(map_a.len(), 4);
    assert_eq!(map_a[&n2.id].verdict_reason, None);
    assert!(store
        .list_untranslated_nodes_for_topic(&topic_a.id, "zh-CN")
        .unwrap()
        .is_empty());

    // Different language ("ja-JP") has no translations yet.
    assert!(store
        .list_translations_for_topic(&topic_a.id, "ja-JP")
        .unwrap()
        .is_empty());
    assert_eq!(
        store
            .list_untranslated_nodes_for_topic(&topic_a.id, "ja-JP")
            .unwrap()
            .len(),
        4
    );

    // 6. Automatic source_hash invalidation on title / detail / verdict_reason edits!
    // Pure status update (no text change) keeps translation fresh.
    store
        .update_node(
            &n1.id,
            UpdateNodeInput {
                status: Some(NodeStatus::Accepted),
                actor: Some(VerdictBy::Human),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(store
        .list_translations_for_topic(&topic_a.id, "zh-CN")
        .unwrap()
        .contains_key(&n1.id));

    // Edit `title` -> n1 translation immediately becomes stale & excluded.
    let n1_after_title = store
        .update_node(
            &n1.id,
            UpdateNodeInput {
                title: Some("Keep brief compiler strictly deterministic".to_string()),
                actor: Some(VerdictBy::Human),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(!store
        .list_translations_for_topic(&topic_a.id, "zh-CN")
        .unwrap()
        .contains_key(&n1.id));
    let unt_after_title = store
        .list_untranslated_nodes_for_topic(&topic_a.id, "zh-CN")
        .unwrap();
    assert_eq!(unt_after_title.len(), 1);
    assert_eq!(unt_after_title[0].id, n1.id);

    // Re-translate with updated source_hash -> fresh again.
    store
        .upsert_node_translation(UpsertNodeTranslationInput {
            node_id: n1.id.clone(),
            lang: "zh-CN".to_string(),
            source_hash: n1_after_title.translation_source_hash(),
            title: "保持简报编译器严格确定性".to_string(),
            detail: "编译期间禁止同步 LLM 调用".to_string(),
            verdict_reason: Some("延迟预算 50ms".to_string()),
        })
        .unwrap();
    assert!(store
        .list_translations_for_topic(&topic_a.id, "zh-CN")
        .unwrap()
        .contains_key(&n1.id));

    // Edit `detail` -> invalidated automatically.
    let n1_after_detail = store
        .update_node(
            &n1.id,
            UpdateNodeInput {
                detail: Some("Pure Rust deterministic rendering under 50ms".to_string()),
                actor: Some(VerdictBy::Human),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(!store
        .list_translations_for_topic(&topic_a.id, "zh-CN")
        .unwrap()
        .contains_key(&n1.id));

    // Re-translate then clear `verdict_reason` -> invalidated automatically!
    store
        .upsert_node_translation(UpsertNodeTranslationInput {
            node_id: n1.id.clone(),
            lang: "zh-CN".to_string(),
            source_hash: n1_after_detail.translation_source_hash(),
            title: "保持简报编译器严格确定性".to_string(),
            detail: "纯 Rust 50ms 内确定性渲染".to_string(),
            verdict_reason: Some("延迟预算 50ms".to_string()),
        })
        .unwrap();
    assert!(store
        .list_translations_for_topic(&topic_a.id, "zh-CN")
        .unwrap()
        .contains_key(&n1.id));

    store
        .update_node(
            &n1.id,
            UpdateNodeInput {
                verdict_reason: Some(None),
                actor: Some(VerdictBy::Human),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(!store
        .list_translations_for_topic(&topic_a.id, "zh-CN")
        .unwrap()
        .contains_key(&n1.id));

    // 7. FK ON DELETE CASCADE removes translations when a node is deleted.
    assert!(store.delete_node(&n2.id, VerdictBy::Human).unwrap());
    let conn = rusqlite::Connection::open(&db_path).unwrap();
    let remaining_n2_tr: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM node_translations WHERE node_id = ?1",
            rusqlite::params![n2.id],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(remaining_n2_tr, 0);
}

#[test]
fn test_clear_topic_auto_nodes_preserves_human_locked_and_global_redlines() {
    let dir = TempDir::new("clear-auto");
    let db_path = dir.path().join("graft.db");
    let store = GraftStore::open(&db_path).unwrap();
    let ws = store
        .get_or_create_workspace(dir.path().join("repo"), Some("clear-test"))
        .unwrap();
    let topic_a = store.create_topic(&ws.id, "Topic A", "", true).unwrap();
    let topic_b = store.create_topic(&ws.id, "Topic B", "", false).unwrap();

    // Missing topic returns NotFound.
    assert!(matches!(
        store.clear_topic_auto_nodes("nonexistent-topic"),
        Err(GraftError::NotFound { entity: "topic", .. })
    ));

    // Empty topic: deleted=0, preserved=0, revision unchanged.
    let empty_rev = store.get_topic(&topic_a.id).unwrap().revision;
    let empty_out = store.clear_topic_auto_nodes(&topic_a.id).unwrap();
    assert_eq!(
        empty_out,
        ClearAutoNodesOutcome {
            topic_id: topic_a.id.clone(),
            deleted_count: 0,
            preserved_human_locked_count: 0,
            new_revision: empty_rev,
        }
    );

    // Populate topic_a with:
    // - 2 unlocked auto nodes (should be DELETED)
    let auto1 = match store
        .upsert_auto_node(AutoNodeInput::new(
            &ws.id,
            &topic_a.id,
            NodeKind::Proposal,
            "Auto Proposal 1",
            "Extracted from transcript",
        ))
        .unwrap()
    {
        AutoUpsertResult::Created { node, .. } => node,
        other => panic!("expected Created, got {other:?}"),
    };
    let auto2 = match store
        .upsert_auto_node(AutoNodeInput::new(
            &ws.id,
            &topic_a.id,
            NodeKind::Premise,
            "Auto Premise 2",
            "Extracted premise",
        ))
        .unwrap()
    {
        AutoUpsertResult::Created { node, .. } => node,
        other => panic!("expected Created, got {other:?}"),
    };

    // - 2 human-locked regular nodes (should be PRESERVED)
    let mut locked_goal_in =
        CreateNodeInput::new(&ws.id, &topic_a.id, NodeKind::Goal, "Human Locked Goal");
    locked_goal_in.status = NodeStatus::Accepted;
    locked_goal_in.verdict_by = Some(VerdictBy::Human);
    locked_goal_in.human_locked = true;
    let locked_goal = store.create_node(locked_goal_in).unwrap();

    let mut locked_prop_in = CreateNodeInput::new(
        &ws.id,
        &topic_a.id,
        NodeKind::Proposal,
        "Human Locked Proposal",
    );
    locked_prop_in.status = NodeStatus::Accepted;
    locked_prop_in.verdict_by = Some(VerdictBy::Human);
    locked_prop_in.human_locked = true;
    let locked_prop = store.create_node(locked_prop_in).unwrap();

    // - 1 human-locked global RedLine (should be PRESERVED, counted in human_locked)
    let mut locked_global_rl_in = CreateNodeInput::new(
        &ws.id,
        &topic_a.id,
        NodeKind::RedLine,
        "Locked Global RedLine",
    );
    locked_global_rl_in.status = NodeStatus::Accepted;
    locked_global_rl_in.verdict_by = Some(VerdictBy::Human);
    locked_global_rl_in.human_locked = true;
    locked_global_rl_in.is_global_redline = true;
    let locked_global_rl = store.create_node(locked_global_rl_in).unwrap();

    // - 1 unlocked global RedLine (should be PRESERVED because is_global_redline == true!)
    let mut unlocked_global_rl_in = CreateNodeInput::new(
        &ws.id,
        &topic_a.id,
        NodeKind::RedLine,
        "Unlocked Global RedLine",
    );
    unlocked_global_rl_in.status = NodeStatus::Proposed;
    unlocked_global_rl_in.is_global_redline = true;
    unlocked_global_rl_in.human_locked = false;
    let unlocked_global_rl = store.create_node(unlocked_global_rl_in).unwrap();

    // Edges: one between preserved locked nodes, one touching an auto node.
    let preserved_edge = store
        .create_edge(&topic_a.id, &locked_prop.id, &locked_goal.id, EdgeKind::PartOf)
        .unwrap();
    store
        .create_edge(&topic_a.id, &auto1.id, &locked_goal.id, EdgeKind::BasedOn)
        .unwrap();

    // Cached translations for both an auto node (must cascade-delete) and a locked node (must stay).
    store
        .upsert_node_translations_batch(vec![
            UpsertNodeTranslationInput {
                node_id: auto1.id.clone(),
                lang: "zh-CN".to_string(),
                source_hash: auto1.translation_source_hash(),
                title: "自动提案 1".to_string(),
                detail: "来自转录".to_string(),
                verdict_reason: None,
            },
            UpsertNodeTranslationInput {
                node_id: locked_goal.id.clone(),
                lang: "zh-CN".to_string(),
                source_hash: locked_goal.translation_source_hash(),
                title: "人工锁定目标".to_string(),
                detail: String::new(),
                verdict_reason: None,
            },
        ])
        .unwrap();

    // Peer topic_b auto node must remain untouched.
    let peer_auto = match store
        .upsert_auto_node(AutoNodeInput::new(
            &ws.id,
            &topic_b.id,
            NodeKind::Proposal,
            "Peer Topic Auto Proposal",
            "Should survive clearing topic A",
        ))
        .unwrap()
    {
        AutoUpsertResult::Created { node, .. } => node,
        other => panic!("expected Created, got {other:?}"),
    };

    let rev_a_before = store.get_topic(&topic_a.id).unwrap().revision;
    let rev_b_before = store.get_topic(&topic_b.id).unwrap().revision;

    let outcome = store.clear_topic_auto_nodes(&topic_a.id).unwrap();
    assert_eq!(outcome.topic_id, topic_a.id);
    assert_eq!(outcome.deleted_count, 2);
    assert_eq!(outcome.preserved_human_locked_count, 3);
    assert_eq!(outcome.new_revision, rev_a_before + 1);
    assert_eq!(store.get_topic(&topic_a.id).unwrap().revision, rev_a_before + 1);
    assert_eq!(store.get_topic(&topic_b.id).unwrap().revision, rev_b_before);

    // Deleted auto nodes are gone; all 4 preserved nodes in topic_a and peer_auto in topic_b remain.
    assert!(matches!(
        store.get_node(&auto1.id),
        Err(GraftError::NotFound { entity: "node", .. })
    ));
    assert!(matches!(
        store.get_node(&auto2.id),
        Err(GraftError::NotFound { entity: "node", .. })
    ));
    let remaining_a: Vec<String> = store
        .list_nodes(&topic_a.id)
        .unwrap()
        .into_iter()
        .map(|n| n.id)
        .collect();
    assert_eq!(remaining_a.len(), 4);
    assert!(remaining_a.contains(&locked_goal.id));
    assert!(remaining_a.contains(&locked_prop.id));
    assert!(remaining_a.contains(&locked_global_rl.id));
    assert!(remaining_a.contains(&unlocked_global_rl.id));
    assert!(store.get_node(&peer_auto.id).is_ok());

    // Edges & translations cascaded cleanly.
    let edges_a = store.list_edges(&topic_a.id).unwrap();
    assert_eq!(edges_a.len(), 1);
    assert_eq!(edges_a[0].id, preserved_edge.id);

    let fresh_a = store
        .list_translations_for_topic(&topic_a.id, "zh-CN")
        .unwrap();
    assert_eq!(fresh_a.len(), 1);
    assert!(fresh_a.contains_key(&locked_goal.id));

    // Verify deleted node's translation row physically cascaded and FTS5 index is healthy.
    {
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        let auto1_tr_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM node_translations WHERE node_id = ?1",
                rusqlite::params![auto1.id],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(auto1_tr_count, 0);
        conn.execute("INSERT INTO nodes_fts(nodes_fts) VALUES('integrity-check')", [])
            .expect("FTS5 index healthy after clear_topic_auto_nodes");
    }

    // Calling clear_topic_auto_nodes again is a no-op and MUST NOT bump revision.
    let second = store.clear_topic_auto_nodes(&topic_a.id).unwrap();
    assert_eq!(second.deleted_count, 0);
    assert_eq!(second.preserved_human_locked_count, 3);
    assert_eq!(second.new_revision, outcome.new_revision);
    assert_eq!(
        store.get_topic(&topic_a.id).unwrap().revision,
        outcome.new_revision
    );
}

#[test]
fn test_r2_audit_bcp47_lang_validation_and_stale_upsert_guard() {
    // 1. Reject macOS LC_CTYPE=UTF-8 / charset sentinels and invalid BCP-47 subtag sequences.
    for invalid in [
        "UTF-8",
        "UTF_8",
        "UTF-16",
        "UTF-32",
        "ISO-8859-1",
        "ISO-8859-15",
        "ja-1",
        "ja-x",
        "en-x",
        "zh-1",
        "zh-CN-TW",
        "zh-Hans-Hant",
        "en-u-a",
        "en-u-hc-h23-u-ca-iso8601",
        "de-DE-1901-1901",
        "ja-u-x-priv",
    ] {
        assert_eq!(
            normalize_lang_code(invalid),
            "",
            "expected BCP-47 rejection for {invalid:?}"
        );
    }

    // Valid BCP-47 tags with extlang, script, region, variants, extensions, and privateuse.
    assert_eq!(normalize_lang_code("zh-Hans-JP"), "zh-CN");
    assert_eq!(normalize_lang_code("zh-cmn-Hans-CN"), "zh-CN");
    assert_eq!(normalize_lang_code("zh-cmn-Hant-TW"), "zh-TW");
    assert_eq!(normalize_lang_code("zh-Hant-CN"), "zh-TW");
    assert_eq!(normalize_lang_code("sr_cyrl_rs.UTF-8"), "sr-Cyrl-RS");
    assert_eq!(normalize_lang_code("es-419"), "es-419");
    assert_eq!(normalize_lang_code("de-DE-1901"), "de-DE-1901");
    assert_eq!(normalize_lang_code("en-US-u-hc-h23"), "en");
    assert_eq!(normalize_lang_code("ja-JP-u-ca-japanese"), "ja-JP-u-ca-japanese");
    assert_eq!(normalize_lang_code("fr_FR.ISO-8859-1"), "fr-FR");

    // `zh` must ONLY inspect parsed script/region subtags, NOT extension or privateuse payloads.
    assert_eq!(normalize_lang_code("zh-x-tw"), "zh-CN");
    assert_eq!(normalize_lang_code("zh-u-rg-tw"), "zh-CN");
    assert_eq!(normalize_lang_code("zh-x-hant"), "zh-CN");

    // Store methods reject "UTF-8" as InvalidInput.
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store.get_or_create_workspace("/tmp/graft-r2-i18n", None).unwrap();
    let topic = store.create_topic(&ws.id, "R2 i18n", "", true).unwrap();
    let n1 = store
        .create_node(CreateNodeInput::new(&ws.id, &topic.id, NodeKind::Proposal, "v1"))
        .unwrap();
    let h1 = n1.translation_source_hash();

    assert!(matches!(
        store.upsert_node_translation(UpsertNodeTranslationInput {
            node_id: n1.id.clone(),
            lang: "UTF-8".to_string(),
            source_hash: h1.clone(),
            title: "bad".to_string(),
            detail: String::new(),
            verdict_reason: None,
        }),
        Err(GraftError::InvalidInput(_))
    ));
    assert!(matches!(
        store.list_translations_for_topic(&topic.id, "UTF-8"),
        Err(GraftError::InvalidInput(_))
    ));

    // 2. Out-of-order stale translation upserts MUST NEVER clobber an already-fresh cached row.
    let n1_v2 = store
        .update_node(
            &n1.id,
            UpdateNodeInput {
                title: Some("v2".to_string()),
                actor: Some(VerdictBy::Human),
                ..Default::default()
            },
        )
        .unwrap();
    let h2 = n1_v2.translation_source_hash();
    assert_ne!(h1, h2);

    // Fast worker persists fresh v2 translation.
    let fresh = store
        .upsert_node_translation(UpsertNodeTranslationInput {
            node_id: n1.id.clone(),
            lang: "zh-CN".to_string(),
            source_hash: h2.clone(),
            title: "标题v2".to_string(),
            detail: String::new(),
            verdict_reason: None,
        })
        .unwrap();
    assert_eq!(fresh.source_hash, h2);
    assert_eq!(fresh.title, "标题v2");

    // Slower in-flight worker tries to write stale v1 via single upsert -> fresh v2 preserved!
    let after_stale_single = store
        .upsert_node_translation(UpsertNodeTranslationInput {
            node_id: n1.id.clone(),
            lang: "zh-CN".to_string(),
            source_hash: h1.clone(),
            title: "标题v1".to_string(),
            detail: String::new(),
            verdict_reason: None,
        })
        .unwrap();
    assert_eq!(after_stale_single.source_hash, h2);
    assert_eq!(after_stale_single.title, "标题v2");

    // Slower in-flight worker tries to write stale v1 via batch upsert -> returns 0 and preserves v2!
    let stale_batch_count = store
        .upsert_node_translations_batch(vec![UpsertNodeTranslationInput {
            node_id: n1.id.clone(),
            lang: "zh-CN".to_string(),
            source_hash: h1.clone(),
            title: "标题v1-batch".to_string(),
            detail: String::new(),
            verdict_reason: None,
        }])
        .unwrap();
    assert_eq!(stale_batch_count, 0);

    let map = store
        .list_translations_for_topic(&topic.id, "zh-CN")
        .unwrap();
    assert_eq!(map.len(), 1);
    assert_eq!(map[&n1.id].title, "标题v2");
    assert_eq!(map[&n1.id].source_hash, h2);
    assert!(store
        .list_untranslated_nodes_for_topic(&topic.id, "zh-CN")
        .unwrap()
        .is_empty());

    // Fresh -> fresh re-translation STILL succeeds and updates cleanly!
    let retranslated_count = store
        .upsert_node_translations_batch(vec![
            UpsertNodeTranslationInput {
                node_id: n1.id.clone(),
                lang: "zh-CN".to_string(),
                source_hash: h2.clone(),
                title: "标题v2-精修".to_string(),
                detail: String::new(),
                verdict_reason: None,
            },
            // Same-batch trailing stale entry cannot undo the fresh write either!
            UpsertNodeTranslationInput {
                node_id: n1.id.clone(),
                lang: "zh-CN".to_string(),
                source_hash: h1,
                title: "标题v1-滞后".to_string(),
                detail: String::new(),
                verdict_reason: None,
            },
        ])
        .unwrap();
    assert_eq!(retranslated_count, 1);

    let map_after = store
        .list_translations_for_topic(&topic.id, "zh-CN")
        .unwrap();
    assert_eq!(map_after[&n1.id].title, "标题v2-精修");
    assert_eq!(map_after[&n1.id].source_hash, h2);
}

// =============================================================================
// Feature 7A: Brief Routing Marker, Parser, Topic Rename & Session Rebinding
// =============================================================================

#[test]
fn test_compile_brief_emits_routing_marker_and_respects_all_budgets() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store
        .get_or_create_workspace("/tmp/graft-routing-marker", Some("graft"))
        .unwrap();
    let topic = store
        .create_topic(
            &ws.id,
            "Cross-Window Routing",
            "Preserve exact workspace and topic routing across handoffs",
            true,
        )
        .unwrap();

    let mut goal = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::Goal,
        "Route pasted briefs back to original topic on Turn 0",
    );
    goal.status = NodeStatus::Accepted;
    goal.human_locked = true;
    store.create_node(goal).unwrap();

    let mut rl = CreateNodeInput::new(
        &ws.id,
        &topic.id,
        NodeKind::RedLine,
        "Never drop routing marker at normal budgets",
    );
    rl.status = NodeStatus::Accepted;
    rl.is_global_redline = true;
    rl.human_locked = true;
    store.create_node(rl).unwrap();

    let expected_marker = format!("graft-ref: {} / {}", ws.id, topic.id);

    for budget in [0_usize, 1, 20, 50, 80, 120, 200, 1_800, usize::MAX] {
        let brief = store.compile_brief(&ws.id, &topic.id, None, budget).unwrap();
        assert!(
            brief.estimated_tokens <= budget,
            "budget={budget} exceeded: estimated_tokens={} md={:?}",
            brief.estimated_tokens,
            brief.rendered_markdown
        );

        if budget >= 120 {
            assert!(
                brief.rendered_markdown.contains(&expected_marker),
                "budget={budget} missing expected routing marker `{expected_marker}` in:\n{}",
                brief.rendered_markdown
            );
            // Round-trip via parse_brief_routing_ref.
            let parsed = parse_brief_routing_ref(&brief.rendered_markdown)
                .expect("compiled brief must round-trip through parse_brief_routing_ref");
            assert_eq!(parsed.workspace_id.as_deref(), Some(ws.id.as_str()));
            assert_eq!(parsed.topic_id.as_deref(), Some(topic.id.as_str()));
            if budget >= 200 {
                assert_eq!(parsed.workspace_name.as_deref(), Some("graft"));
            }
        }
    }

    // Verify marker contains zero markdown-mangled characters (`_`, `*`, `#`, `[`, `]`).
    assert!(!expected_marker.contains(['_', '*', '#', '[', ']']));

    // Even with a huge CJK workspace name and topic title, budget = 120 still emits intact
    // `graft-ref:` AND stays strictly <= 120 tokens AND preserves the red-line!
    let cjk_ws = store
        .get_or_create_workspace(
            "/tmp/graft-routing-cjk",
            Some("超长中文工作区名称测试路由标记保留"),
        )
        .unwrap();
    let cjk_topic = store
        .create_topic(
            &cjk_ws.id,
            "超长中文议题标题测试确定性简报编译器路由标记与红线保留机制",
            "摘要",
            true,
        )
        .unwrap();
    let mut cjk_rl = CreateNodeInput::new(
        &cjk_ws.id,
        &cjk_topic.id,
        NodeKind::RedLine,
        "严禁破坏用户原有配置文件",
    );
    cjk_rl.status = NodeStatus::Accepted;
    cjk_rl.is_global_redline = true;
    cjk_rl.human_locked = true;
    store.create_node(cjk_rl).unwrap();

    let cjk_brief = store
        .compile_brief(&cjk_ws.id, &cjk_topic.id, None, 120)
        .unwrap();
    assert!(cjk_brief.estimated_tokens <= 120);
    assert!(cjk_brief.rendered_markdown.contains("严禁"));
    let cjk_parsed = parse_brief_routing_ref(&cjk_brief.rendered_markdown)
        .expect("CJK compact brief at budget=120 must still round-trip");
    assert_eq!(cjk_parsed.workspace_id.as_deref(), Some(cjk_ws.id.as_str()));
    assert_eq!(cjk_parsed.topic_id.as_deref(), Some(cjk_topic.id.as_str()));
}

#[test]
fn test_parse_brief_routing_ref_raw_codex_escaped_legacy_and_rejections() {
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store
        .get_or_create_workspace("/tmp/graft-parse-test", Some("my_graft.repo"))
        .unwrap();
    let topic = store
        .create_topic(&ws.id, "Sawtooth Proxy", "Keep cache warm", true)
        .unwrap();
    store
        .create_node(CreateNodeInput::new(
            &ws.id,
            &topic.id,
            NodeKind::Goal,
            "Deterministic handoff",
        ))
        .unwrap();

    // 1. Raw `compile_brief` output round-trips exact IDs + workspace_name.
    let brief = store.compile_brief(&ws.id, &topic.id, None, 1_800).unwrap();
    let parsed_raw = parse_brief_routing_ref(&brief.rendered_markdown).unwrap();
    assert_eq!(
        parsed_raw,
        BriefRoutingRef {
            workspace_id: Some(ws.id.clone()),
            topic_id: Some(topic.id.clone()),
            workspace_name: Some("my_graft.repo".to_string()),
        }
    );

    // Serde JSON round-trip on `BriefRoutingRef`.
    let json = serde_json::to_string(&parsed_raw).unwrap();
    let decoded: BriefRoutingRef = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, parsed_raw);

    // 2. Codex Desktop escaped paste (with user prefix + blank lines + escaped punctuation).
    let escaped_ws_id = ws.id.replace('-', r"\-");
    let escaped_topic_id = topic.id.to_ascii_uppercase().replace('-', r"\-");
    let codex_escaped = format!(
        "请接着这个上下文继续实现：\n\n\\# Graft Brief — Sawtooth Proxy\n\nWorkspace\\: my\\_graft\\.repo \\| Topic Revision\\: r531\n\ngraft\\-ref\\: {escaped_ws_id} \\/ {escaped_topic_id}\n\n## \\[GOAL\\]\n\\- \\*\\*Deterministic handoff\\*\\*\n"
    );
    let parsed_codex = parse_brief_routing_ref(&codex_escaped).unwrap();
    assert_eq!(
        parsed_codex,
        BriefRoutingRef {
            workspace_id: Some(ws.id.clone()),
            topic_id: Some(topic.id.clone()),
            workspace_name: Some("my_graft.repo".to_string()),
        }
    );

    // 3. Legacy Graft Brief (no `graft-ref:` line): both raw and Codex-escaped.
    let legacy_raw = "# Graft Brief — Architecture\nWorkspace: graft | Topic Revision: r531\n\n## [GOAL]\n- Ship Feature 7\n";
    assert_eq!(
        parse_brief_routing_ref(legacy_raw),
        Some(BriefRoutingRef {
            workspace_id: None,
            topic_id: None,
            workspace_name: Some("graft".to_string()),
        })
    );

    let legacy_codex =
        "\\# Graft Brief — Architecture\nWorkspace: graft \\| Topic Revision: r531\n";
    assert_eq!(
        parse_brief_routing_ref(legacy_codex),
        Some(BriefRoutingRef {
            workspace_id: None,
            topic_id: None,
            workspace_name: Some("graft".to_string()),
        })
    );

    // Rendered plain-text legacy brief (without `#`, newline-terminated `Workspace:`).
    let legacy_plain = "Graft Brief — Legacy Handoff\nWorkspace: my-cool-workspace\n";
    assert_eq!(
        parse_brief_routing_ref(legacy_plain),
        Some(BriefRoutingRef {
            workspace_id: None,
            topic_id: None,
            workspace_name: Some("my-cool-workspace".to_string()),
        })
    );

    // 4. Reject non-UUID junk in `graft-ref` (unhyphenated, braced, non-hex, trailing junk, extra `/`).
    let unhyphenated_ws = ws.id.replace('-', "");
    let unhyphenated_topic = topic.id.replace('-', "");
    for bad_ref in [
        "graft-ref: not-a-uuid / also-not-a-uuid".to_string(),
        format!("graft-ref: {} / not-a-uuid", ws.id),
        format!("graft-ref: {unhyphenated_ws} / {unhyphenated_topic}"),
        format!("graft-ref: {{{}}} / {{{}}}", ws.id, topic.id),
        format!("graft-ref: {} / {} trailing", ws.id, topic.id),
        format!("graft-ref: {} / {} / {}", ws.id, topic.id, ws.id),
        format!("Example prose: graft-ref: {} / {}", ws.id, topic.id),
        format!("- graft-ref: {} / {}", ws.id, topic.id),
    ] {
        assert_eq!(
            parse_brief_routing_ref(&bad_ref),
            None,
            "expected None for malformed/prose ref: {bad_ref:?}"
        );
    }

    // Legacy brief with corrupted `graft-ref:` must reject the junk IDs and fall back cleanly to `workspace_name`.
    let corrupted_ref_with_legacy =
        "# Graft Brief — Fallback\nWorkspace: graft | Topic Revision: r12\ngraft-ref: bad / junk\n";
    assert_eq!(
        parse_brief_routing_ref(corrupted_ref_with_legacy),
        Some(BriefRoutingRef {
            workspace_id: None,
            topic_id: None,
            workspace_name: Some("graft".to_string()),
        })
    );

    // 5. Normal user prose containing `"Workspace: foo"` (zero false positives!).
    for prose in [
        "",
        "   \n\t  ",
        "Workspace: foo",
        "Please check Workspace: foo | bar and fix the build.",
        "We need to update the Graft Brief parser so lines like\nWorkspace: foo\nwork cleanly.",
        "Graft Brief parser should ignore:\nWorkspace: foo",
        "# Graft Brief — Empty Workspace\nWorkspace:   | Topic Revision: r1",
        "# Graft Brief — Control Char\nWorkspace: bad\0name | Topic Revision: r1",
        "# Graft Brief — Tab Control\nWorkspace: bad\tname | Topic Revision: r1",
        "# Graft Brief — Escape Control\nWorkspace: bad\x1bname | Topic Revision: r1",
        "# Graft Brief — Section Boundary\n## [GOAL]\nWorkspace: not-a-header",
    ] {
        assert_eq!(
            parse_brief_routing_ref(prose),
            None,
            "expected None for normal/invalid prose: {prose:?}"
        );
    }

    // 6. UTF-8-safe bounded scan window: no panic on multi-byte CJK/emoji,
    //    and markers placed strictly past 32_768 user-content chars are ignored.
    let cjk_pad = "中".repeat(32_800);
    let far_away = format!("{cjk_pad}\ngraft-ref: {} / {}\n", ws.id, topic.id);
    assert_eq!(parse_brief_routing_ref(&far_away), None);

    let emoji_prefix = format!("{}🚀\ngraft-ref: {} / {}\n", "✨".repeat(50), ws.id, topic.id);
    assert_eq!(
        parse_brief_routing_ref(&emoji_prefix),
        Some(BriefRoutingRef {
            workspace_id: Some(ws.id.clone()),
            topic_id: Some(topic.id.clone()),
            workspace_name: None,
        })
    );
}

#[test]
fn test_r1_audit_codex_hard_breaks_fences_wrappers_and_truncation_safety() {
    let ws_id = "11111111-2222-3333-4444-555555555555";
    let topic_id = "66666666-7777-8888-9999-aaaaaaaaaaaa";

    // 1. Codex Desktop trailing-backslash (`\`) hard line breaks on LF, CRLF, spaces-before-LF, and EOF.
    let codex_lf = format!(
        "\\# Graft Brief — Active Session\\\nWorkspace: graft | Topic Revision: r531\\\ngraft-ref: {ws_id} / {topic_id}\\\n"
    );
    assert_eq!(
        parse_brief_routing_ref(&codex_lf),
        Some(BriefRoutingRef {
            workspace_id: Some(ws_id.to_string()),
            topic_id: Some(topic_id.to_string()),
            workspace_name: Some("graft".to_string()),
        })
    );

    let codex_legacy_lf = "\\# Graft Brief — Active Session\\\nWorkspace: graft\\\n";
    assert_eq!(
        parse_brief_routing_ref(codex_legacy_lf),
        Some(BriefRoutingRef {
            workspace_id: None,
            topic_id: None,
            workspace_name: Some("graft".to_string()),
        })
    );

    let codex_bare_header = "\\# Graft Brief\\\nWorkspace: graft\\\n";
    assert_eq!(
        parse_brief_routing_ref(codex_bare_header),
        Some(BriefRoutingRef {
            workspace_id: None,
            topic_id: None,
            workspace_name: Some("graft".to_string()),
        })
    );

    let codex_crlf_and_eof = format!(
        "\\# Graft Brief — CRLF\\   \r\nWorkspace: my\\+app\\(v2\\)\\!\\~\\`x\\`\\\r\ngraft\\-ref: {ws_id} / {topic_id}\\"
    );
    assert_eq!(
        parse_brief_routing_ref(&codex_crlf_and_eof),
        Some(BriefRoutingRef {
            workspace_id: Some(ws_id.to_string()),
            topic_id: Some(topic_id.to_string()),
            workspace_name: Some("my+app(v2)!~`x`".to_string()),
        })
    );

    // Escaped literal backslash `\\` is preserved and NOT confused with a hard line break or `-` escape.
    let escaped_backslash_ref = format!("graft\\\\-ref: {ws_id} / {topic_id}\n");
    assert_eq!(parse_brief_routing_ref(&escaped_backslash_ref), None);

    // 2. Quoted Graft Briefs inside Markdown fenced code blocks (```, ````, ~~~; raw & Codex-escaped)
    //    and blockquotes + loose `# Graft Brief parser notes` prose MUST return `None`.
    let fenced_backticks = format!(
        "Debug this:\n\n```markdown\n# Graft Brief — Other\nWorkspace: other | Topic Revision: r9\ngraft-ref: {ws_id} / {topic_id}\n```\n"
    );
    assert_eq!(parse_brief_routing_ref(&fenced_backticks), None);

    let fenced_codex_escaped = format!(
        "Debug this:\n\n\\`\\`\\`markdown\\\n\\# Graft Brief — Other\\\nWorkspace: other \\| Topic Revision: r9\\\ngraft\\-ref: {ws_id} \\/ {topic_id}\\\n\\`\\`\\`\n"
    );
    assert_eq!(parse_brief_routing_ref(&fenced_codex_escaped), None);

    let fenced_tildes = format!(
        "Example:\n~~~markdown\n# Graft Brief — Tilde\nWorkspace: tilde\ngraft-ref: {ws_id} / {topic_id}\n~~~\n"
    );
    assert_eq!(parse_brief_routing_ref(&fenced_tildes), None);

    let fenced_four_backticks = format!(
        "````md\n```\n# Graft Brief — Nested\nWorkspace: nested\ngraft-ref: {ws_id} / {topic_id}\n````\n"
    );
    assert_eq!(parse_brief_routing_ref(&fenced_four_backticks), None);

    let header_then_fence = "# Graft Brief\n```\nWorkspace: fake\n```\n";
    assert_eq!(parse_brief_routing_ref(header_then_fence), None);

    let blockquoted = format!(
        "> # Graft Brief — Quoted\n> Workspace: quoted | Topic Revision: r2\n> graft-ref: {ws_id} / {topic_id}\n"
    );
    assert_eq!(parse_brief_routing_ref(&blockquoted), None);

    let loose_prose_heading = "# Graft Brief parser notes\nWorkspace: foo\n";
    assert_eq!(parse_brief_routing_ref(loose_prose_heading), None);

    // Inline triple-backtick code span on a prose line must NOT swallow a real brief below it.
    let inline_backticks_before_brief = format!(
        "Check ```foo``` output:\n\n# Graft Brief — Real\nWorkspace: real | Topic Revision: r3\ngraft-ref: {ws_id} / {topic_id}\n"
    );
    assert_eq!(
        parse_brief_routing_ref(&inline_backticks_before_brief),
        Some(BriefRoutingRef {
            workspace_id: Some(ws_id.to_string()),
            topic_id: Some(topic_id.to_string()),
            workspace_name: Some("real".to_string()),
        })
    );

    // 3. Large `# AGENTS.md` + `<INSTRUCTIONS>...</INSTRUCTIONS>` + `<environment_context>` wrappers
    //    (including decoy brief text inside `<INSTRUCTIONS>`) + inline `<USER_REQUEST>...</USER_REQUEST>`.
    let big_agents_body = format!(
        "Rule line for AGENTS.md.\n{}\n# Graft Brief — Decoy Inside Instructions\nWorkspace: decoy-ws | Topic Revision: r99\ngraft-ref: 99999999-9999-9999-9999-999999999999 / 88888888-8888-8888-8888-888888888888\n",
        "Repository guideline paragraph for testing wrapper skipping.\n".repeat(160)
    );
    assert!(big_agents_body.len() > 8_000);
    let wrapped_codex_turn0 = format!(
        "# AGENTS.md instructions for /tmp/repo\n\n<INSTRUCTIONS>\n{big_agents_body}</INSTRUCTIONS>\n<environment_context>\n  <cwd>/tmp/repo</cwd>\n</environment_context>\n<USER_REQUEST># Graft Brief — Active Session\\\nWorkspace: graft | Topic Revision: r531\\\ngraft-ref: {ws_id} / {topic_id}\\</USER_REQUEST>"
    );
    assert_eq!(
        parse_brief_routing_ref(&wrapped_codex_turn0),
        Some(BriefRoutingRef {
            workspace_id: Some(ws_id.to_string()),
            topic_id: Some(topic_id.to_string()),
            workspace_name: Some("graft".to_string()),
        })
    );

    // Plain > 5K char `# AGENTS.md` prefix without XML tags also succeeds within 32_768 scan limit.
    let plain_agents_prefix = format!(
        "# AGENTS.md instructions\n{}\n# Graft Brief — After Agents\nWorkspace: graft | Topic Revision: r5\ngraft-ref: {ws_id} / {topic_id}\n",
        "Guideline text.\n".repeat(400)
    );
    assert!(plain_agents_prefix.len() > 6_000);
    assert_eq!(
        parse_brief_routing_ref(&plain_agents_prefix),
        Some(BriefRoutingRef {
            workspace_id: Some(ws_id.to_string()),
            topic_id: Some(topic_id.to_string()),
            workspace_name: Some("graft".to_string()),
        })
    );

    // Mid-line boundary truncation at `MAX_ROUTING_SCAN_CHARS` (32_768): drop partial trailing
    // `Workspace:` line instead of returning a silently corrupted truncated workspace name!
    let header_block = "# Graft Brief — Boundary\nWorkspace: my-long-workspace-name | Topic Revision: r1\n";
    let pad_len = 32_768 - "# Graft Brief — Boundary\nWorkspace: my-long-wo".len();
    let pad = format!("{}\n", "x".repeat(pad_len - 1));
    let straddling = format!("{pad}{header_block}");
    assert_eq!(
        parse_brief_routing_ref(&straddling),
        None,
        "truncated partial Workspace line must NOT return corrupted name"
    );
}

#[test]
fn test_r2_audit_midline_wrappers_user_request_boundaries_indented_code_and_bom_fences() {
    let ws_id = "11111111-2222-3333-4444-555555555555";
    let topic_id = "66666666-7777-8888-9999-aaaaaaaaaaaa";

    // 1A. `compile_brief` -> `parse_brief_routing_ref` round-trip when topic title mentions
    //     `<INSTRUCTIONS>` or `<environment_context>` (and even `</INSTRUCTIONS>` in a node detail).
    let store = GraftStore::open_in_memory().unwrap();
    let ws = store
        .get_or_create_workspace("/tmp/graft-r2-wrapper-title", Some("graft"))
        .unwrap();
    let t_inst = store
        .create_topic(&ws.id, "Fix <INSTRUCTIONS> wrapper parsing", "", true)
        .unwrap();
    let mut node_in = CreateNodeInput::new(
        &ws.id,
        &t_inst.id,
        NodeKind::Goal,
        "Handle <environment_context> and </INSTRUCTIONS> safely",
    );
    node_in.status = NodeStatus::Accepted;
    store.create_node(node_in).unwrap();

    let compiled_inst = store.compile_brief(&ws.id, &t_inst.id, None, 1_800).unwrap();
    assert_eq!(
        parse_brief_routing_ref(&compiled_inst.rendered_markdown),
        Some(BriefRoutingRef {
            workspace_id: Some(ws.id.clone()),
            topic_id: Some(t_inst.id.clone()),
            workspace_name: Some("graft".to_string()),
        })
    );

    let t_env = store
        .create_topic(&ws.id, "Fix <environment_context> cwd detection", "", false)
        .unwrap();
    let compiled_env = store.compile_brief(&ws.id, &t_env.id, None, 1_800).unwrap();
    assert_eq!(
        parse_brief_routing_ref(&compiled_env.rendered_markdown),
        Some(BriefRoutingRef {
            workspace_id: Some(ws.id.clone()),
            topic_id: Some(t_env.id.clone()),
            workspace_name: Some("graft".to_string()),
        })
    );

    // 1B. User intro line mentioning `<environment_context>` mid-line before a pasted brief.
    let intro_with_tag = format!(
        "Debug why <environment_context> broke Turn 0:\n\n# Graft Brief — Routing\nWorkspace: graft | Topic Revision: r1\ngraft-ref: {ws_id} / {topic_id}\n"
    );
    assert_eq!(
        parse_brief_routing_ref(&intro_with_tag),
        Some(BriefRoutingRef {
            workspace_id: Some(ws_id.to_string()),
            topic_id: Some(topic_id.to_string()),
            workspace_name: Some("graft".to_string()),
        })
    );

    // 1C. Mid-line `<INSTRUCTIONS>` followed by a fenced code block containing `</INSTRUCTIONS>`
    //     and a quoted brief MUST NOT swallow the opening fence!
    let fence_bypass_attempt = format!(
        "Check why <INSTRUCTIONS> fails:\n\n```markdown\n</INSTRUCTIONS>\n# Graft Brief — Quoted\nWorkspace: quoted\ngraft-ref: {ws_id} / {topic_id}\n```\n"
    );
    assert_eq!(parse_brief_routing_ref(&fence_bypass_attempt), None);

    // Top-level `<INSTRUCTIONS>` quoted INSIDE a fenced code block must NOT swallow a real brief after it.
    let fenced_unclosed_instructions = format!(
        "```xml\n<INSTRUCTIONS>\nunclosed example\n```\n\n# Graft Brief — Real After Fence\nWorkspace: graft | Topic Revision: r2\ngraft-ref: {ws_id} / {topic_id}\n"
    );
    assert_eq!(
        parse_brief_routing_ref(&fenced_unclosed_instructions),
        Some(BriefRoutingRef {
            workspace_id: Some(ws_id.to_string()),
            topic_id: Some(topic_id.to_string()),
            workspace_name: Some("graft".to_string()),
        })
    );

    // 1D. Mid-line `<INSTRUCTIONS>...</INSTRUCTIONS>` MUST NOT inject a newline that promotes
    //     trailing prose `graft-ref:` into a standalone line.
    let midline_split_attempt =
        format!("Example <INSTRUCTIONS>x</INSTRUCTIONS> graft-ref: {ws_id} / {topic_id}\n");
    assert_eq!(parse_brief_routing_ref(&midline_split_attempt), None);

    // Chained top-level `</environment_context><USER_REQUEST>...` with no newline still parses!
    let chained_wrappers = format!(
        "<environment_context><cwd>/tmp/repo</cwd></environment_context><USER_REQUEST># Graft Brief — Chained\\\nWorkspace: graft | Topic Revision: r7\\\ngraft-ref: {ws_id} / {topic_id}\\</USER_REQUEST>"
    );
    assert_eq!(
        parse_brief_routing_ref(&chained_wrappers),
        Some(BriefRoutingRef {
            workspace_id: Some(ws_id.to_string()),
            topic_id: Some(topic_id.to_string()),
            workspace_name: Some("graft".to_string()),
        })
    );

    // 2. `<USER_REQUEST>` / `</USER_REQUEST>` inside blockquotes, inline code, or mid-line prose
    //    MUST NOT split onto fake standalone lines (both raw and Codex-escaped).
    for false_pos in [
        format!("> <USER_REQUEST>graft-ref: {ws_id} / {topic_id}</USER_REQUEST>"),
        format!(
            "\\> \\<USER\\_REQUEST\\>graft\\-ref: {ws_id} \\/ {topic_id}\\<\\/USER\\_REQUEST\\>"
        ),
        format!(
            "In `parsers.rs`, `<USER_REQUEST>graft-ref: {ws_id} / {topic_id}</USER_REQUEST>` is stripped."
        ),
        format!("Example: <USER_REQUEST>graft-ref: {ws_id} / {topic_id}</USER_REQUEST>"),
        format!("    <USER_REQUEST>graft-ref: {ws_id} / {topic_id}</USER_REQUEST>"),
    ] {
        assert_eq!(
            parse_brief_routing_ref(&false_pos),
            None,
            "expected None for mid-line/quoted USER_REQUEST: {false_pos:?}"
        );
    }

    // Valid Codex-escaped line-start/line-end `<USER_REQUEST>` still parses cleanly!
    let escaped_line_user_req = format!(
        "\\<USER\\_REQUEST\\>\\# Graft Brief — Escaped Wrapper\\\nWorkspace: graft \\| Topic Revision: r9\\\ngraft\\-ref: {ws_id} \\/ {topic_id}\\<\\/USER\\_REQUEST\\>"
    );
    assert_eq!(
        parse_brief_routing_ref(&escaped_line_user_req),
        Some(BriefRoutingRef {
            workspace_id: Some(ws_id.to_string()),
            topic_id: Some(topic_id.to_string()),
            workspace_name: Some("graft".to_string()),
        })
    );

    // 3. CommonMark §4.4 indented code blocks (4+ spaces or leading `\t`) and BOM-prefixed fences.
    for indented_or_bom_fenced in [
        format!(
            "    # Graft Brief — Other\n    Workspace: other\n    graft-ref: {ws_id} / {topic_id}\n"
        ),
        format!("\t# Graft Brief — Tab\n\tWorkspace: tab\n\tgraft-ref: {ws_id} / {topic_id}\n"),
        format!("  \tgraft-ref: {ws_id} / {topic_id}\n"),
        "# Graft Brief — Indented WS\n    Workspace: fake\n".to_string(),
        "# Graft Brief — Tab WS\n\tWorkspace: fake\n".to_string(),
        format!(
            "\u{feff}```markdown\n# Graft Brief — BOM Fenced\nWorkspace: fenced\ngraft-ref: {ws_id} / {topic_id}\n```\n"
        ),
    ] {
        assert_eq!(
            parse_brief_routing_ref(&indented_or_bom_fenced),
            None,
            "expected None for indented code block / BOM-fenced brief: {indented_or_bom_fenced:?}"
        );
    }

    // 0..=3 leading ASCII spaces remain valid non-code lines.
    let valid_three_spaces = format!(
        "   # Graft Brief — Indented 3\n   Workspace: graft | Topic Revision: r4\n   graft-ref: {ws_id} / {topic_id}\n"
    );
    assert_eq!(
        parse_brief_routing_ref(&valid_three_spaces),
        Some(BriefRoutingRef {
            workspace_id: Some(ws_id.to_string()),
            topic_id: Some(topic_id.to_string()),
            workspace_name: Some("graft".to_string()),
        })
    );
}

#[test]
fn test_r3_audit_unified_fence_user_request_and_hard_break_sync() {
    let ws_id = "11111111-2222-3333-4444-555555555555";
    let topic_id = "66666666-7777-8888-9999-aaaaaaaaaaaa";

    // Repro A: ` ```</USER_REQUEST> ` inside a fenced code block MUST NOT close the fence early.
    let repro_a = format!(
        "```xml\n<USER_REQUEST>hello\n```</USER_REQUEST>\n# Graft Brief — Quoted Example\nWorkspace: decoy | Topic Revision: r9\ngraft-ref: {ws_id} / {topic_id}\n```\n"
    );
    assert_eq!(parse_brief_routing_ref(&repro_a), None);

    // Repro B: `<USER_REQUEST>``` ` inside a fenced code block MUST NOT close the fence early.
    let repro_b = format!(
        "```markdown\n<USER_REQUEST>```\n# Graft Brief — Quoted Example\nWorkspace: decoy | Topic Revision: r9\ngraft-ref: {ws_id} / {topic_id}\n```\n"
    );
    assert_eq!(parse_brief_routing_ref(&repro_b), None);

    // Repro C: Top-level `<USER_REQUEST>```xml` opens the fence immediately so an unclosed
    // `<INSTRUCTIONS>` inside that fence does NOT abort scanning before the real brief below!
    let repro_c = format!(
        "<USER_REQUEST>```xml\n<INSTRUCTIONS>\npartial snippet\n```\n\n# Graft Brief — Active Topic\nWorkspace: graft | Topic Revision: r12\ngraft-ref: {ws_id} / {topic_id}</USER_REQUEST>"
    );
    assert_eq!(
        parse_brief_routing_ref(&repro_c),
        Some(BriefRoutingRef {
            workspace_id: Some(ws_id.to_string()),
            topic_id: Some(topic_id.to_string()),
            workspace_name: Some("graft".to_string()),
        })
    );

    // Repro D: `<USER_REQUEST>```markdown` opens the fence immediately so `<INSTRUCTIONS>...</INSTRUCTIONS>``` `
    // inside the fence is NOT skipped or turned into a premature closing fence!
    let repro_d = format!(
        "<USER_REQUEST>```markdown\n<INSTRUCTIONS>\nexample\n</INSTRUCTIONS>```\n# Graft Brief — Quoted Inside Code Block\nWorkspace: decoy\ngraft-ref: {ws_id} / {topic_id}\n```</USER_REQUEST>"
    );
    assert_eq!(parse_brief_routing_ref(&repro_d), None);

    // Repro E: Raw fence with trailing-`\` hard line breaks (` ```xml\ ... ```\ `) closes
    // cleanly so a subsequent `<INSTRUCTIONS>` decoy block IS skipped!
    let repro_e = format!(
        "```xml\\\nsnippet\\\n```\\\n\n<INSTRUCTIONS>\n# Graft Brief — Decoy Inside Instructions\nWorkspace: decoy | Topic Revision: r99\ngraft-ref: {ws_id} / {topic_id}\n</INSTRUCTIONS>\n"
    );
    assert_eq!(parse_brief_routing_ref(&repro_e), None);

    // Bonus repro: `<USER_REQUEST>\n```xml\nsnippet\n```</USER_REQUEST>\n<INSTRUCTIONS>\ndecoy\n</INSTRUCTIONS>`
    let repro_bonus = format!(
        "<USER_REQUEST>\n```xml\nsnippet\n```</USER_REQUEST>\n<INSTRUCTIONS>\n# Graft Brief — Decoy\nWorkspace: decoy | Topic Revision: r99\ngraft-ref: {ws_id} / {topic_id}\n</INSTRUCTIONS>\n"
    );
    assert_eq!(parse_brief_routing_ref(&repro_bonus), None);
}

#[test]
fn test_rename_topic_and_rebind_session_topic() {
    let dir = TempDir::new("rebind-topic");
    let store = GraftStore::open_in_memory().unwrap();
    let ws1 = store
        .get_or_create_workspace(dir.path().join("ws1"), Some("ws1"))
        .unwrap();
    let ws2 = store
        .get_or_create_workspace(dir.path().join("ws2"), Some("ws2"))
        .unwrap();

    let t1 = store
        .create_topic(&ws1.id, "Original Topic", "Keep summary", true)
        .unwrap();
    let t2 = store
        .create_topic(&ws1.id, "Split Topic", "Target topic", false)
        .unwrap();
    let t_completed = store
        .create_topic(&ws1.id, "Completed Topic", "", false)
        .unwrap();
    store
        .set_topic_status(&t_completed.id, TopicStatus::Completed)
        .unwrap();
    let t_archived = store
        .create_topic(&ws1.id, "Archived Topic", "", false)
        .unwrap();
    store.archive_topic(&t_archived.id).unwrap();
    let t_ws2 = store
        .create_topic(&ws2.id, "Workspace 2 Topic", "", true)
        .unwrap();

    // 1. `rename_topic`: trims spaces, updates title & updated_at, preserves summary,
    //    and bumps `revision` so `compile_brief` / `graft-proxy` revision caches invalidate.
    let renamed = store.rename_topic(&t1.id, "  Renamed Topic  ").unwrap();
    assert_eq!(renamed.id, t1.id);
    assert_eq!(renamed.title, "Renamed Topic");
    assert_eq!(renamed.summary, "Keep summary");
    assert_eq!(renamed.revision, t1.revision + 1);
    assert!(renamed.updated_at >= t1.updated_at);

    // No-op rename to the exact same title MUST NOT bump revision or updated_at.
    let noop = store.rename_topic(&t1.id, "  Renamed Topic  ").unwrap();
    assert_eq!(noop.revision, renamed.revision);
    assert_eq!(noop.updated_at, renamed.updated_at);

    // Exact 256-char boundary succeeds; 257-char title is rejected.
    let max_title = "a".repeat(256);
    let max_renamed = store.rename_topic(&t1.id, &max_title).unwrap();
    assert_eq!(max_renamed.title, max_title);
    assert_eq!(max_renamed.revision, renamed.revision + 1);
    assert!(matches!(
        store.rename_topic(&t1.id, &"a".repeat(257)),
        Err(GraftError::InvalidInput(_))
    ));

    // Renaming an archived topic updates its title & bumps revision while staying Archived.
    let archived_before = store.get_topic(&t_archived.id).unwrap();
    let archived_renamed = store
        .rename_topic(&t_archived.id, "Archived Topic Renamed")
        .unwrap();
    assert_eq!(archived_renamed.title, "Archived Topic Renamed");
    assert_eq!(archived_renamed.status, TopicStatus::Archived);
    assert_eq!(archived_renamed.revision, archived_before.revision + 1);
    assert_eq!(
        store.get_active_topic(&ws1.id).unwrap().unwrap().id,
        t1.id
    );

    // Rejects empty, whitespace-only, ASCII control chars, and Unicode line/paragraph separators.
    for bad_title in [
        "",
        "   ",
        "Bad\nTitle",
        "Bad\rTitle",
        "Bad\tTitle",
        "Bad\0Title",
        "Bad\x1bTitle",
        "Bad\u{2028}Title",
        "Bad\u{2029}Title",
    ] {
        assert!(
            matches!(store.rename_topic(&t1.id, bad_title), Err(GraftError::InvalidInput(_))),
            "expected InvalidInput for bad title {bad_title:?}"
        );
    }
    // Missing topic returns NotFound.
    assert!(matches!(
        store.rename_topic("nonexistent-topic-id", "Valid Title"),
        Err(GraftError::NotFound { entity: "topic", .. })
    ));

    // 2. `rebind_session_topic`: rejects empty/whitespace `log_path` with InvalidInput.
    for empty_path in ["", "   ", "\t\n"] {
        assert!(matches!(
            store.rebind_session_topic(empty_path, &ws1.id, &t2.id),
            Err(GraftError::InvalidInput(_))
        ));
    }

    // Rebinds session to another topic (same or cross workspace) while preserving all counters.
    let log_path = "/tmp/fake-codex/rollout-rebind.jsonl";
    let sess = store
        .upsert_session(UpsertSessionInput {
            workspace_id: Some(ws1.id.clone()),
            topic_id: Some(t1.id.clone()),
            tool: ToolKind::Codex,
            external_session_id: Some("codex-rebind-1".to_string()),
            log_path: log_path.to_string(),
            cwd: Some(ws1.root_path.clone()),
            input_tokens: 18_500,
            output_tokens: 1_200,
            cached_tokens: 12_000,
            total_tokens: 19_700,
            byte_offset: 8_192,
            line_cursor: 44,
            epoch: 3,
            is_active: true,
            last_event_at: None,
        })
        .unwrap();

    // Same-workspace rebind: t1 -> t2.
    let rebound_same = store
        .rebind_session_topic(log_path, &ws1.id, &t2.id)
        .unwrap();
    assert_eq!(rebound_same.id, sess.id);
    assert_eq!(rebound_same.workspace_id.as_deref(), Some(ws1.id.as_str()));
    assert_eq!(rebound_same.topic_id.as_deref(), Some(t2.id.as_str()));
    assert_eq!(rebound_same.input_tokens, 18_500);
    assert_eq!(rebound_same.output_tokens, 1_200);
    assert_eq!(rebound_same.cached_tokens, 12_000);
    assert_eq!(rebound_same.total_tokens, 19_700);
    assert_eq!(rebound_same.byte_offset, 8_192);
    assert_eq!(rebound_same.line_cursor, 44);
    assert_eq!(rebound_same.epoch, 3);
    assert!(rebound_same.is_active);
    assert!(rebound_same.updated_at >= sess.updated_at);

    // Completed (non-archived) topic is allowed.
    let rebound_completed = store
        .rebind_session_topic(log_path, &ws1.id, &t_completed.id)
        .unwrap();
    assert_eq!(
        rebound_completed.topic_id.as_deref(),
        Some(t_completed.id.as_str())
    );

    // Cross-workspace rebind: (ws1, t_completed) -> (ws2, t_ws2).
    let rebound_cross = store
        .rebind_session_topic(log_path, &ws2.id, &t_ws2.id)
        .unwrap();
    assert_eq!(rebound_cross.workspace_id.as_deref(), Some(ws2.id.as_str()));
    assert_eq!(rebound_cross.topic_id.as_deref(), Some(t_ws2.id.as_str()));

    // Missing topic returns NotFound.
    assert!(matches!(
        store.rebind_session_topic(log_path, &ws1.id, "missing-topic"),
        Err(GraftError::NotFound { entity: "topic", .. })
    ));

    // Topic belonging to a different workspace returns InvalidInput.
    assert!(matches!(
        store.rebind_session_topic(log_path, &ws1.id, &t_ws2.id),
        Err(GraftError::InvalidInput(_))
    ));

    // Archived topic returns InvalidInput.
    assert!(matches!(
        store.rebind_session_topic(log_path, &ws1.id, &t_archived.id),
        Err(GraftError::InvalidInput(_))
    ));

    // Missing session returns NotFound.
    assert!(matches!(
        store.rebind_session_topic("/tmp/does-not-exist.jsonl", &ws1.id, &t2.id),
        Err(GraftError::NotFound { entity: "session", .. })
    ));

    // Canonical symlink fallback (macOS `/tmp` -> `/private/tmp` or symlink -> real log file).
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        let real_log = dir.path().join("real-session.jsonl");
        fs::write(&real_log, "{}\n").unwrap();
        let canon_real_log = fs::canonicalize(&real_log)
            .unwrap()
            .to_string_lossy()
            .to_string();
        let symlink_log = dir.path().join("symlink-session.jsonl");
        symlink(&real_log, &symlink_log).unwrap();

        let canon_sess = store
            .upsert_session(UpsertSessionInput {
                workspace_id: Some(ws1.id.clone()),
                topic_id: Some(t1.id.clone()),
                tool: ToolKind::Codex,
                external_session_id: Some("codex-canon-1".to_string()),
                log_path: canon_real_log.clone(),
                cwd: Some(ws1.root_path.clone()),
                input_tokens: 9_100,
                output_tokens: 450,
                cached_tokens: 6_000,
                total_tokens: 9_550,
                byte_offset: 4_096,
                line_cursor: 21,
                epoch: 2,
                is_active: true,
                last_event_at: None,
            })
            .unwrap();

        let rebound_via_symlink = store
            .rebind_session_topic(&symlink_log.to_string_lossy(), &ws2.id, &t_ws2.id)
            .unwrap();
        assert_eq!(rebound_via_symlink.id, canon_sess.id);
        assert_eq!(rebound_via_symlink.log_path, canon_real_log);
        assert_eq!(rebound_via_symlink.workspace_id.as_deref(), Some(ws2.id.as_str()));
        assert_eq!(rebound_via_symlink.topic_id.as_deref(), Some(t_ws2.id.as_str()));
        assert_eq!(rebound_via_symlink.input_tokens, 9_100);
        assert_eq!(rebound_via_symlink.output_tokens, 450);
        assert_eq!(rebound_via_symlink.cached_tokens, 6_000);
        assert_eq!(rebound_via_symlink.total_tokens, 9_550);
        assert_eq!(rebound_via_symlink.byte_offset, 4_096);
        assert_eq!(rebound_via_symlink.line_cursor, 21);
        assert_eq!(rebound_via_symlink.epoch, 2);
        assert!(rebound_via_symlink.is_active);
    }
}
