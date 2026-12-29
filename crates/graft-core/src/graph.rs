//! Reasoning graph operations: surgical partial rejection with transitive
//! `BasedOn` stale cascade, sibling preservation, workspace global red-line promotion,
//! `accept_node` stale restoration, Human Authority Lock upsert, CJK + English
//! red-line matching, and causal chain extraction.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use rusqlite::params;
use uuid::Uuid;

use crate::db::{
    bool_to_int, build_safe_fts5_query, is_cjk_letter, is_cjk_prohibition_token,
    is_english_stopword, row_to_node, GraftStore,
};
use crate::error::{GraftError, Result};
use crate::models::{
    now_rfc3339, AcceptOutcome, AutoNodeInput, AutoUpsertResult, CausalChain, Node, NodeKind,
    NodeStatus, RedlineMatch, RejectionOutcome, VerdictBy,
};

impl GraftStore {
    /// Surgically reject `node_id` with an explicit rationale.
    ///
    /// Behavior:
    /// 1. Enforces the Human Authority Lock when `verdict_by != VerdictBy::Human`.
    /// 2. Marks `node_id` as `Rejected` with `verdict_reason`, `verdict_by`, and
    ///    `human_locked = (verdict_by == VerdictBy::Human)`.
    /// 3. Traverses reverse `BasedOn` edges transitively via cycle-safe BFS and marks
    ///    downstream `Proposed` / `Accepted` nodes `Stale`, while leaving sibling `PartOf`
    ///    nodes untouched, leaving already `Rejected` / `Completed` / `Superseded` nodes
    ///    intact, and (when `verdict_by != VerdictBy::Human`) never mutating or traversing
    ///    past `human_locked` dependents.
    /// 4. If `promote_global_redline` is `true`, creates or deduplicates a workspace-level
    ///    `RedLine` (`is_global_redline = true`, `status = Accepted`,
    ///    `human_locked = (verdict_by == VerdictBy::Human)`) linked via `Refutes`.
    /// 5. Monotonically bumps the topic's revision (and all active topics in the workspace
    ///    if the global red-line pool changed or the rejected node itself was a global red-line).
    pub fn reject_node(
        &self,
        node_id: &str,
        reason: &str,
        verdict_by: VerdictBy,
        promote_global_redline: bool,
    ) -> Result<RejectionOutcome> {
        let trimmed_reason = reason.trim();

        self.with_write_tx(|| {
            let target = self.get_node(node_id)?;
            if target.human_locked && verdict_by != VerdictBy::Human {
                return Err(GraftError::HumanLocked {
                    node_id: node_id.to_string(),
                });
            }
            if promote_global_redline && target.kind == NodeKind::RedLine {
                return Err(GraftError::InvalidInput(
                    "cannot promote a RedLine node into a global RedLine while rejecting it"
                        .to_string(),
                ));
            }

            let now = now_rfc3339();
            let human_locked = verdict_by == VerdictBy::Human;
            let stored_reason = if trimmed_reason.is_empty() {
                target.verdict_reason.clone()
            } else {
                Some(trimmed_reason.to_string())
            };

            self.conn().execute(
                "UPDATE nodes
                 SET status = 'rejected',
                     verdict_reason = ?1,
                     verdict_by = ?2,
                     human_locked = ?3,
                     updated_at = ?4
                 WHERE id = ?5",
                params![
                    stored_reason,
                    verdict_by.as_str(),
                    bool_to_int(human_locked),
                    now,
                    node_id,
                ],
            )?;

            let staled_node_ids =
                self.cascade_stale_dependents_in_tx(node_id, verdict_by, &now)?;

            // Identify sibling `PartOf` nodes (sharing a parent via `PartOf` and not staled).
            let staled_set: HashSet<&str> = staled_node_ids.iter().map(String::as_str).collect();
            let mut sib_stmt = self.conn().prepare(
                "SELECT DISTINCT e2.from_id
                 FROM edges e1
                 JOIN edges e2 ON e2.to_id = e1.to_id AND e2.kind = 'part_of'
                 WHERE e1.from_id = ?1
                   AND e1.kind = 'part_of'
                   AND e2.from_id != ?1
                 ORDER BY e2.from_id ASC",
            )?;
            let untouched_sibling_ids: Vec<String> = sib_stmt
                .query_map(params![node_id], |row| row.get::<_, String>(0))?
                .collect::<std::result::Result<Vec<String>, _>>()?
                .into_iter()
                .filter(|sid| !staled_set.contains(sid.as_str()))
                .collect();
            drop(sib_stmt);

            // Optionally promote/deduplicate into workspace-level global RedLine pool.
            let mut global_redline: Option<Node> = None;
            let mut global_redline_created = false;
            let mut global_redline_changed = false;

            if promote_global_redline {
                let (rl_node, created, changed) = self.promote_or_dedup_global_redline(
                    &target,
                    trimmed_reason,
                    verdict_by,
                    &now,
                )?;
                global_redline = Some(rl_node);
                global_redline_created = created;
                global_redline_changed = changed;
            }

            // Bump revisions cleanly (avoiding double-bumping target.topic_id).
            // If an existing global redline was rejected (revoked), all active topics in the
            // workspace must also bump revision so cached briefs drop the revoked redline.
            let mut bumped_topic_ids = Vec::new();
            let topic_revision = if global_redline_changed || target.is_global_redline {
                let bumped = self
                    .bump_active_topics_revision(&target.workspace_id, Some(&target.topic_id))?;
                let mut target_rev = 0_i64;
                for (tid, rev) in bumped {
                    if tid == target.topic_id {
                        target_rev = rev;
                    }
                    bumped_topic_ids.push(tid);
                }
                target_rev
            } else {
                let rev = self.bump_topic_revision(&target.topic_id)?;
                bumped_topic_ids.push(target.topic_id.clone());
                rev
            };

            let rejected_node = self.get_node(node_id)?;
            Ok(RejectionOutcome {
                rejected_node,
                staled_node_ids,
                untouched_sibling_ids,
                global_redline,
                global_redline_created,
                topic_revision,
                bumped_topic_ids,
            })
        })
    }

    /// Shared cycle-safe reverse-`BasedOn` BFS stale cascade invoked by `reject_node`,
    /// `update_node`, and `upsert_auto_node` whenever a node transitions to `Rejected`.
    pub(crate) fn cascade_stale_dependents_in_tx(
        &self,
        rejected_node_id: &str,
        verdict_by: VerdictBy,
        now: &str,
    ) -> Result<Vec<String>> {
        let mut queue = VecDeque::new();
        let mut visited = HashSet::new();
        queue.push_back(rejected_node_id.to_string());
        visited.insert(rejected_node_id.to_string());

        let mut staled_node_ids = Vec::new();
        let mut dep_stmt = self.conn().prepare(
            "SELECT from_id FROM edges WHERE to_id = ?1 AND kind = 'based_on' ORDER BY id ASC",
        )?;

        while let Some(curr) = queue.pop_front() {
            let deps: Vec<String> = dep_stmt
                .query_map(params![curr], |row| row.get(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?;

            for dep_id in deps {
                if !visited.insert(dep_id.clone()) {
                    continue;
                }
                let dep_node = self.get_node(&dep_id)?;

                // Non-human actors must never mutate or cascade through human-locked dependents.
                if verdict_by != VerdictBy::Human && dep_node.human_locked {
                    continue;
                }

                match dep_node.status {
                    NodeStatus::Proposed | NodeStatus::Accepted => {
                        self.conn().execute(
                            "UPDATE nodes SET status = 'stale', updated_at = ?1 WHERE id = ?2",
                            params![now, dep_id],
                        )?;
                        staled_node_ids.push(dep_id.clone());
                        queue.push_back(dep_id);
                    }
                    NodeStatus::Stale => {
                        queue.push_back(dep_id);
                    }
                    NodeStatus::Rejected | NodeStatus::Completed | NodeStatus::Superseded => {}
                }
            }
        }
        Ok(staled_node_ids)
    }

    fn promote_or_dedup_global_redline(
        &self,
        rejected_target: &Node,
        reason: &str,
        verdict_by: VerdictBy,
        now: &str,
    ) -> Result<(Node, bool, bool)> {
        let candidate_title = format_redline_title(&rejected_target.title);
        let norm_title = normalize_key(&candidate_title);
        let norm_reason = normalize_key(reason);
        let existing_globals = self.list_global_redlines(&rejected_target.workspace_id)?;

        // Deduplicate by normalized title or normalized rationale.
        let matched = existing_globals.into_iter().find(|rl| {
            if normalize_key(&rl.title) == norm_title {
                return true;
            }
            if !norm_reason.is_empty() {
                if normalize_key(&rl.detail) == norm_reason {
                    return true;
                }
                if rl
                    .verdict_reason
                    .as_deref()
                    .is_some_and(|vr| normalize_key(vr) == norm_reason)
                {
                    return true;
                }
            }
            false
        });

        let (redline_node, created, changed) = if let Some(existing) = matched {
            let mut upgraded = false;
            let can_modify = !existing.human_locked || verdict_by == VerdictBy::Human;
            let needs_status_upgrade = existing.status != NodeStatus::Accepted;
            let needs_lock_upgrade = verdict_by == VerdictBy::Human && !existing.human_locked;

            if can_modify && (needs_status_upgrade || needs_lock_upgrade) {
                let new_lock = existing.human_locked || verdict_by == VerdictBy::Human;
                let new_verdict_by = if verdict_by == VerdictBy::Human {
                    VerdictBy::Human
                } else {
                    existing.verdict_by.unwrap_or(verdict_by)
                };
                self.conn().execute(
                    "UPDATE nodes
                     SET status = 'accepted', human_locked = ?1, verdict_by = ?2, updated_at = ?3
                     WHERE id = ?4",
                    params![
                        bool_to_int(new_lock),
                        new_verdict_by.as_str(),
                        now,
                        existing.id
                    ],
                )?;
                upgraded = true;
            }
            let refreshed = self.get_node(&existing.id)?;
            (refreshed, false, upgraded)
        } else {
            let rl_id = Uuid::new_v4().to_string();
            let detail_text = if reason.is_empty() {
                rejected_target.detail.clone()
            } else {
                reason.to_string()
            };
            let verdict_reason = if reason.is_empty() {
                None
            } else {
                Some(reason.to_string())
            };
            let anchors_json = serde_json::to_string(&rejected_target.file_anchors)?;

            self.conn().execute(
                "INSERT INTO nodes (
                    id, workspace_id, topic_id, kind, title, detail, status,
                    verdict_reason, verdict_by, is_global_redline, human_locked,
                    source_tool, source_session_id, file_anchors_json, confidence,
                    created_at, updated_at
                 ) VALUES (
                    ?1, ?2, ?3, 'red_line', ?4, ?5, 'accepted',
                    ?6, ?7, 1, ?8,
                    ?9, ?10, ?11, NULL,
                    ?12, ?12
                 )",
                params![
                    rl_id,
                    rejected_target.workspace_id,
                    rejected_target.topic_id,
                    candidate_title,
                    detail_text,
                    verdict_reason,
                    verdict_by.as_str(),
                    bool_to_int(verdict_by == VerdictBy::Human),
                    rejected_target.source_tool.map(|t| t.as_str()),
                    rejected_target.source_session_id,
                    anchors_json,
                    now,
                ],
            )?;
            let created_node = self.get_node(&rl_id)?;
            (created_node, true, true)
        };

        // Ensure `redline --Refutes--> rejected_target` edge exists (idempotent).
        let edge_exists: bool = self.conn().query_row(
            "SELECT EXISTS(SELECT 1 FROM edges WHERE from_id = ?1 AND to_id = ?2 AND kind = 'refutes')",
            params![redline_node.id, rejected_target.id],
            |row| row.get(0),
        )?;
        if !edge_exists {
            let edge_id = Uuid::new_v4().to_string();
            self.conn().execute(
                "INSERT INTO edges (id, topic_id, from_id, to_id, kind, created_at)
                 VALUES (?1, ?2, ?3, ?4, 'refutes', ?5)",
                params![
                    edge_id,
                    rejected_target.topic_id,
                    redline_node.id,
                    rejected_target.id,
                    now,
                ],
            )?;
        }

        Ok((redline_node, created, changed))
    }

    /// Accept `node_id`, lock if `verdict_by == Human`, and restore any direct `Stale`
    /// dependent to `Proposed` once ALL of that dependent's `BasedOn` parents are
    /// `Accepted` or `Completed` (never mutating `human_locked` dependents when
    /// `verdict_by != VerdictBy::Human`).
    pub fn accept_node(
        &self,
        node_id: &str,
        reason: Option<&str>,
        verdict_by: VerdictBy,
    ) -> Result<AcceptOutcome> {
        self.with_write_tx(|| {
            let target = self.get_node(node_id)?;
            if target.human_locked && verdict_by != VerdictBy::Human {
                return Err(GraftError::HumanLocked {
                    node_id: node_id.to_string(),
                });
            }

            let now = now_rfc3339();
            // When re-accepting a previously Rejected node with no new reason, clear
            // the stale rejection rationale instead of carrying it forward.
            let new_reason = match reason.map(str::trim).filter(|r| !r.is_empty()) {
                Some(r) => Some(r.to_string()),
                None if target.status == NodeStatus::Rejected => None,
                None => target.verdict_reason.clone(),
            };
            let human_locked = target.human_locked || verdict_by == VerdictBy::Human;

            self.conn().execute(
                "UPDATE nodes
                 SET status = 'accepted',
                     verdict_reason = ?1,
                     verdict_by = ?2,
                     human_locked = ?3,
                     updated_at = ?4
                 WHERE id = ?5",
                params![
                    new_reason,
                    verdict_by.as_str(),
                    bool_to_int(human_locked),
                    now,
                    node_id,
                ],
            )?;

            // Find direct `Stale` dependents (`dep --BasedOn--> node_id`).
            let mut dep_stmt = self.conn().prepare(
                "SELECT n.id, n.human_locked
                 FROM edges e
                 JOIN nodes n ON n.id = e.from_id
                 WHERE e.to_id = ?1
                   AND e.kind = 'based_on'
                   AND n.status = 'stale'
                 ORDER BY n.id ASC",
            )?;
            let stale_dependents: Vec<(String, bool)> = dep_stmt
                .query_map(params![node_id], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)? != 0))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            drop(dep_stmt);

            let mut restored_node_ids = Vec::new();
            let mut parent_check_stmt = self.conn().prepare(
                "SELECT COUNT(*)
                 FROM edges e
                 JOIN nodes p ON p.id = e.to_id
                 WHERE e.from_id = ?1
                   AND e.kind = 'based_on'
                   AND p.status NOT IN ('accepted', 'completed')",
            )?;

            for (dep_id, dep_locked) in stale_dependents {
                // Non-human actors must never mutate human-locked dependents.
                if verdict_by != VerdictBy::Human && dep_locked {
                    continue;
                }
                let unready_parents: i64 =
                    parent_check_stmt.query_row(params![dep_id], |row| row.get(0))?;
                if unready_parents == 0 {
                    self.conn().execute(
                        "UPDATE nodes SET status = 'proposed', updated_at = ?1 WHERE id = ?2",
                        params![now, dep_id],
                    )?;
                    restored_node_ids.push(dep_id);
                }
            }
            drop(parent_check_stmt);

            let topic_revision = if target.is_global_redline {
                let bumped = self
                    .bump_active_topics_revision(&target.workspace_id, Some(&target.topic_id))?;
                bumped
                    .into_iter()
                    .find(|(tid, _)| tid == &target.topic_id)
                    .map(|(_, r)| r)
                    .unwrap_or_else(|| self.get_topic(&target.topic_id).map(|t| t.revision).unwrap_or(1))
            } else {
                self.bump_topic_revision(&target.topic_id)?
            };

            let accepted_node = self.get_node(node_id)?;
            Ok(AcceptOutcome {
                accepted_node,
                restored_node_ids,
                topic_revision,
            })
        })
    }

    /// Upsert an auto-extracted or agent-proposed node while strictly enforcing the
    /// **Human Authority Lock**.
    ///
    /// Matches an existing node either by `input.id` or by normalized `(topic_id, kind, title)`
    /// (always giving precedence to any `human_locked` duplicate). If the matching node has
    /// `human_locked == true`, the database is NOT modified and
    /// `AutoUpsertResult::BlockedByHumanLock` is returned.
    pub fn upsert_auto_node(&self, input: AutoNodeInput) -> Result<AutoUpsertResult> {
        let title = input.title.trim();
        if title.is_empty() {
            return Err(GraftError::InvalidInput(
                "node title cannot be empty".to_string(),
            ));
        }
        if input.verdict_by == VerdictBy::Human {
            return Err(GraftError::InvalidInput(
                "upsert_auto_node cannot spoof `VerdictBy::Human`".to_string(),
            ));
        }
        if input.is_global_redline && input.kind != NodeKind::RedLine {
            return Err(GraftError::InvalidInput(
                "only RedLine nodes can be marked `is_global_redline`".to_string(),
            ));
        }

        let explicit_id = match input.id {
            Some(raw) => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return Err(GraftError::InvalidInput(
                        "explicit node id cannot be empty or whitespace".to_string(),
                    ));
                }
                Some(trimmed.to_string())
            }
            None => None,
        };

        self.with_write_tx(|| {
            let topic = self.get_topic(&input.topic_id)?;
            if topic.workspace_id != input.workspace_id {
                return Err(GraftError::InvalidInput(format!(
                    "topic `{}` does not belong to workspace `{}`",
                    input.topic_id, input.workspace_id
                )));
            }

            // 1. Attempt match by explicit ID first (propagating real DB errors).
            let mut matched: Option<Node> = None;
            if let Some(ref explicit_id) = explicit_id {
                match self.get_node(explicit_id) {
                    Ok(existing) => {
                        if existing.workspace_id != input.workspace_id
                            || existing.topic_id != input.topic_id
                        {
                            return Err(GraftError::InvalidInput(format!(
                                "node `{explicit_id}` belongs to a different workspace or topic"
                            )));
                        }
                        matched = Some(existing);
                    }
                    Err(GraftError::NotFound { .. }) => {}
                    Err(err) => return Err(err),
                }
            }

            // 2. Otherwise match by normalized `(topic_id, kind, title)` with human_locked DESC
            // so a locked duplicate ALWAYS blocks automated overwrites.
            if matched.is_none() {
                let target_key = normalize_key(title);
                let mut stmt = self.conn().prepare(
                    "SELECT id, workspace_id, topic_id, kind, title, detail, status,
                            verdict_reason, verdict_by, is_global_redline, human_locked,
                            source_tool, source_session_id, file_anchors_json, confidence,
                            created_at, updated_at
                     FROM nodes
                     WHERE topic_id = ?1 AND kind = ?2
                     ORDER BY human_locked DESC, created_at ASC, id ASC",
                )?;
                let candidates: Vec<Node> = stmt
                    .query_map(params![input.topic_id, input.kind.as_str()], row_to_node)?
                    .collect::<std::result::Result<Vec<_>, _>>()?;

                matched = candidates
                    .into_iter()
                    .find(|n| normalize_key(&n.title) == target_key);
            }

            if let Some(existing) = matched {
                if existing.human_locked {
                    return Ok(AutoUpsertResult::BlockedByHumanLock {
                        reason: format!(
                            "Node `{}` ({}) is protected by Human Authority Lock",
                            existing.id, existing.title
                        ),
                        existing_node: existing,
                    });
                }

                let now = now_rfc3339();
                let new_detail = if input.detail.trim().is_empty() {
                    existing.detail.clone()
                } else {
                    input.detail.trim().to_string()
                };
                let new_status = input.status.unwrap_or(existing.status);
                let new_verdict_reason = input
                    .verdict_reason
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .or(existing.verdict_reason.clone());
                let new_source_tool = input.source_tool.or(existing.source_tool);
                let new_source_session = input
                    .source_session_id
                    .clone()
                    .or(existing.source_session_id.clone());
                let merged_anchors =
                    merge_unique_strings(&existing.file_anchors, &input.file_anchors);
                let anchors_json = serde_json::to_string(&merged_anchors)?;
                let new_confidence = input.confidence.or(existing.confidence);
                let new_global = existing.is_global_redline || input.is_global_redline;
                if new_global && existing.kind != NodeKind::RedLine {
                    return Err(GraftError::InvalidInput(
                        "only RedLine nodes can be marked `is_global_redline`".to_string(),
                    ));
                }

                self.conn().execute(
                    "UPDATE nodes
                     SET detail = ?1,
                         status = ?2,
                         verdict_reason = ?3,
                         verdict_by = ?4,
                         is_global_redline = ?5,
                         source_tool = ?6,
                         source_session_id = ?7,
                         file_anchors_json = ?8,
                         confidence = ?9,
                         updated_at = ?10
                     WHERE id = ?11",
                    params![
                        new_detail,
                        new_status.as_str(),
                        new_verdict_reason,
                        input.verdict_by.as_str(),
                        bool_to_int(new_global),
                        new_source_tool.map(|t| t.as_str()),
                        new_source_session,
                        anchors_json,
                        new_confidence,
                        now,
                        existing.id,
                    ],
                )?;

                // Preserve BasedOn stale-cascade invariant if an auto update marks a node Rejected.
                if new_status == NodeStatus::Rejected && existing.status != NodeStatus::Rejected {
                    self.cascade_stale_dependents_in_tx(&existing.id, input.verdict_by, &now)?;
                }

                let topic_revision = if new_global {
                    let bumped = self.bump_active_topics_revision(
                        &existing.workspace_id,
                        Some(&existing.topic_id),
                    )?;
                    bumped
                        .into_iter()
                        .find(|(tid, _)| tid == &existing.topic_id)
                        .map(|(_, r)| r)
                        .unwrap_or(topic.revision + 1)
                } else {
                    self.bump_topic_revision(&existing.topic_id)?
                };

                let updated = self.get_node(&existing.id)?;
                return Ok(AutoUpsertResult::Updated {
                    node: updated,
                    topic_revision,
                });
            }

            // Create new unlocked node.
            let id = explicit_id.unwrap_or_else(|| Uuid::new_v4().to_string());
            let now = now_rfc3339();
            let status = input.status.unwrap_or(NodeStatus::Proposed);
            let anchors_json = serde_json::to_string(&input.file_anchors)?;

            self.conn().execute(
                "INSERT INTO nodes (
                    id, workspace_id, topic_id, kind, title, detail, status,
                    verdict_reason, verdict_by, is_global_redline, human_locked,
                    source_tool, source_session_id, file_anchors_json, confidence,
                    created_at, updated_at
                 ) VALUES (
                    ?1, ?2, ?3, ?4, ?5, ?6, ?7,
                    ?8, ?9, ?10, 0,
                    ?11, ?12, ?13, ?14,
                    ?15, ?15
                 )",
                params![
                    id,
                    input.workspace_id,
                    input.topic_id,
                    input.kind.as_str(),
                    title,
                    input.detail.trim(),
                    status.as_str(),
                    input.verdict_reason.as_deref().map(str::trim),
                    input.verdict_by.as_str(),
                    bool_to_int(input.is_global_redline),
                    input.source_tool.map(|t| t.as_str()),
                    input.source_session_id,
                    anchors_json,
                    input.confidence,
                    now,
                ],
            )?;

            let topic_revision = if input.is_global_redline {
                let bumped =
                    self.bump_active_topics_revision(&input.workspace_id, Some(&input.topic_id))?;
                bumped
                    .into_iter()
                    .find(|(tid, _)| tid == &input.topic_id)
                    .map(|(_, r)| r)
                    .unwrap_or(topic.revision + 1)
            } else {
                self.bump_topic_revision(&input.topic_id)?
            };

            let created = self.get_node(&id)?;
            Ok(AutoUpsertResult::Created {
                node: created,
                topic_revision,
            })
        })
    }

    /// Match a proposed action or design text against active topic `RedLine` nodes,
    /// topic `Rejected` non-red-line nodes, AND active workspace-level global `RedLine` nodes.
    ///
    /// Revoked (`Rejected`) `RedLine` nodes are excluded and never enforced as active constraints.
    /// Combines safe FTS5 BM25 retrieval with CJK bigram + English lexical/substring scoring
    /// so both Chinese and English proposals hit accurately without FTS5 syntax failures.
    pub fn check_redlines(
        &self,
        workspace_id: &str,
        topic_id: Option<&str>,
        proposal_text: &str,
        limit: usize,
    ) -> Result<Vec<RedlineMatch>> {
        let query = proposal_text.trim();
        if query.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }

        self.with_read_tx(|| {
            // 1. Collect all active red-line / rejected-proposal candidates in scope.
            let candidates = self.fetch_redline_candidates(workspace_id, topic_id)?;
            if candidates.is_empty() {
                return Ok(Vec::new());
            }

            // 2. Run safe FTS5 query to collect BM25 signals for matching candidate IDs.
            let mut fts_scores: HashMap<String, f64> = HashMap::new();
            if let Some(fts_expr) = build_safe_fts5_query(query) {
                let sql = match topic_id {
                    Some(_) => {
                        "SELECT n.id, -bm25(nodes_fts)
                         FROM nodes_fts f
                         JOIN nodes n ON n.rowid = f.rowid
                         WHERE nodes_fts MATCH ?1
                           AND n.workspace_id = ?2
                           AND (
                               (n.is_global_redline = 1 AND n.kind = 'red_line' AND n.status NOT IN ('rejected', 'superseded'))
                               OR (n.topic_id = ?3 AND (
                                   (n.kind = 'red_line' AND n.status NOT IN ('rejected', 'superseded'))
                                   OR (n.kind != 'red_line' AND n.status = 'rejected')
                               ))
                           )"
                    }
                    None => {
                        "SELECT n.id, -bm25(nodes_fts)
                         FROM nodes_fts f
                         JOIN nodes n ON n.rowid = f.rowid
                         WHERE nodes_fts MATCH ?1
                           AND n.workspace_id = ?2
                           AND n.is_global_redline = 1
                           AND n.kind = 'red_line'
                           AND n.status NOT IN ('rejected', 'superseded')"
                    }
                };
                if let Ok(mut stmt) = self.conn().prepare(sql) {
                    let row_mapper = |row: &rusqlite::Row<'_>| {
                        Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?))
                    };
                    let rows_res = match topic_id {
                        Some(tid) => {
                            stmt.query_map(params![fts_expr, workspace_id, tid], row_mapper)
                        }
                        None => stmt.query_map(params![fts_expr, workspace_id], row_mapper),
                    };
                    if let Ok(rows) = rows_res {
                        for (id, raw_bm25) in rows.flatten() {
                            let norm = raw_bm25.abs().max(0.5);
                            fts_scores.insert(id, norm);
                        }
                    }
                }
            }

            // 3. Extract Latin tokens & CJK bigrams from the proposal for hybrid lexical + CJK scoring.
            let query_lower = query.to_lowercase();
            let query_latin = extract_latin_tokens(query);
            let query_cjk_bigrams = extract_cjk_bigrams(query);

            let mut matches = Vec::new();
            for node in candidates {
                let is_active_global = node.is_global_redline
                    && node.kind == NodeKind::RedLine
                    && node.status != NodeStatus::Rejected
                    && node.status != NodeStatus::Superseded;

                let stripped_title = strip_redline_prefix(&node.title);
                let corpus = format!(
                    "{}\n{}\n{}\n{}",
                    stripped_title,
                    node.detail,
                    node.verdict_reason.as_deref().unwrap_or(""),
                    node.file_anchors.join(" ")
                );
                let corpus_lower = corpus.to_lowercase();
                let node_latin = extract_latin_tokens(&corpus);
                let node_cjk_bigrams = extract_cjk_bigrams(&corpus);

                let mut matched_terms: BTreeSet<String> = BTreeSet::new();
                let mut score = 0.0_f64;

                if let Some(&bm) = fts_scores.get(&node.id) {
                    score += 2.0 + bm.min(10.0);
                }

                for qtok in &query_latin {
                    if node_latin.contains(qtok) {
                        matched_terms.insert(qtok.clone());
                        score += 3.0;
                    } else if qtok.len() >= 5 {
                        if let Some(ntok) = node_latin.iter().find(|nt| {
                            nt.len() >= 5
                                && (nt.starts_with(qtok) || qtok.starts_with(nt.as_str()))
                        }) {
                            matched_terms.insert(ntok.clone());
                            score += 2.0;
                        }
                    }
                }

                for bg in &query_cjk_bigrams {
                    if node_cjk_bigrams.contains(bg) {
                        matched_terms.insert(bg.clone());
                        score += 2.5;
                    }
                }

                let clean_title = strip_redline_prefix(&node.title).to_lowercase();
                if clean_title.chars().count() >= 3 && query_lower.contains(&clean_title) {
                    matched_terms.insert(clean_title);
                    score += 6.0;
                }
                if query_lower.chars().count() >= 3 && corpus_lower.contains(&query_lower) {
                    matched_terms.insert(query_lower.clone());
                    score += 5.0;
                }

                if score <= 0.0 {
                    continue;
                }

                if is_active_global {
                    score += 0.5;
                }
                if node.human_locked {
                    score += 0.25;
                }

                let reason = node
                    .verdict_reason
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .or_else(|| {
                        let d = node.detail.trim();
                        if d.is_empty() {
                            None
                        } else {
                            Some(d)
                        }
                    })
                    .unwrap_or(&node.title)
                    .to_string();

                matches.push(RedlineMatch {
                    is_global: is_active_global,
                    node,
                    score,
                    matched_terms: matched_terms.into_iter().collect(),
                    reason,
                });
            }

            matches.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| b.is_global.cmp(&a.is_global))
                    .then_with(|| b.node.human_locked.cmp(&a.node.human_locked))
                    .then_with(|| b.node.updated_at.cmp(&a.node.updated_at))
                    .then_with(|| a.node.id.cmp(&b.node.id))
            });
            matches.truncate(limit);

            Ok(matches)
        })
    }

    fn fetch_redline_candidates(
        &self,
        workspace_id: &str,
        topic_id: Option<&str>,
    ) -> Result<Vec<Node>> {
        let mut by_id: BTreeMap<String, Node> = BTreeMap::new();

        for node in self.list_global_redlines(workspace_id)? {
            by_id.insert(node.id.clone(), node);
        }

        if let Some(tid) = topic_id {
            let mut stmt = self.conn().prepare(
                "SELECT id, workspace_id, topic_id, kind, title, detail, status,
                        verdict_reason, verdict_by, is_global_redline, human_locked,
                        source_tool, source_session_id, file_anchors_json, confidence,
                        created_at, updated_at
                 FROM nodes
                 WHERE workspace_id = ?1
                   AND topic_id = ?2
                   AND (
                       (kind = 'red_line' AND status NOT IN ('rejected', 'superseded'))
                       OR (kind != 'red_line' AND status = 'rejected')
                   )
                 ORDER BY id ASC",
            )?;
            let rows = stmt.query_map(params![workspace_id, tid], row_to_node)?;
            for row in rows {
                let node = row?;
                by_id.entry(node.id.clone()).or_insert(node);
            }
        }

        Ok(by_id.into_values().collect())
    }

    /// Compute the full causal neighborhood around `node_id` inside a consistent read transaction:
    /// - `ancestors`: upstream nodes reached via forward `BasedOn` / `PartOf` edges (`curr -> parent`)
    /// - `focus_node`: `node_id` itself
    /// - `dependents`: downstream nodes reached via reverse `BasedOn` / `PartOf` edges (`child -> curr`)
    /// - `edges`: all edges connecting any two nodes in `{focus_node} U ancestors U dependents`
    pub fn get_causal_chain(&self, node_id: &str) -> Result<CausalChain> {
        self.with_read_tx(|| {
            let focus_node = self.get_node(node_id)?;

            // Upstream BFS (`from_id == curr` -> `to_id`).
            let mut ancestor_ids = Vec::new();
            {
                let mut queue = VecDeque::new();
                let mut visited = HashSet::new();
                queue.push_back(focus_node.id.clone());
                visited.insert(focus_node.id.clone());

                let mut stmt = self.conn().prepare(
                    "SELECT to_id FROM edges
                     WHERE from_id = ?1 AND kind IN ('based_on', 'part_of')
                     ORDER BY id ASC",
                )?;
                while let Some(curr) = queue.pop_front() {
                    let parents: Vec<String> = stmt
                        .query_map(params![curr], |row| row.get(0))?
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    for pid in parents {
                        if visited.insert(pid.clone()) {
                            ancestor_ids.push(pid.clone());
                            queue.push_back(pid);
                        }
                    }
                }
            }

            // Downstream BFS (`to_id == curr` -> `from_id`).
            let mut dependent_ids = Vec::new();
            {
                let mut queue = VecDeque::new();
                let mut visited = HashSet::new();
                queue.push_back(focus_node.id.clone());
                visited.insert(focus_node.id.clone());

                let mut stmt = self.conn().prepare(
                    "SELECT from_id FROM edges
                     WHERE to_id = ?1 AND kind IN ('based_on', 'part_of')
                     ORDER BY id ASC",
                )?;
                while let Some(curr) = queue.pop_front() {
                    let children: Vec<String> = stmt
                        .query_map(params![curr], |row| row.get(0))?
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    for cid in children {
                        if visited.insert(cid.clone()) {
                            dependent_ids.push(cid.clone());
                            queue.push_back(cid);
                        }
                    }
                }
            }

            let mut ancestors = Vec::with_capacity(ancestor_ids.len());
            for aid in &ancestor_ids {
                ancestors.push(self.get_node(aid)?);
            }

            let mut dependents = Vec::with_capacity(dependent_ids.len());
            for did in &dependent_ids {
                dependents.push(self.get_node(did)?);
            }

            let mut all_ids = Vec::with_capacity(1 + ancestor_ids.len() + dependent_ids.len());
            all_ids.push(focus_node.id.clone());
            all_ids.extend(ancestor_ids);
            all_ids.extend(dependent_ids);

            let edges = self.list_edges_between(&all_ids)?;

            Ok(CausalChain {
                focus_node,
                ancestors,
                dependents,
                edges,
            })
        })
    }
}

// =============================================================================
// Internal Normalization & Lexical Helpers
// =============================================================================

/// Normalizes text for deterministic deduplication (trim, collapse whitespace, Unicode lowercase).
pub(crate) fn normalize_key(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn format_redline_title(rejected_title: &str) -> String {
    let trimmed = rejected_title.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("do not:")
        || lower.starts_with("avoid:")
        || trimmed.starts_with("禁止")
        || trimmed.starts_with("不要")
    {
        trimmed.to_string()
    } else {
        format!("Do not: {trimmed}")
    }
}

fn strip_redline_prefix(title: &str) -> &str {
    let mut cur = title.trim();
    loop {
        let mut stripped = None;
        for ascii_prefix in [
            "do not:", "don't:", "avoid:", "never:", "do not ", "don't ", "avoid ", "never ",
        ] {
            if cur.len() >= ascii_prefix.len()
                && cur.is_char_boundary(ascii_prefix.len())
                && cur[..ascii_prefix.len()].eq_ignore_ascii_case(ascii_prefix)
            {
                stripped = Some(cur[ascii_prefix.len()..].trim());
                break;
            }
        }
        if stripped.is_none() {
            for cjk_prefix in [
                "禁止：", "禁止:", "禁止", "严禁：", "严禁:", "严禁", "不要：", "不要:", "不要",
                "切勿：", "切勿:", "切勿", "不得：", "不得:", "不得",
            ] {
                if let Some(rest) = cur.strip_prefix(cjk_prefix) {
                    stripped = Some(rest.trim());
                    break;
                }
            }
        }
        match stripped {
            Some(next) if !next.is_empty() && next.len() < cur.len() => cur = next,
            _ => break,
        }
    }
    cur
}

fn merge_unique_strings(existing: &[String], incoming: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(existing.len() + incoming.len());
    let mut seen = HashSet::new();
    for s in existing.iter().chain(incoming.iter()) {
        let trimmed = s.trim();
        if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn extract_latin_tokens(text: &str) -> BTreeSet<String> {
    let mut tokens = BTreeSet::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            current.push(ch.to_ascii_lowercase());
        } else if !current.is_empty() {
            let tok = std::mem::take(&mut current);
            if tok.len() >= 2 && !is_english_stopword(&tok) {
                tokens.insert(tok);
            }
        }
    }
    if current.len() >= 2 && !is_english_stopword(&current) {
        tokens.insert(current);
    }
    tokens
}

fn extract_cjk_bigrams(text: &str) -> BTreeSet<String> {
    let mut bigrams = BTreeSet::new();
    let mut run: Vec<char> = Vec::new();

    for ch in text.chars() {
        if is_cjk_letter(ch) {
            run.push(ch);
        } else if !run.is_empty() {
            emit_cjk_bigrams(&run, &mut bigrams);
            run.clear();
        }
    }
    if !run.is_empty() {
        emit_cjk_bigrams(&run, &mut bigrams);
    }
    bigrams
}

fn emit_cjk_bigrams(run: &[char], out: &mut BTreeSet<String>) {
    if run.len() < 2 {
        return;
    }
    for pair in run.windows(2) {
        if is_cjk_stopchar(pair[0]) && is_cjk_stopchar(pair[1]) {
            continue;
        }
        let mut s = String::with_capacity(8);
        s.push(pair[0]);
        s.push(pair[1]);
        if is_cjk_prohibition_token(&s) {
            continue;
        }
        out.insert(s);
    }
}

fn is_cjk_stopchar(ch: char) -> bool {
    matches!(
        ch,
        '的' | '了'
            | '和'
            | '是'
            | '在'
            | '把'
            | '将'
            | '对'
            | '与'
            | '为'
            | '要'
            | '这'
            | '那'
            | '个'
            | '中'
            | '之'
            | '也'
            | '都'
            | '就'
    )
}
