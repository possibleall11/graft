//! Deterministic `<50ms` Brief compiler (zero LLM calls) and opt-in atomic
//! project export (`<target_dir>/.graft/BRIEF.md` + `graph.json`).

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::config_bridge::atomic_write_bytes_no_follow;
use crate::db::{is_cjk_char, GraftStore};
use crate::error::{GraftError, Result};
use crate::models::{
    BriefSectionStats, CompiledBrief, EdgeKind, ExportResult, Node, NodeKind, NodeStatus, VerdictBy,
};
use crate::DEFAULT_BRIEF_TOKEN_BUDGET;

/// Conservative, deterministic, CJK-aware token count estimator (0 allocations, O(n)).
///
/// - CJK ideographs / kana / hangul / fullwidth punctuation are weighted at ~1.5 tokens/char
///   (conservative across Claude/GPT tokenizers so Chinese briefs never blow budgets).
/// - Non-CJK (ASCII/Latin/code) characters are weighted at ~4 chars/token.
pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let mut cjk_chars: usize = 0;
    let mut other_chars: usize = 0;
    for ch in text.chars() {
        if is_cjk_char(ch) {
            cjk_chars += 1;
        } else {
            other_chars += 1;
        }
    }
    let cjk_tokens = (cjk_chars * 3).div_ceil(2);
    let other_tokens = other_chars.div_ceil(4);
    (cjk_tokens + other_tokens).max(1)
}

const SECTION_GOAL: &str = "[GOAL]";
const SECTION_REDLINES: &str = "[REJECTED & RED-LINES — DO NOT RE-PROPOSE]";
const SECTION_ACCEPTED: &str = "[ACCEPTED SPINE]";
const SECTION_STALE: &str = "[STALE — NEEDS RE-THINK]";
const SECTION_FRONTIER: &str = "[OPEN FRONTIER — NEXT FOCUS]";

/// Maximum UTF-8 user-content characters scanned when parsing a pasted Graft Brief header
/// (after skipping Codex/agent wrapper blocks like `<INSTRUCTIONS>` and `<environment_context>`).
const MAX_ROUTING_SCAN_CHARS: usize = 32_768;

/// Hard upper bound on total raw characters examined (including skipped system wrapper blocks)
/// so multi-megabyte transcripts remain strictly O(1) bounded.
const MAX_TOTAL_RAW_SCAN_CHARS: usize = 262_144;

/// Maximum lines scanned after a legacy `Graft Brief` heading when looking for `Workspace:`.
const MAX_LEGACY_HEADER_LOOKAHEAD_LINES: usize = 4;

/// Routing reference extracted from a pasted Graft Brief preamble so a newly opened
/// Antigravity / Codex / Claude session can be routed back to its original workspace
/// and topic on Turn 0.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BriefRoutingRef {
    pub workspace_id: Option<String>,
    pub topic_id: Option<String>,
    pub workspace_name: Option<String>,
}

/// Parse routing metadata from the bounded prefix of a user message containing a raw or
/// Markdown-escaped (e.g. Codex Desktop) Graft Brief.
///
/// Runs a single bounded, CommonMark-fence-aware pass over the input so wrapper skipping,
/// `<USER_REQUEST>` unwrapping, backslash/hard-break unescaping, and fenced code blocks
/// stay strictly synchronized:
/// - Skips top-level `<INSTRUCTIONS>...</INSTRUCTIONS>` and
///   `<environment_context>...</environment_context>` wrapper blocks outside code fences.
/// - Unwraps line-start `<USER_REQUEST>` / line-end `</USER_REQUEST>` (raw or escaped)
///   strictly outside code fences and before opening fence checks.
/// - Handles CommonMark backslash escapes and trailing-`\` hard line breaks, skipping all
///   lines inside CommonMark fenced (```` ``` ```` / `~~~`) and indented code blocks.
/// - Primary match: standalone `graft-ref: <workspace_uuid> / <topic_uuid>` line with strict
///   hyphenated UUID validation (normalized to lowercase).
/// - Legacy fallback: `Graft Brief` heading line followed in the header block by
///   `Workspace: <name>` (stopping at `|` or newline, trimming whitespace, rejecting
///   empty or control-character values).
/// - Returns `None` for normal prose or quoted briefs inside code blocks/blockquotes.
pub fn parse_brief_routing_ref(text: &str) -> Option<BriefRoutingRef> {
    let raw_slice = take_prefix_chars(text, MAX_TOTAL_RAW_SCAN_CHARS);
    let raw_truncated = raw_slice.len() < text.len();

    let mut pos: usize = 0;
    let mut kept_chars: usize = 0;
    let mut active_fence: Option<(char, usize)> = None;
    let mut exact_ids: Option<(String, String)> = None;
    let mut workspace_name: Option<String> = None;
    let mut header_lookahead: usize = 0;

    while pos < raw_slice.len() {
        let rem = &raw_slice[pos..];

        // 1. Strictly outside active code fences, skip top-level `<INSTRUCTIONS>` and
        //    `<environment_context>` wrapper blocks without consuming `kept_chars`.
        if active_fence.is_none() {
            if let Some(unindented) = strip_non_code_indent(rem) {
                if let Some((open_len, close_tag)) = match_skipped_wrapper_open(unindented) {
                    let indent_bytes = rem.len() - unindented.len();
                    let body_start = pos + indent_bytes + open_len;
                    if let Some(rel_close) =
                        find_ascii_ignore_case(&raw_slice[body_start..], close_tag)
                    {
                        pos = body_start + rel_close + close_tag.len();
                        header_lookahead = 0;
                        continue;
                    } else {
                        break;
                    }
                }
            }
        }

        // 2. Read the next line and enforce bounded scan & mid-line truncation guards.
        let (line_content, line_with_eol) = next_line_span(rem);
        let line_end = pos + line_with_eol.len();
        let has_eol = line_with_eol.len() > line_content.len();

        if line_end == raw_slice.len() && raw_truncated && !has_eol {
            let next_ch = text[raw_slice.len()..].chars().next();
            if !matches!(next_ch, Some('\n' | '\r')) {
                break;
            }
        }

        let content_chars = line_content.chars().count();
        if content_chars > MAX_ROUTING_SCAN_CHARS.saturating_sub(kept_chars) {
            // Line would be cut mid-line at `MAX_ROUTING_SCAN_CHARS` -> drop partial line.
            break;
        }
        kept_chars = kept_chars.saturating_add(line_with_eol.chars().count());
        pos = line_end;

        // 3. Inside an active fenced code block: NEVER strip `<USER_REQUEST>` / `</USER_REQUEST>`
        //    and NEVER parse routing markers; only check for a valid closing fence (unescaping
        //    backslash punctuation / trailing-`\` hard breaks so raw and Codex-escaped fences
        //    stay 100% synchronized).
        if let Some((open_char, open_len)) = active_fence {
            if let Some(unindented) = strip_non_code_indent(line_content) {
                let candidate = if unindented.contains('\\') {
                    Cow::Owned(unescape_markdown_punctuation(unindented))
                } else {
                    Cow::Borrowed(unindented)
                };
                if is_fence_close(&candidate, open_char, open_len) {
                    active_fence = None;
                }
            }
            if kept_chars >= MAX_ROUTING_SCAN_CHARS {
                break;
            }
            continue;
        }

        // 4. Outside code fences: unwrap raw `<USER_REQUEST>` / `</USER_REQUEST>` at line
        //    boundaries (preserving trailing-`\` hard breaks before `</USER_REQUEST>`),
        //    unescape Markdown punctuation / hard breaks, then unwrap any Codex-escaped
        //    `\<USER\_REQUEST\>` / `\<\/USER\_REQUEST\>` at line boundaries.
        let pre_unwrapped = strip_user_request_line_tags(line_content);
        let unescaped = if pre_unwrapped.contains('\\') {
            Cow::Owned(unescape_markdown_punctuation(pre_unwrapped))
        } else {
            Cow::Borrowed(pre_unwrapped)
        };
        let normalized_line = strip_user_request_line_tags(&unescaped);

        // 5. Check for opening CommonMark fenced code block AFTER unwrapping top-level
        //    `<USER_REQUEST>` and unescaping Codex-escaped fences.
        if let Some(fence_line) = strip_non_code_indent(normalized_line) {
            if let Some(fence) = parse_fence_open(fence_line) {
                active_fence = Some(fence);
                header_lookahead = 0;
                if kept_chars >= MAX_ROUTING_SCAN_CHARS {
                    break;
                }
                continue;
            }
        }

        // 6. Parse exact `graft-ref:` and legacy `Graft Brief` + `Workspace:` header.
        if exact_ids.is_none() {
            if let Some(ids) = parse_graft_ref_line(normalized_line) {
                exact_ids = Some(ids);
            }
        }

        if workspace_name.is_none() {
            if is_graft_brief_header_line(normalized_line) {
                header_lookahead = MAX_LEGACY_HEADER_LOOKAHEAD_LINES;
            } else if header_lookahead > 0 {
                if normalized_line.trim().is_empty() {
                    header_lookahead -= 1;
                } else {
                    match strip_non_code_indent(normalized_line) {
                        None => {
                            // CommonMark indented code block inside header lookahead.
                            header_lookahead = 0;
                        }
                        Some(unindented) if unindented.starts_with('#') => {
                            header_lookahead = 0;
                        }
                        Some(_) => {
                            if let Some(name) = parse_workspace_header_line(normalized_line) {
                                workspace_name = Some(name);
                                header_lookahead = 0;
                            } else {
                                header_lookahead -= 1;
                            }
                        }
                    }
                }
            }
        }

        if (exact_ids.is_some() && workspace_name.is_some()) || kept_chars >= MAX_ROUTING_SCAN_CHARS
        {
            break;
        }
    }

    match exact_ids {
        Some((workspace_id, topic_id)) => Some(BriefRoutingRef {
            workspace_id: Some(workspace_id),
            topic_id: Some(topic_id),
            workspace_name,
        }),
        None => workspace_name.map(|name| BriefRoutingRef {
            workspace_id: None,
            topic_id: None,
            workspace_name: Some(name),
        }),
    }
}

struct CandidateLine {
    node_id: String,
    full_line: String,
    compact_line: String,
}

impl GraftStore {
    /// Deterministically compile a Topic's reasoning graph into a tightly budgeted
    /// Markdown handoff / sawtooth fold brief with zero LLM calls (`<50ms` even on 500 nodes).
    ///
    /// Strictly guarantees `estimated_tokens <= token_budget` for every budget (including tiny
    /// budgets like `0`, `20`, `50` and verbose CJK inputs) without panicking on UTF-8 boundaries.
    ///
    /// Retention priority under tight budgets:
    /// 1. Primary `[GOAL]` (capped so it cannot starve red-lines)
    /// 2. `[REJECTED & RED-LINES — DO NOT RE-PROPOSE]` (highest retention priority, including
    ///    workspace global red-lines and exact rejection reasons)
    /// 3. Additional `[GOAL]` entries (if multiple)
    /// 4. `[ACCEPTED SPINE]` (prioritizing `focus_node_id` causal branch, human locks & file anchors)
    /// 5. `[STALE — NEEDS RE-THINK]` (citing which rejected upstream caused staleness)
    /// 6. `[OPEN FRONTIER — NEXT FOCUS]` (unresolved gaps and pending proposals)
    ///
    /// Final Markdown is always emitted in canonical section order and is byte-for-byte
    /// deterministic for identical graph states (preserving upstream Prompt Cache prefixes).
    pub fn compile_brief(
        &self,
        workspace_id: &str,
        topic_id: &str,
        focus_node_id: Option<&str>,
        token_budget: usize,
    ) -> Result<CompiledBrief> {
        let start = Instant::now();

        let (workspace, topic, topic_nodes, global_redlines, edges) = self.with_read_tx(|| {
            let workspace = self.get_workspace(workspace_id)?;
            let topic = self.get_topic(topic_id)?;
            if topic.workspace_id != workspace.id {
                return Err(GraftError::InvalidInput(format!(
                    "topic `{topic_id}` does not belong to workspace `{workspace_id}`"
                )));
            }
            let topic_nodes = self.list_nodes(topic_id)?;
            let global_redlines = self.list_global_redlines(workspace_id)?;
            let edges = self.list_edges(topic_id)?;
            Ok((workspace, topic, topic_nodes, global_redlines, edges))
        })?;

        // Build in-memory indexes for O(V + E) graph traversal without further SQL queries.
        let mut nodes_by_id: HashMap<&str, &Node> =
            HashMap::with_capacity(topic_nodes.len() + global_redlines.len());
        for n in &topic_nodes {
            nodes_by_id.insert(n.id.as_str(), n);
        }
        for gr in &global_redlines {
            nodes_by_id.entry(gr.id.as_str()).or_insert(gr);
        }

        let mut forward_based_on: HashMap<&str, Vec<&str>> = HashMap::new();
        let mut forward_dag: HashMap<&str, Vec<&str>> = HashMap::new();
        let mut reverse_dag: HashMap<&str, Vec<&str>> = HashMap::new();

        for edge in &edges {
            if edge.kind == EdgeKind::BasedOn {
                forward_based_on
                    .entry(edge.from_id.as_str())
                    .or_default()
                    .push(edge.to_id.as_str());
            }
            if edge.kind.is_dag_constrained() {
                forward_dag
                    .entry(edge.from_id.as_str())
                    .or_default()
                    .push(edge.to_id.as_str());
                reverse_dag
                    .entry(edge.to_id.as_str())
                    .or_default()
                    .push(edge.from_id.as_str());
            }
        }

        let focus_branch = compute_focus_branch(focus_node_id, &forward_dag, &reverse_dag);

        // Partition nodes deterministically into the five sections.
        let mut goals: Vec<&Node> = Vec::new();
        let mut redlines_map: BTreeMap<&str, &Node> = BTreeMap::new();
        let mut accepted_spine: Vec<&Node> = Vec::new();
        let mut stale_nodes: Vec<&Node> = Vec::new();
        let mut frontier_nodes: Vec<&Node> = Vec::new();

        for gr in &global_redlines {
            redlines_map.insert(gr.id.as_str(), gr);
        }

        for node in &topic_nodes {
            if node.status == NodeStatus::Superseded {
                continue;
            }
            // A revoked (`Rejected`) RedLine must NOT be emitted as an active constraint.
            if node.kind == NodeKind::RedLine && node.status == NodeStatus::Rejected {
                continue;
            }
            if node.is_global_redline && node.kind == NodeKind::RedLine {
                redlines_map.insert(node.id.as_str(), node);
                continue;
            }
            if node.status == NodeStatus::Rejected || node.kind == NodeKind::RedLine {
                redlines_map.insert(node.id.as_str(), node);
                continue;
            }
            if node.status == NodeStatus::Stale {
                stale_nodes.push(node);
                continue;
            }

            match node.kind {
                NodeKind::Goal => {
                    if matches!(node.status, NodeStatus::Accepted | NodeStatus::Proposed) {
                        goals.push(node);
                    } else if node.status == NodeStatus::Completed {
                        accepted_spine.push(node);
                    }
                }
                NodeKind::Premise | NodeKind::Proposal => match node.status {
                    NodeStatus::Accepted | NodeStatus::Completed => accepted_spine.push(node),
                    NodeStatus::Proposed => frontier_nodes.push(node),
                    _ => {}
                },
                NodeKind::Gap => match node.status {
                    NodeStatus::Proposed | NodeStatus::Accepted => frontier_nodes.push(node),
                    NodeStatus::Completed => accepted_spine.push(node),
                    _ => {}
                },
                NodeKind::RedLine => {
                    redlines_map.insert(node.id.as_str(), node);
                }
            }
        }

        // Deterministic priority sorting for each section.
        goals.sort_by(|a, b| {
            b.human_locked
                .cmp(&a.human_locked)
                .then_with(|| {
                    (b.status == NodeStatus::Accepted).cmp(&(a.status == NodeStatus::Accepted))
                })
                .then_with(|| a.created_at.cmp(&b.created_at))
                .then_with(|| a.id.cmp(&b.id))
        });

        let mut redlines: Vec<&Node> = redlines_map.into_values().collect();
        redlines.sort_by(|a, b| {
            redline_tier(a)
                .cmp(&redline_tier(b))
                .then_with(|| b.human_locked.cmp(&a.human_locked))
                .then_with(|| b.updated_at.cmp(&a.updated_at))
                .then_with(|| a.id.cmp(&b.id))
        });

        accepted_spine.sort_by(|a, b| {
            let a_focus = focus_branch.contains(a.id.as_str());
            let b_focus = focus_branch.contains(b.id.as_str());
            b_focus
                .cmp(&a_focus)
                .then_with(|| b.human_locked.cmp(&a.human_locked))
                .then_with(|| (!b.file_anchors.is_empty()).cmp(&(!a.file_anchors.is_empty())))
                .then_with(|| (b.kind == NodeKind::Premise).cmp(&(a.kind == NodeKind::Premise)))
                .then_with(|| {
                    (b.status == NodeStatus::Accepted).cmp(&(a.status == NodeStatus::Accepted))
                })
                .then_with(|| b.updated_at.cmp(&a.updated_at))
                .then_with(|| a.id.cmp(&b.id))
        });

        stale_nodes.sort_by(|a, b| {
            let a_focus = focus_branch.contains(a.id.as_str());
            let b_focus = focus_branch.contains(b.id.as_str());
            b_focus
                .cmp(&a_focus)
                .then_with(|| b.human_locked.cmp(&a.human_locked))
                .then_with(|| b.updated_at.cmp(&a.updated_at))
                .then_with(|| a.id.cmp(&b.id))
        });

        frontier_nodes.sort_by(|a, b| {
            let a_exact = focus_node_id == Some(a.id.as_str());
            let b_exact = focus_node_id == Some(b.id.as_str());
            let a_focus = focus_branch.contains(a.id.as_str());
            let b_focus = focus_branch.contains(b.id.as_str());
            b_exact
                .cmp(&a_exact)
                .then_with(|| b_focus.cmp(&a_focus))
                .then_with(|| (b.kind == NodeKind::Gap).cmp(&(a.kind == NodeKind::Gap)))
                .then_with(|| b.human_locked.cmp(&a.human_locked))
                .then_with(|| (!b.file_anchors.is_empty()).cmp(&(!a.file_anchors.is_empty())))
                .then_with(|| b.updated_at.cmp(&a.updated_at))
                .then_with(|| a.id.cmp(&b.id))
        });

        // Pre-format each candidate line (full & compact variants).
        let goal_lines: Vec<CandidateLine> = goals.iter().map(|n| format_goal_line(n)).collect();
        let redline_lines: Vec<CandidateLine> =
            redlines.iter().map(|n| format_redline_line(n)).collect();
        let accepted_lines: Vec<CandidateLine> = accepted_spine
            .iter()
            .map(|n| format_accepted_line(n, focus_branch.contains(n.id.as_str())))
            .collect();
        let stale_lines: Vec<CandidateLine> = stale_nodes
            .iter()
            .map(|n| format_stale_line(n, &forward_based_on, &nodes_by_id))
            .collect();
        let frontier_lines: Vec<CandidateLine> = frontier_nodes
            .iter()
            .map(|n| format_frontier_line(n, focus_node_id == Some(n.id.as_str())))
            .collect();

        let total_candidates = goal_lines.len()
            + redline_lines.len()
            + accepted_lines.len()
            + stale_lines.len()
            + frontier_lines.len();

        // Handle zero budget cleanly right away.
        if token_budget == 0 {
            let section_stats = vec![
                BriefSectionStats {
                    name: "goal".to_string(),
                    included_count: 0,
                    omitted_count: goal_lines.len(),
                    estimated_tokens: 0,
                },
                BriefSectionStats {
                    name: "rejected_and_redlines".to_string(),
                    included_count: 0,
                    omitted_count: redline_lines.len(),
                    estimated_tokens: 0,
                },
                BriefSectionStats {
                    name: "accepted_spine".to_string(),
                    included_count: 0,
                    omitted_count: accepted_lines.len(),
                    estimated_tokens: 0,
                },
                BriefSectionStats {
                    name: "stale".to_string(),
                    included_count: 0,
                    omitted_count: stale_lines.len(),
                    estimated_tokens: 0,
                },
                BriefSectionStats {
                    name: "open_frontier".to_string(),
                    included_count: 0,
                    omitted_count: frontier_lines.len(),
                    estimated_tokens: 0,
                },
            ];
            return Ok(CompiledBrief {
                workspace_id: workspace.id,
                workspace_name: workspace.name,
                topic_id: topic.id,
                topic_title: topic.title,
                revision: topic.revision,
                token_budget: 0,
                estimated_tokens: 0,
                rendered_markdown: String::new(),
                included_node_ids: Vec::new(),
                truncated_count: total_candidates,
                section_stats,
                compile_time_ms: start.elapsed().as_millis() as u64,
            });
        }

        // Build budget-bounded header preamble (never allowed to exceed token_budget or
        // starve critical red-lines when topic/workspace names are long CJK strings).
        let preamble = build_bounded_preamble(
            &workspace.id,
            &topic.id,
            &topic.title,
            &workspace.name,
            topic.revision,
            &topic.summary,
            token_budget,
            total_candidates > 0,
        );

        let footer_reserve = if total_candidates > 0 && token_budget >= 120 {
            16
        } else {
            0
        };
        let effective_budget = token_budget.saturating_sub(footer_reserve);
        let mut used_tokens = estimate_tokens(&preamble);

        let mut chosen_goals: Vec<(String, String)> = Vec::new();
        let mut chosen_redlines: Vec<(String, String)> = Vec::new();
        let mut chosen_accepted: Vec<(String, String)> = Vec::new();
        let mut chosen_stale: Vec<(String, String)> = Vec::new();
        let mut chosen_frontier: Vec<(String, String)> = Vec::new();

        // Priority 1: Primary Goal (strictly capped by `goal_allowance` so it can NEVER starve
        // `[REJECTED & RED-LINES]` on tight budgets).
        if let Some(first_goal) = goal_lines.first() {
            let header_cost = estimate_tokens(&format!("\n## {SECTION_GOAL}\n"));
            let remaining = effective_budget.saturating_sub(used_tokens);
            let redline_reserve = if redline_lines.is_empty() {
                0
            } else {
                // Reserve at least 60% of remaining budget for REJECTED & RED-LINES.
                pct_ceil(remaining, 60)
            };
            let goal_allowance = effective_budget.saturating_sub(redline_reserve);
            let full_cost = header_cost
                .saturating_add(estimate_tokens(&first_goal.full_line))
                .saturating_add(1);
            let compact_cost = header_cost
                .saturating_add(estimate_tokens(&first_goal.compact_line))
                .saturating_add(1);

            if used_tokens.saturating_add(full_cost) <= goal_allowance {
                used_tokens = used_tokens.saturating_add(full_cost);
                chosen_goals.push((first_goal.node_id.clone(), first_goal.full_line.clone()));
            } else if used_tokens.saturating_add(compact_cost) <= goal_allowance {
                used_tokens = used_tokens.saturating_add(compact_cost);
                chosen_goals.push((first_goal.node_id.clone(), first_goal.compact_line.clone()));
            } else {
                let avail_for_line =
                    goal_allowance.saturating_sub(used_tokens.saturating_add(header_cost).saturating_add(1));
                if avail_for_line >= 6 {
                    let trimmed = truncate_to_token_budget(&first_goal.compact_line, avail_for_line);
                    if !trimmed.is_empty() {
                        used_tokens = used_tokens
                            .saturating_add(header_cost)
                            .saturating_add(estimate_tokens(&trimmed))
                            .saturating_add(1);
                        chosen_goals.push((first_goal.node_id.clone(), trimmed));
                    }
                }
            }
        }

        // Priority 2: `[REJECTED & RED-LINES — DO NOT RE-PROPOSE]` (highest retention priority;
        // dynamically char-boundary-truncated when a single verbose CJK redline exceeds remaining budget).
        pack_section_with_header_state(
            SECTION_REDLINES,
            &redline_lines,
            effective_budget,
            &mut used_tokens,
            &mut chosen_redlines,
            false,
            true,
            true,
        );

        // Priority 3: Retry primary `goal_lines[0]` if it didn't fit `goal_allowance` in
        // Priority 1, and only emit secondary goals once the primary goal is included.
        if chosen_goals.is_empty() && !goal_lines.is_empty() {
            pack_section_with_header_state(
                SECTION_GOAL,
                &goal_lines[..1],
                effective_budget,
                &mut used_tokens,
                &mut chosen_goals,
                false,
                true,
                true,
            );
        }
        if !chosen_goals.is_empty() && goal_lines.len() > 1 {
            pack_section_with_header_state(
                SECTION_GOAL,
                &goal_lines[1..],
                effective_budget,
                &mut used_tokens,
                &mut chosen_goals,
                true,
                true,
                false,
            );
        }

        // Priority 4: `[ACCEPTED SPINE]`
        pack_section_with_header_state(
            SECTION_ACCEPTED,
            &accepted_lines,
            effective_budget,
            &mut used_tokens,
            &mut chosen_accepted,
            false,
            true,
            false,
        );

        // Priority 5: `[STALE — NEEDS RE-THINK]`
        pack_section_with_header_state(
            SECTION_STALE,
            &stale_lines,
            effective_budget,
            &mut used_tokens,
            &mut chosen_stale,
            false,
            true,
            false,
        );

        // Priority 6: `[OPEN FRONTIER — NEXT FOCUS]`
        pack_section_with_header_state(
            SECTION_FRONTIER,
            &frontier_lines,
            effective_budget,
            &mut used_tokens,
            &mut chosen_frontier,
            false,
            true,
            false,
        );

        // Assemble final Markdown in canonical visual order.
        let mut rendered = preamble;
        let mut included_node_ids = Vec::new();
        let mut section_stats = Vec::with_capacity(5);
        let mut truncated_count: usize = 0;

        let sections_in_order = [
            ("goal", SECTION_GOAL, &chosen_goals, goal_lines.len()),
            (
                "rejected_and_redlines",
                SECTION_REDLINES,
                &chosen_redlines,
                redline_lines.len(),
            ),
            (
                "accepted_spine",
                SECTION_ACCEPTED,
                &chosen_accepted,
                accepted_lines.len(),
            ),
            ("stale", SECTION_STALE, &chosen_stale, stale_lines.len()),
            (
                "open_frontier",
                SECTION_FRONTIER,
                &chosen_frontier,
                frontier_lines.len(),
            ),
        ];

        for (stat_name, heading, chosen, total_in_section) in sections_in_order {
            let omitted = total_in_section.saturating_sub(chosen.len());
            truncated_count += omitted;

            if chosen.is_empty() {
                section_stats.push(BriefSectionStats {
                    name: stat_name.to_string(),
                    included_count: 0,
                    omitted_count: omitted,
                    estimated_tokens: 0,
                });
                continue;
            }

            let mut block = format!("\n## {heading}\n");
            for (nid, line) in chosen {
                included_node_ids.push(nid.clone());
                block.push_str(line);
                block.push('\n');
            }
            let block_tokens = estimate_tokens(&block);
            rendered.push_str(&block);

            section_stats.push(BriefSectionStats {
                name: stat_name.to_string(),
                included_count: chosen.len(),
                omitted_count: omitted,
                estimated_tokens: block_tokens,
            });
        }

        if truncated_count > 0 {
            let footer = format!(
                "\n_({truncated_count} lower-priority node(s) omitted to fit {token_budget}-token budget.)_\n"
            );
            if estimate_tokens(&rendered) + estimate_tokens(&footer) <= token_budget {
                rendered.push_str(&footer);
            }
        }

        // Unbreakable final budget invariant across all budgets & Unicode inputs.
        if estimate_tokens(&rendered) > token_budget {
            rendered = truncate_to_token_budget(&rendered, token_budget);
        }

        let estimated_tokens = estimate_tokens(&rendered);
        let compile_time_ms = start.elapsed().as_millis() as u64;

        Ok(CompiledBrief {
            workspace_id: workspace.id,
            workspace_name: workspace.name,
            topic_id: topic.id,
            topic_title: topic.title,
            revision: topic.revision,
            token_budget,
            estimated_tokens,
            rendered_markdown: rendered,
            included_node_ids,
            truncated_count,
            section_stats,
            compile_time_ms,
        })
    }

    /// Explicitly export a Topic's compiled brief and full reasoning graph to
    /// `<target_dir>/.graft/BRIEF.md` and `<target_dir>/.graft/graph.json` atomically.
    ///
    /// Target repositories are NEVER modified outside of explicit calls to this method.
    pub fn export_to_project(
        &self,
        workspace_id: &str,
        topic_id: &str,
        target_dir: impl AsRef<Path>,
    ) -> Result<ExportResult> {
        self.export_to_project_with_budget(
            workspace_id,
            topic_id,
            target_dir,
            DEFAULT_BRIEF_TOKEN_BUDGET,
        )
    }

    /// Explicitly export a Topic's compiled brief (with a custom token budget) and graph JSON
    /// to `<target_dir>/.graft/BRIEF.md` and `<target_dir>/.graft/graph.json` atomically,
    /// reading both from a single consistent SQLite snapshot so `BRIEF.md` and `graph.json`
    /// always share the exact same revision.
    pub fn export_to_project_with_budget(
        &self,
        workspace_id: &str,
        topic_id: &str,
        target_dir: impl AsRef<Path>,
        token_budget: usize,
    ) -> Result<ExportResult> {
        let target_ref = target_dir.as_ref();
        if target_ref.as_os_str().to_string_lossy().trim().is_empty() {
            return Err(GraftError::InvalidInput(
                "export target_dir cannot be empty".to_string(),
            ));
        }
        if !target_ref.is_dir() {
            return Err(GraftError::InvalidInput(format!(
                "export target_dir `{}` does not exist or is not a directory",
                target_ref.display()
            )));
        }

        let canon_root = std::fs::canonicalize(target_ref)?;
        let graft_dir = canon_root.join(".graft");

        // Pre-validate existing `.graft` and output paths WITHOUT creating `.graft` yet,
        // so failed DB lookups/validation never leave an orphan `.graft` directory behind.
        match std::fs::symlink_metadata(&graft_dir) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(GraftError::InvalidInput(format!(
                        "refusing to export through symlinked directory `{}`",
                        graft_dir.display()
                    )));
                }
                if !meta.is_dir() {
                    return Err(GraftError::InvalidInput(format!(
                        "export path `{}` exists and is not a directory",
                        graft_dir.display()
                    )));
                }
                let canon_existing = std::fs::canonicalize(&graft_dir)?;
                if !canon_existing.starts_with(&canon_root)
                    || canon_existing != canon_root.join(".graft")
                {
                    return Err(GraftError::InvalidInput(format!(
                        "export directory `{}` escaped target_dir `{}`",
                        canon_existing.display(),
                        canon_root.display()
                    )));
                }
                validate_export_file_targets(&canon_existing)?;
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(GraftError::Io(err)),
        }

        // Compile brief, snapshot graph, and serialize JSON BEFORE creating `.graft` on disk.
        let (brief, graph) = self.with_read_tx(|| {
            let brief = self.compile_brief(workspace_id, topic_id, None, token_budget)?;
            let graph = self.get_topic_graph(workspace_id, topic_id)?;
            Ok((brief, graph))
        })?;
        let graph_json = serde_json::to_string_pretty(&graph)?;

        // Create `.graft` if missing (handling concurrent AlreadyExists) and re-validate containment.
        match std::fs::create_dir(&graft_dir) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(GraftError::Io(err)),
        }

        let meta = std::fs::symlink_metadata(&graft_dir)?;
        if meta.file_type().is_symlink() {
            return Err(GraftError::InvalidInput(format!(
                "refusing to export through symlinked directory `{}`",
                graft_dir.display()
            )));
        }
        if !meta.is_dir() {
            return Err(GraftError::InvalidInput(format!(
                "export path `{}` exists and is not a directory",
                graft_dir.display()
            )));
        }

        let canon_graft_dir = std::fs::canonicalize(&graft_dir)?;
        if !canon_graft_dir.starts_with(&canon_root) || canon_graft_dir != canon_root.join(".graft")
        {
            return Err(GraftError::InvalidInput(format!(
                "export directory `{}` escaped target_dir `{}`",
                canon_graft_dir.display(),
                canon_root.display()
            )));
        }

        let (brief_path, graph_path) = validate_export_file_targets(&canon_graft_dir)?;

        atomic_write_bytes_no_follow(&brief_path, brief.rendered_markdown.as_bytes(), 0o644)?;
        atomic_write_bytes_no_follow(&graph_path, graph_json.as_bytes(), 0o644)?;

        Ok(ExportResult {
            brief_path: brief_path.to_string_lossy().to_string(),
            graph_path: graph_path.to_string_lossy().to_string(),
            topic_revision: graph.topic.revision,
            estimated_tokens: brief.estimated_tokens,
            node_count: graph.nodes.len(),
            edge_count: graph.edges.len(),
        })
    }
}

// =============================================================================
// Internal Compilation Helpers
// =============================================================================

fn pct_floor(value: usize, pct: u128) -> usize {
    (((value as u128) * pct) / 100) as usize
}

fn pct_ceil(value: usize, pct: u128) -> usize {
    ((value as u128) * pct).div_ceil(100) as usize
}

fn validate_export_file_targets(
    canon_graft_dir: &Path,
) -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    let brief_path = canon_graft_dir.join("BRIEF.md");
    let graph_path = canon_graft_dir.join("graph.json");
    for out_path in [&brief_path, &graph_path] {
        match std::fs::symlink_metadata(out_path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(GraftError::InvalidInput(format!(
                    "refusing to overwrite symlink `{}` during project export",
                    out_path.display()
                )));
            }
            Ok(meta) if meta.is_dir() => {
                return Err(GraftError::InvalidInput(format!(
                    "export target `{}` is a directory",
                    out_path.display()
                )));
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(GraftError::Io(err)),
        }
    }
    Ok((brief_path, graph_path))
}

#[allow(clippy::too_many_arguments)]
fn build_bounded_preamble(
    workspace_id: &str,
    topic_id: &str,
    topic_title: &str,
    workspace_name: &str,
    revision: i64,
    summary: &str,
    token_budget: usize,
    has_candidates: bool,
) -> String {
    let clean_title = single_line(topic_title);
    let clean_ws = single_line(workspace_name);
    let routing_line = format_brief_routing_line(workspace_id, topic_id);

    let max_preamble_tokens = if has_candidates && token_budget >= 30 {
        let base_cap = pct_floor(token_budget, 30).max(12);
        if token_budget >= 120 && routing_line.is_some() {
            // Reserve enough preamble room at normal budgets (>= 120) so the compact
            // ASCII `graft-ref:` routing line fits alongside the header without starving
            // `[REJECTED & RED-LINES]`.
            base_cap.max(44).min(token_budget)
        } else {
            base_cap.min(token_budget)
        }
    } else {
        token_budget
    };

    let include_routing = routing_line.as_deref().filter(|line| {
        let ref_tokens = estimate_tokens(line);
        (!has_candidates || token_budget >= 120)
            && max_preamble_tokens >= ref_tokens.saturating_add(6)
    });

    // Tier 1: Full header (+ markdown-escape-safe routing line + optional summary).
    let mut full = format!(
        "# Graft Brief — {clean_title}\nWorkspace: {clean_ws} | Topic Revision: r{revision}\n"
    );
    if let Some(ref_line) = include_routing {
        full.push_str(ref_line);
    }
    if !summary.trim().is_empty() && token_budget >= 180 {
        let summary_line = format!("Summary: {}\n", truncate_chars(summary.trim(), 160));
        let mut with_summary = full.clone();
        with_summary.push_str(&summary_line);
        if estimate_tokens(&with_summary) <= max_preamble_tokens {
            full = with_summary;
        }
    }

    if estimate_tokens(&full) <= max_preamble_tokens {
        return full;
    }

    // Tier 2 & 3: Compact header + intact routing marker (truncating only the header if
    // the topic title is verbose CJK so `graft-ref:` still survives at budgets >= 120).
    let compact = format!("# Graft: {clean_title} (r{revision})\n");
    if let Some(ref_line) = include_routing {
        let compact_with_ref = format!("{compact}{ref_line}");
        if estimate_tokens(&compact_with_ref) <= max_preamble_tokens {
            return compact_with_ref;
        }

        let ref_tokens = estimate_tokens(ref_line);
        let header_budget = max_preamble_tokens.saturating_sub(ref_tokens.saturating_add(1));
        if header_budget >= 4 {
            let trimmed_header =
                truncate_to_token_budget(compact.trim_end_matches('\n'), header_budget);
            if !trimmed_header.is_empty() {
                let candidate = format!("{trimmed_header}\n{ref_line}");
                if estimate_tokens(&candidate) <= max_preamble_tokens {
                    return candidate;
                }
            }
        }
    }

    // Tier 4: Compact header without routing marker for tiny budgets.
    if estimate_tokens(&compact) <= max_preamble_tokens {
        return compact;
    }

    let mut trimmed = truncate_to_token_budget(
        compact.trim_end_matches('\n'),
        max_preamble_tokens.saturating_sub(1),
    );
    if !trimmed.is_empty() && estimate_tokens(&format!("{trimmed}\n")) <= max_preamble_tokens {
        trimmed.push('\n');
        return trimmed;
    }
    truncate_to_token_budget(&compact, max_preamble_tokens)
}

fn take_prefix_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &text[..byte_idx],
        None => text,
    }
}

fn find_ascii_ignore_case(haystack: &str, needle: &str) -> Option<usize> {
    debug_assert!(needle.is_ascii());
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() {
        return Some(0);
    }
    if h.len() < n.len() {
        return None;
    }
    h.windows(n.len())
        .position(|win| win.eq_ignore_ascii_case(n))
}

fn match_skipped_wrapper_open(rem: &str) -> Option<(usize, &'static str)> {
    const WRAPPERS: [(&str, &str); 2] = [
        ("<instructions>", "</instructions>"),
        ("<environment_context>", "</environment_context>"),
    ];
    for (open, close) in WRAPPERS {
        if strip_ascii_prefix_ignore_case(rem, open).is_some() {
            return Some((open.len(), close));
        }
    }
    None
}

/// Strip an optional UTF-8 BOM and up to 3 leading ASCII spaces (CommonMark §4.4).
/// Returns `None` for CommonMark indented code blocks (`>= 4` leading spaces or a leading `\t`).
fn strip_non_code_indent(line: &str) -> Option<&str> {
    let no_bom = line.strip_prefix('\u{feff}').unwrap_or(line);
    let mut spaces = 0usize;
    let mut byte_idx = 0usize;
    for ch in no_bom.chars() {
        match ch {
            ' ' => {
                spaces += 1;
                if spaces >= 4 {
                    return None;
                }
                byte_idx += 1;
            }
            '\t' => return None,
            _ => break,
        }
    }
    Some(&no_bom[byte_idx..])
}

/// Split `s` into `(line_content_without_eol, line_slice_including_eol)` safely on UTF-8 boundaries.
fn next_line_span(s: &str) -> (&str, &str) {
    let bytes = s.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            return (&s[..i], &s[..i + 1]);
        }
        if b == b'\r' {
            let end = if bytes.get(i + 1) == Some(&b'\n') {
                i + 2
            } else {
                i + 1
            };
            return (&s[..i], &s[..end]);
        }
    }
    (s, s)
}

fn strip_ascii_suffix_ignore_case<'a>(s: &'a str, suffix: &str) -> Option<&'a str> {
    let start = s.len().checked_sub(suffix.len())?;
    let tail = s.get(start..)?;
    if tail.eq_ignore_ascii_case(suffix) {
        s.get(..start)
    } else {
        None
    }
}

/// Strip `<USER_REQUEST>` only at the start of a non-indented line (after optional BOM +
/// 0..=3 ASCII spaces) and `</USER_REQUEST>` only at the end of a line (followed only by
/// optional horizontal whitespace), so blockquotes, inline code, and mid-line prose examples
/// are never split onto fake standalone lines.
fn strip_user_request_line_tags(line: &str) -> &str {
    let mut body = line;
    if let Some(unindented) = strip_non_code_indent(body) {
        if let Some(after_open) = strip_ascii_prefix_ignore_case(unindented, "<user_request>") {
            body = after_open;
        }
    }
    let rtrimmed = body.trim_end_matches([' ', '\t']);
    if let Some(before_close) = strip_ascii_suffix_ignore_case(rtrimmed, "</user_request>") {
        body = before_close;
    }
    body
}

fn unescape_markdown_punctuation(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut iter = text.char_indices().peekable();
    while let Some((idx, ch)) = iter.next() {
        if ch == '\\' {
            if let Some(&(_, next)) = iter.peek() {
                // Single-pass escaped literal backslash `\\` -> `\`, never confused with a
                // trailing hard line break.
                if next == '\\' {
                    out.push('\\');
                    iter.next();
                    continue;
                }
                // CommonMark §2.4 ASCII punctuation escape (`\#`, `\*`, `\_`, `\-`, `\|`, `\/`,
                // `\:`, `` \` ``, `\~`, `\(`, `\)`, `\+`, `\!`, `\[`, `\]`, `\.`, `\<`, `\>`, ...).
                if next.is_ascii_punctuation() {
                    out.push(next);
                    iter.next();
                    continue;
                }
            }
            // CommonMark backslash hard line break (`\` followed by optional spaces/tabs then
            // `\n`, `\r`, or EOF): strip the trailing `\`.
            let rest = &text[idx + 1..];
            let after_ws = rest.trim_start_matches([' ', '\t']);
            if after_ws.is_empty() || after_ws.starts_with('\n') || after_ws.starts_with('\r') {
                continue;
            }
        }
        out.push(ch);
    }
    out
}

fn parse_fence_open(trimmed_start: &str) -> Option<(char, usize)> {
    let first = trimmed_start.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let fence_len = trimmed_start
        .bytes()
        .take_while(|&b| b == first as u8)
        .count();
    if fence_len < 3 {
        return None;
    }
    let info = &trimmed_start[fence_len..];
    // CommonMark §4.5: backtick fence info strings cannot contain backticks.
    if first == '`' && info.contains('`') {
        return None;
    }
    Some((first, fence_len))
}

fn is_fence_close(trimmed_start: &str, open_char: char, open_len: usize) -> bool {
    let close_len = trimmed_start
        .bytes()
        .take_while(|&b| b == open_char as u8)
        .count();
    close_len >= open_len && trimmed_start[close_len..].trim().is_empty()
}

fn parse_strict_hyphenated_uuid(raw: &str) -> Option<String> {
    if raw.len() != 36 || !raw.is_ascii() {
        return None;
    }
    for (idx, &b) in raw.as_bytes().iter().enumerate() {
        if matches!(idx, 8 | 13 | 18 | 23) {
            if b != b'-' {
                return None;
            }
        } else if !b.is_ascii_hexdigit() {
            return None;
        }
    }
    let parsed = Uuid::parse_str(raw).ok()?;
    Some(parsed.hyphenated().to_string())
}

fn format_brief_routing_line(workspace_id: &str, topic_id: &str) -> Option<String> {
    let ws = parse_strict_hyphenated_uuid(workspace_id)?;
    let topic = parse_strict_hyphenated_uuid(topic_id)?;
    Some(format!("graft-ref: {ws} / {topic}\n"))
}

fn strip_ascii_prefix_ignore_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.get(..prefix.len())?;
    if head.eq_ignore_ascii_case(prefix) {
        s.get(prefix.len()..)
    } else {
        None
    }
}

fn parse_graft_ref_line(line: &str) -> Option<(String, String)> {
    let unindented = strip_non_code_indent(line)?.trim_end();
    let rest = strip_ascii_prefix_ignore_case(unindented, "graft-ref:")?;
    let mut parts = rest.split('/');
    let raw_ws = parts.next()?.trim();
    let raw_topic = parts.next()?.trim();
    if parts.next().is_some() {
        return None;
    }
    let ws_id = parse_strict_hyphenated_uuid(raw_ws)?;
    let topic_id = parse_strict_hyphenated_uuid(raw_topic)?;
    Some((ws_id, topic_id))
}

fn is_graft_brief_header_line(line: &str) -> bool {
    let Some(unindented) = strip_non_code_indent(line) else {
        return false;
    };
    let trimmed = unindented.trim_end();
    if trimmed.is_empty() {
        return false;
    }

    let hash_count = trimmed.bytes().take_while(|&b| b == b'#').count();
    let after_hashes = if (1..=6).contains(&hash_count) {
        let rest = &trimmed[hash_count..];
        let after_space = rest.trim_start_matches([' ', '\t']);
        if after_space.len() == rest.len() {
            return false;
        }
        after_space
    } else if hash_count == 0 {
        trimmed
    } else {
        return false;
    };

    let Some(rest) = strip_ascii_prefix_ignore_case(after_hashes, "Graft Brief") else {
        return false;
    };

    let rest_trimmed = rest.trim_start_matches([' ', '\t']);
    rest_trimmed.is_empty() || rest_trimmed.starts_with(['—', '–', '-', ':'])
}

fn parse_workspace_header_line(line: &str) -> Option<String> {
    let unindented = strip_non_code_indent(line)?.trim_end();
    let rest = strip_ascii_prefix_ignore_case(unindented, "Workspace:")?;
    let raw_name = rest.split('|').next().unwrap_or(rest).trim();
    if raw_name.is_empty() || raw_name.chars().count() > 256 {
        return None;
    }
    if raw_name.chars().any(char::is_control) {
        return None;
    }
    Some(raw_name.to_string())
}

/// Strictly UTF-8 char-boundary-safe truncation guaranteeing `estimate_tokens(&result) <= max_tokens`.
fn truncate_to_token_budget(text: &str, max_tokens: usize) -> String {
    if max_tokens == 0 || text.is_empty() {
        return String::new();
    }
    if estimate_tokens(text) <= max_tokens {
        return text.to_string();
    }

    let ellipsis = '…';
    let mut best_end: usize = 0;
    let mut cjk_chars: usize = 0;
    let mut other_chars: usize = 0;

    // Reserve space for the trailing ellipsis (`…` is non-CJK -> 1 non-CJK char).
    for (idx, ch) in text.char_indices() {
        if is_cjk_char(ch) {
            cjk_chars += 1;
        } else {
            other_chars += 1;
        }
        let next_end = idx + ch.len_utf8();
        let with_ellipsis = ((cjk_chars * 3).div_ceil(2) + (other_chars + 1).div_ceil(4)).max(1);
        if with_ellipsis <= max_tokens {
            best_end = next_end;
        } else {
            break;
        }
    }

    if best_end > 0 {
        let mut out = String::with_capacity(best_end + ellipsis.len_utf8());
        out.push_str(&text[..best_end]);
        out.push(ellipsis);
        return out;
    }

    // Extreme tiny budget (e.g. max_tokens == 1): try fitting a prefix without ellipsis.
    let mut raw_end: usize = 0;
    cjk_chars = 0;
    other_chars = 0;
    for (idx, ch) in text.char_indices() {
        if is_cjk_char(ch) {
            cjk_chars += 1;
        } else {
            other_chars += 1;
        }
        let est = ((cjk_chars * 3).div_ceil(2) + other_chars.div_ceil(4)).max(1);
        if est <= max_tokens {
            raw_end = idx + ch.len_utf8();
        } else {
            break;
        }
    }
    text[..raw_end].to_string()
}

fn redline_tier(node: &Node) -> u8 {
    if node.is_global_redline
        && node.kind == NodeKind::RedLine
        && node.status != NodeStatus::Rejected
    {
        0
    } else if node.kind == NodeKind::RedLine && node.status != NodeStatus::Rejected {
        1
    } else {
        2
    }
}

fn compute_focus_branch<'a>(
    focus_node_id: Option<&'a str>,
    forward_dag: &HashMap<&'a str, Vec<&'a str>>,
    reverse_dag: &HashMap<&'a str, Vec<&'a str>>,
) -> HashSet<&'a str> {
    let mut set = HashSet::new();
    let Some(focus) = focus_node_id else {
        return set;
    };
    set.insert(focus);

    let mut queue = VecDeque::new();
    queue.push_back(focus);
    while let Some(curr) = queue.pop_front() {
        if let Some(parents) = forward_dag.get(curr) {
            for &p in parents {
                if set.insert(p) {
                    queue.push_back(p);
                }
            }
        }
    }

    queue.push_back(focus);
    while let Some(curr) = queue.pop_front() {
        if let Some(children) = reverse_dag.get(curr) {
            for &c in children {
                if set.insert(c) {
                    queue.push_back(c);
                }
            }
        }
    }

    set
}

fn authority_badge(node: &Node) -> &'static str {
    if node.human_locked {
        "[HUMAN]"
    } else {
        match node.verdict_by {
            Some(VerdictBy::Auto) => "[auto]",
            Some(VerdictBy::Evidence) => "[evidence]",
            Some(VerdictBy::Human) => "[HUMAN]",
            Some(VerdictBy::Agent) | None => "[agent]",
        }
    }
}

fn format_anchors(anchors: &[String]) -> String {
    let sanitized: Vec<String> = anchors
        .iter()
        .map(|a| truncate_chars(&single_line(a).replace('`', "'"), 80))
        .filter(|a| !a.is_empty())
        .collect();
    if sanitized.is_empty() {
        return String::new();
    }
    let shown: Vec<String> = sanitized.iter().take(4).map(|a| format!("`{a}`")).collect();
    if sanitized.len() > 4 {
        format!(" ({}, +{})", shown.join(", "), sanitized.len() - 4)
    } else {
        format!(" ({})", shown.join(", "))
    }
}

fn single_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let cleaned = single_line(s);
    let count = cleaned.chars().count();
    if count <= max_chars {
        return cleaned;
    }
    let keep = max_chars.saturating_sub(1);
    let mut out: String = cleaned.chars().take(keep).collect();
    out.push('…');
    out
}

fn format_goal_line(node: &Node) -> CandidateLine {
    let badge = authority_badge(node);
    let title = single_line(&node.title);
    let anchors = format_anchors(&node.file_anchors);
    let detail = truncate_chars(&node.detail, 180);
    let full_line = if detail.is_empty() {
        format!("- {badge} **{title}**{anchors}")
    } else {
        format!("- {badge} **{title}**: {detail}{anchors}")
    };
    let compact_line = format!("- {badge} **{}**", truncate_chars(&title, 90));
    CandidateLine {
        node_id: node.id.clone(),
        full_line,
        compact_line,
    }
}

fn format_redline_line(node: &Node) -> CandidateLine {
    let badge = authority_badge(node);
    let tag = if node.status == NodeStatus::Rejected {
        "REJECTED"
    } else if node.is_global_redline && node.kind == NodeKind::RedLine {
        "GLOBAL RED-LINE"
    } else if node.kind == NodeKind::RedLine {
        "RED-LINE"
    } else {
        "REJECTED"
    };
    let title = single_line(&node.title);
    let reason_src = node
        .verdict_reason
        .as_deref()
        .filter(|r| !r.trim().is_empty())
        .or_else(|| {
            let d = node.detail.trim();
            if d.is_empty() {
                None
            } else {
                Some(d)
            }
        });
    let anchors = format_anchors(&node.file_anchors);

    let full_line = match reason_src {
        Some(reason) => format!(
            "- [{tag}] {badge} **{title}** — Reason: {}{anchors}",
            truncate_chars(reason, 200)
        ),
        None => format!("- [{tag}] {badge} **{title}**{anchors}"),
    };
    let compact_line = match reason_src {
        Some(reason) => format!(
            "- [{tag}] {}: {}",
            truncate_chars(&title, 70),
            truncate_chars(reason, 80)
        ),
        None => format!("- [{tag}] {}", truncate_chars(&title, 90)),
    };

    CandidateLine {
        node_id: node.id.clone(),
        full_line,
        compact_line,
    }
}

fn format_accepted_line(node: &Node, in_focus: bool) -> CandidateLine {
    let badge = authority_badge(node);
    let focus_mark = if in_focus { " [FOCUS]" } else { "" };
    let status_tag = if node.status == NodeStatus::Completed {
        "COMPLETED"
    } else {
        match node.kind {
            NodeKind::Premise => "PREMISE",
            NodeKind::Proposal => "PROPOSAL",
            NodeKind::Goal => "GOAL",
            NodeKind::Gap => "GAP",
            NodeKind::RedLine => "RED-LINE",
        }
    };
    let title = single_line(&node.title);
    let anchors = format_anchors(&node.file_anchors);
    let detail = truncate_chars(&node.detail, 140);

    let full_line = if detail.is_empty() {
        format!("- [{status_tag}]{focus_mark} {badge} {title}{anchors}")
    } else {
        format!("- [{status_tag}]{focus_mark} {badge} {title}: {detail}{anchors}")
    };
    let compact_line = format!("- [{status_tag}] {}", truncate_chars(&title, 80));

    CandidateLine {
        node_id: node.id.clone(),
        full_line,
        compact_line,
    }
}

fn format_stale_line(
    node: &Node,
    forward_based_on: &HashMap<&str, Vec<&str>>,
    nodes_by_id: &HashMap<&str, &Node>,
) -> CandidateLine {
    let badge = authority_badge(node);
    let title = single_line(&node.title);
    let anchors = format_anchors(&node.file_anchors);

    let mut rejected_causes: Vec<&Node> = Vec::new();
    let mut queue = VecDeque::new();
    let mut visited = HashSet::new();
    queue.push_back(node.id.as_str());
    visited.insert(node.id.as_str());

    while let Some(curr) = queue.pop_front() {
        if let Some(parents) = forward_based_on.get(curr) {
            for &pid in parents {
                if !visited.insert(pid) {
                    continue;
                }
                if let Some(&pnode) = nodes_by_id.get(pid) {
                    if pnode.status == NodeStatus::Rejected {
                        rejected_causes.push(pnode);
                    }
                    queue.push_back(pid);
                }
            }
        }
    }
    rejected_causes.sort_by(|a, b| a.title.cmp(&b.title).then_with(|| a.id.cmp(&b.id)));

    let cause_str = if rejected_causes.is_empty() {
        "upstream dependency invalidated".to_string()
    } else {
        rejected_causes
            .iter()
            .take(2)
            .map(|r| {
                let r_title = truncate_chars(&r.title, 60);
                match r.verdict_reason.as_deref().filter(|s| !s.trim().is_empty()) {
                    Some(reason) => {
                        format!("\"{r_title}\" (reason: {})", truncate_chars(reason, 80))
                    }
                    None => format!("\"{r_title}\""),
                }
            })
            .collect::<Vec<_>>()
            .join("; ")
    };

    let full_line = format!("- [STALE] {badge} {title}{anchors} — caused by rejected {cause_str}");
    let compact_line = format!(
        "- [STALE] {} — caused by {}",
        truncate_chars(&title, 60),
        truncate_chars(&cause_str, 70)
    );

    CandidateLine {
        node_id: node.id.clone(),
        full_line,
        compact_line,
    }
}

fn format_frontier_line(node: &Node, is_exact_focus: bool) -> CandidateLine {
    let badge = authority_badge(node);
    let focus_mark = if is_exact_focus { " [NEXT]" } else { "" };
    let tag = match node.kind {
        NodeKind::Gap => "GAP",
        NodeKind::Proposal => "PROPOSAL",
        NodeKind::Premise => "PREMISE",
        NodeKind::Goal => "GOAL",
        NodeKind::RedLine => "RED-LINE",
    };
    let title = single_line(&node.title);
    let anchors = format_anchors(&node.file_anchors);
    let detail = truncate_chars(&node.detail, 120);

    let full_line = if detail.is_empty() {
        format!("- [{tag}]{focus_mark} {badge} {title}{anchors}")
    } else {
        format!("- [{tag}]{focus_mark} {badge} {title}: {detail}{anchors}")
    };
    let compact_line = format!("- [{tag}]{focus_mark} {}", truncate_chars(&title, 80));

    CandidateLine {
        node_id: node.id.clone(),
        full_line,
        compact_line,
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_section_with_header_state(
    heading: &str,
    candidates: &[CandidateLine],
    budget: usize,
    used_tokens: &mut usize,
    chosen: &mut Vec<(String, String)>,
    mut header_paid: bool,
    allow_compact_fallback: bool,
    allow_dynamic_truncate: bool,
) {
    if candidates.is_empty() {
        return;
    }
    let header_cost = estimate_tokens(&format!("\n## {heading}\n"));

    for (idx, item) in candidates.iter().enumerate() {
        let extra_header = if header_paid { 0 } else { header_cost };
        let full_cost = extra_header
            .saturating_add(estimate_tokens(&item.full_line))
            .saturating_add(1);
        if used_tokens.saturating_add(full_cost) <= budget {
            *used_tokens = used_tokens.saturating_add(full_cost);
            header_paid = true;
            chosen.push((item.node_id.clone(), item.full_line.clone()));
            continue;
        }

        if allow_compact_fallback {
            let compact_cost = extra_header
                .saturating_add(estimate_tokens(&item.compact_line))
                .saturating_add(1);
            if used_tokens.saturating_add(compact_cost) <= budget {
                *used_tokens = used_tokens.saturating_add(compact_cost);
                header_paid = true;
                chosen.push((item.node_id.clone(), item.compact_line.clone()));
                continue;
            }
        }

        if allow_dynamic_truncate {
            let avail_for_line =
                budget.saturating_sub(used_tokens.saturating_add(extra_header).saturating_add(1));
            if avail_for_line >= 6 {
                let remaining_items = candidates.len() - idx;
                let cap = if remaining_items > 1 && avail_for_line > 40 {
                    pct_floor(avail_for_line, 60).max(20)
                } else {
                    avail_for_line
                };
                let trimmed = truncate_to_token_budget(&item.compact_line, cap);
                let trimmed_cost = extra_header
                    .saturating_add(estimate_tokens(&trimmed))
                    .saturating_add(1);
                if !trimmed.is_empty() && used_tokens.saturating_add(trimmed_cost) <= budget {
                    *used_tokens = used_tokens.saturating_add(trimmed_cost);
                    header_paid = true;
                    chosen.push((item.node_id.clone(), trimmed));
                    continue;
                }
            }
        }

        if budget.saturating_sub(*used_tokens) < 8 {
            break;
        }
    }
}
