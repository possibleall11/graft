//! Strictly read-only, bounded, symlink-safe display telemetry for Graft's
//! Floating AI Office and Active-First Session Liveness layer.
//!
//! # Architectural Invariant
//! - Performs **ZERO** writes to SQLite (`nodes`, `edges`, `sessions`, `compile_brief`)
//!   and **ZERO** filesystem writes or subprocess invocations.
//! - All filesystem reads are strictly size-bounded and symlink-safe (`lstat` + inode
//!   verification on Unix, single-segment traversal validation for dynamic IDs).
//! - Designed to execute off-thread inside `tokio::task::spawn_blocking` AFTER any
//!   SQLite lock has been released.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, Metadata};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use chrono::{DateTime, SecondsFormat, Utc};
use graft_core::{Node, NodeKind, NodeStatus, NodeTranslation, Session, ToolKind};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::state::ActiveSessionView;

/// Sessions active within the last 5 minutes (300s) classify as `Running`.
pub const RUNNING_WINDOW_SECS: i64 = 300;

/// Sessions active within the last 6 hours (21600s) classify as `Recent`.
pub const RECENT_WINDOW_SECS: i64 = 21_600;

/// Waiting/inactive visibility cutoff (60 minutes) for Claude Code and Codex subagents.
pub const SUBAGENT_WAITING_WINDOW_SECS: i64 = 3600;

/// Recently completed subagent visibility cutoff (30 minutes) for Antigravity swarm
/// workers (`killed` / `COMPLETED`) and parent `invoke_subagent` calls.
pub const RECENT_COMPLETED_SUBAGENT_WINDOW_SECS: i64 = 1800;

/// Maximum subagents surfaced per parent session.
pub const MAX_SUBAGENTS_PER_PARENT: usize = 16;

/// Maximum `SubagentStatus::Completed` subagents surfaced per parent session
/// (strictly prioritized after all `Working` and `Waiting` subagents within
/// `MAX_SUBAGENTS_PER_PARENT`).
pub const MAX_COMPLETED_SUBAGENTS_PER_PARENT: usize = 6;

/// Maximum byte size allowed when reading Antigravity `members.json` / `plan.json`.
pub const MAX_SWARM_JSON_BYTES: u64 = 256 * 1024;

/// Maximum byte tail read when scanning a parent transcript (`invoke_subagent` / `spawn_agent`).
pub const MAX_PARENT_TAIL_BYTES: u64 = 32 * 1024;

/// Maximum byte tail read when peeking a worker/subagent transcript for live focus (`<= 32 KiB`).
pub const MAX_SUBAGENT_TAIL_BYTES: u64 = 32 * 1024;

/// Maximum byte head read when peeking a Claude Code subagent header (`<= 8 KiB`).
pub const MAX_SUBAGENT_HEAD_BYTES: u64 = 8 * 1024;

/// Maximum byte head read when peeking Codex line-0 `session_meta` (`<= 32 KiB`,
/// accommodating real ~20 KiB Codex desktop `session_meta` lines).
pub const MAX_CODEX_HEAD_BYTES: u64 = 32 * 1024;

/// Maximum sibling Codex `rollout-*.jsonl` files inspected per parent session.
pub const MAX_CODEX_SIBLING_SCAN: usize = 24;

/// Safety cap on directory entries inspected in any single directory scan.
const MAX_DIR_ENTRIES_SCAN: usize = 1024;

/// Maximum Unicode scalar characters for `SubagentActivityView.name`.
pub const MAX_SUBAGENT_NAME_CHARS: usize = 48;

/// Maximum Unicode scalar characters for `SubagentActivityView.role`.
pub const MAX_SUBAGENT_ROLE_CHARS: usize = 80;

/// Maximum Unicode scalar characters for `SubagentActivityView.current_focus`.
pub const MAX_SUBAGENT_FOCUS_CHARS: usize = 80;

/// Short in-memory TTL for read-only subagent discovery (invalidated earlier if marker mtime changes).
pub const SUBAGENT_CACHE_TTL: Duration = Duration::from_millis(1500);

/// Maximum entries retained in `SubagentDiscoveryCache`.
const MAX_CACHE_ENTRIES: usize = 128;

/// Live process liveness tier for an active session or Office room.
///
/// Variant declaration order defines priority: `Running < Recent < Idle`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionLiveness {
    Running, // <= 5 min (300s) since last_event_at OR has >= 1 Working subagent
    Recent,  // <= 6 hours (21600s) since last_event_at OR has >= 1 Waiting subagent
    Idle,    // > 6 hours and no working/waiting subagent (Completed never promotes!)
}

/// Live activity status for a discovered subagent/swarm worker.
///
/// Variant declaration order defines priority: `Working < Waiting < Completed`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubagentStatus {
    Working,
    Waiting,
    Completed,
}

/// Read-only display telemetry for a single subagent/swarm worker attached to a parent session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubagentActivityView {
    pub id: String,
    pub parent_session_id: String,
    pub parent_tool: ToolKind,
    pub name: String,                  // concise worker/agent name (<= 48 chars)
    pub role: String,                  // concise role/task summary (<= 80 chars)
    pub status: SubagentStatus,
    pub current_focus: Option<String>, // live focus/latest tool summary (<= 80 chars)
    pub updated_at: String,            // RFC 3339 UTC
}

/// Grouped Floating Office room representing either a resolved `(workspace_id, topic_id)`
/// collaboration room or a standalone `solo::{session.id}` desk for an unmapped session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OfficeRoomView {
    pub room_key: String, // "{ws_id}::{tid}" when resolved, else "solo::{session.id}"
    pub workspace_id: Option<String>,
    pub workspace_name: String,
    pub topic_id: Option<String>,
    pub topic_title: String,
    pub topic_archived: bool,
    pub goal_summary: Option<String>, // Primary Goal title (translated via node_translations cache if available!)
    pub active_work_summary: Option<String>, // Latest active Proposal title (translated via cache if available!)
    pub liveness: SessionLiveness,    // Best liveness among room sessions & subagents
    pub is_focused: bool,             // matches active_workspace_id && active_topic_id
    pub sessions: Vec<ActiveSessionView>, // sorted Running > Recent > Idle, then last_event_at DESC
    pub subagents: Vec<SubagentActivityView>, // deduplicated subagents across room sessions (Working > Waiting > Completed)
    pub main_ai_count: usize, // number of non-idle sessions if room is non-idle, else sessions.len()
    pub active_subagent_count: usize, // count of Working + Waiting subagents in this room
    pub total_ai_count: usize, // main_ai_count + active_subagent_count
}

/// Pre-resolved Goal & Proposal display summaries for a Topic (with cached translations applied).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TopicOfficeSummary {
    pub goal_summary: Option<String>,
    pub active_work_summary: Option<String>,
}

/// Bounded in-memory cache for read-only subagent discovery keyed by parent `(log_path, tool, session_id)`.
#[derive(Debug, Default)]
pub struct SubagentDiscoveryCache {
    entries: HashMap<CacheKey, CacheEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CacheKey {
    log_path: String,
    tool: ToolKind,
    session_id: String,
    external_session_id: Option<String>,
}

#[derive(Debug, Clone)]
struct CacheEntry {
    cached_at: Instant,
    marker: FsFreshnessMarker,
    subagents: Vec<SubagentActivityView>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FsFreshnessMarker {
    parent_mtime: Option<SystemTime>,
    aux_mtime: Option<SystemTime>,
}

impl SubagentDiscoveryCache {
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }

    /// Return cached subagents if still within `SUBAGENT_CACHE_TTL` and on-disk marker
    /// timestamps have not changed; otherwise perform a bounded read-only discovery scan.
    pub fn discover_or_get(
        &mut self,
        session: &Session,
        now: DateTime<Utc>,
    ) -> Vec<SubagentActivityView> {
        let now_inst = Instant::now();
        let key = CacheKey {
            log_path: session.log_path.clone(),
            tool: session.tool,
            session_id: session.id.clone(),
            external_session_id: session.external_session_id.clone(),
        };
        let marker = probe_freshness_marker(session);

        if let Some(entry) = self.entries.get(&key) {
            if now_inst.duration_since(entry.cached_at) < SUBAGENT_CACHE_TTL
                && entry.marker == marker
            {
                return entry.subagents.clone();
            }
        }

        let discovered = discover_subagents_for_session_at(session, now);

        if self.entries.len() >= MAX_CACHE_ENTRIES {
            self.entries
                .retain(|_, v| now_inst.duration_since(v.cached_at) < SUBAGENT_CACHE_TTL);
            if self.entries.len() >= MAX_CACHE_ENTRIES {
                self.entries.clear();
            }
        }

        self.entries.insert(
            key,
            CacheEntry {
                cached_at: now_inst,
                marker,
                subagents: discovered.clone(),
            },
        );
        discovered
    }
}

fn probe_freshness_marker(session: &Session) -> FsFreshnessMarker {
    let path = Path::new(&session.log_path);
    let parent_mtime = fs::symlink_metadata(path)
        .ok()
        .filter(|m| m.file_type().is_file())
        .and_then(|m| m.modified().ok());

    let aux_mtime = match session.tool {
        ToolKind::Antigravity => extract_antigravity_layout(path).and_then(|layout| {
            let swarm_dir = layout.sysgen_dir.join("swarm");
            if !is_real_dir(&swarm_dir) {
                return None;
            }
            let members_path = swarm_dir.join("members.json");
            fs::symlink_metadata(members_path)
                .ok()
                .filter(|m| m.file_type().is_file())
                .and_then(|m| m.modified().ok())
        }),
        ToolKind::Claude => extract_claude_subagents_dir(path).and_then(|dir| {
            fs::symlink_metadata(dir)
                .ok()
                .filter(|m| m.file_type().is_dir())
                .and_then(|m| m.modified().ok())
        }),
        ToolKind::Codex => path.parent().and_then(|dir| {
            fs::symlink_metadata(dir)
                .ok()
                .filter(|m| m.file_type().is_dir())
                .and_then(|m| m.modified().ok())
        }),
        ToolKind::Human => None,
    };

    FsFreshnessMarker {
        parent_mtime,
        aux_mtime,
    }
}

// =============================================================================
// Liveness Classification & Active-First Ordering
// =============================================================================

/// Parse an RFC 3339 timestamp string into UTC (trimming surrounding whitespace).
pub fn parse_rfc3339_utc(raw: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(raw.trim())
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

/// Format a UTC `DateTime` in canonical RFC 3339 UTC format (`YYYY-MM-DDTHH:MM:SS.ffffffZ`).
pub fn format_utc_rfc3339(dt: DateTime<Utc>) -> String {
    dt.to_rfc3339_opts(SecondsFormat::Micros, true)
}

/// Classify a session's liveness tier using `last_event_at` and its attached subagents:
/// - `Running`: `now - last_event_at <= 300s` (future skew clamps cleanly as `Running`)
///   OR has at least one `SubagentStatus::Working` subagent.
/// - `Recent`: `now - last_event_at <= 21600s` (6 hours) OR has at least one
///   `SubagentStatus::Waiting` subagent.
/// - `Idle`: otherwise (`SubagentStatus::Completed` NEVER promotes an `Idle` session).
pub fn classify_session_liveness(
    last_event_at: &str,
    subagents: &[SubagentActivityView],
    now: DateTime<Utc>,
) -> SessionLiveness {
    let elapsed_secs = parse_rfc3339_utc(last_event_at)
        .map(|ts| (now - ts).num_seconds())
        .unwrap_or(i64::MAX);

    let has_working = subagents
        .iter()
        .any(|sub| sub.status == SubagentStatus::Working);
    if elapsed_secs <= RUNNING_WINDOW_SECS || has_working {
        return SessionLiveness::Running;
    }

    let has_waiting = subagents
        .iter()
        .any(|sub| sub.status == SubagentStatus::Waiting);
    if elapsed_secs <= RECENT_WINDOW_SECS || has_waiting {
        return SessionLiveness::Recent;
    }

    SessionLiveness::Idle
}

/// Compare two RFC 3339 timestamp strings chronologically DESC (newest first).
/// Valid RFC 3339 timestamps always rank strictly ahead of invalid/empty timestamps.
pub fn compare_timestamp_desc(a: &str, b: &str) -> Ordering {
    match (parse_rfc3339_utc(a), parse_rfc3339_utc(b)) {
        (Some(ta), Some(tb)) => tb.cmp(&ta),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => b.cmp(a),
    }
}

/// Sort comparator for `ActiveSessionView`:
/// `liveness` (`Running < Recent < Idle`), then chronological `last_event_at DESC`,
/// then `session.id ASC`.
pub fn compare_active_session_views(a: &ActiveSessionView, b: &ActiveSessionView) -> Ordering {
    a.liveness
        .cmp(&b.liveness)
        .then_with(|| compare_timestamp_desc(&a.session.last_event_at, &b.session.last_event_at))
        .then_with(|| a.session.id.cmp(&b.session.id))
}

fn compare_subagents(a: &SubagentActivityView, b: &SubagentActivityView) -> Ordering {
    a.status
        .cmp(&b.status)
        .then_with(|| compare_timestamp_desc(&a.updated_at, &b.updated_at))
        .then_with(|| a.id.cmp(&b.id))
}

// =============================================================================
// Topic Summaries & OfficeRoomView Grouping
// =============================================================================

/// Extract primary active Goal title and latest active (`Proposed | Accepted`) Proposal title
/// for a Topic, applying hash-fresh cached `node_translations` when present (zero LLM calls).
pub fn extract_topic_office_summary(
    nodes: &[Node],
    translations: &HashMap<String, NodeTranslation>,
) -> TopicOfficeSummary {
    let translated_title = |node: &Node| -> Option<String> {
        let raw = translations
            .get(&node.id)
            .filter(|tr| tr.source_hash == node.translation_source_hash())
            .map(|tr| tr.title.as_str())
            .filter(|t| !t.trim().is_empty())
            .unwrap_or(node.title.as_str());
        let cleaned = normalize_single_line(raw);
        if cleaned.is_empty() {
            None
        } else {
            Some(cleaned)
        }
    };

    // Primary active Goal: `Accepted` > `Proposed`, then `human_locked`, then newest `updated_at`.
    let primary_goal = nodes
        .iter()
        .filter(|n| {
            n.kind == NodeKind::Goal && matches!(n.status, NodeStatus::Accepted | NodeStatus::Proposed)
        })
        .min_by(|a, b| {
            let status_rank = |s: NodeStatus| match s {
                NodeStatus::Accepted => 0u8,
                NodeStatus::Proposed => 1u8,
                _ => 2u8,
            };
            status_rank(a.status)
                .cmp(&status_rank(b.status))
                .then_with(|| b.human_locked.cmp(&a.human_locked))
                .then_with(|| compare_timestamp_desc(&a.updated_at, &b.updated_at))
                .then_with(|| compare_timestamp_desc(&a.created_at, &b.created_at))
                .then_with(|| a.id.cmp(&b.id))
        })
        .and_then(translated_title);

    // Latest active Proposal: most recent `Proposed` or `Accepted` Proposal by `updated_at DESC`.
    let active_work = nodes
        .iter()
        .filter(|n| {
            n.kind == NodeKind::Proposal
                && matches!(n.status, NodeStatus::Proposed | NodeStatus::Accepted)
        })
        .min_by(|a, b| {
            compare_timestamp_desc(&a.updated_at, &b.updated_at)
                .then_with(|| compare_timestamp_desc(&a.created_at, &b.created_at))
                .then_with(|| a.id.cmp(&b.id))
        })
        .and_then(translated_title);

    TopicOfficeSummary {
        goal_summary: primary_goal,
        active_work_summary: active_work,
    }
}

/// Group enriched `active_session_views` into sorted `OfficeRoomView` rooms.
///
/// - Sessions with valid resolved `(workspace_id, topic_id)` group under `"{ws_id}::{tid}"`.
/// - Unresolved/mismatched sessions each get an isolated `"solo::{session.id}"` room.
/// - Rooms are sorted strictly by: `liveness` (`Running < Recent < Idle`),
///   then `is_focused` DESC, then newest member `last_event_at DESC`, then `room_key ASC`.
pub fn build_office_rooms(
    active_session_views: &[ActiveSessionView],
    active_workspace_id: Option<&str>,
    active_topic_id: Option<&str>,
    topic_summaries: &HashMap<String, TopicOfficeSummary>,
) -> Vec<OfficeRoomView> {
    struct RoomAcc {
        room_key: String,
        workspace_id: Option<String>,
        workspace_name: String,
        topic_id: Option<String>,
        topic_title: String,
        topic_archived: bool,
        sessions: Vec<ActiveSessionView>,
    }

    let mut buckets: HashMap<String, RoomAcc> = HashMap::new();

    for view in active_session_views {
        let is_resolved = view.workspace_name.is_some()
            && view.topic_title.is_some()
            && view.session.workspace_id.is_some()
            && view.session.topic_id.is_some();

        let room_key = if is_resolved {
            format!(
                "{}::{}",
                view.session.workspace_id.as_deref().unwrap_or_default(),
                view.session.topic_id.as_deref().unwrap_or_default()
            )
        } else {
            format!("solo::{}", view.session.id)
        };

        buckets
            .entry(room_key.clone())
            .or_insert_with(|| {
                if is_resolved {
                    RoomAcc {
                        room_key,
                        workspace_id: view.session.workspace_id.clone(),
                        workspace_name: view.workspace_name.clone().unwrap_or_default(),
                        topic_id: view.session.topic_id.clone(),
                        topic_title: view.topic_title.clone().unwrap_or_default(),
                        topic_archived: view.topic_archived,
                        sessions: Vec::new(),
                    }
                } else {
                    let fallback_ws_name = view
                        .workspace_name
                        .clone()
                        .or_else(|| {
                            view.session
                                .cwd
                                .as_deref()
                                .and_then(|c| Path::new(c).file_name())
                                .and_then(|n| n.to_str())
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .map(String::from)
                        })
                        .unwrap_or_else(|| "Unassigned".to_string());
                    let fallback_topic_title = format!("{} Session", tool_display_name(view.session.tool));
                    RoomAcc {
                        room_key,
                        workspace_id: if view.workspace_name.is_some() {
                            view.session.workspace_id.clone()
                        } else {
                            None
                        },
                        workspace_name: fallback_ws_name,
                        topic_id: None,
                        topic_title: fallback_topic_title,
                        topic_archived: false,
                        sessions: Vec::new(),
                    }
                }
            })
            .sessions
            .push(view.clone());
    }

    let mut rooms: Vec<(OfficeRoomView, String)> = buckets
        .into_values()
        .map(|mut acc| {
            acc.sessions.sort_by(compare_active_session_views);

            // Deduplicate subagents across all sessions in the room, preferring higher-priority
            // status (Working < Waiting < Completed) and newer `updated_at`.
            let mut dedup_subagents: HashMap<String, SubagentActivityView> = HashMap::new();
            for sess in &acc.sessions {
                for sub in &sess.subagents {
                    match dedup_subagents.get(&sub.id) {
                        Some(existing) if compare_subagents(existing, sub) != Ordering::Greater => {}
                        _ => {
                            dedup_subagents.insert(sub.id.clone(), sub.clone());
                        }
                    }
                }
            }
            let mut subagents: Vec<SubagentActivityView> = dedup_subagents.into_values().collect();
            subagents.sort_by(compare_subagents);

            let best_session_liveness = acc
                .sessions
                .iter()
                .map(|s| s.liveness)
                .min()
                .unwrap_or(SessionLiveness::Idle);
            let subagent_liveness = if subagents.iter().any(|s| s.status == SubagentStatus::Working)
            {
                SessionLiveness::Running
            } else if subagents.iter().any(|s| s.status == SubagentStatus::Waiting) {
                SessionLiveness::Recent
            } else {
                SessionLiveness::Idle
            };
            let room_liveness = best_session_liveness.min(subagent_liveness);

            let non_idle_sessions = acc
                .sessions
                .iter()
                .filter(|s| s.liveness != SessionLiveness::Idle)
                .count();
            let main_ai_count = if room_liveness != SessionLiveness::Idle && non_idle_sessions > 0 {
                non_idle_sessions
            } else {
                acc.sessions.len()
            };
            let active_subagent_count = subagents
                .iter()
                .filter(|s| matches!(s.status, SubagentStatus::Working | SubagentStatus::Waiting))
                .count();
            let total_ai_count = main_ai_count + active_subagent_count;

            let is_focused = acc.workspace_id.is_some()
                && acc.topic_id.is_some()
                && acc.workspace_id.as_deref() == active_workspace_id
                && acc.topic_id.as_deref() == active_topic_id;

            let (goal_summary, active_work_summary) = acc
                .topic_id
                .as_deref()
                .and_then(|tid| topic_summaries.get(tid))
                .map(|s| (s.goal_summary.clone(), s.active_work_summary.clone()))
                .unwrap_or((None, None));

            let newest_member_ts = acc
                .sessions
                .iter()
                .map(|s| s.session.last_event_at.as_str())
                .min_by(|a, b| compare_timestamp_desc(a, b))
                .unwrap_or("")
                .to_string();

            let room = OfficeRoomView {
                room_key: acc.room_key,
                workspace_id: acc.workspace_id,
                workspace_name: acc.workspace_name,
                topic_id: acc.topic_id,
                topic_title: acc.topic_title,
                topic_archived: acc.topic_archived,
                goal_summary,
                active_work_summary,
                liveness: room_liveness,
                is_focused,
                sessions: acc.sessions,
                subagents,
                main_ai_count,
                active_subagent_count,
                total_ai_count,
            };
            (room, newest_member_ts)
        })
        .collect();

    rooms.sort_by(|(a, a_ts), (b, b_ts)| {
        a.liveness
            .cmp(&b.liveness)
            .then_with(|| b.is_focused.cmp(&a.is_focused))
            .then_with(|| compare_timestamp_desc(a_ts, b_ts))
            .then_with(|| a.room_key.cmp(&b.room_key))
    });

    rooms.into_iter().map(|(room, _)| room).collect()
}

fn tool_display_name(tool: ToolKind) -> &'static str {
    match tool {
        ToolKind::Antigravity => "Antigravity",
        ToolKind::Codex => "Codex",
        ToolKind::Claude => "Claude Code",
        ToolKind::Human => "Human",
    }
}

// =============================================================================
// Read-Only Bounded Subagent Discovery Entry Points
// =============================================================================

/// Discover live/recent subagents for a parent active session using the current UTC clock.
pub fn discover_subagents_for_session(session: &Session) -> Vec<SubagentActivityView> {
    discover_subagents_for_session_at(session, Utc::now())
}

/// Discover live/recent subagents for a parent active session relative to `now` (deterministic
/// for unit tests). Strictly read-only, bounded, and symlink-safe.
pub fn discover_subagents_for_session_at(
    session: &Session,
    now: DateTime<Utc>,
) -> Vec<SubagentActivityView> {
    let discovered = match session.tool {
        ToolKind::Antigravity => discover_antigravity_subagents(session, now),
        ToolKind::Claude => discover_claude_subagents(session, now),
        ToolKind::Codex => discover_codex_subagents(session, now),
        ToolKind::Human => Vec::new(),
    };

    // Deduplicate by `sub.id` (keeping the winner under `compare_subagents`) BEFORE sorting
    // and truncating to `MAX_SUBAGENTS_PER_PARENT` so `session.subagents` always maintains
    // unique IDs and exact parity with `build_office_rooms`.
    let mut dedup: HashMap<String, SubagentActivityView> = HashMap::with_capacity(discovered.len());
    for sub in discovered {
        match dedup.get(&sub.id) {
            Some(existing) if compare_subagents(existing, &sub) != Ordering::Greater => {}
            _ => {
                dedup.insert(sub.id.clone(), sub);
            }
        }
    }

    let mut subagents: Vec<SubagentActivityView> = dedup.into_values().collect();
    subagents.sort_by(compare_subagents);

    // Cap `Completed` subagents to at most `MAX_COMPLETED_SUBAGENTS_PER_PARENT` (6) per parent,
    // strictly prioritized AFTER all `Working` and `Waiting` subagents within
    // `MAX_SUBAGENTS_PER_PARENT` (16) so active workers are never crowded out.
    let mut completed_seen = 0usize;
    subagents.retain(|sub| {
        if sub.status == SubagentStatus::Completed {
            if completed_seen >= MAX_COMPLETED_SUBAGENTS_PER_PARENT {
                return false;
            }
            completed_seen += 1;
        }
        true
    });
    subagents.truncate(MAX_SUBAGENTS_PER_PARENT);
    subagents
}

// =============================================================================
// 1. Antigravity Discovery (`members.json` + `plan.json` + worker `update_focus` + `invoke_subagent`)
// =============================================================================

struct AntigravityLayout {
    brain_dir: PathBuf,
    parent_conv_id: String,
    sysgen_dir: PathBuf,
}

fn extract_antigravity_layout(log_path: &Path) -> Option<AntigravityLayout> {
    let file_name = log_path.file_name()?.to_str()?;
    if file_name != "transcript.jsonl" {
        return None;
    }
    let logs_dir = log_path.parent()?;
    if logs_dir.file_name()?.to_str()? != "logs" {
        return None;
    }
    let sysgen_dir = logs_dir.parent()?;
    if sysgen_dir.file_name()?.to_str()? != ".system_generated" {
        return None;
    }
    let conv_dir = sysgen_dir.parent()?;
    let parent_conv_id = conv_dir.file_name()?.to_str()?.to_string();
    if !is_safe_single_segment(&parent_conv_id) {
        return None;
    }
    let brain_dir = conv_dir.parent()?.to_path_buf();
    Some(AntigravityLayout {
        brain_dir,
        parent_conv_id,
        sysgen_dir: sysgen_dir.to_path_buf(),
    })
}

fn discover_antigravity_subagents(
    session: &Session,
    now: DateTime<Utc>,
) -> Vec<SubagentActivityView> {
    let log_path = Path::new(&session.log_path);
    let mut results: Vec<SubagentActivityView> = Vec::new();
    let mut seen_names_lower: HashSet<String> = HashSet::new();

    // 1a. Swarm `members.json` + `plan.json` + worker `update_focus` tail peek.
    if let Some(layout) = extract_antigravity_layout(log_path) {
        let swarm_dir = layout.sysgen_dir.join("swarm");
        if is_real_dir(&swarm_dir) {
            let members_path = swarm_dir.join("members.json");
            let plan_tasks = load_antigravity_plan_tasks(&swarm_dir.join("plan.json"));

            if let Some((members_bytes, members_mtime)) =
                read_bounded_file(&members_path, MAX_SWARM_JSON_BYTES)
            {
                if let Ok(root) = serde_json::from_slice::<Value>(&members_bytes) {
                    if let Some(members_map) = root.get("members").and_then(Value::as_object) {
                        // Partition qualifying members into active (`Working`/`Waiting`) vs
                        // completed (`killed`/`KILLED`/`COMPLETED`/`DONE`) BEFORE peeking worker
                        // transcripts so large historical `members.json` files stay strictly
                        // bounded and old killed workers never crowd out recently finished ones.
                        let mut active_candidates: Vec<(
                            &String,
                            &serde_json::Map<String, Value>,
                            SubagentStatus,
                        )> = Vec::new();
                        let mut completed_candidates: Vec<(
                            &String,
                            &serde_json::Map<String, Value>,
                            bool, // require_worker_transcript (true for killed workers)
                        )> = Vec::new();

                        for (member_name, member_val) in members_map {
                            let Some(member_obj) = member_val.as_object() else {
                                continue;
                            };

                            // Skip coordinator / parent self.
                            if member_name.eq_ignore_ascii_case("coordinator")
                                || member_obj
                                    .get("role")
                                    .and_then(Value::as_str)
                                    .is_some_and(|r| r.eq_ignore_ascii_case("coordinator"))
                            {
                                continue;
                            }
                            let raw_conv_id = member_obj
                                .get("conversation_id")
                                .and_then(Value::as_str)
                                .map(str::trim);
                            if raw_conv_id == Some(layout.parent_conv_id.as_str()) {
                                continue;
                            }

                            let phase = member_obj
                                .get("phase")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let desired_state = member_obj
                                .get("desired_state")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let is_killed = member_obj
                                .get("killed")
                                .and_then(Value::as_bool)
                                .unwrap_or(false)
                                || phase.eq_ignore_ascii_case("KILLED")
                                || desired_state.eq_ignore_ascii_case("KILLED");

                            if is_killed {
                                // Never surface killed `monitor` bots (coordinator already skipped).
                                if member_name.eq_ignore_ascii_case("monitor") {
                                    continue;
                                }
                                completed_candidates.push((member_name, member_obj, true));
                                continue;
                            }

                            let wake_mode = member_obj
                                .get("wake_mode")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let Some(status) = map_antigravity_member_status(phase, wake_mode)
                            else {
                                continue;
                            };

                            // Include `"monitor"` ONLY if actively `Working`; skip waiting/completed monitor bot.
                            if member_name.eq_ignore_ascii_case("monitor")
                                && status != SubagentStatus::Working
                            {
                                continue;
                            }

                            if status == SubagentStatus::Completed {
                                completed_candidates.push((member_name, member_obj, false));
                            } else {
                                active_candidates.push((member_name, member_obj, status));
                            }
                        }

                        let mut push_swarm_member = |member_name: &String,
                                                     member_obj: &serde_json::Map<String, Value>,
                                                     safe_conv_id: Option<&str>,
                                                     status: SubagentStatus,
                                                     current_focus: Option<String>,
                                                     updated_at: String| {
                            let raw_role = plan_tasks
                                .get(member_name)
                                .map(String::as_str)
                                .filter(|s| !s.trim().is_empty())
                                .or_else(|| {
                                    member_obj
                                        .get("role")
                                        .and_then(Value::as_str)
                                        .filter(|s| !s.trim().is_empty())
                                })
                                .unwrap_or("swarm worker");

                            let raw_id_key = match safe_conv_id {
                                Some(cid) => format!("{member_name}::{cid}"),
                                None => member_name.clone(),
                            };
                            let id_suffix = sanitize_id_token(&raw_id_key);
                            let name = truncate_chars(member_name, MAX_SUBAGENT_NAME_CHARS);
                            let role = truncate_chars(raw_role, MAX_SUBAGENT_ROLE_CHARS);

                            seen_names_lower.insert(name.to_ascii_lowercase());
                            seen_names_lower.insert(member_name.to_ascii_lowercase());

                            results.push(SubagentActivityView {
                                id: format!("ag-swarm:{}:{id_suffix}", session.id),
                                parent_session_id: session.id.clone(),
                                parent_tool: ToolKind::Antigravity,
                                name,
                                role,
                                status,
                                current_focus: current_focus
                                    .map(|f| truncate_chars(&f, MAX_SUBAGENT_FOCUS_CHARS)),
                                updated_at,
                            });
                        };

                        // Active (`Working` / `Waiting`) workers: prioritize `Working < Waiting`.
                        active_candidates.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(b.0)));
                        active_candidates.truncate(MAX_SUBAGENTS_PER_PARENT * 2);

                        for (member_name, member_obj, status) in active_candidates {
                            let raw_conv_id = member_obj
                                .get("conversation_id")
                                .and_then(Value::as_str)
                                .map(str::trim);

                            // Peek worker transcript tail (strictly single-segment conversation_id!).
                            let safe_conv_id = raw_conv_id.filter(|cid| {
                                is_safe_single_segment(cid) && *cid != layout.parent_conv_id
                            });
                            let (current_focus, worker_mtime) = match safe_conv_id {
                                Some(cid) => peek_antigravity_worker_focus(&layout.brain_dir, cid),
                                None => (None, None),
                            };

                            // Guard against long-abandoned/crashed swarms (>6h stale on disk).
                            let effective_mtime = match (worker_mtime, members_mtime) {
                                (Some(w), Some(m)) => Some(w.max(m)),
                                (Some(w), None) => Some(w),
                                (None, Some(m)) => Some(m),
                                (None, None) => None,
                            };
                            if let Some(st) = effective_mtime {
                                let dt = DateTime::<Utc>::from(st);
                                if (now - dt).num_seconds() > RECENT_WINDOW_SECS {
                                    continue;
                                }
                            }

                            let updated_at = effective_mtime
                                .map(|st| format_utc_rfc3339(DateTime::<Utc>::from(st)))
                                .unwrap_or_else(|| format_utc_rfc3339(now));

                            push_swarm_member(
                                member_name,
                                member_obj,
                                safe_conv_id,
                                status,
                                current_focus,
                                updated_at,
                            );
                        }

                        // Recently completed / killed workers (`mtime <= 30 min`):
                        // Symlink-safe `lstat` pre-filter first so historical killed workers never
                        // trigger unnecessary reads or alphabetically starve recent completions.
                        struct CompletedSwarmCandidate<'a> {
                            member_name: &'a String,
                            member_obj: &'a serde_json::Map<String, Value>,
                            safe_conv_id: Option<&'a str>,
                            require_worker_transcript: bool,
                            precheck_mtime: SystemTime,
                        }

                        let mut recent_completed: Vec<CompletedSwarmCandidate<'_>> = Vec::new();
                        for (member_name, member_obj, require_worker_transcript) in
                            completed_candidates.into_iter().take(MAX_DIR_ENTRIES_SCAN)
                        {
                            let raw_conv_id = member_obj
                                .get("conversation_id")
                                .and_then(Value::as_str)
                                .map(str::trim);
                            let safe_conv_id = raw_conv_id.filter(|cid| {
                                is_safe_single_segment(cid) && *cid != layout.parent_conv_id
                            });
                            let stat_mtime = safe_conv_id.and_then(|cid| {
                                stat_antigravity_worker_transcript_mtime(&layout.brain_dir, cid)
                            });
                            let precheck_mtime = if require_worker_transcript {
                                stat_mtime
                            } else {
                                stat_mtime.or(members_mtime)
                            };
                            let Some(st) = precheck_mtime else {
                                continue;
                            };
                            let dt = DateTime::<Utc>::from(st);
                            if (now - dt).num_seconds() > RECENT_COMPLETED_SUBAGENT_WINDOW_SECS {
                                continue;
                            }
                            recent_completed.push(CompletedSwarmCandidate {
                                member_name,
                                member_obj,
                                safe_conv_id,
                                require_worker_transcript,
                                precheck_mtime: st,
                            });
                        }

                        recent_completed.sort_by(|a, b| {
                            b.precheck_mtime
                                .cmp(&a.precheck_mtime)
                                .then_with(|| a.member_name.cmp(b.member_name))
                        });

                        let mut completed_added = 0usize;
                        for cand in recent_completed
                            .into_iter()
                            .take(MAX_COMPLETED_SUBAGENTS_PER_PARENT * 2)
                        {
                            if completed_added >= MAX_COMPLETED_SUBAGENTS_PER_PARENT {
                                break;
                            }
                            let (current_focus, worker_mtime) = match cand.safe_conv_id {
                                Some(cid) => peek_antigravity_worker_focus(&layout.brain_dir, cid),
                                None => (None, None),
                            };
                            let effective_mtime = if cand.require_worker_transcript {
                                worker_mtime
                            } else {
                                worker_mtime.or(members_mtime)
                            };
                            let Some(st) = effective_mtime else {
                                continue;
                            };
                            let dt = DateTime::<Utc>::from(st);
                            if (now - dt).num_seconds() > RECENT_COMPLETED_SUBAGENT_WINDOW_SECS {
                                continue;
                            }

                            push_swarm_member(
                                cand.member_name,
                                cand.member_obj,
                                cand.safe_conv_id,
                                SubagentStatus::Completed,
                                current_focus,
                                format_utc_rfc3339(dt),
                            );
                            completed_added += 1;
                        }
                    }
                }
            }
        }
    }

    // 1b. Parent `transcript.jsonl` tail peek for recent `invoke_subagent` calls (<= 30 min):
    //     <= 5 min -> `Working`, 5m..=30m -> `Completed`.
    if let Some((tail_bytes, file_mtime)) =
        read_file_tail_bounded(log_path, MAX_PARENT_TAIL_BYTES)
    {
        let mut invoke_by_key: HashMap<String, SubagentActivityView> = HashMap::new();
        let fallback_dt = file_mtime.map(DateTime::<Utc>::from);

        for line in tail_lines_from_bytes(&tail_bytes) {
            if !line.contains("invoke_subagent") {
                continue;
            }
            let Ok(val) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            let Some(tool_calls) = val.get("tool_calls").and_then(Value::as_array) else {
                continue;
            };
            let line_dt = val
                .get("created_at")
                .or_else(|| val.get("timestamp"))
                .and_then(Value::as_str)
                .and_then(parse_rfc3339_utc)
                .or(fallback_dt);
            let Some(event_dt) = line_dt else {
                continue;
            };
            let age_secs = (now - event_dt).num_seconds();
            if age_secs > RECENT_COMPLETED_SUBAGENT_WINDOW_SECS {
                continue;
            }

            let status = if age_secs <= RUNNING_WINDOW_SECS {
                SubagentStatus::Working
            } else {
                SubagentStatus::Completed
            };

            for tc in tool_calls {
                let Some(tc_name) = tc.get("name").and_then(Value::as_str) else {
                    continue;
                };
                if tc_name != "invoke_subagent" {
                    continue;
                }
                let args = tc.get("args").and_then(Value::as_object);
                let role_arg = args.and_then(|a| {
                    a.get("Role")
                        .or_else(|| a.get("role"))
                        .and_then(unwrap_tool_arg_str)
                });
                let type_name = args.and_then(|a| {
                    a.get("TypeName")
                        .or_else(|| a.get("type_name"))
                        .and_then(unwrap_tool_arg_str)
                });
                let prompt = args.and_then(|a| {
                    a.get("Prompt")
                        .or_else(|| a.get("prompt"))
                        .and_then(unwrap_tool_arg_str)
                });

                let raw_name = role_arg
                    .as_deref()
                    .or(type_name.as_deref())
                    .unwrap_or("subagent");
                let name = truncate_chars(raw_name, MAX_SUBAGENT_NAME_CHARS);
                let name_key = name.to_ascii_lowercase();
                if seen_names_lower.contains(&name_key) {
                    continue;
                }

                let prompt_summary = prompt
                    .as_deref()
                    .map(extract_first_meaningful_line)
                    .filter(|s| !s.is_empty());
                let raw_role = type_name
                    .as_deref()
                    .filter(|t| !t.eq_ignore_ascii_case(raw_name))
                    .or(prompt_summary.as_deref())
                    .or(role_arg.as_deref())
                    .unwrap_or("subagent");
                let role = truncate_chars(raw_role, MAX_SUBAGENT_ROLE_CHARS);
                let current_focus = prompt_summary
                    .as_deref()
                    .map(|p| truncate_chars(p, MAX_SUBAGENT_FOCUS_CHARS))
                    .filter(|f| !f.is_empty());

                let dedup_key = format!("{}::{}", name_key, role.to_ascii_lowercase());
                let candidate = SubagentActivityView {
                    id: format!(
                        "ag-invoke:{}:{}",
                        session.id,
                        sanitize_id_token(&dedup_key)
                    ),
                    parent_session_id: session.id.clone(),
                    parent_tool: ToolKind::Antigravity,
                    name,
                    role,
                    status,
                    current_focus,
                    updated_at: format_utc_rfc3339(event_dt),
                };

                match invoke_by_key.get(&dedup_key) {
                    Some(prev) if compare_subagents(prev, &candidate) != Ordering::Greater => {}
                    _ => {
                        invoke_by_key.insert(dedup_key, candidate);
                    }
                }
            }
        }

        results.extend(invoke_by_key.into_values());
    }

    results
}

fn map_antigravity_member_status(phase: &str, wake_mode: &str) -> Option<SubagentStatus> {
    if phase.eq_ignore_ascii_case("WORKING") {
        Some(SubagentStatus::Working)
    } else if phase.eq_ignore_ascii_case("WAITING") || phase.eq_ignore_ascii_case("STOPPED") {
        Some(SubagentStatus::Waiting)
    } else if phase.eq_ignore_ascii_case("RUNNING") {
        // Real Antigravity `members.json` uses `phase: "RUNNING"` paired with
        // `wake_mode: "working"` (active turn) vs `"anything"` / `"mentions"` (parked/waiting).
        if wake_mode.is_empty() || wake_mode.eq_ignore_ascii_case("working") {
            Some(SubagentStatus::Working)
        } else {
            Some(SubagentStatus::Waiting)
        }
    } else if phase.eq_ignore_ascii_case("COMPLETED") || phase.eq_ignore_ascii_case("DONE") {
        Some(SubagentStatus::Completed)
    } else {
        None
    }
}

fn load_antigravity_plan_tasks(plan_path: &Path) -> HashMap<String, String> {
    let mut tasks = HashMap::new();
    let Some((bytes, _)) = read_bounded_file(plan_path, MAX_SWARM_JSON_BYTES) else {
        return tasks;
    };
    let Ok(val) = serde_json::from_slice::<Value>(&bytes) else {
        return tasks;
    };
    if let Some(map) = val.get("tasks").and_then(Value::as_object) {
        for (k, v) in map {
            if let Some(s) = v.as_str() {
                let trimmed = normalize_single_line(s);
                if !trimmed.is_empty() {
                    tasks.insert(k.clone(), trimmed);
                }
            }
        }
    }
    tasks
}

fn resolve_antigravity_worker_transcript_path(
    brain_dir: &Path,
    worker_conv_id: &str,
) -> Option<PathBuf> {
    if !is_safe_single_segment(worker_conv_id) {
        return None;
    }
    let worker_dir = brain_dir.join(worker_conv_id);
    if !is_real_dir(&worker_dir) {
        return None;
    }
    let sysgen_dir = worker_dir.join(".system_generated");
    if !is_real_dir(&sysgen_dir) {
        return None;
    }
    let logs_dir = sysgen_dir.join("logs");
    if !is_real_dir(&logs_dir) {
        return None;
    }
    Some(logs_dir.join("transcript.jsonl"))
}

fn stat_antigravity_worker_transcript_mtime(
    brain_dir: &Path,
    worker_conv_id: &str,
) -> Option<SystemTime> {
    let transcript_path = resolve_antigravity_worker_transcript_path(brain_dir, worker_conv_id)?;
    fs::symlink_metadata(&transcript_path)
        .ok()
        .filter(|m| m.file_type().is_file())
        .and_then(|m| m.modified().ok())
}

fn peek_antigravity_worker_focus(
    brain_dir: &Path,
    worker_conv_id: &str,
) -> (Option<String>, Option<SystemTime>) {
    let Some(transcript_path) =
        resolve_antigravity_worker_transcript_path(brain_dir, worker_conv_id)
    else {
        return (None, None);
    };
    let Some((tail_bytes, mtime)) =
        read_file_tail_bounded(&transcript_path, MAX_SUBAGENT_TAIL_BYTES)
    else {
        return (None, None);
    };

    // Scan lines newest -> oldest for the latest `update_focus` tool call.
    let lines: Vec<&str> = tail_lines_from_bytes(&tail_bytes).collect();
    for line in lines.into_iter().rev() {
        if !line.contains("update_focus") {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let Some(tool_calls) = val.get("tool_calls").and_then(Value::as_array) else {
            continue;
        };
        for tc in tool_calls.iter().rev() {
            if tc.get("name").and_then(Value::as_str) != Some("update_focus") {
                continue;
            }
            if let Some(focus) = tc
                .get("args")
                .and_then(Value::as_object)
                .and_then(|a| a.get("focus").or_else(|| a.get("Focus")))
                .and_then(unwrap_tool_arg_str)
            {
                let cleaned = normalize_single_line(&focus);
                if !cleaned.is_empty() {
                    return (Some(cleaned), mtime);
                }
            }
        }
    }

    (None, mtime)
}

// =============================================================================
// 2. Claude Code Discovery (`.../<project>/<parent-session-id>/subagents/agent-*.jsonl`)
// =============================================================================

fn extract_claude_subagents_dir(log_path: &Path) -> Option<PathBuf> {
    if log_path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
        return None;
    }
    let stem = log_path.file_stem()?.to_str()?;
    if !is_safe_single_segment(stem) {
        return None;
    }
    let project_dir = log_path.parent()?;
    let session_dir = project_dir.join(stem);
    if !is_real_dir(&session_dir) {
        return None;
    }
    let subagents_dir = session_dir.join("subagents");
    if !is_real_dir(&subagents_dir) {
        return None;
    }
    Some(subagents_dir)
}

fn discover_claude_subagents(session: &Session, now: DateTime<Utc>) -> Vec<SubagentActivityView> {
    let Some(subagents_dir) = extract_claude_subagents_dir(Path::new(&session.log_path)) else {
        return Vec::new();
    };
    let Ok(read_dir) = fs::read_dir(&subagents_dir) else {
        return Vec::new();
    };

    let mut candidates: Vec<(PathBuf, String, SystemTime)> = Vec::new();
    for entry in read_dir.take(MAX_DIR_ENTRIES_SCAN).flatten() {
        let name_os = entry.file_name();
        let Some(name_str) = name_os.to_str() else {
            continue;
        };
        if !name_str.starts_with("agent-") || !name_str.ends_with(".jsonl") {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !meta.file_type().is_file() {
            continue;
        }
        let Ok(mtime) = meta.modified() else {
            continue;
        };
        let dt = DateTime::<Utc>::from(mtime);
        if (now - dt).num_seconds() > SUBAGENT_WAITING_WINDOW_SECS {
            continue;
        }
        let stem = name_str.trim_end_matches(".jsonl").to_string();
        candidates.push((path, stem, mtime));
    }

    candidates.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
    candidates.truncate(MAX_SUBAGENTS_PER_PARENT);

    let mut results = Vec::with_capacity(candidates.len());
    for (path, stem, mtime) in candidates {
        let dt = DateTime::<Utc>::from(mtime);
        let age_secs = (now - dt).num_seconds();
        let status = if age_secs <= RUNNING_WINDOW_SECS {
            SubagentStatus::Working
        } else {
            SubagentStatus::Waiting
        };

        let mut agent_id: Option<String> = None;
        let mut slug: Option<String> = None;
        let mut first_prompt: Option<String> = None;

        if let Some((head_bytes, _)) = read_file_head_bounded(&path, MAX_SUBAGENT_HEAD_BYTES) {
            let mut parsed_any_line = false;
            for line in lines_from_bytes(&head_bytes) {
                let Ok(val) = serde_json::from_str::<Value>(line) else {
                    continue;
                };
                parsed_any_line = true;
                if agent_id.is_none() {
                    agent_id = val
                        .get("agentId")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(String::from);
                }
                if slug.is_none() {
                    slug = val
                        .get("slug")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(String::from);
                }
                if first_prompt.is_none() {
                    let is_user = val.get("type").and_then(Value::as_str) == Some("user")
                        || val
                            .get("message")
                            .and_then(|m| m.get("role"))
                            .and_then(Value::as_str)
                            == Some("user");
                    if is_user {
                        if let Some(prompt_text) = extract_claude_prompt_summary(
                            val.get("message").and_then(|m| m.get("content")),
                        ) {
                            first_prompt = Some(prompt_text);
                        }
                    }
                }
                if agent_id.is_some() && slug.is_some() && first_prompt.is_some() {
                    break;
                }
            }

            // If line 0 exceeded 8 KiB (e.g. a very long initial subagent prompt) and got
            // truncated mid-JSON, safely recover `agentId` and opening prompt prefix from head.
            if !parsed_any_line {
                let head_str = String::from_utf8_lossy(&head_bytes);
                if agent_id.is_none() {
                    agent_id = extract_json_string_field_prefix(&head_str, "agentId");
                }
                if slug.is_none() {
                    slug = extract_json_string_field_prefix(&head_str, "slug");
                }
                if first_prompt.is_none() {
                    first_prompt = extract_json_string_field_prefix(&head_str, "content")
                        .filter(|s| {
                            !s.starts_with("<system-reminder>") && !s.starts_with("<local-command")
                        })
                        .map(|s| extract_first_meaningful_line(&s))
                        .filter(|s| !s.is_empty());
                }
            }
        }

        let mut current_focus: Option<String> = None;
        if let Some(tail_chunk) = read_file_tail_chunk_bounded(&path, MAX_SUBAGENT_TAIL_BYTES) {
            let complete_tail = tail_chunk.complete_lines_bytes();
            current_focus = extract_claude_latest_tool_name(complete_tail)
                .map(|t| truncate_chars(&t, MAX_SUBAGENT_FOCUS_CHARS));
            // Tail lines in Claude Code subagent transcripts also carry `agentId` and `slug`,
            // which rescues metadata when line 0 was > 8 KiB.
            if agent_id.is_none() || slug.is_none() {
                for line in tail_lines_from_bytes(complete_tail)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                {
                    let Ok(val) = serde_json::from_str::<Value>(line) else {
                        continue;
                    };
                    if agent_id.is_none() {
                        agent_id = val
                            .get("agentId")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(String::from);
                    }
                    if slug.is_none() {
                        slug = val
                            .get("slug")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(String::from);
                    }
                    if agent_id.is_some() && slug.is_some() {
                        break;
                    }
                }
            }
            // If the final JSONL line itself exceeded `MAX_SUBAGENT_TAIL_BYTES` (leaving 0
            // complete lines after newline draining), rescue trailing `slug`/`agentId` from
            // the bounded raw tail bytes with zero extra I/O.
            if agent_id.is_none() || slug.is_none() {
                let raw_tail_str = String::from_utf8_lossy(tail_chunk.raw_bytes());
                if slug.is_none() {
                    slug = extract_last_json_string_field(&raw_tail_str, "slug");
                }
                if agent_id.is_none() {
                    agent_id = extract_last_json_string_field(&raw_tail_str, "agentId");
                }
            }
        }

        let id_token = agent_id.as_deref().unwrap_or(&stem);
        let raw_name = slug
            .as_deref()
            .or(agent_id.as_deref())
            .unwrap_or(&stem);
        let raw_role = first_prompt.as_deref().unwrap_or("Claude subagent");

        results.push(SubagentActivityView {
            id: format!("claude:{}:{}", session.id, sanitize_id_token(id_token)),
            parent_session_id: session.id.clone(),
            parent_tool: ToolKind::Claude,
            name: truncate_chars(raw_name, MAX_SUBAGENT_NAME_CHARS),
            role: truncate_chars(raw_role, MAX_SUBAGENT_ROLE_CHARS),
            status,
            current_focus,
            updated_at: format_utc_rfc3339(dt),
        });
    }

    results
}

fn extract_claude_prompt_summary(content: Option<&Value>) -> Option<String> {
    let val = content?;
    match val {
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty()
                || trimmed.starts_with("<system-reminder>")
                || trimmed.starts_with("<local-command")
            {
                return None;
            }
            let first = extract_first_meaningful_line(trimmed);
            if first.is_empty() {
                None
            } else {
                Some(first)
            }
        }
        Value::Array(items) => {
            for item in items {
                if item.get("type").and_then(Value::as_str) != Some("text") {
                    continue;
                }
                if let Some(text) = item.get("text").and_then(Value::as_str) {
                    let trimmed = text.trim();
                    if trimmed.is_empty()
                        || trimmed.starts_with("<system-reminder>")
                        || trimmed.starts_with("<local-command")
                    {
                        continue;
                    }
                    let first = extract_first_meaningful_line(trimmed);
                    if !first.is_empty() {
                        return Some(first);
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn extract_claude_latest_tool_name(tail_bytes: &[u8]) -> Option<String> {
    let lines: Vec<&str> = tail_lines_from_bytes(tail_bytes).collect();
    for line in lines.into_iter().rev() {
        if !line.contains("tool_use") {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let Some(items) = val
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(Value::as_array)
        else {
            continue;
        };
        for item in items.iter().rev() {
            if item.get("type").and_then(Value::as_str) == Some("tool_use") {
                if let Some(name) = item.get("name").and_then(Value::as_str) {
                    let cleaned = normalize_single_line(name);
                    if !cleaned.is_empty() {
                        return Some(cleaned);
                    }
                }
            }
        }
    }
    None
}

// =============================================================================
// 3. Codex Discovery (sibling `rollout-*.jsonl` + fallback parent `spawn_agent`)
// =============================================================================

fn discover_codex_subagents(session: &Session, now: DateTime<Utc>) -> Vec<SubagentActivityView> {
    let log_path = Path::new(&session.log_path);
    let parent_file_name = log_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    let parent_external_id = session
        .external_session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| read_codex_session_id_from_head(log_path));

    let parent_meta = fs::symlink_metadata(log_path).ok();
    let mut results: Vec<SubagentActivityView> = Vec::new();

    // 3a. Scan sibling `rollout-*.jsonl` files in the same date directory (cap 24 within 60 min).
    if let (Some(parent_ext_id), Some(parent_dir)) =
        (parent_external_id.as_deref(), log_path.parent())
    {
        if let Ok(read_dir) = fs::read_dir(parent_dir) {
            let mut siblings: Vec<(PathBuf, String, SystemTime)> = Vec::new();
            for entry in read_dir.take(MAX_DIR_ENTRIES_SCAN).flatten() {
                let name_os = entry.file_name();
                let Some(name_str) = name_os.to_str() else {
                    continue;
                };
                if !name_str.starts_with("rollout-") || !name_str.ends_with(".jsonl") {
                    continue;
                }
                if name_str == parent_file_name {
                    continue;
                }
                let path = entry.path();
                let Ok(meta) = fs::symlink_metadata(&path) else {
                    continue;
                };
                if !meta.file_type().is_file() {
                    continue;
                }
                if let Some(ref p_meta) = parent_meta {
                    if same_file_identity(p_meta, &meta) {
                        continue;
                    }
                }
                let Ok(mtime) = meta.modified() else {
                    continue;
                };
                let dt = DateTime::<Utc>::from(mtime);
                if (now - dt).num_seconds() > SUBAGENT_WAITING_WINDOW_SECS {
                    continue;
                }
                let stem = name_str.trim_end_matches(".jsonl").to_string();
                siblings.push((path, stem, mtime));
            }

            siblings.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
            siblings.truncate(MAX_CODEX_SIBLING_SCAN);

            for (path, stem, mtime) in siblings {
                if results.len() >= MAX_SUBAGENTS_PER_PARENT {
                    break;
                }
                let Some((head_bytes, _)) = read_file_head_bounded(&path, MAX_CODEX_HEAD_BYTES)
                else {
                    continue;
                };
                let Some(first_line) = lines_from_bytes(&head_bytes).next() else {
                    continue;
                };
                let Ok(meta_val) = serde_json::from_str::<Value>(first_line) else {
                    continue;
                };
                if meta_val.get("type").and_then(Value::as_str) != Some("session_meta") {
                    continue;
                }
                let Some(payload) = meta_val.get("payload").and_then(Value::as_object) else {
                    continue;
                };

                let child_id = payload
                    .get("id")
                    .or_else(|| payload.get("session_id"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                if child_id == Some(parent_ext_id) {
                    continue;
                }

                let thread_spawn = payload
                    .get("source")
                    .and_then(|s| s.get("subagent"))
                    .and_then(|s| s.get("thread_spawn"));
                let parent_thread_id = thread_spawn
                    .and_then(|ts| ts.get("parent_thread_id"))
                    .and_then(Value::as_str)
                    .map(str::trim);
                let forked_from_id = payload
                    .get("forked_from_id")
                    .and_then(Value::as_str)
                    .map(str::trim);

                let matches_parent = parent_thread_id == Some(parent_ext_id)
                    || forked_from_id == Some(parent_ext_id);
                if !matches_parent {
                    continue;
                }

                let nickname = payload
                    .get("agent_nickname")
                    .and_then(Value::as_str)
                    .or_else(|| {
                        thread_spawn
                            .and_then(|ts| ts.get("agent_nickname"))
                            .and_then(Value::as_str)
                    })
                    .or_else(|| {
                        payload
                            .get("source")
                            .and_then(|s| s.get("subagent"))
                            .and_then(|s| s.get("agent_nickname"))
                            .and_then(Value::as_str)
                    })
                    .map(str::trim)
                    .filter(|s| !s.is_empty());

                let agent_role = payload
                    .get("agent_role")
                    .and_then(Value::as_str)
                    .or_else(|| {
                        thread_spawn
                            .and_then(|ts| ts.get("agent_role"))
                            .and_then(Value::as_str)
                    })
                    .or_else(|| {
                        payload
                            .get("source")
                            .and_then(|s| s.get("subagent"))
                            .and_then(|s| s.get("agent_role"))
                            .and_then(Value::as_str)
                    })
                    .map(str::trim)
                    .filter(|s| !s.is_empty());

                let dt = DateTime::<Utc>::from(mtime);
                let age_secs = (now - dt).num_seconds();
                let status = if age_secs <= RUNNING_WINDOW_SECS {
                    SubagentStatus::Working
                } else {
                    SubagentStatus::Waiting
                };

                let current_focus = read_file_tail_bounded(&path, MAX_SUBAGENT_TAIL_BYTES)
                    .and_then(|(tail_bytes, _)| extract_codex_latest_focus(&tail_bytes))
                    .map(|f| truncate_chars(&f, MAX_SUBAGENT_FOCUS_CHARS));

                let id_token = child_id.unwrap_or(&stem);
                let raw_name = nickname
                    .or(agent_role)
                    .or(child_id)
                    .unwrap_or(&stem);
                let raw_role = agent_role.unwrap_or("Codex subagent");

                results.push(SubagentActivityView {
                    id: format!("codex:{}:{}", session.id, sanitize_id_token(id_token)),
                    parent_session_id: session.id.clone(),
                    parent_tool: ToolKind::Codex,
                    name: truncate_chars(raw_name, MAX_SUBAGENT_NAME_CHARS),
                    role: truncate_chars(raw_role, MAX_SUBAGENT_ROLE_CHARS),
                    status,
                    current_focus,
                    updated_at: format_utc_rfc3339(dt),
                });
            }
        }
    }

    // 3b. Fallback: peek parent tail (<= 32 KiB) for recent `spawn_agent` calls within 60 min
    // if no separate sibling rollout file matched.
    if results.is_empty() {
        if let Some((tail_bytes, file_mtime)) =
            read_file_tail_bounded(log_path, MAX_PARENT_TAIL_BYTES)
        {
            let fallback_dt = file_mtime.map(DateTime::<Utc>::from);
            let mut spawned_by_key: HashMap<String, SubagentActivityView> = HashMap::new();

            for line in tail_lines_from_bytes(&tail_bytes) {
                if !line.contains("spawn_agent") {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<Value>(line) else {
                    continue;
                };
                if val.get("type").and_then(Value::as_str) != Some("response_item") {
                    continue;
                }
                let Some(payload) = val.get("payload").and_then(Value::as_object) else {
                    continue;
                };
                let ptype = payload.get("type").and_then(Value::as_str).unwrap_or("");
                if ptype != "function_call" && ptype != "custom_tool_call" {
                    continue;
                }
                if payload.get("name").and_then(Value::as_str) != Some("spawn_agent") {
                    continue;
                }

                let event_dt = val
                    .get("timestamp")
                    .and_then(Value::as_str)
                    .and_then(parse_rfc3339_utc)
                    .or(fallback_dt);
                let Some(event_dt) = event_dt else {
                    continue;
                };
                let age_secs = (now - event_dt).num_seconds();
                if age_secs > SUBAGENT_WAITING_WINDOW_SECS {
                    continue;
                }

                let status = if age_secs <= RUNNING_WINDOW_SECS {
                    SubagentStatus::Working
                } else {
                    SubagentStatus::Waiting
                };

                let args_val = parse_codex_tool_arguments(payload.get("arguments").or_else(|| payload.get("input")));
                let args_obj = args_val.as_ref().and_then(Value::as_object);

                let nickname = args_obj
                    .and_then(|a| {
                        a.get("agent_nickname")
                            .or_else(|| a.get("nickname"))
                            .or_else(|| a.get("name"))
                            .and_then(Value::as_str)
                    })
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let role_arg = args_obj
                    .and_then(|a| {
                        a.get("agent_role")
                            .or_else(|| a.get("agent_type"))
                            .or_else(|| a.get("role"))
                            .and_then(Value::as_str)
                    })
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let message = args_obj
                    .and_then(|a| {
                        a.get("message")
                            .or_else(|| a.get("prompt"))
                            .or_else(|| a.get("task"))
                            .and_then(Value::as_str)
                    })
                    .map(extract_first_meaningful_line)
                    .filter(|s| !s.is_empty());

                let call_id = payload
                    .get("call_id")
                    .or_else(|| payload.get("id"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());

                let raw_name = nickname.or(role_arg).unwrap_or("codex-subagent");
                let name = truncate_chars(raw_name, MAX_SUBAGENT_NAME_CHARS);
                let raw_role = role_arg
                    .or(message.as_deref())
                    .unwrap_or("Codex subagent");
                let role = truncate_chars(raw_role, MAX_SUBAGENT_ROLE_CHARS);
                let current_focus = message
                    .as_deref()
                    .map(|m| truncate_chars(m, MAX_SUBAGENT_FOCUS_CHARS))
                    .filter(|f| !f.is_empty());

                let dedup_key = call_id
                    .map(String::from)
                    .unwrap_or_else(|| format!("{}::{}", name.to_ascii_lowercase(), role.to_ascii_lowercase()));

                let candidate = SubagentActivityView {
                    id: format!(
                        "codex-spawn:{}:{}",
                        session.id,
                        sanitize_id_token(&dedup_key)
                    ),
                    parent_session_id: session.id.clone(),
                    parent_tool: ToolKind::Codex,
                    name,
                    role,
                    status,
                    current_focus,
                    updated_at: format_utc_rfc3339(event_dt),
                };

                match spawned_by_key.get(&dedup_key) {
                    Some(prev) if compare_subagents(prev, &candidate) != Ordering::Greater => {}
                    _ => {
                        spawned_by_key.insert(dedup_key, candidate);
                    }
                }
            }

            results.extend(spawned_by_key.into_values());
        }
    }

    results
}

fn read_codex_session_id_from_head(log_path: &Path) -> Option<String> {
    let (head_bytes, _) = read_file_head_bounded(log_path, MAX_CODEX_HEAD_BYTES)?;
    let first_line = lines_from_bytes(&head_bytes).next()?;
    let val = serde_json::from_str::<Value>(first_line).ok()?;
    if val.get("type").and_then(Value::as_str) != Some("session_meta") {
        return None;
    }
    let payload = val.get("payload")?.as_object()?;
    payload
        .get("id")
        .or_else(|| payload.get("session_id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
}

fn parse_codex_tool_arguments(val: Option<&Value>) -> Option<Value> {
    match val? {
        Value::Object(_) => val.cloned(),
        Value::String(s) => serde_json::from_str::<Value>(s).ok(),
        _ => None,
    }
}

fn extract_codex_latest_focus(tail_bytes: &[u8]) -> Option<String> {
    let lines: Vec<&str> = tail_lines_from_bytes(tail_bytes).collect();
    for line in lines.into_iter().rev() {
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let kind = val.get("type").and_then(Value::as_str).unwrap_or("");
        let Some(payload) = val.get("payload").and_then(Value::as_object) else {
            continue;
        };

        if kind == "response_item" {
            let ptype = payload.get("type").and_then(Value::as_str).unwrap_or("");
            if ptype == "function_call" || ptype == "custom_tool_call" {
                if let Some(name) = payload.get("name").and_then(Value::as_str) {
                    let cleaned = normalize_single_line(name);
                    if !cleaned.is_empty() {
                        return Some(cleaned);
                    }
                }
            } else if ptype == "message"
                && payload.get("role").and_then(Value::as_str) == Some("assistant")
            {
                if let Some(text) = extract_codex_message_preview(payload.get("content")) {
                    return Some(text);
                }
            }
        } else if kind == "event_msg" {
            let ptype = payload.get("type").and_then(Value::as_str).unwrap_or("");
            if matches!(ptype, "agent_message" | "agent_reasoning") {
                if let Some(text) = payload
                    .get("message")
                    .or_else(|| payload.get("text"))
                    .and_then(Value::as_str)
                {
                    let first = extract_first_meaningful_line(text);
                    if !first.is_empty() {
                        return Some(first);
                    }
                }
            }
        }
    }
    None
}

fn extract_codex_message_preview(content: Option<&Value>) -> Option<String> {
    match content? {
        Value::String(s) => {
            let first = extract_first_meaningful_line(s);
            if first.is_empty() { None } else { Some(first) }
        }
        Value::Array(items) => {
            for item in items.iter().rev() {
                if let Some(text) = item.get("text").and_then(Value::as_str) {
                    let first = extract_first_meaningful_line(text);
                    if !first.is_empty() {
                        return Some(first);
                    }
                }
            }
            None
        }
        _ => None,
    }
}

// =============================================================================
// Symlink-Safe Bounded File I/O & String Helpers
// =============================================================================

/// Validate that `seg` is a single safe path component (no `/`, `\`, `..`, `.`, `\0`, or control chars).
pub(crate) fn is_safe_single_segment(seg: &str) -> bool {
    if seg.is_empty()
        || seg.len() > 128
        || seg == "."
        || seg == ".."
        || seg.contains('/')
        || seg.contains('\\')
        || seg.contains('\0')
        || seg.chars().any(char::is_control)
    {
        return false;
    }
    let mut comps = Path::new(seg).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}

fn is_real_dir(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|m| m.file_type().is_dir())
        .unwrap_or(false)
}

#[cfg(unix)]
fn same_file_identity(a: &Metadata, b: &Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    a.dev() == b.dev() && a.ino() == b.ino()
}

#[cfg(not(unix))]
fn same_file_identity(_a: &Metadata, _b: &Metadata) -> bool {
    false
}

#[cfg(unix)]
fn unix_no_follow_nonblock_flags() -> i32 {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))]
    {
        const O_NONBLOCK: i32 = 0x0004;
        const O_NOFOLLOW: i32 = 0x0100;
        O_NOFOLLOW | O_NONBLOCK
    }
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "aarch64", target_arch = "arm")
    ))]
    {
        const O_NONBLOCK: i32 = 0o4000;
        const O_NOFOLLOW: i32 = 0o100000;
        O_NOFOLLOW | O_NONBLOCK
    }
    #[cfg(all(
        target_os = "linux",
        not(any(target_arch = "aarch64", target_arch = "arm"))
    ))]
    {
        const O_NONBLOCK: i32 = 0o4000;
        const O_NOFOLLOW: i32 = 0o400000;
        O_NOFOLLOW | O_NONBLOCK
    }
    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        target_os = "linux"
    )))]
    {
        0
    }
}

#[cfg(unix)]
fn open_read_no_follow_nonblock(path: &Path) -> std::io::Result<File> {
    use std::fs::OpenOptions;
    use std::os::unix::fs::OpenOptionsExt;
    OpenOptions::new()
        .read(true)
        .custom_flags(unix_no_follow_nonblock_flags())
        .open(path)
}

#[cfg(not(unix))]
fn open_read_no_follow_nonblock(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

/// Open a regular file ONLY if `symlink_metadata` confirms it is a real file, atomic
/// `O_NOFOLLOW | O_NONBLOCK` open succeeds without following symlinks or blocking on FIFOs,
/// `fstat` confirms a regular file, and Unix `(dev, ino)` matches `lstat`.
fn open_regular_file_no_symlink(path: &Path) -> Option<(File, Metadata)> {
    let lstat = fs::symlink_metadata(path).ok()?;
    if !lstat.file_type().is_file() {
        return None;
    }
    let file = open_read_no_follow_nonblock(path).ok()?;
    let fstat = file.metadata().ok()?;
    if !fstat.file_type().is_file() {
        return None;
    }
    #[cfg(unix)]
    if !same_file_identity(&lstat, &fstat) {
        return None;
    }
    Some((file, fstat))
}

/// Read an entire regular file into memory if and only if its size is `<= max_bytes`.
fn read_bounded_file(path: &Path, max_bytes: u64) -> Option<(Vec<u8>, Option<SystemTime>)> {
    let (file, meta) = open_regular_file_no_symlink(path)?;
    if meta.len() > max_bytes {
        return None;
    }
    let mtime = meta.modified().ok();
    let mut buf = Vec::with_capacity(meta.len().min(max_bytes) as usize);
    let mut limited = file.take(max_bytes.saturating_add(1));
    if limited.read_to_end(&mut buf).is_err() {
        return None;
    }
    if (buf.len() as u64) > max_bytes {
        return None;
    }
    Some((buf, mtime))
}

/// Read at most the first `max_bytes` of a regular file (symlink-safe).
fn read_file_head_bounded(path: &Path, max_bytes: u64) -> Option<(Vec<u8>, Option<SystemTime>)> {
    let (file, meta) = open_regular_file_no_symlink(path)?;
    let mtime = meta.modified().ok();
    let mut buf = Vec::with_capacity(meta.len().min(max_bytes) as usize);
    let mut limited = file.take(max_bytes);
    if limited.read_to_end(&mut buf).is_err() {
        return None;
    }
    Some((buf, mtime))
}

/// Bounded tail read preserving both the raw bounded tail window and the offset where
/// complete newline-delimited JSONL lines begin.
struct TailChunk {
    raw: Vec<u8>,
    complete_lines_start: usize,
    mtime: Option<SystemTime>,
}

impl TailChunk {
    fn raw_bytes(&self) -> &[u8] {
        &self.raw
    }

    fn complete_lines_bytes(&self) -> &[u8] {
        &self.raw[self.complete_lines_start..]
    }
}

/// Read at most the last `max_bytes` of a regular file (symlink-safe), recording the
/// byte offset of the first complete line when seeking past byte 0.
fn read_file_tail_chunk_bounded(path: &Path, max_bytes: u64) -> Option<TailChunk> {
    let (mut file, meta) = open_regular_file_no_symlink(path)?;
    let mtime = meta.modified().ok();
    let len = meta.len();
    let seeked = if len > max_bytes {
        let start = len - max_bytes;
        if file.seek(SeekFrom::Start(start)).is_err() {
            return None;
        }
        true
    } else {
        false
    };

    let mut raw = Vec::with_capacity(len.min(max_bytes) as usize);
    let mut limited = file.take(max_bytes);
    if limited.read_to_end(&mut raw).is_err() {
        return None;
    }

    let complete_lines_start = if seeked {
        match raw.iter().position(|&b| b == b'\n') {
            Some(pos) => pos + 1,
            None => raw.len(),
        }
    } else {
        0
    };

    Some(TailChunk {
        raw,
        complete_lines_start,
        mtime,
    })
}

/// Read at most the last `max_bytes` of a regular file (symlink-safe), returning only
/// complete lines starting on clean UTF-8 & JSONL line boundaries.
fn read_file_tail_bounded(path: &Path, max_bytes: u64) -> Option<(Vec<u8>, Option<SystemTime>)> {
    let mut chunk = read_file_tail_chunk_bounded(path, max_bytes)?;
    if chunk.complete_lines_start > 0 {
        chunk.raw.drain(..chunk.complete_lines_start);
    }
    Some((chunk.raw, chunk.mtime))
}

fn lines_from_bytes(bytes: &[u8]) -> impl Iterator<Item = &str> {
    // Only valid UTF-8 lines; if invalid UTF-8 bytes exist we fall back gracefully via split on `\n`.
    bytes
        .split(|&b| b == b'\n')
        .filter_map(|slice| std::str::from_utf8(slice).ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn tail_lines_from_bytes(bytes: &[u8]) -> impl Iterator<Item = &str> {
    lines_from_bytes(bytes)
}

/// Unwrap Antigravity `transcript.jsonl` tool arg strings, which may be double-encoded
/// JSON string literals (e.g. `"\"Inspecting codebase\""`) or plain JSON strings.
fn unwrap_tool_arg_str(val: &Value) -> Option<String> {
    let raw = val.as_str()?.trim();
    if raw.is_empty() {
        return None;
    }
    let unwrapped = if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        serde_json::from_str::<String>(raw).unwrap_or_else(|_| raw.to_string())
    } else {
        raw.to_string()
    };
    let trimmed = unwrapped.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn extract_first_meaningful_line(text: &str) -> String {
    for line in text.lines() {
        let cleaned = normalize_single_line(line);
        if !cleaned.is_empty() {
            return cleaned;
        }
    }
    String::new()
}

fn normalize_single_line(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Truncate to at most `max_chars` Unicode scalar values (collapsing whitespace to a single line).
pub(crate) fn truncate_chars(raw: &str, max_chars: usize) -> String {
    let cleaned = normalize_single_line(raw);
    if max_chars == 0 {
        return String::new();
    }
    let char_count = cleaned.chars().count();
    if char_count <= max_chars {
        return cleaned;
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let mut out: String = cleaned.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

/// Parse a JSON string literal value (or clean prefix up to 256 bytes if truncated)
/// immediately following `"key":`.
fn parse_json_string_value_prefix(after_colon: &str) -> Option<String> {
    let rest = after_colon.trim_start();
    if !rest.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = rest[1..].chars();
    while let Some(ch) = chars.next() {
        if out.len() >= 256 {
            break;
        }
        match ch {
            '"' => break,
            '\\' => match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('/') => out.push('/'),
                Some(_) | None => break,
            },
            c => out.push(c),
        }
    }
    let trimmed = out.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Extract the first string literal value (or clean prefix up to 256 bytes if truncated)
/// for `"key":"..."` from a bounded JSON head chunk.
fn extract_json_string_field_prefix(raw: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\":");
    let mut offset = 0;
    while let Some(rel) = raw[offset..].find(&needle) {
        let after = offset + rel + needle.len();
        if let Some(val) = parse_json_string_value_prefix(&raw[after..]) {
            return Some(val);
        }
        offset = after;
    }
    None
}

/// Extract the last string literal value for `"key":"..."` from a bounded JSON tail chunk
/// (scanning backwards so real top-level trailing metadata like Claude `"slug"` is preferred).
fn extract_last_json_string_field(raw: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\":");
    let mut search_end = raw.len();
    while let Some(idx) = raw[..search_end].rfind(&needle) {
        let after = idx + needle.len();
        if let Some(val) = parse_json_string_value_prefix(&raw[after..]) {
            return Some(val);
        }
        search_end = idx;
    }
    None
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// Convert an arbitrary token into a safe, bounded (`<= 48` ASCII chars), collision-resistant
/// identifier segment. Clean ASCII tokens (`<= 48` bytes, not `.` / `..`) pass through verbatim;
/// any lossy sanitization (non-ASCII/CJK, special characters, or truncation) appends a
/// deterministic 16-hex-char FNV-1a 64-bit hash of the full raw input.
fn sanitize_id_token(raw: &str) -> String {
    let is_clean_ascii = !raw.is_empty()
        && raw.len() <= 48
        && raw != "."
        && raw != ".."
        && raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'));
    if is_clean_ascii {
        return raw.to_string();
    }

    let mut prefix = String::with_capacity(30);
    let mut prev_sep = false;
    for ch in raw.chars() {
        if prefix.len() >= 30 {
            break;
        }
        if ch.is_ascii_alphanumeric() || ch == '-' {
            prefix.push(ch);
            prev_sep = false;
        } else if !prev_sep && !prefix.is_empty() {
            prefix.push('_');
            prev_sep = true;
        }
    }
    let clean_prefix = prefix.trim_matches(['_', '-']);
    let hash = fnv1a_64(raw.as_bytes());
    if clean_prefix.is_empty() {
        format!("h-{hash:016x}")
    } else {
        format!("{clean_prefix}-{hash:016x}")
    }
}

// =============================================================================
// Unit Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration as ChronoDuration;
    use std::io::Write;
    use uuid::Uuid;

    fn temp_test_dir(prefix: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("graft-office-{prefix}-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_session(id: &str, tool: ToolKind, log_path: &Path, ext_id: Option<&str>) -> Session {
        let ts = format_utc_rfc3339(Utc::now());
        Session {
            id: id.to_string(),
            workspace_id: None,
            topic_id: None,
            tool,
            external_session_id: ext_id.map(String::from),
            log_path: log_path.to_string_lossy().to_string(),
            cwd: None,
            input_tokens: 1000,
            output_tokens: 100,
            cached_tokens: 0,
            total_tokens: 1100,
            byte_offset: 0,
            line_cursor: 0,
            epoch: 0,
            is_active: true,
            last_event_at: ts.clone(),
            created_at: ts.clone(),
            updated_at: ts,
        }
    }

    fn write_with_mtime(path: &Path, content: &str, mtime: DateTime<Utc>) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let mut f = File::create(path).unwrap();
        f.write_all(content.as_bytes()).unwrap();
        f.flush().unwrap();
        let st = SystemTime::from(mtime);
        f.set_modified(st).unwrap();
    }

    #[test]
    fn antigravity_discovers_swarm_members_plan_worker_focus_and_blocks_traversal() {
        let root = temp_test_dir("ag-swarm");
        let brain = root.join("brain");
        let parent_conv = "coord-conv-1";
        let worker_a = "worker-conv-a";
        let worker_b = "worker-conv-b";
        let now = Utc::now();

        let parent_transcript = brain
            .join(parent_conv)
            .join(".system_generated")
            .join("logs")
            .join("transcript.jsonl");
        write_with_mtime(&parent_transcript, "{\"step_index\":0}\n", now);

        // Decoy secret transcript outside `brain` that MUST NEVER be read via `../secret-outside`.
        let decoy = root
            .join("secret-outside")
            .join(".system_generated")
            .join("logs")
            .join("transcript.jsonl");
        write_with_mtime(
            &decoy,
            "{\"tool_calls\":[{\"name\":\"update_focus\",\"args\":{\"focus\":\"\\\"SECRET_TRAVERSAL_LEAK\\\"\"}}]}\n",
            now,
        );

        let swarm_dir = brain
            .join(parent_conv)
            .join(".system_generated")
            .join("swarm");
        let members_json = serde_json::json!({
            "title": "Test Swarm",
            "members": {
                "coordinator": {
                    "conversation_id": parent_conv,
                    "role": "coordinator",
                    "phase": "RUNNING",
                    "wake_mode": "anything",
                    "killed": false
                },
                "office-backend-dev": {
                    "conversation_id": worker_a,
                    "role": "worker",
                    "phase": "WORKING",
                    "killed": false
                },
                "pill-office-dev": {
                    "conversation_id": worker_b,
                    "role": "worker",
                    "phase": "WAITING",
                    "killed": false
                },
                "monitor": {
                    "conversation_id": "monitor-conv",
                    "role": "worker",
                    "phase": "WAITING",
                    "killed": false
                },
                "old-killed-worker": {
                    "conversation_id": "killed-conv",
                    "role": "worker",
                    "phase": "KILLED",
                    "killed": true
                },
                "malicious-traversal": {
                    "conversation_id": "../secret-outside",
                    "role": "worker",
                    "phase": "RUNNING",
                    "wake_mode": "working",
                    "killed": false
                }
            }
        });
        write_with_mtime(&swarm_dir.join("members.json"), &members_json.to_string(), now);

        let plan_json = serde_json::json!({
            "tasks": {
                "office-backend-dev": "Build read-only subagent telemetry",
                "pill-office-dev": "Build cartoon floating office capsule"
            }
        });
        write_with_mtime(&swarm_dir.join("plan.json"), &plan_json.to_string(), now);

        // Worker A transcript has two `update_focus` calls -> MUST pick the latest one!
        let worker_a_transcript = brain
            .join(worker_a)
            .join(".system_generated")
            .join("logs")
            .join("transcript.jsonl");
        let worker_a_log = concat!(
            "{\"step_index\":1,\"tool_calls\":[{\"name\":\"update_focus\",\"args\":{\"focus\":\"\\\"Early step\\\"\"}}]}\n",
            "{\"step_index\":2,\"tool_calls\":[{\"name\":\"update_focus\",\"args\":{\"focus\":\"\\\"Testing Antigravity focus extraction\\\"\"}}]}\n"
        );
        write_with_mtime(
            &worker_a_transcript,
            worker_a_log,
            now - ChronoDuration::seconds(10),
        );

        // Worker B transcript has plain (non-double-quoted) JSON string arg.
        let worker_b_transcript = brain
            .join(worker_b)
            .join(".system_generated")
            .join("logs")
            .join("transcript.jsonl");
        write_with_mtime(
            &worker_b_transcript,
            "{\"step_index\":1,\"tool_calls\":[{\"name\":\"update_focus\",\"args\":{\"focus\":\"Waiting for types\"}}]}\n",
            now - ChronoDuration::seconds(30),
        );

        let session = make_session("sess-ag", ToolKind::Antigravity, &parent_transcript, Some(parent_conv));
        let subs = discover_subagents_for_session_at(&session, now);

        // Must exclude `coordinator`, `old-killed-worker`, and waiting `monitor`.
        let names: Vec<&str> = subs.iter().map(|s| s.name.as_str()).collect();
        assert!(names.contains(&"office-backend-dev"));
        assert!(names.contains(&"pill-office-dev"));
        assert!(names.contains(&"malicious-traversal"));
        assert!(!names.contains(&"coordinator"));
        assert!(!names.contains(&"old-killed-worker"));
        assert!(!names.contains(&"monitor"));

        let backend = subs.iter().find(|s| s.name == "office-backend-dev").unwrap();
        assert_eq!(backend.status, SubagentStatus::Working);
        assert_eq!(backend.role, "Build read-only subagent telemetry");
        assert_eq!(
            backend.current_focus.as_deref(),
            Some("Testing Antigravity focus extraction")
        );

        let pill = subs.iter().find(|s| s.name == "pill-office-dev").unwrap();
        assert_eq!(pill.status, SubagentStatus::Waiting);
        assert_eq!(pill.role, "Build cartoon floating office capsule");
        assert_eq!(pill.current_focus.as_deref(), Some("Waiting for types"));

        let malicious = subs.iter().find(|s| s.name == "malicious-traversal").unwrap();
        assert_eq!(
            malicious.current_focus, None,
            "path traversal conversation_id must NEVER read outside brain_dir"
        );
        assert!(!malicious.id.contains(".."));
        assert!(!malicious.id.contains('/'));

        // Now verify `monitor` IS included when actively WORKING!
        let working_monitor = serde_json::json!({
            "members": {
                "monitor": {
                    "conversation_id": "monitor-conv",
                    "role": "worker",
                    "phase": "WORKING",
                    "killed": false
                }
            }
        });
        write_with_mtime(&swarm_dir.join("members.json"), &working_monitor.to_string(), now);
        let subs_mon = discover_subagents_for_session_at(&session, now);
        assert_eq!(subs_mon.len(), 1);
        assert_eq!(subs_mon[0].name, "monitor");
        assert_eq!(subs_mon[0].status, SubagentStatus::Working);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn antigravity_invoke_subagent_tail_discovers_recent_and_dedups_against_swarm() {
        let root = temp_test_dir("ag-invoke");
        let brain = root.join("brain");
        let parent_conv = "coord-inv";
        let now = Utc::now();
        let ts_recent = format_utc_rfc3339(now - ChronoDuration::seconds(90));
        let ts_completed = format_utc_rfc3339(now - ChronoDuration::minutes(25));
        let ts_past_30m = format_utc_rfc3339(now - ChronoDuration::minutes(35));
        let ts_old = format_utc_rfc3339(now - ChronoDuration::minutes(90));

        let parent_transcript = brain
            .join(parent_conv)
            .join(".system_generated")
            .join("logs")
            .join("transcript.jsonl");
        let log_content = format!(
            "{}\n{}\n{}\n{}\n{}\n",
            serde_json::json!({
                "created_at": ts_recent,
                "tool_calls": [{
                    "name": "invoke_subagent",
                    "args": {
                        "Role": "\"office-backend-dev\"",
                        "TypeName": "\"rust-dev\"",
                        "Prompt": "\"Should be deduplicated against swarm member\""
                    }
                }]
            }),
            serde_json::json!({
                "created_at": ts_recent,
                "tool_calls": [{
                    "name": "invoke_subagent",
                    "args": {
                        "Role": "\"Research Bot\"",
                        "TypeName": "\"explorer\"",
                        "Prompt": "\"Inspect parser edge cases in crates\""
                    }
                }]
            }),
            serde_json::json!({
                "created_at": ts_completed,
                "tool_calls": [{
                    "name": "invoke_subagent",
                    "args": {
                        "Role": "\"Design Reviewer\"",
                        "TypeName": "\"reviewer\"",
                        "Prompt": "\"Review CSS layout\""
                    }
                }]
            }),
            serde_json::json!({
                "created_at": ts_past_30m,
                "tool_calls": [{
                    "name": "invoke_subagent",
                    "args": {
                        "Role": "\"Expired Bot\"",
                        "TypeName": "\"stale\"",
                        "Prompt": "\"Past 30m completed window\""
                    }
                }]
            }),
            serde_json::json!({
                "created_at": ts_old,
                "tool_calls": [{
                    "name": "invoke_subagent",
                    "args": {
                        "Role": "\"Ancient Bot\"",
                        "TypeName": "\"stale\"",
                        "Prompt": "\"Too old to include\""
                    }
                }]
            }),
        );
        write_with_mtime(&parent_transcript, &log_content, now);

        let swarm_dir = brain
            .join(parent_conv)
            .join(".system_generated")
            .join("swarm");
        write_with_mtime(
            &swarm_dir.join("members.json"),
            &serde_json::json!({
                "members": {
                    "office-backend-dev": {
                        "conversation_id": "w1",
                        "role": "worker",
                        "phase": "RUNNING",
                        "wake_mode": "working",
                        "killed": false
                    }
                }
            })
            .to_string(),
            now,
        );

        let session = make_session("sess-inv", ToolKind::Antigravity, &parent_transcript, Some(parent_conv));
        let subs = discover_subagents_for_session_at(&session, now);

        assert_eq!(subs.len(), 3);
        // Deduplicated: `office-backend-dev` comes from swarm (`ag-swarm:...`), NOT duplicated!
        let backend_matches: Vec<_> = subs
            .iter()
            .filter(|s| s.name == "office-backend-dev")
            .collect();
        assert_eq!(backend_matches.len(), 1);
        assert!(backend_matches[0].id.starts_with("ag-swarm:"));

        let research = subs.iter().find(|s| s.name == "Research Bot").unwrap();
        assert_eq!(research.status, SubagentStatus::Working);
        assert_eq!(research.role, "explorer");
        assert_eq!(
            research.current_focus.as_deref(),
            Some("Inspect parser edge cases in crates")
        );

        let reviewer = subs.iter().find(|s| s.name == "Design Reviewer").unwrap();
        assert_eq!(reviewer.status, SubagentStatus::Completed);

        assert!(!subs.iter().any(|s| s.name == "Expired Bot"));
        assert!(!subs.iter().any(|s| s.name == "Ancient Bot"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn claude_code_subagent_discovery_and_5m_60m_liveness_cutoffs() {
        let root = temp_test_dir("claude-subs");
        let project = root.join("-Users-test-proj");
        let parent_id = "c7f18856-6532-4924-a736-c6774ee00fab";
        let parent_log = project.join(format!("{parent_id}.jsonl"));
        let now = Utc::now();
        write_with_mtime(&parent_log, "{\"type\":\"user\"}\n", now);

        let sub_dir = project.join(parent_id).join("subagents");

        // 1. Working subagent (2 min ago)
        let working_file = sub_dir.join("agent-a1111111.jsonl");
        let working_content = concat!(
            "{\"agentId\":\"a1111111\",\"slug\":\"cosmic-fox\",\"type\":\"user\",\"message\":{\"role\":\"user\",\"content\":\"Audit all API routes in src-tauri\"}}\n",
            "{\"agentId\":\"a1111111\",\"type\":\"assistant\",\"message\":{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"name\":\"Read\",\"input\":{}},{\"type\":\"tool_use\",\"name\":\"Grep\",\"input\":{}}]}}\n"
        );
        write_with_mtime(&working_file, working_content, now - ChronoDuration::minutes(2));

        // 2. Waiting subagent (25 min ago)
        let waiting_file = sub_dir.join("agent-b2222222.jsonl");
        let waiting_content = concat!(
            "{\"agentId\":\"b2222222\",\"type\":\"user\",\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"<system-reminder>ignore me</system-reminder>\"},{\"type\":\"text\",\"text\":\"Check CSS overflow rules\"}]}}\n",
            "{\"agentId\":\"b2222222\",\"type\":\"assistant\",\"message\":{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"name\":\"Bash\",\"input\":{}}]}}\n"
        );
        write_with_mtime(&waiting_file, waiting_content, now - ChronoDuration::minutes(25));

        // 3. Stale subagent (65 min ago -> MUST be skipped!)
        let stale_file = sub_dir.join("agent-c3333333.jsonl");
        write_with_mtime(
            &stale_file,
            "{\"agentId\":\"c3333333\",\"slug\":\"stale-owl\",\"type\":\"user\",\"message\":{\"role\":\"user\",\"content\":\"Old task\"}}\n",
            now - ChronoDuration::minutes(65),
        );

        let session = make_session("sess-cld", ToolKind::Claude, &parent_log, Some(parent_id));
        let subs = discover_subagents_for_session_at(&session, now);

        assert_eq!(subs.len(), 2);
        // Sorted Working before Waiting
        assert_eq!(subs[0].status, SubagentStatus::Working);
        assert_eq!(subs[0].name, "cosmic-fox");
        assert_eq!(subs[0].role, "Audit all API routes in src-tauri");
        assert_eq!(subs[0].current_focus.as_deref(), Some("Grep"));

        assert_eq!(subs[1].status, SubagentStatus::Waiting);
        assert_eq!(subs[1].name, "b2222222");
        assert_eq!(subs[1].role, "Check CSS overflow rules");
        assert_eq!(subs[1].current_focus.as_deref(), Some("Bash"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn codex_discovers_sibling_thread_spawn_and_forked_subagents_and_spawn_agent_fallback() {
        let root = temp_test_dir("codex-subs");
        let date_dir = root.join("2026").join("12").join("30");
        let parent_id = "01a2c29c-parent-thread";
        let parent_log = date_dir.join("rollout-2026-12-30T10-00-00-parent.jsonl");
        let now = Utc::now();

        write_with_mtime(
            &parent_log,
            &format!(
                "{}\n",
                serde_json::json!({
                    "timestamp": format_utc_rfc3339(now),
                    "type": "session_meta",
                    "payload": { "id": parent_id, "source": "vscode" }
                })
            ),
            now,
        );

        // 1. Sibling via `source.subagent.thread_spawn.parent_thread_id` (2 min ago -> Working)
        let sub1 = date_dir.join("rollout-2026-12-30T10-01-00-sub1.jsonl");
        let sub1_content = format!(
            "{}\n{}\n",
            serde_json::json!({
                "timestamp": format_utc_rfc3339(now - ChronoDuration::minutes(2)),
                "type": "session_meta",
                "payload": {
                    "id": "child-thread-1",
                    "agent_nickname": "rust-verifier",
                    "agent_role": "Run cargo clippy and audit",
                    "source": {
                        "subagent": {
                            "thread_spawn": {
                                "parent_thread_id": parent_id,
                                "depth": 1
                            }
                        }
                    }
                }
            }),
            serde_json::json!({
                "timestamp": format_utc_rfc3339(now - ChronoDuration::minutes(1)),
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "name": "exec_command",
                    "arguments": "{\"cmd\":\"cargo test\"}"
                }
            })
        );
        write_with_mtime(&sub1, &sub1_content, now - ChronoDuration::minutes(2));

        // 2. Sibling via `forked_from_id` (20 min ago -> Waiting)
        let sub2 = date_dir.join("rollout-2026-12-30T09-45-00-sub2.jsonl");
        let sub2_content = format!(
            "{}\n{}\n",
            serde_json::json!({
                "timestamp": format_utc_rfc3339(now - ChronoDuration::minutes(20)),
                "type": "session_meta",
                "payload": {
                    "id": "child-thread-2",
                    "forked_from_id": parent_id,
                    "agent_nickname": "ui-explorer",
                    "agent_role": "Inspect scroll containers"
                }
            }),
            serde_json::json!({
                "timestamp": format_utc_rfc3339(now - ChronoDuration::minutes(20)),
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Checking overflow-y on main container"}]
                }
            })
        );
        write_with_mtime(&sub2, &sub2_content, now - ChronoDuration::minutes(20));

        // 3. Unrelated sibling rollout MUST NOT match!
        let unrelated = date_dir.join("rollout-2026-12-30T10-02-00-other.jsonl");
        write_with_mtime(
            &unrelated,
            &format!(
                "{}\n",
                serde_json::json!({
                    "type": "session_meta",
                    "payload": {
                        "id": "other-child",
                        "forked_from_id": "different-parent",
                        "agent_nickname": "stranger"
                    }
                })
            ),
            now,
        );

        let session = make_session("sess-cdx", ToolKind::Codex, &parent_log, Some(parent_id));
        let subs = discover_subagents_for_session_at(&session, now);

        assert_eq!(subs.len(), 2);
        assert_eq!(subs[0].status, SubagentStatus::Working);
        assert_eq!(subs[0].name, "rust-verifier");
        assert_eq!(subs[0].role, "Run cargo clippy and audit");
        assert_eq!(subs[0].current_focus.as_deref(), Some("exec_command"));

        assert_eq!(subs[1].status, SubagentStatus::Waiting);
        assert_eq!(subs[1].name, "ui-explorer");
        assert_eq!(subs[1].role, "Inspect scroll containers");
        assert_eq!(
            subs[1].current_focus.as_deref(),
            Some("Checking overflow-y on main container")
        );

        // Now test `spawn_agent` fallback when no sibling rollout exists!
        let fallback_dir = root.join("2026").join("12").join("31");
        let fallback_log = fallback_dir.join("rollout-2026-12-31T10-00-00-parent2.jsonl");
        let fallback_content = format!(
            "{}\n{}\n",
            serde_json::json!({
                "timestamp": format_utc_rfc3339(now),
                "type": "session_meta",
                "payload": { "id": "parent-2" }
            }),
            serde_json::json!({
                "timestamp": format_utc_rfc3339(now - ChronoDuration::seconds(45)),
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "call_id": "call_spawn_1",
                    "name": "spawn_agent",
                    "arguments": "{\"agent_nickname\":\"patch-helper\",\"agent_type\":\"worker\",\"message\":\"Verify window resize clamping\"}"
                }
            })
        );
        write_with_mtime(&fallback_log, &fallback_content, now);
        let session2 = make_session("sess-cdx-2", ToolKind::Codex, &fallback_log, Some("parent-2"));
        let subs2 = discover_subagents_for_session_at(&session2, now);
        assert_eq!(subs2.len(), 1);
        assert_eq!(subs2[0].status, SubagentStatus::Working);
        assert_eq!(subs2[0].name, "patch-helper");
        assert_eq!(subs2[0].role, "worker");
        assert_eq!(
            subs2[0].current_focus.as_deref(),
            Some("Verify window resize clamping")
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn classify_session_liveness_handles_boundaries_future_skew_and_subagent_promotion() {
        let now = Utc::now();
        let make_sub = |status: SubagentStatus| SubagentActivityView {
            id: "s1".to_string(),
            parent_session_id: "p1".to_string(),
            parent_tool: ToolKind::Antigravity,
            name: "bot".to_string(),
            role: "helper".to_string(),
            status,
            current_focus: None,
            updated_at: format_utc_rfc3339(now),
        };

        // Slight future timestamp clamps cleanly as Running.
        let future_ts = format_utc_rfc3339(now + ChronoDuration::seconds(30));
        assert_eq!(
            classify_session_liveness(&future_ts, &[], now),
            SessionLiveness::Running
        );

        // Exact 5 min boundary = Running; 3m = Running; 301s = Recent.
        let at_3m = format_utc_rfc3339(now - ChronoDuration::minutes(3));
        let at_5m = format_utc_rfc3339(now - ChronoDuration::seconds(300));
        let past_5m = format_utc_rfc3339(now - ChronoDuration::seconds(301));
        assert_eq!(classify_session_liveness(&at_3m, &[], now), SessionLiveness::Running);
        assert_eq!(classify_session_liveness(&at_5m, &[], now), SessionLiveness::Running);
        assert_eq!(classify_session_liveness(&past_5m, &[], now), SessionLiveness::Recent);

        // 6-hour active work window: 90m, 3h, and exact 6h (21600s) = Recent; 21601s & 7h = Idle.
        let at_90m = format_utc_rfc3339(now - ChronoDuration::minutes(90));
        let at_3h = format_utc_rfc3339(now - ChronoDuration::hours(3));
        let at_6h = format_utc_rfc3339(now - ChronoDuration::seconds(21_600));
        let past_6h = format_utc_rfc3339(now - ChronoDuration::seconds(21_601));
        let at_7h = format_utc_rfc3339(now - ChronoDuration::hours(7));
        assert_eq!(classify_session_liveness(&at_90m, &[], now), SessionLiveness::Recent);
        assert_eq!(classify_session_liveness(&at_3h, &[], now), SessionLiveness::Recent);
        assert_eq!(classify_session_liveness(&at_6h, &[], now), SessionLiveness::Recent);
        assert_eq!(classify_session_liveness(&past_6h, &[], now), SessionLiveness::Idle);
        assert_eq!(classify_session_liveness(&at_7h, &[], now), SessionLiveness::Idle);

        // Old (>6h) timestamp elevated by Working -> Running, Waiting -> Recent; Completed NEVER promotes!
        let old_ts = format_utc_rfc3339(now - ChronoDuration::hours(7));
        assert_eq!(
            classify_session_liveness(&old_ts, &[make_sub(SubagentStatus::Working)], now),
            SessionLiveness::Running
        );
        assert_eq!(
            classify_session_liveness(&old_ts, &[make_sub(SubagentStatus::Waiting)], now),
            SessionLiveness::Recent
        );
        assert_eq!(
            classify_session_liveness(&old_ts, &[make_sub(SubagentStatus::Completed)], now),
            SessionLiveness::Idle
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlink_files_are_strictly_rejected() {
        use std::os::unix::fs::symlink;

        let root = temp_test_dir("symlink-guard");
        let outside = root.join("outside.jsonl");
        let now = Utc::now();
        write_with_mtime(&outside, "{\"agentId\":\"leak\",\"slug\":\"leak\"}\n", now);

        let project = root.join("proj");
        let parent_log = project.join("sess-1.jsonl");
        write_with_mtime(&parent_log, "{}\n", now);
        let sub_dir = project.join("sess-1").join("subagents");
        fs::create_dir_all(&sub_dir).unwrap();
        symlink(&outside, sub_dir.join("agent-symlink.jsonl")).unwrap();

        let session = make_session("s-sym", ToolKind::Claude, &parent_log, Some("sess-1"));
        let subs = discover_subagents_for_session_at(&session, now);
        assert!(subs.is_empty(), "symlinked subagent file must be ignored");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn handles_large_claude_head_and_large_codex_session_meta_within_strict_byte_caps() {
        let root = temp_test_dir("large-headers");
        let now = Utc::now();

        // 1. Claude Code subagent with > 10 KiB line 0: head read stays <= 8 KiB, while
        //    opening prompt is recovered from head and `slug`/`agentId` are rescued from tail!
        let claude_proj = root.join("claude-proj");
        let parent_id = "claude-big-parent";
        let parent_log = claude_proj.join(format!("{parent_id}.jsonl"));
        write_with_mtime(&parent_log, "{}\n", now);
        let filler = "x".repeat(12_000);
        let big_claude_file = claude_proj
            .join(parent_id)
            .join("subagents")
            .join("agent-big1234.jsonl");
        let big_claude_content = format!(
            "{{\"agentId\":\"big1234\",\"type\":\"user\",\"message\":{{\"role\":\"user\",\"content\":\"Investigate long prompt handling\\n{filler}\"}},\"slug\":\"bright-orbit-fox\"}}\n\
             {{\"agentId\":\"big1234\",\"type\":\"assistant\",\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"tool_use\",\"name\":\"Edit\",\"input\":{{}}}}]}},\"slug\":\"bright-orbit-fox\"}}\n"
        );
        write_with_mtime(&big_claude_file, &big_claude_content, now - ChronoDuration::seconds(30));

        let claude_sess = make_session("s-big-cld", ToolKind::Claude, &parent_log, Some(parent_id));
        let claude_subs = discover_subagents_for_session_at(&claude_sess, now);
        assert_eq!(claude_subs.len(), 1);
        assert_eq!(claude_subs[0].name, "bright-orbit-fox");
        assert_eq!(claude_subs[0].role, "Investigate long prompt handling");
        assert_eq!(claude_subs[0].current_focus.as_deref(), Some("Edit"));

        // 2. Codex subagent with ~20 KiB line 0 `session_meta` (matching real Codex desktop logs).
        let codex_dir = root.join("codex-day");
        let codex_parent = codex_dir.join("rollout-2026-12-30T10-00-00-p.jsonl");
        write_with_mtime(
            &codex_parent,
            "{\"type\":\"session_meta\",\"payload\":{\"id\":\"p-big\"}}\n",
            now,
        );
        let big_instructions = "instr ".repeat(3_200); // ~19.2 KiB
        let codex_child = codex_dir.join("rollout-2026-12-30T10-01-00-c.jsonl");
        let codex_child_content = format!(
            "{}\n{}\n",
            serde_json::json!({
                "type": "session_meta",
                "payload": {
                    "id": "c-big",
                    "instructions": big_instructions,
                    "agent_nickname": "big-meta-bot",
                    "agent_role": "Deep audit",
                    "source": {
                        "subagent": {
                            "thread_spawn": {
                                "parent_thread_id": "p-big"
                            }
                        }
                    }
                }
            }),
            serde_json::json!({
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "name": "shell_command",
                    "arguments": "{}"
                }
            })
        );
        assert!(codex_child_content.len() > 18_000);
        write_with_mtime(&codex_child, &codex_child_content, now - ChronoDuration::seconds(20));

        let codex_sess = make_session("s-big-cdx", ToolKind::Codex, &codex_parent, Some("p-big"));
        let codex_subs = discover_subagents_for_session_at(&codex_sess, now);
        assert_eq!(codex_subs.len(), 1);
        assert_eq!(codex_subs[0].name, "big-meta-bot");
        assert_eq!(codex_subs[0].role, "Deep audit");
        assert_eq!(codex_subs[0].current_focus.as_deref(), Some("shell_command"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn subagent_discovery_cache_hits_and_invalidates_when_members_mtime_changes() {
        let root = temp_test_dir("cache-ttl");
        let brain = root.join("brain");
        let now = Utc::now();
        let parent_transcript = brain
            .join("coord-cache")
            .join(".system_generated")
            .join("logs")
            .join("transcript.jsonl");
        write_with_mtime(&parent_transcript, "{}\n", now);

        let members_path = brain
            .join("coord-cache")
            .join(".system_generated")
            .join("swarm")
            .join("members.json");
        write_with_mtime(
            &members_path,
            &serde_json::json!({
                "members": {
                    "worker-1": { "conversation_id": "w1", "role": "worker", "phase": "WORKING", "killed": false }
                }
            })
            .to_string(),
            now - ChronoDuration::seconds(5),
        );

        let sess = make_session(
            "sess-cache",
            ToolKind::Antigravity,
            &parent_transcript,
            Some("coord-cache"),
        );
        let mut cache = SubagentDiscoveryCache::new();
        let first = cache.discover_or_get(&sess, now);
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].name, "worker-1");

        // Second call with identical mtime returns cached result cleanly.
        let second = cache.discover_or_get(&sess, now);
        assert_eq!(second, first);

        // Updating `members.json` with a newer mtime invalidates cache immediately even within 1.5s!
        write_with_mtime(
            &members_path,
            &serde_json::json!({
                "members": {
                    "worker-1": { "conversation_id": "w1", "role": "worker", "phase": "WORKING", "killed": false },
                    "worker-2": { "conversation_id": "w2", "role": "worker", "phase": "WAITING", "killed": false }
                }
            })
            .to_string(),
            now,
        );
        let third = cache.discover_or_get(&sess, now);
        assert_eq!(third.len(), 2);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn subagent_ids_stay_unique_across_same_name_multi_turn_cjk_and_office_rooms() {
        use graft_watcher::SessionHealthStatus;

        // Direct collision-resistance checks on `sanitize_id_token`.
        assert_ne!(sanitize_id_token("前端审查"), sanitize_id_token("后端审查"));
        assert_ne!(
            sanitize_id_token(&format!("{}A", "prefix_".repeat(10))),
            sanitize_id_token(&format!("{}B", "prefix_".repeat(10)))
        );
        assert!(!sanitize_id_token("../secret-outside").contains(".."));
        assert!(!sanitize_id_token("../secret-outside").contains('/'));
        assert!(sanitize_id_token("前端审查").len() <= 48);

        let root = temp_test_dir("id-uniqueness");
        let brain = root.join("brain");
        let parent_conv = "coord-ids";
        let now = Utc::now();
        let ts1 = format_utc_rfc3339(now - ChronoDuration::seconds(60));
        let ts2 = format_utc_rfc3339(now - ChronoDuration::seconds(30));

        // Swarm members with missing/invalid conversation_id and distinct CJK names.
        let swarm_dir = brain
            .join(parent_conv)
            .join(".system_generated")
            .join("swarm");
        write_with_mtime(
            &swarm_dir.join("members.json"),
            &serde_json::json!({
                "members": {
                    "前端审查": { "conversation_id": "../bad-1", "role": "worker", "phase": "WORKING", "killed": false },
                    "后端审查": { "conversation_id": "../bad-2", "role": "worker", "phase": "WORKING", "killed": false }
                }
            })
            .to_string(),
            now,
        );

        // Parent transcript with two multi-turn `invoke_subagent` calls at `tool_calls[0]`
        // sharing the SAME `Role` ("Reviewer") with distinct `TypeName`, plus two calls with
        // omitted `Role` & distinct prompts, plus two distinct CJK `invoke_subagent` roles!
        let parent_transcript = brain
            .join(parent_conv)
            .join(".system_generated")
            .join("logs")
            .join("transcript.jsonl");
        let parent_log = format!(
            "{}\n{}\n{}\n{}\n{}\n{}\n",
            serde_json::json!({
                "created_at": ts1,
                "tool_calls": [{
                    "name": "invoke_subagent",
                    "args": { "Role": "\"Reviewer\"", "TypeName": "\"security\"", "Prompt": "\"Audit symlinks\"" }
                }]
            }),
            serde_json::json!({
                "created_at": ts2,
                "tool_calls": [{
                    "name": "invoke_subagent",
                    "args": { "Role": "\"Reviewer\"", "TypeName": "\"performance\"", "Prompt": "\"Check read bounds\"" }
                }]
            }),
            serde_json::json!({
                "created_at": ts1,
                "tool_calls": [{
                    "name": "invoke_subagent",
                    "args": { "Prompt": "\"Task Alpha\"" }
                }]
            }),
            serde_json::json!({
                "created_at": ts2,
                "tool_calls": [{
                    "name": "invoke_subagent",
                    "args": { "Prompt": "\"Task Beta\"" }
                }]
            }),
            serde_json::json!({
                "created_at": ts1,
                "tool_calls": [{
                    "name": "invoke_subagent",
                    "args": { "Role": "\"设计核对\"", "Prompt": "\"核对亮暗色对比度\"" }
                }]
            }),
            serde_json::json!({
                "created_at": ts2,
                "tool_calls": [{
                    "name": "invoke_subagent",
                    "args": { "Role": "\"接口核对\"", "Prompt": "\"核对序列化字段\"" }
                }]
            }),
        );
        write_with_mtime(&parent_transcript, &parent_log, now);

        let mut sess = make_session("sess-uniq", ToolKind::Antigravity, &parent_transcript, Some(parent_conv));
        sess.workspace_id = Some("ws-1".to_string());
        sess.topic_id = Some("topic-1".to_string());

        let subs = discover_subagents_for_session_at(&sess, now);
        assert_eq!(subs.len(), 8, "all 8 distinct subagents must survive discovery");
        let unique_ids: HashSet<&str> = subs.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(
            unique_ids.len(),
            subs.len(),
            "every discovered subagent MUST have a unique deterministic id: {subs:?}"
        );

        let view = ActiveSessionView {
            session: sess,
            workspace_name: Some("Graft".to_string()),
            topic_title: Some("Office".to_string()),
            topic_archived: false,
            shared_topic_session_count: 1,
            context_limit: 200_000,
            usage_ratio: 0.1,
            status: SessionHealthStatus::Active,
            model: None,
            uncached_input_tokens: 1_000,
            liveness: SessionLiveness::Running,
            live_shared_topic_session_count: 1,
            subagents: subs.clone(),
        };
        let rooms = build_office_rooms(&[view], Some("ws-1"), Some("topic-1"), &HashMap::new());
        assert_eq!(rooms.len(), 1);
        assert_eq!(
            rooms[0].subagents.len(),
            subs.len(),
            "build_office_rooms must never silently drop distinct subagents due to ID collisions"
        );
        assert_eq!(rooms[0].active_subagent_count, 8);
        assert_eq!(rooms[0].total_ai_count, 9);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn claude_oversized_head_and_oversized_final_line_recovers_slug_within_bounded_caps() {
        let root = temp_test_dir("claude-oversized-both");
        let now = Utc::now();
        let proj = root.join("proj");
        let parent_id = "parent-huge";
        let parent_log = proj.join(format!("{parent_id}.jsonl"));
        write_with_mtime(&parent_log, "{}\n", now);

        // Line 0 > 8 KiB (`slug` appears AFTER byte 8192 so head read cannot see it).
        let big_prompt_pad = "p".repeat(12_000);
        // Final line > 32 KiB (contains decoy `"slug": null` in prose, real `"slug"` in last 250 B).
        let big_report_pad = "r".repeat(40_000);
        let sub_file = proj
            .join(parent_id)
            .join("subagents")
            .join("agent-a311837984a24d093.jsonl");
        let content = format!(
            "{{\"agentId\":\"a311837984a24d093\",\"type\":\"user\",\"message\":{{\"role\":\"user\",\"content\":\"Audit oversized Claude transcripts\\n{big_prompt_pad}\"}},\"slug\":\"memoized-scribbling-bentley\"}}\n\
             {{\"agentId\":\"a311837984a24d093\",\"type\":\"assistant\",\"message\":{{\"role\":\"assistant\",\"content\":[{{\"type\":\"text\",\"text\":\"Report prefix \\\"slug\\\": null {big_report_pad} done\"}}]}},\"version\":\"2.1.291\",\"gitBranch\":\"HEAD\",\"slug\":\"memoized-scribbling-bentley\"}}\n"
        );
        assert!(content.lines().next().unwrap().len() > MAX_SUBAGENT_HEAD_BYTES as usize);
        assert!(content.lines().nth(1).unwrap().len() > MAX_SUBAGENT_TAIL_BYTES as usize);
        write_with_mtime(&sub_file, &content, now - ChronoDuration::seconds(20));

        let sess = make_session("s-huge-cld", ToolKind::Claude, &parent_log, Some(parent_id));
        let subs = discover_subagents_for_session_at(&sess, now);
        assert_eq!(subs.len(), 1);
        assert_eq!(subs[0].name, "memoized-scribbling-bentley");
        assert_eq!(subs[0].id, "claude:s-huge-cld:a311837984a24d093");
        assert_eq!(subs[0].role, "Audit oversized Claude transcripts");
        assert_eq!(subs[0].status, SubagentStatus::Working);

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn probe_freshness_marker_never_traverses_symlinked_swarm_dir() {
        use std::os::unix::fs::symlink;

        let root = temp_test_dir("symlink-swarm-dir");
        let now = Utc::now();
        let outside_swarm = root.join("outside-swarm");
        write_with_mtime(&outside_swarm.join("members.json"), "{\"members\":{}}\n", now);

        let brain = root.join("brain");
        let parent_log = brain
            .join("coord-sym")
            .join(".system_generated")
            .join("logs")
            .join("transcript.jsonl");
        write_with_mtime(&parent_log, "{}\n", now);

        let sysgen = brain.join("coord-sym").join(".system_generated");
        symlink(&outside_swarm, sysgen.join("swarm")).unwrap();

        let sess = make_session("s-sym-swarm", ToolKind::Antigravity, &parent_log, Some("coord-sym"));
        let marker = probe_freshness_marker(&sess);
        assert_eq!(
            marker.aux_mtime, None,
            "probe_freshness_marker must not traverse a symlinked swarm directory"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn invalid_and_empty_timestamps_always_sort_after_valid_rfc3339_timestamps() {
        use graft_watcher::SessionHealthStatus;

        let valid_older = "2026-12-30T10:00:00Z";
        let valid_newer = "2026-12-30T10:04:00Z";
        let valid_trimmed = "  2026-12-30T10:02:00Z  ";

        assert_eq!(
            compare_timestamp_desc("", valid_older),
            Ordering::Greater,
            "empty timestamp must sort AFTER valid timestamp"
        );
        assert_eq!(
            compare_timestamp_desc(valid_older, ""),
            Ordering::Less,
            "valid timestamp must sort BEFORE empty timestamp"
        );
        assert_eq!(
            compare_timestamp_desc("not-a-ts", valid_older),
            Ordering::Greater
        );
        assert_eq!(
            compare_timestamp_desc(valid_newer, valid_trimmed),
            Ordering::Less
        );
        assert_eq!(
            compare_timestamp_desc(valid_trimmed, valid_older),
            Ordering::Less
        );

        // Build two Running rooms:
        // - Room A has a valid session at 10:00Z PLUS a corrupt/empty-timestamp Idle session ("").
        // - Room B has a genuinely newer valid session at 10:04Z.
        // Room B MUST rank ahead of Room A!
        let make_view = |id: &str, tid: &str, ts: &str, liveness: SessionLiveness| {
            let mut s = make_session(id, ToolKind::Antigravity, Path::new("/tmp/x.jsonl"), Some(id));
            s.workspace_id = Some("ws-1".to_string());
            s.topic_id = Some(tid.to_string());
            s.last_event_at = ts.to_string();
            ActiveSessionView {
                session: s,
                workspace_name: Some("Ws".to_string()),
                topic_title: Some(tid.to_string()),
                topic_archived: false,
                shared_topic_session_count: 1,
                context_limit: 200_000,
                usage_ratio: 0.1,
                status: SessionHealthStatus::Active,
                model: None,
                uncached_input_tokens: 1_000,
                liveness,
                live_shared_topic_session_count: 1,
                subagents: Vec::new(),
            }
        };

        let mut views = vec![
            make_view("s-corrupt", "t-a", "", SessionLiveness::Running),
            make_view("s-a-valid", "t-a", valid_older, SessionLiveness::Running),
            make_view("s-b-newer", "t-b", valid_newer, SessionLiveness::Running),
        ];
        views.sort_by(compare_active_session_views);
        assert_eq!(views[0].session.id, "s-b-newer");
        assert_eq!(views[1].session.id, "s-a-valid");
        assert_eq!(views[2].session.id, "s-corrupt");

        let rooms = build_office_rooms(&views, None, None, &HashMap::new());
        assert_eq!(rooms.len(), 2);
        assert_eq!(
            rooms[0].topic_id.as_deref(),
            Some("t-b"),
            "genuinely newer room (10:04Z) must beat room containing corrupt empty timestamp"
        );
        assert_eq!(rooms[1].topic_id.as_deref(), Some("t-a"));

        // Verify `extract_topic_office_summary` ranks valid Proposal ahead of corrupt-timestamp
        // Proposal AND rejects hash-stale cached translations directly.
        let make_node = |id: &str, kind: NodeKind, title: &str, updated_at: &str| Node {
            id: id.to_string(),
            workspace_id: "ws-1".to_string(),
            topic_id: "t-a".to_string(),
            kind,
            title: title.to_string(),
            detail: String::new(),
            status: NodeStatus::Accepted,
            verdict_reason: None,
            verdict_by: None,
            is_global_redline: false,
            human_locked: false,
            source_tool: None,
            source_session_id: None,
            file_anchors: Vec::new(),
            confidence: None,
            created_at: updated_at.to_string(),
            updated_at: updated_at.to_string(),
        };
        let goal = make_node("g1", NodeKind::Goal, "Canonical Goal", valid_older);
        let prop_corrupt = make_node("p-bad", NodeKind::Proposal, "Corrupt Proposal", "");
        let prop_valid = make_node("p-ok", NodeKind::Proposal, "Valid Proposal", valid_older);
        let mut stale_tr = HashMap::new();
        stale_tr.insert(
            "g1".to_string(),
            NodeTranslation {
                node_id: "g1".to_string(),
                lang: "zh-CN".to_string(),
                source_hash: "stale-wrong-hash".to_string(),
                title: "过期翻译不应出现".to_string(),
                detail: String::new(),
                verdict_reason: None,
                updated_at: valid_newer.to_string(),
            },
        );
        let summary = extract_topic_office_summary(&[goal, prop_corrupt, prop_valid], &stale_tr);
        assert_eq!(
            summary.goal_summary.as_deref(),
            Some("Canonical Goal"),
            "hash-stale cached translation must be ignored by extract_topic_office_summary"
        );
        assert_eq!(
            summary.active_work_summary.as_deref(),
            Some("Valid Proposal"),
            "valid-timestamp proposal must beat corrupt-timestamp proposal"
        );
    }

    #[cfg(unix)]
    #[test]
    fn unix_fifo_and_symlink_open_rejected_atomically_without_blocking() {
        use std::os::unix::fs::symlink;
        use std::process::Command;

        let root = temp_test_dir("fifo-toctou-guard");
        let now = Utc::now();

        let fifo_path = root.join("named-pipe.jsonl");
        let status = Command::new("mkfifo")
            .arg(&fifo_path)
            .status()
            .expect("mkfifo should be available on Unix");
        assert!(status.success(), "mkfifo failed");

        let real_file = root.join("real.jsonl");
        write_with_mtime(&real_file, "{\"ok\":true}\n", now);
        let sym_path = root.join("sym.jsonl");
        symlink(&real_file, &sym_path).unwrap();

        // 1. Direct TOCTOU check: atomic `open_read_no_follow_nonblock` MUST fail on symlink
        //    (`O_NOFOLLOW`) and return immediately without blocking on a writerless FIFO (`O_NONBLOCK`).
        assert!(
            open_read_no_follow_nonblock(&sym_path).is_err(),
            "O_NOFOLLOW must reject symlink atomically even if lstat were raced"
        );
        let start = Instant::now();
        if let Ok(fifo_fd) = open_read_no_follow_nonblock(&fifo_path) {
            assert!(
                !fifo_fd.metadata().unwrap().file_type().is_file(),
                "FIFO must fail regular-file fstat check"
            );
        }
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "O_NONBLOCK open on writerless FIFO must never block"
        );

        // 2. `open_regular_file_no_symlink` rejects both FIFO and symlink immediately.
        assert!(open_regular_file_no_symlink(&fifo_path).is_none());
        assert!(open_regular_file_no_symlink(&sym_path).is_none());

        // 3. End-to-end Claude subagent discovery ignores a FIFO `agent-fifo.jsonl` without blocking.
        let proj = root.join("claude-proj");
        let parent_log = proj.join("sess-fifo.jsonl");
        write_with_mtime(&parent_log, "{}\n", now);
        let sub_dir = proj.join("sess-fifo").join("subagents");
        fs::create_dir_all(&sub_dir).unwrap();
        let sub_fifo = sub_dir.join("agent-fifo.jsonl");
        assert!(Command::new("mkfifo").arg(&sub_fifo).status().unwrap().success());

        let sess = make_session("s-fifo", ToolKind::Claude, &parent_log, Some("sess-fifo"));
        let subs = discover_subagents_for_session_at(&sess, now);
        assert!(subs.is_empty());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn per_session_subagent_dedup_keeps_unique_ids_and_exact_office_room_parity() {
        use graft_watcher::SessionHealthStatus;

        let root = temp_test_dir("per-session-dedup");
        let now = Utc::now();

        // 1. Antigravity swarm: two distinct members sharing the SAME `conversation_id`,
        //    plus a member whose `member_name` equals another member's `conversation_id`.
        let brain = root.join("brain");
        let ag_log = brain
            .join("coord-dup")
            .join(".system_generated")
            .join("logs")
            .join("transcript.jsonl");
        write_with_mtime(&ag_log, "{}\n", now);
        write_with_mtime(
            &brain
                .join("coord-dup")
                .join(".system_generated")
                .join("swarm")
                .join("members.json"),
            &serde_json::json!({
                "members": {
                    "worker-a": { "conversation_id": "shared-cid", "role": "worker", "phase": "WORKING", "killed": false },
                    "worker-b": { "conversation_id": "shared-cid", "role": "worker", "phase": "WORKING", "killed": false },
                    "shared-cid": { "conversation_id": "../bad", "role": "worker", "phase": "WAITING", "killed": false }
                }
            })
            .to_string(),
            now,
        );
        let mut ag_sess = make_session("s-ag-dup", ToolKind::Antigravity, &ag_log, Some("coord-dup"));
        ag_sess.workspace_id = Some("ws-1".to_string());
        ag_sess.topic_id = Some("t-1".to_string());
        let ag_subs = discover_subagents_for_session_at(&ag_sess, now);
        assert_eq!(ag_subs.len(), 3, "all 3 distinct swarm members must get unique IDs");
        let ag_ids: HashSet<&str> = ag_subs.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ag_ids.len(), 3);

        // 2. Codex sibling rollouts sharing identical `payload.id` (resumed thread) MUST
        //    deduplicate inside `discover_subagents_for_session_at` BEFORE the 16-cap!
        let codex_dir = root.join("codex-dup");
        let codex_parent = codex_dir.join("rollout-2026-12-30T10-00-00-parent.jsonl");
        write_with_mtime(
            &codex_parent,
            "{\"type\":\"session_meta\",\"payload\":{\"id\":\"p-dup\"}}\n",
            now,
        );
        for (idx, mins_ago) in [(1, 20), (2, 1)] {
            write_with_mtime(
                &codex_dir.join(format!("rollout-2026-12-30T10-0{idx}-00-child.jsonl")),
                "{\"type\":\"session_meta\",\"payload\":{\"id\":\"same-child-id\",\"forked_from_id\":\"p-dup\",\"agent_nickname\":\"resumed-bot\",\"agent_role\":\"Audit\"}}\n",
                now - ChronoDuration::minutes(mins_ago),
            );
        }
        let mut cdx_sess = make_session("s-cdx-dup", ToolKind::Codex, &codex_parent, Some("p-dup"));
        cdx_sess.workspace_id = Some("ws-1".to_string());
        cdx_sess.topic_id = Some("t-1".to_string());
        let cdx_subs = discover_subagents_for_session_at(&cdx_sess, now);
        assert_eq!(
            cdx_subs.len(),
            1,
            "duplicate Codex payload.id must collapse in session.subagents"
        );
        // Must keep the winner (`Working`, 1 min ago) over `Waiting` (20 min ago)!
        assert_eq!(cdx_subs[0].status, SubagentStatus::Working);

        // 3. Claude Code subagent files sharing identical `agentId` MUST deduplicate too!
        let cld_proj = root.join("cld-dup");
        let cld_parent = cld_proj.join("cld-p.jsonl");
        write_with_mtime(&cld_parent, "{}\n", now);
        let cld_sub_dir = cld_proj.join("cld-p").join("subagents");
        write_with_mtime(
            &cld_sub_dir.join("agent-copy1.jsonl"),
            "{\"agentId\":\"same-agent\",\"slug\":\"owl-one\",\"type\":\"user\",\"message\":{\"role\":\"user\",\"content\":\"Old\"}}\n",
            now - ChronoDuration::minutes(25),
        );
        write_with_mtime(
            &cld_sub_dir.join("agent-copy2.jsonl"),
            "{\"agentId\":\"same-agent\",\"slug\":\"owl-one\",\"type\":\"user\",\"message\":{\"role\":\"user\",\"content\":\"Fresh\"}}\n",
            now - ChronoDuration::minutes(1),
        );
        let mut cld_sess = make_session("s-cld-dup", ToolKind::Claude, &cld_parent, Some("cld-p"));
        cld_sess.workspace_id = Some("ws-1".to_string());
        cld_sess.topic_id = Some("t-1".to_string());
        let cld_subs = discover_subagents_for_session_at(&cld_sess, now);
        assert_eq!(
            cld_subs.len(),
            1,
            "duplicate Claude agentId must collapse in session.subagents"
        );
        assert_eq!(cld_subs[0].status, SubagentStatus::Working);

        // 4. Verify exact parity between per-session `subagents` and `build_office_rooms`!
        let wrap = |sess: Session, subs: Vec<SubagentActivityView>| ActiveSessionView {
            session: sess,
            workspace_name: Some("Ws".to_string()),
            topic_title: Some("Topic".to_string()),
            topic_archived: false,
            shared_topic_session_count: 3,
            context_limit: 200_000,
            usage_ratio: 0.1,
            status: SessionHealthStatus::Active,
            model: None,
            uncached_input_tokens: 1_000,
            liveness: SessionLiveness::Running,
            live_shared_topic_session_count: 3,
            subagents: subs,
        };
        let expected_total = ag_subs.len() + cdx_subs.len() + cld_subs.len();
        let views = vec![
            wrap(ag_sess, ag_subs),
            wrap(cdx_sess, cdx_subs),
            wrap(cld_sess, cld_subs),
        ];
        let rooms = build_office_rooms(&views, Some("ws-1"), Some("t-1"), &HashMap::new());
        assert_eq!(rooms.len(), 1);
        assert_eq!(rooms[0].subagents.len(), expected_total);
        assert_eq!(rooms[0].active_subagent_count, expected_total);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn antigravity_recently_killed_workers_surface_as_completed_with_30m_cutoff_and_guards() {
        let root = temp_test_dir("ag-recent-killed");
        let brain = root.join("brain");
        let parent_conv = "coord-completed";
        let now = Utc::now();

        let parent_transcript = brain
            .join(parent_conv)
            .join(".system_generated")
            .join("logs")
            .join("transcript.jsonl");
        write_with_mtime(&parent_transcript, "{\"step_index\":0}\n", now);

        // Decoy file outside brain_dir that MUST NEVER be read by a killed traversal worker.
        let decoy = root
            .join("secret-killed")
            .join(".system_generated")
            .join("logs")
            .join("transcript.jsonl");
        write_with_mtime(
            &decoy,
            "{\"tool_calls\":[{\"name\":\"update_focus\",\"args\":{\"focus\":\"\\\"SECRET_KILLED_LEAK\\\"\"}}]}\n",
            now,
        );

        let swarm_dir = brain
            .join(parent_conv)
            .join(".system_generated")
            .join("swarm");

        // Build a swarm with 40 historical old killed workers (`a-old-00`..`a-old-39` > 30m)
        // PLUS recent killed workers whose names sort alphabetically AFTER all 40 old ones!
        let mut members = serde_json::Map::new();
        members.insert(
            "coordinator".to_string(),
            serde_json::json!({
                "conversation_id": parent_conv,
                "role": "coordinator",
                "phase": "KILLED",
                "killed": true
            }),
        );
        members.insert(
            "monitor".to_string(),
            serde_json::json!({
                "conversation_id": "conv-monitor",
                "role": "worker",
                "phase": "KILLED",
                "killed": true
            }),
        );
        for idx in 0..40 {
            let cid = format!("conv-old-{idx:02}");
            members.insert(
                format!("a-old-{idx:02}"),
                serde_json::json!({
                    "conversation_id": cid,
                    "role": "worker",
                    "phase": "KILLED",
                    "killed": true
                }),
            );
            write_with_mtime(
                &brain
                    .join(&cid)
                    .join(".system_generated")
                    .join("logs")
                    .join("transcript.jsonl"),
                "{\"step_index\":1}\n",
                now - ChronoDuration::minutes(31 + idx as i64),
            );
        }
        // Killed worker with NO transcript on disk -> MUST be excluded even if `members.json` is fresh!
        members.insert(
            "killed-no-log".to_string(),
            serde_json::json!({
                "conversation_id": "conv-missing",
                "role": "worker",
                "phase": "KILLED",
                "killed": true
            }),
        );
        // Killed worker with path traversal conversation_id -> MUST be excluded!
        members.insert(
            "killed-traversal".to_string(),
            serde_json::json!({
                "conversation_id": "../secret-killed",
                "role": "worker",
                "phase": "KILLED",
                "killed": true
            }),
        );
        // Recently killed worker (4m ago) with `plan.json` task & `update_focus`.
        members.insert(
            "z-recent-backend".to_string(),
            serde_json::json!({
                "conversation_id": "conv-recent-backend",
                "role": "worker",
                "phase": "KILLED",
                "killed": true
            }),
        );
        // Recently killed worker right on exact 30m (1800s) boundary, with NO `update_focus`.
        members.insert(
            "z-boundary-30m".to_string(),
            serde_json::json!({
                "conversation_id": "conv-boundary-30m",
                "role": "worker",
                "phase": "KILLED",
                "killed": true
            }),
        );
        // Killed worker just past 30m (1801s) -> MUST be excluded!
        members.insert(
            "z-past-30m".to_string(),
            serde_json::json!({
                "conversation_id": "conv-past-30m",
                "role": "worker",
                "phase": "KILLED",
                "killed": true
            }),
        );
        // Non-killed waiting worker at 3h (within new 6h active work window!) -> MUST stay Waiting!
        members.insert(
            "waiting-3h-worker".to_string(),
            serde_json::json!({
                "conversation_id": "conv-wait-3h",
                "role": "worker",
                "phase": "WAITING",
                "killed": false
            }),
        );

        // Fresh transcript for monitor (1m ago) — killed monitor MUST STILL be excluded!
        write_with_mtime(
            &brain
                .join("conv-monitor")
                .join(".system_generated")
                .join("logs")
                .join("transcript.jsonl"),
            "{\"step_index\":1}\n",
            now - ChronoDuration::minutes(1),
        );
        write_with_mtime(
            &brain
                .join("conv-recent-backend")
                .join(".system_generated")
                .join("logs")
                .join("transcript.jsonl"),
            "{\"tool_calls\":[{\"name\":\"update_focus\",\"args\":{\"focus\":\"\\\"Finished cargo clippy audit\\\"\"}}]}\n",
            now - ChronoDuration::minutes(4),
        );
        write_with_mtime(
            &brain
                .join("conv-boundary-30m")
                .join(".system_generated")
                .join("logs")
                .join("transcript.jsonl"),
            "{\"step_index\":9}\n",
            now - ChronoDuration::seconds(1800),
        );
        write_with_mtime(
            &brain
                .join("conv-past-30m")
                .join(".system_generated")
                .join("logs")
                .join("transcript.jsonl"),
            "{\"step_index\":9}\n",
            now - ChronoDuration::seconds(1801),
        );
        write_with_mtime(
            &brain
                .join("conv-wait-3h")
                .join(".system_generated")
                .join("logs")
                .join("transcript.jsonl"),
            "{\"tool_calls\":[{\"name\":\"update_focus\",\"args\":{\"focus\":\"\\\"Standby on same-evening task\\\"\"}}]}\n",
            now - ChronoDuration::hours(3),
        );

        // Symlinked transcript for a killed worker on Unix MUST be rejected!
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            members.insert(
                "z-symlink-killed".to_string(),
                serde_json::json!({
                    "conversation_id": "conv-sym-killed",
                    "role": "worker",
                    "phase": "KILLED",
                    "killed": true
                }),
            );
            let sym_logs = brain
                .join("conv-sym-killed")
                .join(".system_generated")
                .join("logs");
            fs::create_dir_all(&sym_logs).unwrap();
            symlink(&decoy, sym_logs.join("transcript.jsonl")).unwrap();
        }

        write_with_mtime(
            &swarm_dir.join("members.json"),
            &serde_json::json!({ "members": members }).to_string(),
            now,
        );
        write_with_mtime(
            &swarm_dir.join("plan.json"),
            &serde_json::json!({
                "tasks": {
                    "z-recent-backend": "Implement 6-hour team office telemetry",
                    "z-boundary-30m": "Verify exact 30m completion cutoff"
                }
            })
            .to_string(),
            now,
        );

        let session = make_session(
            "sess-killed",
            ToolKind::Antigravity,
            &parent_transcript,
            Some(parent_conv),
        );
        let subs = discover_subagents_for_session_at(&session, now);

        // Expect exactly 3: waiting-3h-worker (Waiting), z-recent-backend (Completed), z-boundary-30m (Completed).
        assert_eq!(subs.len(), 3, "unexpected discovered subagents: {subs:?}");
        assert_eq!(subs[0].name, "waiting-3h-worker");
        assert_eq!(subs[0].status, SubagentStatus::Waiting);

        assert_eq!(subs[1].name, "z-recent-backend");
        assert_eq!(subs[1].status, SubagentStatus::Completed);
        assert_eq!(subs[1].role, "Implement 6-hour team office telemetry");
        assert_eq!(
            subs[1].current_focus.as_deref(),
            Some("Finished cargo clippy audit")
        );

        assert_eq!(subs[2].name, "z-boundary-30m");
        assert_eq!(subs[2].status, SubagentStatus::Completed);
        assert_eq!(subs[2].role, "Verify exact 30m completion cutoff");
        assert_eq!(subs[2].current_focus, None);

        // Verify abandoned non-killed swarm (>6h stale on disk) is still excluded!
        let stale_time = now - ChronoDuration::hours(7);
        write_with_mtime(
            &brain
                .join("conv-wait-3h")
                .join(".system_generated")
                .join("logs")
                .join("transcript.jsonl"),
            "{\"step_index\":1}\n",
            stale_time,
        );
        write_with_mtime(
            &swarm_dir.join("members.json"),
            &serde_json::json!({
                "members": {
                    "abandoned-worker": {
                        "conversation_id": "conv-wait-3h",
                        "role": "worker",
                        "phase": "WAITING",
                        "killed": false
                    }
                }
            })
            .to_string(),
            stale_time,
        );
        let stale_subs = discover_subagents_for_session_at(&session, now);
        assert!(
            stale_subs.is_empty(),
            "abandoned swarm >6h stale on disk must be filtered out"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn completed_subagents_cap_at_6_never_crowd_out_active_and_never_promote_idle_room() {
        use graft_watcher::SessionHealthStatus;

        let root = temp_test_dir("ag-completed-caps");
        let brain = root.join("brain");
        let parent_conv = "coord-caps";
        let now = Utc::now();

        let parent_transcript = brain
            .join(parent_conv)
            .join(".system_generated")
            .join("logs")
            .join("transcript.jsonl");
        write_with_mtime(&parent_transcript, "{}\n", now - ChronoDuration::hours(7));
        let swarm_dir = brain
            .join(parent_conv)
            .join(".system_generated")
            .join("swarm");

        // Case 1: 10 recently killed workers -> capped strictly at 6 newest, sorted updated_at DESC!
        let mut only_completed = serde_json::Map::new();
        for idx in 0..10usize {
            let cid = format!("conv-done-{idx:02}");
            only_completed.insert(
                format!("done-{idx:02}"),
                serde_json::json!({
                    "conversation_id": cid,
                    "role": "worker",
                    "phase": "KILLED",
                    "killed": true
                }),
            );
            // `done-00` is 1m ago (newest), `done-09` is 10m ago (oldest).
            write_with_mtime(
                &brain
                    .join(&cid)
                    .join(".system_generated")
                    .join("logs")
                    .join("transcript.jsonl"),
                "{\"step_index\":1}\n",
                now - ChronoDuration::minutes((idx + 1) as i64),
            );
        }
        write_with_mtime(
            &swarm_dir.join("members.json"),
            &serde_json::json!({ "members": only_completed }).to_string(),
            now,
        );

        let mut sess = make_session(
            "sess-caps",
            ToolKind::Antigravity,
            &parent_transcript,
            Some(parent_conv),
        );
        sess.workspace_id = Some("ws-1".to_string());
        sess.topic_id = Some("topic-idle".to_string());
        sess.last_event_at = format_utc_rfc3339(now - ChronoDuration::hours(7));

        let subs_only_completed = discover_subagents_for_session_at(&sess, now);
        assert_eq!(subs_only_completed.len(), MAX_COMPLETED_SUBAGENTS_PER_PARENT);
        assert!(subs_only_completed
            .iter()
            .all(|s| s.status == SubagentStatus::Completed));
        let kept_names: Vec<&str> = subs_only_completed.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            kept_names,
            vec!["done-00", "done-01", "done-02", "done-03", "done-04", "done-05"]
        );

        // CRITICAL LIVENESS & COUNT INVARIANT: Completed subagents NEVER promote an Idle session
        // or Idle room, and NEVER inflate `active_subagent_count` or `total_ai_count`!
        let liveness = classify_session_liveness(&sess.last_event_at, &subs_only_completed, now);
        assert_eq!(liveness, SessionLiveness::Idle);
        let idle_view = ActiveSessionView {
            session: sess.clone(),
            workspace_name: Some("Graft".to_string()),
            topic_title: Some("Old Topic".to_string()),
            topic_archived: false,
            shared_topic_session_count: 1,
            context_limit: 200_000,
            usage_ratio: 0.1,
            status: SessionHealthStatus::Active,
            model: None,
            uncached_input_tokens: 1_000,
            liveness,
            live_shared_topic_session_count: 0,
            subagents: subs_only_completed,
        };
        let idle_rooms = build_office_rooms(&[idle_view], None, None, &HashMap::new());
        assert_eq!(idle_rooms.len(), 1);
        assert_eq!(idle_rooms[0].liveness, SessionLiveness::Idle);
        assert_eq!(idle_rooms[0].subagents.len(), 6);
        assert_eq!(idle_rooms[0].main_ai_count, 1);
        assert_eq!(idle_rooms[0].active_subagent_count, 0);
        assert_eq!(idle_rooms[0].total_ai_count, 1);

        // Case 2: 12 Working + 2 Waiting + 6 Completed (20 total) -> all 14 active survive,
        // remaining 2 slots go to the 2 newest Completed (total 16)!
        let mut mixed = only_completed.clone();
        for idx in 0..12usize {
            let cid = format!("conv-work-{idx:02}");
            mixed.insert(
                format!("work-{idx:02}"),
                serde_json::json!({
                    "conversation_id": cid,
                    "role": "worker",
                    "phase": "WORKING",
                    "killed": false
                }),
            );
            write_with_mtime(
                &brain
                    .join(&cid)
                    .join(".system_generated")
                    .join("logs")
                    .join("transcript.jsonl"),
                "{\"step_index\":1}\n",
                now - ChronoDuration::seconds((idx + 1) as i64),
            );
        }
        for idx in 0..2usize {
            let cid = format!("conv-wait-{idx:02}");
            mixed.insert(
                format!("wait-{idx:02}"),
                serde_json::json!({
                    "conversation_id": cid,
                    "role": "worker",
                    "phase": "WAITING",
                    "killed": false
                }),
            );
            write_with_mtime(
                &brain
                    .join(&cid)
                    .join(".system_generated")
                    .join("logs")
                    .join("transcript.jsonl"),
                "{\"step_index\":1}\n",
                now - ChronoDuration::seconds(30 + idx as i64),
            );
        }
        write_with_mtime(
            &swarm_dir.join("members.json"),
            &serde_json::json!({ "members": mixed }).to_string(),
            now,
        );
        let subs_mixed = discover_subagents_for_session_at(&sess, now);
        assert_eq!(subs_mixed.len(), MAX_SUBAGENTS_PER_PARENT);
        assert_eq!(
            subs_mixed
                .iter()
                .filter(|s| s.status == SubagentStatus::Working)
                .count(),
            12
        );
        assert_eq!(
            subs_mixed
                .iter()
                .filter(|s| s.status == SubagentStatus::Waiting)
                .count(),
            2
        );
        let mixed_completed: Vec<&str> = subs_mixed
            .iter()
            .filter(|s| s.status == SubagentStatus::Completed)
            .map(|s| s.name.as_str())
            .collect();
        assert_eq!(mixed_completed, vec!["done-00", "done-01"]);

        // Verify strict ordering Working < Waiting < Completed AND accurate room AI counts!
        assert_eq!(subs_mixed[0].status, SubagentStatus::Working);
        assert_eq!(subs_mixed[11].status, SubagentStatus::Working);
        assert_eq!(subs_mixed[12].status, SubagentStatus::Waiting);
        assert_eq!(subs_mixed[13].status, SubagentStatus::Waiting);
        assert_eq!(subs_mixed[14].status, SubagentStatus::Completed);
        assert_eq!(subs_mixed[15].status, SubagentStatus::Completed);

        let active_view = ActiveSessionView {
            session: sess.clone(),
            workspace_name: Some("Graft".to_string()),
            topic_title: Some("Active Topic".to_string()),
            topic_archived: false,
            shared_topic_session_count: 1,
            context_limit: 200_000,
            usage_ratio: 0.1,
            status: SessionHealthStatus::Active,
            model: None,
            uncached_input_tokens: 1_000,
            liveness: SessionLiveness::Running,
            live_shared_topic_session_count: 1,
            subagents: subs_mixed,
        };
        let active_rooms = build_office_rooms(&[active_view], None, None, &HashMap::new());
        assert_eq!(active_rooms[0].subagents.len(), 16);
        assert_eq!(active_rooms[0].active_subagent_count, 14);
        assert_eq!(active_rooms[0].total_ai_count, 15); // 1 main + 14 active (Completed NOT counted!)

        // Case 3: 10 Working + 6 Waiting + 10 Completed -> ALL 16 active survive, 0 Completed!
        for idx in 2..6usize {
            let cid = format!("conv-wait-{idx:02}");
            mixed.insert(
                format!("wait-{idx:02}"),
                serde_json::json!({
                    "conversation_id": cid,
                    "role": "worker",
                    "phase": "WAITING",
                    "killed": false
                }),
            );
            write_with_mtime(
                &brain
                    .join(&cid)
                    .join(".system_generated")
                    .join("logs")
                    .join("transcript.jsonl"),
                "{\"step_index\":1}\n",
                now - ChronoDuration::seconds(30 + idx as i64),
            );
        }
        mixed.remove("work-10");
        mixed.remove("work-11");
        write_with_mtime(
            &swarm_dir.join("members.json"),
            &serde_json::json!({ "members": mixed }).to_string(),
            now,
        );
        let subs_full_active = discover_subagents_for_session_at(&sess, now);
        assert_eq!(subs_full_active.len(), MAX_SUBAGENTS_PER_PARENT);
        assert_eq!(
            subs_full_active
                .iter()
                .filter(|s| s.status == SubagentStatus::Working)
                .count(),
            10
        );
        assert_eq!(
            subs_full_active
                .iter()
                .filter(|s| s.status == SubagentStatus::Waiting)
                .count(),
            6
        );
        assert_eq!(
            subs_full_active
                .iter()
                .filter(|s| s.status == SubagentStatus::Completed)
                .count(),
            0
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn subagent_discovery_cache_invalidates_immediately_on_worker_working_to_killed_transition() {
        let root = temp_test_dir("cache-kill-transition");
        let brain = root.join("brain");
        let now = Utc::now();
        let parent_conv = "coord-kill-cache";
        let worker_conv = "worker-kill-1";

        let parent_transcript = brain
            .join(parent_conv)
            .join(".system_generated")
            .join("logs")
            .join("transcript.jsonl");
        write_with_mtime(&parent_transcript, "{}\n", now);

        let worker_transcript = brain
            .join(worker_conv)
            .join(".system_generated")
            .join("logs")
            .join("transcript.jsonl");
        write_with_mtime(
            &worker_transcript,
            "{\"tool_calls\":[{\"name\":\"update_focus\",\"args\":{\"focus\":\"\\\"Running final verification\\\"\"}}]}\n",
            now - ChronoDuration::seconds(3),
        );

        let members_path = brain
            .join(parent_conv)
            .join(".system_generated")
            .join("swarm")
            .join("members.json");
        write_with_mtime(
            &members_path,
            &serde_json::json!({
                "members": {
                    "dev-worker": {
                        "conversation_id": worker_conv,
                        "role": "worker",
                        "phase": "WORKING",
                        "killed": false
                    }
                }
            })
            .to_string(),
            now - ChronoDuration::seconds(4),
        );

        let sess = make_session(
            "sess-kill-cache",
            ToolKind::Antigravity,
            &parent_transcript,
            Some(parent_conv),
        );
        let mut cache = SubagentDiscoveryCache::new();
        let before = cache.discover_or_get(&sess, now);
        assert_eq!(before.len(), 1);
        assert_eq!(before[0].status, SubagentStatus::Working);

        // Simulate `swarm kill` rewriting `members.json` with newer mtime within the 1.5s TTL!
        write_with_mtime(
            &members_path,
            &serde_json::json!({
                "members": {
                    "dev-worker": {
                        "conversation_id": worker_conv,
                        "role": "worker",
                        "phase": "KILLED",
                        "killed": true
                    }
                }
            })
            .to_string(),
            now,
        );
        let after = cache.discover_or_get(&sess, now);
        assert_eq!(after.len(), 1);
        assert_eq!(after[0].id, before[0].id, "worker ID stays stable across Working -> Completed");
        assert_eq!(after[0].status, SubagentStatus::Completed);
        assert_eq!(
            after[0].current_focus.as_deref(),
            Some("Running final verification")
        );

        let _ = fs::remove_dir_all(&root);
    }
}
