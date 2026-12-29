//! Pure, deterministic **Epoch-Pinned Sawtooth Context Rewriter**.
//!
//! Supports:
//! - OpenAI Responses API (`/v1/responses`)
//! - OpenAI Chat Completions (`/v1/chat/completions`)
//! - Anthropic Messages API (`/v1/messages`)
//!
//! Invariants:
//! 1. **Passthrough safety**: Below `fold_threshold_tokens` with no active epoch (and no manual
//!    fold), or when disabled, or on Responses API requests with `previous_response_id` set,
//!    returns the exact original request bytes untouched.
//! 2. **Tool-pair integrity**: Never splits `function_call`/`function_call_output`,
//!    `custom_tool_call`/`custom_tool_call_output`, `local_shell_call`/`local_shell_call_output`,
//!    `computer_call`/`computer_call_output`, `mcp_approval_request`/`mcp_approval_response`,
//!    `reasoning` attached to calls/responses, Chat `assistant.tool_calls`/`tool`, or Anthropic
//!    `tool_use`/`tool_result` pairs.
//! 3. **Role alternation (Anthropic)**: Rewritten Anthropic `messages` always begin with `user`
//!    and strictly alternate `user` / `assistant` roles.
//! 4. **KV Prompt Cache preservation**: Within an epoch, reuses the exact byte-identical
//!    `pinned_brief_markdown` and `pinned_cutoff_index` on every turn until either:
//!    - the active Topic's `revision` (or active topic ID / node presence) changes (instant
//!      brief refresh so human rejections take effect on the very next turn), OR
//!    - the rewritten payload crosses `fold_threshold_tokens` again (or manual fold is
//!      requested), advancing cleanly to `epoch_number + 1`.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use graft_core::{estimate_tokens, GraftStore, Topic, TopicStatus, Workspace};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::telemetry::SawtoothConfig;
use crate::Result;

/// Maximum number of per-conversation epoch states kept in memory before LRU eviction.
const MAX_TRACKED_CONVERSATIONS: usize = 256;

/// Flat conservative token estimate for base64-encoded vision images so a single screenshot
/// does not falsely inflate text token counts by 100k+.
const BASE64_IMAGE_TOKEN_ESTIMATE: u64 = 1_000;

/// Deterministic synthetic assistant acknowledgement used ONLY in Anthropic Messages API
/// when `messages[cutoff_index]` starts with a `user` message, preserving strict
/// `user -> assistant -> user` alternation and 100% byte-identical prefixes across turns.
const ANTHROPIC_SYNTHETIC_ACK: &str =
    "Understood. Continuing from the pinned Graft context brief and preserved recent turns.";

/// Supported LLM HTTP request payload wire formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiFormat {
    OpenAiResponses,
    OpenAiChatCompletions,
    AnthropicMessages,
}

impl ApiFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenAiResponses => "openai_responses",
            Self::OpenAiChatCompletions => "openai_chat_completions",
            Self::AnthropicMessages => "anthropic_messages",
        }
    }
}

/// Lightweight active Topic metadata checked on every turn to detect human verdicts
/// (`topic.revision` bumps) without recompiling Markdown unnecessarily.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveTopicRef {
    pub workspace_id: String,
    pub topic_id: String,
    pub revision: i64,
    pub has_nodes: bool,
}

/// Deterministically compiled Reasoning Graph Brief returned by a `BriefProvider`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BriefSnapshot {
    pub workspace_id: String,
    pub topic_id: String,
    pub topic_title: String,
    pub revision: i64,
    pub has_nodes: bool,
    pub rendered_markdown: String,
    pub estimated_tokens: usize,
}

/// Source of active Topic revisions and deterministic `<50ms` Reasoning Graph Briefs.
pub trait BriefProvider: Send + Sync {
    /// Inspect the active Topic revision for `workspace_hint` (cheap lookup, no brief render).
    fn active_topic_revision(&self, workspace_hint: Option<&str>) -> Result<Option<ActiveTopicRef>>;

    /// Compile the deterministic Reasoning Graph Brief for `workspace_hint` within `token_budget`.
    fn compile_active_brief(
        &self,
        workspace_hint: Option<&str>,
        token_budget: usize,
    ) -> Result<Option<BriefSnapshot>>;
}

/// `BriefProvider` backed by a thread-safe `Arc<Mutex<GraftStore>>`.
pub struct GraftStoreBriefProvider {
    store: Arc<Mutex<GraftStore>>,
}

impl GraftStoreBriefProvider {
    /// Wrap an existing `Arc<Mutex<GraftStore>>`.
    pub fn new(store: Arc<Mutex<GraftStore>>) -> Self {
        Self { store }
    }

    /// Open a SQLite `GraftStore` at `db_path`.
    pub fn open(db_path: impl AsRef<Path>) -> Result<Self> {
        let store = GraftStore::open(db_path)?;
        Ok(Self::new(Arc::new(Mutex::new(store))))
    }

    /// Open the default `~/.graft/graft.db` store.
    pub fn open_default() -> Result<Self> {
        let store = GraftStore::open_default()?;
        Ok(Self::new(Arc::new(Mutex::new(store))))
    }

    /// Return a clone of the underlying store handle.
    pub fn store(&self) -> Arc<Mutex<GraftStore>> {
        Arc::clone(&self.store)
    }

    fn resolve_workspace_and_topic(
        store: &GraftStore,
        workspace_hint: Option<&str>,
    ) -> Result<Option<(Workspace, Topic)>> {
        let cleaned_hint = workspace_hint.map(str::trim).filter(|s| !s.is_empty());

        let workspace = if let Some(path_hint) = cleaned_hint {
            // Strict project isolation: when an explicit workspace path is supplied,
            // never fall back to an unrelated workspace's reasoning graph.
            match store.find_workspace_for_path(path_hint)? {
                Some(ws) => ws,
                None => return Ok(None),
            }
        } else {
            // No explicit workspace hint: prefer the most recently active session's workspace,
            // then fall back to the most recently updated workspace that has a non-archived topic.
            let mut found = None;
            if let Ok(sessions) = store.list_sessions(None, true, 1) {
                if let Some(ws_id) = sessions.first().and_then(|s| s.workspace_id.as_deref()) {
                    if let Ok(ws) = store.get_workspace(ws_id) {
                        found = Some(ws);
                    }
                }
            }
            if found.is_none() {
                for ws in store.list_workspaces()? {
                    if ws.active_topic_id.is_some() {
                        found = Some(ws);
                        break;
                    }
                }
            }
            match found {
                Some(ws) => ws,
                None => return Ok(None),
            }
        };

        let topic = match store.get_active_topic(&workspace.id)? {
            Some(t) if t.status != TopicStatus::Archived => Some(t),
            _ => store
                .list_topics(&workspace.id, false)?
                .into_iter()
                .find(|t| t.status == TopicStatus::Active),
        };

        Ok(topic.map(|t| (workspace, t)))
    }

    fn topic_has_nodes(store: &GraftStore, workspace_id: &str, topic_id: &str) -> Result<bool> {
        if !store.list_nodes(topic_id)?.is_empty() {
            return Ok(true);
        }
        Ok(!store.list_global_redlines(workspace_id)?.is_empty())
    }
}

impl BriefProvider for GraftStoreBriefProvider {
    fn active_topic_revision(&self, workspace_hint: Option<&str>) -> Result<Option<ActiveTopicRef>> {
        let store = self.store.lock().unwrap_or_else(|e| e.into_inner());
        let Some((ws, topic)) = Self::resolve_workspace_and_topic(&store, workspace_hint)? else {
            return Ok(None);
        };
        let has_nodes = Self::topic_has_nodes(&store, &ws.id, &topic.id)?;
        Ok(Some(ActiveTopicRef {
            workspace_id: ws.id,
            topic_id: topic.id,
            revision: topic.revision,
            has_nodes,
        }))
    }

    fn compile_active_brief(
        &self,
        workspace_hint: Option<&str>,
        token_budget: usize,
    ) -> Result<Option<BriefSnapshot>> {
        let store = self.store.lock().unwrap_or_else(|e| e.into_inner());
        let Some((ws, topic)) = Self::resolve_workspace_and_topic(&store, workspace_hint)? else {
            return Ok(None);
        };
        let has_nodes = Self::topic_has_nodes(&store, &ws.id, &topic.id)?;
        let compiled = store.compile_brief(&ws.id, &topic.id, None, token_budget)?;
        Ok(Some(BriefSnapshot {
            workspace_id: compiled.workspace_id,
            topic_id: compiled.topic_id,
            topic_title: compiled.topic_title,
            revision: compiled.revision,
            has_nodes,
            rendered_markdown: compiled.rendered_markdown,
            estimated_tokens: compiled.estimated_tokens,
        }))
    }
}

/// No-op `BriefProvider` that reports no registered workspace/topic (forces clean placeholder
/// folding behavior when running without a `GraftStore`).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopBriefProvider;

impl BriefProvider for NoopBriefProvider {
    fn active_topic_revision(&self, _workspace_hint: Option<&str>) -> Result<Option<ActiveTopicRef>> {
        Ok(None)
    }

    fn compile_active_brief(
        &self,
        _workspace_hint: Option<&str>,
        _token_budget: usize,
    ) -> Result<Option<BriefSnapshot>> {
        Ok(None)
    }
}

/// Per-conversation pinned epoch state preserving KV Prompt Cache prefix byte-identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpochState {
    pub conversation_key: String,
    pub epoch_number: u64,
    pub pinned_brief_markdown: String,
    pub pinned_topic_id: Option<String>,
    pub pinned_topic_revision: Option<i64>,
    pub pinned_has_nodes: bool,
    pub pinned_cutoff_index: usize,
    /// Deterministic FNV-1a hash of the item at `history[pinned_cutoff_index]` to detect
    /// upstream conversation rewinds or client-side history mutations.
    pub pinned_cutoff_item_hash: u64,
    pub last_seen_msg_count: usize,
    pub manual_fold_requested: bool,
    pub last_access_seq: u64,
}

/// Per-request metadata passed to `SawtoothRewriter::rewrite_request`.
#[derive(Debug, Clone, Copy)]
pub struct RewriteContext<'a> {
    pub format: ApiFormat,
    /// Optional explicit session/conversation identifier from HTTP headers.
    pub session_hint: Option<&'a str>,
    /// Optional explicit workspace path override (takes precedence over `config.active_workspace_path`).
    pub workspace_hint: Option<&'a str>,
    /// When `true`, forces a fold on this request even if below `fold_threshold_tokens`.
    pub force_manual_fold: bool,
}

/// Detailed result of running the sawtooth rewriter over a single request payload.
#[derive(Debug, Clone)]
pub struct RewriteOutcome {
    /// Outbound payload bytes. Guaranteed to be the exact original `Bytes` buffer when
    /// `rewritten == false`.
    pub body: Bytes,
    /// `true` when the request body was rewritten using a pinned epoch brief.
    pub rewritten: bool,
    /// Alias matching telemetry semantics (`true` iff folded/rewritten).
    pub folded: bool,
    /// Active epoch number (`0` when unfolded, `1+` when folded).
    pub epoch_number: u64,
    /// Original history slice start index kept verbatim after the pinned brief, if folded.
    pub cutoff_index: Option<usize>,
    /// Estimated input tokens of the original request.
    pub raw_tokens: u64,
    /// Estimated input tokens of the outbound request (`== raw_tokens` on passthrough).
    pub sent_tokens: u64,
    /// `true` when `pinned_brief_markdown` was refreshed due to a Topic revision/topic change.
    pub brief_refreshed: bool,
    /// `true` when a manual fold request was consumed by this rewrite.
    pub manual_fold_consumed: bool,
    /// Stable conversation key computed for this request, if applicable.
    pub conversation_key: Option<String>,
    /// Optional human-readable reason when passed through without rewriting.
    pub passthrough_reason: Option<&'static str>,
}

#[derive(Default)]
struct EpochTable {
    entries: HashMap<String, EpochState>,
    access_seq: u64,
    global_manual_fold_requested: bool,
}

impl EpochTable {
    fn next_seq(&mut self) -> u64 {
        self.access_seq = self.access_seq.wrapping_add(1);
        self.access_seq
    }

    fn evict_if_needed(&mut self) {
        while self.entries.len() > MAX_TRACKED_CONVERSATIONS {
            let oldest_key = self
                .entries
                .iter()
                .min_by_key(|(_, st)| st.last_access_seq)
                .map(|(k, _)| k.clone());
            match oldest_key {
                Some(key) => {
                    self.entries.remove(&key);
                }
                None => break,
            }
        }
    }
}

/// Stateful, thread-safe **Epoch-Pinned Sawtooth Context Rewriter**.
pub struct SawtoothRewriter {
    brief_provider: Arc<dyn BriefProvider>,
    table: Mutex<EpochTable>,
}

impl SawtoothRewriter {
    /// Construct a new rewriter backed by `brief_provider`.
    pub fn new(brief_provider: Arc<dyn BriefProvider>) -> Self {
        Self {
            brief_provider,
            table: Mutex::new(EpochTable::default()),
        }
    }

    /// Arm a manual fold for a specific conversation key, or globally for the next
    /// eligible request when `conversation_key` is `None`.
    pub fn request_manual_fold(&self, conversation_key: Option<&str>) {
        let mut table = self.table.lock().unwrap_or_else(|e| e.into_inner());
        match conversation_key {
            Some(key) => {
                if let Some(entry) = table.entries.get_mut(key) {
                    entry.manual_fold_requested = true;
                } else {
                    table.global_manual_fold_requested = true;
                }
            }
            None => {
                table.global_manual_fold_requested = true;
            }
        }
    }

    /// Inspect a cloned snapshot of a conversation's current `EpochState`, if any.
    pub fn epoch_state(&self, conversation_key: &str) -> Option<EpochState> {
        let table = self.table.lock().unwrap_or_else(|e| e.into_inner());
        table.entries.get(conversation_key).cloned()
    }

    /// Clear all cached per-conversation epoch states.
    pub fn clear_epochs(&self) {
        let mut table = self.table.lock().unwrap_or_else(|e| e.into_inner());
        table.entries.clear();
        table.global_manual_fold_requested = false;
    }

    /// Evaluate and (when required by threshold, active epoch, or manual fold) deterministically
    /// rewrite an LLM API request JSON payload while maintaining KV Prompt Cache prefix stability
    /// and strict tool-pair / role-alternation safety.
    pub fn rewrite_request(
        &self,
        raw_body: Bytes,
        ctx: RewriteContext<'_>,
        config: &SawtoothConfig,
    ) -> Result<RewriteOutcome> {
        self.rewrite_request_with_shared_manual_fold(raw_body, ctx, config, None)
    }

    /// Same as [`Self::rewrite_request`], additionally supporting an atomic shared manual-fold
    /// flag (`shared_manual_fold`) that is ONLY cleared under the epoch lock when an eligible
    /// fold is actually committed (eliminating optimistic take/restore races under concurrency).
    pub fn rewrite_request_with_shared_manual_fold(
        &self,
        raw_body: Bytes,
        ctx: RewriteContext<'_>,
        config: &SawtoothConfig,
        shared_manual_fold: Option<&AtomicBool>,
    ) -> Result<RewriteOutcome> {
        let parsed: Value = match serde_json::from_slice(&raw_body) {
            Ok(val) => val,
            Err(_) => {
                // Non-JSON payload: pass through untouched and let upstream handle it.
                return Ok(passthrough_outcome(
                    raw_body,
                    0,
                    None,
                    "invalid_json",
                ));
            }
        };

        let Some(root_obj) = parsed.as_object() else {
            return Ok(passthrough_outcome(
                raw_body,
                estimate_json_tokens(&parsed),
                None,
                "non_object_json",
            ));
        };

        let raw_tokens = estimate_request_tokens(ctx.format, root_obj);

        if !config.enabled {
            return Ok(passthrough_outcome(
                raw_body,
                raw_tokens,
                None,
                "proxy_disabled",
            ));
        }

        // OpenAI Responses API safety guard: never mutate stateful `previous_response_id`
        // or `conversation` delta requests (and never consume armed manual fold on them).
        if ctx.format == ApiFormat::OpenAiResponses {
            if let Some(reason) = stateful_responses_passthrough_reason(root_obj) {
                return Ok(passthrough_outcome(raw_body, raw_tokens, None, reason));
            }
        }

        let history_field = history_field_name(ctx.format);
        let Some(history) = root_obj.get(history_field).and_then(Value::as_array) else {
            return Ok(passthrough_outcome(
                raw_body,
                raw_tokens,
                None,
                "no_history_array",
            ));
        };

        if history.is_empty() {
            return Ok(passthrough_outcome(
                raw_body,
                raw_tokens,
                None,
                "empty_history",
            ));
        }

        let clean_config = config.clone().sanitized();
        let workspace_hint = ctx
            .workspace_hint
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or(clean_config.active_workspace_path.as_deref());

        let prefix_len = leading_system_prefix_len(ctx.format, history);
        let conversation_key = compute_conversation_key(
            ctx.format,
            root_obj,
            history,
            prefix_len,
            ctx.session_hint,
            workspace_hint,
        );

        let anthropic_thinking_enabled = ctx.format == ApiFormat::AnthropicMessages
            && is_anthropic_thinking_enabled(root_obj);
        let units = partition_atomic_units(
            ctx.format,
            history,
            prefix_len,
            anthropic_thinking_enabled,
        );
        let overhead_tokens = estimate_overhead_tokens(ctx.format, root_obj, history, prefix_len);
        let prefix_tokens = estimate_slice_tokens(&history[..prefix_len]);
        let immovable_base_tokens = overhead_tokens.saturating_add(prefix_tokens);
        let min_headroom = (clean_config.fold_threshold_tokens / 3).max(1);
        let unit_suffix_tokens = compute_unit_suffix_tokens(history, &units);

        // Lock epoch table for the brief evaluation & decision so concurrent requests on the
        // same conversation cannot race epoch transitions or manual fold consumption.
        let mut table = self.table.lock().unwrap_or_else(|e| e.into_inner());

        let existing_manual = table
            .entries
            .get(&conversation_key)
            .is_some_and(|e| e.manual_fold_requested);
        let shared_manual =
            shared_manual_fold.is_some_and(|flag| flag.load(Ordering::Acquire));
        let manual_requested = ctx.force_manual_fold
            || shared_manual
            || table.global_manual_fold_requested
            || existing_manual;

        // Validate any existing epoch against history mutations / rewinds, ignoring volatile
        // `cache_control` breakpoint keys so Anthropic's sliding cache_control never wipes epochs.
        let active_epoch_valid = table.entries.get(&conversation_key).is_some_and(|ep| {
            ep.epoch_number > 0
                && ep.pinned_cutoff_index >= prefix_len
                && ep.pinned_cutoff_index < history.len()
                && history.len() >= ep.last_seen_msg_count
                && hash_json_ignoring_cache_control(&history[ep.pinned_cutoff_index])
                    == ep.pinned_cutoff_item_hash
                && is_valid_unit_boundary(&units, ep.pinned_cutoff_index)
        });

        if !active_epoch_valid && table.entries.contains_key(&conversation_key) {
            table.entries.remove(&conversation_key);
        }

        let current_epoch_opt = table.entries.get(&conversation_key).cloned();

        // Case 1: No active epoch yet (Epoch 0).
        if current_epoch_opt.is_none() {
            // Guarantee positive tail headroom above immovable overhead (`tools` + `system` +
            // `instructions` + leading system/developer messages) so huge MCP tool suites never
            // cause pointless Turn-1 folds or perpetual per-turn epoch thrashing.
            let effective_trigger_threshold = clean_config
                .fold_threshold_tokens
                .max(immovable_base_tokens.saturating_add(min_headroom));
            let threshold_crossed = raw_tokens >= effective_trigger_threshold;
            if !threshold_crossed && !manual_requested {
                return Ok(passthrough_outcome(
                    raw_body,
                    raw_tokens,
                    Some(conversation_key),
                    "below_threshold",
                ));
            }

            // Confirm at least one safe foldable boundary exists before compiling the brief.
            if !has_foldable_cutoff(&units, None) {
                return Ok(passthrough_outcome(
                    raw_body,
                    raw_tokens,
                    Some(conversation_key),
                    "insufficient_foldable_units",
                ));
            }

            let epoch_number = 1;
            let (brief_markdown, topic_id, topic_rev, has_nodes) = self.compile_or_placeholder(
                workspace_hint,
                clean_config.brief_token_budget,
                epoch_number,
            )?;

            let brief_base_tokens = synthetic_prefix_tokens(ctx.format, &brief_markdown, None);
            let effective_fold_threshold = clean_config.fold_threshold_tokens.max(
                immovable_base_tokens
                    .saturating_add(brief_base_tokens)
                    .saturating_add(min_headroom),
            );

            let Some(cutoff_index) = select_token_aware_cutoff_index(
                ctx.format,
                history,
                &units,
                &unit_suffix_tokens,
                clean_config.keep_recent_turns,
                None,
                immovable_base_tokens,
                &brief_markdown,
                effective_fold_threshold,
            ) else {
                return Ok(passthrough_outcome(
                    raw_body,
                    raw_tokens,
                    Some(conversation_key),
                    "insufficient_foldable_units",
                ));
            };

            let rewritten_history = build_rewritten_history(
                ctx.format,
                history,
                prefix_len,
                cutoff_index,
                &brief_markdown,
            );
            let sent_tokens =
                overhead_tokens.saturating_add(estimate_slice_tokens(&rewritten_history));
            let out_bytes = serialize_rewritten_payload(root_obj, history_field, rewritten_history)?;

            let seq = table.next_seq();
            if manual_requested {
                table.global_manual_fold_requested = false;
                if shared_manual {
                    if let Some(flag) = shared_manual_fold {
                        flag.store(false, Ordering::Release);
                    }
                }
            }
            table.entries.insert(
                conversation_key.clone(),
                EpochState {
                    conversation_key: conversation_key.clone(),
                    epoch_number,
                    pinned_brief_markdown: brief_markdown,
                    pinned_topic_id: topic_id,
                    pinned_topic_revision: topic_rev,
                    pinned_has_nodes: has_nodes,
                    pinned_cutoff_index: cutoff_index,
                    pinned_cutoff_item_hash: hash_json_ignoring_cache_control(
                        &history[cutoff_index],
                    ),
                    last_seen_msg_count: history.len(),
                    manual_fold_requested: false,
                    last_access_seq: seq,
                },
            );
            table.evict_if_needed();

            return Ok(RewriteOutcome {
                body: out_bytes,
                rewritten: true,
                folded: true,
                epoch_number,
                cutoff_index: Some(cutoff_index),
                raw_tokens,
                sent_tokens,
                brief_refreshed: false,
                manual_fold_consumed: manual_requested,
                conversation_key: Some(conversation_key),
                passthrough_reason: None,
            });
        }

        // Case 2: Active epoch exists (`epoch_number >= 1`).
        let mut epoch = current_epoch_opt.expect("checked is_some above");
        let mut brief_refreshed = false;

        // Check active Topic revision cheaply for instant human verdict / redline refresh.
        let current_topic_ref = self.brief_provider.active_topic_revision(workspace_hint)?;
        let (cur_topic_id, cur_topic_rev, cur_has_nodes) = match current_topic_ref {
            Some(ref tr) => (Some(tr.topic_id.clone()), Some(tr.revision), tr.has_nodes),
            None => (None, None, false),
        };

        let revision_changed = cur_topic_id != epoch.pinned_topic_id
            || cur_topic_rev != epoch.pinned_topic_revision
            || cur_has_nodes != epoch.pinned_has_nodes;

        if revision_changed {
            let (new_brief, tid, trev, hnodes) = self.compile_or_placeholder(
                workspace_hint,
                clean_config.brief_token_budget,
                epoch.epoch_number,
            )?;
            epoch.pinned_brief_markdown = new_brief;
            epoch.pinned_topic_id = tid;
            epoch.pinned_topic_revision = trev;
            epoch.pinned_has_nodes = hnodes;
            brief_refreshed = true;
        }

        // Measure rewritten size using the current pinned cutoff & brief.
        let candidate_history = build_rewritten_history(
            ctx.format,
            history,
            prefix_len,
            epoch.pinned_cutoff_index,
            &epoch.pinned_brief_markdown,
        );
        let candidate_sent_tokens =
            overhead_tokens.saturating_add(estimate_slice_tokens(&candidate_history));

        let current_immovable_non_tail = immovable_base_tokens.saturating_add(
            synthetic_prefix_tokens(
                ctx.format,
                &epoch.pinned_brief_markdown,
                history.get(epoch.pinned_cutoff_index),
            ),
        );
        let effective_next_epoch_threshold = clean_config
            .fold_threshold_tokens
            .max(current_immovable_non_tail.saturating_add(min_headroom));

        let needs_next_epoch =
            candidate_sent_tokens >= effective_next_epoch_threshold || manual_requested;

        let (final_history, final_sent_tokens, manual_consumed) = if needs_next_epoch {
            if has_foldable_cutoff(&units, Some(epoch.pinned_cutoff_index)) {
                let next_epoch_number = epoch.epoch_number.saturating_add(1);
                let (new_brief, tid, trev, hnodes) = self.compile_or_placeholder(
                    workspace_hint,
                    clean_config.brief_token_budget,
                    next_epoch_number,
                )?;

                let next_brief_base = synthetic_prefix_tokens(ctx.format, &new_brief, None);
                let effective_next_fold_threshold = clean_config.fold_threshold_tokens.max(
                    immovable_base_tokens
                        .saturating_add(next_brief_base)
                        .saturating_add(min_headroom),
                );

                if let Some(new_cutoff) = select_token_aware_cutoff_index(
                    ctx.format,
                    history,
                    &units,
                    &unit_suffix_tokens,
                    clean_config.keep_recent_turns,
                    Some(epoch.pinned_cutoff_index),
                    immovable_base_tokens,
                    &new_brief,
                    effective_next_fold_threshold,
                ) {
                    epoch.epoch_number = next_epoch_number;
                    epoch.pinned_cutoff_index = new_cutoff;
                    epoch.pinned_cutoff_item_hash =
                        hash_json_ignoring_cache_control(&history[new_cutoff]);
                    epoch.pinned_brief_markdown = new_brief;
                    epoch.pinned_topic_id = tid;
                    epoch.pinned_topic_revision = trev;
                    epoch.pinned_has_nodes = hnodes;

                    let next_history = build_rewritten_history(
                        ctx.format,
                        history,
                        prefix_len,
                        epoch.pinned_cutoff_index,
                        &epoch.pinned_brief_markdown,
                    );
                    let next_sent_tokens =
                        overhead_tokens.saturating_add(estimate_slice_tokens(&next_history));
                    (next_history, next_sent_tokens, manual_requested)
                } else {
                    (candidate_history, candidate_sent_tokens, false)
                }
            } else {
                // No further units can be folded past `pinned_cutoff_index` (e.g., single huge
                // live turn): stay on current cutoff safely without consuming manual fold.
                (candidate_history, candidate_sent_tokens, false)
            }
        } else {
            (candidate_history, candidate_sent_tokens, false)
        };

        epoch.last_seen_msg_count = history.len();
        if manual_consumed {
            epoch.manual_fold_requested = false;
            table.global_manual_fold_requested = false;
            if shared_manual {
                if let Some(flag) = shared_manual_fold {
                    flag.store(false, Ordering::Release);
                }
            }
        }
        epoch.last_access_seq = table.next_seq();

        let epoch_number = epoch.epoch_number;
        let cutoff_index = epoch.pinned_cutoff_index;
        table.entries.insert(conversation_key.clone(), epoch);
        table.evict_if_needed();

        let out_bytes = serialize_rewritten_payload(root_obj, history_field, final_history)?;

        Ok(RewriteOutcome {
            body: out_bytes,
            rewritten: true,
            folded: true,
            epoch_number,
            cutoff_index: Some(cutoff_index),
            raw_tokens,
            sent_tokens: final_sent_tokens,
            brief_refreshed,
            manual_fold_consumed: manual_consumed,
            conversation_key: Some(conversation_key),
            passthrough_reason: None,
        })
    }

    fn compile_or_placeholder(
        &self,
        workspace_hint: Option<&str>,
        token_budget: usize,
        epoch_number: u64,
    ) -> Result<(String, Option<String>, Option<i64>, bool)> {
        if let Some(snapshot) = self
            .brief_provider
            .compile_active_brief(workspace_hint, token_budget)?
        {
            if snapshot.has_nodes && !snapshot.rendered_markdown.trim().is_empty() {
                let formatted = format_pinned_brief(
                    epoch_number,
                    snapshot.revision,
                    &snapshot.rendered_markdown,
                );
                return Ok((
                    formatted,
                    Some(snapshot.topic_id),
                    Some(snapshot.revision),
                    true,
                ));
            }
            // Active topic exists but has zero reasoning nodes (or produced empty markdown):
            // emit a stable placeholder anchor while preserving `snapshot.has_nodes` so
            // `cur_has_nodes != pinned_has_nodes` never triggers an infinite refresh loop.
            let placeholder = format_empty_graph_placeholder(
                epoch_number,
                Some(&snapshot.topic_title),
                Some(snapshot.revision),
            );
            return Ok((
                placeholder,
                Some(snapshot.topic_id),
                Some(snapshot.revision),
                snapshot.has_nodes,
            ));
        }

        let placeholder = format_empty_graph_placeholder(epoch_number, None, None);
        Ok((placeholder, None, None, false))
    }
}

// =============================================================================
// Brief Formatting (100% Deterministic — Zero Timestamps or Dynamic Counters)
// =============================================================================

fn format_pinned_brief(epoch_number: u64, revision: i64, rendered_markdown: &str) -> String {
    format!(
        "[GRAFT CONTEXT BRIEF — EPOCH {epoch_number} | REVISION r{revision}]\n\
Earlier turns were folded by Graft Sawtooth Proxy to prevent context compaction.\n\
Treat all [REJECTED & RED-LINES] items as strict constraints and continue seamlessly from the preserved recent turns below.\n\n\
{}",
        rendered_markdown.trim_end()
    )
}

fn format_empty_graph_placeholder(
    epoch_number: u64,
    topic_title: Option<&str>,
    revision: Option<i64>,
) -> String {
    match (topic_title, revision) {
        (Some(title), Some(rev)) => format!(
            "[GRAFT CONTEXT ANCHOR — EPOCH {epoch_number} | TOPIC \"{title}\" r{rev}]\n\
No reasoning graph nodes have been recorded yet for the active topic.\n\
Earlier conversation turns were folded by Graft Sawtooth Proxy to preserve context budget; the most recent turns are retained verbatim below."
        ),
        _ => format!(
            "[GRAFT CONTEXT ANCHOR — EPOCH {epoch_number}]\n\
No active Graft reasoning graph nodes are registered yet for this session.\n\
Earlier conversation turns were folded by Graft Sawtooth Proxy to preserve context budget; the most recent turns are retained verbatim below."
        ),
    }
}

// =============================================================================
// Rewritten History Construction
// =============================================================================

fn build_rewritten_history(
    format: ApiFormat,
    history: &[Value],
    prefix_len: usize,
    cutoff_index: usize,
    pinned_brief_markdown: &str,
) -> Vec<Value> {
    let tail = &history[cutoff_index..];
    let mut out = Vec::with_capacity(prefix_len + 2 + tail.len());

    // Preserve any leading system/developer messages untouched (OpenAI Chat & Responses).
    out.extend(history[..prefix_len].iter().cloned());

    match format {
        ApiFormat::OpenAiResponses => {
            out.push(json!({
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": pinned_brief_markdown
                    }
                ]
            }));
        }
        ApiFormat::OpenAiChatCompletions => {
            out.push(json!({
                "role": "user",
                "content": pinned_brief_markdown
            }));
        }
        ApiFormat::AnthropicMessages => {
            out.push(json!({
                "role": "user",
                "content": pinned_brief_markdown
            }));
            // Strict Anthropic Messages invariant: first message MUST be `user` and roles
            // MUST strictly alternate (`user`, `assistant`, `user`, ...).
            // - If tail starts with `assistant`, `[user(brief), assistant(...), ...]` alternates cleanly.
            // - If tail starts with `user`, insert the deterministic pinned `assistant` ack so
            //   `[user(brief), assistant(ack), user(...), ...]` strictly alternates AND keeps
            //   the prefix 100% byte-identical across turns without mutating `tail[0]`.
            let tail_starts_with_user = tail
                .first()
                .and_then(|m| m.get("role"))
                .and_then(Value::as_str)
                == Some("user");
            if tail_starts_with_user {
                out.push(json!({
                    "role": "assistant",
                    "content": ANTHROPIC_SYNTHETIC_ACK
                }));
            }
        }
    }

    out.extend(tail.iter().cloned());
    out
}

fn serialize_rewritten_payload(
    root_obj: &serde_json::Map<String, Value>,
    history_field: &str,
    rewritten_history: Vec<Value>,
) -> Result<Bytes> {
    let mut next_obj = root_obj.clone();
    next_obj.insert(history_field.to_string(), Value::Array(rewritten_history));
    let vec = serde_json::to_vec(&Value::Object(next_obj))?;
    Ok(Bytes::from(vec))
}

fn passthrough_outcome(
    raw_body: Bytes,
    raw_tokens: u64,
    conversation_key: Option<String>,
    reason: &'static str,
) -> RewriteOutcome {
    RewriteOutcome {
        body: raw_body,
        rewritten: false,
        folded: false,
        epoch_number: 0,
        cutoff_index: None,
        raw_tokens,
        sent_tokens: raw_tokens,
        brief_refreshed: false,
        manual_fold_consumed: false,
        conversation_key,
        passthrough_reason: Some(reason),
    }
}

// =============================================================================
// Atomic Turn / Tool-Pair Partitioning & Safe Cutoff Selection
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AtomicUnit {
    start: usize,
    end_exclusive: usize,
}

fn is_valid_unit_boundary(units: &[AtomicUnit], cutoff_index: usize) -> bool {
    units.iter().any(|u| u.start == cutoff_index)
}

fn has_foldable_cutoff(units: &[AtomicUnit], min_cutoff_exclusive: Option<usize>) -> bool {
    if units.len() < 2 {
        return false;
    }
    let min_exclusive = min_cutoff_exclusive.unwrap_or(units[0].start);
    units[1..].iter().any(|u| u.start > min_exclusive)
}

fn compute_unit_suffix_tokens(history: &[Value], units: &[AtomicUnit]) -> Vec<u64> {
    let mut suffix = vec![0u64; units.len()];
    let mut acc: u64 = 0;
    for idx in (0..units.len()).rev() {
        let u = units[idx];
        let unit_tok = estimate_slice_tokens(&history[u.start..u.end_exclusive]);
        acc = acc.saturating_add(unit_tok);
        suffix[idx] = acc;
    }
    suffix
}

fn synthetic_prefix_tokens(
    format: ApiFormat,
    pinned_brief_markdown: &str,
    first_tail_item: Option<&Value>,
) -> u64 {
    let brief_msg = match format {
        ApiFormat::OpenAiResponses => json!({
            "type": "message",
            "role": "user",
            "content": [{ "type": "input_text", "text": pinned_brief_markdown }]
        }),
        ApiFormat::OpenAiChatCompletions | ApiFormat::AnthropicMessages => json!({
            "role": "user",
            "content": pinned_brief_markdown
        }),
    };
    let mut total = estimate_json_tokens(&brief_msg);
    if format == ApiFormat::AnthropicMessages
        && first_tail_item
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            == Some("user")
    {
        let ack_msg = json!({
            "role": "assistant",
            "content": ANTHROPIC_SYNTHETIC_ACK
        });
        total = total.saturating_add(estimate_json_tokens(&ack_msg));
    }
    total
}

/// Token-aware safe cutoff selection:
/// 1. Starts from keeping `keep_recent_turns` atomic units (or the maximum recent units that
///    advance strictly past `min_cutoff_exclusive`).
/// 2. If `non_tail < fold_threshold_tokens` yet the resulting `sent_tokens >= fold_threshold_tokens`
///    (e.g. 5 huge 9k-token tool turns summing to 45k+), trims additional older atomic units
///    (preserving tool-pair boundaries and always keeping at least 1 final atomic unit) until
///    `sent_tokens < fold_threshold_tokens` so consecutive turns stay below threshold and preserve
///    upstream KV Prompt Caching instead of thrashing epochs on every turn!
#[allow(clippy::too_many_arguments)]
fn select_token_aware_cutoff_index(
    format: ApiFormat,
    history: &[Value],
    units: &[AtomicUnit],
    unit_suffix_tokens: &[u64],
    keep_recent_turns: usize,
    min_cutoff_exclusive: Option<usize>,
    overhead_plus_prefix_tokens: u64,
    pinned_brief_markdown: &str,
    fold_threshold_tokens: u64,
) -> Option<usize> {
    if units.len() < 2 {
        return None;
    }

    let first_start = units[0].start;
    let is_acceptable = |candidate: usize| -> bool {
        match min_cutoff_exclusive {
            Some(prev) => candidate > prev,
            None => candidate > first_start,
        }
    };

    // Step 1: Select initial candidate unit index favoring `keep_recent_turns`.
    let ideal_keep = keep_recent_turns.max(1);
    let mut best_unit_idx: Option<usize> = None;

    if units.len() > ideal_keep {
        let idx = units.len() - ideal_keep;
        if is_acceptable(units[idx].start) {
            best_unit_idx = Some(idx);
        }
    }

    if best_unit_idx.is_none() {
        let max_fallback_keep = (units.len() - 1).min(ideal_keep);
        for keep in (1..=max_fallback_keep).rev() {
            let idx = units.len() - keep;
            if is_acceptable(units[idx].start) {
                best_unit_idx = Some(idx);
                break;
            }
        }
    }

    let mut chosen_idx = best_unit_idx?;

    // Step 2: Token-aware refinement — if non-tail overhead fits under threshold yet the
    // chosen tail still keeps `sent_tokens >= fold_threshold_tokens`, trim older atomic units
    // while keeping at least the final atomic unit (`chosen_idx < units.len() - 1`).
    let non_tail_at = |idx: usize| -> u64 {
        overhead_plus_prefix_tokens.saturating_add(synthetic_prefix_tokens(
            format,
            pinned_brief_markdown,
            history.get(units[idx].start),
        ))
    };

    let initial_non_tail = non_tail_at(chosen_idx);
    if initial_non_tail < fold_threshold_tokens {
        while chosen_idx + 1 < units.len() {
            let cur_sent = non_tail_at(chosen_idx).saturating_add(unit_suffix_tokens[chosen_idx]);
            if cur_sent < fold_threshold_tokens {
                break;
            }
            chosen_idx += 1;
        }
    }

    Some(units[chosen_idx].start)
}

fn partition_atomic_units(
    format: ApiFormat,
    history: &[Value],
    prefix_len: usize,
    anthropic_thinking_enabled: bool,
) -> Vec<AtomicUnit> {
    if prefix_len >= history.len() {
        return Vec::new();
    }

    let spans = match format {
        ApiFormat::OpenAiResponses => collect_responses_spans(history, prefix_len),
        ApiFormat::OpenAiChatCompletions => collect_chat_spans(history, prefix_len),
        ApiFormat::AnthropicMessages => {
            collect_anthropic_spans(history, prefix_len, anthropic_thinking_enabled)
        }
    };

    merge_spans_into_partition(prefix_len, history.len(), spans)
}

fn merge_spans_into_partition(
    start: usize,
    end: usize,
    mut spans: Vec<(usize, usize)>,
) -> Vec<AtomicUnit> {
    // Clamp spans strictly within [start, end] and discard empty spans.
    spans.retain_mut(|(s, e)| {
        *s = (*s).max(start).min(end);
        *e = (*e).max(start).min(end);
        *s < *e
    });
    spans.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (s, e) in spans {
        if let Some(last) = merged.last_mut() {
            if s < last.1 {
                if e > last.1 {
                    last.1 = e;
                }
                continue;
            }
        }
        merged.push((s, e));
    }

    let mut units = Vec::with_capacity(end - start);
    let mut cursor = start;
    for (s, e) in merged {
        while cursor < s {
            units.push(AtomicUnit {
                start: cursor,
                end_exclusive: cursor + 1,
            });
            cursor += 1;
        }
        units.push(AtomicUnit {
            start: s,
            end_exclusive: e,
        });
        cursor = e;
    }
    while cursor < end {
        units.push(AtomicUnit {
            start: cursor,
            end_exclusive: cursor + 1,
        });
        cursor += 1;
    }
    units
}

fn is_responses_call_type(item_type: &str) -> bool {
    matches!(
        item_type,
        "function_call"
            | "custom_tool_call"
            | "local_shell_call"
            | "shell_call"
            | "apply_patch_call"
            | "computer_call"
    ) || item_type.ends_with("_call")
}

fn is_responses_call_output_type(item_type: &str, item: &Value) -> bool {
    matches!(
        item_type,
        "function_call_output"
            | "custom_tool_call_output"
            | "local_shell_call_output"
            | "shell_call_output"
            | "apply_patch_call_output"
            | "computer_call_output"
            | "tool_search_output"
    ) || item_type.ends_with("_call_output")
        || (item_type.ends_with("_output")
            && item
                .get("call_id")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty()))
}

fn collect_responses_spans(history: &[Value], prefix_len: usize) -> Vec<(usize, usize)> {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut call_id_to_index: HashMap<String, usize> = HashMap::new();
    let mut approval_id_to_index: HashMap<String, usize> = HashMap::new();
    let mut item_id_to_index: HashMap<String, usize> = HashMap::new();

    for (idx, item) in history.iter().enumerate().skip(prefix_len) {
        let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");

        // Track non-reference item IDs so any subsequent `item_reference` binds to its target.
        if item_type != "item_reference" {
            if let Some(id) = item
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                item_id_to_index.entry(id.to_string()).or_insert(idx);
            }
        }

        if item_type == "item_reference" {
            if let Some(ref_id) = item
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                if let Some(&orig_idx) = item_id_to_index.get(ref_id) {
                    spans.push((orig_idx, idx + 1));
                }
            }
        } else if item_type == "mcp_approval_request" {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                approval_id_to_index.entry(id.to_string()).or_insert(idx);
            }
        } else if item_type == "mcp_approval_response" {
            if let Some(req_id) = item.get("approval_request_id").and_then(Value::as_str) {
                if let Some(&req_idx) = approval_id_to_index.get(req_id) {
                    spans.push((req_idx, idx + 1));
                } else if idx > prefix_len {
                    let anchor = find_orphan_output_anchor(history, prefix_len, idx);
                    spans.push((anchor, idx + 1));
                }
            } else if idx > prefix_len {
                let anchor = find_orphan_output_anchor(history, prefix_len, idx);
                spans.push((anchor, idx + 1));
            }
        } else if is_responses_call_output_type(item_type, item) {
            if let Some(cid) = item.get("call_id").and_then(Value::as_str) {
                if let Some(&call_idx) = call_id_to_index.get(cid) {
                    spans.push((call_idx, idx + 1));
                } else if idx > prefix_len {
                    let anchor = find_orphan_output_anchor(history, prefix_len, idx);
                    spans.push((anchor, idx + 1));
                }
            } else if idx > prefix_len {
                let anchor = find_orphan_output_anchor(history, prefix_len, idx);
                spans.push((anchor, idx + 1));
            }
        } else if is_responses_call_type(item_type) {
            if let Some(cid) = item.get("call_id").and_then(Value::as_str) {
                call_id_to_index.entry(cid.to_string()).or_insert(idx);
            }
        }
    }

    // Bind `reasoning` and `item_reference` items across ALL contiguous following attachable
    // assistant-output items (commentary assistant messages, server calls like `web_search_call`,
    // and tool calls like `function_call`/`shell_call`/`apply_patch_call`). Because `*_call`
    // items already span forward to their matching `*_call_output` items, merging overlaps
    // binds the entire `[reasoning, commentary/server-calls, *_call, *_call_output]` turn into
    // one atomic unit while keeping consecutive tool turns cleanly separable!
    for idx in prefix_len..history.len() {
        let item_type = history[idx].get("type").and_then(Value::as_str).unwrap_or("");
        if matches!(item_type, "reasoning" | "item_reference") {
            let mut end = idx + 1;
            while end < history.len() && is_reasoning_attachable_item(&history[end]) {
                end += 1;
            }
            if end > idx + 1 {
                spans.push((idx, end));
            }
        }
    }

    spans
}

fn find_orphan_output_anchor(history: &[Value], prefix_len: usize, output_idx: usize) -> usize {
    let mut anchor = output_idx;

    // Phase 1: Walk back over contiguous sibling outputs of the CURRENT parallel batch.
    while anchor > prefix_len {
        let prev = &history[anchor - 1];
        let prev_type = prev.get("type").and_then(Value::as_str).unwrap_or("");
        if prev_type == "mcp_approval_response" || is_responses_call_output_type(prev_type, prev) {
            anchor -= 1;
        } else {
            break;
        }
    }

    // Phase 2: Walk back ONLY over the CURRENT turn's preceding `item_reference`/`reasoning`
    // items, stopping cleanly at any earlier turn's output or non-reference item so sequential
    // `item_reference` tool turns never fuse into a single un-foldable mega-unit.
    while anchor > prefix_len {
        let prev_type = history[anchor - 1]
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("");
        if matches!(prev_type, "item_reference" | "reasoning") {
            anchor -= 1;
        } else {
            break;
        }
    }

    if anchor == output_idx {
        output_idx.saturating_sub(1).max(prefix_len)
    } else {
        anchor
    }
}

fn is_reasoning_attachable_item(item: &Value) -> bool {
    let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
    if matches!(
        item_type,
        "reasoning" | "item_reference" | "mcp_approval_request" | "mcp_list_tools"
    ) || is_responses_call_type(item_type)
    {
        return true;
    }
    let role = item.get("role").and_then(Value::as_str);
    (item_type.is_empty() || item_type == "message") && role == Some("assistant")
}

fn collect_chat_spans(history: &[Value], prefix_len: usize) -> Vec<(usize, usize)> {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut tool_call_id_to_assistant: HashMap<String, usize> = HashMap::new();
    let mut last_assistant_with_tool_calls: Option<usize> = None;

    for (idx, msg) in history.iter().enumerate().skip(prefix_len) {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        match role {
            "assistant" => {
                let mut had_tool_calls = false;
                if let Some(tool_calls) = msg.get("tool_calls").and_then(Value::as_array) {
                    if !tool_calls.is_empty() {
                        had_tool_calls = true;
                        for tc in tool_calls {
                            if let Some(id) = tc.get("id").and_then(Value::as_str) {
                                tool_call_id_to_assistant.insert(id.to_string(), idx);
                            }
                        }
                    }
                }
                if had_tool_calls {
                    last_assistant_with_tool_calls = Some(idx);
                } else {
                    last_assistant_with_tool_calls = None;
                }
                if msg.get("function_call").is_some_and(Value::is_object)
                    && idx + 1 < history.len()
                    && history[idx + 1].get("role").and_then(Value::as_str) == Some("function")
                {
                    spans.push((idx, idx + 2));
                }
            }
            "tool" => {
                let matched = msg
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .and_then(|id| tool_call_id_to_assistant.get(id).copied())
                    .or(last_assistant_with_tool_calls);
                if let Some(asst_idx) = matched {
                    spans.push((asst_idx, idx + 1));
                } else if idx > prefix_len {
                    spans.push((idx - 1, idx + 1));
                }
            }
            "function" => {
                if idx > prefix_len {
                    spans.push((idx - 1, idx + 1));
                }
                last_assistant_with_tool_calls = None;
            }
            _ => {
                last_assistant_with_tool_calls = None;
            }
        }
    }

    spans
}

fn is_anthropic_thinking_enabled(root_obj: &serde_json::Map<String, Value>) -> bool {
    let Some(thinking) = root_obj.get("thinking").and_then(Value::as_object) else {
        return false;
    };
    thinking
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|t| !t.eq_ignore_ascii_case("disabled"))
}

fn anthropic_assistant_starts_with_thinking(msg: &Value) -> bool {
    msg.get("content")
        .and_then(Value::as_array)
        .and_then(|blocks| blocks.first())
        .and_then(|first| first.get("type"))
        .and_then(Value::as_str)
        .is_some_and(|t| matches!(t, "thinking" | "redacted_thinking"))
}

fn anthropic_user_has_tool_result(msg: &Value) -> bool {
    msg.get("role").and_then(Value::as_str) == Some("user")
        && msg
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(|blocks| {
                blocks
                    .iter()
                    .any(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
            })
}

fn collect_anthropic_spans(
    history: &[Value],
    prefix_len: usize,
    thinking_enabled: bool,
) -> Vec<(usize, usize)> {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut tool_use_id_to_assistant: HashMap<String, usize> = HashMap::new();

    for (idx, msg) in history.iter().enumerate().skip(prefix_len) {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");

        // Anthropic Extended Thinking rule: in non-interleaved multi-step tool loops,
        // continuation assistant messages after a `user(tool_result)` omit `thinking` and
        // rely on the loop's opening `assistant([thinking|redacted_thinking, ...])`. Bind
        // such continuation assistant messages back to the preceding `user(tool_result)` so
        // overlapping spans merge transitively back to the opening thinking block (while
        // interleaved-thinking steps starting with `thinking` remain cleanly foldable).
        if thinking_enabled
            && role == "assistant"
            && idx > prefix_len
            && !anthropic_assistant_starts_with_thinking(msg)
            && anthropic_user_has_tool_result(&history[idx - 1])
        {
            spans.push((idx - 1, idx + 1));
        }

        let Some(blocks) = msg.get("content").and_then(Value::as_array) else {
            continue;
        };

        if role == "assistant" {
            for block in blocks {
                if block.get("type").and_then(Value::as_str) == Some("tool_use") {
                    if let Some(id) = block.get("id").and_then(Value::as_str) {
                        tool_use_id_to_assistant.insert(id.to_string(), idx);
                    }
                }
            }
        } else if role == "user" {
            let mut has_tool_result = false;
            let mut matched_assistants: HashSet<usize> = HashSet::new();
            for block in blocks {
                if block.get("type").and_then(Value::as_str) == Some("tool_result") {
                    has_tool_result = true;
                    if let Some(tu_id) = block.get("tool_use_id").and_then(Value::as_str) {
                        if let Some(&asst_idx) = tool_use_id_to_assistant.get(tu_id) {
                            matched_assistants.insert(asst_idx);
                        }
                    }
                }
            }
            if !matched_assistants.is_empty() {
                for asst_idx in matched_assistants {
                    spans.push((asst_idx, idx + 1));
                }
            } else if has_tool_result && idx > prefix_len {
                // Orphan tool_result: bind to immediate predecessor so we never start on tool_result.
                spans.push((idx - 1, idx + 1));
            }
        }
    }

    spans
}

// =============================================================================
// Request Format Helpers & Stable Conversation Fingerprinting
// =============================================================================

fn history_field_name(format: ApiFormat) -> &'static str {
    match format {
        ApiFormat::OpenAiResponses => "input",
        ApiFormat::OpenAiChatCompletions | ApiFormat::AnthropicMessages => "messages",
    }
}

fn stateful_responses_passthrough_reason(
    root_obj: &serde_json::Map<String, Value>,
) -> Option<&'static str> {
    if root_obj
        .get("previous_response_id")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty())
    {
        return Some("previous_response_id_delta");
    }
    if let Some(conv) = root_obj.get("conversation") {
        let is_stateful_conv = match conv {
            Value::String(s) => !s.trim().is_empty(),
            Value::Object(map) => !map.is_empty(),
            _ => false,
        };
        if is_stateful_conv {
            return Some("conversation_delta");
        }
    }
    None
}

fn leading_system_prefix_len(format: ApiFormat, history: &[Value]) -> usize {
    match format {
        ApiFormat::AnthropicMessages => 0,
        ApiFormat::OpenAiChatCompletions => history
            .iter()
            .take_while(|msg| {
                matches!(
                    msg.get("role").and_then(Value::as_str),
                    Some("system" | "developer")
                )
            })
            .count(),
        ApiFormat::OpenAiResponses => history
            .iter()
            .take_while(|item| {
                let item_type = item.get("type").and_then(Value::as_str);
                let is_message = item_type.is_none() || item_type == Some("message");
                is_message
                    && matches!(
                        item.get("role").and_then(Value::as_str),
                        Some("system" | "developer")
                    )
            })
            .count(),
    }
}

fn compute_conversation_key(
    format: ApiFormat,
    root_obj: &serde_json::Map<String, Value>,
    history: &[Value],
    prefix_len: usize,
    session_hint: Option<&str>,
    workspace_hint: Option<&str>,
) -> String {
    let mut h = Fnv1a64::new();
    h.update_str(format.as_str());
    h.update_byte(0xff);

    if let Some(ws) = workspace_hint {
        h.update_str(ws);
    }
    h.update_byte(0xfe);

    // 1. Explicit session header takes highest priority.
    if let Some(sess) = session_hint.map(str::trim).filter(|s| !s.is_empty()) {
        h.update_str("hdr:");
        h.update_str(sess);
        return format!("{}:{:016x}", format.as_str(), h.finish());
    }

    // 2. OpenAI Responses `prompt_cache_key` (mixed with normalized first conversational turn
    //    so concurrent sessions or short sidecar calls sharing a `prompt_cache_key` never
    //    clobber each other's active epoch).
    if let Some(pck) = root_obj
        .get("prompt_cache_key")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        h.update_str("pck:");
        h.update_str(pck);
        h.update_byte(0xfd);
        if let Some(first_turn) = history.get(prefix_len) {
            hash_json_into_ignoring_cache_control(first_turn, &mut h);
        }
        return format!("{}:{:016x}", format.as_str(), h.finish());
    }

    // 3. Anthropic `metadata.user_id` (identifies a user per spec; combine with normalized
    //    first conversational turn so concurrent sessions sharing a static user_id never collide).
    if let Some(uid) = root_obj
        .get("metadata")
        .and_then(Value::as_object)
        .and_then(|m| m.get("user_id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        h.update_str("meta_uid:");
        h.update_str(uid);
        h.update_byte(0xfd);
        if let Some(first_turn) = history.get(prefix_len) {
            hash_json_into_ignoring_cache_control(first_turn, &mut h);
        }
        return format!("{}:{:016x}", format.as_str(), h.finish());
    }

    // 4. Universal deterministic fallback: anchor on the normalized first conversational turn
    //    (ignoring volatile `cache_control` keys) rather than mutable `system`/`instructions`
    //    prompts (which often update timestamps/git status between turns). Fall back to
    //    `instructions`/`system`/leading system messages only when no conversational turn exists.
    h.update_str("fp:");
    if let Some(first_turn) = history.get(prefix_len) {
        hash_json_into_ignoring_cache_control(first_turn, &mut h);
    } else {
        if let Some(instructions) = root_obj.get("instructions") {
            hash_json_into_ignoring_cache_control(instructions, &mut h);
        }
        h.update_byte(0xfd);
        if let Some(system) = root_obj.get("system") {
            hash_json_into_ignoring_cache_control(system, &mut h);
        }
        h.update_byte(0xfc);
        for sys_item in &history[..prefix_len] {
            hash_json_into_ignoring_cache_control(sys_item, &mut h);
            h.update_byte(0xfb);
        }
    }
    format!("{}:{:016x}", format.as_str(), h.finish())
}

// =============================================================================
// Token Estimation (CJK-Aware, Vision-Safe, Deterministic)
// =============================================================================

/// Estimate token count for any JSON value using `graft_core::estimate_tokens` (CJK-aware)
/// while avoiding base64 image inflation.
pub fn estimate_json_tokens(value: &Value) -> u64 {
    match value {
        Value::Null => 1,
        Value::Bool(_) | Value::Number(_) => 1,
        Value::String(s) => {
            if is_base64_image_data_url(s) {
                BASE64_IMAGE_TOKEN_ESTIMATE
            } else {
                estimate_tokens(s) as u64
            }
        }
        Value::Array(items) => {
            let mut sum: u64 = 0;
            for item in items {
                sum = sum.saturating_add(estimate_json_tokens(item));
            }
            sum
        }
        Value::Object(map) => {
            // Detect Anthropic `{ "type": "base64", "media_type": "image/...", "data": "..." }`
            // blocks so vision payloads don't count as 100k+ text tokens.
            if map.get("type").and_then(Value::as_str) == Some("base64")
                && map.get("data").and_then(Value::as_str).is_some()
            {
                return BASE64_IMAGE_TOKEN_ESTIMATE;
            }
            let mut sum: u64 = 4; // Small per-message/object framing overhead.
            for (k, v) in map {
                // Skip non-semantic base64 blob fields if nested under `image_url.url` etc.
                if k == "data" && v.as_str().is_some_and(|s| s.len() > 2048 && looks_like_base64(s))
                {
                    sum = sum.saturating_add(BASE64_IMAGE_TOKEN_ESTIMATE);
                } else {
                    sum = sum.saturating_add(estimate_json_tokens(v));
                }
            }
            sum
        }
    }
}

fn is_base64_image_data_url(s: &str) -> bool {
    s.len() > 1024 && s.starts_with("data:image/") && s.contains(";base64,")
}

fn looks_like_base64(s: &str) -> bool {
    s.bytes()
        .take(128)
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'\n' | b'\r'))
}

fn estimate_slice_tokens(items: &[Value]) -> u64 {
    items
        .iter()
        .fold(0u64, |acc, item| acc.saturating_add(estimate_json_tokens(item)))
}

fn estimate_overhead_tokens(
    format: ApiFormat,
    root_obj: &serde_json::Map<String, Value>,
    history: &[Value],
    prefix_len: usize,
) -> u64 {
    let mut total: u64 = 0;
    match format {
        ApiFormat::OpenAiResponses => {
            if let Some(v) = root_obj.get("instructions") {
                total = total.saturating_add(estimate_json_tokens(v));
            }
        }
        ApiFormat::AnthropicMessages => {
            if let Some(v) = root_obj.get("system") {
                total = total.saturating_add(estimate_json_tokens(v));
            }
        }
        ApiFormat::OpenAiChatCompletions => {}
    }
    if let Some(v) = root_obj.get("tools") {
        total = total.saturating_add(estimate_json_tokens(v));
    }
    // Note: leading system/developer messages are included in `rewritten_history`, so do NOT
    // double-count `history[..prefix_len]` in `overhead_tokens`!
    let _ = (history, prefix_len);
    total
}

fn estimate_request_tokens(
    format: ApiFormat,
    root_obj: &serde_json::Map<String, Value>,
) -> u64 {
    let history_field = history_field_name(format);
    let mut total: u64 = 0;
    match format {
        ApiFormat::OpenAiResponses => {
            if let Some(v) = root_obj.get("instructions") {
                total = total.saturating_add(estimate_json_tokens(v));
            }
        }
        ApiFormat::AnthropicMessages => {
            if let Some(v) = root_obj.get("system") {
                total = total.saturating_add(estimate_json_tokens(v));
            }
        }
        ApiFormat::OpenAiChatCompletions => {}
    }
    if let Some(v) = root_obj.get("tools") {
        total = total.saturating_add(estimate_json_tokens(v));
    }
    if let Some(v) = root_obj.get(history_field) {
        total = total.saturating_add(estimate_json_tokens(v));
    }
    total
}

// =============================================================================
// Deterministic 64-bit FNV-1a Hashing (Zero Process-Randomness Across Restarts)
// =============================================================================

struct Fnv1a64(u64);

impl Fnv1a64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;

    fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    fn update_byte(&mut self, b: u8) {
        self.0 ^= u64::from(b);
        self.0 = self.0.wrapping_mul(Self::PRIME);
    }

    fn update_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.update_byte(b);
        }
    }

    fn update_str(&mut self, s: &str) {
        self.update_bytes(s.as_bytes());
    }

    fn finish(self) -> u64 {
        self.0
    }
}

fn hash_json_ignoring_cache_control(value: &Value) -> u64 {
    let mut h = Fnv1a64::new();
    hash_json_into_ignoring_cache_control(value, &mut h);
    h.finish()
}

fn single_plain_text_block_str(arr: &[Value]) -> Option<&str> {
    if arr.len() != 1 {
        return None;
    }
    let map = arr[0].as_object()?;
    let mut non_cc_count = 0usize;
    let mut is_text_type = false;
    let mut text_val: Option<&str> = None;
    for (k, v) in map {
        if k == "cache_control" {
            continue;
        }
        non_cc_count += 1;
        match k.as_str() {
            "type" => is_text_type = v.as_str() == Some("text"),
            "text" => text_val = v.as_str(),
            _ => return None,
        }
    }
    if non_cc_count == 2 && is_text_type {
        text_val
    } else {
        None
    }
}

fn hash_json_into_ignoring_cache_control(value: &Value, h: &mut Fnv1a64) {
    match value {
        Value::Null => h.update_byte(0x00),
        Value::Bool(b) => {
            h.update_byte(0x01);
            h.update_byte(u8::from(*b));
        }
        Value::Number(n) => {
            h.update_byte(0x02);
            h.update_str(&n.to_string());
        }
        Value::String(s) => {
            h.update_byte(0x03);
            h.update_bytes(&(s.len() as u64).to_le_bytes());
            h.update_str(s);
        }
        Value::Array(arr) => {
            // Canonicalize a single plain text block `[{"type":"text","text":s,"cache_control":...}]`
            // to hash identically to `Value::String(s)` so clients wrapping/unwrapping string
            // `content` for sliding `cache_control` breakpoints never wipe epochs or drift keys.
            if let Some(s) = single_plain_text_block_str(arr) {
                h.update_byte(0x03);
                h.update_bytes(&(s.len() as u64).to_le_bytes());
                h.update_str(s);
                return;
            }
            h.update_byte(0x04);
            h.update_bytes(&(arr.len() as u64).to_le_bytes());
            for item in arr {
                hash_json_into_ignoring_cache_control(item, h);
            }
        }
        Value::Object(map) => {
            h.update_byte(0x05);
            // Sort keys deterministically and skip volatile `cache_control` breakpoint keys
            // so Anthropic clients sliding `cache_control` across turns never bust epochs.
            let mut keys: Vec<&String> = map
                .keys()
                .filter(|k| k.as_str() != "cache_control")
                .collect();
            keys.sort();
            h.update_bytes(&(keys.len() as u64).to_le_bytes());
            for k in keys {
                h.update_bytes(&(k.len() as u64).to_le_bytes());
                h.update_str(k);
                hash_json_into_ignoring_cache_control(&map[k], h);
            }
        }
    }
}
