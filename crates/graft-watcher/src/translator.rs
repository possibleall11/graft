//! Batch display-layer translation for Graft reasoning graphs.
//!
//! Translates untranslated or hash-stale topic nodes (plus visible workspace global
//! red-lines) into a target display language and writes results exclusively into
//! `graft-core`'s `node_translations` cache.
//!
//! Guarantees:
//! - **Zero canonical mutation**: NEVER modifies the `nodes` table (100% respects
//!   Human Authority Lock and keeps canonical source text intact for `原/译` toggling,
//!   FTS5 red-line matching, and deterministic brief compilation).
//! - **Content-hash freshness**: persists each node's exact `translation_source_hash()`
//!   so subsequent node edits automatically invalidate stale translations.
//! - **Zero duplicated backend logic**: reuses [`Distiller::invoke_prompt`] across all
//!   configured providers (`GeminiCli`, `AgyCli`, `OpenAiCompatible`, `Gemini`, `Ollama`)
//!   with `INTERNAL_DISTILL_SENTINEL`, per-invocation `0700` sandboxes, timeouts, and
//!   O(N) CLI envelope unwrapping.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use graft_core::{normalize_lang_code, GraftStore, Node, UpsertNodeTranslationInput};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tracing::warn;

use crate::distiller::{
    describe_display_language, extract_markdown_fenced_blocks, resolve_display_language,
    truncate_chars, Distiller, MAX_HTTP_RESPONSE_BYTES,
};
use crate::error::{Result, WatcherError};

/// Maximum number of nodes sent in a single batch translation LLM call.
pub const MAX_TRANSLATE_BATCH_NODES: usize = 16;

/// Soft character budget per batch translation chunk (a single oversized node is
/// still sent alone in a 1-node chunk).
pub const MAX_TRANSLATE_BATCH_CHARS: usize = 12_000;

const MAX_BRACE_STACK_DEPTH: usize = 4_096;
const MAX_JSON_CANDIDATES: usize = 64;

/// Summary statistics returned by [`translate_topic_nodes`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranslateStats {
    pub translated: usize,
    pub skipped_already_localized: usize,
    pub skipped_errors: usize,
    pub target_lang: String,
}

#[derive(Debug, Deserialize)]
struct TranslationBatchPayload {
    translations: Vec<TranslatedNodeEntry>,
}

#[derive(Debug, Deserialize)]
struct TranslatedNodeEntry {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    detail: Option<String>,
    #[serde(default)]
    verdict_reason: Option<String>,
}

/// Heuristic script check returning `true` when `text` already matches `normalized_lang`
/// (or is empty / symbol-only) and therefore needs no LLM translation.
///
/// - For `zh-CN` / `zh-TW`: returns `true` when empty/symbol-only, or when containing
///   meaningful CJK characters without a dominant English sentence (no Kana/Hangul/other
///   non-Latin scripts, and either zero Latin words of length >= 3 or `cjk >= 3` with
///   `cjk / (cjk + latin_words_ge3) >= 0.35`).
/// - For `en`: returns `true` when containing zero CJK characters and zero non-Latin
///   alphabetic scripts (Cyrillic, Arabic, Kana, Hangul, etc.), while allowing ASCII,
///   technical symbols, emoji, and Latin Extended characters.
pub fn is_text_already_in_language(text: &str, normalized_lang: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }

    let norm = normalize_lang_code(normalized_lang);
    let lang = if norm.is_empty() {
        normalized_lang.trim()
    } else {
        norm.as_str()
    };

    let mut cjk_chars: usize = 0;
    let mut kana_chars: usize = 0;
    let mut hangul_chars: usize = 0;
    let mut other_non_latin_chars: usize = 0;
    let mut latin_words_ge3: usize = 0;
    let mut current_latin_word_len: usize = 0;

    for ch in trimmed.chars() {
        if ch.is_ascii_alphabetic() || is_latin_extended(ch) {
            current_latin_word_len += 1;
            continue;
        }
        if current_latin_word_len >= 3 {
            latin_words_ge3 += 1;
        }
        current_latin_word_len = 0;

        if is_cjk_ideograph(ch) {
            cjk_chars += 1;
        } else if is_kana(ch) {
            kana_chars += 1;
        } else if is_hangul(ch) {
            hangul_chars += 1;
        } else if ch.is_alphabetic() {
            other_non_latin_chars += 1;
        }
    }
    if current_latin_word_len >= 3 {
        latin_words_ge3 += 1;
    }

    // Pure numbers / punctuation / emoji / 1-2 letter symbol tokens never need translation.
    if cjk_chars == 0
        && kana_chars == 0
        && hangul_chars == 0
        && other_non_latin_chars == 0
        && latin_words_ge3 == 0
    {
        return true;
    }

    match lang {
        "zh-CN" | "zh-TW" => {
            if kana_chars > 0 || hangul_chars > 0 || other_non_latin_chars > 0 {
                return false;
            }
            if latin_words_ge3 == 0 {
                return true;
            }
            cjk_chars >= 3 && (cjk_chars as f64) / ((cjk_chars + latin_words_ge3) as f64) >= 0.35
        }
        "en" => {
            cjk_chars == 0 && kana_chars == 0 && hangul_chars == 0 && other_non_latin_chars == 0
        }
        l if l == "ja" || l.starts_with("ja-") => {
            if hangul_chars > 0 || other_non_latin_chars > 0 {
                return false;
            }
            let jp = kana_chars + cjk_chars;
            kana_chars >= 2 && (latin_words_ge3 == 0 || (jp as f64) / ((jp + latin_words_ge3) as f64) >= 0.35)
        }
        l if l == "ko" || l.starts_with("ko-") => {
            if kana_chars > 0 || other_non_latin_chars > 0 {
                return false;
            }
            hangul_chars >= 2
                && (latin_words_ge3 == 0
                    || (hangul_chars as f64) / ((hangul_chars + latin_words_ge3) as f64) >= 0.35)
        }
        _ => false,
    }
}

fn is_node_already_in_language(node: &Node, normalized_lang: &str) -> bool {
    is_text_already_in_language(&node.title, normalized_lang)
        && is_text_already_in_language(&node.detail, normalized_lang)
        && node
            .verdict_reason
            .as_deref()
            .is_none_or(|r| is_text_already_in_language(r, normalized_lang))
}

fn is_cjk_ideograph(ch: char) -> bool {
    matches!(
        ch,
        '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{20000}'..='\u{2A6DF}'
            | '\u{2A700}'..='\u{2B73F}'
            | '\u{2B740}'..='\u{2B81F}'
            | '\u{2B820}'..='\u{2CEAF}'
            | '\u{2CEB0}'..='\u{2EBEF}'
            | '\u{30000}'..='\u{3134F}'
    )
}

fn is_kana(ch: char) -> bool {
    matches!(
        ch,
        '\u{3040}'..='\u{309F}' | '\u{30A0}'..='\u{30FF}' | '\u{31F0}'..='\u{31FF}'
    )
}

fn is_hangul(ch: char) -> bool {
    matches!(
        ch,
        '\u{1100}'..='\u{11FF}' | '\u{3130}'..='\u{318F}' | '\u{AC00}'..='\u{D7AF}'
    )
}

fn is_latin_extended(ch: char) -> bool {
    matches!(ch, '\u{00C0}'..='\u{024F}' | '\u{1E00}'..='\u{1EFF}')
}

/// Batch-translate all untranslated (or content-hash-stale) reasoning nodes visible in
/// `topic_id` into `target_lang`, persisting display translations strictly into
/// `graft-core`'s `node_translations` cache without ever mutating canonical `nodes`.
pub async fn translate_topic_nodes(
    store: Arc<Mutex<GraftStore>>,
    distiller: &Distiller,
    topic_id: &str,
    target_lang: &str,
) -> Result<TranslateStats> {
    // 1. Fail-fast config validation so callers receive an actionable error immediately.
    let cfg = distiller.config();
    if !cfg.enabled {
        return Err(WatcherError::Config(
            "distiller is disabled; enable a distiller backend before translating topic nodes"
                .to_string(),
        ));
    }
    if !cfg.is_active() {
        let reason = if cfg.provider.is_cli() {
            format!(
                "CLI distiller ({:?}) binary was not found or cli_path is invalid",
                cfg.provider
            )
        } else {
            format!(
                "distiller ({:?}) is not configured (verify base_url, model, and api_key)",
                cfg.provider
            )
        };
        return Err(WatcherError::Config(reason));
    }

    // 2. Resolve target display language and read untranslated / hash-stale nodes off the
    //    Tokio async runtime (resolving locale BEFORE locking SQLite so any one-time OS
    //    locale probe never blocks Tokio worker threads or holds the store mutex).
    let topic_id_owned = topic_id.to_string();
    let target_lang_owned = target_lang.to_string();
    let store_for_read = Arc::clone(&store);
    let (lang, untranslated) = tokio::task::spawn_blocking(move || {
        let lang = resolve_display_language(Some(&target_lang_owned));
        let guard = store_for_read
            .lock()
            .map_err(|e| WatcherError::Sync(format!("store mutex poisoned: {e}")))?;
        let nodes = guard.list_untranslated_nodes_for_topic(&topic_id_owned, &lang)?;
        Ok::<(String, Vec<Node>), WatcherError>((lang, nodes))
    })
    .await
    .map_err(|e| WatcherError::Sync(format!("translation node lookup join error: {e}")))??;

    let mut stats = TranslateStats {
        target_lang: lang.clone(),
        ..TranslateStats::default()
    };

    if untranslated.is_empty() {
        return Ok(stats);
    }

    // 4. Record identity translations for nodes already localized in `&lang` so subsequent
    //    lookups skip them in O(1) without burning LLM calls.
    let mut identity_inputs = Vec::new();
    let mut pending_nodes = Vec::new();
    for node in untranslated {
        if !node.title.trim().is_empty() && is_node_already_in_language(&node, &lang) {
            identity_inputs.push(UpsertNodeTranslationInput {
                node_id: node.id.clone(),
                lang: lang.clone(),
                source_hash: node.translation_source_hash(),
                title: node.title.clone(),
                detail: node.detail.clone(),
                verdict_reason: node.verdict_reason.clone(),
            });
        } else {
            pending_nodes.push(node);
        }
    }

    if !identity_inputs.is_empty() {
        let store_for_identity = Arc::clone(&store);
        let persisted_identity = tokio::task::spawn_blocking(move || {
            let guard = store_for_identity
                .lock()
                .map_err(|e| WatcherError::Sync(format!("store mutex poisoned: {e}")))?;
            Ok::<usize, WatcherError>(guard.upsert_node_translations_batch(identity_inputs)?)
        })
        .await
        .map_err(|e| WatcherError::Sync(format!("identity translation persist join error: {e}")))??;
        stats.skipped_already_localized = persisted_identity;
    }

    if pending_nodes.is_empty() {
        return Ok(stats);
    }

    // 5. Chunk remaining nodes (<= 16 nodes & char-bounded per chunk) and translate via
    //    `Distiller::invoke_prompt` (reusing all CLI & HTTP backends cleanly).
    let chunks = chunk_nodes_for_translation(pending_nodes);
    let system_prompt = build_translation_system_prompt(&lang);
    let mut last_chunk_err: Option<WatcherError> = None;

    for chunk in chunks {
        let user_prompt = build_translation_user_prompt(&lang, &chunk);
        let raw_response = match distiller.invoke_prompt(&system_prompt, &user_prompt).await {
            Ok(resp) => resp,
            Err(err) => {
                warn!(
                    topic_id = %topic_id,
                    lang = %lang,
                    chunk_len = chunk.len(),
                    error = %err,
                    "batch translation provider invocation failed"
                );
                stats.skipped_errors += chunk.len();
                last_chunk_err = Some(err);
                continue;
            }
        };

        let entries = match parse_translation_batch_json(&raw_response) {
            Ok(list) => list,
            Err(err) => {
                warn!(
                    topic_id = %topic_id,
                    lang = %lang,
                    chunk_len = chunk.len(),
                    error = %err,
                    "failed to parse batch translation JSON response"
                );
                stats.skipped_errors += chunk.len();
                last_chunk_err = Some(err);
                continue;
            }
        };

        let chunk_by_id: HashMap<&str, &Node> =
            chunk.iter().map(|n| (n.id.as_str(), n)).collect();
        let mut seen_chunk_ids: HashSet<String> = HashSet::new();
        let mut batch_inputs: Vec<UpsertNodeTranslationInput> = Vec::with_capacity(chunk.len());

        for entry in entries {
            let entry_id = entry.id.as_deref().map(str::trim).unwrap_or("");
            let Some(&source_node) = chunk_by_id.get(entry_id) else {
                stats.skipped_errors += 1;
                warn!(
                    topic_id = %topic_id,
                    returned_id = %entry_id,
                    "translator ignored response entry with unknown/foreign node ID"
                );
                continue;
            };
            if !seen_chunk_ids.insert(source_node.id.clone()) {
                stats.skipped_errors += 1;
                continue;
            }

            let translated_title = entry.title.as_deref().map(str::trim).unwrap_or("");
            if translated_title.is_empty() {
                stats.skipped_errors += 1;
                warn!(
                    topic_id = %topic_id,
                    node_id = %source_node.id,
                    "translator skipped entry with empty translated title"
                );
                continue;
            }

            let translated_detail = if source_node.detail.trim().is_empty() {
                String::new()
            } else {
                let trimmed_detail = entry.detail.as_deref().map(str::trim).unwrap_or("");
                if trimmed_detail.is_empty() {
                    source_node.detail.clone()
                } else {
                    trimmed_detail.to_string()
                }
            };

            let translated_verdict_reason = match source_node
                .verdict_reason
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                None => None,
                Some(_) => entry
                    .verdict_reason
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .or_else(|| source_node.verdict_reason.clone()),
            };

            batch_inputs.push(UpsertNodeTranslationInput {
                node_id: source_node.id.clone(),
                lang: lang.clone(),
                source_hash: source_node.translation_source_hash(),
                title: translated_title.to_string(),
                detail: translated_detail,
                verdict_reason: translated_verdict_reason,
            });
        }

        // Any node omitted completely by the model is counted as a skipped error so
        // callers know the batch was incomplete (and can retry).
        let omitted = chunk.len().saturating_sub(seen_chunk_ids.len());
        stats.skipped_errors += omitted;

        if !batch_inputs.is_empty() {
            let store_for_write = Arc::clone(&store);
            let persisted = tokio::task::spawn_blocking(move || {
                let guard = store_for_write
                    .lock()
                    .map_err(|e| WatcherError::Sync(format!("store mutex poisoned: {e}")))?;
                Ok::<usize, WatcherError>(guard.upsert_node_translations_batch(batch_inputs)?)
            })
            .await
            .map_err(|e| WatcherError::Sync(format!("translation persist join error: {e}")))??;
            stats.translated += persisted;
        }
    }

    if stats.translated == 0 {
        if let Some(err) = last_chunk_err {
            return Err(err);
        }
    }

    Ok(stats)
}

fn chunk_nodes_for_translation(nodes: Vec<Node>) -> Vec<Vec<Node>> {
    let mut chunks: Vec<Vec<Node>> = Vec::new();
    let mut current: Vec<Node> = Vec::new();
    let mut current_chars: usize = 0;

    for node in nodes {
        let node_chars = node.title.chars().count()
            + node.detail.chars().count()
            + node
                .verdict_reason
                .as_deref()
                .map_or(0, |r| r.chars().count())
            + 64;

        let exceeds_limits = !current.is_empty()
            && (current.len() >= MAX_TRANSLATE_BATCH_NODES
                || current_chars.saturating_add(node_chars) > MAX_TRANSLATE_BATCH_CHARS);

        if exceeds_limits {
            chunks.push(std::mem::take(&mut current));
            current_chars = 0;
        }
        current_chars = current_chars.saturating_add(node_chars);
        current.push(node);
    }

    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

fn build_translation_system_prompt(target_lang: &str) -> String {
    let lang_label = describe_display_language(target_lang);
    format!(
        r#"You are Graft's precise technical translator for software engineering reasoning graphs.
Translate each input node's human-facing text (`title`, `detail`, and `verdict_reason` when non-null) into natural {lang_label}.
Return ONLY strict JSON matching this exact schema (no commentary outside JSON):
{{
  "translations": [
    {{
      "id": "exact_input_node_id",
      "title": "concise translated title",
      "detail": "concise translated technical detail",
      "verdict_reason": null
    }}
  ]
}}
Rules:
1. Return one entry for every input node with the exact `id` verbatim; never invent or alter IDs.
2. Preserve technical identifiers, code symbols, API/crate/module names, CLI commands, SQL/JSON keys, numbers, and file paths intact while rendering surrounding prose in natural {lang_label}.
3. Keep `title` non-empty and concise. If input `detail` is empty, return `""`. If input `verdict_reason` is null, return `null`; if non-null, translate it.
4. Emit ONLY valid JSON with no markdown wrappers or extra prose."#
    )
}

fn build_translation_user_prompt(target_lang: &str, nodes: &[Node]) -> String {
    let lang_label = describe_display_language(target_lang);
    let items: Vec<Value> = nodes
        .iter()
        .map(|n| {
            json!({
                "id": n.id,
                "title": n.title,
                "detail": n.detail,
                "verdict_reason": n.verdict_reason,
            })
        })
        .collect();
    let payload = json!({
        "target_language": lang_label,
        "nodes": items,
    });
    format!(
        "Translate the following reasoning graph nodes into {lang_label} and return strict JSON:\n{}",
        payload
    )
}

fn parse_translation_batch_json(raw: &str) -> Result<Vec<TranslatedNodeEntry>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(WatcherError::Distill(
            "translation model returned empty response".to_string(),
        ));
    }

    // 1. Direct parse.
    if let Some(entries) = try_parse_translation_candidate(trimmed) {
        return Ok(entries);
    }
    if matches!(
        serde_json::from_str::<Value>(trimmed),
        Ok(Value::Object(ref map)) if !map.is_empty()
    ) {
        return Err(WatcherError::Distill(format!(
            "translation model returned non-matching JSON object schema: {}",
            truncate_chars(trimmed, 200)
        )));
    }

    // 2. Markdown code fences.
    for fenced in extract_markdown_fenced_blocks(trimmed) {
        if let Some(entries) = try_parse_translation_candidate(fenced.trim()) {
            return Ok(entries);
        }
    }

    // 3. Linear-time O(N) balanced `{ ... }` extraction anchored on `"translations"`.
    let spans = extract_balanced_translation_candidates(trimmed);
    let mut parsed_bytes_budget = MAX_HTTP_RESPONSE_BYTES.saturating_mul(4);
    for (start, end) in spans {
        let len = end.saturating_sub(start);
        if len > parsed_bytes_budget {
            continue;
        }
        parsed_bytes_budget = parsed_bytes_budget.saturating_sub(len);
        if let Some(entries) = try_parse_translation_candidate(&trimmed[start..end]) {
            return Ok(entries);
        }
    }

    Err(WatcherError::Distill(format!(
        "failed to extract valid translation JSON from model response: {}",
        truncate_chars(trimmed, 200)
    )))
}

fn try_parse_translation_candidate(candidate: &str) -> Option<Vec<TranslatedNodeEntry>> {
    let Value::Object(map) = serde_json::from_str::<Value>(candidate).ok()? else {
        return None;
    };
    if !map.contains_key("translations") {
        return None;
    }
    serde_json::from_value::<TranslationBatchPayload>(Value::Object(map))
        .ok()
        .map(|p| p.translations)
}

fn extract_balanced_translation_candidates(input: &str) -> Vec<(usize, usize)> {
    let key_positions: Vec<usize> = input
        .match_indices("\"translations\"")
        .map(|(pos, _)| pos)
        .collect();
    if key_positions.is_empty() {
        return Vec::new();
    }

    let mut stack: Vec<usize> = Vec::new();
    let mut overflow_depth: usize = 0;
    let mut in_string = false;
    let mut escaped = false;
    let mut candidates: Vec<(usize, usize)> = Vec::new();

    for (idx, ch) in input.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }

        match ch {
            '"' if !stack.is_empty() || overflow_depth > 0 => {
                in_string = true;
            }
            '{' => {
                if stack.len() < MAX_BRACE_STACK_DEPTH {
                    stack.push(idx);
                } else {
                    overflow_depth = overflow_depth.saturating_add(1);
                }
            }
            '}' => {
                if overflow_depth > 0 {
                    overflow_depth -= 1;
                } else if let Some(start) = stack.pop() {
                    let end = idx + ch.len_utf8();
                    let pos_idx = key_positions.partition_point(|&pos| pos < start);
                    if key_positions.get(pos_idx).is_some_and(|&pos| pos < end)
                        && candidates.len() < MAX_JSON_CANDIDATES
                    {
                        candidates.push((start, end));
                    }
                }
            }
            _ => {}
        }
    }

    if candidates.is_empty() {
        let mut tried = HashSet::new();
        for &key_pos in key_positions.iter().take(4) {
            if let Some(start) = input[..key_pos].rfind('{') {
                if tried.insert(start) {
                    if let Some(end) = find_matching_brace_end(input, start) {
                        if end > key_pos {
                            candidates.push((start, end));
                        }
                    }
                }
            }
        }
    }

    candidates.sort_by_key(|&(s, e)| e.saturating_sub(s));
    candidates
}

fn find_matching_brace_end(input: &str, start: usize) -> Option<usize> {
    let mut depth: usize = 0;
    let mut in_string = false;
    let mut escaped = false;

    for (rel_idx, ch) in input[start..].char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(start + rel_idx + ch.len_utf8());
                }
            }
            _ => {}
        }
    }
    None
}
