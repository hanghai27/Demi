//! Storage query, pagination, sorting, batch write preparation, generation
//! lifecycle state machine, and staged restore journal transitions for Demi.
//!
//! Mirrors the deterministic data operations in `src/infrastructure/knowledgeStore.ts`
//! and `src/utils/coreUtils.ts` with zero extra crate dependencies.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::backup_reconcile::sha256_hex;
use crate::{normalize_search_text, normalize_text};

pub const MAX_KNOWLEDGE_BATCH_SIZE: usize = 5000;
const KNOWLEDGE_SOURCES: &[&str] = &["bundled", "custom", "learned", "pack"];

fn is_valid_source(source: &str) -> bool {
    KNOWLEDGE_SOURCES.contains(&source)
}

fn is_valid_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

// ---------------------------------------------------------------------------
// Category & search query filtering
// ---------------------------------------------------------------------------

pub fn normalize_category_filter(category_id: Option<&str>) -> String {
    let Some(raw) = category_id else {
        return String::new();
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "all" {
        String::new()
    } else {
        trimmed.to_owned()
    }
}

pub fn get_record_category(record: &Value) -> String {
    let Some(obj) = record.as_object() else {
        return "general".into();
    };
    if let Some(cid) = obj.get("categoryId").and_then(Value::as_str) {
        let trimmed = cid.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    if let Some(cat) = obj.get("category").and_then(Value::as_str) {
        let trimmed = cat.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    "general".into()
}

pub fn matches_record_category(record: &Value, category_id: Option<&str>) -> bool {
    let normalized = normalize_category_filter(category_id);
    if normalized.is_empty() {
        return true;
    }
    get_record_category(record) == normalized
}

pub fn matches_record_search_query(record: &Value, query: &str) -> bool {
    let norm_query = normalize_text(query);
    if norm_query.is_empty() {
        return true;
    }
    let folded_query = normalize_search_text(&norm_query);
    let Some(obj) = record.as_object() else {
        return false;
    };

    let mut parts: Vec<&str> = Vec::new();
    if let Some(q) = obj.get("question").and_then(Value::as_str) {
        parts.push(q);
    }
    if let Some(a) = obj.get("answer").and_then(Value::as_str) {
        parts.push(a);
    }
    if let Some(kws) = obj.get("keywords").and_then(Value::as_array) {
        for kw in kws {
            if let Some(s) = kw.as_str() {
                parts.push(s);
            }
        }
    }
    if let Some(aliases) = obj.get("aliases").and_then(Value::as_array) {
        for alias in aliases {
            if let Some(s) = alias.as_str() {
                parts.push(s);
            }
        }
    }
    let searchable = parts.join(" ");
    normalize_text(&searchable).contains(&norm_query)
        || (!folded_query.is_empty() && normalize_search_text(&searchable).contains(&folded_query))
}

// ---------------------------------------------------------------------------
// Deterministic filtering, sorting & cursor pagination
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecordPageQuery {
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub category_id: Option<String>,
    #[serde(default)]
    pub search: Option<String>,
    #[serde(default)]
    pub after_id: Option<String>,
    #[serde(default)]
    pub sort_by: Option<String>,
    #[serde(default)]
    pub descending: bool,
    #[serde(default = "default_page_limit")]
    pub limit: usize,
}

fn default_page_limit() -> usize {
    50
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RecordPageResult {
    pub records: Vec<Value>,
    pub total_matched: usize,
    pub has_more: bool,
    pub next_cursor: Option<String>,
}

fn record_sort_key<'a>(record: &'a Value, sort_by: &str) -> &'a str {
    let Some(obj) = record.as_object() else {
        return "";
    };
    match sort_by {
        "updatedAt" => obj.get("updatedAt").and_then(Value::as_str).unwrap_or(""),
        "createdAt" => obj.get("createdAt").and_then(Value::as_str).unwrap_or(""),
        "question" => obj.get("question").and_then(Value::as_str).unwrap_or(""),
        "source" => obj.get("source").and_then(Value::as_str).unwrap_or(""),
        _ => obj.get("id").and_then(Value::as_str).unwrap_or(""),
    }
}

/// Filters, deterministically sorts, and cursor-paginates a slice of knowledge records.
pub fn query_knowledge_page(
    records: &[Value],
    query: &RecordPageQuery,
) -> Result<RecordPageResult, String> {
    if query.limit == 0 || query.limit > MAX_KNOWLEDGE_BATCH_SIZE {
        return Err(format!(
            "Kích thước trang phải nằm trong khoảng 1..={MAX_KNOWLEDGE_BATCH_SIZE}."
        ));
    }
    if let Some(src) = query.source.as_deref() {
        if !src.is_empty() && !is_valid_source(src) {
            return Err(format!("Nguồn kiến thức không hợp lệ: \"{src}\"."));
        }
    }

    let source_filter = query.source.as_deref().filter(|s| !s.is_empty());
    let status_filter = query
        .status
        .as_deref()
        .filter(|s| !s.is_empty() && *s != "all");
    let category_filter = normalize_category_filter(query.category_id.as_deref());
    let search_filter = query.search.as_deref().unwrap_or("").trim();

    let mut matched: Vec<&Value> = records
        .iter()
        .filter(|record| {
            let Some(obj) = record.as_object() else {
                return false;
            };
            if let Some(expected_source) = source_filter {
                if obj.get("source").and_then(Value::as_str) != Some(expected_source) {
                    return false;
                }
            }
            if let Some(expected_status) = status_filter {
                if obj.get("status").and_then(Value::as_str) != Some(expected_status) {
                    return false;
                }
            }
            if !category_filter.is_empty()
                && !matches_record_category(record, Some(&category_filter))
            {
                return false;
            }
            if !search_filter.is_empty() && !matches_record_search_query(record, search_filter) {
                return false;
            }
            true
        })
        .collect();

    let sort_by = query.sort_by.as_deref().unwrap_or("id");
    matched.sort_by(|left, right| {
        let ord = record_sort_key(left, sort_by).cmp(record_sort_key(right, sort_by));
        let directed = if query.descending { ord.reverse() } else { ord };
        directed.then_with(|| {
            let lid = left.get("id").and_then(Value::as_str).unwrap_or("");
            let rid = right.get("id").and_then(Value::as_str).unwrap_or("");
            lid.cmp(rid)
        })
    });

    let total_matched = matched.len();
    let start_index = if let Some(after_id) = query.after_id.as_deref().filter(|s| !s.is_empty()) {
        matched
            .iter()
            .position(|rec| rec.get("id").and_then(Value::as_str) == Some(after_id))
            .map(|idx| idx + 1)
            .unwrap_or(0)
    } else {
        0
    };

    let page_slice: Vec<Value> = matched
        .into_iter()
        .skip(start_index)
        .take(query.limit)
        .cloned()
        .collect();
    let has_more = start_index + page_slice.len() < total_matched;
    let next_cursor = if has_more {
        page_slice
            .last()
            .and_then(|rec| rec.get("id").and_then(Value::as_str))
            .map(str::to_owned)
    } else {
        None
    };

    Ok(RecordPageResult {
        records: page_slice,
        total_matched,
        has_more,
        next_cursor,
    })
}

// ---------------------------------------------------------------------------
// Write batch validation, deduplication & chunking
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PreparedWriteBatchResult {
    pub source: String,
    pub batch_size: usize,
    pub total_input: usize,
    pub accepted: usize,
    pub deduplicated: usize,
    pub rejected: usize,
    pub batches: Vec<Vec<Value>>,
}

/// Validates, deduplicates (keeping the latest record per ID), and chunks records
/// into bounded SQLite write transactions.
pub fn prepare_write_batches(
    records: &[Value],
    source: &str,
    batch_size: usize,
) -> Result<PreparedWriteBatchResult, String> {
    if !is_valid_source(source) {
        return Err(format!("Nguồn kiến thức không hợp lệ: \"{source}\"."));
    }
    if batch_size == 0 || batch_size > MAX_KNOWLEDGE_BATCH_SIZE {
        return Err(format!(
            "Kích thước batch phải nằm trong khoảng 1..={MAX_KNOWLEDGE_BATCH_SIZE}."
        ));
    }

    let mut seen_ids: HashSet<String> = HashSet::with_capacity(records.len());
    let mut kept_reversed: Vec<Value> = Vec::with_capacity(records.len());
    let mut deduplicated = 0usize;
    let mut rejected = 0usize;

    // Walk in reverse so the last occurrence of any duplicate ID wins.
    for record in records.iter().rev() {
        let Some(obj) = record.as_object() else {
            rejected += 1;
            continue;
        };
        let id = obj.get("id").and_then(Value::as_str).unwrap_or("").trim();
        let question = obj
            .get("question")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let answer = obj
            .get("answer")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if id.is_empty() || question.is_empty() || answer.is_empty() {
            rejected += 1;
            continue;
        }
        if !seen_ids.insert(id.to_owned()) {
            deduplicated += 1;
            continue;
        }
        let mut normalized = obj.clone();
        normalized.insert("id".into(), Value::String(id.to_owned()));
        normalized.insert("source".into(), Value::String(source.to_owned()));
        kept_reversed.push(Value::Object(normalized));
    }

    kept_reversed.reverse();
    let accepted = kept_reversed.len();
    let batches: Vec<Vec<Value>> = kept_reversed
        .chunks(batch_size)
        .map(|slice| slice.to_vec())
        .collect();

    Ok(PreparedWriteBatchResult {
        source: source.to_owned(),
        batch_size,
        total_input: records.len(),
        accepted,
        deduplicated,
        rejected,
        batches,
    })
}

// ---------------------------------------------------------------------------
// Generation lifecycle & staged restore state machines
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GenerationStatus {
    Building,
    Validating,
    Ready,
    Active,
    Retained,
    Deleting,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GenerationManifest {
    pub generation_id: String,
    pub status: GenerationStatus,
    pub record_count: u64,
    #[serde(default)]
    pub checksum: Option<String>,
    #[serde(default)]
    pub live_mutated: bool,
}

/// Validates allowed generation status transitions before committing SQLite metadata.
pub fn validate_generation_transition(
    from: &GenerationStatus,
    to: &GenerationStatus,
    checksum: Option<&str>,
) -> Result<(), String> {
    let allowed = matches!(
        (from, to),
        (GenerationStatus::Building, GenerationStatus::Validating)
            | (GenerationStatus::Building, GenerationStatus::Ready)
            | (GenerationStatus::Building, GenerationStatus::Failed)
            | (GenerationStatus::Validating, GenerationStatus::Ready)
            | (GenerationStatus::Validating, GenerationStatus::Failed)
            | (GenerationStatus::Ready, GenerationStatus::Active)
            | (GenerationStatus::Ready, GenerationStatus::Retained)
            | (GenerationStatus::Ready, GenerationStatus::Deleting)
            | (GenerationStatus::Active, GenerationStatus::Retained)
            | (GenerationStatus::Retained, GenerationStatus::Active)
            | (GenerationStatus::Retained, GenerationStatus::Deleting)
            | (GenerationStatus::Failed, GenerationStatus::Deleting)
    );
    if !allowed {
        return Err(format!(
            "Chuyển trạng thái generation không hợp lệ: {from:?} -> {to:?}."
        ));
    }
    if matches!(to, GenerationStatus::Ready | GenerationStatus::Active) {
        if let Some(digest) = checksum {
            if !is_valid_sha256_hex(digest) {
                return Err("Checksum SHA-256 của generation không hợp lệ.".into());
            }
        }
    }
    Ok(())
}

/// Computes the deterministic SHA-256 chain checksum across serialized record pages.
pub fn compute_generation_chain_checksum(page_payloads: &[String]) -> String {
    let mut chain = "0".repeat(64);
    for payload in page_payloads {
        let digest = sha256_hex(payload.as_bytes());
        let material = format!("{chain}:{digest}");
        chain = sha256_hex(material.as_bytes());
    }
    chain
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RestoreStageStatus {
    Receiving,
    Staged,
    Committing,
    Committed,
    Cleanup,
    Discarded,
    Failed,
}

/// Validates staged restore journal transitions for atomic recovery/rollback.
pub fn validate_restore_stage_transition(
    from: &RestoreStageStatus,
    to: &RestoreStageStatus,
) -> Result<(), String> {
    let allowed = matches!(
        (from, to),
        (RestoreStageStatus::Receiving, RestoreStageStatus::Staged)
            | (RestoreStageStatus::Receiving, RestoreStageStatus::Failed)
            | (RestoreStageStatus::Receiving, RestoreStageStatus::Discarded)
            | (RestoreStageStatus::Staged, RestoreStageStatus::Committing)
            | (RestoreStageStatus::Staged, RestoreStageStatus::Cleanup)
            | (RestoreStageStatus::Staged, RestoreStageStatus::Discarded)
            | (
                RestoreStageStatus::Committing,
                RestoreStageStatus::Committed
            )
            | (RestoreStageStatus::Committing, RestoreStageStatus::Cleanup)
            | (RestoreStageStatus::Committing, RestoreStageStatus::Failed)
            | (RestoreStageStatus::Committed, RestoreStageStatus::Cleanup)
            | (RestoreStageStatus::Cleanup, RestoreStageStatus::Discarded)
            | (RestoreStageStatus::Failed, RestoreStageStatus::Cleanup)
            | (RestoreStageStatus::Failed, RestoreStageStatus::Discarded)
    );
    if !allowed {
        return Err(format!(
            "Chuyển trạng thái staging restore không hợp lệ: {from:?} -> {to:?}."
        ));
    }
    Ok(())
}

/// Summarizes counts per source and status for UI badges and integrity checks.
pub fn summarize_knowledge_corpus(records: &[Value]) -> Value {
    let mut by_source = serde_json::Map::new();
    let mut by_status = serde_json::Map::new();
    let mut source_counts: std::collections::BTreeMap<String, u64> =
        std::collections::BTreeMap::new();
    let mut status_counts: std::collections::BTreeMap<String, u64> =
        std::collections::BTreeMap::new();

    for record in records {
        let Some(obj) = record.as_object() else {
            continue;
        };
        let src = obj
            .get("source")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_owned();
        let st = obj
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_owned();
        *source_counts.entry(src).or_insert(0) += 1;
        *status_counts.entry(st).or_insert(0) += 1;
    }

    for (k, v) in source_counts {
        by_source.insert(k, Value::from(v));
    }
    for (k, v) in status_counts {
        by_status.insert(k, Value::from(v));
    }

    json!({
        "total": records.len(),
        "bySource": by_source,
        "byStatus": by_status
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pagination_filters_sorts_and_advances_cursor() {
        let records = vec![
            json!({ "id": "b", "source": "learned", "status": "approved", "categoryId": "rust", "question": "Bộ nhớ DEMF", "answer": "Tuyến tính" }),
            json!({ "id": "a", "source": "learned", "status": "approved", "categoryId": "rust", "question": "Tìm kiếm lai", "answer": "BM25 + vector" }),
            json!({ "id": "c", "source": "learned", "status": "pending", "categoryId": "rust", "question": "Nháp", "answer": "Chờ duyệt" }),
            json!({ "id": "d", "source": "custom", "status": "approved", "categoryId": "ts", "question": "React 19", "answer": "Hooks" }),
        ];
        let q1 = RecordPageQuery {
            source: Some("learned".into()),
            status: Some("approved".into()),
            category_id: Some("rust".into()),
            search: None,
            after_id: None,
            sort_by: Some("id".into()),
            descending: false,
            limit: 1,
        };
        let p1 = query_knowledge_page(&records, &q1).expect("page 1");
        assert_eq!(p1.total_matched, 2);
        assert_eq!(p1.records[0]["id"], "a");
        assert!(p1.has_more);
        assert_eq!(p1.next_cursor.as_deref(), Some("a"));

        let q2 = RecordPageQuery {
            after_id: p1.next_cursor,
            ..q1
        };
        let p2 = query_knowledge_page(&records, &q2).expect("page 2");
        assert_eq!(p2.records[0]["id"], "b");
        assert!(!p2.has_more);
        assert_eq!(p2.next_cursor, None);
    }

    #[test]
    fn write_batches_deduplicate_keeping_latest_and_reject_invalid() {
        let records = vec![
            json!({ "id": "1", "question": "Q1", "answer": "old" }),
            json!({ "id": "2", "question": "", "answer": "bad" }),
            json!({ "id": "1", "question": "Q1", "answer": "new" }),
            json!({ "id": "3", "question": "Q3", "answer": "ok" }),
        ];
        let result = prepare_write_batches(&records, "learned", 1).expect("batches");
        assert_eq!(result.accepted, 2);
        assert_eq!(result.deduplicated, 1);
        assert_eq!(result.rejected, 1);
        assert_eq!(result.batches.len(), 2);
        assert_eq!(result.batches[0][0]["answer"], "new");
        assert_eq!(result.batches[1][0]["id"], "3");
    }

    #[test]
    fn generation_and_restore_state_machines_enforce_transitions() {
        let valid_sha = "a".repeat(64);
        assert!(validate_generation_transition(
            &GenerationStatus::Building,
            &GenerationStatus::Ready,
            Some(&valid_sha)
        )
        .is_ok());
        assert!(validate_generation_transition(
            &GenerationStatus::Building,
            &GenerationStatus::Active,
            Some(&valid_sha)
        )
        .is_err());
        assert!(validate_generation_transition(
            &GenerationStatus::Ready,
            &GenerationStatus::Active,
            Some("bad-checksum")
        )
        .is_err());

        assert!(validate_restore_stage_transition(
            &RestoreStageStatus::Receiving,
            &RestoreStageStatus::Staged
        )
        .is_ok());
        assert!(validate_restore_stage_transition(
            &RestoreStageStatus::Receiving,
            &RestoreStageStatus::Committed
        )
        .is_err());
    }

    #[test]
    fn search_query_handles_vietnamese_diacritics() {
        let rec = json!({
            "question": "Quản lý bộ nhớ tuyến tính",
            "answer": "DEMF v2 trong Rust",
            "keywords": ["wasm"]
        });
        assert!(matches_record_search_query(&rec, "quan ly bo nho"));
        assert!(!matches_record_search_query(&rec, "python django"));
    }
}
