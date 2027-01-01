//! Backup validation, NDJSON streaming verification, SHA-256 checksums,
//! normalized record fingerprinting, semantic duplicate detection, and
//! export/conflict reconciliation ported from `src/infrastructure/knowledgeStore.ts`
//! and `src/utils/coreUtils.ts`.
//!
//! Designed with zero extra crate dependencies so it compiles identically for
//! native tests and `wasm32-unknown-unknown`.

use std::collections::{BTreeSet, HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::normalize_text;
use crate::similarity::{build_ngram_set, levenshtein};
use crate::text::{are_questions_equivalent, extract_keywords, normalize_record_keywords};

pub const SEMANTIC_DUPLICATE_THRESHOLD: f64 = 0.78;
pub const KNOWLEDGE_BACKUP_FORMAT: &str = "demi-knowledge-stream";
pub const KNOWLEDGE_BACKUP_VERSION: u64 = 2;
pub const KNOWLEDGE_MAX_CHUNK_RECORDS: usize = 1000;
pub const MAX_QUESTION_LENGTH: usize = 500;
pub const MAX_ANSWER_LENGTH: usize = 10_000;
pub const MAX_KEYWORD_LENGTH: usize = 120;
pub const MAX_KEYWORDS_PER_RECORD: usize = 32;

const KNOWLEDGE_SOURCES: &[&str] = &["bundled", "custom", "learned", "pack"];
const VERSION_STATUSES: &[&str] = &["draft", "pending", "approved", "rejected", "archived"];
const REVIEW_STATUSES: &[&str] = &["pending", "approved", "rejected", "superseded"];
const INITIAL_CHAIN_HEX: &str = "0000000000000000000000000000000000000000000000000000000000000000";

// ---------------------------------------------------------------------------
// Zero-dependency FIPS 180-4 SHA-256
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Computes the raw 32-byte FIPS 180-4 SHA-256 digest.
pub fn sha256_bytes(input: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(input.len() + 72);
    padded.extend_from_slice(input);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for block in padded.chunks_exact(64) {
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let offset = i * 4;
            *word = u32::from_be_bytes([
                block[offset],
                block[offset + 1],
                block[offset + 2],
                block[offset + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let mut a = h[0];
        let mut b = h[1];
        let mut c = h[2];
        let mut d = h[3];
        let mut e = h[4];
        let mut f = h[5];
        let mut g = h[6];
        let mut hh = h[7];

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut digest = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        digest[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    digest
}

/// Returns the lowercase 64-character hexadecimal SHA-256 digest.
pub fn sha256_hex(input: &[u8]) -> String {
    let digest = sha256_bytes(input);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// Computes a deterministic SHA-256 fingerprint over normalized question and answer.
pub fn compute_record_fingerprint(question: &str, answer: &str) -> String {
    let material = format!("{}\n{}", normalize_text(question), normalize_text(answer));
    sha256_hex(material.as_bytes())
}

/// Computes the next backup chunk chain hash: `sha256("${prev_chain}:${chunk_index}:${checksum}")`.
pub fn next_backup_chain_hash(prev_chain: &str, chunk_index: u64, chunk_checksum: &str) -> String {
    let material = format!("{prev_chain}:{chunk_index}:{chunk_checksum}");
    sha256_hex(material.as_bytes())
}

/// Computes a deterministic SHA-256 hex digest for a serialized record JSON payload.
pub fn compute_json_checksum(payload: &str) -> String {
    sha256_hex(payload.as_bytes())
}

// ---------------------------------------------------------------------------
// Text preparation & semantic duplicate matching (threshold = 0.78)
// ---------------------------------------------------------------------------

fn utf16_len(text: &str) -> usize {
    text.encode_utf16().count()
}

fn is_valid_hex_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

#[derive(Debug, Clone)]
pub struct PreparedComparableText {
    pub normalized: String,
    pub chars: Vec<char>,
    pub tokens: BTreeSet<String>,
    pub ngrams: BTreeSet<String>,
}

pub fn prepare_comparable_text(value: &str) -> PreparedComparableText {
    let normalized = normalize_text(value);
    if normalized.is_empty() {
        return PreparedComparableText {
            normalized,
            chars: Vec::new(),
            tokens: BTreeSet::new(),
            ngrams: BTreeSet::new(),
        };
    }
    let chars: Vec<char> = normalized.chars().collect();
    let tokens: BTreeSet<String> = normalized.split_whitespace().map(str::to_owned).collect();
    let ngrams = build_ngram_set(&normalized, 3);
    PreparedComparableText {
        normalized,
        chars,
        tokens,
        ngrams,
    }
}

fn dice_similarity(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let overlap = small.iter().filter(|item| large.contains(*item)).count();
    (2.0 * overlap as f64) / (a.len() + b.len()) as f64
}

fn jaccard_similarity(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let overlap = small.iter().filter(|item| large.contains(*item)).count();
    let union = a.len() + b.len() - overlap;
    if union == 0 {
        0.0
    } else {
        overlap as f64 / union as f64
    }
}

/// Scores a pair of prepared phrases matching the blended similarity used by
/// `semanticDuplicate` (early-outs on exact match or hopeless length ratio).
pub fn score_prepared_pair(
    left: &PreparedComparableText,
    right: &PreparedComparableText,
    min_threshold: f64,
) -> f64 {
    if left.normalized.is_empty() || right.normalized.is_empty() {
        return 0.0;
    }
    if left.normalized == right.normalized {
        return 1.0;
    }
    let max_len = left.chars.len().max(right.chars.len());
    let min_len = left.chars.len().min(right.chars.len());
    let char_dice = dice_similarity(&left.ngrams, &right.ngrams);
    let token_jaccard = jaccard_similarity(&left.tokens, &right.tokens);

    // Quick upper-bound guard before running O(m*n) Levenshtein.
    let optimistic_edit = if max_len == 0 {
        1.0
    } else {
        min_len as f64 / max_len as f64
    };
    let optimistic_blend = char_dice * 0.45 + token_jaccard * 0.35 + optimistic_edit * 0.20;
    if optimistic_blend + 0.02 < min_threshold {
        return optimistic_blend;
    }

    let edit_distance = levenshtein(&left.chars, &right.chars) as f64;
    let edit_similarity = if max_len == 0 {
        1.0
    } else {
        (1.0 - edit_distance / max_len as f64).max(0.0)
    };
    (char_dice * 0.45 + token_jaccard * 0.35 + edit_similarity * 0.20).clamp(0.0, 1.0)
}

fn question_text_from_value(item: &Value) -> String {
    let Some(obj) = item.as_object() else {
        return String::new();
    };
    let mut parts: Vec<String> = Vec::new();
    if let Some(q) = obj.get("question").and_then(Value::as_str) {
        if !q.trim().is_empty() {
            parts.push(q.trim().to_owned());
        }
    }
    if let Some(keywords) = obj.get("keywords").and_then(Value::as_array) {
        for kw in keywords {
            if let Some(s) = kw.as_str() {
                if !s.trim().is_empty() {
                    parts.push(s.trim().to_owned());
                }
            }
        }
    }
    parts.join(" ")
}

/// Returns whether two knowledge records are semantic duplicates at or above `threshold`.
pub fn semantic_duplicate(left: &Value, right: &Value, threshold: f64) -> bool {
    let a = prepare_comparable_text(&question_text_from_value(left));
    let b = prepare_comparable_text(&question_text_from_value(right));
    !a.normalized.is_empty()
        && !b.normalized.is_empty()
        && score_prepared_pair(&a, &b, threshold) >= threshold
}

struct SemanticPhraseEntry {
    entry_index: usize,
    prepared: PreparedComparableText,
}

/// Inverted token + 3-gram index accelerating semantic duplicate checks over large corpora.
struct SemanticPhraseIndex {
    phrases: Vec<SemanticPhraseEntry>,
    entry_seen_norm: HashMap<usize, HashSet<String>>,
    token_postings: HashMap<String, Vec<usize>>,
    ngram_postings: HashMap<String, Vec<usize>>,
    stamp_seq: u32,
    seen_stamps: Vec<u32>,
}

impl SemanticPhraseIndex {
    fn new(initial: &[Value]) -> Self {
        let mut index = Self {
            phrases: Vec::with_capacity(initial.len()),
            entry_seen_norm: HashMap::new(),
            token_postings: HashMap::new(),
            ngram_postings: HashMap::new(),
            stamp_seq: 0,
            seen_stamps: Vec::with_capacity(initial.len().max(64)),
        };
        for (idx, item) in initial.iter().enumerate() {
            index.add_entry(item, idx);
        }
        index
    }

    fn add_phrase(&mut self, entry_index: usize, raw_phrase: &str) {
        if raw_phrase.trim().is_empty() {
            return;
        }
        let prepared = prepare_comparable_text(raw_phrase);
        if prepared.normalized.is_empty() {
            return;
        }
        let seen = self.entry_seen_norm.entry(entry_index).or_default();
        if !seen.insert(prepared.normalized.clone()) {
            return;
        }

        let phrase_id = self.phrases.len();
        for token in &prepared.tokens {
            self.token_postings
                .entry(token.clone())
                .or_default()
                .push(phrase_id);
        }
        for gram in &prepared.ngrams {
            self.ngram_postings
                .entry(gram.clone())
                .or_default()
                .push(phrase_id);
        }
        self.phrases.push(SemanticPhraseEntry {
            entry_index,
            prepared,
        });
        if self.seen_stamps.len() < self.phrases.len() {
            self.seen_stamps.resize(self.phrases.len(), 0);
        }
    }

    fn add_entry(&mut self, entry: &Value, entry_index: usize) {
        let Some(obj) = entry.as_object() else {
            return;
        };
        if let Some(q) = obj.get("question").and_then(Value::as_str) {
            self.add_phrase(entry_index, q);
        }
        if let Some(keywords) = obj.get("keywords").and_then(Value::as_array) {
            for kw in keywords {
                if let Some(s) = kw.as_str() {
                    self.add_phrase(entry_index, s);
                }
            }
        }
    }

    fn find_match(&mut self, question: &str, threshold: f64) -> Option<usize> {
        let query = prepare_comparable_text(question);
        if query.normalized.is_empty() {
            return None;
        }

        self.stamp_seq = self.stamp_seq.wrapping_add(1);
        if self.stamp_seq == 0 {
            self.seen_stamps.fill(0);
            self.stamp_seq = 1;
        }
        let stamp = self.stamp_seq;
        let mut candidates: Vec<usize> = Vec::new();

        for token in &query.tokens {
            if let Some(bucket) = self.token_postings.get(token) {
                for &phrase_id in bucket {
                    if self.seen_stamps[phrase_id] != stamp {
                        self.seen_stamps[phrase_id] = stamp;
                        candidates.push(phrase_id);
                    }
                }
            }
        }

        let q_ngram_count = query.ngrams.len();
        if q_ngram_count > 0 {
            let mut buckets: Vec<&Vec<usize>> = query
                .ngrams
                .iter()
                .filter_map(|gram| self.ngram_postings.get(gram))
                .collect();
            let min_shared = (q_ngram_count + 1).div_ceil(4).max(1);
            let max_skip = (min_shared - 1).min(q_ngram_count - 1);
            let missing = q_ngram_count.saturating_sub(buckets.len());
            let budget = q_ngram_count.saturating_sub(max_skip + missing);
            if budget > 0 && !buckets.is_empty() {
                if buckets.len() > budget {
                    buckets.sort_by_key(|b| b.len());
                }
                for bucket in buckets.into_iter().take(budget) {
                    for &phrase_id in bucket {
                        if self.seen_stamps[phrase_id] != stamp {
                            self.seen_stamps[phrase_id] = stamp;
                            candidates.push(phrase_id);
                        }
                    }
                }
            }
        }

        if candidates.is_empty() {
            return None;
        }
        if candidates.len() > 1 {
            candidates.sort_by_key(|&id| self.phrases[id].entry_index);
        }

        for phrase_id in candidates {
            let entry = &self.phrases[phrase_id];
            if score_prepared_pair(&query, &entry.prepared, threshold) >= threshold {
                return Some(entry.entry_index);
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// Export reconciliation & conflict resolution
// ---------------------------------------------------------------------------

fn get_display_question(entry: &Value) -> String {
    let Some(obj) = entry.as_object() else {
        return String::new();
    };
    if let Some(q) = obj.get("question").and_then(Value::as_str) {
        if !q.trim().is_empty() {
            return q.trim().to_owned();
        }
    }
    if let Some(keywords) = obj.get("keywords").and_then(Value::as_array) {
        for kw in keywords {
            if let Some(s) = kw.as_str() {
                if !s.trim().is_empty() {
                    return s.trim().to_owned();
                }
            }
        }
    }
    String::new()
}

fn validate_export_candidate(entry: &Value) -> bool {
    let Some(obj) = entry.as_object() else {
        return false;
    };
    let Some(q) = obj.get("question").and_then(Value::as_str) else {
        return false;
    };
    let Some(a) = obj.get("answer").and_then(Value::as_str) else {
        return false;
    };
    if q.trim().is_empty() || utf16_len(q) > MAX_QUESTION_LENGTH {
        return false;
    }
    if a.trim().is_empty() || utf16_len(a) > MAX_ANSWER_LENGTH {
        return false;
    }
    if let Some(keywords) = obj.get("keywords") {
        let Some(arr) = keywords.as_array() else {
            return false;
        };
        if !arr.iter().all(Value::is_string) {
            return false;
        }
    }
    true
}

fn normalize_verification(entry: &Value) -> (bool, Option<String>) {
    let Some(obj) = entry.as_object() else {
        return (false, None);
    };
    let verified = obj.get("verified").and_then(Value::as_bool) == Some(true);
    let conflict_resolution = obj
        .get("conflictResolution")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    (verified, conflict_resolution)
}

fn is_skip_resolution(resolution: Option<&str>) -> bool {
    matches!(resolution, Some("keep_existing") | Some("skip"))
}

fn stamp_verified_record(mut record: Value, conflict_resolution: Option<&str>) -> Value {
    if let Some(obj) = record.as_object_mut() {
        obj.insert("verified".into(), Value::Bool(true));
        obj.insert(
            "conflictResolution".into(),
            conflict_resolution
                .map(|s| Value::String(s.to_owned()))
                .unwrap_or(Value::Null),
        );
    }
    record
}

fn merge_export_keywords(
    existing_keywords: Option<&Value>,
    question: &str,
    entry_keywords: Option<&Value>,
) -> Vec<String> {
    let clean_question = question.trim();
    let mut sources: Vec<String> = Vec::new();
    if !clean_question.is_empty() && utf16_len(clean_question) <= MAX_KEYWORD_LENGTH {
        sources.push(clean_question.to_owned());
    }
    let learned_arr: Vec<String> = entry_keywords
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    if !learned_arr.is_empty() {
        sources.extend(learned_arr);
    } else {
        sources.extend(extract_keywords(clean_question));
    }
    if utf16_len(clean_question) > MAX_KEYWORD_LENGTH {
        sources.extend(extract_keywords(clean_question));
    }
    if let Some(arr) = existing_keywords.and_then(Value::as_array) {
        for kw in arr {
            if let Some(s) = kw.as_str() {
                sources.push(s.to_owned());
            }
        }
    }
    normalize_record_keywords(
        &sources,
        clean_question,
        MAX_KEYWORDS_PER_RECORD,
        MAX_KEYWORD_LENGTH,
        false,
    )
}

struct ResolutionRecordInput<'a> {
    action: &'a str,
    record_id: &'a str,
    learned_id: &'a str,
    question: &'a str,
    previous_question: &'a str,
    previous_answer: &'a str,
    selected_answer: Option<&'a str>,
    delete_old: bool,
    deleted_record_id: &'a str,
}

fn build_resolution_record(input: ResolutionRecordInput<'_>) -> Value {
    let ResolutionRecordInput {
        action,
        record_id,
        learned_id,
        question,
        previous_question,
        previous_answer,
        selected_answer,
        delete_old,
        deleted_record_id,
    } = input;
    let mut obj = Map::new();
    obj.insert("action".into(), Value::String(action.to_owned()));
    obj.insert("recordId".into(), Value::String(record_id.to_owned()));
    if !learned_id.is_empty() {
        obj.insert("learnedId".into(), Value::String(learned_id.to_owned()));
    }
    obj.insert("question".into(), Value::String(question.to_owned()));
    if !previous_question.is_empty() {
        obj.insert(
            "previousQuestion".into(),
            Value::String(previous_question.to_owned()),
        );
    }
    obj.insert(
        "previousAnswer".into(),
        Value::String(previous_answer.to_owned()),
    );
    obj.insert(
        "selectedAnswer".into(),
        selected_answer
            .map(|s| Value::String(s.to_owned()))
            .unwrap_or(Value::Null),
    );
    if delete_old {
        obj.insert("deleteOld".into(), Value::Bool(true));
    }
    if !deleted_record_id.is_empty() {
        obj.insert(
            "deletedRecordId".into(),
            Value::String(deleted_record_id.to_owned()),
        );
    }
    Value::Object(obj)
}

fn allocate_record_id(
    ids: &mut HashSet<String>,
    preferred_id: &str,
    learned_index: usize,
) -> String {
    let mut record_id = preferred_id.trim().to_owned();
    if record_id.is_empty() || ids.contains(&record_id) {
        let mut suffix = 1usize;
        record_id = format!("learned-{learned_index}-{suffix}");
        while ids.contains(&record_id) {
            suffix += 1;
            record_id = format!("learned-{learned_index}-{suffix}");
        }
    }
    ids.insert(record_id.clone());
    record_id
}

fn pick_verification_fields(entry: &Value, target: &mut Map<String, Value>) {
    let (verified, conflict_resolution) = normalize_verification(entry);
    if verified {
        target.insert("verified".into(), Value::Bool(true));
        target.insert(
            "conflictResolution".into(),
            conflict_resolution
                .map(Value::String)
                .unwrap_or(Value::Null),
        );
    }
}

/// Builds a reconciled export report merging `learned_entries` into `base_data`
/// using normalized ID matching and semantic duplicate detection (default `0.78`).
pub fn create_knowledge_export_report(
    base_data: &Value,
    learned_entries: &[Value],
    threshold: f64,
) -> Result<Value, String> {
    let Some(base_obj) = base_data.as_object() else {
        return Err("Dữ liệu gốc hoặc danh sách kiến thức học không hợp lệ.".into());
    };
    let Some(original_qa) = base_obj.get("qaData").and_then(Value::as_array) else {
        return Err("Dữ liệu gốc hoặc danh sách kiến thức học không hợp lệ.".into());
    };

    let mut qa_data: Vec<Value> = original_qa.clone();
    let mut ids: HashMap<String, usize> = HashMap::with_capacity(qa_data.len());
    for (idx, item) in qa_data.iter().enumerate() {
        if let Some(id) = item.get("id").and_then(Value::as_str) {
            if !id.is_empty() {
                ids.insert(id.to_owned(), idx);
            }
        }
    }
    let mut id_set: HashSet<String> = ids.keys().cloned().collect();
    let mut semantic_index = SemanticPhraseIndex::new(&qa_data);

    let mut added: Vec<Value> = Vec::new();
    let mut duplicates: Vec<Value> = Vec::new();
    let mut conflicts: Vec<Value> = Vec::new();
    let mut resolutions: Vec<Value> = Vec::new();
    let mut skipped = 0usize;

    for (learned_index, entry) in learned_entries.iter().enumerate() {
        if !validate_export_candidate(entry) {
            conflicts.push(json!({
                "learnedIndex": learned_index,
                "entry": entry,
                "reason": "Câu hỏi, câu trả lời hoặc keywords không hợp lệ."
            }));
            continue;
        }
        let raw_question = entry.get("question").and_then(Value::as_str).unwrap_or("");
        let clean_question = {
            let display = get_display_question(entry);
            if display.is_empty() {
                raw_question.trim().to_owned()
            } else {
                display
            }
        };
        let candidate_answer = entry
            .get("answer")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        let normalized_entry = if clean_question == raw_question {
            entry.clone()
        } else {
            let mut cloned = entry.clone();
            if let Some(obj) = cloned.as_object_mut() {
                obj.insert("question".into(), Value::String(clean_question.clone()));
            }
            cloned
        };
        let (is_verified, entry_resolution) = normalize_verification(entry);
        let id = entry
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();

        if let Some(&same_id_index) = if id.is_empty() { None } else { ids.get(&id) } {
            let existing = qa_data[same_id_index].clone();
            let existing_question = get_display_question(&existing);
            let existing_answer = existing
                .get("answer")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let candidate_probe = json!({
                "question": clean_question,
                "keywords": entry.get("keywords").cloned().unwrap_or(Value::Null)
            });
            let is_equivalent =
                are_questions_equivalent(Some(&existing_question), Some(&clean_question))
                    || semantic_duplicate(&candidate_probe, &existing, threshold);

            if is_equivalent {
                if existing_answer == candidate_answer {
                    if is_verified {
                        qa_data[same_id_index] =
                            stamp_verified_record(existing.clone(), entry_resolution.as_deref());
                    }
                    duplicates.push(json!({
                        "learnedIndex": learned_index,
                        "entry": normalized_entry,
                        "existingIndex": same_id_index,
                        "existing": existing,
                        "sameAnswer": true
                    }));
                } else if is_verified && is_skip_resolution(entry_resolution.as_deref()) {
                    let res = entry_resolution.as_deref().unwrap_or("skip");
                    qa_data[same_id_index] = stamp_verified_record(existing.clone(), Some(res));
                    let selected = if res == "skip" {
                        None
                    } else {
                        Some(existing_answer.as_str())
                    };
                    let existing_id = existing.get("id").and_then(Value::as_str).unwrap_or("");
                    resolutions.push(build_resolution_record(ResolutionRecordInput {
                        action: res,
                        record_id: existing_id,
                        learned_id: &id,
                        question: &clean_question,
                        previous_question: "",
                        previous_answer: &candidate_answer,
                        selected_answer: selected,
                        delete_old: false,
                        deleted_record_id: "",
                    }));
                    skipped += 1;
                } else {
                    let merged_kw = merge_export_keywords(
                        existing.get("keywords"),
                        &clean_question,
                        entry.get("keywords"),
                    );
                    let mut updated = existing.clone();
                    if let Some(obj) = updated.as_object_mut() {
                        obj.insert(
                            "keywords".into(),
                            Value::Array(merged_kw.into_iter().map(Value::String).collect()),
                        );
                        obj.insert("answer".into(), Value::String(candidate_answer.clone()));
                    }
                    let stamped = stamp_verified_record(
                        updated,
                        Some(entry_resolution.as_deref().unwrap_or("replace")),
                    );
                    semantic_index.add_entry(&stamped, same_id_index);
                    qa_data[same_id_index] = stamped;
                    let existing_id = existing.get("id").and_then(Value::as_str).unwrap_or("");
                    resolutions.push(build_resolution_record(ResolutionRecordInput {
                        action: "replace",
                        record_id: existing_id,
                        learned_id: &id,
                        question: &clean_question,
                        previous_question: "",
                        previous_answer: &existing_answer,
                        selected_answer: Some(&candidate_answer),
                        delete_old: false,
                        deleted_record_id: "",
                    }));
                }
                continue;
            }

            if is_verified {
                apply_verified_conflict(
                    &mut qa_data,
                    &mut ids,
                    &mut id_set,
                    &mut semantic_index,
                    &mut added,
                    &mut resolutions,
                    &mut skipped,
                    same_id_index,
                    entry,
                    &clean_question,
                    &candidate_answer,
                    &id,
                    learned_index,
                    entry_resolution.as_deref(),
                );
                continue;
            }

            let mut existing_display = existing.clone();
            if let Some(obj) = existing_display.as_object_mut() {
                obj.insert("question".into(), Value::String(existing_question));
            }
            conflicts.push(json!({
                "learnedIndex": learned_index,
                "entry": normalized_entry,
                "existingIndex": same_id_index,
                "existing": existing_display,
                "reason": "Trùng ID với bản ghi hiện có nhưng nội dung câu hỏi khác; cần chọn cách xử lý.",
                "sameAnswer": existing_answer == candidate_answer
            }));
            continue;
        }

        if let Some(match_index) = semantic_index.find_match(&clean_question, threshold) {
            let existing = qa_data[match_index].clone();
            let existing_question = get_display_question(&existing);
            let existing_answer = existing
                .get("answer")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            if existing_answer == candidate_answer {
                if is_verified {
                    qa_data[match_index] =
                        stamp_verified_record(existing.clone(), entry_resolution.as_deref());
                }
                let mut existing_display = existing;
                if let Some(obj) = existing_display.as_object_mut() {
                    obj.insert("question".into(), Value::String(existing_question));
                }
                duplicates.push(json!({
                    "learnedIndex": learned_index,
                    "entry": normalized_entry,
                    "existingIndex": match_index,
                    "existing": existing_display,
                    "reason": "Bản ghi trùng ngữ nghĩa và cùng câu trả lời.",
                    "sameAnswer": true
                }));
                continue;
            }
            if is_verified {
                apply_verified_conflict(
                    &mut qa_data,
                    &mut ids,
                    &mut id_set,
                    &mut semantic_index,
                    &mut added,
                    &mut resolutions,
                    &mut skipped,
                    match_index,
                    entry,
                    &clean_question,
                    &candidate_answer,
                    &id,
                    learned_index,
                    entry_resolution.as_deref(),
                );
                continue;
            }
            let mut existing_display = existing;
            if let Some(obj) = existing_display.as_object_mut() {
                obj.insert("question".into(), Value::String(existing_question));
            }
            conflicts.push(json!({
                "learnedIndex": learned_index,
                "entry": normalized_entry,
                "existingIndex": match_index,
                "existing": existing_display,
                "reason": "Câu hỏi gần nghĩa nhưng câu trả lời khác; cần chọn bản ghi giữ lại.",
                "sameAnswer": false
            }));
            continue;
        }

        if id.is_empty() || ids.contains_key(&id) {
            conflicts.push(json!({
                "learnedIndex": learned_index,
                "entry": entry,
                "reason": "ID bị trống hoặc trùng với bản ghi khác."
            }));
            continue;
        }

        let new_index = qa_data.len();
        ids.insert(id.clone(), new_index);
        id_set.insert(id.clone());
        let kw = merge_export_keywords(None, &clean_question, entry.get("keywords"));
        let mut record_map = Map::new();
        record_map.insert("id".into(), Value::String(id));
        record_map.insert(
            "keywords".into(),
            Value::Array(kw.into_iter().map(Value::String).collect()),
        );
        record_map.insert("answer".into(), Value::String(candidate_answer));
        pick_verification_fields(entry, &mut record_map);
        let record = Value::Object(record_map);
        added.push(record.clone());
        semantic_index.add_entry(&record, new_index);
        qa_data.push(record);
    }

    let mut out_data = base_obj.clone();
    out_data.insert("qaData".into(), Value::Array(qa_data.clone()));

    Ok(json!({
        "data": Value::Object(out_data),
        "conflicts": conflicts,
        "duplicates": duplicates,
        "resolutions": resolutions,
        "stats": {
            "original": original_qa.len(),
            "learned": learned_entries.len(),
            "added": added.len(),
            "duplicates": duplicates.len(),
            "conflicts": conflicts.len(),
            "skipped": skipped,
            "total": qa_data.len()
        }
    }))
}

#[allow(clippy::too_many_arguments)]
fn apply_verified_conflict(
    qa_data: &mut Vec<Value>,
    ids: &mut HashMap<String, usize>,
    id_set: &mut HashSet<String>,
    semantic_index: &mut SemanticPhraseIndex,
    added: &mut Vec<Value>,
    resolutions: &mut Vec<Value>,
    skipped: &mut usize,
    existing_index: usize,
    entry: &Value,
    question: &str,
    answer: &str,
    learned_id: &str,
    learned_index: usize,
    resolution: Option<&str>,
) {
    let existing = qa_data[existing_index].clone();
    let existing_question = get_display_question(&existing);
    let existing_answer = existing
        .get("answer")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let existing_id = existing
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();

    if is_skip_resolution(resolution) {
        let res = resolution.unwrap_or("skip");
        qa_data[existing_index] = stamp_verified_record(existing, Some(res));
        let selected = if res == "skip" {
            None
        } else {
            Some(existing_answer.as_str())
        };
        resolutions.push(build_resolution_record(ResolutionRecordInput {
            action: res,
            record_id: &existing_id,
            learned_id,
            question,
            previous_question: "",
            previous_answer: answer,
            selected_answer: selected,
            delete_old: false,
            deleted_record_id: "",
        }));
        *skipped += 1;
        return;
    }

    if resolution == Some("keep_separate") {
        let separate_id = allocate_record_id(id_set, learned_id, learned_index);
        let kw = merge_export_keywords(None, question, entry.get("keywords"));
        let separate_record = stamp_verified_record(
            json!({
                "id": separate_id,
                "keywords": kw,
                "answer": answer
            }),
            Some("keep_separate"),
        );
        let next_idx = qa_data.len();
        ids.insert(separate_id.clone(), next_idx);
        added.push(separate_record.clone());
        semantic_index.add_entry(&separate_record, next_idx);
        qa_data.push(separate_record);
        resolutions.push(build_resolution_record(ResolutionRecordInput {
            action: "keep_separate",
            record_id: &separate_id,
            learned_id,
            question,
            previous_question: "",
            previous_answer: &existing_answer,
            selected_answer: Some(answer),
            delete_old: false,
            deleted_record_id: "",
        }));
        return;
    }

    let next_action = resolution.unwrap_or("replace");
    let kw = merge_export_keywords(existing.get("keywords"), question, entry.get("keywords"));
    let mut updated = existing;
    if let Some(obj) = updated.as_object_mut() {
        obj.insert(
            "keywords".into(),
            Value::Array(kw.into_iter().map(Value::String).collect()),
        );
        obj.insert("answer".into(), Value::String(answer.to_owned()));
    }
    let stamped = stamp_verified_record(updated, Some(next_action));
    semantic_index.add_entry(&stamped, existing_index);
    qa_data[existing_index] = stamped;
    let prev_q = if !existing_question.is_empty()
        && !are_questions_equivalent(Some(&existing_question), Some(question))
    {
        existing_question
    } else {
        String::new()
    };
    resolutions.push(build_resolution_record(ResolutionRecordInput {
        action: "replace",
        record_id: &existing_id,
        learned_id,
        question,
        previous_question: &prev_q,
        previous_answer: &existing_answer,
        selected_answer: Some(answer),
        delete_old: false,
        deleted_record_id: "",
    }));
}

// ---------------------------------------------------------------------------
// NDJSON streaming backup parser & integrity validator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StreamHeaderInfo {
    pub format: String,
    pub version: u64,
    pub sources: Vec<String>,
    pub includes_history: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BackupValidationSummary {
    pub ok: bool,
    pub version: u64,
    pub chunks: u64,
    pub records: u64,
    pub version_records: u64,
    pub review_proposals: u64,
    pub root_checksum: String,
}

/// Validates a streaming backup header JSON object.
pub fn validate_stream_backup_header(item: &Value) -> Result<StreamHeaderInfo, String> {
    let Some(obj) = item.as_object() else {
        return Err("Định dạng hoặc phiên bản backup không được hỗ trợ.".into());
    };
    let line_type = obj.get("type").and_then(Value::as_str).unwrap_or("");
    let format = obj.get("format").and_then(Value::as_str).unwrap_or("");
    let version = obj.get("version").and_then(Value::as_u64).unwrap_or(0);
    let Some(sources_arr) = obj.get("sources").and_then(Value::as_array) else {
        return Err("Định dạng hoặc phiên bản backup không được hỗ trợ.".into());
    };
    let sources: Vec<String> = sources_arr
        .iter()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();

    if line_type != "header"
        || format != KNOWLEDGE_BACKUP_FORMAT
        || (version != 1 && version != KNOWLEDGE_BACKUP_VERSION)
        || KNOWLEDGE_SOURCES
            .iter()
            .any(|req| !sources.iter().any(|s| s == req))
    {
        return Err("Định dạng hoặc phiên bản backup không được hỗ trợ.".into());
    }
    let includes_history = obj.get("includesHistory").and_then(Value::as_bool) == Some(true);
    if version == KNOWLEDGE_BACKUP_VERSION && !includes_history {
        return Err("Backup streaming thiếu lịch sử phiên bản và rà soát.".into());
    }

    Ok(StreamHeaderInfo {
        format: format.to_owned(),
        version,
        sources,
        includes_history,
    })
}

fn is_valid_knowledge_source(source: &str) -> bool {
    KNOWLEDGE_SOURCES.contains(&source)
}

fn is_non_empty_str(obj: &Map<String, Value>, key: &str) -> bool {
    obj.get(key)
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty())
}

/// Validates a `knowledge-version` record structure inside a v2 NDJSON backup.
pub fn is_valid_version_record(version: &Value) -> bool {
    let Some(record) = version.as_object() else {
        return false;
    };
    let Some(content) = record.get("content").and_then(Value::as_object) else {
        return false;
    };
    let Some(source) = record.get("source").and_then(Value::as_str) else {
        return false;
    };
    if !is_valid_knowledge_source(source) {
        return false;
    }
    let Some(record_id) = record.get("recordId").and_then(Value::as_str) else {
        return false;
    };
    if record_id.trim().is_empty() || !is_non_empty_str(record, "versionId") {
        return false;
    }
    if content.get("id").and_then(Value::as_str) != Some(record_id)
        || !content.get("question").is_some_and(Value::is_string)
        || !content.get("answer").is_some_and(Value::is_string)
    {
        return false;
    }
    let status = record.get("status").and_then(Value::as_str).unwrap_or("");
    VERSION_STATUSES.contains(&status)
        && is_non_empty_str(record, "createdAt")
        && is_non_empty_str(record, "recordedAt")
}

/// Validates a `knowledge-review` proposal structure inside a v2 NDJSON backup.
pub fn is_valid_review_proposal(proposal: &Value) -> bool {
    let Some(record) = proposal.as_object() else {
        return false;
    };
    if !is_non_empty_str(record, "proposalId") || !is_non_empty_str(record, "basedOnVersionId") {
        return false;
    }
    let Some(source) = record.get("source").and_then(Value::as_str) else {
        return false;
    };
    if !is_valid_knowledge_source(source) {
        return false;
    }
    let Some(record_id) = record.get("recordId").and_then(Value::as_str) else {
        return false;
    };
    if record_id.trim().is_empty() {
        return false;
    }
    let Some(orig) = record.get("originalRecord").and_then(Value::as_object) else {
        return false;
    };
    let Some(prop) = record.get("proposedRecord").and_then(Value::as_object) else {
        return false;
    };
    let status = record.get("status").and_then(Value::as_str).unwrap_or("");
    orig.get("id").and_then(Value::as_str) == Some(record_id)
        && orig.get("question").is_some_and(Value::is_string)
        && orig.get("answer").is_some_and(Value::is_string)
        && prop.get("id").and_then(Value::as_str) == Some(record_id)
        && prop.get("question").is_some_and(Value::is_string)
        && prop.get("answer").is_some_and(Value::is_string)
        && REVIEW_STATUSES.contains(&status)
        && is_non_empty_str(record, "createdAt")
}

/// Validates a single NDJSON chunk line against its expected index, previous chain hash,
/// and allowed sources. Returns the updated chain hash and record counts.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerifiedChunkResult {
    pub next_chunk_index: u64,
    pub next_chain: String,
    pub record_count: u64,
    pub version_count: u64,
    pub review_count: u64,
}

pub fn verify_backup_chunk_line(
    item: &Value,
    records_payload_json: &str,
    expected_chunk_index: u64,
    prev_chain: &str,
    header_version: u64,
    allowed_sources: &[String],
) -> Result<VerifiedChunkResult, String> {
    let Some(obj) = item.as_object() else {
        return Err("Cấu trúc chunk backup không hợp lệ.".into());
    };
    let chunk_index = obj.get("index").and_then(Value::as_u64);
    let chunk_count = obj.get("count").and_then(Value::as_u64);
    let Some(records) = obj.get("records").and_then(Value::as_array) else {
        return Err("Cấu trúc chunk backup không hợp lệ.".into());
    };
    if chunk_index != Some(expected_chunk_index)
        || chunk_count != Some(records.len() as u64)
        || records.is_empty()
        || records.len() > KNOWLEDGE_MAX_CHUNK_RECORDS
    {
        return Err("Cấu trúc chunk backup không hợp lệ.".into());
    }

    let expected_checksum = obj.get("checksum").and_then(Value::as_str).unwrap_or("");
    let actual_checksum = sha256_hex(records_payload_json.as_bytes());
    if !is_valid_hex_sha256(expected_checksum) || actual_checksum != expected_checksum {
        return Err(format!("Checksum chunk {expected_chunk_index} không khớp."));
    }
    let expected_chain = obj.get("chain").and_then(Value::as_str).unwrap_or("");
    let actual_chain = next_backup_chain_hash(prev_chain, expected_chunk_index, &actual_checksum);
    if !is_valid_hex_sha256(expected_chain) || actual_chain != expected_chain {
        return Err(format!(
            "Chuỗi checksum chunk {expected_chunk_index} không khớp."
        ));
    }

    let mut version_count = 0u64;
    let mut review_count = 0u64;
    for raw_record in records {
        let Some(rec_obj) = raw_record.as_object() else {
            return Err("Backup chứa bản ghi không hợp lệ.".into());
        };
        let backup_type = rec_obj
            .get("backupType")
            .and_then(Value::as_str)
            .unwrap_or("");
        if backup_type == "knowledge-version" && header_version >= 2 {
            let version = rec_obj.get("version").unwrap_or(&Value::Null);
            let expected_id = json!([
                version.get("source").and_then(Value::as_str).unwrap_or(""),
                version
                    .get("recordId")
                    .and_then(Value::as_str)
                    .unwrap_or(""),
                version
                    .get("versionId")
                    .and_then(Value::as_str)
                    .unwrap_or("")
            ])
            .to_string();
            if rec_obj.get("source").and_then(Value::as_str) != Some("version")
                || !is_valid_version_record(version)
                || rec_obj.get("id").and_then(Value::as_str) != Some(expected_id.as_str())
            {
                return Err("Backup chứa phiên bản kiến thức không hợp lệ.".into());
            }
            version_count += 1;
        } else if backup_type == "knowledge-review" && header_version >= 2 {
            let proposal = rec_obj.get("proposal").unwrap_or(&Value::Null);
            let proposal_id = proposal
                .get("proposalId")
                .and_then(Value::as_str)
                .unwrap_or("");
            if rec_obj.get("source").and_then(Value::as_str) != Some("review")
                || !is_valid_review_proposal(proposal)
                || rec_obj.get("id").and_then(Value::as_str) != Some(proposal_id)
            {
                return Err("Backup chứa đề xuất rà soát không hợp lệ.".into());
            }
            review_count += 1;
        } else {
            let Some(source) = rec_obj.get("source").and_then(Value::as_str) else {
                return Err("Backup chứa nguồn kiến thức không hợp lệ.".into());
            };
            if !is_valid_knowledge_source(source) {
                return Err("Backup chứa nguồn kiến thức không hợp lệ.".into());
            }
            if !allowed_sources.iter().any(|s| s == source) {
                return Err(format!(
                    "Backup chứa nguồn \"{source}\" không nằm trong danh sách thay thế."
                ));
            }
        }
    }

    let next_chunk_index = expected_chunk_index
        .checked_add(1)
        .ok_or_else(|| "Backup chunk index overflow.".to_owned())?;
    Ok(VerifiedChunkResult {
        next_chunk_index,
        next_chain: actual_chain,
        record_count: records.len() as u64,
        version_count,
        review_count,
    })
}

/// Validates an entire NDJSON streaming backup document in Rust.
pub fn validate_backup_ndjson(
    ndjson: &str,
    allowed_sources: &[String],
) -> Result<BackupValidationSummary, String> {
    let mut header: Option<StreamHeaderInfo> = None;
    let mut end_seen = false;
    let mut end_chunks = 0u64;
    let mut end_records = 0u64;
    let mut end_root = String::new();
    let mut chunk_index = 0u64;
    let mut total_records = 0u64;
    let mut version_records = 0u64;
    let mut review_proposals = 0u64;
    let mut chain = INITIAL_CHAIN_HEX.to_owned();
    let mut saw_any_line = false;

    for raw_line in ndjson.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        saw_any_line = true;
        let item: Value = serde_json::from_str(trimmed)
            .map_err(|_| "Backup chứa dòng JSON không hợp lệ.".to_owned())?;

        let Some(current_header) = header.as_ref() else {
            header = Some(validate_stream_backup_header(&item)?);
            continue;
        };

        let line_type = item.get("type").and_then(Value::as_str).unwrap_or("");
        match line_type {
            "chunk" => {
                if end_seen {
                    return Err("Cấu trúc chunk backup không hợp lệ.".into());
                }
                let records_payload = item
                    .get("records")
                    .and_then(|v| serde_json::to_string(v).ok())
                    .ok_or_else(|| "Cấu trúc chunk backup không hợp lệ.".to_owned())?;
                let verified = verify_backup_chunk_line(
                    &item,
                    &records_payload,
                    chunk_index,
                    &chain,
                    current_header.version,
                    allowed_sources,
                )?;
                chunk_index = verified.next_chunk_index;
                chain = verified.next_chain;
                total_records += verified.record_count;
                version_records += verified.version_count;
                review_proposals += verified.review_count;
            }
            "end" => {
                if end_seen {
                    return Err("Backup chứa nhiều manifest kết thúc.".into());
                }
                end_seen = true;
                end_chunks = item
                    .get("chunks")
                    .and_then(Value::as_u64)
                    .unwrap_or(u64::MAX);
                end_records = item
                    .get("records")
                    .and_then(Value::as_u64)
                    .unwrap_or(u64::MAX);
                end_root = item
                    .get("rootChecksum")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
            }
            _ => return Err("Backup chứa loại dòng không được hỗ trợ.".into()),
        }
    }

    if !saw_any_line {
        return Err("Tệp backup streaming rỗng hoặc không có dữ liệu.".into());
    }
    let Some(header_info) = header else {
        return Err(
            "Manifest cuối backup không khớp; dữ liệu có thể bị thiếu hoặc bị sửa đổi.".into(),
        );
    };
    if !end_seen || end_chunks != chunk_index || end_records != total_records || end_root != chain {
        return Err(
            "Manifest cuối backup không khớp; dữ liệu có thể bị thiếu hoặc bị sửa đổi.".into(),
        );
    }

    Ok(BackupValidationSummary {
        ok: true,
        version: header_info.version,
        chunks: chunk_index,
        records: total_records,
        version_records,
        review_proposals,
        root_checksum: chain,
    })
}

/// Parses a single NDJSON line and classifies it as `"header" | "chunk" | "end"`.
pub fn parse_backup_ndjson_line(raw_line: &str) -> Result<Value, String> {
    let trimmed = raw_line.trim();
    if trimmed.is_empty() {
        return Err("Dòng NDJSON rỗng.".into());
    }
    let value: Value = serde_json::from_str(trimmed)
        .map_err(|_| "Backup chứa dòng JSON không hợp lệ.".to_owned())?;
    let Some(line_type) = value.get("type").and_then(Value::as_str) else {
        return Err("Backup chứa loại dòng không được hỗ trợ.".into());
    };
    if !matches!(line_type, "header" | "chunk" | "end") {
        return Err("Backup chứa loại dòng không được hỗ trợ.".into());
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn record_fingerprint_is_normalization_invariant() {
        let a = compute_record_fingerprint("  Xin   CHÀO! ", "Câu trả lời  mẫu.");
        let b = compute_record_fingerprint(
            "xin chao".replace("chao", "chào").as_str(),
            "câu trả lời mẫu",
        );
        assert_eq!(a, b);
    }

    #[test]
    fn export_report_detects_semantic_duplicate_and_conflict() {
        let base = json!({
            "qaData": [
                { "id": "base-1", "question": "Hàm đệ quy là gì?", "keywords": ["đệ quy"], "answer": "Hàm tự gọi lại chính nó." }
            ]
        });
        let learned = vec![
            json!({ "id": "l-dup", "question": "Hàm đệ quy là gì?", "answer": "Hàm tự gọi lại chính nó." }),
            json!({ "id": "l-conf", "question": "Hàm đệ quy là gì", "answer": "Câu trả lời khác biệt." }),
            json!({ "id": "l-new", "question": "SQLite OPFS dùng để làm gì?", "answer": "Lưu trữ bền vững trên trình duyệt." }),
        ];
        let report = create_knowledge_export_report(&base, &learned, SEMANTIC_DUPLICATE_THRESHOLD)
            .expect("export report should succeed");
        assert_eq!(report["stats"]["original"], 1);
        assert_eq!(report["stats"]["added"], 1);
        assert_eq!(report["stats"]["duplicates"], 1);
        assert_eq!(report["stats"]["conflicts"], 1);
        assert_eq!(report["stats"]["total"], 2);
    }

    #[test]
    fn ndjson_backup_validation_accepts_valid_stream_and_rejects_tampering() {
        let header = json!({
            "type": "header",
            "format": KNOWLEDGE_BACKUP_FORMAT,
            "version": KNOWLEDGE_BACKUP_VERSION,
            "sources": KNOWLEDGE_SOURCES,
            "includesHistory": true
        });
        let records = json!([
            { "id": "r1", "source": "learned", "question": "Q1", "answer": "A1" }
        ]);
        let records_str = serde_json::to_string(&records).unwrap();
        let checksum = sha256_hex(records_str.as_bytes());
        let chain = next_backup_chain_hash(INITIAL_CHAIN_HEX, 0, &checksum);
        let chunk = json!({
            "type": "chunk",
            "index": 0,
            "count": 1,
            "checksum": checksum,
            "chain": chain,
            "records": records
        });
        let end = json!({
            "type": "end",
            "chunks": 1,
            "records": 1,
            "rootChecksum": chain
        });
        let ndjson = format!("{header}\n{chunk}\n{end}\n");
        let allowed = KNOWLEDGE_SOURCES
            .iter()
            .map(|s| (*s).to_owned())
            .collect::<Vec<_>>();
        let summary = validate_backup_ndjson(&ndjson, &allowed).expect("valid backup");
        assert!(summary.ok);
        assert_eq!(summary.chunks, 1);
        assert_eq!(summary.records, 1);

        let tampered = ndjson.replace("A1", "TAMPERED");
        assert!(validate_backup_ndjson(&tampered, &allowed).is_err());
    }

    #[test]
    fn backup_chunk_index_overflow_is_reported() {
        let records = json!([
            { "id": "r1", "source": "learned", "question": "Q1", "answer": "A1" }
        ]);
        let records_payload = serde_json::to_string(&records).unwrap();
        let checksum = sha256_hex(records_payload.as_bytes());
        let chain = next_backup_chain_hash(INITIAL_CHAIN_HEX, u64::MAX, &checksum);
        let chunk = json!({
            "index": u64::MAX,
            "count": 1,
            "checksum": checksum,
            "chain": chain,
            "records": records
        });
        let allowed = KNOWLEDGE_SOURCES
            .iter()
            .map(|source| (*source).to_owned())
            .collect::<Vec<_>>();

        let result = verify_backup_chunk_line(
            &chunk,
            &records_payload,
            u64::MAX,
            INITIAL_CHAIN_HEX,
            KNOWLEDGE_BACKUP_VERSION,
            &allowed,
        );
        assert_eq!(
            result.err().as_deref(),
            Some("Backup chunk index overflow.")
        );
    }
}
