//! DEMF v2 (Demi Embedded Memory Format) flat in-memory index and 2-stage
//! Hybrid Search + Global BM25 reranker implemented in Rust linear memory.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap, HashSet};

use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use crate::embedding::embed_text_offline;
use crate::nlp::{
    compute_query_coverage, extract_document_identifiers, extract_folded_keyword_tokens,
    fold_vietnamese_text, is_demf_filler_token, tokenize_demf_text,
};
use crate::normalize_l2_in_place;

pub const DEMF_MAGIC: u32 = 0x464d_4544; // 'DEMF'
pub const DEMF_VERSION: u32 = 2;
pub const DEMF_META_STRIDE_U32: usize = 12;

const META_ID_OFFSET: usize = 0;
const META_ID_LEN: usize = 1;
const META_QUESTION_OFFSET: usize = 2;
const META_QUESTION_LEN: usize = 3;
const META_ANSWER_OFFSET: usize = 4;
const META_ANSWER_LEN: usize = 5;
const META_KEYWORDS_OFFSET: usize = 6;
const META_KEYWORDS_LEN: usize = 7;
const META_CATEGORY_OFFSET: usize = 8;
const META_CATEGORY_LEN: usize = 9;
const META_FLAGS: usize = 10;
const META_TOKEN_COUNT: usize = 11;

const SOURCE_CODE_MASK: u32 = 0b11;
const FLAG_ACTIVE: u32 = 1 << 2;
const FLAG_APPROVED: u32 = 1 << 3;

const COMPACT_DEAD_BYTE_MIN: usize = 65_536;
const COMPACT_DEAD_SLOT_MIN: usize = 1024;
const KEYWORD_SEPARATOR: char = '\u{001f}';

pub const DEMF_BM25_K1: f64 = 1.2;
pub const DEMF_BM25_B: f64 = 0.75;
pub const DEMF_LEXICAL_SATURATION_K: f64 = 1.5;
pub const DEMF_STAGE1_MIN_POOL: usize = 30;
pub const DEMF_STAGE1_KEYWORD_RESCUE_LIMIT: usize = 40;
pub const DEMF_VECTOR_WEIGHT: f64 = 0.7;
pub const DEMF_LEXICAL_WEIGHT: f64 = 0.3;
pub const DEMF_RARE_VECTOR_WEIGHT: f64 = 0.45;
pub const DEMF_RARE_LEXICAL_WEIGHT: f64 = 0.55;
pub const DEMF_RARE_CORPUS_MIN_DOCS: usize = 25;

fn next_power_of_two(value: usize) -> usize {
    if value <= 1 {
        1
    } else {
        value.next_power_of_two()
    }
}

fn source_to_code(source: &str) -> Option<u32> {
    match source {
        "bundled" => Some(0),
        "custom" => Some(1),
        "learned" => Some(2),
        "pack" => Some(3),
        _ => None,
    }
}

fn code_to_source(code: u32) -> &'static str {
    match code & SOURCE_CODE_MASK {
        0 => "bundled",
        1 => "custom",
        2 => "learned",
        3 => "pack",
        _ => "learned",
    }
}

fn make_record_lookup_key(source: &str, id: &str) -> String {
    let mut key = String::with_capacity(source.len() + 1 + id.len());
    key.push_str(source);
    key.push('\0');
    key.push_str(id);
    key
}

fn build_slot_lexical_text(question: &str, answer: &str, packed_keywords: &str) -> String {
    let mut parts = Vec::with_capacity(3);
    if !question.is_empty() {
        parts.push(question.to_owned());
    }
    if !answer.is_empty() {
        parts.push(answer.to_owned());
    }
    if !packed_keywords.is_empty() {
        parts.push(packed_keywords.replace(KEYWORD_SEPARATOR, " "));
    }
    parts.join(" ")
}

fn try_normalize_query_vector_l2(vector: &[f32]) -> Option<Vec<f32>> {
    if vector.is_empty() {
        return None;
    }
    let mut copy = vector.to_vec();
    match normalize_l2_in_place(&mut copy, "invalid") {
        Ok(()) => Some(copy),
        Err(_) => None,
    }
}

fn merge_keyword_strings(keywords: &[String], aliases: &[String]) -> String {
    let mut seen = HashSet::new();
    let mut merged = Vec::new();
    for item in keywords.iter().chain(aliases.iter()) {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            continue;
        }
        if seen.insert(trimmed.to_owned()) {
            merged.push(trimmed.to_owned());
        }
    }
    merged.join(&KEYWORD_SEPARATOR.to_string())
}

fn build_record_embedding_input(
    question: &str,
    answer: &str,
    aliases: &[String],
    keywords: &[String],
) -> String {
    let mut parts = Vec::new();
    if !question.trim().is_empty() {
        parts.push(question.trim().to_owned());
    }
    for item in aliases.iter().chain(keywords.iter()) {
        let trimmed = item.trim();
        if !trimmed.is_empty() {
            parts.push(trimmed.to_owned());
        }
    }
    if !answer.trim().is_empty() {
        parts.push(answer.trim().to_owned());
    }
    parts.join(" ")
}

fn is_approved_status(status: Option<&str>) -> bool {
    match status {
        None | Some("") | Some("approved") => true,
        Some(_) => false,
    }
}

fn extract_category_id(category_id: Option<&str>, category: Option<&str>) -> String {
    let id = category_id.unwrap_or("").trim();
    if !id.is_empty() {
        return id.to_owned();
    }
    let cat = category.unwrap_or("").trim();
    if !cat.is_empty() {
        return cat.to_owned();
    }
    "general".to_owned()
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlatKnowledgeRecordInput {
    pub id: String,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub question: String,
    #[serde(default)]
    pub answer: String,
    #[serde(default)]
    pub keywords: Vec<String>,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub category_id: Option<String>,
    #[serde(default)]
    pub category: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub embedding_input: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlatIndexDecodedRecord {
    pub id: String,
    pub source: String,
    pub question: String,
    pub answer: String,
    pub keywords: Vec<String>,
    pub category_id: String,
    pub status: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FlatIndexSearchMatch {
    pub slot: u32,
    pub score: f64,
    pub vector_score: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lexical_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bm25_raw: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched_identifiers: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub question_coverage: Option<f64>,
    pub record: FlatIndexDecodedRecord,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FlatKnowledgeIndexStats {
    pub format: &'static str,
    pub version: u32,
    pub generation_id: Option<String>,
    pub dimensions: usize,
    pub active_records: usize,
    pub slot_count: usize,
    pub slot_capacity: usize,
    pub meta_table_bytes: usize,
    pub utf8_blob_bytes: usize,
    pub utf8_used_bytes: usize,
    pub dead_utf8_bytes: usize,
    pub vector_matrix_bytes: usize,
    pub total_buffer_bytes: usize,
    pub total_tokens: usize,
    pub avg_doc_len: f64,
    pub vocabulary_size: usize,
    pub folded_vocabulary_size: usize,
    pub identifier_count: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RerankCandidateInput {
    pub id: String,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub question: String,
    #[serde(default)]
    pub answer: String,
    #[serde(default)]
    pub keywords: Vec<String>,
    #[serde(default)]
    pub category_id: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub score: f64,
    #[serde(default)]
    pub retrieval_backend: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RerankedCandidateOutput {
    pub id: String,
    pub source: String,
    pub generation_id: String,
    pub question: String,
    pub answer: String,
    pub keywords: Vec<String>,
    pub category_id: String,
    pub status: String,
    pub score: f64,
    pub vector_score: f64,
    pub lexical_score: f64,
    pub bm25_raw: f64,
    pub question_coverage: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched_identifiers: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retrieval_backend: Option<String>,
}

struct Bm25QueryContext {
    corpus_size: usize,
    unique_query_tokens: Vec<String>,
    query_phrase: String,
    folded_query_phrase: String,
    has_phrase_length: bool,
    idf_map: HashMap<String, f64>,
    folded_idf_map: HashMap<String, f64>,
}

struct Bm25ScoreResult {
    bm25_raw: f64,
    lexical_score: f64,
    question_coverage: f64,
    rare_keyword_matched: bool,
}

#[derive(Clone, Copy)]
struct HeapEntry {
    slot: u32,
    score: f64,
}

fn sift_up_min_heap(heap: &mut [HeapEntry], mut index: usize) {
    while index > 0 {
        let parent = (index - 1) >> 1;
        if heap[parent].score <= heap[index].score {
            break;
        }
        heap.swap(parent, index);
        index = parent;
    }
}

fn sift_down_min_heap(heap: &mut [HeapEntry], mut index: usize) {
    let len = heap.len();
    loop {
        let left = index * 2 + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let smallest = if right < len && heap[right].score < heap[left].score {
            right
        } else {
            left
        };
        if heap[index].score <= heap[smallest].score {
            break;
        }
        heap.swap(index, smallest);
        index = smallest;
    }
}

fn push_min_heap(heap: &mut Vec<HeapEntry>, capacity: usize, slot: u32, score: f64) {
    if heap.len() < capacity {
        heap.push(HeapEntry { slot, score });
        let idx = heap.len() - 1;
        sift_up_min_heap(heap, idx);
    } else if capacity > 0 && score > heap[0].score {
        heap[0] = HeapEntry { slot, score };
        sift_down_min_heap(heap, 0);
    }
}

#[wasm_bindgen]
pub struct DemiFlatIndex {
    dimensions: usize,
    initial_slot_capacity: usize,
    initial_blob_capacity: usize,
    meta_table: Vec<u32>,
    utf8_blob: Vec<u8>,
    vector_matrix: Vec<f32>,
    generation_id: Option<String>,
    slot_capacity: usize,
    slot_count: usize,
    active_count: usize,
    blob_used_bytes: usize,
    dead_utf8_bytes: usize,
    total_tokens: usize,
    slot_lookup: HashMap<String, u32>,
    free_slots: Vec<u32>,
    df_map: HashMap<String, u32>,
    folded_df_map: HashMap<String, u32>,
    folded_token_index: HashMap<String, BTreeSet<u32>>,
    identifier_index: HashMap<String, BTreeSet<u32>>,
}

impl DemiFlatIndex {
    pub fn try_new(
        dimensions: usize,
        initial_slot_capacity: usize,
        initial_blob_capacity: usize,
    ) -> Result<Self, String> {
        if !(32..=4096).contains(&dimensions) {
            return Err("Số chiều vector DEMF v2 phải nằm trong khoảng 32–4.096.".into());
        }
        let init_slots = next_power_of_two(initial_slot_capacity.max(16));
        let init_blob = next_power_of_two(initial_blob_capacity.max(256));
        Ok(Self {
            dimensions,
            initial_slot_capacity: init_slots,
            initial_blob_capacity: init_blob,
            meta_table: vec![0u32; init_slots * DEMF_META_STRIDE_U32],
            utf8_blob: Vec::with_capacity(init_blob),
            vector_matrix: vec![0.0f32; init_slots * dimensions],
            generation_id: None,
            slot_capacity: init_slots,
            slot_count: 0,
            active_count: 0,
            blob_used_bytes: 0,
            dead_utf8_bytes: 0,
            total_tokens: 0,
            slot_lookup: HashMap::new(),
            free_slots: Vec::new(),
            df_map: HashMap::new(),
            folded_df_map: HashMap::new(),
            folded_token_index: HashMap::new(),
            identifier_index: HashMap::new(),
        })
    }

    fn ensure_slot_capacity(&mut self, required_slots: usize) {
        if required_slots <= self.slot_capacity {
            return;
        }
        let next_slots = next_power_of_two(required_slots.max(self.slot_capacity * 2));
        self.meta_table.resize(next_slots * DEMF_META_STRIDE_U32, 0);
        self.vector_matrix.resize(next_slots * self.dimensions, 0.0);
        self.slot_capacity = next_slots;
    }

    fn append_utf8_field(&mut self, text: &str) -> (u32, u32) {
        let bytes = text.as_bytes();
        let offset = self.blob_used_bytes;
        if bytes.is_empty() {
            return (offset as u32, 0);
        }
        self.utf8_blob.extend_from_slice(bytes);
        self.blob_used_bytes += bytes.len();
        (offset as u32, bytes.len() as u32)
    }

    fn decode_utf8_slice(&self, offset: u32, len: u32) -> &str {
        if len == 0 {
            return "";
        }
        let start = offset as usize;
        let end = start + len as usize;
        std::str::from_utf8(&self.utf8_blob[start..end]).unwrap_or("")
    }

    fn add_dead_bytes_for_slot(&mut self, meta_base: usize) {
        self.dead_utf8_bytes += (self.meta_table[meta_base + META_ID_LEN]
            + self.meta_table[meta_base + META_QUESTION_LEN]
            + self.meta_table[meta_base + META_ANSWER_LEN]
            + self.meta_table[meta_base + META_KEYWORDS_LEN]
            + self.meta_table[meta_base + META_CATEGORY_LEN]) as usize;
    }

    fn add_slot_lexical_stats(
        &mut self,
        slot: u32,
        question: &str,
        answer: &str,
        packed_keywords: &str,
    ) -> usize {
        let lexical_text = build_slot_lexical_text(question, answer, packed_keywords);
        let tokens = tokenize_demf_text(&lexical_text);
        let token_count = tokens.len();
        self.total_tokens += token_count;

        let mut unique_terms = HashSet::with_capacity(token_count);
        for term in tokens {
            if unique_terms.insert(term.clone()) {
                *self.df_map.entry(term).or_insert(0) += 1;
            }
        }

        for kw in extract_folded_keyword_tokens(&lexical_text) {
            *self.folded_df_map.entry(kw.clone()).or_insert(0) += 1;
            self.folded_token_index.entry(kw).or_default().insert(slot);
        }

        for ident in extract_document_identifiers(&lexical_text) {
            self.identifier_index.entry(ident).or_default().insert(slot);
        }

        token_count
    }

    fn remove_slot_lexical_stats(&mut self, slot: u32) {
        let meta_base = slot as usize * DEMF_META_STRIDE_U32;
        if (self.meta_table[meta_base + META_FLAGS] & FLAG_ACTIVE) == 0 {
            return;
        }
        let old_token_count = self.meta_table[meta_base + META_TOKEN_COUNT] as usize;
        self.total_tokens = self.total_tokens.saturating_sub(old_token_count);

        let old_question = self
            .decode_utf8_slice(
                self.meta_table[meta_base + META_QUESTION_OFFSET],
                self.meta_table[meta_base + META_QUESTION_LEN],
            )
            .to_owned();
        let old_answer = self
            .decode_utf8_slice(
                self.meta_table[meta_base + META_ANSWER_OFFSET],
                self.meta_table[meta_base + META_ANSWER_LEN],
            )
            .to_owned();
        let old_keywords = self
            .decode_utf8_slice(
                self.meta_table[meta_base + META_KEYWORDS_OFFSET],
                self.meta_table[meta_base + META_KEYWORDS_LEN],
            )
            .to_owned();

        let old_lexical_text = build_slot_lexical_text(&old_question, &old_answer, &old_keywords);
        let mut unique_terms = HashSet::new();
        for term in tokenize_demf_text(&old_lexical_text) {
            if unique_terms.insert(term.clone()) {
                if let Some(df) = self.df_map.get_mut(&term) {
                    if *df <= 1 {
                        self.df_map.remove(&term);
                    } else {
                        *df -= 1;
                    }
                }
            }
        }

        for kw in extract_folded_keyword_tokens(&old_lexical_text) {
            if let Some(df) = self.folded_df_map.get_mut(&kw) {
                if *df <= 1 {
                    self.folded_df_map.remove(&kw);
                } else {
                    *df -= 1;
                }
            }
            if let Some(bucket) = self.folded_token_index.get_mut(&kw) {
                bucket.remove(&slot);
                if bucket.is_empty() {
                    self.folded_token_index.remove(&kw);
                }
            }
        }

        for ident in extract_document_identifiers(&old_lexical_text) {
            if let Some(bucket) = self.identifier_index.get_mut(&ident) {
                bucket.remove(&slot);
                if bucket.is_empty() {
                    self.identifier_index.remove(&ident);
                }
            }
        }
    }

    fn copy_active_utf8_slices(
        src_meta: &[u32],
        src_blob: &[u8],
        src_base: usize,
        dst_meta: &mut [u32],
        dst_blob: &mut Vec<u8>,
        dst_base: usize,
    ) {
        const PAIRS: [(usize, usize); 5] = [
            (META_ID_OFFSET, META_ID_LEN),
            (META_QUESTION_OFFSET, META_QUESTION_LEN),
            (META_ANSWER_OFFSET, META_ANSWER_LEN),
            (META_KEYWORDS_OFFSET, META_KEYWORDS_LEN),
            (META_CATEGORY_OFFSET, META_CATEGORY_LEN),
        ];
        for (offset_idx, len_idx) in PAIRS {
            let len = src_meta[src_base + len_idx] as usize;
            let cursor = dst_blob.len() as u32;
            dst_meta[dst_base + offset_idx] = cursor;
            dst_meta[dst_base + len_idx] = len as u32;
            if len > 0 {
                let start = src_meta[src_base + offset_idx] as usize;
                dst_blob.extend_from_slice(&src_blob[start..start + len]);
            }
        }
        dst_meta[dst_base + META_FLAGS] = src_meta[src_base + META_FLAGS];
        dst_meta[dst_base + META_TOKEN_COUNT] = src_meta[src_base + META_TOKEN_COUNT];
    }

    fn compact_utf8_blob_if_needed(&mut self) {
        let dead_slots = self.slot_count.saturating_sub(self.active_count);
        if dead_slots >= COMPACT_DEAD_SLOT_MIN && dead_slots * 2 > self.slot_count {
            self.compact();
            return;
        }
        if self.dead_utf8_bytes < COMPACT_DEAD_BYTE_MIN
            || self.dead_utf8_bytes * 2 <= self.blob_used_bytes
        {
            return;
        }
        let live_estimate = self
            .blob_used_bytes
            .saturating_sub(self.dead_utf8_bytes)
            .max(self.initial_blob_capacity);
        let mut next_blob = Vec::with_capacity(next_power_of_two(live_estimate));
        for slot in 0..self.slot_count {
            let meta_base = slot * DEMF_META_STRIDE_U32;
            if (self.meta_table[meta_base + META_FLAGS] & FLAG_ACTIVE) == 0 {
                continue;
            }
            const PAIRS: [(usize, usize); 5] = [
                (META_ID_OFFSET, META_ID_LEN),
                (META_QUESTION_OFFSET, META_QUESTION_LEN),
                (META_ANSWER_OFFSET, META_ANSWER_LEN),
                (META_KEYWORDS_OFFSET, META_KEYWORDS_LEN),
                (META_CATEGORY_OFFSET, META_CATEGORY_LEN),
            ];
            for (offset_idx, len_idx) in PAIRS {
                let len = self.meta_table[meta_base + len_idx] as usize;
                let cursor = next_blob.len() as u32;
                if len > 0 {
                    let old_offset = self.meta_table[meta_base + offset_idx] as usize;
                    next_blob.extend_from_slice(&self.utf8_blob[old_offset..old_offset + len]);
                }
                self.meta_table[meta_base + offset_idx] = cursor;
            }
        }
        self.blob_used_bytes = next_blob.len();
        self.dead_utf8_bytes = 0;
        self.utf8_blob = next_blob;
    }

    #[allow(clippy::too_many_arguments)]
    fn write_slot_fields(
        &mut self,
        slot: u32,
        id: &str,
        source_code: u32,
        question: &str,
        answer: &str,
        packed_keywords: &str,
        category_id: &str,
        approved: bool,
        embedding_input: &str,
        token_count: usize,
    ) -> Result<(), String> {
        let vector = embed_text_offline(embedding_input, self.dimensions)?;
        let vec_offset = slot as usize * self.dimensions;
        self.vector_matrix[vec_offset..vec_offset + self.dimensions].copy_from_slice(&vector);

        let id_slice = self.append_utf8_field(id);
        let q_slice = self.append_utf8_field(question);
        let a_slice = self.append_utf8_field(answer);
        let kw_slice = self.append_utf8_field(packed_keywords);
        let cat_slice = self.append_utf8_field(category_id);

        let meta_base = slot as usize * DEMF_META_STRIDE_U32;
        self.meta_table[meta_base + META_ID_OFFSET] = id_slice.0;
        self.meta_table[meta_base + META_ID_LEN] = id_slice.1;
        self.meta_table[meta_base + META_QUESTION_OFFSET] = q_slice.0;
        self.meta_table[meta_base + META_QUESTION_LEN] = q_slice.1;
        self.meta_table[meta_base + META_ANSWER_OFFSET] = a_slice.0;
        self.meta_table[meta_base + META_ANSWER_LEN] = a_slice.1;
        self.meta_table[meta_base + META_KEYWORDS_OFFSET] = kw_slice.0;
        self.meta_table[meta_base + META_KEYWORDS_LEN] = kw_slice.1;
        self.meta_table[meta_base + META_CATEGORY_OFFSET] = cat_slice.0;
        self.meta_table[meta_base + META_CATEGORY_LEN] = cat_slice.1;
        self.meta_table[meta_base + META_FLAGS] =
            (source_code & SOURCE_CODE_MASK) | FLAG_ACTIVE | if approved { FLAG_APPROVED } else { 0 };
        self.meta_table[meta_base + META_TOKEN_COUNT] = token_count as u32;
        Ok(())
    }

    pub fn upsert_record(&mut self, input: &FlatKnowledgeRecordInput) -> Result<u32, String> {
        if input.id.is_empty() {
            return Err("Bản ghi DEMF v2 phải có id hợp lệ.".into());
        }
        let source = input.source.as_deref().filter(|s| !s.is_empty()).unwrap_or("learned");
        let source_code = source_to_code(source)
            .ok_or_else(|| format!("Nguồn kiến thức không hợp lệ cho DEMF v2: {source}."))?;

        let key = make_record_lookup_key(source, &input.id);
        let slot = if let Some(&existing_slot) = self.slot_lookup.get(&key) {
            self.remove_slot_lexical_stats(existing_slot);
            self.add_dead_bytes_for_slot(existing_slot as usize * DEMF_META_STRIDE_U32);
            existing_slot
        } else if let Some(reused) = self.free_slots.pop() {
            self.slot_lookup.insert(key, reused);
            self.active_count += 1;
            reused
        } else {
            let next = self.slot_count as u32;
            self.ensure_slot_capacity(self.slot_count + 1);
            self.slot_count += 1;
            self.slot_lookup.insert(key, next);
            self.active_count += 1;
            next
        };

        let packed_keywords = merge_keyword_strings(&input.keywords, &input.aliases);
        let category_id = extract_category_id(input.category_id.as_deref(), input.category.as_deref());
        let approved = is_approved_status(input.status.as_deref());
        let embedding_input = input
            .embedding_input
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| {
                build_record_embedding_input(
                    &input.question,
                    &input.answer,
                    &input.aliases,
                    &input.keywords,
                )
            });

        let token_count =
            self.add_slot_lexical_stats(slot, &input.question, &input.answer, &packed_keywords);
        self.write_slot_fields(
            slot,
            &input.id,
            source_code,
            &input.question,
            &input.answer,
            &packed_keywords,
            &category_id,
            approved,
            &embedding_input,
            token_count,
        )?;
        self.compact_utf8_blob_if_needed();
        Ok(slot)
    }

    pub fn decode_slot(&self, slot: u32) -> Option<FlatIndexDecodedRecord> {
        let idx = slot as usize;
        if idx >= self.slot_count {
            return None;
        }
        let meta_base = idx * DEMF_META_STRIDE_U32;
        let flags = self.meta_table[meta_base + META_FLAGS];
        if (flags & FLAG_ACTIVE) == 0 {
            return None;
        }
        let id = self
            .decode_utf8_slice(
                self.meta_table[meta_base + META_ID_OFFSET],
                self.meta_table[meta_base + META_ID_LEN],
            )
            .to_owned();
        let question = self
            .decode_utf8_slice(
                self.meta_table[meta_base + META_QUESTION_OFFSET],
                self.meta_table[meta_base + META_QUESTION_LEN],
            )
            .to_owned();
        let answer = self
            .decode_utf8_slice(
                self.meta_table[meta_base + META_ANSWER_OFFSET],
                self.meta_table[meta_base + META_ANSWER_LEN],
            )
            .to_owned();
        let packed_keywords = self.decode_utf8_slice(
            self.meta_table[meta_base + META_KEYWORDS_OFFSET],
            self.meta_table[meta_base + META_KEYWORDS_LEN],
        );
        let keywords: Vec<String> = if packed_keywords.is_empty() {
            Vec::new()
        } else {
            packed_keywords
                .split(KEYWORD_SEPARATOR)
                .map(str::to_owned)
                .collect()
        };
        let cat_raw = self.decode_utf8_slice(
            self.meta_table[meta_base + META_CATEGORY_OFFSET],
            self.meta_table[meta_base + META_CATEGORY_LEN],
        );
        let category_id = if cat_raw.is_empty() {
            "general".to_owned()
        } else {
            cat_raw.to_owned()
        };
        let source = code_to_source(flags).to_owned();
        let status = if (flags & FLAG_APPROVED) != 0 {
            "approved".to_owned()
        } else {
            "pending_review".to_owned()
        };
        Some(FlatIndexDecodedRecord {
            id,
            source,
            question,
            answer,
            keywords,
            category_id,
            status,
        })
    }

    fn is_slot_eligible(&self, slot: usize, source_filter: Option<u32>, approved_only: bool) -> bool {
        let flags = self.meta_table[slot * DEMF_META_STRIDE_U32 + META_FLAGS];
        if (flags & FLAG_ACTIVE) == 0 {
            return false;
        }
        if approved_only && (flags & FLAG_APPROVED) == 0 {
            return false;
        }
        if let Some(code) = source_filter {
            if (flags & SOURCE_CODE_MASK) != code {
                return false;
            }
        }
        true
    }

    fn compute_slot_vector_score(&self, slot: usize, unit_query: &[f32]) -> f64 {
        let dims = self.dimensions;
        let offset = slot * dims;
        let slice = &self.vector_matrix[offset..offset + dims];
        let mut dot = 0.0f64;
        let chunks = dims / 8;
        for c in 0..chunks {
            let base = c * 8;
            dot += slice[base] as f64 * unit_query[base] as f64
                + slice[base + 1] as f64 * unit_query[base + 1] as f64
                + slice[base + 2] as f64 * unit_query[base + 2] as f64
                + slice[base + 3] as f64 * unit_query[base + 3] as f64
                + slice[base + 4] as f64 * unit_query[base + 4] as f64
                + slice[base + 5] as f64 * unit_query[base + 5] as f64
                + slice[base + 6] as f64 * unit_query[base + 6] as f64
                + slice[base + 7] as f64 * unit_query[base + 7] as f64;
        }
        for d in (chunks * 8)..dims {
            dot += slice[d] as f64 * unit_query[d] as f64;
        }
        if !dot.is_finite() {
            0.0
        } else {
            dot.clamp(0.0, 1.0)
        }
    }

    fn collect_keyword_rescue_slots(
        &self,
        query_text: &str,
        max_slots: usize,
        source_filter: Option<u32>,
        approved_only: bool,
    ) -> Vec<u32> {
        let keywords = extract_folded_keyword_tokens(query_text);
        if keywords.is_empty() || self.folded_token_index.is_empty() || self.active_count == 0 {
            return Vec::new();
        }
        let n = self.active_count.max(1) as f64;
        let mut hit_scores: HashMap<u32, f64> = HashMap::new();
        for kw in keywords {
            let Some(bucket) = self.folded_token_index.get(&kw) else {
                continue;
            };
            if bucket.is_empty() {
                continue;
            }
            let df = *self.folded_df_map.get(&kw).unwrap_or(&(bucket.len() as u32)) as f64;
            if self.active_count >= DEMF_RARE_CORPUS_MIN_DOCS && df > n * 0.6 {
                continue;
            }
            let idf_weight = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            for &slot in bucket {
                if !self.is_slot_eligible(slot as usize, source_filter, approved_only) {
                    continue;
                }
                *hit_scores.entry(slot).or_insert(0.0) += idf_weight;
            }
        }
        let mut ranked: Vec<(u32, f64)> = hit_scores.into_iter().collect();
        ranked.sort_by(|left, right| {
            right
                .1
                .partial_cmp(&left.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| left.0.cmp(&right.0))
        });
        ranked.into_iter().take(max_slots).map(|(slot, _)| slot).collect()
    }

    fn build_bm25_context(&self, query_text: &str, corpus_size: usize) -> Bm25QueryContext {
        let n = corpus_size.max(1);
        let nf = n as f64;
        let query_tokens = tokenize_demf_text(query_text);
        let mut unique_query_tokens = Vec::new();
        let mut seen = HashSet::new();
        let mut idf_map = HashMap::new();
        let mut folded_idf_map = HashMap::new();

        for qt in &query_tokens {
            if seen.insert(qt.clone()) {
                let df = *self.df_map.get(qt).unwrap_or(&0) as f64;
                idf_map.insert(qt.clone(), (1.0 + (nf - df + 0.5) / (df + 0.5)).ln());
                let fqt = fold_vietnamese_text(qt);
                if !fqt.is_empty() && !folded_idf_map.contains_key(&fqt) {
                    let fdf = *self.folded_df_map.get(&fqt).unwrap_or(&0) as f64;
                    folded_idf_map.insert(fqt, (1.0 + (nf - fdf + 0.5) / (fdf + 0.5)).ln());
                }
                unique_query_tokens.push(qt.clone());
            }
        }

        let query_phrase = query_tokens.join(" ");
        let folded_query_phrase = fold_vietnamese_text(&query_phrase);
        let has_phrase_length = unique_query_tokens.len() >= 2 || query_phrase.encode_utf16().count() >= 5;

        Bm25QueryContext {
            corpus_size: n,
            unique_query_tokens,
            query_phrase,
            folded_query_phrase,
            has_phrase_length,
            idf_map,
            folded_idf_map,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn score_document_bm25_hybrid(
        &self,
        query_text: &str,
        ctx: &Bm25QueryContext,
        avg_doc_len: f64,
        question: &str,
        answer: &str,
        keywords: &[String],
        doc_length_override: usize,
        matched_identifiers: &[String],
    ) -> Bm25ScoreResult {
        let safe_avg_dl = if avg_doc_len.is_finite() && avg_doc_len > 0.0 {
            avg_doc_len.max(1.0)
        } else {
            1.0
        };
        let packed_keywords = keywords.join(&KEYWORD_SEPARATOR.to_string());
        let doc_tokens = tokenize_demf_text(&build_slot_lexical_text(question, answer, &packed_keywords));
        let effective_dl = if doc_length_override > 0 {
            doc_length_override
        } else {
            doc_tokens.len().max(1)
        } as f64;

        let mut tf_map: HashMap<String, f64> = HashMap::new();
        let mut folded_tf_map: HashMap<String, f64> = HashMap::new();
        for tok in doc_tokens {
            *tf_map.entry(tok.clone()).or_insert(0.0) += 1.0;
            let ftok = fold_vietnamese_text(&tok);
            if !ftok.is_empty() {
                *folded_tf_map.entry(ftok).or_insert(0.0) += 1.0;
            }
        }

        let mut bm25_raw = 0.0f64;
        let mut rare_keyword_matched = false;
        let norm_factor =
            DEMF_BM25_K1 * (1.0 - DEMF_BM25_B + DEMF_BM25_B * (effective_dl / safe_avg_dl));
        let rare_df_ceiling = if ctx.corpus_size >= DEMF_RARE_CORPUS_MIN_DOCS {
            ((ctx.corpus_size as f64 * 0.05).floor() as u32).max(2)
        } else {
            0
        };

        for qt in &ctx.unique_query_tokens {
            let fqt = fold_vietnamese_text(qt);
            let is_filler = is_demf_filler_token(qt)
                || (!fqt.is_empty() && is_demf_filler_token(&fqt));
            let mut tf = *tf_map.get(qt).unwrap_or(&0.0);
            let mut idf = *ctx.idf_map.get(qt).unwrap_or(&0.0);
            if tf <= 0.0 && !fqt.is_empty() && !is_filler {
                tf = *folded_tf_map.get(&fqt).unwrap_or(&0.0);
                if tf > 0.0 {
                    idf = *ctx.folded_idf_map.get(&fqt).unwrap_or(&idf);
                }
            }
            if tf <= 0.0 || idf <= 0.0 {
                continue;
            }
            if rare_df_ceiling > 0 && !is_filler && !fqt.is_empty() {
                let fdf = self.folded_df_map.get(&fqt).copied().unwrap_or(u32::MAX);
                if fdf <= rare_df_ceiling {
                    rare_keyword_matched = true;
                }
            }
            let denom = tf + norm_factor;
            if denom > 0.0 {
                bm25_raw += idf * ((tf * (DEMF_BM25_K1 + 1.0)) / denom);
            }
        }

        let mut phrase_bonus = 0.0f64;
        if ctx.has_phrase_length {
            let q_phrase = tokenize_demf_text(question).join(" ");
            let fq_phrase = fold_vietnamese_text(&q_phrase);
            let a_phrase = tokenize_demf_text(answer).join(" ");
            let fa_phrase = fold_vietnamese_text(&a_phrase);
            if (!q_phrase.is_empty() && q_phrase == ctx.query_phrase)
                || (!fq_phrase.is_empty() && fq_phrase == ctx.folded_query_phrase)
            {
                phrase_bonus += 2.5;
            } else if (!q_phrase.is_empty() && q_phrase.contains(&ctx.query_phrase))
                || (!fq_phrase.is_empty() && fq_phrase.contains(&ctx.folded_query_phrase))
            {
                phrase_bonus += 1.5;
            } else if (!a_phrase.is_empty() && a_phrase.contains(&ctx.query_phrase))
                || (!fa_phrase.is_empty() && fa_phrase.contains(&ctx.folded_query_phrase))
            {
                phrase_bonus += 0.8;
            }
        }

        if !matched_identifiers.is_empty() {
            let distinct: HashSet<String> = matched_identifiers
                .iter()
                .map(|ident| fold_vietnamese_text(ident))
                .collect();
            phrase_bonus += 1.5 * distinct.len().min(2) as f64;
        }

        let total_raw = if (bm25_raw + phrase_bonus).is_finite() {
            (bm25_raw + phrase_bonus).max(0.0)
        } else {
            0.0
        };
        let lexical_score = if total_raw > 0.0 {
            (total_raw / (total_raw + DEMF_LEXICAL_SATURATION_K)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        Bm25ScoreResult {
            bm25_raw: total_raw,
            lexical_score,
            question_coverage: compute_query_coverage(query_text, question, answer, keywords),
            rare_keyword_matched,
        }
    }

    /// Unified 2-stage Hybrid Search (Vector cosine + Identifier index +
    /// Folded Vietnamese keyword rescue -> Global BM25 + Exact Phrase + Dynamic weights).
    pub fn search_top_k_text(
        &self,
        query: &str,
        source: Option<&str>,
        limit: usize,
        min_score: f64,
        approved_only: bool,
    ) -> Result<Vec<FlatIndexSearchMatch>, String> {
        let source_filter = match source {
            Some(s) => Some(
                source_to_code(s)
                    .ok_or_else(|| format!("Nguồn kiến thức không hợp lệ cho DEMF v2: {s}."))?,
            ),
            None => None,
        };
        if !(1..=5000).contains(&limit) {
            return Err("Giới hạn Top-K tìm kiếm DEMF v2 không hợp lệ.".into());
        }
        if !min_score.is_finite() || !(-1.0..=1.0).contains(&min_score) {
            return Err("Ngưỡng điểm minScore DEMF v2 không hợp lệ.".into());
        }
        if self.active_count == 0 || query.trim().is_empty() {
            return Ok(Vec::new());
        }

        let query_vec = embed_text_offline(query, self.dimensions)?;
        let unit_query = try_normalize_query_vector_l2(&query_vec);
        let stage1_limit = DEMF_STAGE1_MIN_POOL.max(limit);
        let mut heap: Vec<HeapEntry> = Vec::with_capacity(stage1_limit);

        if let Some(ref unit_q) = unit_query {
            for slot in 0..self.slot_count {
                if !self.is_slot_eligible(slot, source_filter, approved_only) {
                    continue;
                }
                let score = self.compute_slot_vector_score(slot, unit_q);
                push_min_heap(&mut heap, stage1_limit, slot as u32, score);
            }
        }

        let mut candidate_pool: HashMap<u32, (f64, Vec<String>)> = HashMap::new();
        for entry in heap {
            candidate_pool.insert(entry.slot, (entry.score, Vec::new()));
        }

        for ident in extract_document_identifiers(query) {
            let Some(bucket) = self.identifier_index.get(&ident) else {
                continue;
            };
            for &slot in bucket {
                if !self.is_slot_eligible(slot as usize, source_filter, approved_only) {
                    continue;
                }
                let entry = candidate_pool.entry(slot).or_insert_with(|| {
                    let v = unit_query
                        .as_deref()
                        .map(|uq| self.compute_slot_vector_score(slot as usize, uq))
                        .unwrap_or(0.0);
                    (v, Vec::new())
                });
                entry.1.push(ident.clone());
            }
        }

        for slot in self.collect_keyword_rescue_slots(
            query,
            DEMF_STAGE1_KEYWORD_RESCUE_LIMIT.max(limit),
            source_filter,
            approved_only,
        ) {
            candidate_pool.entry(slot).or_insert_with(|| {
                let v = unit_query
                    .as_deref()
                    .map(|uq| self.compute_slot_vector_score(slot as usize, uq))
                    .unwrap_or(0.0);
                (v, Vec::new())
            });
        }

        if candidate_pool.is_empty() {
            return Ok(Vec::new());
        }

        let n = self.active_count;
        let avg_doc_len = if n > 0 {
            (self.total_tokens as f64 / n as f64).max(1.0)
        } else {
            1.0
        };
        let bm25_ctx = self.build_bm25_context(query, n);
        let mut matches = Vec::with_capacity(candidate_pool.len());

        for (slot, (vector_score, matched_idents)) in candidate_pool {
            let Some(decoded) = self.decode_slot(slot) else {
                continue;
            };
            let dl = self.meta_table[slot as usize * DEMF_META_STRIDE_U32 + META_TOKEN_COUNT] as usize;
            let bm25 = self.score_document_bm25_hybrid(
                query,
                &bm25_ctx,
                avg_doc_len,
                &decoded.question,
                &decoded.answer,
                &decoded.keywords,
                dl,
                &matched_idents,
            );
            let base_combined =
                DEMF_VECTOR_WEIGHT * vector_score + DEMF_LEXICAL_WEIGHT * bm25.lexical_score;
            let combined = if unit_query.is_some() {
                if bm25.rare_keyword_matched {
                    base_combined.max(
                        DEMF_RARE_VECTOR_WEIGHT * vector_score
                            + DEMF_RARE_LEXICAL_WEIGHT * bm25.lexical_score,
                    )
                } else {
                    base_combined
                }
            } else {
                bm25.lexical_score
            };
            let final_score = if combined.is_finite() {
                combined.clamp(0.0, 1.0)
            } else {
                0.0
            };
            if final_score < min_score {
                continue;
            }
            let dedup_idents = if matched_idents.is_empty() {
                None
            } else {
                let mut seen = HashSet::new();
                let mut out = Vec::new();
                for ident in matched_idents {
                    if seen.insert(ident.clone()) {
                        out.push(ident);
                    }
                }
                Some(out)
            };
            matches.push(FlatIndexSearchMatch {
                slot,
                score: final_score,
                vector_score,
                lexical_score: Some(bm25.lexical_score),
                bm25_raw: Some(bm25.bm25_raw),
                matched_identifiers: dedup_idents,
                question_coverage: Some(bm25.question_coverage),
                record: decoded,
            });
        }

        matches.sort_by(|left, right| {
            right
                .score
                .partial_cmp(&left.score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| {
                    right
                        .lexical_score
                        .unwrap_or(0.0)
                        .partial_cmp(&left.lexical_score.unwrap_or(0.0))
                        .unwrap_or(Ordering::Equal)
                })
                .then_with(|| {
                    right
                        .vector_score
                        .partial_cmp(&left.vector_score)
                        .unwrap_or(Ordering::Equal)
                })
                .then_with(|| left.record.source.cmp(&right.record.source))
                .then_with(|| left.record.id.cmp(&right.record.id))
        });
        matches.truncate(limit);
        Ok(matches)
    }

    /// Vector-only Top-K cosine scan over Rust linear memory.
    pub fn search_top_k_vector(
        &self,
        query_vec: &[f32],
        source: Option<&str>,
        limit: usize,
        min_score: f64,
        approved_only: bool,
    ) -> Result<Vec<FlatIndexSearchMatch>, String> {
        let source_filter = match source {
            Some(s) => Some(
                source_to_code(s)
                    .ok_or_else(|| format!("Nguồn kiến thức không hợp lệ cho DEMF v2: {s}."))?,
            ),
            None => None,
        };
        if !(1..=5000).contains(&limit) {
            return Err("Giới hạn Top-K tìm kiếm DEMF v2 không hợp lệ.".into());
        }
        if query_vec.len() != self.dimensions {
            return Err("Vector truy vấn không khớp số chiều DEMF v2.".into());
        }
        if !min_score.is_finite() || !(-1.0..=1.0).contains(&min_score) {
            return Err("Ngưỡng điểm minScore DEMF v2 không hợp lệ.".into());
        }
        if self.active_count == 0 {
            return Ok(Vec::new());
        }
        let Some(unit_q) = try_normalize_query_vector_l2(query_vec) else {
            return Ok(Vec::new());
        };

        let mut heap: Vec<HeapEntry> = Vec::with_capacity(limit);
        for slot in 0..self.slot_count {
            if !self.is_slot_eligible(slot, source_filter, approved_only) {
                continue;
            }
            let score = self.compute_slot_vector_score(slot, &unit_q);
            if score < min_score {
                continue;
            }
            push_min_heap(&mut heap, limit, slot as u32, score);
        }

        let mut matches = Vec::with_capacity(heap.len());
        for entry in heap {
            if let Some(decoded) = self.decode_slot(entry.slot) {
                matches.push(FlatIndexSearchMatch {
                    slot: entry.slot,
                    score: entry.score,
                    vector_score: entry.score,
                    lexical_score: None,
                    bm25_raw: None,
                    matched_identifiers: None,
                    question_coverage: None,
                    record: decoded,
                });
            }
        }
        matches.sort_by(|left, right| {
            right
                .score
                .partial_cmp(&left.score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| left.record.source.cmp(&right.record.source))
                .then_with(|| left.record.id.cmp(&right.record.id))
        });
        Ok(matches)
    }

    pub fn rerank_candidates(
        &self,
        generation_id: &str,
        query: &str,
        base_results: &[RerankCandidateInput],
        source: Option<&str>,
        limit: usize,
        min_score: f64,
    ) -> Result<Vec<RerankedCandidateOutput>, String> {
        let source_filter = match source {
            Some(s) => Some(
                source_to_code(s)
                    .ok_or_else(|| format!("Nguồn kiến thức không hợp lệ cho DEMF v2: {s}."))?,
            ),
            None => None,
        };
        let n = self.active_count.max(base_results.len()).max(1);
        let avg_doc_len = if self.active_count > 0 {
            self.total_tokens as f64 / self.active_count as f64
        } else {
            20.0
        };
        let bm25_ctx = self.build_bm25_context(query, n);

        struct PoolItem {
            id: String,
            source: String,
            question: String,
            answer: String,
            keywords: Vec<String>,
            category_id: String,
            status: String,
            vector_score: f64,
            matched_idents: Vec<String>,
            retrieval_backend: Option<String>,
        }

        let mut pool: HashMap<String, PoolItem> = HashMap::new();
        for item in base_results {
            let src = item
                .source
                .as_deref()
                .filter(|s| !s.is_empty())
                .unwrap_or("learned");
            let key = make_record_lookup_key(src, &item.id);
            let v = if item.score.is_finite() {
                item.score.clamp(0.0, 1.0)
            } else {
                0.0
            };
            pool.insert(
                key,
                PoolItem {
                    id: item.id.clone(),
                    source: src.to_owned(),
                    question: item.question.clone(),
                    answer: item.answer.clone(),
                    keywords: item.keywords.clone(),
                    category_id: item.category_id.clone().unwrap_or_else(|| "general".into()),
                    status: item.status.clone().unwrap_or_else(|| "approved".into()),
                    vector_score: v,
                    matched_idents: Vec::new(),
                    retrieval_backend: item.retrieval_backend.clone(),
                },
            );
        }

        for ident in extract_document_identifiers(query) {
            let Some(bucket) = self.identifier_index.get(&ident) else {
                continue;
            };
            for &slot in bucket {
                if !self.is_slot_eligible(slot as usize, source_filter, true) {
                    continue;
                }
                let Some(decoded) = self.decode_slot(slot) else {
                    continue;
                };
                let key = make_record_lookup_key(&decoded.source, &decoded.id);
                let item = pool.entry(key).or_insert_with(|| PoolItem {
                    id: decoded.id,
                    source: decoded.source,
                    question: decoded.question,
                    answer: decoded.answer,
                    keywords: decoded.keywords,
                    category_id: decoded.category_id,
                    status: decoded.status,
                    vector_score: 0.45,
                    matched_idents: Vec::new(),
                    retrieval_backend: Some("demf-v2".into()),
                });
                item.matched_idents.push(ident.clone());
            }
        }

        for slot in self.collect_keyword_rescue_slots(
            query,
            DEMF_STAGE1_KEYWORD_RESCUE_LIMIT.max(limit),
            source_filter,
            true,
        ) {
            let Some(decoded) = self.decode_slot(slot) else {
                continue;
            };
            let key = make_record_lookup_key(&decoded.source, &decoded.id);
            pool.entry(key).or_insert_with(|| PoolItem {
                id: decoded.id,
                source: decoded.source,
                question: decoded.question,
                answer: decoded.answer,
                keywords: decoded.keywords,
                category_id: decoded.category_id,
                status: decoded.status,
                vector_score: 0.0,
                matched_idents: Vec::new(),
                retrieval_backend: Some("demf-v2".into()),
            });
        }

        let mut reranked = Vec::with_capacity(pool.len());
        for (_, item) in pool {
            let bm25 = self.score_document_bm25_hybrid(
                query,
                &bm25_ctx,
                avg_doc_len,
                &item.question,
                &item.answer,
                &item.keywords,
                0,
                &item.matched_idents,
            );
            let base_combined =
                DEMF_VECTOR_WEIGHT * item.vector_score + DEMF_LEXICAL_WEIGHT * bm25.lexical_score;
            let combined = if item.vector_score > 0.0 {
                if bm25.rare_keyword_matched {
                    base_combined.max(
                        DEMF_RARE_VECTOR_WEIGHT * item.vector_score
                            + DEMF_RARE_LEXICAL_WEIGHT * bm25.lexical_score,
                    )
                } else {
                    base_combined
                }
            } else {
                bm25.lexical_score
            };
            let final_score = if combined.is_finite() {
                combined.clamp(0.0, 1.0)
            } else {
                0.0
            };
            if final_score < min_score {
                continue;
            }
            let dedup_idents = if item.matched_idents.is_empty() {
                None
            } else {
                let mut seen = HashSet::new();
                let mut out = Vec::new();
                for ident in item.matched_idents {
                    if seen.insert(ident.clone()) {
                        out.push(ident);
                    }
                }
                Some(out)
            };
            reranked.push(RerankedCandidateOutput {
                id: item.id,
                source: item.source,
                generation_id: generation_id.to_owned(),
                question: item.question,
                answer: item.answer,
                keywords: item.keywords,
                category_id: item.category_id,
                status: item.status,
                score: final_score,
                vector_score: item.vector_score,
                lexical_score: bm25.lexical_score,
                bm25_raw: bm25.bm25_raw,
                question_coverage: bm25.question_coverage,
                matched_identifiers: dedup_idents,
                retrieval_backend: item.retrieval_backend,
            });
        }

        reranked.sort_by(|left, right| {
            right
                .score
                .partial_cmp(&left.score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| {
                    right
                        .lexical_score
                        .partial_cmp(&left.lexical_score)
                        .unwrap_or(Ordering::Equal)
                })
                .then_with(|| {
                    right
                        .vector_score
                        .partial_cmp(&left.vector_score)
                        .unwrap_or(Ordering::Equal)
                })
        });
        reranked.truncate(limit);
        Ok(reranked)
    }

    pub fn memory_stats(&self) -> FlatKnowledgeIndexStats {
        let meta_table_bytes = self.meta_table.len() * std::mem::size_of::<u32>();
        let utf8_blob_bytes = self.utf8_blob.capacity();
        let vector_matrix_bytes = self.vector_matrix.len() * std::mem::size_of::<f32>();
        let avg_doc_len = if self.active_count > 0 {
            self.total_tokens as f64 / self.active_count as f64
        } else {
            0.0
        };
        FlatKnowledgeIndexStats {
            format: "DEMF",
            version: DEMF_VERSION,
            generation_id: self.generation_id.clone(),
            dimensions: self.dimensions,
            active_records: self.active_count,
            slot_count: self.slot_count,
            slot_capacity: self.slot_capacity,
            meta_table_bytes,
            utf8_blob_bytes,
            utf8_used_bytes: self.blob_used_bytes,
            dead_utf8_bytes: self.dead_utf8_bytes,
            vector_matrix_bytes,
            total_buffer_bytes: meta_table_bytes + utf8_blob_bytes + vector_matrix_bytes,
            total_tokens: self.total_tokens,
            avg_doc_len,
            vocabulary_size: self.df_map.len(),
            folded_vocabulary_size: self.folded_df_map.len(),
            identifier_count: self.identifier_index.len(),
        }
    }
}

#[wasm_bindgen]
impl DemiFlatIndex {
    #[wasm_bindgen(constructor)]
    pub fn new(
        dimensions: usize,
        initial_slot_capacity: usize,
        initial_blob_capacity: usize,
    ) -> Result<DemiFlatIndex, JsValue> {
        Self::try_new(dimensions, initial_slot_capacity, initial_blob_capacity)
            .map_err(|error| JsValue::from_str(&error))
    }

    #[wasm_bindgen(getter)]
    pub fn dimensions(&self) -> usize {
        self.dimensions
    }

    #[wasm_bindgen(getter)]
    pub fn generation_id(&self) -> Option<String> {
        self.generation_id.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn count(&self) -> usize {
        self.active_count
    }

    #[wasm_bindgen(getter)]
    pub fn slot_count(&self) -> usize {
        self.slot_count
    }

    #[wasm_bindgen(getter)]
    pub fn slot_capacity(&self) -> usize {
        self.slot_capacity
    }

    #[wasm_bindgen(getter)]
    pub fn utf8_used_bytes(&self) -> usize {
        self.blob_used_bytes
    }

    #[wasm_bindgen(getter)]
    pub fn dead_utf8_bytes(&self) -> usize {
        self.dead_utf8_bytes
    }

    #[wasm_bindgen(getter)]
    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    #[wasm_bindgen(getter)]
    pub fn avg_doc_len(&self) -> f64 {
        if self.active_count > 0 {
            self.total_tokens as f64 / self.active_count as f64
        } else {
            0.0
        }
    }

    #[wasm_bindgen(getter)]
    pub fn vocabulary_size(&self) -> usize {
        self.df_map.len()
    }

    #[wasm_bindgen(getter)]
    pub fn folded_vocabulary_size(&self) -> usize {
        self.folded_df_map.len()
    }

    #[wasm_bindgen(getter)]
    pub fn identifier_count(&self) -> usize {
        self.identifier_index.len()
    }

    // Zero-copy linear memory descriptors for TypedArray views in JS/Worker.
    pub fn meta_table_ptr(&self) -> *const u32 {
        self.meta_table.as_ptr()
    }

    pub fn meta_table_len(&self) -> usize {
        self.meta_table.len()
    }

    pub fn utf8_blob_ptr(&self) -> *const u8 {
        self.utf8_blob.as_ptr()
    }

    pub fn utf8_blob_len(&self) -> usize {
        self.utf8_blob.len()
    }

    pub fn vector_matrix_ptr(&self) -> *const f32 {
        self.vector_matrix.as_ptr()
    }

    pub fn vector_matrix_len(&self) -> usize {
        self.vector_matrix.len()
    }

    pub fn clear(&mut self, generation_id: Option<String>) {
        self.generation_id = generation_id;
        self.slot_count = 0;
        self.active_count = 0;
        self.blob_used_bytes = 0;
        self.dead_utf8_bytes = 0;
        self.total_tokens = 0;
        self.slot_lookup.clear();
        self.free_slots.clear();
        self.df_map.clear();
        self.folded_df_map.clear();
        self.folded_token_index.clear();
        self.identifier_index.clear();

        if self.slot_capacity != self.initial_slot_capacity {
            self.slot_capacity = self.initial_slot_capacity;
            self.meta_table = vec![0u32; self.slot_capacity * DEMF_META_STRIDE_U32];
            self.vector_matrix = vec![0.0f32; self.slot_capacity * self.dimensions];
        } else {
            self.meta_table.fill(0);
            self.vector_matrix.fill(0.0);
        }

        self.utf8_blob.clear();
        if self.utf8_blob.capacity() > self.initial_blob_capacity * 2 {
            self.utf8_blob.shrink_to(self.initial_blob_capacity);
        }
    }

    pub fn compact(&mut self) {
        if self.active_count == 0 {
            let gen = self.generation_id.clone();
            self.clear(gen);
            return;
        }
        let next_slot_capacity = next_power_of_two(self.active_count).max(self.initial_slot_capacity);
        let live_blob_est = self
            .blob_used_bytes
            .saturating_sub(self.dead_utf8_bytes)
            .max(self.initial_blob_capacity);

        let mut next_meta = vec![0u32; next_slot_capacity * DEMF_META_STRIDE_U32];
        let mut next_blob = Vec::with_capacity(next_power_of_two(live_blob_est));
        let mut next_vectors = vec![0.0f32; next_slot_capacity * self.dimensions];

        self.slot_lookup.clear();
        self.free_slots.clear();

        let mut slot_remap: HashMap<u32, u32> = HashMap::with_capacity(self.active_count);
        let mut next_slot: u32 = 0;

        for old_slot in 0..self.slot_count {
            let old_meta_base = old_slot * DEMF_META_STRIDE_U32;
            let flags = self.meta_table[old_meta_base + META_FLAGS];
            if (flags & FLAG_ACTIVE) == 0 {
                continue;
            }
            let new_meta_base = next_slot as usize * DEMF_META_STRIDE_U32;
            Self::copy_active_utf8_slices(
                &self.meta_table,
                &self.utf8_blob,
                old_meta_base,
                &mut next_meta,
                &mut next_blob,
                new_meta_base,
            );
            let old_vec_base = old_slot * self.dimensions;
            let new_vec_base = next_slot as usize * self.dimensions;
            next_vectors[new_vec_base..new_vec_base + self.dimensions]
                .copy_from_slice(&self.vector_matrix[old_vec_base..old_vec_base + self.dimensions]);

            let source = code_to_source(flags);
            let id_start = next_meta[new_meta_base + META_ID_OFFSET] as usize;
            let id_end = id_start + next_meta[new_meta_base + META_ID_LEN] as usize;
            let id = std::str::from_utf8(&next_blob[id_start..id_end]).unwrap_or("");
            self.slot_lookup.insert(make_record_lookup_key(source, id), next_slot);
            slot_remap.insert(old_slot as u32, next_slot);
            next_slot += 1;
        }

        let remap_index = |map: &mut HashMap<String, BTreeSet<u32>>| {
            let mut empty_keys = Vec::new();
            for (k, bucket) in map.iter_mut() {
                let mut remapped = BTreeSet::new();
                for old_slot in bucket.iter() {
                    if let Some(&new_slot) = slot_remap.get(old_slot) {
                        remapped.insert(new_slot);
                    }
                }
                if remapped.is_empty() {
                    empty_keys.push(k.clone());
                } else {
                    *bucket = remapped;
                }
            }
            for k in empty_keys {
                map.remove(&k);
            }
        };

        remap_index(&mut self.identifier_index);
        remap_index(&mut self.folded_token_index);

        self.meta_table = next_meta;
        self.utf8_blob = next_blob;
        self.vector_matrix = next_vectors;
        self.slot_capacity = next_slot_capacity;
        self.slot_count = next_slot as usize;
        self.active_count = next_slot as usize;
        self.blob_used_bytes = self.utf8_blob.len();
        self.dead_utf8_bytes = 0;
    }

    pub fn has_record(&self, source: &str, id: &str) -> bool {
        self.slot_lookup.contains_key(&make_record_lookup_key(source, id))
    }

    pub fn get_token_count_for_slot(&self, slot: u32) -> u32 {
        let idx = slot as usize;
        if idx >= self.slot_count {
            return 0;
        }
        let meta_base = idx * DEMF_META_STRIDE_U32;
        if (self.meta_table[meta_base + META_FLAGS] & FLAG_ACTIVE) == 0 {
            return 0;
        }
        self.meta_table[meta_base + META_TOKEN_COUNT]
    }

    pub fn delete_record(&mut self, source: &str, id: &str) -> bool {
        if source.is_empty() || id.is_empty() {
            return false;
        }
        let key = make_record_lookup_key(source, id);
        let Some(slot) = self.slot_lookup.remove(&key) else {
            return false;
        };
        let meta_base = slot as usize * DEMF_META_STRIDE_U32;
        self.remove_slot_lexical_stats(slot);
        self.add_dead_bytes_for_slot(meta_base);
        self.meta_table[meta_base + META_FLAGS] = 0;
        self.meta_table[meta_base + META_TOKEN_COUNT] = 0;
        let vec_start = slot as usize * self.dimensions;
        self.vector_matrix[vec_start..vec_start + self.dimensions].fill(0.0);
        self.free_slots.push(slot);
        self.active_count = self.active_count.saturating_sub(1);
        if self.active_count == 0 {
            let gen = self.generation_id.clone();
            self.clear(gen);
        } else {
            self.compact_utf8_blob_if_needed();
        }
        true
    }

    pub fn upsert_record_json(&mut self, record_json: &str) -> Result<u32, JsValue> {
        let input: FlatKnowledgeRecordInput = serde_json::from_str(record_json)
            .map_err(|error| JsValue::from_str(&format!("Invalid DEMF record JSON: {error}")))?;
        self.upsert_record(&input)
            .map_err(|error| JsValue::from_str(&error))
    }

    pub fn bulk_load_begin(&mut self, generation_id: String, reserve_slots: usize) {
        self.clear(Some(generation_id));
        if reserve_slots > 0 {
            self.ensure_slot_capacity(reserve_slots);
        }
    }

    pub fn bulk_load_json_chunk(&mut self, records_json: &str) -> Result<u32, JsValue> {
        let records: Vec<FlatKnowledgeRecordInput> = serde_json::from_str(records_json)
            .map_err(|error| JsValue::from_str(&format!("Invalid DEMF bulk JSON: {error}")))?;
        let mut loaded: u32 = 0;
        for record in &records {
            self.upsert_record(record)
                .map_err(|error| JsValue::from_str(&error))?;
            loaded += 1;
        }
        Ok(loaded)
    }

    pub fn decode_slot_json(&self, slot: u32) -> Result<Option<String>, JsValue> {
        match self.decode_slot(slot) {
            Some(decoded) => serde_json::to_string(&decoded)
                .map(Some)
                .map_err(|error| JsValue::from_str(&format!("Cannot encode slot: {error}"))),
            None => Ok(None),
        }
    }

    pub fn get_memory_stats_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.memory_stats())
            .map_err(|error| JsValue::from_str(&format!("Cannot encode stats: {error}")))
    }

    pub fn search_top_k_text_json(
        &self,
        query: &str,
        source: Option<String>,
        limit: usize,
        min_score: f64,
        approved_only: bool,
    ) -> Result<String, JsValue> {
        let matches = self
            .search_top_k_text(query, source.as_deref(), limit, min_score, approved_only)
            .map_err(|error| JsValue::from_str(&error))?;
        serde_json::to_string(&matches)
            .map_err(|error| JsValue::from_str(&format!("Cannot encode search matches: {error}")))
    }

    pub fn search_top_k_vector_json(
        &self,
        query_vec: Vec<f32>,
        source: Option<String>,
        limit: usize,
        min_score: f64,
        approved_only: bool,
    ) -> Result<String, JsValue> {
        let matches = self
            .search_top_k_vector(&query_vec, source.as_deref(), limit, min_score, approved_only)
            .map_err(|error| JsValue::from_str(&error))?;
        serde_json::to_string(&matches)
            .map_err(|error| JsValue::from_str(&format!("Cannot encode vector matches: {error}")))
    }

    pub fn rerank_candidates_json(
        &self,
        generation_id: &str,
        query: &str,
        candidates_json: &str,
        source: Option<String>,
        limit: usize,
        min_score: f64,
    ) -> Result<String, JsValue> {
        let candidates: Vec<RerankCandidateInput> = serde_json::from_str(candidates_json)
            .map_err(|error| JsValue::from_str(&format!("Invalid rerank candidates: {error}")))?;
        let reranked = self
            .rerank_candidates(
                generation_id,
                query,
                &candidates,
                source.as_deref(),
                limit,
                min_score,
            )
            .map_err(|error| JsValue::from_str(&error))?;
        serde_json::to_string(&reranked)
            .map_err(|error| JsValue::from_str(&format!("Cannot encode reranked results: {error}")))
    }

    pub fn df_get(&self, term: &str) -> u32 {
        self.df_map.get(term).copied().unwrap_or(0)
    }

    pub fn folded_df_get(&self, term: &str) -> u32 {
        self.folded_df_map.get(term).copied().unwrap_or(0)
    }

    pub fn identifier_slots(&self, ident: &str) -> Vec<u32> {
        self.identifier_index
            .get(ident)
            .map(|set| set.iter().copied().collect())
            .unwrap_or_default()
    }

    pub fn folded_token_slots(&self, term: &str) -> Vec<u32> {
        self.folded_token_index
            .get(term)
            .map(|set| set.iter().copied().collect())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_record(id: &str, source: &str, question: &str, answer: &str) -> FlatKnowledgeRecordInput {
        FlatKnowledgeRecordInput {
            id: id.into(),
            source: Some(source.into()),
            question: question.into(),
            answer: answer.into(),
            keywords: vec![],
            aliases: vec![],
            category_id: Some("general".into()),
            category: None,
            status: Some("approved".into()),
            embedding_input: None,
        }
    }

    #[test]
    fn upsert_delete_and_compact_reclaim_slots_and_preserve_indexes() {
        let mut index = DemiFlatIndex::try_new(128, 16, 256).unwrap();
        index
            .upsert_record(&make_record(
                "r1",
                "learned",
                "Điều 15 Nghị định 12/2024/NĐ-CP quy định gì?",
                "Quy định mức phạt vi phạm hành chính.",
            ))
            .unwrap();
        index
            .upsert_record(&make_record(
                "r2",
                "learned",
                "Thủ tục đăng ký tạm trú",
                "Cần chuẩn bị giấy tờ tùy thân.",
            ))
            .unwrap();
        assert_eq!(index.active_count, 2);
        assert!(index.identifier_index.contains_key("12/2024/nd-cp"));
        assert!(index.folded_token_index.contains_key("dieu"));

        // Update r1 to generate dead UTF-8 bytes, delete r2 to leave a tombstone.
        index
            .upsert_record(&make_record(
                "r1",
                "learned",
                "Điều 15 Nghị định 12/2024/NĐ-CP mới",
                "Quy định mới cập nhật.",
            ))
            .unwrap();
        assert!(index.dead_utf8_bytes > 0);
        assert!(index.delete_record("learned", "r2"));
        assert_eq!(index.active_count, 1);

        index.compact();
        assert_eq!(index.slot_count, 1);
        assert_eq!(index.dead_utf8_bytes, 0);
        assert!(index.has_record("learned", "r1"));
        assert!(!index.has_record("learned", "r2"));
        let id_slots = index.identifier_slots("12/2024/nd-cp");
        assert_eq!(id_slots, vec![0]);
    }

    #[test]
    fn hybrid_search_rescues_paraphrased_and_diacritic_free_demi_entry() {
        let mut index = DemiFlatIndex::try_new(128, 64, 4096).unwrap();
        index
            .upsert_record(&make_record(
                "demi-intro",
                "learned",
                "DEMI là gì?",
                "DEMI là trợ lý AI đa lĩnh vực chạy cục bộ trên trình duyệt.",
            ))
            .unwrap();
        for i in 0..40 {
            index
                .upsert_record(&make_record(
                    &format!("filler-{i}"),
                    "bundled",
                    &format!("Giới thiệu ngắn gọn về chủ đề số {i} giúp tôi"),
                    &format!("Nội dung chung chung về chủ đề số {i}."),
                ))
                .unwrap();
        }

        let paraphrased = index
            .search_top_k_text("Giới thiệu ngắn gọn về trợ lý DEMI giúp tôi", None, 5, 0.05, true)
            .unwrap();
        assert!(!paraphrased.is_empty());
        assert_eq!(paraphrased[0].record.id, "demi-intro");

        let no_accents = index
            .search_top_k_text("tro ly demi la gi", None, 5, 0.05, true)
            .unwrap();
        assert!(!no_accents.is_empty());
        assert_eq!(no_accents[0].record.id, "demi-intro");
    }

    #[test]
    fn dynamic_weights_switch_to_45_55_for_rare_keyword_on_large_corpus() {
        let mut index = DemiFlatIndex::try_new(128, 64, 4096).unwrap();
        index
            .upsert_record(&make_record(
                "rare-doc",
                "learned",
                "ZephryxCore là hệ thống gì?",
                "ZephryxCore là bộ máy chỉ mục hiếm gặp.",
            ))
            .unwrap();
        for i in 0..30 {
            index
                .upsert_record(&make_record(
                    &format!("common-{i}"),
                    "bundled",
                    &format!("Hệ thống phổ biến số {i}"),
                    &format!("Giải thích chung về hệ thống số {i}."),
                ))
                .unwrap();
        }

        let matches = index
            .search_top_k_text("hệ thống ZephryxCore", None, 3, 0.05, true)
            .unwrap();
        assert_eq!(matches[0].record.id, "rare-doc");
        let m = &matches[0];
        let lex = m.lexical_score.unwrap();
        let base = DEMF_VECTOR_WEIGHT * m.vector_score + DEMF_LEXICAL_WEIGHT * lex;
        let rare = DEMF_RARE_VECTOR_WEIGHT * m.vector_score + DEMF_RARE_LEXICAL_WEIGHT * lex;
        assert!((m.score - base.max(rare).clamp(0.0, 1.0)).abs() < 1e-9);
    }

    #[test]
    fn small_corpus_keeps_exact_70_30_blend() {
        let mut index = DemiFlatIndex::try_new(128, 16, 1024).unwrap();
        index
            .upsert_record(&make_record(
                "a",
                "learned",
                "Cài đặt môi trường Rust",
                "Dùng rustup và wasm-pack để biên dịch.",
            ))
            .unwrap();
        index
            .upsert_record(&make_record(
                "b",
                "learned",
                "Nấu phở bò truyền thống",
                "Ninh xương ống cùng quế hồi thảo quả.",
            ))
            .unwrap();

        let matches = index
            .search_top_k_text("cài đặt Rust wasm-pack", None, 2, 0.05, true)
            .unwrap();
        assert_eq!(matches[0].record.id, "a");
        let m = &matches[0];
        let expected =
            (DEMF_VECTOR_WEIGHT * m.vector_score + DEMF_LEXICAL_WEIGHT * m.lexical_score.unwrap())
                .clamp(0.0, 1.0);
        assert!((m.score - expected).abs() < 1e-9);
    }

    #[test]
    fn pure_lexical_scoring_works_without_vector() {
        let mut index = DemiFlatIndex::try_new(128, 16, 1024).unwrap();
        index
            .upsert_record(&make_record(
                "law-1",
                "learned",
                "Điều 15 Nghị định 12/2024/NĐ-CP",
                "Quy định mức xử phạt.",
            ))
            .unwrap();
        // Force empty vector via direct fill to verify zero-norm fallback.
        index.vector_matrix.fill(0.0);
        let reranked = index
            .rerank_candidates("gen-1", "dieu 15 12/2024/nd-cp", &[], None, 5, 0.05)
            .unwrap();
        assert_eq!(reranked.len(), 1);
        assert_eq!(reranked[0].id, "law-1");
        assert_eq!(reranked[0].vector_score, 0.45);
        assert!(reranked[0].lexical_score > 0.5);
    }

    #[test]
    fn pure_lexical_search_on_empty_query_vector_scores_by_bm25() {
        let mut index = DemiFlatIndex::try_new(128, 16, 1024).unwrap();
        index
            .upsert_record(&make_record(
                "doc-1",
                "learned",
                "Hướng dẫn sao lưu SQLite",
                "Dùng định dạng NDJSON kèm chữ ký SHA-256.",
            ))
            .unwrap();
        let results = index
            .search_top_k_text("sao lưu sqlite sha-256", None, 5, 0.05, true)
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].record.id, "doc-1");
        assert!(results[0].lexical_score.unwrap() > 0.4);
    }
}
