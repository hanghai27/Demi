//! Vietnamese NLP utilities, DEMF tokenization, document identifier extraction,
//! conversational query expansion, and 3-tier confidence evaluation.
//!
//! Semantics intentionally mirror `src/utils/textNormalization.ts` and
//! `src/features/chat/chatRuntime.ts` so the WASM build replaces them with
//! zero behavioral drift.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use unicode_general_category::{get_general_category, GeneralCategory};
use unicode_normalization::char::is_combining_mark;
use unicode_normalization::UnicodeNormalization;

pub const TIER1_DIRECT_THRESHOLD: f64 = 0.85;
pub const TIER2_LLM_THRESHOLD: f64 = 0.55;
pub const LLM_LOCAL_FALLBACK_NOTE: &str =
    "Lưu ý: Câu trả lời từ mô hình AI cục bộ (Gemma 3 270M), không nằm trong kho tri thức.";

/// Exact mirror of `DEMF_QUERY_FILLER_TOKENS` in `src/utils/textNormalization.ts`.
pub const DEMF_QUERY_FILLER_TOKENS: &[&str] = &[
    "là", "gì", "nào", "sao", "vậy", "thế", "có", "không", "được", "cho", "tôi", "mình", "bạn",
    "em", "anh", "chị", "của", "và", "hay", "hoặc", "với", "trong", "ngoài", "trên", "dưới", "về",
    "đến", "từ", "khi", "nếu", "thì", "mà", "để", "như", "cần", "muốn", "hỏi", "biết", "xin",
    "vui", "lòng", "nhé", "nha", "ạ", "ơi", "này", "kia", "đó", "ấy", "các", "những", "một", "bị",
    "bởi", "theo", "is", "are", "am", "the", "a", "an", "of", "in", "on", "for", "with", "to",
    "what", "how", "why", "when", "where", "who", "please", "about", "can", "you",
];

const CONVERSATIONAL_FILLER_TOKENS: &[&str] = &[
    "ban", "minh", "toi", "em", "anh", "chi", "cua", "la", "co", "khong", "the", "vay", "nao",
    "gi", "sao", "nhu", "voi", "cho", "duoc", "hay", "va", "nay", "kia", "do", "thi", "ma", "o",
    "trong", "ra", "vao", "ve", "de", "khi", "neu", "ai", "dau", "nha", "nhe", "roi", "is", "are",
    "am", "i", "me", "my", "you", "it", "this", "that", "how", "what", "why", "when", "where",
    "who", "please", "about", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with",
];

const GREETING_OR_ACK_PHRASES: &[&str] = &[
    "xin chao",
    "xin chao demi",
    "xin chao ban",
    "chao",
    "chao ban",
    "chao demi",
    "chao em",
    "chao anh",
    "chao chi",
    "hello",
    "hi",
    "hey",
    "hi demi",
    "hello demi",
    "chao buoi sang",
    "chao buoi chieu",
    "chao buoi toi",
    "cam on",
    "cam on ban",
    "cam on demi",
    "cam on nhe",
    "cam on nha",
    "cam on nhieu",
    "thanks",
    "thank you",
    "ok",
    "oke",
    "okay",
    "ok ban",
    "ok nhe",
    "vang",
    "vang a",
    "da",
    "da vang",
    "u",
    "um",
    "uh",
    "tam biet",
    "bye",
    "goodbye",
    "ban khoe khong",
    "khoe khong",
    "rat vui duoc gap ban",
    "tot lam",
    "hay qua",
    "duoc roi",
    "hieu roi",
];

const FOLLOW_UP_START_PHRASES: &[&str] = &[
    "the con",
    "vay thi",
    "ngoai ra",
    "them nua",
    "chi tiet",
    "cu the",
    "giai thich them",
    "noi them",
    "ro hon",
    "vi du",
    "tai sao vay",
    "vi sao the",
    "nhu the nao",
    "ra sao",
    "bao nhieu",
    "la sao",
    "nghia la gi",
    "vay",
    "the",
    "con",
];

const FOLLOW_UP_DEICTIC_PHRASES: &[&str] = &[
    "cai do",
    "viec do",
    "truong hop do",
    "truong hop kia",
    "van de do",
    "quy dinh do",
    "dieu do",
    "chu de do",
    "muc do",
    "khoan do",
    "truong hop nay",
    "van de nay",
    "quy dinh nay",
    "dieu nay",
    "cai nay",
    "viec nay",
    "chi tiet hon",
    "cu the hon",
    "the nao",
    "kia",
    "ay",
    "no",
];

const VALID_KNOWLEDGE_SOURCES: &[&str] = &["bundled", "custom", "learned", "pack", "user_learning"];

fn is_unicode_letter(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
    )
}

fn is_unicode_mark(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        GeneralCategory::NonspacingMark
            | GeneralCategory::SpacingMark
            | GeneralCategory::EnclosingMark
    )
}

fn is_unicode_number(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        GeneralCategory::DecimalNumber
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
    )
}

fn is_token_core_char(ch: char) -> bool {
    is_unicode_letter(ch) || is_unicode_mark(ch) || is_unicode_number(ch)
}

fn is_token_delimiter(ch: char) -> bool {
    matches!(ch, '/' | '.' | '-')
}

fn is_latin_char(ch: char) -> bool {
    let code = ch as u32;
    matches!(
        code,
        0x0041..=0x005A
            | 0x0061..=0x007A
            | 0x00AA
            | 0x00BA
            | 0x00C0..=0x00D6
            | 0x00D8..=0x00F6
            | 0x00F8..=0x02B8
            | 0x02E0..=0x02E4
            | 0x1D00..=0x1D25
            | 0x1D2C..=0x1D5C
            | 0x1D62..=0x1D65
            | 0x1D6B..=0x1D77
            | 0x1D79..=0x1DBE
            | 0x1E00..=0x1EFF
            | 0x2071
            | 0x207F
            | 0x2090..=0x209C
            | 0x2C60..=0x2C7F
            | 0xA722..=0xA7FF
            | 0xAB30..=0xAB6F
            | 0xFB00..=0xFB06
            | 0xFF21..=0xFF3A
            | 0xFF41..=0xFF5A
    )
}

pub fn is_demf_filler_token(token: &str) -> bool {
    DEMF_QUERY_FILLER_TOKENS.contains(&token)
}

pub fn is_conversational_filler_token(token: &str) -> bool {
    CONVERSATIONAL_FILLER_TOKENS.contains(&token)
}

/// Exact mirror of `foldVietnameseText`:
/// NFC -> `đ/Đ` -> `d` -> NFD -> strip combining marks attached to Latin letters -> NFC -> lowercase.
pub fn fold_vietnamese_text(value: &str) -> String {
    if value.is_empty() {
        return String::new();
    }
    let replaced: String = value
        .nfc()
        .map(|ch| if ch == 'đ' || ch == 'Đ' { 'd' } else { ch })
        .collect();
    let mut stripped = String::with_capacity(replaced.len());
    let mut after_latin = false;
    for ch in replaced.nfd() {
        if is_combining_mark(ch) && after_latin {
            continue;
        }
        after_latin = is_latin_char(ch);
        stripped.push(ch);
    }
    stripped.nfc().collect::<String>().to_lowercase()
}

/// Exact mirror of `tokenizeDemfText` (`/[\p{L}\p{M}\p{N}]+(?:[\/.-][\p{L}\p{M}\p{N}]+)*/gu`).
pub fn tokenize_demf_text(value: &str) -> Vec<String> {
    if value.is_empty() {
        return Vec::new();
    }
    let normalized = value.nfc().collect::<String>().to_lowercase();
    let trimmed = normalized.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let chars: Vec<char> = trimmed.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if !is_token_core_char(chars[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && is_token_core_char(chars[i]) {
            i += 1;
        }
        while i + 1 < chars.len()
            && is_token_delimiter(chars[i])
            && is_token_core_char(chars[i + 1])
        {
            i += 1;
            while i < chars.len() && is_token_core_char(chars[i]) {
                i += 1;
            }
        }
        let token: String = chars[start..i].iter().collect();
        tokens.push(token);
    }
    tokens
}

fn collapse_whitespace(input: &str) -> String {
    input.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn has_word_boundary_before(chars: &[char], idx: usize) -> bool {
    if idx == 0 {
        return true;
    }
    !is_unicode_letter(chars[idx - 1])
        && !is_unicode_number(chars[idx - 1])
        && chars[idx - 1] != '_'
}

fn is_clause_tail_char(ch: char) -> bool {
    ch.is_ascii_alphabetic()
        || is_unicode_letter(ch)
        || ch.is_ascii_digit()
        || is_token_delimiter(ch)
}

fn is_clause_end_char(ch: char) -> bool {
    ch.is_ascii_digit() || ch.is_ascii_alphabetic() || is_unicode_letter(ch)
}

fn extract_legal_clauses(normalized: &str) -> Vec<String> {
    const HEADERS: &[&[&str]] = &[
        &["phụ", "lục"],
        &["phu", "luc"],
        &["điều"],
        &["khoản"],
        &["mục"],
        &["chương"],
        &["điểm"],
        &["dieu"],
        &["khoan"],
        &["muc"],
        &["chuong"],
        &["diem"],
    ];

    let chars: Vec<char> = normalized.chars().collect();
    let mut matches = Vec::new();
    let mut i = 0;

    'outer: while i < chars.len() {
        if !has_word_boundary_before(&chars, i) {
            i += 1;
            continue;
        }
        for header in HEADERS {
            let mut pos = i;
            let mut ok = true;
            for (part_idx, part) in header.iter().enumerate() {
                if part_idx > 0 {
                    let ws_start = pos;
                    while pos < chars.len() && chars[pos].is_whitespace() {
                        pos += 1;
                    }
                    if pos == ws_start {
                        ok = false;
                        break;
                    }
                }
                for expected in part.chars() {
                    if pos >= chars.len() || chars[pos] != expected {
                        ok = false;
                        break;
                    }
                    pos += 1;
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                continue;
            }
            let ws_start = pos;
            while pos < chars.len() && chars[pos].is_whitespace() {
                pos += 1;
            }
            if pos == ws_start || pos >= chars.len() || !chars[pos].is_ascii_digit() {
                continue;
            }
            while pos < chars.len() && chars[pos].is_ascii_digit() {
                pos += 1;
            }
            let after_digits = pos;
            let mut tail_end = after_digits;
            let mut scan = after_digits;
            while scan < chars.len() && is_clause_tail_char(chars[scan]) {
                if is_clause_end_char(chars[scan]) {
                    tail_end = scan + 1;
                }
                scan += 1;
            }
            let matched: String = chars[i..tail_end].iter().collect();
            matches.push(collapse_whitespace(&matched));
            i = tail_end;
            continue 'outer;
        }
        i += 1;
    }

    matches
}

/// Exact mirror of `extractDocumentIdentifiers`.
pub fn extract_document_identifiers(value: &str) -> Vec<String> {
    if value.trim().is_empty() {
        return Vec::new();
    }
    let normalized = value.nfc().collect::<String>().to_lowercase();
    let mut seen = HashSet::new();
    let mut ordered = Vec::new();

    let mut add_variant = |raw: &str| {
        let cleaned = collapse_whitespace(raw);
        if cleaned.is_empty() {
            return;
        }
        if seen.insert(cleaned.clone()) {
            ordered.push(cleaned.clone());
        }
        let folded = fold_vietnamese_text(&cleaned);
        if !folded.is_empty() && seen.insert(folded.clone()) {
            ordered.push(folded);
        }
    };

    for token in tokenize_demf_text(&normalized) {
        let has_digit = token.chars().any(|ch| ch.is_ascii_digit());
        let has_delimiter = token.chars().any(is_token_delimiter);
        let has_letter = token.chars().any(is_unicode_letter);
        let is_long_number = token.len() >= 3 && token.chars().all(|ch| ch.is_ascii_digit());
        if (has_delimiter && (has_digit || token.chars().count() >= 4))
            || (has_letter && has_digit)
            || is_long_number
        {
            add_variant(&token);
        }
    }

    for clause in extract_legal_clauses(&normalized) {
        add_variant(&clause);
    }

    ordered
}

/// Exact mirror of `extractFoldedKeywordTokens` in `knowledgeSearch.worker.ts`.
pub fn extract_folded_keyword_tokens(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut result = Vec::new();
    for token in tokenize_demf_text(text) {
        let folded = fold_vietnamese_text(&token);
        if folded.is_empty() {
            continue;
        }
        if is_demf_filler_token(&token) || is_demf_filler_token(&folded) {
            continue;
        }
        let has_digit = folded.chars().any(|ch| ch.is_ascii_digit());
        if !has_digit && folded.chars().count() < 2 {
            continue;
        }
        if seen.insert(folded.clone()) {
            result.push(folded);
        }
    }
    result
}

/// Exact mirror of `computeQueryCoverage`.
pub fn compute_query_coverage(
    query: &str,
    question: &str,
    answer: &str,
    keywords: &[String],
) -> f64 {
    let query_tokens = tokenize_demf_text(query);
    if query_tokens.is_empty() {
        return 0.0;
    }

    let mut meaningful = Vec::new();
    let mut seen_query = HashSet::new();
    for token in &query_tokens {
        let folded = fold_vietnamese_text(token);
        if is_demf_filler_token(token) || is_demf_filler_token(&folded) {
            continue;
        }
        let has_digit = token.chars().any(|ch| ch.is_ascii_digit());
        if !has_digit && token.encode_utf16().count() < 2 {
            continue;
        }
        if seen_query.insert(folded.clone()) {
            meaningful.push(folded);
        }
    }

    let target_tokens: Vec<String> = if !meaningful.is_empty() {
        meaningful
    } else {
        let mut fallback = Vec::new();
        let mut seen = HashSet::new();
        for token in &query_tokens {
            let folded = fold_vietnamese_text(token);
            if !folded.is_empty() && seen.insert(folded.clone()) {
                fallback.push(folded);
            }
        }
        fallback
    };

    if target_tokens.is_empty() {
        return 0.0;
    }

    let mut doc_parts = Vec::with_capacity(2 + keywords.len());
    doc_parts.push(question);
    doc_parts.push(answer);
    for kw in keywords {
        doc_parts.push(kw.as_str());
    }
    let doc_text = doc_parts.join(" ");
    let mut doc_set = HashSet::new();
    for tok in tokenize_demf_text(&doc_text) {
        let folded = fold_vietnamese_text(&tok);
        doc_set.insert(tok);
        doc_set.insert(folded);
    }

    let matched = target_tokens
        .iter()
        .filter(|tok| doc_set.contains(*tok))
        .count();
    matched as f64 / target_tokens.len() as f64
}

fn normalize_for_greeting_check(text: &str) -> String {
    let folded = fold_vietnamese_text(text);
    let mut cleaned = String::with_capacity(folded.len());
    for ch in folded.chars() {
        if is_unicode_letter(ch) || is_unicode_number(ch) || ch.is_whitespace() {
            cleaned.push(ch);
        } else {
            cleaned.push(' ');
        }
    }
    collapse_whitespace(&cleaned)
}

fn matches_phrase_boundary(haystack: &str, phrase: &str) -> bool {
    let padded_haystack = format!(" {haystack} ");
    let padded_phrase = format!(" {phrase} ");
    padded_haystack.contains(&padded_phrase)
}

fn starts_with_phrase_boundary(haystack: &str, phrase: &str) -> bool {
    haystack == phrase
        || haystack
            .strip_prefix(phrase)
            .is_some_and(|rest| rest.starts_with(' '))
}

pub fn is_social_greeting_or_filler(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }
    let normalized = normalize_for_greeting_check(trimmed);
    if normalized.is_empty() {
        return true;
    }
    if GREETING_OR_ACK_PHRASES.contains(&normalized.as_str()) {
        return true;
    }

    let mut stripped = normalized.as_str();
    const PREFIXES: &[&str] = &[
        "xin chao",
        "thank you",
        "chao",
        "hello",
        "cam on",
        "thanks",
        "okay",
        "vang",
        "oke",
        "hey",
        "hi",
        "ok",
        "da",
    ];
    for prefix in PREFIXES {
        if starts_with_phrase_boundary(stripped, prefix) {
            stripped = stripped[prefix.len()..].trim_start();
            break;
        }
    }
    const NOISE_WORDS: &[&str] = &[
        "demi", "ban", "em", "anh", "chi", "nhe", "nha", "a", "oi", "nhieu", "rat",
    ];
    let filtered: Vec<&str> = stripped
        .split_whitespace()
        .filter(|word| !NOISE_WORDS.contains(word))
        .collect();
    if filtered.is_empty() {
        return true;
    }
    let joined = filtered.join(" ");
    GREETING_OR_ACK_PHRASES.contains(&joined.as_str())
}

fn is_slash_command(trimmed: &str) -> bool {
    let Some(rest) = trimmed.strip_prefix('/') else {
        return false;
    };
    let Some(first) = rest.chars().next() else {
        return false;
    };
    first.is_ascii_alphabetic()
}

fn slice_text_head_safe(text: &str, max_utf16_units: usize) -> String {
    let mut used = 0usize;
    let mut end = 0usize;
    for (byte_idx, ch) in text.char_indices() {
        let units = ch.len_utf16();
        if used + units > max_utf16_units {
            break;
        }
        used += units;
        end = byte_idx + ch.len_utf8();
    }
    text[..end].to_owned()
}

fn extract_significant_tokens(text: &str) -> Vec<String> {
    let folded = crate::normalize_search_text(text);
    crate::text::extract_keywords(&folded)
        .into_iter()
        .filter(|token| token.encode_utf16().count() >= 2 && !is_conversational_filler_token(token))
        .collect()
}

pub fn needs_conversational_expansion(query: &str) -> bool {
    let trimmed = query.trim();
    if trimmed.is_empty() || is_slash_command(trimmed) || is_social_greeting_or_filler(trimmed) {
        return false;
    }
    let folded = normalize_for_greeting_check(trimmed);
    if FOLLOW_UP_START_PHRASES
        .iter()
        .any(|phrase| starts_with_phrase_boundary(&folded, phrase))
        || FOLLOW_UP_DEICTIC_PHRASES
            .iter()
            .any(|phrase| matches_phrase_boundary(&folded, phrase))
    {
        return true;
    }
    let tokens = tokenize_demf_text(trimmed);
    let identifiers = extract_document_identifiers(trimmed);
    if tokens.len() <= 4 && identifiers.is_empty() {
        return extract_significant_tokens(trimmed).len() <= 2;
    }
    false
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExpansionChatMessage {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub sender: Option<String>,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub is_error: bool,
    #[serde(default)]
    pub is_streaming: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExpandQueryResult {
    pub expanded_query: String,
    pub context_questions: Vec<String>,
    pub was_expanded: bool,
}

pub fn expand_conversational_query(
    current_query: &str,
    history: &[ExpansionChatMessage],
    exclude_ids: &[String],
) -> ExpandQueryResult {
    let clean_query = current_query.trim();
    if clean_query.is_empty() || !needs_conversational_expansion(clean_query) {
        return ExpandQueryResult {
            expanded_query: clean_query.to_owned(),
            context_questions: Vec::new(),
            was_expanded: false,
        };
    }

    let excluded: HashSet<&str> = exclude_ids
        .iter()
        .map(String::as_str)
        .filter(|id| !id.is_empty())
        .collect();
    let mut valid_prior = Vec::new();

    for item in history.iter().rev() {
        if let Some(id) = item.id.as_deref() {
            if excluded.contains(id) {
                continue;
            }
        }
        if item.is_error || item.is_streaming {
            continue;
        }
        let is_user =
            item.sender.as_deref() == Some("user") || item.role.as_deref() == Some("user");
        if !is_user {
            continue;
        }
        let raw_text = item
            .text
            .as_deref()
            .or(item.content.as_deref())
            .unwrap_or("")
            .trim();
        if raw_text.is_empty()
            || is_slash_command(raw_text)
            || is_social_greeting_or_filler(raw_text)
        {
            continue;
        }
        valid_prior.push(raw_text.to_owned());
        if valid_prior.len() == 1 && !needs_conversational_expansion(raw_text) {
            break;
        }
        if valid_prior.len() >= 2 {
            break;
        }
    }

    if valid_prior.is_empty() {
        return ExpandQueryResult {
            expanded_query: clean_query.to_owned(),
            context_questions: Vec::new(),
            was_expanded: false,
        };
    }

    valid_prior.reverse();
    let combined = format!("{} {}", valid_prior.join(" "), clean_query);
    ExpandQueryResult {
        expanded_query: slice_text_head_safe(&combined, 600),
        context_questions: valid_prior,
        was_expanded: true,
    }
}

pub fn is_valid_knowledge_source(source: &str) -> bool {
    let trimmed = source.trim();
    !trimmed.is_empty() && VALID_KNOWLEDGE_SOURCES.contains(&trimmed)
}

fn get_coverage_meaningful_token_count(query: &str) -> usize {
    let mut seen = HashSet::new();
    for tok in tokenize_demf_text(query) {
        let folded = fold_vietnamese_text(&tok);
        if is_conversational_filler_token(&folded) {
            continue;
        }
        let has_digit = tok.chars().any(|ch| ch.is_ascii_digit());
        if !has_digit && tok.encode_utf16().count() < 2 {
            continue;
        }
        seen.insert(folded);
    }
    seen.len()
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TierEvaluationInput {
    #[serde(default)]
    pub score: Option<f64>,
    #[serde(default)]
    pub query: String,
    #[serde(default)]
    pub result_question: String,
    #[serde(default)]
    pub entry_question: String,
    #[serde(default)]
    pub entry_answer: String,
    #[serde(default)]
    pub entry_source: String,
    #[serde(default)]
    pub entry_keywords: Vec<String>,
    #[serde(default)]
    pub question_coverage: Option<f64>,
    #[serde(default)]
    pub matched_identifiers: Vec<String>,
    #[serde(default)]
    pub llm_loaded: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AnswerTierEvaluation {
    pub tier: u8,
    pub score: f64,
    pub direct_answer_eligible: bool,
    #[serde(rename = "useLLM")]
    pub use_llm: bool,
    #[serde(rename = "useLLMFallback")]
    pub use_llm_fallback: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fallback_note: Option<String>,
    pub reason: String,
}

pub fn evaluate_direct_answer_coverage(input: &TierEvaluationInput) -> bool {
    if input.entry_answer.trim().is_empty() {
        return false;
    }
    let clean_query = if !input.query.trim().is_empty() {
        input.query.trim()
    } else {
        input.result_question.trim()
    };
    if clean_query.is_empty() {
        return false;
    }
    let norm_query = crate::normalize_search_text(clean_query);
    let norm_entry_q = crate::normalize_search_text(&input.entry_question);
    if !norm_query.is_empty() && !norm_entry_q.is_empty() && norm_query == norm_entry_q {
        return true;
    }
    let coverage = input
        .question_coverage
        .filter(|v| v.is_finite())
        .unwrap_or_else(|| {
            compute_query_coverage(
                clean_query,
                &input.entry_question,
                &input.entry_answer,
                &input.entry_keywords,
            )
        });
    let meaningful_count = get_coverage_meaningful_token_count(clean_query);
    if meaningful_count >= 6 {
        let matched_approx = (coverage * meaningful_count as f64 + 0.5).floor();
        if !input.matched_identifiers.is_empty() && matched_approx <= 2.0 {
            return false;
        }
        return coverage >= 0.58;
    }
    if meaningful_count >= 1 {
        return coverage >= 0.5;
    }
    !norm_entry_q.is_empty() && !norm_query.is_empty() && norm_entry_q == norm_query
}

pub fn evaluate_answer_tier(input: &TierEvaluationInput) -> AnswerTierEvaluation {
    let raw_score = input
        .score
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0))
        .unwrap_or(0.0);
    let has_valid_answer = !input.entry_answer.trim().is_empty();
    let has_valid_source = is_valid_knowledge_source(&input.entry_source);

    if raw_score < TIER2_LLM_THRESHOLD || !has_valid_answer {
        let use_fallback = input.llm_loaded;
        return AnswerTierEvaluation {
            tier: 3,
            score: raw_score,
            direct_answer_eligible: false,
            use_llm: use_fallback,
            use_llm_fallback: use_fallback,
            fallback_note: if use_fallback {
                Some(LLM_LOCAL_FALLBACK_NOTE.to_owned())
            } else {
                None
            },
            reason: "insufficient_score".into(),
        };
    }

    if raw_score >= TIER1_DIRECT_THRESHOLD {
        if has_valid_source && evaluate_direct_answer_coverage(input) {
            return AnswerTierEvaluation {
                tier: 1,
                score: raw_score,
                direct_answer_eligible: true,
                use_llm: false,
                use_llm_fallback: false,
                fallback_note: None,
                reason: "direct_high_confidence".into(),
            };
        }
        return AnswerTierEvaluation {
            tier: 2,
            score: raw_score,
            direct_answer_eligible: false,
            use_llm: true,
            use_llm_fallback: false,
            fallback_note: None,
            reason: if !has_valid_source {
                "invalid_source".into()
            } else {
                "insufficient_coverage".into()
            },
        };
    }

    AnswerTierEvaluation {
        tier: 2,
        score: raw_score,
        direct_answer_eligible: false,
        use_llm: true,
        use_llm_fallback: false,
        fallback_note: None,
        reason: "medium_confidence_synthesis".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_vietnamese_handles_d_stroke_and_diacritics() {
        assert_eq!(
            fold_vietnamese_text("Điều 15 Nghị Định"),
            "dieu 15 nghi dinh"
        );
        assert_eq!(fold_vietnamese_text("ĐÀ NẴNG - Trợ lý"), "da nang - tro ly");
    }

    #[test]
    fn tokenize_preserves_codes_and_vietnamese_words() {
        assert_eq!(
            tokenize_demf_text("Xem Điều 15, số 12/2024/NĐ-CP!"),
            vec!["xem", "điều", "15", "số", "12/2024/nđ-cp"]
        );
    }

    #[test]
    fn extract_identifiers_captures_legal_clauses_and_doc_numbers() {
        let idents = extract_document_identifiers("Theo Điều 15 và 12/2024/NĐ-CP năm 2024");
        assert!(idents.contains(&"12/2024/nđ-cp".to_string()));
        assert!(idents.contains(&"12/2024/nd-cp".to_string()));
        assert!(idents.contains(&"điều 15".to_string()));
        assert!(idents.contains(&"dieu 15".to_string()));
        assert!(idents.contains(&"2024".to_string()));
    }

    #[test]
    fn expansion_skips_greetings_and_slash_commands() {
        let history = vec![
            ExpansionChatMessage {
                id: Some("1".into()),
                sender: Some("user".into()),
                role: None,
                text: Some("Chính sách bảo hành sản phẩm".into()),
                content: None,
                is_error: false,
                is_streaming: false,
            },
            ExpansionChatMessage {
                id: Some("2".into()),
                sender: Some("user".into()),
                role: None,
                text: Some("/learn foo | bar".into()),
                content: None,
                is_error: false,
                is_streaming: false,
            },
            ExpansionChatMessage {
                id: Some("3".into()),
                sender: Some("user".into()),
                role: None,
                text: Some("cảm ơn demi".into()),
                content: None,
                is_error: false,
                is_streaming: false,
            },
        ];
        let expanded = expand_conversational_query("còn trường hợp kia?", &history, &[]);
        assert!(expanded.was_expanded);
        assert_eq!(
            expanded.context_questions,
            vec!["Chính sách bảo hành sản phẩm"]
        );
        assert!(expanded.expanded_query.contains("còn trường hợp kia?"));
    }

    #[test]
    fn tier_evaluation_syncs_tier1_tier2_and_tier3_fallback() {
        let base = TierEvaluationInput {
            score: Some(0.92),
            query: "DEMI là gì?".into(),
            result_question: String::new(),
            entry_question: "DEMI là gì?".into(),
            entry_answer: "Demi là trợ lý AI cục bộ.".into(),
            entry_source: "learned".into(),
            entry_keywords: vec![],
            question_coverage: Some(1.0),
            matched_identifiers: vec![],
            llm_loaded: true,
        };
        let t1 = evaluate_answer_tier(&base);
        assert_eq!(t1.tier, 1);
        assert!(t1.direct_answer_eligible);
        assert!(!t1.use_llm);

        let t2 = evaluate_answer_tier(&TierEvaluationInput {
            score: Some(0.68),
            ..base.clone()
        });
        assert_eq!(t2.tier, 2);
        assert!(t2.use_llm);
        assert!(!t2.use_llm_fallback);

        let t3_loaded = evaluate_answer_tier(&TierEvaluationInput {
            score: Some(0.32),
            llm_loaded: true,
            ..base.clone()
        });
        assert_eq!(t3_loaded.tier, 3);
        assert!(t3_loaded.use_llm);
        assert!(t3_loaded.use_llm_fallback);
        assert_eq!(
            t3_loaded.fallback_note.as_deref(),
            Some(LLM_LOCAL_FALLBACK_NOTE)
        );

        let t3_unloaded = evaluate_answer_tier(&TierEvaluationInput {
            score: Some(0.32),
            llm_loaded: false,
            ..base
        });
        assert_eq!(t3_unloaded.tier, 3);
        assert!(!t3_unloaded.use_llm);
        assert!(!t3_unloaded.use_llm_fallback);
        assert!(t3_unloaded.fallback_note.is_none());
    }
}
