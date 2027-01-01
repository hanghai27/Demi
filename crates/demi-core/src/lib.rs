//! Platform-independent domain primitives for Demi.
//! This crate deliberately contains no browser, UI, or persistence assumptions.

use serde::{Deserialize, Serialize};
use unicode_general_category::{get_general_category, GeneralCategory};
use unicode_normalization::char::is_combining_mark;
use unicode_normalization::UnicodeNormalization;

pub mod backup_reconcile;
pub mod embedding;
pub mod flat_index;
pub mod learning;
pub mod nlp;
pub mod similarity;
pub mod storage_ops;
pub mod text {
    //! Text utilities ported from `src/utils/textNormalization.ts`.
    //! Semantics intentionally mirror the TypeScript implementation so the WASM
    //! build can replace it without behavioural drift.

    use unicode_general_category::{get_general_category, GeneralCategory};
    use unicode_normalization::UnicodeNormalization;

    use crate::normalize_text;

    pub(crate) fn is_unicode_letter(character: char) -> bool {
        matches!(
            get_general_category(character),
            GeneralCategory::UppercaseLetter
                | GeneralCategory::LowercaseLetter
                | GeneralCategory::TitlecaseLetter
                | GeneralCategory::ModifierLetter
                | GeneralCategory::OtherLetter
        )
    }

    pub(crate) fn is_unicode_mark(character: char) -> bool {
        matches!(
            get_general_category(character),
            GeneralCategory::NonspacingMark
                | GeneralCategory::SpacingMark
                | GeneralCategory::EnclosingMark
        )
    }

    pub(crate) fn is_unicode_number(character: char) -> bool {
        matches!(
            get_general_category(character),
            GeneralCategory::DecimalNumber
                | GeneralCategory::LetterNumber
                | GeneralCategory::OtherNumber
        )
    }

    fn is_letter_mark_or_number(character: char) -> bool {
        is_unicode_letter(character) || is_unicode_mark(character) || is_unicode_number(character)
    }

    /// Matches JavaScript `String.prototype.trim`: Unicode whitespace plus U+FEFF.
    fn is_js_trim_char(character: char) -> bool {
        character.is_whitespace() || character == '\u{FEFF}'
    }

    /// Matches the JavaScript `\s` character class (White_Space + U+FEFF).
    pub fn is_js_whitespace(character: char) -> bool {
        is_js_trim_char(character)
    }

    /// `extractKeywords`: unique `\p{L}\p{M}\p{N}+` runs over normalized text.
    pub fn extract_keywords(text: &str) -> Vec<String> {
        let normalized = normalize_text(text);
        if normalized.is_empty() {
            return Vec::new();
        }
        let mut keywords = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut current = String::new();
        for character in normalized.chars() {
            if is_letter_mark_or_number(character) {
                current.push(character);
            } else if !current.is_empty() {
                if seen.insert(current.clone()) {
                    keywords.push(std::mem::take(&mut current));
                } else {
                    current.clear();
                }
            }
        }
        if !current.is_empty() && seen.insert(current.clone()) {
            keywords.push(current);
        }
        keywords
    }

    pub(crate) fn utf16_len(text: &str) -> usize {
        text.chars().map(char::len_utf16).sum()
    }

    /// Mirrors `sliceTextHeadSafe`: keeps at most `max_length` UTF-16 code units
    /// without splitting a surrogate pair. Rust strings cannot contain lone
    /// surrogates, so the `toWellFormed` step is implicit.
    fn slice_head_safe(text: &str, max_length: usize) -> String {
        if max_length == 0 {
            return String::new();
        }
        if utf16_len(text) <= max_length {
            return text.to_owned();
        }
        let mut output = String::new();
        let mut used = 0usize;
        for character in text.chars() {
            let width = character.len_utf16();
            if used + width > max_length {
                break;
            }
            used += width;
            output.push(character);
        }
        output
    }

    /// `normalizeRecordKeywords`: dedupes case-insensitively on NFC text, keeps the
    /// first occurrence, and falls back to tokens extracted from `fallback_text`.
    pub fn normalize_record_keywords(
        keyword_sources: &[String],
        fallback_text: &str,
        max_items: usize,
        max_length: usize,
        truncate_long: bool,
    ) -> Vec<String> {
        let mut result: Vec<String> = Vec::new();
        let mut seen_lower: std::collections::HashSet<String> = std::collections::HashSet::new();

        let try_add = |raw_value: &str,
                       result: &mut Vec<String>,
                       seen_lower: &mut std::collections::HashSet<String>| {
            if result.len() >= max_items {
                return;
            }
            let mut trimmed = raw_value.trim_matches(is_js_trim_char).to_owned();
            if trimmed.is_empty() {
                return;
            }
            if utf16_len(&trimmed) > max_length {
                if !truncate_long {
                    return;
                }
                trimmed = slice_head_safe(&trimmed, max_length).trim().to_owned();
                if trimmed.is_empty() {
                    return;
                }
            }
            let dedupe_key = trimmed.nfc().collect::<String>().to_lowercase();
            if seen_lower.contains(&dedupe_key) {
                return;
            }
            seen_lower.insert(dedupe_key);
            result.push(trimmed);
        };

        for item in keyword_sources {
            try_add(item, &mut result, &mut seen_lower);
            if result.len() >= max_items {
                break;
            }
        }

        if result.is_empty() && !fallback_text.trim_matches(is_js_trim_char).is_empty() {
            for token in extract_keywords(fallback_text) {
                try_add(&token, &mut result, &mut seen_lower);
                if result.len() >= max_items {
                    break;
                }
            }
            if result.is_empty() {
                let bounded =
                    slice_head_safe(fallback_text.trim_matches(is_js_trim_char), max_length);
                let bounded = bounded.trim_matches(is_js_trim_char);
                try_add(bounded, &mut result, &mut seen_lower);
            }
        }

        result
    }

    /// `areQuestionsEquivalent`: compares normalized text; when both normalize to
    /// empty it falls back to the raw trimmed originals.
    pub fn are_questions_equivalent(left: Option<&str>, right: Option<&str>) -> bool {
        let norm_left = normalize_text(left.unwrap_or(""));
        let norm_right = normalize_text(right.unwrap_or(""));
        if !norm_left.is_empty() || !norm_right.is_empty() {
            return norm_left == norm_right;
        }
        let raw_left = left.unwrap_or("").trim_matches(is_js_trim_char);
        let raw_right = right.unwrap_or("").trim_matches(is_js_trim_char);
        raw_left == raw_right
    }

    #[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    pub struct DiffSegment {
        #[serde(rename = "type")]
        pub segment_type: String,
        pub text: String,
    }

    #[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    pub struct TextDiff {
        pub changed: bool,
        #[serde(rename = "beforeSegments")]
        pub before_segments: Vec<DiffSegment>,
        #[serde(rename = "afterSegments")]
        pub after_segments: Vec<DiffSegment>,
    }

    /// Mirrors `/\S+\s*|\s+/g`: a non-space run absorbs trailing whitespace, or a
    /// pure whitespace run.
    fn tokenize_for_diff(text: &str) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let mut tokens = Vec::new();
        let mut index = 0usize;
        while index < chars.len() {
            let start = index;
            if is_js_whitespace(chars[index]) {
                while index < chars.len() && is_js_whitespace(chars[index]) {
                    index += 1;
                }
            } else {
                while index < chars.len() && !is_js_whitespace(chars[index]) {
                    index += 1;
                }
                while index < chars.len() && is_js_whitespace(chars[index]) {
                    index += 1;
                }
            }
            tokens.push(chars[start..index].iter().collect());
        }
        tokens
    }

    fn push_diff_segment(segments: &mut Vec<DiffSegment>, segment_type: &str, text: &str) {
        if text.is_empty() {
            return;
        }
        if let Some(previous) = segments.last_mut() {
            if previous.segment_type == segment_type {
                previous.text.push_str(text);
                return;
            }
        }
        segments.push(DiffSegment {
            segment_type: segment_type.to_owned(),
            text: text.to_owned(),
        });
    }

    /// `computeTextDiff`: prefix/suffix trim, then an LCS dynamic program over
    /// whitespace-aware tokens when the middle is small enough.
    pub fn compute_text_diff(before_text: &str, after_text: &str) -> TextDiff {
        if before_text == after_text {
            return TextDiff {
                changed: false,
                before_segments: if before_text.is_empty() {
                    Vec::new()
                } else {
                    vec![DiffSegment {
                        segment_type: "same".into(),
                        text: before_text.to_owned(),
                    }]
                },
                after_segments: if after_text.is_empty() {
                    Vec::new()
                } else {
                    vec![DiffSegment {
                        segment_type: "same".into(),
                        text: after_text.to_owned(),
                    }]
                },
            };
        }

        let left = tokenize_for_diff(before_text);
        let right = tokenize_for_diff(after_text);

        if left.is_empty() {
            return TextDiff {
                changed: !right.is_empty(),
                before_segments: Vec::new(),
                after_segments: if after_text.is_empty() {
                    Vec::new()
                } else {
                    vec![DiffSegment {
                        segment_type: "added".into(),
                        text: after_text.to_owned(),
                    }]
                },
            };
        }
        if right.is_empty() {
            return TextDiff {
                changed: true,
                before_segments: if before_text.is_empty() {
                    Vec::new()
                } else {
                    vec![DiffSegment {
                        segment_type: "removed".into(),
                        text: before_text.to_owned(),
                    }]
                },
                after_segments: Vec::new(),
            };
        }

        let mut prefix = 0usize;
        while prefix < left.len() && prefix < right.len() && left[prefix] == right[prefix] {
            prefix += 1;
        }
        let mut suffix = 0usize;
        while suffix < left.len() - prefix
            && suffix < right.len() - prefix
            && left[left.len() - 1 - suffix] == right[right.len() - 1 - suffix]
        {
            suffix += 1;
        }

        let mid_left = &left[prefix..left.len() - suffix];
        let mid_right = &right[prefix..right.len() - suffix];
        let prefix_text: String = left[..prefix].concat();
        let suffix_text: String = if suffix > 0 {
            left[left.len() - suffix..].concat()
        } else {
            String::new()
        };

        let mut before_segments = Vec::new();
        let mut after_segments = Vec::new();
        if !prefix_text.is_empty() {
            push_diff_segment(&mut before_segments, "same", &prefix_text);
            push_diff_segment(&mut after_segments, "same", &prefix_text);
        }

        if mid_left.len() * mid_right.len() <= 24000 {
            let rows = mid_left.len() + 1;
            let cols = mid_right.len() + 1;
            let mut dp = vec![0u16; rows * cols];
            for i in (0..mid_left.len()).rev() {
                for j in (0..mid_right.len()).rev() {
                    dp[i * cols + j] = if mid_left[i] == mid_right[j] {
                        1 + dp[(i + 1) * cols + (j + 1)]
                    } else {
                        dp[(i + 1) * cols + j].max(dp[i * cols + (j + 1)])
                    };
                }
            }
            let mut i = 0usize;
            let mut j = 0usize;
            while i < mid_left.len() && j < mid_right.len() {
                if mid_left[i] == mid_right[j] {
                    push_diff_segment(&mut before_segments, "same", &mid_left[i]);
                    push_diff_segment(&mut after_segments, "same", &mid_right[j]);
                    i += 1;
                    j += 1;
                } else if dp[(i + 1) * cols + j] >= dp[i * cols + (j + 1)] {
                    push_diff_segment(&mut before_segments, "removed", &mid_left[i]);
                    i += 1;
                } else {
                    push_diff_segment(&mut after_segments, "added", &mid_right[j]);
                    j += 1;
                }
            }
            while i < mid_left.len() {
                push_diff_segment(&mut before_segments, "removed", &mid_left[i]);
                i += 1;
            }
            while j < mid_right.len() {
                push_diff_segment(&mut after_segments, "added", &mid_right[j]);
                j += 1;
            }
        } else {
            if !mid_left.is_empty() {
                push_diff_segment(&mut before_segments, "removed", &mid_left.concat());
            }
            if !mid_right.is_empty() {
                push_diff_segment(&mut after_segments, "added", &mid_right.concat());
            }
        }

        if !suffix_text.is_empty() {
            push_diff_segment(&mut before_segments, "same", &suffix_text);
            push_diff_segment(&mut after_segments, "same", &suffix_text);
        }

        TextDiff {
            changed: true,
            before_segments,
            after_segments,
        }
    }
}

pub const CORE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KnowledgeRecord {
    pub id: String,
    pub question: String,
    pub answer: String,
    #[serde(default)]
    pub category: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidationError {
    EmptyId,
    EmptyQuestion,
    EmptyAnswer,
}

/// Matches the legacy JavaScript normalizeText contract: NFC, lowercase,
/// punctuation/symbol removal, then whitespace collapse.
pub fn normalize_text(input: &str) -> String {
    let normalized: String = input.nfc().collect::<String>().to_lowercase();
    let mut output = String::with_capacity(normalized.len());
    let mut previous_was_separator = true;

    for character in normalized.chars() {
        let category = get_general_category(character);
        let is_mark = matches!(
            category,
            GeneralCategory::NonspacingMark
                | GeneralCategory::SpacingMark
                | GeneralCategory::EnclosingMark
        );
        let keep = character.is_alphanumeric() || is_mark || character.is_whitespace();
        if keep {
            if character.is_whitespace() {
                if !previous_was_separator {
                    output.push(' ');
                    previous_was_separator = true;
                }
            } else {
                output.push(character);
                previous_was_separator = false;
            }
        } else if !previous_was_separator {
            output.push(' ');
            previous_was_separator = true;
        }
    }

    output.trim().to_owned()
}

/// Matches normalizeSearchText: fold diacritics on Latin text only.
pub fn normalize_search_text(input: &str) -> String {
    let normalized = normalize_text(input);
    let mut output = String::with_capacity(normalized.len());
    let mut previous_was_latin = false;

    for character in normalized.nfd() {
        if is_combining_mark(character) && previous_was_latin {
            continue;
        }
        if !is_combining_mark(character) {
            let codepoint = character as u32;
            previous_was_latin = character.is_ascii_alphabetic()
                || matches!(codepoint, 0x00C0..=0x024F | 0x1E00..=0x1EFF);
        }
        output.push(character);
    }

    output.nfc().collect()
}

pub fn validate_record(record: &KnowledgeRecord) -> Result<(), ValidationError> {
    if record.id.trim().is_empty() {
        return Err(ValidationError::EmptyId);
    }
    if normalize_text(&record.question).is_empty() {
        return Err(ValidationError::EmptyQuestion);
    }
    if normalize_text(&record.answer).is_empty() {
        return Err(ValidationError::EmptyAnswer);
    }
    Ok(())
}

/// Matches the JavaScript `normalizeL2Vector`: f64 norm, single-rounding
/// division back into f32 storage. When `empty_error_message` is non-empty a
/// zero/non-finite norm is an error instead of a silent no-op.
pub fn normalize_l2_in_place(vector: &mut [f32], empty_error_message: &str) -> Result<(), String> {
    let mut norm = 0f64;
    for &value in vector.iter() {
        let value = value as f64;
        norm += value * value;
    }
    norm = norm.sqrt();
    if !empty_error_message.is_empty() && (!norm.is_finite() || norm == 0.0) {
        return Err(empty_error_message.to_owned());
    }
    if norm > 0.0 {
        for value in vector.iter_mut() {
            *value = (*value as f64 / norm) as f32;
        }
    }
    Ok(())
}

/// Transparent lexical baseline only; this is not a semantic embedding score.
pub fn lexical_jaccard(left: &str, right: &str) -> f32 {
    let a: std::collections::BTreeSet<String> = normalize_text(left)
        .split_whitespace()
        .map(str::to_owned)
        .collect();
    let b: std::collections::BTreeSet<String> = normalize_text(right)
        .split_whitespace()
        .map(str::to_owned)
        .collect();
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let intersection = a.intersection(&b).count() as f32;
    let union = a.union(&b).count() as f32;
    intersection / union
}

/// Indexed retrieval input. The shape mirrors the indexed fields used by the
/// legacy rankLexicalCandidates implementation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchRecord {
    pub id: String,
    #[serde(default)]
    pub question: String,
    #[serde(default)]
    pub answer: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub source: String,
    #[serde(default, rename = "normalizedQuestion")]
    pub normalized_question: String,
    #[serde(default, rename = "normalizedAliases")]
    pub normalized_aliases: Vec<String>,
    #[serde(default)]
    pub tokens: Vec<String>,
}

fn source_priority(source: &str) -> u8 {
    match source {
        "learned" => 3,
        "custom" => 2,
        "bundled" => 1,
        "pack" => 0,
        _ => 0,
    }
}

/// Returns indices into `records`, preserving the legacy ranking order:
/// approved filter, identity de-duplication, exact question/alias, token
/// coverage, matched count, source priority, then ascending id.
pub fn rank_lexical_candidates(
    records: &[SearchRecord],
    query_tokens: &[String],
    normalized_query: &str,
    source: Option<&str>,
    max_candidates: usize,
) -> Vec<usize> {
    use std::collections::{BTreeSet, HashMap};

    let mut selected_indices: Vec<usize> = Vec::new();
    let mut positions_by_identity: HashMap<String, usize> = HashMap::new();
    for (index, record) in records.iter().enumerate() {
        if record.status != "approved" || source.is_some_and(|value| record.source != value) {
            continue;
        }
        let identity = format!("{}::{}", record.id, record.normalized_question);
        if let Some(position) = positions_by_identity.get(&identity).copied() {
            let existing_index = selected_indices[position];
            if source_priority(&record.source) > source_priority(&records[existing_index].source) {
                selected_indices[position] = index;
            }
        } else {
            positions_by_identity.insert(identity, selected_indices.len());
            selected_indices.push(index);
        }
    }

    let mut candidates: Vec<(usize, bool, bool, usize)> = selected_indices
        .into_iter()
        .map(|index| {
            let record = &records[index];
            let record_tokens: BTreeSet<&str> = record.tokens.iter().map(String::as_str).collect();
            let matched = query_tokens
                .iter()
                .filter(|token| record_tokens.contains(token.as_str()))
                .count();
            (
                index,
                record.normalized_question == normalized_query,
                record
                    .normalized_aliases
                    .iter()
                    .any(|alias| alias == normalized_query),
                matched,
            )
        })
        .collect();

    // sort_by is stable, matching JavaScript's stable Array.prototype.sort
    // when all explicit ranking keys compare equal.
    candidates.sort_by(|left, right| {
        right
            .1
            .cmp(&left.1)
            .then_with(|| right.2.cmp(&left.2))
            .then_with(|| right.3.cmp(&left.3))
            .then_with(|| {
                source_priority(&records[right.0].source)
                    .cmp(&source_priority(&records[left.0].source))
            })
            .then_with(|| records[left.0].id.cmp(&records[right.0].id))
    });

    candidates
        .into_iter()
        .take(max_candidates)
        .map(|candidate| candidate.0)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_collapses_whitespace_and_case() {
        assert_eq!(normalize_text("  Xin   CHÀO\nDemi "), "xin chào demi");
    }

    #[test]
    fn normalization_removes_punctuation_symbols_and_collapses_spaces() {
        assert_eq!(normalize_text("  Xin, chào!!! Demi 🚀  "), "xin chào demi");
    }

    #[test]
    fn search_normalization_folds_latin_diacritics() {
        assert_eq!(
            normalize_search_text("Xin chào, thế giới!"),
            "xin chao the gioi"
        );
    }

    #[test]
    fn search_normalization_preserves_non_latin_diacritics() {
        assert_eq!(normalize_search_text("Άλφα"), "άλφα");
    }

    #[test]
    fn record_validation_reports_empty_fields() {
        let record = KnowledgeRecord {
            id: "x".into(),
            question: "   ".into(),
            answer: "answer".into(),
            category: String::new(),
        };
        assert_eq!(
            validate_record(&record),
            Err(ValidationError::EmptyQuestion)
        );
    }

    #[test]
    fn lexical_ranking_filters_deduplicates_and_orders_candidates() {
        let records = vec![
            SearchRecord {
                id: "same".into(),
                question: "Question".into(),
                answer: "Bundled answer".into(),
                status: "approved".into(),
                source: "bundled".into(),
                normalized_question: "question".into(),
                normalized_aliases: vec![],
                tokens: vec!["alpha".into()],
            },
            SearchRecord {
                id: "same".into(),
                question: "Question".into(),
                answer: "Learned answer".into(),
                status: "approved".into(),
                source: "learned".into(),
                normalized_question: "question".into(),
                normalized_aliases: vec![],
                tokens: vec!["alpha".into(), "beta".into()],
            },
            SearchRecord {
                id: "alias".into(),
                question: "Alias".into(),
                answer: "Alias answer".into(),
                status: "approved".into(),
                source: "custom".into(),
                normalized_question: "alias".into(),
                normalized_aliases: vec!["question".into()],
                tokens: vec!["alpha".into(), "beta".into()],
            },
            SearchRecord {
                id: "rejected".into(),
                question: "Question".into(),
                answer: "Rejected".into(),
                status: "rejected".into(),
                source: "learned".into(),
                normalized_question: "question".into(),
                normalized_aliases: vec![],
                tokens: vec!["alpha".into(), "beta".into()],
            },
        ];
        let tokens = vec!["alpha".to_owned(), "beta".to_owned()];
        let ranked = rank_lexical_candidates(&records, &tokens, "question", None, 10);
        assert_eq!(ranked, vec![1, 2]);
        assert_eq!(
            rank_lexical_candidates(&records, &tokens, "question", Some("custom"), 10),
            vec![2]
        );
    }

    #[test]
    fn lexical_ranking_keeps_stable_order_for_equal_candidates() {
        let records = vec![
            SearchRecord {
                id: "same-id".into(),
                question: "First".into(),
                answer: "First answer".into(),
                status: "approved".into(),
                source: "custom".into(),
                normalized_question: "first".into(),
                normalized_aliases: vec![],
                tokens: vec!["shared".into()],
            },
            SearchRecord {
                id: "same-id".into(),
                question: "Second".into(),
                answer: "Second answer".into(),
                status: "approved".into(),
                source: "custom".into(),
                normalized_question: "second".into(),
                normalized_aliases: vec![],
                tokens: vec!["shared".into()],
            },
        ];
        let ranked =
            rank_lexical_candidates(&records, &["shared".to_owned()], "no-exact-match", None, 10);
        assert_eq!(ranked, vec![0, 1]);
    }

    #[test]
    fn lexical_score_is_bounded_and_transparent() {
        let score = lexical_jaccard("hello world", "hello demi");
        assert!((score - (1.0 / 3.0)).abs() < f32::EPSILON);
        assert_eq!(lexical_jaccard("", ""), 1.0);
    }
}
// wasm-bindgen boundary is kept in this crate so domain logic and browser ABI
// share one tested implementation without a second wrapper crate.
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn wasm_api_version() -> String {
    format!("demi-wasm/{}", CORE_VERSION)
}

#[wasm_bindgen(js_name = normalize_text)]
pub fn wasm_normalize_text(input: &str) -> String {
    normalize_text(input)
}

#[wasm_bindgen(js_name = normalize_search_text)]
pub fn wasm_normalize_search_text(input: &str) -> String {
    normalize_search_text(input)
}

/// Returns indices of ranked candidates as a JSON array.
#[wasm_bindgen(js_name = rank_lexical_candidates)]
pub fn wasm_rank_lexical_candidates(
    records_json: &str,
    query_tokens_json: &str,
    normalized_query: &str,
    source: Option<String>,
    max_candidates: usize,
) -> Result<String, JsValue> {
    let records: Vec<SearchRecord> = serde_json::from_str(records_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid search records: {error}")))?;
    let query_tokens: Vec<String> = serde_json::from_str(query_tokens_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid query tokens: {error}")))?;
    let ranked = rank_lexical_candidates(
        &records,
        &query_tokens,
        normalized_query,
        source.as_deref(),
        max_candidates,
    );
    serde_json::to_string(&ranked)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode ranked indices: {error}")))
}

#[wasm_bindgen(js_name = lexical_jaccard)]
pub fn wasm_lexical_jaccard(left: &str, right: &str) -> f32 {
    lexical_jaccard(left, right)
}

// ---------------------------------------------------------------------------
// Text utilities (src/utils/textNormalization.js parity)
// ---------------------------------------------------------------------------

#[wasm_bindgen(js_name = extract_keywords)]
pub fn wasm_extract_keywords(input: &str) -> Vec<String> {
    text::extract_keywords(input)
}

/// `normalizeRecordKeywords`. `keyword_sources_json` is a JSON array; entries
/// that are not strings are ignored, matching the JavaScript `tryAdd` guard.
#[wasm_bindgen(js_name = normalize_record_keywords)]
pub fn wasm_normalize_record_keywords(
    keyword_sources_json: &str,
    fallback_text: &str,
    max_items: usize,
    max_length: usize,
    truncate_long: bool,
) -> Result<String, JsValue> {
    let sources: Vec<serde_json::Value> = serde_json::from_str(keyword_sources_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid keyword sources: {error}")))?;
    let strings: Vec<String> = sources
        .iter()
        .filter_map(|value| value.as_str().map(str::to_owned))
        .collect();
    let keywords = text::normalize_record_keywords(
        &strings,
        fallback_text,
        max_items,
        max_length,
        truncate_long,
    );
    serde_json::to_string(&keywords)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode keywords: {error}")))
}

#[wasm_bindgen(js_name = are_questions_equivalent)]
pub fn wasm_are_questions_equivalent(left: Option<String>, right: Option<String>) -> bool {
    text::are_questions_equivalent(left.as_deref(), right.as_deref())
}

#[wasm_bindgen(js_name = compute_text_diff)]
pub fn wasm_compute_text_diff(before_text: &str, after_text: &str) -> Result<String, JsValue> {
    let diff = text::compute_text_diff(before_text, after_text);
    serde_json::to_string(&diff)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode diff: {error}")))
}

// ---------------------------------------------------------------------------
// Similarity engine (src/engines/retrieval/chatbotEngine.js parity)
// ---------------------------------------------------------------------------

/// `calculateLevenshtein`: NFC + lowercase then code-point Levenshtein.
#[wasm_bindgen(js_name = calculate_levenshtein)]
pub fn wasm_calculate_levenshtein(left: &str, right: &str) -> u32 {
    let normalize_comparable =
        |value: &str| -> String { value.nfc().collect::<String>().to_lowercase() };
    let a: Vec<char> = normalize_comparable(left).chars().collect();
    let b: Vec<char> = normalize_comparable(right).chars().collect();
    similarity::levenshtein(&a, &b)
}

#[wasm_bindgen(js_name = calculate_similarity)]
pub fn wasm_calculate_similarity(left: &str, right: &str) -> f64 {
    similarity::calculate_similarity(left, right)
}

#[wasm_bindgen(js_name = calculate_character_similarity)]
pub fn wasm_calculate_character_similarity(left: &str, right: &str, size: usize) -> f64 {
    similarity::calculate_character_similarity(left, right, size)
}

#[wasm_bindgen(js_name = extract_character_ngrams)]
pub fn wasm_extract_character_ngrams(input: &str, size: usize) -> Result<String, JsValue> {
    let grams = similarity::extract_character_ngrams(input, size);
    serde_json::to_string(&grams)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode n-grams: {error}")))
}

/// `findBestAnswer`. `entries_json` is a JSON array of chat entries;
/// `entry_index` in the result refers to positions in that array.
#[wasm_bindgen(js_name = find_best_answer)]
pub fn wasm_find_best_answer(
    question: &str,
    entries_json: &str,
    high_threshold: f64,
    medium_threshold: f64,
) -> Result<String, JsValue> {
    let entries: Vec<similarity::ChatEntry> = serde_json::from_str(entries_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid chat entries: {error}")))?;
    let result = similarity::find_best_answer(question, &entries, high_threshold, medium_threshold);
    serde_json::to_string(&result)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode result: {error}")))
}

// ---------------------------------------------------------------------------
// Offline embedding + vector utilities (embeddingEngine.js parity)
// ---------------------------------------------------------------------------

/// `embedTextOffline`. Returns a Float32Array of `dimensions` values.
#[wasm_bindgen(js_name = embed_text_offline)]
pub fn wasm_embed_text_offline(input: &str, dimensions: usize) -> Result<Vec<f32>, JsValue> {
    embedding::embed_text_offline(input, dimensions).map_err(|error| JsValue::from_str(&error))
}

/// `cosineSimilarity`. Accepts Float32Arrays; accumulates in f64.
#[wasm_bindgen(js_name = cosine_similarity)]
pub fn wasm_cosine_similarity(left: Vec<f32>, right: Vec<f32>) -> Result<f64, JsValue> {
    embedding::cosine_similarity(&left, &right).map_err(|error| JsValue::from_str(&error))
}

/// `selectTopVectorKeys`. Returns a JSON array of "index:+|-" keys.
#[wasm_bindgen(js_name = select_top_vector_keys)]
pub fn wasm_select_top_vector_keys(vector: Vec<f32>, count: usize) -> Result<String, JsValue> {
    let keys = embedding::select_top_vector_keys(&vector, count)
        .map_err(|error| JsValue::from_str(&error))?;
    serde_json::to_string(&keys)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode vector keys: {error}")))
}

/// `getOfflineVectorKeys`.
#[wasm_bindgen(js_name = get_offline_vector_keys)]
pub fn wasm_get_offline_vector_keys(input: &str, count: usize) -> Result<String, JsValue> {
    let keys = embedding::get_offline_vector_keys(input, count)
        .map_err(|error| JsValue::from_str(&error))?;
    serde_json::to_string(&keys)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode vector keys: {error}")))
}

/// `quantizePretrainedEmbedding`. Returns an Int8Array.
#[wasm_bindgen(js_name = quantize_pretrained_embedding)]
pub fn wasm_quantize_pretrained_embedding(vector: Vec<f32>) -> Result<Vec<i8>, JsValue> {
    embedding::quantize_pretrained_embedding(&vector).map_err(|error| JsValue::from_str(&error))
}

/// `pretrainedEmbeddingKeys`. Returns a JSON array of "index:+|-" keys.
#[wasm_bindgen(js_name = pretrained_embedding_keys)]
pub fn wasm_pretrained_embedding_keys(vector: Vec<f32>, count: usize) -> Result<String, JsValue> {
    let keys = embedding::pretrained_embedding_keys(&vector, count)
        .map_err(|error| JsValue::from_str(&error))?;
    serde_json::to_string(&keys)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode embedding keys: {error}")))
}

/// `cosineQuantizedEmbedding`. Accepts Int8Array + Float32Array.
#[wasm_bindgen(js_name = cosine_quantized_embedding)]
pub fn wasm_cosine_quantized_embedding(left: Vec<i8>, right: Vec<f32>) -> Result<f64, JsValue> {
    embedding::cosine_quantized_embedding(&left, &right).map_err(|error| JsValue::from_str(&error))
}

// ---------------------------------------------------------------------------
// Learning engine (learningEngine.js parity)
// ---------------------------------------------------------------------------

/// `parseLearnCommandPayload`. Returns `{ ok, ... }` JSON with a boolean tag.
#[wasm_bindgen(js_name = parse_learn_command)]
pub fn wasm_parse_learn_command(payload: &str) -> Result<String, JsValue> {
    let value = match learning::parse_learn_command_payload(payload) {
        learning::LearnParseResult::Ok { question, answer } => {
            serde_json::json!({ "ok": true, "question": question, "answer": answer })
        }
        learning::LearnParseResult::Err { error } => {
            serde_json::json!({ "ok": false, "error": error })
        }
    };
    serde_json::to_string(&value)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode parse result: {error}")))
}

/// `findNearDuplicateKnowledge`. Returns `{ index, similarity }` or null.
#[wasm_bindgen(js_name = find_near_duplicate_knowledge)]
pub fn wasm_find_near_duplicate_knowledge(
    question: &str,
    candidates_json: &str,
    exclude_id: Option<String>,
    threshold: f64,
) -> Result<String, JsValue> {
    let candidates: Vec<serde_json::Value> = serde_json::from_str(candidates_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid candidates: {error}")))?;
    let matched = learning::find_near_duplicate_knowledge(
        question,
        &candidates,
        exclude_id.as_deref(),
        threshold,
    );
    serde_json::to_string(&matched)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode match: {error}")))
}

/// `learnFromCommand`. IDs and timestamp are injected by the caller.
/// Returns JSON; `duplicate_index`/`entry` mirror the JavaScript result shape.
#[wasm_bindgen(js_name = learn_from_command)]
pub fn wasm_learn_from_command(
    payload: &str,
    existing_json: &str,
    new_id_review: &str,
    new_id_fresh: &str,
    now: &str,
) -> Result<String, JsValue> {
    let existing: Vec<serde_json::Value> = serde_json::from_str(existing_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid existing entries: {error}")))?;
    let result = learning::learn_from_command(payload, &existing, new_id_review, new_id_fresh, now);
    let value = match result {
        learning::LearnFromCommandResult::Err { error } => {
            serde_json::json!({ "ok": false, "error": error })
        }
        learning::LearnFromCommandResult::Review {
            updated,
            review_required,
            duplicate_index,
            similarity,
            entry,
        } => serde_json::json!({
            "ok": true,
            "updated": updated,
            "reviewRequired": review_required,
            "duplicateIndex": duplicate_index,
            "similarity": similarity,
            "entry": entry,
        }),
        learning::LearnFromCommandResult::Fresh {
            updated,
            review_required,
            entry,
        } => serde_json::json!({
            "ok": true,
            "updated": updated,
            "reviewRequired": review_required,
            "entry": entry,
        }),
    };
    serde_json::to_string(&value)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode learn result: {error}")))
}

// ---------------------------------------------------------------------------
// Vietnamese NLP, Query Expansion & 3-Tier Evaluation
// ---------------------------------------------------------------------------

#[wasm_bindgen(js_name = fold_vietnamese_text)]
pub fn wasm_fold_vietnamese_text(value: &str) -> String {
    nlp::fold_vietnamese_text(value)
}

#[wasm_bindgen(js_name = tokenize_demf_text)]
pub fn wasm_tokenize_demf_text(value: &str) -> Vec<String> {
    nlp::tokenize_demf_text(value)
}

#[wasm_bindgen(js_name = extract_document_identifiers)]
pub fn wasm_extract_document_identifiers(value: &str) -> Vec<String> {
    nlp::extract_document_identifiers(value)
}

#[wasm_bindgen(js_name = compute_query_coverage)]
pub fn wasm_compute_query_coverage(
    query: &str,
    question: &str,
    answer: &str,
    keywords_json: &str,
) -> Result<f64, JsValue> {
    let keywords: Vec<String> = serde_json::from_str(keywords_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid keywords JSON: {error}")))?;
    Ok(nlp::compute_query_coverage(
        query, question, answer, &keywords,
    ))
}

#[wasm_bindgen(js_name = is_social_greeting_or_filler)]
pub fn wasm_is_social_greeting_or_filler(text: &str) -> bool {
    nlp::is_social_greeting_or_filler(text)
}

#[wasm_bindgen(js_name = expand_conversational_query)]
pub fn wasm_expand_conversational_query(
    current_query: &str,
    messages_json: &str,
    exclude_ids_json: &str,
) -> Result<String, JsValue> {
    let history: Vec<nlp::ExpansionChatMessage> = serde_json::from_str(messages_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid messages JSON: {error}")))?;
    let exclude_ids: Vec<String> = serde_json::from_str(exclude_ids_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid exclude IDs JSON: {error}")))?;
    let result = nlp::expand_conversational_query(current_query, &history, &exclude_ids);
    serde_json::to_string(&result)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode expanded query: {error}")))
}

#[wasm_bindgen(js_name = evaluate_answer_tier)]
pub fn wasm_evaluate_answer_tier(input_json: &str) -> Result<String, JsValue> {
    let input: nlp::TierEvaluationInput = serde_json::from_str(input_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid tier evaluation input: {error}")))?;
    let result = nlp::evaluate_answer_tier(&input);
    serde_json::to_string(&result)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode tier evaluation: {error}")))
}

// ---------------------------------------------------------------------------
// Backup reconciliation, SHA-256 checksums & NDJSON streaming validation
// ---------------------------------------------------------------------------

#[wasm_bindgen(js_name = sha256_hex)]
pub fn wasm_sha256_hex(input: &str) -> String {
    backup_reconcile::sha256_hex(input.as_bytes())
}

#[wasm_bindgen(js_name = compute_record_fingerprint)]
pub fn wasm_compute_record_fingerprint(question: &str, answer: &str) -> String {
    backup_reconcile::compute_record_fingerprint(question, answer)
}

#[wasm_bindgen(js_name = next_backup_chain_hash)]
pub fn wasm_next_backup_chain_hash(
    prev_chain: &str,
    chunk_index: u32,
    chunk_checksum: &str,
) -> String {
    backup_reconcile::next_backup_chain_hash(prev_chain, u64::from(chunk_index), chunk_checksum)
}

#[wasm_bindgen(js_name = semantic_duplicate)]
pub fn wasm_semantic_duplicate(
    left_json: &str,
    right_json: &str,
    threshold: f64,
) -> Result<bool, JsValue> {
    let left: serde_json::Value = serde_json::from_str(left_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid left record JSON: {error}")))?;
    let right: serde_json::Value = serde_json::from_str(right_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid right record JSON: {error}")))?;
    Ok(backup_reconcile::semantic_duplicate(
        &left, &right, threshold,
    ))
}

#[wasm_bindgen(js_name = create_knowledge_export_report)]
pub fn wasm_create_knowledge_export_report(
    base_data_json: &str,
    learned_entries_json: &str,
    threshold: f64,
) -> Result<String, JsValue> {
    let base_data: serde_json::Value = serde_json::from_str(base_data_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid base data JSON: {error}")))?;
    let learned_entries: Vec<serde_json::Value> = serde_json::from_str(learned_entries_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid learned entries JSON: {error}")))?;
    let report =
        backup_reconcile::create_knowledge_export_report(&base_data, &learned_entries, threshold)
            .map_err(|error| JsValue::from_str(&error))?;
    serde_json::to_string(&report)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode export report: {error}")))
}

#[wasm_bindgen(js_name = parse_backup_ndjson_line)]
pub fn wasm_parse_backup_ndjson_line(raw_line: &str) -> Result<String, JsValue> {
    let parsed = backup_reconcile::parse_backup_ndjson_line(raw_line)
        .map_err(|error| JsValue::from_str(&error))?;
    serde_json::to_string(&parsed)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode NDJSON line: {error}")))
}

#[wasm_bindgen(js_name = validate_stream_backup_header)]
pub fn wasm_validate_stream_backup_header(header_json: &str) -> Result<String, JsValue> {
    let item: serde_json::Value = serde_json::from_str(header_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid header JSON: {error}")))?;
    let header = backup_reconcile::validate_stream_backup_header(&item)
        .map_err(|error| JsValue::from_str(&error))?;
    serde_json::to_string(&header)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode header info: {error}")))
}

#[wasm_bindgen(js_name = verify_backup_chunk_line)]
pub fn wasm_verify_backup_chunk_line(
    item_json: &str,
    records_payload_json: &str,
    expected_chunk_index: u32,
    prev_chain: &str,
    header_version: u32,
    allowed_sources_json: &str,
) -> Result<String, JsValue> {
    let item: serde_json::Value = serde_json::from_str(item_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid chunk JSON: {error}")))?;
    let allowed_sources: Vec<String> = serde_json::from_str(allowed_sources_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid allowed sources JSON: {error}")))?;
    let result = backup_reconcile::verify_backup_chunk_line(
        &item,
        records_payload_json,
        u64::from(expected_chunk_index),
        prev_chain,
        u64::from(header_version),
        &allowed_sources,
    )
    .map_err(|error| JsValue::from_str(&error))?;
    serde_json::to_string(&result)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode verified chunk: {error}")))
}

#[wasm_bindgen(js_name = validate_backup_ndjson)]
pub fn wasm_validate_backup_ndjson(
    ndjson: &str,
    allowed_sources_json: &str,
) -> Result<String, JsValue> {
    let allowed_sources: Vec<String> = serde_json::from_str(allowed_sources_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid allowed sources JSON: {error}")))?;
    let summary = backup_reconcile::validate_backup_ndjson(ndjson, &allowed_sources)
        .map_err(|error| JsValue::from_str(&error))?;
    serde_json::to_string(&summary)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode validation summary: {error}")))
}

// ---------------------------------------------------------------------------
// Storage pagination, batch preparation & generation/restore state machines
// ---------------------------------------------------------------------------

#[wasm_bindgen(js_name = query_knowledge_page)]
pub fn wasm_query_knowledge_page(records_json: &str, query_json: &str) -> Result<String, JsValue> {
    let records: Vec<serde_json::Value> = serde_json::from_str(records_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid records JSON: {error}")))?;
    let query: storage_ops::RecordPageQuery = serde_json::from_str(query_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid page query JSON: {error}")))?;
    let result = storage_ops::query_knowledge_page(&records, &query)
        .map_err(|error| JsValue::from_str(&error))?;
    serde_json::to_string(&result)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode page result: {error}")))
}

#[wasm_bindgen(js_name = prepare_write_batches)]
pub fn wasm_prepare_write_batches(
    records_json: &str,
    source: &str,
    batch_size: usize,
) -> Result<String, JsValue> {
    let records: Vec<serde_json::Value> = serde_json::from_str(records_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid records JSON: {error}")))?;
    let result = storage_ops::prepare_write_batches(&records, source, batch_size)
        .map_err(|error| JsValue::from_str(&error))?;
    serde_json::to_string(&result)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode write batches: {error}")))
}

#[wasm_bindgen(js_name = compute_generation_chain_checksum)]
pub fn wasm_compute_generation_chain_checksum(page_payloads_json: &str) -> Result<String, JsValue> {
    let pages: Vec<String> = serde_json::from_str(page_payloads_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid page payloads JSON: {error}")))?;
    Ok(storage_ops::compute_generation_chain_checksum(&pages))
}

#[wasm_bindgen(js_name = validate_generation_transition)]
pub fn wasm_validate_generation_transition(
    from_status: &str,
    to_status: &str,
    checksum: Option<String>,
) -> Result<bool, JsValue> {
    let from: storage_ops::GenerationStatus =
        serde_json::from_value(serde_json::json!(from_status))
            .map_err(|error| JsValue::from_str(&format!("Invalid from status: {error}")))?;
    let to: storage_ops::GenerationStatus = serde_json::from_value(serde_json::json!(to_status))
        .map_err(|error| JsValue::from_str(&format!("Invalid to status: {error}")))?;
    storage_ops::validate_generation_transition(&from, &to, checksum.as_deref())
        .map_err(|error| JsValue::from_str(&error))?;
    Ok(true)
}

#[wasm_bindgen(js_name = validate_restore_stage_transition)]
pub fn wasm_validate_restore_stage_transition(
    from_status: &str,
    to_status: &str,
) -> Result<bool, JsValue> {
    let from: storage_ops::RestoreStageStatus =
        serde_json::from_value(serde_json::json!(from_status))
            .map_err(|error| JsValue::from_str(&format!("Invalid from restore status: {error}")))?;
    let to: storage_ops::RestoreStageStatus = serde_json::from_value(serde_json::json!(to_status))
        .map_err(|error| JsValue::from_str(&format!("Invalid to restore status: {error}")))?;
    storage_ops::validate_restore_stage_transition(&from, &to)
        .map_err(|error| JsValue::from_str(&error))?;
    Ok(true)
}

#[wasm_bindgen(js_name = summarize_knowledge_corpus)]
pub fn wasm_summarize_knowledge_corpus(records_json: &str) -> Result<String, JsValue> {
    let records: Vec<serde_json::Value> = serde_json::from_str(records_json)
        .map_err(|error| JsValue::from_str(&format!("Invalid records JSON: {error}")))?;
    let summary = storage_ops::summarize_knowledge_corpus(&records);
    serde_json::to_string(&summary)
        .map_err(|error| JsValue::from_str(&format!("Cannot encode corpus summary: {error}")))
}
