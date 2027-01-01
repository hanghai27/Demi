//! Similarity scoring ported from `src/engines/retrieval/chatbotEngine.js`.
//! Scores combine character n-gram Dice, token Jaccard, aligned phrase
//! containment and Levenshtein edit similarity — a transparent lexical
//! baseline, not a neural embedding.

use std::collections::{BTreeSet, HashSet};

use crate::normalize_text;
use crate::text::extract_keywords;

const FALLBACK_MESSAGE: &str =
    "Xin lỗi, mình chưa có thông tin về câu hỏi này. Bạn có muốn dạy mình không? Hãy gõ: /learn [câu hỏi] | [câu trả lời]";
const MEDIUM_MATCH_MESSAGE: &str =
    "Mình tìm thấy nội dung tương tự nhưng chưa đủ chắc chắn để trả lời chính xác. Bạn có thể diễn đạt rõ hơn hoặc thêm ngữ cảnh không?";

const GENERIC_KEYWORD_TOKENS: &[&str] = &[
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "what", "which", "who",
    "whom", "whose", "when", "where", "why", "how", "do", "does", "did", "can", "could", "should",
    "would", "will", "in", "on", "at", "to", "for", "of", "with", "by", "from", "and", "or", "la",
    "là", "gì", "gi", "nào", "nao", "sao", "của", "cua", "và", "va", "có", "co", "không", "khong",
    "cách", "cach", "thế", "the", "như", "nhu", "về", "ve", "cho", "tại", "tai", "vì", "vi", "khi",
    "nếu", "neu", "ai", "đâu", "dau", "bao", "nhiêu", "nhieu", "mấy", "may", "tôi", "toi", "bạn",
    "ban", "mình", "minh", "này", "nay", "đó", "do", "kia", "được", "duoc", "trong", "ngoài",
    "ngoai", "trên", "tren", "dưới", "duoi", "với", "voi", "hay", "thì", "thi", "mà", "ma", "nên",
    "nen", "phải", "phai", "làm", "lam", "một", "hai", "ba", "các", "những", "nói", "biết", "xem",
    "dùng", "tìm", "hỏi", "trả", "lời",
];

fn is_generic_keyword_token(token: &str) -> bool {
    GENERIC_KEYWORD_TOKENS.contains(&token)
}

/// Levenshtein distance over Unicode scalar values, matching the JavaScript
/// implementation which iterates `Array.from` (code points, not UTF-16 units).
pub fn levenshtein(left: &[char], right: &[char]) -> u32 {
    if left.is_empty() {
        return right.len() as u32;
    }
    if right.is_empty() {
        return left.len() as u32;
    }
    let mut previous: Vec<u32> = (0..=right.len() as u32).collect();
    let mut current = vec![0u32; right.len() + 1];
    for (row, &char_a) in left.iter().enumerate() {
        current[0] = row as u32 + 1;
        for (column, &char_b) in right.iter().enumerate() {
            let substitution_cost = if char_a == char_b { 0 } else { 1 };
            let insert_cost = current[column] + 1;
            let delete_cost = previous[column + 1] + 1;
            let replace_cost = previous[column] + substitution_cost;
            current[column + 1] = insert_cost.min(delete_cost).min(replace_cost);
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[right.len()]
}

/// `buildNgramSet`: overlapping character n-grams of width 1..=5 (default 3)
/// over whitespace-collapsed normalized text.
pub fn build_ngram_set(normalized_text: &str, size: usize) -> BTreeSet<String> {
    let collapsed = normalized_text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let characters: Vec<char> = collapsed.chars().collect();
    let width = size.clamp(1, 5).max(1);
    if characters.len() <= width {
        return BTreeSet::from([characters.iter().collect::<String>()]);
    }
    let mut grams = BTreeSet::new();
    for index in 0..=characters.len() - width {
        let gram: String = characters[index..index + width].iter().collect();
        if !gram.trim().is_empty() {
            grams.insert(gram);
        }
    }
    grams
}

/// `extractCharacterNgrams`. JavaScript `Set` preserves insertion order, so
/// the returned grams follow generation order rather than sort order.
pub fn extract_character_ngrams(text: &str, size: usize) -> Vec<String> {
    let normalized = normalize_text(text);
    let collapsed = normalized.split_whitespace().collect::<Vec<_>>().join(" ");
    let characters: Vec<char> = collapsed.chars().collect();
    let width = size.clamp(1, 5).max(1);
    if characters.len() <= width {
        return vec![characters.iter().collect()];
    }
    let mut grams = Vec::new();
    let mut seen = HashSet::new();
    for index in 0..=characters.len() - width {
        let gram: String = characters[index..index + width].iter().collect();
        if !gram.trim().is_empty() && seen.insert(gram.clone()) {
            grams.push(gram);
        }
    }
    grams
}

pub(crate) fn dice_similarity_sets(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (smaller, larger) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let overlap = smaller.iter().filter(|gram| larger.contains(*gram)).count();
    (2.0 * overlap as f64) / (a.len() + b.len()) as f64
}

/// `calculateCharacterSimilarity`.
pub fn calculate_character_similarity(left: &str, right: &str, size: usize) -> f64 {
    dice_similarity_sets(
        &build_ngram_set(&normalize_text(left), size),
        &build_ngram_set(&normalize_text(right), size),
    )
}

fn has_aligned_phrase_containment(shorter: &str, longer: &str) -> bool {
    // JS compares UTF-16 code-unit lengths via String.prototype.length.
    let shorter_units = shorter.encode_utf16().count();
    let longer_units = longer.encode_utf16().count();
    if shorter_units >= longer_units {
        return false;
    }
    let padded = format!(" {} ", longer);
    padded.contains(&format!(" {} ", shorter))
}

#[derive(Debug, Clone)]
pub struct PreparedComparable {
    pub normalized: String,
    pub chars: Vec<char>,
    pub char_length: usize,
    pub tokens: HashSet<String>,
    pub ngrams: BTreeSet<String>,
}

fn prepare_comparable_from_normalized(normalized: &str) -> PreparedComparable {
    if normalized.is_empty() {
        return PreparedComparable {
            normalized: String::new(),
            chars: Vec::new(),
            char_length: 0,
            tokens: HashSet::new(),
            ngrams: BTreeSet::new(),
        };
    }
    PreparedComparable {
        normalized: normalized.to_owned(),
        chars: normalized.chars().collect(),
        char_length: normalized.chars().count(),
        tokens: extract_keywords(normalized).into_iter().collect(),
        ngrams: build_ngram_set(normalized, 3),
    }
}

/// `prepareComparableText`.
pub fn prepare_comparable_text(text: &str) -> PreparedComparable {
    prepare_comparable_from_normalized(&normalize_text(text))
}

/// `scorePreparedPair` with an optional early-exit threshold.
pub fn score_prepared_pair(
    a: &PreparedComparable,
    b: &PreparedComparable,
    min_threshold: f64,
) -> f64 {
    if a.normalized.is_empty() || b.normalized.is_empty() {
        return 0.0;
    }
    if a.normalized == b.normalized {
        return 1.0;
    }

    let (smaller_tokens, larger_tokens) = if a.tokens.len() <= b.tokens.len() {
        (&a.tokens, &b.tokens)
    } else {
        (&b.tokens, &a.tokens)
    };
    let intersection_count = smaller_tokens
        .iter()
        .filter(|token| larger_tokens.contains(*token))
        .count();
    let union_size = a.tokens.len() + b.tokens.len() - intersection_count;
    let keyword_similarity = intersection_count as f64 / union_size.max(1) as f64;
    let character_similarity = dice_similarity_sets(&a.ngrams, &b.ngrams);

    let min_token_count = a.tokens.len().min(b.tokens.len());
    let phrase_containment_bonus = if min_token_count >= 2
        && (has_aligned_phrase_containment(&a.normalized, &b.normalized)
            || has_aligned_phrase_containment(&b.normalized, &a.normalized))
    {
        0.15
    } else {
        0.0
    };

    let base_score =
        character_similarity * 0.5 + keyword_similarity * 0.3 + phrase_containment_bonus;
    let max_char_length = a.char_length.max(b.char_length).max(1);
    let min_char_length = a.char_length.min(b.char_length);
    let max_edit_similarity = min_char_length as f64 / max_char_length as f64;
    let upper_bound = (base_score + max_edit_similarity * 0.2).clamp(0.0, 1.0);
    if min_threshold > 0.0 && upper_bound < min_threshold {
        return upper_bound;
    }

    let edit_similarity = 1.0 - levenshtein(&a.chars, &b.chars) as f64 / max_char_length as f64;

    (base_score + edit_similarity * 0.2).clamp(0.0, 1.0)
}

/// `calculateSimilarity`.
pub fn calculate_similarity(left: &str, right: &str) -> f64 {
    score_prepared_pair(
        &prepare_comparable_text(left),
        &prepare_comparable_text(right),
        0.0,
    )
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ChatEntry {
    #[serde(default)]
    pub question: Option<String>,
    #[serde(default)]
    pub answer: Option<String>,
    #[serde(default)]
    pub keywords: Option<Vec<String>>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub category: Option<String>,
    #[serde(rename = "categoryId", default)]
    pub category_id: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BestAnswerResult {
    pub status: String,
    pub answer: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entry_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    pub question: String,
}

fn is_approved_knowledge_entry(item: &ChatEntry) -> bool {
    let approved = match item.status.as_deref() {
        None | Some("") => true,
        Some(status) => status == "approved",
    };
    approved && item.answer.as_deref().is_some_and(|a| !a.trim().is_empty())
}

fn is_specific_keyword_comparable(
    prepared_keyword: &PreparedComparable,
    prepared_question: Option<&PreparedComparable>,
) -> bool {
    if prepared_keyword.normalized.is_empty() {
        return false;
    }
    if prepared_keyword.tokens.len() >= 2 {
        return true;
    }
    if prepared_keyword.tokens.is_empty() {
        return prepared_keyword.char_length >= 2;
    }
    let Some(single_token) = prepared_keyword.tokens.iter().next() else {
        return false;
    };
    if single_token.len() < 2 || is_generic_keyword_token(single_token) {
        return false;
    }
    if let Some(question) = prepared_question {
        if question.tokens.len() >= 2 && question.tokens.contains(single_token) {
            return false;
        }
    }
    true
}

fn entry_comparables(item: &ChatEntry) -> Vec<PreparedComparable> {
    let question_text = item
        .question
        .as_deref()
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .unwrap_or("");
    let keyword_texts: Vec<&str> = item
        .keywords
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .map(|k| k.trim())
        .filter(|k| !k.is_empty())
        .collect();

    let prepared_question = if question_text.is_empty() {
        None
    } else {
        Some(prepare_comparable_text(question_text))
    };
    let mut comparables = Vec::new();
    if let Some(question) = &prepared_question {
        if !question.normalized.is_empty() {
            comparables.push(question.clone());
        }
    }
    for keyword in keyword_texts {
        let prepared_keyword = prepare_comparable_text(keyword);
        if prepared_keyword.normalized.is_empty() {
            continue;
        }
        if prepared_question
            .as_ref()
            .is_some_and(|q| q.normalized == prepared_keyword.normalized)
        {
            continue;
        }
        if !is_specific_keyword_comparable(&prepared_keyword, prepared_question.as_ref()) {
            continue;
        }
        comparables.push(prepared_keyword);
    }
    comparables
}

/// `findBestAnswer`: exact normalized matches win first, then the best
/// composite score across question + keyword comparables.
pub fn find_best_answer(
    question: &str,
    entries: &[ChatEntry],
    high_threshold: f64,
    medium_threshold: f64,
) -> BestAnswerResult {
    if question.trim().is_empty() {
        return BestAnswerResult {
            status: "unknown".into(),
            answer: FALLBACK_MESSAGE.into(),
            entry_index: None,
            score: None,
            question: question.to_owned(),
        };
    }

    let query_prepared = prepare_comparable_text(question);
    let normalized_question = query_prepared.normalized.clone();
    let mut prepared_entries: Vec<(usize, Vec<PreparedComparable>)> = Vec::new();

    for (index, item) in entries.iter().enumerate() {
        if !is_approved_knowledge_entry(item) {
            continue;
        }
        let comparables = entry_comparables(item);
        if comparables.is_empty() {
            continue;
        }
        if comparables
            .iter()
            .any(|candidate| candidate.normalized == normalized_question)
        {
            return BestAnswerResult {
                status: "matched".into(),
                answer: item.answer.clone().unwrap_or_default(),
                entry_index: Some(index),
                score: Some(1.0),
                question: question.to_owned(),
            };
        }
        prepared_entries.push((index, comparables));
    }

    let mut best_match: Option<usize> = None;
    let mut best_score = 0.0f64;

    for (index, comparables) in &prepared_entries {
        let mut entry_best = 0.0f64;
        let min_needed = medium_threshold.max(best_score);
        for candidate in comparables {
            let score = score_prepared_pair(&query_prepared, candidate, min_needed);
            if score > entry_best {
                entry_best = score;
            }
        }
        if entry_best > best_score {
            best_score = entry_best;
            best_match = Some(*index);
        }
    }

    let matched_entry = best_match.map(|index| &entries[index]);
    if let Some(item) = matched_entry {
        if best_score >= high_threshold {
            return BestAnswerResult {
                status: "matched".into(),
                answer: item.answer.clone().unwrap_or_default(),
                entry_index: best_match,
                score: Some(best_score),
                question: question.to_owned(),
            };
        }
        if best_score >= medium_threshold {
            return BestAnswerResult {
                status: "ambiguous".into(),
                answer: MEDIUM_MATCH_MESSAGE.into(),
                entry_index: best_match,
                score: Some(best_score),
                question: question.to_owned(),
            };
        }
    }

    BestAnswerResult {
        status: "unknown".into(),
        answer: FALLBACK_MESSAGE.into(),
        entry_index: None,
        score: None,
        question: question.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levenshtein_counts_unicode_scalars() {
        assert_eq!(levenshtein(&['a', 'b'], &['a', 'c']), 1);
        assert_eq!(levenshtein(&['ế'], &['e']), 1);
        assert_eq!(levenshtein(&[], &['x']), 1);
    }

    #[test]
    fn ngram_set_collapses_whitespace_and_skips_blank() {
        let grams = build_ngram_set("a  b", 1);
        assert!(grams.contains("a"));
        assert!(grams.contains("b"));
        assert!(!grams.iter().any(|g| g.trim().is_empty() && g.len() > 1));
    }

    #[test]
    fn identical_text_scores_one() {
        assert_eq!(calculate_similarity("Xin chào", "xin chào"), 1.0);
    }

    #[test]
    fn unrelated_text_scores_low() {
        let score = calculate_similarity("lập trình", "thời tiết hôm nay");
        assert!(score < 0.38, "score was {score}");
    }

    #[test]
    fn find_best_answer_exact_match_wins() {
        let entries = vec![
            ChatEntry {
                question: Some("JavaScript là gì?".into()),
                answer: Some("Ngôn ngữ lập trình".into()),
                keywords: None,
                status: None,
                source: None,
                category: None,
                category_id: None,
            },
            ChatEntry {
                question: Some("Rust là gì?".into()),
                answer: Some("Ngôn ngữ hệ thống".into()),
                keywords: None,
                status: None,
                source: None,
                category: None,
                category_id: None,
            },
        ];
        let result = find_best_answer("javascript là gì", &entries, 0.62, 0.38);
        assert_eq!(result.status, "matched");
        assert_eq!(result.entry_index, Some(0));
        assert_eq!(result.score, Some(1.0));
    }

    #[test]
    fn find_best_answer_unknown_when_empty() {
        let result = find_best_answer("", &[], 0.62, 0.38);
        assert_eq!(result.status, "unknown");
        assert_eq!(result.answer, FALLBACK_MESSAGE);
    }
}
