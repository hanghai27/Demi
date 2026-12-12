//! `/learn` command handling ported from `src/engines/learning/learningEngine.js`.
//! ID and timestamp generation stay on the JavaScript side (crypto/Date) and
//! are injected as parameters so the Rust core stays deterministic.

use serde::{Deserialize, Serialize};

use crate::similarity::calculate_similarity;
use crate::text::{extract_keywords, normalize_record_keywords};

pub const LEARN_DUPLICATE_THRESHOLD: f64 = 0.58;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "ok", rename_all = "camelCase")]
pub enum LearnParseResult {
    #[serde(rename = "true")]
    Ok { question: String, answer: String },
    #[serde(rename = "false")]
    Err { error: String },
}

/// `validateKnowledgeQuestionAndAnswer` limits mirrored from textNormalization.
const MAX_QUESTION_LENGTH: usize = 500;
const MAX_ANSWER_LENGTH: usize = 10000;

fn utf16_len(text: &str) -> usize {
    text.encode_utf16().count()
}

fn validate_learned_knowledge(question: &str, answer: &str) -> Result<(), String> {
    if question.trim().is_empty() {
        return Err("Câu hỏi không được để trống.".into());
    }
    if utf16_len(question.trim()) > MAX_QUESTION_LENGTH {
        return Err(format!("Câu hỏi tối đa {MAX_QUESTION_LENGTH} ký tự."));
    }
    if answer.trim().is_empty() {
        return Err("Câu trả lời không được để trống.".into());
    }
    if utf16_len(answer.trim()) > MAX_ANSWER_LENGTH {
        return Err("Câu trả lời tối đa 10.000 ký tự.".into());
    }
    Ok(())
}

/// `parseLearnCommandPayload`: splits on the first `|`.
pub fn parse_learn_command_payload(payload: &str) -> LearnParseResult {
    let raw = payload;
    let Some(separator_index) = raw.find('|') else {
        return LearnParseResult::Err {
            error: "Cú pháp: /learn [câu hỏi] | [câu trả lời]".into(),
        };
    };
    if separator_index < 1 {
        return LearnParseResult::Err {
            error: "Cú pháp: /learn [câu hỏi] | [câu trả lời]".into(),
        };
    }
    let question = raw[..separator_index].trim().to_owned();
    let answer = raw[separator_index + 1..].trim().to_owned();
    match validate_learned_knowledge(&question, &answer) {
        Ok(()) => LearnParseResult::Ok { question, answer },
        Err(error) => LearnParseResult::Err { error },
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct DuplicateMatch {
    pub index: usize,
    pub similarity: f64,
}

/// `findNearDuplicateKnowledge`: best candidate at or above `threshold`,
/// excluding `exclude_id`. Returns the index into `candidates`.
pub fn find_near_duplicate_knowledge(
    question: &str,
    candidates: &[serde_json::Value],
    exclude_id: Option<&str>,
    threshold: f64,
) -> Option<DuplicateMatch> {
    let mut best_match: Option<DuplicateMatch> = None;
    let mut best_similarity = 0.0f64;
    for (index, item) in candidates.iter().enumerate() {
        let item_question = item.get("question").and_then(|q| q.as_str());
        let Some(item_question) = item_question else {
            continue;
        };
        if item_question.is_empty() {
            continue;
        }
        if let Some(excluded) = exclude_id {
            let item_id = item.get("id").and_then(|id| id.as_str());
            if item_id == Some(excluded) {
                continue;
            }
        }
        let similarity = calculate_similarity(question, item_question);
        if similarity >= threshold && similarity > best_similarity {
            best_match = Some(DuplicateMatch { index, similarity });
            best_similarity = similarity;
        }
    }
    best_match
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LearnEntry {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_id: Option<String>,
    pub question: String,
    pub answer: String,
    pub keywords: Vec<String>,
    pub status: String,
    pub source: String,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "ok", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum LearnFromCommandResult {
    #[serde(rename = "false")]
    Err { error: String },
    #[serde(rename = "true")]
    Review {
        updated: bool,
        review_required: bool,
        duplicate_index: usize,
        similarity: f64,
        entry: LearnEntry,
    },
    #[serde(rename = "true")]
    Fresh {
        updated: bool,
        review_required: bool,
        entry: LearnEntry,
    },
}

/// `learnFromCommand`. `new_id_review`/`new_id_fresh` and `now` are injected by
/// the caller so ID/timestamp generation stays in JavaScript.
pub fn learn_from_command(
    payload: &str,
    existing: &[serde_json::Value],
    new_id_review: &str,
    new_id_fresh: &str,
    now: &str,
) -> LearnFromCommandResult {
    let parsed = parse_learn_command_payload(payload);
    let (question, answer) = match parsed {
        LearnParseResult::Ok { question, answer } => (question, answer),
        LearnParseResult::Err { error } => {
            return LearnFromCommandResult::Err { error };
        }
    };

    let matched =
        find_near_duplicate_knowledge(&question, existing, None, LEARN_DUPLICATE_THRESHOLD);

    if let Some(matched) = matched {
        let item = &existing[matched.index];
        let existing_keywords: Vec<String> = item
            .get("keywords")
            .and_then(|k| k.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|k| k.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let mut sources = existing_keywords;
        sources.extend(extract_keywords(&question));
        let merged_keywords = normalize_record_keywords(&sources, &question, 30, 120, false);

        let target_id = item
            .get("id")
            .map(|id| match id {
                serde_json::Value::String(s) => s.clone(),
                serde_json::Value::Null => String::new(),
                other => other.to_string(),
            })
            .unwrap_or_default();
        let source = item
            .get("source")
            .and_then(|s| s.as_str())
            .unwrap_or("user_learning")
            .to_owned();
        let created_at = item
            .get("createdAt")
            .and_then(|c| c.as_str())
            .unwrap_or(now)
            .to_owned();

        return LearnFromCommandResult::Review {
            updated: false,
            review_required: true,
            duplicate_index: matched.index,
            similarity: matched.similarity,
            entry: LearnEntry {
                id: new_id_review.to_owned(),
                target_id: Some(target_id),
                question,
                answer,
                keywords: merged_keywords,
                status: "pending_review".into(),
                source,
                created_at,
                updated_at: now.to_owned(),
            },
        };
    }

    let keywords = normalize_record_keywords(&[], &question, 30, 120, false);
    LearnFromCommandResult::Fresh {
        updated: false,
        review_required: false,
        entry: LearnEntry {
            id: new_id_fresh.to_owned(),
            target_id: None,
            question,
            answer,
            keywords,
            status: "approved".into(),
            source: "user_learning".into(),
            created_at: now.to_owned(),
            updated_at: now.to_owned(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parse_requires_separator() {
        match parse_learn_command_payload("không có pipe") {
            LearnParseResult::Err { error } => {
                assert!(error.contains("/learn"));
            }
            _ => panic!("expected error"),
        }
    }

    #[test]
    fn parse_trims_question_and_answer() {
        match parse_learn_command_payload("  Rust là gì?  |  Rust là ngôn ngữ hệ thống. ")
        {
            LearnParseResult::Ok { question, answer } => {
                assert_eq!(question, "Rust là gì?");
                assert_eq!(answer, "Rust là ngôn ngữ hệ thống.");
            }
            _ => panic!("expected ok"),
        }
    }

    #[test]
    fn learn_fresh_entry_is_approved() {
        let result = learn_from_command(
            "Rust là gì? | Rust là ngôn ngữ lập trình hệ thống.",
            &[],
            "learn_1",
            "learn_2",
            "2026-01-01T00:00:00.000Z",
        );
        match result {
            LearnFromCommandResult::Fresh { entry, .. } => {
                assert_eq!(entry.status, "approved");
                assert_eq!(entry.source, "user_learning");
                assert!(!entry.keywords.is_empty());
            }
            _ => panic!("expected fresh"),
        }
    }

    #[test]
    fn learn_near_duplicate_requires_review() {
        let existing = vec![json!({
            "id": "k1",
            "question": "JavaScript là gì?",
            "answer": "Ngôn ngữ lập trình web.",
            "keywords": ["javascript"],
            "source": "learned",
            "createdAt": "2025-01-01T00:00:00.000Z"
        })];
        let result = learn_from_command(
            "JavaScript là gì? | Câu trả lời khác.",
            &existing,
            "learn_review_1",
            "learn_2",
            "2026-01-01T00:00:00.000Z",
        );
        match result {
            LearnFromCommandResult::Review {
                duplicate_index,
                entry,
                ..
            } => {
                assert_eq!(duplicate_index, 0);
                assert_eq!(entry.status, "pending_review");
                assert_eq!(entry.target_id.as_deref(), Some("k1"));
            }
            _ => panic!("expected review"),
        }
    }
}
