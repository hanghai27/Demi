//! Offline embedding and vector utilities ported from
//! `src/engines/retrieval/embeddingEngine.js`.
//!
//! `embed_text_offline` is a deterministic feature-hashing baseline — it is
//! NOT a neural embedding and must not be described as one.

use crate::normalize_search_text;
use crate::text::extract_keywords;
use crate::{normalize_l2_in_place, normalize_text};

pub const OFFLINE_EMBEDDING_DIMENSIONS: usize = 128;
pub const PRETRAINED_EMBEDDING_DIMENSIONS: usize = 384;

/// FNV-1a 32-bit hash over Unicode scalar values, matching the JavaScript
/// `for...of` + `codePointAt(0)` + `Math.imul` implementation.
fn hash_feature(value: &str) -> u32 {
    let mut hash: u32 = 2166136261;
    for character in value.chars() {
        hash ^= character as u32;
        hash = hash.wrapping_mul(16777619);
    }
    hash
}

/// `embedTextOffline`: deterministic subword feature hashing baseline.
pub fn embed_text_offline(input: &str, dimensions: usize) -> Result<Vec<f32>, String> {
    if dimensions < 32 || dimensions > 4096 {
        return Err("Số chiều embedding phải từ 32 đến 4.096.".into());
    }

    let accented_text = normalize_text(input);
    let folded_text = normalize_search_text(input);
    let accented_words = extract_keywords(&accented_text);
    let folded_words = if folded_text == accented_text {
        Vec::new()
    } else {
        extract_keywords(&folded_text)
    };

    // Preserve JS Set insertion order: accented words first, then folded-only.
    let mut unique_words: Vec<String> = Vec::new();
    let mut seen_words = std::collections::HashSet::new();
    for word in accented_words.iter().chain(folded_words.iter()) {
        if seen_words.insert(word.clone()) {
            unique_words.push(word.clone());
        }
    }

    // Weights stay f64 to match JavaScript arithmetic before the f32 store.
    let mut features: Vec<(String, f64)> = Vec::new();
    for word in &unique_words {
        features.push((format!("w:{word}"), 1.0));
        let mut padded: Vec<char> = Vec::with_capacity(word.chars().count() + 2);
        padded.push('^');
        padded.extend(word.chars());
        padded.push('$');
        for size in 3..=4usize {
            if padded.len() < size {
                continue;
            }
            for index in 0..=padded.len() - size {
                let gram: String = padded[index..index + size].iter().collect();
                features.push((format!("c:{gram}"), 0.35));
            }
        }
    }

    let mut seen_bigrams = std::collections::HashSet::new();
    for sequence in [&accented_words, &folded_words] {
        for index in 0..sequence.len().saturating_sub(1) {
            let bigram_key = format!("b:{}_{}", sequence[index], sequence[index + 1]);
            if !seen_bigrams.insert(bigram_key.clone()) {
                continue;
            }
            features.push((bigram_key, 0.6));
        }
    }

    let mut vector = vec![0f32; dimensions];
    for (feature, weight) in &features {
        let hash = hash_feature(feature);
        let slot = (hash % dimensions as u32) as usize;
        let sign = if hash & 0x8000_0000 == 0 {
            1.0f64
        } else {
            -1.0f64
        };
        // JS Float32Array += semantics: f64 sum rounded once to f32.
        vector[slot] = (vector[slot] as f64 + sign * weight) as f32;
    }
    // Empty error message mirrors the JS call: invalid norms are a no-op.
    let _ = normalize_l2_in_place(&mut vector, "");
    Ok(vector)
}

/// `cosineSimilarity`: scale-stable cosine similarity accumulated in f64.
pub fn cosine_similarity(left: &[f32], right: &[f32]) -> Result<f64, String> {
    if left.len() != right.len() {
        return Err("Hai vector phải có cùng số chiều.".into());
    }
    if left.is_empty() {
        return Err("Vector không được rỗng.".into());
    }

    let mut left_scale = 0f64;
    let mut right_scale = 0f64;
    for index in 0..left.len() {
        let a = left[index] as f64;
        let b = right[index] as f64;
        if !a.is_finite() || !b.is_finite() {
            return Err("Vector chứa giá trị không hữu hạn.".into());
        }
        left_scale = left_scale.max(a.abs());
        right_scale = right_scale.max(b.abs());
    }
    if left_scale == 0.0 || right_scale == 0.0 {
        return Err("Không thể tính cosine với vector rỗng.".into());
    }

    let mut dot = 0f64;
    let mut left_norm = 0f64;
    let mut right_norm = 0f64;
    for index in 0..left.len() {
        let a = left[index] as f64 / left_scale;
        let b = right[index] as f64 / right_scale;
        dot += a * b;
        left_norm += a * a;
        right_norm += b * b;
    }
    Ok((dot / (left_norm * right_norm).sqrt()).clamp(-1.0, 1.0))
}

#[derive(Debug, Clone, PartialEq)]
struct TopKeyCandidate {
    index: usize,
    abs: f32,
}

/// `isBetterTopKey`: candidate should be retained over current.
fn is_better_top_key(candidate: &TopKeyCandidate, current: &TopKeyCandidate) -> bool {
    candidate.abs > current.abs || (candidate.abs == current.abs && candidate.index < current.index)
}

/// `selectTopVectorKeys`: bounded min-heap keeping the `count` largest
/// absolute values; output is `"index:+|-"` sorted by abs desc, index asc.
pub fn select_top_vector_keys(vector: &[f32], count: usize) -> Result<Vec<String>, String> {
    if count < 1 {
        return Err("Số khóa embedding không hợp lệ.".into());
    }
    let limit = count.min(vector.len());
    if limit == 0 {
        return Ok(Vec::new());
    }

    let mut heap: Vec<TopKeyCandidate> = Vec::with_capacity(limit);
    let sift_up = |heap: &mut Vec<TopKeyCandidate>, mut index: usize| {
        while index > 0 {
            let parent_index = (index - 1) >> 1;
            if !is_better_top_key(&heap[parent_index], &heap[index]) {
                break;
            }
            heap.swap(parent_index, index);
            index = parent_index;
        }
    };
    let sift_down = |heap: &mut Vec<TopKeyCandidate>, mut index: usize| {
        let length = heap.len();
        loop {
            let left_index = index * 2 + 1;
            if left_index >= length {
                break;
            }
            let right_index = left_index + 1;
            let worst_child_index = if right_index < length
                && is_better_top_key(&heap[left_index], &heap[right_index])
            {
                right_index
            } else {
                left_index
            };
            if !is_better_top_key(&heap[index], &heap[worst_child_index]) {
                break;
            }
            heap.swap(index, worst_child_index);
            index = worst_child_index;
        }
    };

    for (index, &value) in vector.iter().enumerate() {
        if value == 0.0 {
            continue;
        }
        let entry = TopKeyCandidate {
            index,
            abs: value.abs(),
        };
        if heap.len() < limit {
            heap.push(entry);
            let last = heap.len() - 1;
            sift_up(&mut heap, last);
        } else if is_better_top_key(&entry, &heap[0]) {
            heap[0] = entry;
            sift_down(&mut heap, 0);
        }
    }

    heap.sort_by(|left, right| {
        right
            .abs
            .partial_cmp(&left.abs)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.index.cmp(&right.index))
    });
    Ok(heap
        .iter()
        .map(|entry| {
            let sign = if vector[entry.index] < 0.0 { '-' } else { '+' };
            format!("{}:{}", entry.index, sign)
        })
        .collect())
}

/// `getOfflineVectorKeys`.
pub fn get_offline_vector_keys(input: &str, count: usize) -> Result<Vec<String>, String> {
    select_top_vector_keys(
        &embed_text_offline(input, OFFLINE_EMBEDDING_DIMENSIONS)?,
        count,
    )
}

fn validate_float32_embedding(vector: &[f32]) -> Result<(), String> {
    if vector.len() != PRETRAINED_EMBEDDING_DIMENSIONS {
        return Err("Vector pretrained không hợp lệ.".into());
    }
    let mut max_abs = 0f64;
    for &value in vector {
        if !value.is_finite() {
            return Err("Vector pretrained chứa giá trị không hữu hạn.".into());
        }
        max_abs = max_abs.max(value.abs() as f64);
    }
    if max_abs == 0.0 {
        return Err("Vector pretrained không được rỗng.".into());
    }
    let mut scaled_sum_squares = 0f64;
    for &value in vector {
        let scaled = value as f64 / max_abs;
        scaled_sum_squares += scaled * scaled;
    }
    let norm = max_abs * scaled_sum_squares.sqrt();
    if !norm.is_finite() {
        return Err("Vector pretrained chứa giá trị không hữu hạn.".into());
    }
    if norm == 0.0 {
        return Err("Vector pretrained không được rỗng.".into());
    }
    Ok(())
}

/// `quantizePretrainedEmbedding`: Int8 quantization with JS `Math.round`
/// semantics (half toward +infinity), clamped to [-127, 127].
pub fn quantize_pretrained_embedding(vector: &[f32]) -> Result<Vec<i8>, String> {
    validate_float32_embedding(vector)?;
    Ok(vector
        .iter()
        .map(|&value| {
            let scaled = value as f64 * 127.0;
            let rounded = (scaled + 0.5).floor();
            rounded.clamp(-127.0, 127.0) as i8
        })
        .collect())
}

/// `pretrainedEmbeddingKeys`.
pub fn pretrained_embedding_keys(vector: &[f32], count: usize) -> Result<Vec<String>, String> {
    validate_float32_embedding(vector)?;
    if count < 1 || count > PRETRAINED_EMBEDDING_DIMENSIONS {
        return Err("Số khóa embedding không hợp lệ.".into());
    }
    select_top_vector_keys(vector, count)
}

/// `cosineQuantizedEmbedding`: cosine between an Int8 quantized vector and a
/// Float32 query vector, accumulated in f64.
pub fn cosine_quantized_embedding(left: &[i8], right: &[f32]) -> Result<f64, String> {
    if left.len() != PRETRAINED_EMBEDDING_DIMENSIONS || right.len() != left.len() {
        return Err("Không thể so sánh hai vector embedding khác kích thước.".into());
    }
    let mut score = 0f64;
    let mut left_norm = 0f64;
    let mut right_norm = 0f64;
    for index in 0..left.len() {
        let right_value = right[index];
        if !right_value.is_finite() {
            return Err("Vector truy vấn chứa giá trị không hữu hạn.".into());
        }
        let left_value = left[index] as f64;
        let right_value = right_value as f64;
        score += left_value * right_value;
        left_norm += left_value * left_value;
        right_norm += right_value * right_value;
    }
    if left_norm == 0.0 || right_norm == 0.0 {
        return Err("Không thể tính cosine với vector rỗng.".into());
    }
    Ok((score / (left_norm * right_norm).sqrt()).clamp(-1.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_embedding_is_deterministic_and_normalized() {
        let vector = embed_text_offline("Xin chào Demi", OFFLINE_EMBEDDING_DIMENSIONS).unwrap();
        assert_eq!(vector.len(), OFFLINE_EMBEDDING_DIMENSIONS);
        let again = embed_text_offline("Xin chào Demi", OFFLINE_EMBEDDING_DIMENSIONS).unwrap();
        assert_eq!(vector, again);
        let norm: f64 = vector
            .iter()
            .map(|v| (*v as f64) * (*v as f64))
            .sum::<f64>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "norm was {norm}");
    }

    #[test]
    fn offline_embedding_rejects_bad_dimensions() {
        assert!(embed_text_offline("test", 16).is_err());
        assert!(embed_text_offline("test", 8192).is_err());
    }

    #[test]
    fn cosine_similarity_clamps_and_validates() {
        let a = vec![1.0f32, 0.0];
        let b = vec![1.0f32, 0.0];
        assert_eq!(cosine_similarity(&a, &b).unwrap(), 1.0);
        assert!(cosine_similarity(&a, &vec![1.0f32]).is_err());
        assert!(cosine_similarity(&[], &[]).is_err());
        let scaled = cosine_similarity(&[2.0, 0.0], &[10.0, 10.0]).unwrap();
        assert!((scaled - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
        assert!(cosine_similarity(&[f32::NAN], &[1.0]).is_err());
    }

    #[test]
    fn top_vector_keys_prefers_largest_magnitude() {
        let mut vector = vec![0f32; 8];
        vector[2] = -0.9;
        vector[5] = 0.5;
        vector[7] = 0.5;
        let keys = select_top_vector_keys(&vector, 2).unwrap();
        assert_eq!(keys, vec!["2:-".to_string(), "5:+".to_string()]);
    }

    #[test]
    fn quantize_rounds_half_up_like_math_round() {
        let mut vector = vec![0f32; PRETRAINED_EMBEDDING_DIMENSIONS];
        vector[0] = 1.0; // *127 = 127 → clamp 127
        vector[1] = -1.0; // → -127
        vector[2] = 0.5; // *127 = 63.5 → Math.round = 64
        vector[3] = -0.5; // *127 = -63.5 → Math.round = -63 (floor(-63.0))
        let quantized = quantize_pretrained_embedding(&vector).unwrap();
        assert_eq!(quantized[0], 127);
        assert_eq!(quantized[1], -127);
        assert_eq!(quantized[2], 64);
        assert_eq!(quantized[3], -63);
    }
}
