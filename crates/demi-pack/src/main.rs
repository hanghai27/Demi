//! `demi-pack`: Rust CLI replacement for `scripts/build-knowledge-pack.mjs`.
//!
//! Validates a knowledge source JSON file (array of records or `{ version, records }`),
//! checks uniqueness via SHA-256 normalized fingerprints, streams `.jsonl` output,
//! builds the v1 DEMF `.flatbin` binary buffer, and writes `.manifest.json` with
//! SHA-256 checksums for both artifacts.

use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use demi_core::backup_reconcile::sha256_hex;
use demi_core::normalize_text;
use serde::Serialize;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

const KNOWLEDGE_PACK_SCHEMA_VERSION: u32 = 1;
const MAX_KNOWLEDGE_PACK_RECORDS: usize = 100_000;
const FLAT_KNOWLEDGE_BUFFER_MAGIC: u32 = 0x4445_4d46; // 'DEMF'
const FLAT_KNOWLEDGE_BUFFER_VERSION: u32 = 1;
const FLAT_KNOWLEDGE_HEADER_BYTES: usize = 16;
const FLAT_KNOWLEDGE_ENTRY_U32: usize = 6; // idOff, idLen, qOff, qLen, aOff, aLen

const PACK_PROVENANCE_TYPES: &[&str] = &[
    "official",
    "publication",
    "documentation",
    "authored",
    "expert_review",
];

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct FlatbinManifest {
    format: &'static str,
    version: u32,
    file_name: String,
    bytes: usize,
    sha256: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct KnowledgePackManifest {
    schema_version: u32,
    pack_id: String,
    version: String,
    locale: String,
    category_id: String,
    format: &'static str,
    record_count: usize,
    file_name: String,
    sha256: String,
    flatbin: FlatbinManifest,
}

fn is_valid_pack_id(pack_id: &str) -> bool {
    let len = pack_id.len();
    if !(2..=101).contains(&len) {
        return false;
    }
    let mut chars = pack_id.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_alphanumeric() {
        return false;
    }
    chars.all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
}

fn str_field<'a>(obj: &'a Map<String, Value>, primary: &str, fallback: &str) -> &'a str {
    if let Some(s) = obj.get(primary).and_then(Value::as_str) {
        if !s.trim().is_empty() {
            return s;
        }
    }
    obj.get(fallback).and_then(Value::as_str).unwrap_or("")
}

fn validate_records(records: &[Value], pack_id: &str) -> Result<(), String> {
    if records.is_empty() || records.len() > MAX_KNOWLEDGE_PACK_RECORDS {
        return Err(format!(
            "Nguồn dữ liệu phải có từ 1 đến {MAX_KNOWLEDGE_PACK_RECORDS} bản ghi."
        ));
    }

    let mut ids = HashSet::with_capacity(records.len());
    let mut fingerprints = HashSet::with_capacity(records.len());
    let max_raw_id_len = if pack_id.is_empty() {
        160
    } else {
        159usize.saturating_sub(pack_id.len())
    };

    for (index, record) in records.iter().enumerate() {
        let Some(obj) = record.as_object() else {
            return Err(format!("Bản ghi {} không phải object hợp lệ.", index + 1));
        };
        let id = obj.get("id").and_then(Value::as_str).unwrap_or("").trim();
        let title = str_field(obj, "title", "question").trim();
        let content = str_field(obj, "content", "answer").trim();

        if id.is_empty() || id.encode_utf16().count() > max_raw_id_len || ids.contains(id) {
            return Err(format!(
                "ID bản ghi {} bị thiếu, quá dài hoặc trùng: \"{id}\".",
                index + 1
            ));
        }
        if title.is_empty() || content.is_empty() {
            return Err(format!(
                "Bản ghi \"{id}\" cần title/question và content/answer."
            ));
        }
        if obj.get("status").and_then(Value::as_str) != Some("published") {
            return Err(format!(
                "Bản ghi \"{id}\" chưa có trạng thái published sau kiểm duyệt."
            ));
        }
        match obj.get("trustLevel").and_then(Value::as_str) {
            Some("curated") | Some("source_verified") => {}
            _ => {
                return Err(format!(
                    "Bản ghi \"{id}\" cần trustLevel curated hoặc source_verified."
                ));
            }
        }
        let Some(provenance) = obj.get("provenance").and_then(Value::as_object) else {
            return Err(format!(
                "Bản ghi \"{id}\" thiếu nguồn gốc hoặc thông tin giấy phép hợp lệ."
            ));
        };
        let prov_type = provenance.get("type").and_then(Value::as_str).unwrap_or("");
        let prov_ref = provenance
            .get("reference")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let prov_license = provenance
            .get("license")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if !PACK_PROVENANCE_TYPES.contains(&prov_type)
            || prov_ref.is_empty()
            || prov_license.is_empty()
        {
            return Err(format!(
                "Bản ghi \"{id}\" thiếu nguồn gốc hoặc thông tin giấy phép hợp lệ."
            ));
        }

        let norm_input = format!("{}\n{}", normalize_text(title), normalize_text(content));
        let fingerprint = sha256_hex(norm_input.as_bytes());
        if !fingerprints.insert(fingerprint) {
            return Err(format!(
                "Bản ghi \"{id}\" trùng nội dung chuẩn hóa với một bản ghi khác."
            ));
        }
        ids.insert(id.to_owned());
    }

    Ok(())
}

fn build_flat_knowledge_buffer(records: &[Value]) -> Result<Vec<u8>, String> {
    if records.is_empty() {
        return Err("Flat knowledge buffer cần ít nhất một bản ghi.".into());
    }

    let mut payload_bytes = 0usize;
    let mut parts: Vec<(&[u8], &[u8], &[u8])> = Vec::with_capacity(records.len());

    for record in records {
        let Some(obj) = record.as_object() else {
            return Err("Bản ghi phẳng không hợp lệ.".into());
        };
        let id = obj.get("id").and_then(Value::as_str).unwrap_or("");
        let question = str_field(obj, "question", "title");
        let answer = str_field(obj, "answer", "content");
        if id.is_empty() || question.is_empty() || answer.is_empty() {
            return Err(format!("Bản ghi phẳng thiếu id/question/answer: \"{id}\"."));
        }
        payload_bytes += id.len() + question.len() + answer.len();
        parts.push((id.as_bytes(), question.as_bytes(), answer.as_bytes()));
    }

    let table_bytes = parts.len() * FLAT_KNOWLEDGE_ENTRY_U32 * 4;
    let total_bytes = FLAT_KNOWLEDGE_HEADER_BYTES + table_bytes + payload_bytes;
    if total_bytes > u32::MAX as usize {
        return Err("Dung lượng .flatbin vượt quá giới hạn 32-bit.".into());
    }

    let mut buffer = vec![0u8; total_bytes];
    buffer[0..4].copy_from_slice(&FLAT_KNOWLEDGE_BUFFER_MAGIC.to_le_bytes());
    buffer[4..8].copy_from_slice(&FLAT_KNOWLEDGE_BUFFER_VERSION.to_le_bytes());
    buffer[8..12].copy_from_slice(&(parts.len() as u32).to_le_bytes());
    buffer[12..16].copy_from_slice(&0u32.to_le_bytes());

    let mut cursor = FLAT_KNOWLEDGE_HEADER_BYTES + table_bytes;
    for (index, (id_b, q_b, a_b)) in parts.into_iter().enumerate() {
        let table_off = FLAT_KNOWLEDGE_HEADER_BYTES + index * FLAT_KNOWLEDGE_ENTRY_U32 * 4;

        let id_off = cursor;
        buffer[cursor..cursor + id_b.len()].copy_from_slice(id_b);
        cursor += id_b.len();

        let q_off = cursor;
        buffer[cursor..cursor + q_b.len()].copy_from_slice(q_b);
        cursor += q_b.len();

        let a_off = cursor;
        buffer[cursor..cursor + a_b.len()].copy_from_slice(a_b);
        cursor += a_b.len();

        buffer[table_off..table_off + 4].copy_from_slice(&(id_off as u32).to_le_bytes());
        buffer[table_off + 4..table_off + 8].copy_from_slice(&(id_b.len() as u32).to_le_bytes());
        buffer[table_off + 8..table_off + 12].copy_from_slice(&(q_off as u32).to_le_bytes());
        buffer[table_off + 12..table_off + 16].copy_from_slice(&(q_b.len() as u32).to_le_bytes());
        buffer[table_off + 16..table_off + 20].copy_from_slice(&(a_off as u32).to_le_bytes());
        buffer[table_off + 20..table_off + 24].copy_from_slice(&(a_b.len() as u32).to_le_bytes());
    }

    Ok(buffer)
}

fn write_knowledge_pack(
    records: &[Value],
    pack_id: &str,
    locale: &str,
    category_id: &str,
    version: &str,
    output_dir: &Path,
) -> Result<(KnowledgePackManifest, PathBuf), String> {
    if !is_valid_pack_id(pack_id) {
        return Err("packId không hợp lệ.".into());
    }
    if locale.trim().is_empty() {
        return Err("locale không hợp lệ.".into());
    }
    if category_id.trim().is_empty() {
        return Err("categoryId không hợp lệ.".into());
    }

    validate_records(records, pack_id)?;
    let flat_buffer = build_flat_knowledge_buffer(records)?;
    fs::create_dir_all(output_dir).map_err(|e| {
        format!(
            "Không thể tạo thư mục đầu ra '{}': {e}",
            output_dir.display()
        )
    })?;

    let jsonl_file_name = format!("{pack_id}.jsonl");
    let jsonl_path = output_dir.join(&jsonl_file_name);
    let mut jsonl_writer = BufWriter::new(
        File::create(&jsonl_path)
            .map_err(|e| format!("Không thể tạo tệp JSONL '{}': {e}", jsonl_path.display()))?,
    );
    let mut jsonl_hasher = Sha256::new();

    for record in records {
        let mut obj = record
            .as_object()
            .cloned()
            .ok_or_else(|| "Bản ghi không phải object hợp lệ.".to_owned())?;
        if obj
            .get("locale")
            .and_then(Value::as_str)
            .map_or(true, |s| s.is_empty())
        {
            obj.insert("locale".into(), Value::String(locale.to_owned()));
        }
        if obj
            .get("categoryId")
            .and_then(Value::as_str)
            .map_or(true, |s| s.is_empty())
        {
            obj.insert("categoryId".into(), Value::String(category_id.to_owned()));
        }
        let mut line = serde_json::to_vec(&Value::Object(obj))
            .map_err(|e| format!("Không thể mã hóa bản ghi JSONL: {e}"))?;
        line.push(b'\n');
        jsonl_hasher.update(&line);
        jsonl_writer
            .write_all(&line)
            .map_err(|e| format!("Lỗi ghi JSONL: {e}"))?;
    }
    jsonl_writer
        .flush()
        .map_err(|e| format!("Lỗi flush JSONL: {e}"))?;
    let jsonl_sha256 = jsonl_hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();

    let flat_file_name = format!("{pack_id}.flatbin");
    let flat_sha256 = sha256_hex(&flat_buffer);
    let flat_path = output_dir.join(&flat_file_name);
    fs::write(&flat_path, &flat_buffer)
        .map_err(|e| format!("Không thể ghi tệp flatbin '{}': {e}", flat_path.display()))?;

    let manifest = KnowledgePackManifest {
        schema_version: KNOWLEDGE_PACK_SCHEMA_VERSION,
        pack_id: pack_id.to_owned(),
        version: version.to_owned(),
        locale: locale.to_owned(),
        category_id: category_id.to_owned(),
        format: "jsonl",
        record_count: records.len(),
        file_name: jsonl_file_name,
        sha256: jsonl_sha256,
        flatbin: FlatbinManifest {
            format: "flatbin",
            version: FLAT_KNOWLEDGE_BUFFER_VERSION,
            file_name: flat_file_name,
            bytes: flat_buffer.len(),
            sha256: flat_sha256,
        },
    };

    let manifest_path = output_dir.join(format!("{pack_id}.manifest.json"));
    let mut manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("Không thể tạo manifest JSON: {e}"))?;
    manifest_json.push('\n');
    fs::write(&manifest_path, manifest_json)
        .map_err(|e| format!("Không thể ghi manifest '{}': {e}", manifest_path.display()))?;

    let canonical_dir = fs::canonicalize(output_dir).unwrap_or_else(|_| output_dir.to_path_buf());
    Ok((manifest, canonical_dir))
}

fn read_source_json(input_path: &Path) -> Result<(String, Vec<Value>), String> {
    let file = File::open(input_path)
        .map_err(|e| format!("Không thể mở tệp nguồn '{}': {e}", input_path.display()))?;
    let mut reader = BufReader::new(file);
    let mut raw = Vec::new();
    reader
        .read_to_end(&mut raw)
        .map_err(|e| format!("Lỗi đọc tệp nguồn '{}': {e}", input_path.display()))?;
    let parsed: Value =
        serde_json::from_slice(&raw).map_err(|e| format!("Tệp JSON nguồn không hợp lệ: {e}"))?;
    match parsed {
        Value::Array(records) => Ok(("1.0.0".to_owned(), records)),
        Value::Object(mut obj) => {
            let version = obj
                .get("version")
                .and_then(Value::as_str)
                .unwrap_or("1.0.0")
                .to_owned();
            let records = match obj.remove("records") {
                Some(Value::Array(items)) => items,
                _ => return Err("Nguồn JSON cần mảng bản ghi hoặc trường \"records\".".into()),
            };
            Ok((version, records))
        }
        _ => Err("Nguồn JSON phải là mảng hoặc object có trường \"records\".".into()),
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 4 {
        return Err(
            "Cách dùng: demi-pack <input.json> <pack-id> <locale> <category-id> [output-dir]"
                .into(),
        );
    }
    let input_path = Path::new(&args[0]);
    let pack_id = &args[1];
    let locale = &args[2];
    let category_id = &args[3];
    let output_dir = args
        .get(4)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("public/knowledge-packs"));

    let (version, records) = read_source_json(input_path)?;
    let (manifest, canonical_dir) = write_knowledge_pack(
        &records,
        pack_id,
        locale,
        category_id,
        &version,
        &output_dir,
    )?;
    println!(
        "Đã tạo {} bản ghi trong {}.jsonl\nSHA-256: {}\nFlatbin SHA-256: {}\nThư mục: {}",
        manifest.record_count,
        manifest.pack_id,
        manifest.sha256,
        manifest.flatbin.sha256,
        canonical_dir.display()
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn sample_record(id: &str, question: &str, answer: &str) -> Value {
        json!({
            "id": id,
            "question": question,
            "answer": answer,
            "status": "published",
            "trustLevel": "source_verified",
            "provenance": {
                "type": "official",
                "reference": "https://example.org/doc",
                "license": "Apache-2.0"
            }
        })
    }

    #[test]
    fn pack_rejects_duplicate_normalized_content() {
        let records = vec![
            sample_record("a", "Rust là gì?", "Ngôn ngữ hệ thống."),
            sample_record("b", "rust la gì", "Ngôn ngữ hệ thống."),
        ];
        // Accented vs unaccented differ under normalize_text; identical normalized content collides.
        let dup_records = vec![
            sample_record("a", "Rust là gì?", "Ngôn ngữ hệ thống."),
            sample_record("b", "  RUST   là gì! ", "Ngôn ngữ hệ thống."),
        ];
        assert!(validate_records(&records, "demo.vi").is_ok());
        assert!(validate_records(&dup_records, "demo.vi").is_err());
    }

    #[test]
    fn accepts_one_hundred_thousand_records_and_rejects_the_next_record() {
        let records: Vec<Value> = (0..MAX_KNOWLEDGE_PACK_RECORDS)
            .map(|index| {
                sample_record(
                    &format!("record-{index}"),
                    &format!("Question {index}"),
                    &format!("Answer {index}"),
                )
            })
            .collect();
        assert!(validate_records(&records, "demo.vi").is_ok());

        let too_many = vec![Value::Null; MAX_KNOWLEDGE_PACK_RECORDS + 1];
        assert!(validate_records(&too_many, "demo.vi").is_err());
    }

    #[test]
    fn writes_verified_jsonl_flatbin_and_manifest() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let out_dir = env::temp_dir().join(format!("demi-pack-test-{stamp}"));
        let records = vec![
            sample_record("r1", "Demi là gì?", "Trợ lý AI chạy cục bộ."),
            sample_record("r2", "DEMF v2 là gì?", "Bộ chỉ mục phẳng trong RAM."),
        ];

        let (manifest, _) =
            write_knowledge_pack(&records, "core.vi", "vi", "general", "1.0.0", &out_dir).unwrap();
        assert_eq!(manifest.record_count, 2);
        assert_eq!(manifest.sha256.len(), 64);
        assert_eq!(manifest.flatbin.sha256.len(), 64);
        assert_eq!(manifest.flatbin.version, FLAT_KNOWLEDGE_BUFFER_VERSION);

        let flat_bytes = fs::read(out_dir.join(&manifest.flatbin.file_name)).unwrap();
        assert_eq!(flat_bytes.len(), manifest.flatbin.bytes);
        let magic = u32::from_le_bytes(flat_bytes[0..4].try_into().unwrap());
        let version = u32::from_le_bytes(flat_bytes[4..8].try_into().unwrap());
        let count = u32::from_le_bytes(flat_bytes[8..12].try_into().unwrap());
        assert_eq!(magic, FLAT_KNOWLEDGE_BUFFER_MAGIC);
        assert_eq!(version, FLAT_KNOWLEDGE_BUFFER_VERSION);
        assert_eq!(count, 2);

        let jsonl_bytes = fs::read(out_dir.join(&manifest.file_name)).unwrap();
        assert_eq!(sha256_hex(&jsonl_bytes), manifest.sha256);

        let _ = fs::remove_dir_all(&out_dir);
    }
}
