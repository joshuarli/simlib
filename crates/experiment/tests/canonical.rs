//! Canonical JSON writer and FNV-1a 64 digest tests.

use sim_experiment::canonical::{
    CANONICAL_DECIMAL_PLACES, JsonError, JsonWriter, escape_json_string, fnv1a64_digest,
    fnv1a64_hash, format_fixed,
};

#[test]
fn fnv1a64_matches_standard_published_vectors() {
    // Standard FNV-1a 64-bit test vectors from the FNV specification:
    // offset basis for the empty string, then "a" and "foobar".
    assert_eq!(fnv1a64_hash(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(fnv1a64_hash(b"a"), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(fnv1a64_hash(b"foobar"), 0x8594_4171_f739_67e8);
    assert_eq!(fnv1a64_hash(b"hello"), 0xa430_d846_80aa_bd0b);

    assert_eq!(fnv1a64_digest(b""), "fnv1a64:cbf29ce484222325");
    assert_eq!(fnv1a64_digest(b"a"), "fnv1a64:af63dc4c8601ec8c");
    assert_eq!(fnv1a64_digest(b"foobar"), "fnv1a64:85944171f73967e8");
}

#[test]
fn fnv1a64_digest_is_fixed_width_and_change_sensitive() {
    let first = fnv1a64_digest(b"simlib experiment");
    let second = fnv1a64_digest(b"simlib experiment!");
    assert_eq!(first.len(), "fnv1a64:".len() + 16);
    assert!(first.starts_with("fnv1a64:"));
    assert!(
        first["fnv1a64:".len()..]
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    );
    assert_ne!(first, second);
}

#[test]
fn escape_json_string_escapes_only_required_characters() {
    assert_eq!(escape_json_string("plain"), "\"plain\"");
    assert_eq!(escape_json_string("\"quote\""), "\"\\\"quote\\\"\"");
    assert_eq!(escape_json_string("back\\slash"), "\"back\\\\slash\"");
    assert_eq!(escape_json_string("line\nfeed"), "\"line\\nfeed\"");
    assert_eq!(
        escape_json_string("carriage\rreturn"),
        "\"carriage\\rreturn\""
    );
    assert_eq!(escape_json_string("tab\there"), "\"tab\\there\"");
    assert_eq!(escape_json_string("back\u{08}space"), "\"back\\bspace\"");
    assert_eq!(escape_json_string("form\u{0c}feed"), "\"form\\ffeed\"");
    assert_eq!(escape_json_string("\u{0000}\u{001f}"), "\"\\u0000\\u001f\"");
    // DEL (0x7f) is outside the below-0x20 control range and passes through.
    assert_eq!(escape_json_string("\u{007f}"), "\"\u{007f}\"");
    // Non-ASCII UTF-8 passes through unchanged.
    assert_eq!(
        escape_json_string("caf\u{e9} \u{1f600}"),
        "\"caf\u{e9} \u{1f600}\""
    );
}

#[test]
fn format_fixed_renders_exact_decimal_digits_and_normalizes_zero() {
    assert_eq!(format_fixed(1.5, 2).unwrap(), "1.50");
    assert_eq!(format_fixed(0.0, 3).unwrap(), "0.000");
    assert_eq!(format_fixed(-0.0, 3).unwrap(), "0.000");
    // Rounds to zero at the requested precision: negative zero is normalized.
    assert_eq!(format_fixed(-0.000_000_000_1, 9).unwrap(), "0.000000000");
    assert_eq!(format_fixed(1.0 / 3.0, 9).unwrap(), "0.333333333");
    assert_eq!(format_fixed(2.0 / 3.0, 9).unwrap(), "0.666666667");
    assert_eq!(format_fixed(0.1 + 0.2, 9).unwrap(), "0.300000000");
    assert_eq!(format_fixed(-1.25, 2).unwrap(), "-1.25");
    assert_eq!(format_fixed(123_456_789.5, 4).unwrap(), "123456789.5000");
    // No exponent notation for large finite values.
    assert_eq!(
        format_fixed(1.0e21, 2).unwrap(),
        "1000000000000000000000.00"
    );
    assert_eq!(CANONICAL_DECIMAL_PLACES, 9);
}

#[test]
fn format_fixed_rejects_nonfinite_values() {
    assert_eq!(format_fixed(f64::NAN, 9), Err(JsonError::NonFiniteNumber));
    assert_eq!(
        format_fixed(f64::INFINITY, 9),
        Err(JsonError::NonFiniteNumber)
    );
    assert_eq!(
        format_fixed(f64::NEG_INFINITY, 9),
        Err(JsonError::NonFiniteNumber)
    );
}

#[test]
fn writer_emits_compact_json_in_explicit_call_order() {
    let mut writer = JsonWriter::new();
    writer.begin_object().unwrap();
    writer.key("schema").unwrap();
    writer.string("simlib.test").unwrap();
    writer.key("count").unwrap();
    writer.u64(3).unwrap();
    writer.key("signed").unwrap();
    writer.i64(-7).unwrap();
    writer.key("ok").unwrap();
    writer.bool(true).unwrap();
    writer.key("missing").unwrap();
    writer.null().unwrap();
    writer.key("value").unwrap();
    writer.fixed(2.5, CANONICAL_DECIMAL_PLACES).unwrap();
    writer.key("nested").unwrap();
    writer.begin_array().unwrap();
    writer.begin_object().unwrap();
    writer.key("name").unwrap();
    writer.string("a\"b").unwrap();
    writer.key("items").unwrap();
    writer.begin_array().unwrap();
    writer.u64(1).unwrap();
    writer.u64(2).unwrap();
    writer.end_array().unwrap();
    writer.end_object().unwrap();
    writer.bool(false).unwrap();
    writer.end_array().unwrap();
    writer.end_object().unwrap();
    let json = writer.finish().unwrap();
    assert_eq!(
        json,
        "{\"schema\":\"simlib.test\",\"count\":3,\"signed\":-7,\"ok\":true,\"missing\":null,\
         \"value\":2.500000000,\"nested\":[{\"name\":\"a\\\"b\",\"items\":[1,2]},false]}"
    );
}

#[test]
fn writer_rejects_duplicate_keys_and_malformed_nesting() {
    let mut writer = JsonWriter::new();
    assert_eq!(
        writer.key("outside"),
        Err(JsonError::Structural("object key outside object"))
    );

    writer.begin_object().unwrap();
    writer.key("a").unwrap();
    assert_eq!(
        writer.key("b"),
        Err(JsonError::Structural("object key while value pending"))
    );
    writer.string("v").unwrap();
    assert_eq!(
        writer.key("a"),
        Err(JsonError::Structural("duplicate object key"))
    );
    writer.key("b").unwrap();
    assert_eq!(
        writer.end_object(),
        Err(JsonError::Structural("object key without value"))
    );
    writer.string("w").unwrap();
    assert_eq!(
        writer.end_array(),
        Err(JsonError::Structural("array end outside array"))
    );
    writer.end_object().unwrap();
    let json = writer.finish().unwrap();
    assert_eq!(json, "{\"a\":\"v\",\"b\":\"w\"}");

    let mut array_writer = JsonWriter::new();
    array_writer.begin_array().unwrap();
    assert_eq!(
        array_writer.key("a"),
        Err(JsonError::Structural("object key outside object"))
    );
    assert_eq!(
        array_writer.end_object(),
        Err(JsonError::Structural("object end outside object"))
    );
    array_writer.end_array().unwrap();
    assert_eq!(array_writer.finish().unwrap(), "[]");

    let mut object_value = JsonWriter::new();
    object_value.begin_object().unwrap();
    assert_eq!(
        object_value.string("orphan"),
        Err(JsonError::Structural("object value without key"))
    );
}

#[test]
fn writer_rejects_multiple_roots_empty_documents_and_unclosed_containers() {
    assert_eq!(
        JsonWriter::new().finish(),
        Err(JsonError::Structural("empty document"))
    );

    let mut unclosed = JsonWriter::new();
    unclosed.begin_object().unwrap();
    unclosed.key("a").unwrap();
    unclosed.u64(1).unwrap();
    assert_eq!(
        unclosed.finish(),
        Err(JsonError::Structural("unclosed container"))
    );

    let mut multiple = JsonWriter::new();
    multiple.begin_object().unwrap();
    multiple.end_object().unwrap();
    assert_eq!(
        multiple.u64(1),
        Err(JsonError::Structural("multiple root values"))
    );
}

#[test]
fn writer_fixed_rejects_nonfinite_without_corrupting_structure() {
    let mut writer = JsonWriter::new();
    writer.begin_object().unwrap();
    writer.key("bad").unwrap();
    assert_eq!(writer.fixed(f64::NAN, 9), Err(JsonError::NonFiniteNumber));
    // The key is still pending after the rejected value, so a valid value can
    // still fill it and the document remains structurally sound.
    writer.null().unwrap();
    assert_eq!(
        writer.string("extra"),
        Err(JsonError::Structural("object value without key"))
    );
    writer.end_object().unwrap();
    assert_eq!(writer.finish().unwrap(), "{\"bad\":null}");
}

#[test]
fn json_error_display_is_informative() {
    assert_eq!(
        format!("{}", JsonError::NonFiniteNumber),
        "canonical JSON requires a finite number"
    );
    assert_eq!(
        format!("{}", JsonError::Structural("duplicate object key")),
        "canonical JSON structure error: duplicate object key"
    );
}
