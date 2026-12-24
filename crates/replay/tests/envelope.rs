//! Envelope framing, digest verification, compatibility rejection and host
//! file persistence checks.

mod common;

use std::fs;
use std::io::Write as _;

use common::{
    ENGINE, PROFILE, RULESET, SCHEMA, SyntheticConsumer, TestDir, decode_payload, initial_state,
    make_identity, native_config, native_identity, payload_bytes, pending_bytes, probe_differences,
    rng_bytes, run_tick,
};
use sim_replay::{
    ArtifactIdentity, CodecId, DigestAlgorithm, DivergenceDetail, Envelope, EnvelopeError,
    FORMAT_ID, FORMAT_MAGIC, FORMAT_VERSION, FileError, IdentityError, IdentityField,
    IntegrityField, ReplayConfig, ReplayEquivalence, RestoreError, compare_checkpoints,
    read_artifact, write_artifact_atomic, write_atomic, write_atomic_with,
};

const VERSION_OFFSET: usize = 8;
const CODEC_OFFSET: usize = 10;
const DIGEST_OFFSET: usize = 11;
const PAYLOAD_LEN_OFFSET: usize = 12;
const CLOCK_OFFSET: usize = 20;
const ENGINE_LEN_OFFSET: usize = 28;

fn set_u16(bytes: &mut [u8], offset: usize, value: u16) {
    bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn set_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn captured_fixture(algorithm: DigestAlgorithm) -> (Envelope, Vec<u8>) {
    let config = native_config(algorithm);
    let mut state = initial_state();
    run_tick(&mut state);
    run_tick(&mut state);
    let consumer = SyntheticConsumer::new();
    let envelope = config.capture(&consumer, &state).expect("capture succeeds");
    let bytes = envelope.encode();
    (envelope, bytes)
}

fn dir_entries(dir: &std::path::Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .expect("read test dir")
        .map(|entry| {
            entry
                .expect("dir entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    names
}

#[test]
fn envelope_roundtrip_is_canonical_for_both_digest_algorithms() {
    assert_eq!(FORMAT_ID, "simlib.replay");
    assert_eq!(FORMAT_MAGIC, *b"SIMREPLY");
    assert_eq!(FORMAT_VERSION, 1);

    for algorithm in [DigestAlgorithm::Fnv1a64, DigestAlgorithm::Sha256] {
        let (envelope, bytes) = captured_fixture(algorithm);
        assert_eq!(envelope.format_version(), FORMAT_VERSION);
        assert_eq!(envelope.codec(), CodecId::Raw);
        assert_eq!(envelope.codec().id(), "raw");
        assert_eq!(envelope.digest_algorithm(), algorithm);
        assert_eq!(envelope.digest_algorithm().id(), algorithm.id());
        assert_eq!(envelope.identity(), &native_identity());
        assert_eq!(envelope.clock(), 2);
        assert_eq!(
            envelope.rng_integrity().algorithm(),
            algorithm,
            "integrity digest algorithm is recorded"
        );
        assert!(
            envelope
                .payload_digest()
                .to_string()
                .starts_with(algorithm.id())
        );
        assert!(envelope.verify().is_ok());

        let decoded = Envelope::decode(&bytes).expect("decode sealed envelope");
        assert_eq!(decoded, envelope);
        assert_eq!(decoded.encode(), bytes, "encoding is canonical");
        assert_eq!(
            decoded.payload(),
            envelope.payload(),
            "opaque payload is preserved byte for byte"
        );
    }
}

#[test]
fn opaque_binary_payload_roundtrips_unchanged() {
    let payload = [0u8, 1, 2, 0xff, 0x80, 0x00, 0x7f, 0xfe];
    for algorithm in [DigestAlgorithm::Fnv1a64, DigestAlgorithm::Sha256] {
        let envelope = Envelope::seal(
            native_identity(),
            algorithm,
            42,
            b"rng-view",
            b"pending-view",
            &payload,
        );
        let encoded = envelope.encode();
        let decoded = Envelope::decode(&encoded).expect("decode opaque payload");
        assert_eq!(decoded.payload(), payload);
        assert_eq!(decoded, envelope);
        assert_eq!(decoded.encode(), encoded);
    }
}

#[test]
fn unknown_format_versions_are_rejected() {
    let (_, valid) = captured_fixture(DigestAlgorithm::Sha256);
    for version in [0u16, 2, 99, u16::MAX] {
        let mut bytes = valid.clone();
        set_u16(&mut bytes, VERSION_OFFSET, version);
        assert_eq!(
            Envelope::decode(&bytes),
            Err(EnvelopeError::UnsupportedFormatVersion(version)),
            "version {version} must be rejected"
        );
    }
}

#[test]
fn unknown_codec_and_digest_algorithm_are_rejected() {
    let (_, valid) = captured_fixture(DigestAlgorithm::Fnv1a64);

    let mut bad_codec = valid.clone();
    bad_codec[CODEC_OFFSET] = 9;
    assert_eq!(
        Envelope::decode(&bad_codec),
        Err(EnvelopeError::UnsupportedCodec(9))
    );

    let mut bad_digest = valid.clone();
    bad_digest[DIGEST_OFFSET] = 9;
    assert_eq!(
        Envelope::decode(&bad_digest),
        Err(EnvelopeError::UnsupportedDigestAlgorithm(9))
    );
}

#[test]
fn bad_magic_and_short_header_are_rejected() {
    let (_, valid) = captured_fixture(DigestAlgorithm::Fnv1a64);
    let mut bad_magic = valid.clone();
    bad_magic[0] ^= 0x01;
    assert_eq!(Envelope::decode(&bad_magic), Err(EnvelopeError::BadMagic));

    for short in 0..8 {
        assert!(
            matches!(
                Envelope::decode(&valid[..short]),
                Err(EnvelopeError::Truncated { .. })
            ),
            "input length {short} must be reported as truncated"
        );
    }
}

#[test]
fn corruption_is_rejected_before_consumer_decode() {
    for algorithm in [DigestAlgorithm::Fnv1a64, DigestAlgorithm::Sha256] {
        let (envelope, valid) = captured_fixture(algorithm);
        let config = native_config(algorithm);
        let payload_len = envelope.payload().len();
        let digest_len = algorithm.digest_len();

        let mut payload_corrupt = valid.clone();
        let last = payload_corrupt.len() - 1;
        payload_corrupt[last] ^= 0xff;
        let consumer = SyntheticConsumer::new();
        let error = config
            .restore_bytes(&consumer, &payload_corrupt)
            .expect_err("corrupt payload must fail");
        assert!(
            matches!(
                error,
                RestoreError::Envelope(EnvelopeError::DigestMismatch { .. })
            ),
            "got {error:?}"
        );
        assert_eq!(
            consumer.decode_calls.get(),
            0,
            "consumer decode must not run before digest verification"
        );

        let mut header_corrupt = valid.clone();
        header_corrupt[CLOCK_OFFSET] ^= 0x01;
        let consumer = SyntheticConsumer::new();
        let error = config
            .restore_bytes(&consumer, &header_corrupt)
            .expect_err("corrupt header must fail");
        assert!(matches!(
            error,
            RestoreError::Envelope(EnvelopeError::DigestMismatch { .. })
        ));
        assert_eq!(consumer.decode_calls.get(), 0);

        let digest_offset = valid.len() - payload_len - digest_len;
        let mut digest_corrupt = valid.clone();
        digest_corrupt[digest_offset] ^= 0x80;
        assert!(matches!(
            Envelope::decode(&digest_corrupt),
            Err(EnvelopeError::DigestMismatch { .. })
        ));

        let mut trailer_appended = valid.clone();
        trailer_appended.push(0xaa);
        assert_eq!(
            Envelope::decode(&trailer_appended),
            Err(EnvelopeError::TrailingBytes { count: 1 })
        );
    }
}

#[test]
fn every_truncation_is_rejected() {
    let (_, valid) = captured_fixture(DigestAlgorithm::Sha256);
    for cut in 0..valid.len() {
        let result = Envelope::decode(&valid[..cut]);
        assert!(
            matches!(result, Err(EnvelopeError::Truncated { .. })),
            "truncation at {cut} must be Truncated, got {result:?}"
        );
    }
    assert!(Envelope::decode(&valid).is_ok());
}

#[test]
fn malformed_sizes_are_rejected() {
    let (envelope, valid) = captured_fixture(DigestAlgorithm::Fnv1a64);
    let actual_payload_len = u64::try_from(envelope.payload().len()).unwrap();

    let mut short_declared = valid.clone();
    set_u64(
        &mut short_declared,
        PAYLOAD_LEN_OFFSET,
        actual_payload_len - 1,
    );
    assert_eq!(
        Envelope::decode(&short_declared),
        Err(EnvelopeError::TrailingBytes { count: 1 })
    );

    let mut long_declared = valid.clone();
    set_u64(
        &mut long_declared,
        PAYLOAD_LEN_OFFSET,
        actual_payload_len + 1,
    );
    assert_eq!(
        Envelope::decode(&long_declared),
        Err(EnvelopeError::Truncated {
            field: "payload",
            expected: usize::try_from(actual_payload_len + 1).unwrap(),
            available: usize::try_from(actual_payload_len).unwrap(),
        })
    );

    let mut huge_declared = valid.clone();
    set_u64(&mut huge_declared, PAYLOAD_LEN_OFFSET, u64::MAX);
    assert!(matches!(
        Envelope::decode(&huge_declared),
        Err(EnvelopeError::Truncated {
            field: "payload",
            ..
        }) | Err(EnvelopeError::MalformedSize {
            field: "payload_len",
            ..
        })
    ));

    let mut oversized_identity = valid.clone();
    set_u16(
        &mut oversized_identity,
        ENGINE_LEN_OFFSET,
        u16::try_from(sim_replay::identity::MAX_IDENTITY_LEN + 1).unwrap(),
    );
    assert_eq!(
        Envelope::decode(&oversized_identity),
        Err(EnvelopeError::MalformedSize {
            field: "engine",
            value: u64::try_from(sim_replay::identity::MAX_IDENTITY_LEN + 1).unwrap(),
            max: u64::try_from(sim_replay::identity::MAX_IDENTITY_LEN).unwrap(),
        })
    );

    let mut empty_identity = valid.clone();
    set_u16(&mut empty_identity, ENGINE_LEN_OFFSET, 0);
    assert_eq!(
        Envelope::decode(&empty_identity),
        Err(EnvelopeError::InvalidIdentity {
            field: IdentityField::Engine,
            source: IdentityError::Empty,
        })
    );

    let mut invalid_identity = valid.clone();
    invalid_identity[ENGINE_LEN_OFFSET + 2] = b' ';
    assert_eq!(
        Envelope::decode(&invalid_identity),
        Err(EnvelopeError::InvalidIdentity {
            field: IdentityField::Engine,
            source: IdentityError::InvalidCharacter(' '),
        })
    );
}

#[test]
fn wrong_identity_fields_are_rejected_before_decode() {
    let base = native_identity();
    let cases: [(&str, ArtifactIdentity, IdentityField); 4] = [
        (
            "engine",
            make_identity("other-engine", RULESET, SCHEMA, PROFILE),
            IdentityField::Engine,
        ),
        (
            "ruleset",
            make_identity(ENGINE, "other-ruleset", SCHEMA, PROFILE),
            IdentityField::Ruleset,
        ),
        (
            "schema",
            make_identity(ENGINE, RULESET, "other-schema", PROFILE),
            IdentityField::Schema,
        ),
        (
            "profile",
            make_identity(ENGINE, RULESET, SCHEMA, "other-profile"),
            IdentityField::Profile,
        ),
    ];

    for (name, actual_identity, expected_field) in cases {
        let artifact_config = ReplayConfig::new(actual_identity.clone(), DigestAlgorithm::Sha256);
        let state = initial_state();
        let capture_consumer = SyntheticConsumer::new();
        let envelope = artifact_config
            .capture(&capture_consumer, &state)
            .expect("capture with alternate identity");
        let encoded = envelope.encode();

        let expected_config = native_config(DigestAlgorithm::Sha256);
        let restore_consumer = SyntheticConsumer::new();
        let error = expected_config
            .restore_bytes(&restore_consumer, &encoded)
            .expect_err("wrong identity must fail");
        match error {
            RestoreError::Identity(mismatch) => {
                assert_eq!(mismatch.field, expected_field, "case {name}");
                let (expected, actual) = match expected_field {
                    IdentityField::Engine => (&base.engine, &actual_identity.engine),
                    IdentityField::Ruleset => (&base.ruleset, &actual_identity.ruleset),
                    IdentityField::Schema => (&base.schema, &actual_identity.schema),
                    IdentityField::Profile => (&base.profile, &actual_identity.profile),
                };
                assert_eq!(&mismatch.expected, expected, "case {name}");
                assert_eq!(&mismatch.actual, actual, "case {name}");
            }
            other => panic!("case {name}: unexpected error {other:?}"),
        }
        assert_eq!(
            restore_consumer.decode_calls.get(),
            0,
            "case {name}: decode must not run on identity mismatch"
        );

        // A valid artifact with a different identity is not corruption.
        assert!(Envelope::decode(&encoded).is_ok());
    }
}

#[test]
fn wrong_profile_schema_and_ruleset_report_exact_values() {
    let base = native_identity();
    for (field, artifact_identity) in [
        (
            IdentityField::Ruleset,
            make_identity(ENGINE, "other-ruleset", SCHEMA, PROFILE),
        ),
        (
            IdentityField::Schema,
            make_identity(ENGINE, RULESET, "other-schema", PROFILE),
        ),
        (
            IdentityField::Profile,
            make_identity(ENGINE, RULESET, SCHEMA, "other-profile"),
        ),
    ] {
        let state = initial_state();
        let envelope = ReplayConfig::new(artifact_identity.clone(), DigestAlgorithm::Fnv1a64)
            .capture(&SyntheticConsumer::new(), &state)
            .unwrap();
        let consumer = SyntheticConsumer::new();
        let error = native_config(DigestAlgorithm::Fnv1a64)
            .restore(&consumer, &envelope)
            .unwrap_err();
        let RestoreError::Identity(mismatch) = error else {
            panic!("expected identity mismatch, got {error:?}");
        };
        assert_eq!(mismatch.field, field);
        let expected = match field {
            IdentityField::Engine => &base.engine,
            IdentityField::Ruleset => &base.ruleset,
            IdentityField::Schema => &base.schema,
            IdentityField::Profile => &base.profile,
        };
        let actual = match field {
            IdentityField::Engine => &artifact_identity.engine,
            IdentityField::Ruleset => &artifact_identity.ruleset,
            IdentityField::Schema => &artifact_identity.schema,
            IdentityField::Profile => &artifact_identity.profile,
        };
        assert_eq!(&mismatch.expected, expected);
        assert_eq!(&mismatch.actual, actual);
        assert_eq!(consumer.decode_calls.get(), 0);
    }
}

#[test]
fn clock_rng_pending_and_validation_hooks_reject_inconsistent_state() {
    let state = initial_state();
    let payload = payload_bytes(&state);
    let rng = rng_bytes(&state);
    let pending = pending_bytes(&state);
    let consumer = SyntheticConsumer::new();
    let config = native_config(DigestAlgorithm::Fnv1a64);

    let wrong_clock = Envelope::seal(
        native_identity(),
        DigestAlgorithm::Fnv1a64,
        state.tick + 1,
        &rng,
        &pending,
        &payload,
    );
    assert!(matches!(
        config.restore(&consumer, &wrong_clock),
        Err(RestoreError::ClockMismatch {
            envelope: 1,
            state: 0
        })
    ));

    let mut bad_rng = rng.clone();
    bad_rng[0] ^= 0x01;
    let rng_mismatch = Envelope::seal(
        native_identity(),
        DigestAlgorithm::Fnv1a64,
        state.tick,
        &bad_rng,
        &pending,
        &payload,
    );
    assert!(matches!(
        config.restore(&consumer, &rng_mismatch),
        Err(RestoreError::Integrity {
            field: IntegrityField::Rng,
            ..
        })
    ));

    let mut bad_pending = pending.clone();
    bad_pending[0] ^= 0x01;
    let pending_mismatch = Envelope::seal(
        native_identity(),
        DigestAlgorithm::Fnv1a64,
        state.tick,
        &rng,
        &bad_pending,
        &payload,
    );
    assert!(matches!(
        config.restore(&consumer, &pending_mismatch),
        Err(RestoreError::Integrity {
            field: IntegrityField::PendingWork,
            ..
        })
    ));

    let decode_error = Envelope::seal(
        native_identity(),
        DigestAlgorithm::Fnv1a64,
        state.tick,
        &rng,
        &pending,
        b"not-a-consumer-payload",
    );
    assert!(matches!(
        config.restore(&consumer, &decode_error),
        Err(RestoreError::Decode(_))
    ));

    let valid = config.capture(&SyntheticConsumer::new(), &state).unwrap();
    let mut validator = SyntheticConsumer::new();
    validator.fail_validation = true;
    assert!(matches!(
        config.restore(&validator, &valid),
        Err(RestoreError::Validate(_))
    ));
    assert_eq!(validator.decode_calls.get(), 1);

    // Sanity: the unmodified envelope restores and reports the expected clock.
    let restored = config.restore(&consumer, &valid).expect("valid restore");
    assert_eq!(restored, state);
}

#[test]
fn capture_and_restore_preserve_state_after_ticks() {
    let config = native_config(DigestAlgorithm::Sha256);
    let consumer = SyntheticConsumer::new();
    let mut state = initial_state();
    run_tick(&mut state);
    run_tick(&mut state);
    run_tick(&mut state);
    let envelope = config.capture(&consumer, &state).unwrap();
    let bytes = envelope.encode();
    let decoded = Envelope::decode(&bytes).unwrap();
    assert_eq!(decoded, envelope);
    let restored = config.restore(&consumer, &decoded).unwrap();
    assert_eq!(restored, state);
    assert_eq!(decode_payload(decoded.payload()).unwrap(), state);
}

#[test]
fn atomic_write_and_verified_read() {
    let dir = TestDir::new("atomic-write");
    let path = dir.path().join("checkpoint.replay");
    let (envelope, encoded) = captured_fixture(DigestAlgorithm::Fnv1a64);

    write_artifact_atomic(&path, &envelope).expect("write artifact atomically");
    assert_eq!(fs::read(&path).unwrap(), encoded);
    assert_eq!(read_artifact(&path).unwrap(), envelope);
    assert_eq!(
        dir_entries(dir.path()),
        vec!["checkpoint.replay".to_string()]
    );

    let mut next_state = initial_state();
    for _ in 0..6 {
        run_tick(&mut next_state);
    }
    let next_envelope = native_config(DigestAlgorithm::Fnv1a64)
        .capture(&SyntheticConsumer::new(), &next_state)
        .unwrap();
    write_artifact_atomic(&path, &next_envelope).expect("replace artifact atomically");
    assert_eq!(read_artifact(&path).unwrap(), next_envelope);

    // Verification happens on read: a corrupted file is rejected.
    let mut corrupt = encoded.clone();
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0xff;
    fs::write(&path, &corrupt).unwrap();
    let error = read_artifact(&path).unwrap_err();
    assert!(matches!(
        error,
        FileError::Envelope(EnvelopeError::DigestMismatch { .. })
    ));

    // Truncated file is rejected as well.
    fs::write(&path, &encoded[..encoded.len() - 1]).unwrap();
    assert!(matches!(
        read_artifact(&path),
        Err(FileError::Envelope(EnvelopeError::Truncated {
            field: "payload",
            ..
        }))
    ));

    let missing = read_artifact(&dir.path().join("missing.replay")).unwrap_err();
    assert!(matches!(missing, FileError::Io { .. }));
}

#[test]
fn interrupted_write_leaves_previous_artifact_intact() {
    let dir = TestDir::new("interrupted-write");
    let path = dir.path().join("checkpoint.replay");
    let (envelope, encoded) = captured_fixture(DigestAlgorithm::Sha256);
    write_atomic(&path, &encoded).expect("seed artifact");
    assert_eq!(read_artifact(&path).unwrap(), envelope);

    let error = write_atomic_with(&path, |file| {
        file.write_all(b"partial interrupted bytes")?;
        Err(std::io::Error::other("simulated interruption"))
    })
    .expect_err("injected failure must propagate");
    assert!(matches!(error, FileError::Io { .. }));

    assert_eq!(
        fs::read(&path).unwrap(),
        encoded,
        "previous artifact bytes are untouched"
    );
    assert_eq!(read_artifact(&path).unwrap(), envelope);
    assert_eq!(
        dir_entries(dir.path()),
        vec!["checkpoint.replay".to_string()],
        "temporary file is cleaned up after a failed write"
    );

    // A failed first write leaves no target and no temporary file.
    let fresh_path = dir.path().join("fresh.replay");
    let error = write_atomic_with(&fresh_path, |file| {
        file.write_all(b"partial")?;
        Err(std::io::Error::other(
            "simulated interruption before first commit",
        ))
    })
    .expect_err("injected failure must propagate");
    assert!(matches!(error, FileError::Io { .. }));
    assert!(!fresh_path.exists());
    assert_eq!(
        dir_entries(dir.path()),
        vec!["checkpoint.replay".to_string()]
    );

    // The hook also supports a successful atomic replacement.
    let replacement = b"replacement artifact bytes";
    write_atomic_with(&path, |file| file.write_all(replacement)).expect("successful hook write");
    assert_eq!(fs::read(&path).unwrap(), replacement);
}

#[test]
fn synthetic_probe_and_native_identity_detail_are_available() {
    // Keeps the common helper exercised in this binary and proves that a
    // wrong native identity is reported as an identity divergence detail.
    let config = native_config(DigestAlgorithm::Fnv1a64);
    let state = initial_state();
    let left = config.capture(&SyntheticConsumer::new(), &state).unwrap();
    let other_identity = make_identity(ENGINE, RULESET, SCHEMA, "profile-other");
    let right = ReplayConfig::new(other_identity, DigestAlgorithm::Fnv1a64)
        .capture(&SyntheticConsumer::new(), &state)
        .unwrap();
    let comparison = compare_checkpoints(
        &[left],
        &[right],
        ReplayEquivalence::NativeDeterministic,
        &|l: &Envelope, r: &Envelope| probe_differences(l, r),
    );
    let divergence = comparison.divergence.expect("profile causes divergence");
    assert!(divergence.details.iter().any(|detail| matches!(
        detail,
        DivergenceDetail::Identity {
            field: IdentityField::Profile,
            ..
        }
    )));
    assert_eq!(comparison.matched, 0);
}
