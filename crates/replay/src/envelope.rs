//! Versioned artifact envelope around an opaque consumer checkpoint payload.
//!
//! # Encoding
//!
//! All numeric envelope fields are fixed-width little-endian. Identities are a
//! little-endian `u16` byte length followed by printable ASCII bytes. The
//! layout is:
//!
//! | Field | Width |
//! | --- | --- |
//! | magic | 8 bytes (`SIMREPLY`) |
//! | format version | `u16` |
//! | codec tag | `u8` |
//! | digest algorithm tag | `u8` |
//! | payload length | `u64` |
//! | clock | `u64` |
//! | engine, ruleset, schema, profile identities | `u16` length + bytes each |
//! | RNG integrity digest | digest algorithm width |
//! | pending-work integrity digest | digest algorithm width |
//! | payload digest | digest algorithm width |
//! | payload | declared payload length bytes |
//!
//! The payload digest is computed over every preceding header byte plus the
//! payload bytes, so corruption of the header or payload is detected before any
//! consumer decoder runs. RNG and pending-work integrity digests are computed
//! over canonical consumer bytes supplied at seal time and are verified again
//! against restored state by [`crate::ReplayConfig::restore`].
//!
//! The only codec is the uncompressed [`CodecId::Raw`]. Compression is
//! deliberately absent until measured evidence justifies a codec; an unknown
//! codec tag is rejected. Format version 1 is the only supported version and
//! unknown or older versions are rejected rather than migrated.

use core::fmt;

use crate::digest::{Digest, DigestAlgorithm};
use crate::identity::{
    ArtifactIdentity, Identity, IdentityError, IdentityField, IdentityMismatch, MAX_IDENTITY_LEN,
};

/// Textual identifier for the replay envelope format.
pub const FORMAT_ID: &str = "simlib.replay";

/// Eight-byte magic that begins every replay envelope.
pub const FORMAT_MAGIC: [u8; 8] = *b"SIMREPLY";

/// The only supported envelope format version.
pub const FORMAT_VERSION: u16 = 1;

/// Payload codec recorded in the envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CodecId {
    /// Uncompressed consumer canonical bytes (identity codec).
    Raw,
}

impl CodecId {
    /// Stable identifier recorded in envelopes and manifests.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Raw => "raw",
        }
    }

    const fn tag(self) -> u8 {
        match self {
            Self::Raw => 1,
        }
    }

    const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::Raw),
            _ => None,
        }
    }
}

/// Which integrity digest was involved in a mismatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntegrityField {
    /// RNG state integrity digest.
    Rng,
    /// Pending-work integrity digest.
    PendingWork,
}

impl IntegrityField {
    /// Stable lowercase identifier used in diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rng => "rng",
            Self::PendingWork => "pending_work",
        }
    }
}

impl fmt::Display for IntegrityField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Reasons an artifact envelope cannot be sealed, decoded or verified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnvelopeError {
    /// The leading bytes did not match [`FORMAT_MAGIC`].
    BadMagic,
    /// The format version is not supported by this build.
    UnsupportedFormatVersion(u16),
    /// The codec tag is unknown.
    UnsupportedCodec(u8),
    /// The digest algorithm tag is unknown.
    UnsupportedDigestAlgorithm(u8),
    /// The byte stream ended before a field or payload was complete.
    Truncated {
        /// Name of the field being read.
        field: &'static str,
        /// Number of bytes the field or payload requires.
        expected: usize,
        /// Number of bytes actually remaining.
        available: usize,
    },
    /// A declared length was structurally invalid.
    MalformedSize {
        /// Name of the length field.
        field: &'static str,
        /// Declared or observed value.
        value: u64,
        /// Largest accepted value.
        max: u64,
    },
    /// Extra bytes followed the declared payload.
    TrailingBytes {
        /// Number of unclaimed trailing bytes.
        count: usize,
    },
    /// An identity field was not a valid identifier.
    InvalidIdentity {
        /// Which identity field was invalid.
        field: IdentityField,
        /// Underlying validation error.
        source: IdentityError,
    },
    /// The authenticated digest did not match the envelope contents.
    DigestMismatch {
        /// Digest recorded in the envelope.
        expected: Digest,
        /// Digest recomputed from the envelope bytes.
        actual: Digest,
    },
}

impl fmt::Display for EnvelopeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => f.write_str("bad envelope magic"),
            Self::UnsupportedFormatVersion(version) => {
                write!(f, "unsupported envelope format version {version}")
            }
            Self::UnsupportedCodec(tag) => write!(f, "unsupported envelope codec tag {tag}"),
            Self::UnsupportedDigestAlgorithm(tag) => {
                write!(f, "unsupported digest algorithm tag {tag}")
            }
            Self::Truncated {
                field,
                expected,
                available,
            } => write!(
                f,
                "truncated envelope field `{field}`: need {expected} bytes, {available} available"
            ),
            Self::MalformedSize { field, value, max } => {
                write!(
                    f,
                    "malformed size for `{field}`: value {value} exceeds {max}"
                )
            }
            Self::TrailingBytes { count } => {
                write!(f, "{count} trailing bytes after envelope payload")
            }
            Self::InvalidIdentity { field, source } => {
                write!(f, "invalid {field} identity: {source}")
            }
            Self::DigestMismatch { expected, actual } => {
                write!(
                    f,
                    "payload digest mismatch: envelope {expected}, actual {actual}"
                )
            }
        }
    }
}

impl std::error::Error for EnvelopeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidIdentity { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// A verified replay artifact: metadata plus opaque consumer payload bytes.
///
/// Values are produced by [`Envelope::seal`] or [`Envelope::decode`]; both
/// compute or verify the authenticated digest. The payload is never interpreted
/// by this crate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Envelope {
    codec: CodecId,
    digest_algorithm: DigestAlgorithm,
    identity: ArtifactIdentity,
    clock: u64,
    rng_integrity: Digest,
    pending_work_integrity: Digest,
    payload_digest: Digest,
    payload: Vec<u8>,
}

impl Envelope {
    /// Seals consumer-owned payload and integrity views into an envelope.
    ///
    /// `rng_state_bytes` and `pending_work_bytes` are canonical consumer bytes
    /// (not human-readable diagnostics); they are hashed with
    /// `digest_algorithm` and recorded as the RNG and pending-work integrity
    /// fields. The payload digest covers the header plus `payload`.
    #[must_use]
    pub fn seal(
        identity: ArtifactIdentity,
        digest_algorithm: DigestAlgorithm,
        clock: u64,
        rng_state_bytes: &[u8],
        pending_work_bytes: &[u8],
        payload: &[u8],
    ) -> Self {
        let codec = CodecId::Raw;
        let rng_integrity = digest_algorithm.hash(rng_state_bytes);
        let pending_work_integrity = digest_algorithm.hash(pending_work_bytes);
        let payload_len = u64::try_from(payload.len()).expect("payload length fits in u64");
        let prefix = encode_prefix(
            &identity,
            codec,
            digest_algorithm,
            payload_len,
            clock,
            &rng_integrity,
            &pending_work_integrity,
        );
        let payload_digest = digest_algorithm.hash_slices(&[&prefix, payload]);
        Self {
            codec,
            digest_algorithm,
            identity,
            clock,
            rng_integrity,
            pending_work_integrity,
            payload_digest,
            payload: payload.to_vec(),
        }
    }

    /// Decodes an envelope from `bytes` and verifies its digest before the
    /// payload is exposed to any decoder.
    ///
    /// # Errors
    ///
    /// Rejects bad magic, unsupported format version, codec or digest
    /// algorithm, truncated or malformed fields, trailing bytes, invalid
    /// identities and digest mismatches.
    pub fn decode(bytes: &[u8]) -> Result<Self, EnvelopeError> {
        let mut reader = Reader::new(bytes);
        let magic = reader.take(FORMAT_MAGIC.len(), "magic")?;
        if magic != FORMAT_MAGIC {
            return Err(EnvelopeError::BadMagic);
        }
        let version = reader.u16_le("format_version")?;
        if version != FORMAT_VERSION {
            return Err(EnvelopeError::UnsupportedFormatVersion(version));
        }
        let codec_tag = reader.u8("codec")?;
        let codec =
            CodecId::from_tag(codec_tag).ok_or(EnvelopeError::UnsupportedCodec(codec_tag))?;
        let algorithm_tag = reader.u8("digest_algorithm")?;
        let digest_algorithm = DigestAlgorithm::from_tag(algorithm_tag)
            .ok_or(EnvelopeError::UnsupportedDigestAlgorithm(algorithm_tag))?;
        let payload_len_u64 = reader.u64_le("payload_len")?;
        let payload_len =
            usize::try_from(payload_len_u64).map_err(|_| EnvelopeError::MalformedSize {
                field: "payload_len",
                value: payload_len_u64,
                max: u64::try_from(usize::MAX).unwrap_or(u64::MAX),
            })?;
        let clock = reader.u64_le("clock")?;
        let engine = decode_identity(&mut reader, IdentityField::Engine)?;
        let ruleset = decode_identity(&mut reader, IdentityField::Ruleset)?;
        let schema = decode_identity(&mut reader, IdentityField::Schema)?;
        let profile = decode_identity(&mut reader, IdentityField::Profile)?;
        let rng_integrity_bytes = reader.take(digest_algorithm.digest_len(), "rng_integrity")?;
        let rng_integrity = Digest::from_raw(digest_algorithm, rng_integrity_bytes);
        let pending_bytes = reader.take(digest_algorithm.digest_len(), "pending_work_integrity")?;
        let pending_work_integrity = Digest::from_raw(digest_algorithm, pending_bytes);
        let header_end = reader.pos();
        let payload_digest_bytes = reader.take(digest_algorithm.digest_len(), "payload_digest")?;
        let payload_digest = Digest::from_raw(digest_algorithm, payload_digest_bytes);

        let available = reader.remaining();
        if available < payload_len {
            return Err(EnvelopeError::Truncated {
                field: "payload",
                expected: payload_len,
                available,
            });
        }
        if available > payload_len {
            return Err(EnvelopeError::TrailingBytes {
                count: available - payload_len,
            });
        }
        let payload = reader.take(payload_len, "payload")?;
        let actual_digest = digest_algorithm.hash_slices(&[&bytes[..header_end], payload]);
        if actual_digest != payload_digest {
            return Err(EnvelopeError::DigestMismatch {
                expected: payload_digest,
                actual: actual_digest,
            });
        }

        Ok(Self {
            codec,
            digest_algorithm,
            identity: ArtifactIdentity::new(engine, ruleset, schema, profile),
            clock,
            rng_integrity,
            pending_work_integrity,
            payload_digest,
            payload: payload.to_vec(),
        })
    }

    /// Recomputes the authenticated digest and compares it with the recorded
    /// payload digest.
    ///
    /// # Errors
    ///
    /// Returns [`EnvelopeError::DigestMismatch`] if the stored metadata and
    /// payload no longer hash to the recorded digest.
    pub fn verify(&self) -> Result<(), EnvelopeError> {
        let prefix = encode_prefix(
            &self.identity,
            self.codec,
            self.digest_algorithm,
            u64::try_from(self.payload.len()).expect("payload length fits in u64"),
            self.clock,
            &self.rng_integrity,
            &self.pending_work_integrity,
        );
        let actual = self.digest_algorithm.hash_slices(&[&prefix, &self.payload]);
        if actual == self.payload_digest {
            Ok(())
        } else {
            Err(EnvelopeError::DigestMismatch {
                expected: self.payload_digest.clone(),
                actual,
            })
        }
    }

    /// Encodes this envelope into its canonical byte representation.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let prefix = encode_prefix(
            &self.identity,
            self.codec,
            self.digest_algorithm,
            u64::try_from(self.payload.len()).expect("payload length fits in u64"),
            self.clock,
            &self.rng_integrity,
            &self.pending_work_integrity,
        );
        let mut out = Vec::with_capacity(
            prefix.len() + self.payload_digest.as_bytes().len() + self.payload.len(),
        );
        out.extend_from_slice(&prefix);
        out.extend_from_slice(self.payload_digest.as_bytes());
        out.extend_from_slice(&self.payload);
        out
    }

    /// Checks this envelope's identity against the consumer's expected identity.
    ///
    /// # Errors
    ///
    /// Returns the first field mismatch in engine, ruleset, schema, profile
    /// order.
    pub fn check_identity(&self, expected: &ArtifactIdentity) -> Result<(), IdentityMismatch> {
        expected.check(&self.identity)
    }

    /// Returns the format version recorded in this envelope (always
    /// [`FORMAT_VERSION`] for accepted artifacts).
    #[must_use]
    pub const fn format_version(&self) -> u16 {
        FORMAT_VERSION
    }

    /// Returns the payload codec.
    #[must_use]
    pub const fn codec(&self) -> CodecId {
        self.codec
    }

    /// Returns the digest algorithm used for all digests in this envelope.
    #[must_use]
    pub const fn digest_algorithm(&self) -> DigestAlgorithm {
        self.digest_algorithm
    }

    /// Returns the engine/ruleset/schema/profile identity tuple.
    #[must_use]
    pub const fn identity(&self) -> &ArtifactIdentity {
        &self.identity
    }

    /// Returns the consumer clock value recorded with the checkpoint.
    #[must_use]
    pub const fn clock(&self) -> u64 {
        self.clock
    }

    /// Returns the RNG integrity digest.
    #[must_use]
    pub const fn rng_integrity(&self) -> &Digest {
        &self.rng_integrity
    }

    /// Returns the pending-work integrity digest.
    #[must_use]
    pub const fn pending_work_integrity(&self) -> &Digest {
        &self.pending_work_integrity
    }

    /// Returns the authenticated digest of header plus payload.
    #[must_use]
    pub const fn payload_digest(&self) -> &Digest {
        &self.payload_digest
    }

    /// Returns the opaque consumer payload bytes.
    #[must_use]
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }
}

fn encode_prefix(
    identity: &ArtifactIdentity,
    codec: CodecId,
    digest_algorithm: DigestAlgorithm,
    payload_len: u64,
    clock: u64,
    rng_integrity: &Digest,
    pending_work_integrity: &Digest,
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&FORMAT_MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.push(codec.tag());
    out.push(digest_algorithm.tag());
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&clock.to_le_bytes());
    encode_identity(&mut out, &identity.engine);
    encode_identity(&mut out, &identity.ruleset);
    encode_identity(&mut out, &identity.schema);
    encode_identity(&mut out, &identity.profile);
    out.extend_from_slice(rng_integrity.as_bytes());
    out.extend_from_slice(pending_work_integrity.as_bytes());
    out
}

fn encode_identity(out: &mut Vec<u8>, identity: &Identity) {
    let bytes = identity.as_str().as_bytes();
    let len = u16::try_from(bytes.len()).expect("identity length is bounded");
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(bytes);
}

fn decode_identity(
    reader: &mut Reader<'_>,
    field: IdentityField,
) -> Result<Identity, EnvelopeError> {
    let len = usize::from(reader.u16_le(field.as_str())?);
    if len == 0 {
        return Err(EnvelopeError::InvalidIdentity {
            field,
            source: IdentityError::Empty,
        });
    }
    if len > MAX_IDENTITY_LEN {
        return Err(EnvelopeError::MalformedSize {
            field: field.as_str(),
            value: len as u64,
            max: MAX_IDENTITY_LEN as u64,
        });
    }
    let bytes = reader.take(len, field.as_str())?;
    Identity::decode(bytes).map_err(|source| EnvelopeError::InvalidIdentity { field, source })
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    const fn pos(&self) -> usize {
        self.pos
    }

    const fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    fn take(&mut self, len: usize, field: &'static str) -> Result<&'a [u8], EnvelopeError> {
        if self.remaining() < len {
            return Err(EnvelopeError::Truncated {
                field,
                expected: len,
                available: self.remaining(),
            });
        }
        let start = self.pos;
        self.pos += len;
        Ok(&self.bytes[start..self.pos])
    }

    fn u8(&mut self, field: &'static str) -> Result<u8, EnvelopeError> {
        Ok(self.take(1, field)?[0])
    }

    fn u16_le(&mut self, field: &'static str) -> Result<u16, EnvelopeError> {
        let bytes = self.take(2, field)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn u64_le(&mut self, field: &'static str) -> Result<u64, EnvelopeError> {
        let bytes = self.take(8, field)?;
        let mut array = [0u8; 8];
        array.copy_from_slice(bytes);
        Ok(u64::from_le_bytes(array))
    }
}
