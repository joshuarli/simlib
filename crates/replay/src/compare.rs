//! Ordered checkpoint comparison and first-divergence attribution.
//!
//! Checkpoints are compared in order. The first checkpoint whose consumer
//! identity, clock, integrity digests or payload differs is reported together
//! with consumer-defined subsystem labels produced by a [`SubsystemProbe`]
//! callback. [`ReplayEquivalence`] records what kind of replay claim is being
//! evaluated so native deterministic replay is never conflated with
//! model/reference equivalence or external oracle parity.

use crate::digest::Digest;
use crate::envelope::{Envelope, IntegrityField};
use crate::identity::{Identity, IdentityField};

/// The kind of replay equivalence a comparison evaluates.
///
/// The type keeps three distinct claims apart:
///
/// - [`ReplayEquivalence::NativeDeterministic`] compares a deterministic engine
///   replaying its own checkpoints. Identity, clock, integrity digests and
///   payload bytes must all match; any difference is a replay defect.
/// - [`ReplayEquivalence::ModelReference`] compares a model/profile checkpoint
///   sequence against a reference sequence. Profile or schema identity
///   differences are expected across profiles, so identity is not treated as a
///   divergence; clock, comparable integrity digests and payload bytes are.
/// - [`ReplayEquivalence::ExternalOracleParity`] compares checkpoint sequences
///   against an external oracle. The comparison reports agreement or the first
///   divergence over the supplied artifacts only; it does not by itself
///   establish external parity from synthetic fixtures (that requires external
///   oracle evidence and provenance).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReplayEquivalence {
    /// Same engine, ruleset, schema and profile replaying its own checkpoints.
    NativeDeterministic,
    /// Model profile compared against a reference profile.
    ModelReference,
    /// Checkpoints compared against an external oracle run.
    ExternalOracleParity,
}

impl ReplayEquivalence {
    /// Stable identifier for reports and receipts.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::NativeDeterministic => "native-deterministic",
            Self::ModelReference => "model-reference",
            Self::ExternalOracleParity => "external-oracle-parity",
        }
    }
}

/// Consumer callback that labels differing fields or subsystems.
///
/// It is called only for a checkpoint already known to diverge and receives
/// both envelopes, including their opaque payloads. Implementations should
/// return labels in a stable deterministic order and should not mutate state.
pub trait SubsystemProbe {
    /// Returns consumer-defined labels for the differences between two
    /// diverging checkpoints.
    fn probe(&self, left: &Envelope, right: &Envelope) -> Vec<&'static str>;
}

impl<F> SubsystemProbe for F
where
    F: Fn(&Envelope, &Envelope) -> Vec<&'static str>,
{
    fn probe(&self, left: &Envelope, right: &Envelope) -> Vec<&'static str> {
        self(left, right)
    }
}

/// One concrete difference found at the first diverging checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DivergenceDetail {
    /// One sequence ended before the other.
    MissingCheckpoint {
        /// Length of the left checkpoint sequence.
        left_len: usize,
        /// Length of the right checkpoint sequence.
        right_len: usize,
    },
    /// Identity fields differ (reported for native deterministic replay).
    Identity {
        /// Which identity field differed.
        field: IdentityField,
        /// Identity on the left checkpoint.
        left: Identity,
        /// Identity on the right checkpoint.
        right: Identity,
    },
    /// Envelope clocks differ.
    Clock {
        /// Clock on the left checkpoint.
        left: u64,
        /// Clock on the right checkpoint.
        right: u64,
    },
    /// RNG or pending-work integrity digest differs when both envelopes use
    /// the same digest algorithm.
    Integrity {
        /// Which integrity digest differed.
        field: IntegrityField,
        /// Digest on the left checkpoint.
        left: Digest,
        /// Digest on the right checkpoint.
        right: Digest,
    },
    /// Opaque payload bytes differ.
    Payload {
        /// Payload digest recorded on the left checkpoint.
        left: Digest,
        /// Payload digest recorded on the right checkpoint.
        right: Digest,
    },
}

/// The first divergence between two ordered checkpoint sequences.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FirstDivergence {
    /// Zero-based index of the first diverging checkpoint position.
    pub checkpoint: usize,
    /// Every detected difference at that checkpoint, in stable order:
    /// identity (native replay only), clock, RNG integrity, pending-work
    /// integrity, payload.
    pub details: Vec<DivergenceDetail>,
    /// Consumer-defined subsystem labels from the probe, in probe order.
    /// Empty when no checkpoint exists on one side or the probe reported none.
    pub labels: Vec<&'static str>,
}

/// Result of comparing two ordered checkpoint sequences.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointComparison {
    /// The equivalence claim being evaluated.
    pub equivalence: ReplayEquivalence,
    /// Number of leading checkpoints that matched.
    pub matched: usize,
    /// Total checkpoints in the left sequence.
    pub left_len: usize,
    /// Total checkpoints in the right sequence.
    pub right_len: usize,
    /// First divergence, or `None` when the sequences matched.
    pub divergence: Option<FirstDivergence>,
}

impl CheckpointComparison {
    /// Whether the compared sequences matched under the selected equivalence.
    ///
    /// For [`ReplayEquivalence::ExternalOracleParity`] this means the supplied
    /// artifacts agreed; it is not an external parity certificate.
    #[must_use]
    pub const fn is_equivalent(&self) -> bool {
        self.divergence.is_none()
    }
}

/// Compares two ordered checkpoint sequences and reports the first divergence.
///
/// Identical leading checkpoints are counted in
/// [`CheckpointComparison::matched`]. At the first differing checkpoint all
/// detected differences are recorded and the probe supplies subsystem labels.
/// If one sequence is a strict prefix of the other, the divergence is reported
/// at the first missing checkpoint with [`DivergenceDetail::MissingCheckpoint`].
#[must_use]
pub fn compare_checkpoints<P: SubsystemProbe + ?Sized>(
    left: &[Envelope],
    right: &[Envelope],
    equivalence: ReplayEquivalence,
    probe: &P,
) -> CheckpointComparison {
    let min_len = left.len().min(right.len());
    for index in 0..min_len {
        let left_checkpoint = &left[index];
        let right_checkpoint = &right[index];
        let mut details = Vec::new();
        if equivalence == ReplayEquivalence::NativeDeterministic
            && let Some((field, left_identity, right_identity)) = left_checkpoint
                .identity()
                .first_mismatch(right_checkpoint.identity())
        {
            details.push(DivergenceDetail::Identity {
                field,
                left: left_identity,
                right: right_identity,
            });
        }
        if left_checkpoint.clock() != right_checkpoint.clock() {
            details.push(DivergenceDetail::Clock {
                left: left_checkpoint.clock(),
                right: right_checkpoint.clock(),
            });
        }
        if left_checkpoint.digest_algorithm() == right_checkpoint.digest_algorithm() {
            if left_checkpoint.rng_integrity() != right_checkpoint.rng_integrity() {
                details.push(DivergenceDetail::Integrity {
                    field: IntegrityField::Rng,
                    left: left_checkpoint.rng_integrity().clone(),
                    right: right_checkpoint.rng_integrity().clone(),
                });
            }
            if left_checkpoint.pending_work_integrity() != right_checkpoint.pending_work_integrity()
            {
                details.push(DivergenceDetail::Integrity {
                    field: IntegrityField::PendingWork,
                    left: left_checkpoint.pending_work_integrity().clone(),
                    right: right_checkpoint.pending_work_integrity().clone(),
                });
            }
        }
        if left_checkpoint.payload() != right_checkpoint.payload() {
            details.push(DivergenceDetail::Payload {
                left: left_checkpoint.payload_digest().clone(),
                right: right_checkpoint.payload_digest().clone(),
            });
        }
        if !details.is_empty() {
            let labels = probe.probe(left_checkpoint, right_checkpoint);
            return CheckpointComparison {
                equivalence,
                matched: index,
                left_len: left.len(),
                right_len: right.len(),
                divergence: Some(FirstDivergence {
                    checkpoint: index,
                    details,
                    labels,
                }),
            };
        }
    }

    if left.len() != right.len() {
        return CheckpointComparison {
            equivalence,
            matched: min_len,
            left_len: left.len(),
            right_len: right.len(),
            divergence: Some(FirstDivergence {
                checkpoint: min_len,
                details: vec![DivergenceDetail::MissingCheckpoint {
                    left_len: left.len(),
                    right_len: right.len(),
                }],
                labels: Vec::new(),
            }),
        };
    }

    CheckpointComparison {
        equivalence,
        matched: left.len(),
        left_len: left.len(),
        right_len: right.len(),
        divergence: None,
    }
}
