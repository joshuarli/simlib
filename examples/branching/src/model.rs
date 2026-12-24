//! Synthetic branching state, canonical byte encoding and RNG coupling.
//!
//! The consumer owns this state layout, its canonical bytes and its seed
//! namespace. `sim-core` supplies the versioned SplitMix64 RNG primitive and
//! the stream/fork derivation helper. `sim-replay` wraps the same canonical
//! payload bytes in a checkpoint envelope for the serialized baseline. No
//! timing, RSS or machine metadata ever enters the state or its canonical
//! bytes; those exist only in receipts printed by [`crate::bench`].

use std::error::Error;
use std::fmt;

use sim_core::rng::{Rng, StreamScheme};
use sim_replay::{ArtifactIdentity, DigestAlgorithm, Identity, ReplayConfig, ReplayConsumer};

/// Eight-byte canonical payload magic.
pub const PAYLOAD_MAGIC: [u8; 8] = *b"SIMBRNCH";

/// Canonical payload layout version.
pub const PAYLOAD_VERSION: u32 = 1;

/// Consumer-owned RNG stream scheme version tag (`"BRN1"`).
pub const SCHEME_VERSION: u64 = 0x4252_4E31;

/// Consumer-owned stream identifier for deterministic initial cell values.
pub const STREAM_INIT: u64 = 0x4252_0001;

/// Consumer-owned stream identifier for the root world RNG.
pub const STREAM_WORLD: u64 = 0x4252_0002;

/// Engine identity recorded in serialized checkpoint envelopes.
pub const ENGINE_ID: &str = "branching-study";

/// Ruleset identity recorded in serialized checkpoint envelopes.
pub const RULESET_ID: &str = "synthetic-branch-rules-v1";

/// Payload schema identity recorded in serialized checkpoint envelopes.
pub const SCHEMA_ID: &str = "branching/state/v1";

/// Fidelity profile identity recorded in serialized checkpoint envelopes.
pub const PROFILE_ID: &str = "synthetic-reference";

const PREFIX_BYTES: usize = 8 + 4 + 8;
const META_BYTES: usize = 5 * 8;

/// Fixed canonical header width in bytes: magic, version, cell count, clock,
/// generation, actions, RNG state and RNG draw count.
pub const HEADER_BYTES: usize = PREFIX_BYTES + META_BYTES;

/// Deterministic logical state carried by every branching backend.
///
/// The header is domain metadata plus the running [`Rng`]; cells are the
/// fixed-size mutable payload. Canonical bytes are little-endian and include
/// both, so two implementations agree byte-for-byte when their logical state
/// agrees.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    /// Deterministic simulation clock in integer ticks (one tick per action).
    pub clock: u64,
    /// Branch depth/generation counter.
    pub generation: u64,
    /// Deterministic integer action budget consumed so far (one per mutation).
    pub actions: u64,
    /// Running RNG stream (raw state and draw count).
    pub rng: Rng,
}

/// Synthetic world state: header plus fixed-size mutable `u32` cells.
#[derive(Clone, PartialEq, Eq)]
pub struct World {
    /// Deterministic header and running RNG.
    pub header: Header,
    /// Fixed-size cell array; layout remains owned by this consumer.
    pub cells: Vec<u32>,
}

impl fmt::Debug for World {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("World")
            .field("header", &self.header)
            .field("cell_count", &self.cells.len())
            .field("first_cells", &self.cells.get(..4).unwrap_or(&self.cells))
            .finish()
    }
}

/// Fail-closed errors from canonical state validation and decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelError {
    /// The canonical payload did not start with [`PAYLOAD_MAGIC`].
    BadMagic,
    /// The payload version is not supported by this build.
    UnsupportedVersion(u32),
    /// A state must contain at least one cell.
    ZeroCellCount,
    /// The declared cell count cannot be represented or addressed.
    InvalidCellCount(u64),
    /// The byte stream ended before the declared state was complete.
    Truncated {
        /// Number of bytes required by the declared layout.
        expected: usize,
        /// Number of bytes available.
        available: usize,
    },
    /// Extra bytes followed the declared state.
    TrailingBytes {
        /// Number of unclaimed trailing bytes.
        count: usize,
    },
}

impl fmt::Display for ModelError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => formatter.write_str("canonical payload has bad magic"),
            Self::UnsupportedVersion(version) => {
                write!(formatter, "unsupported canonical payload version {version}")
            }
            Self::ZeroCellCount => formatter.write_str("state must contain at least one cell"),
            Self::InvalidCellCount(count) => {
                write!(formatter, "invalid cell count {count}")
            }
            Self::Truncated {
                expected,
                available,
            } => write!(
                formatter,
                "canonical payload truncated: expected {expected} bytes, found {available}"
            ),
            Self::TrailingBytes { count } => {
                write!(formatter, "canonical payload has {count} trailing bytes")
            }
        }
    }
}

impl Error for ModelError {}

impl World {
    /// Builds the deterministic initial state for `seed` and `cell_count`.
    ///
    /// Initial cells are drawn from the consumer-owned initialization stream;
    /// the world RNG starts on its own consumer-owned stream with zero draws.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::ZeroCellCount`] when `cell_count` is zero.
    pub fn from_seed(seed: u64, cell_count: usize) -> Result<Self, ModelError> {
        if cell_count == 0 {
            return Err(ModelError::ZeroCellCount);
        }
        let scheme = StreamScheme::new(SCHEME_VERSION);
        let mut init = Rng::from_raw_state(scheme.stream_state(seed, STREAM_INIT));
        let mut cells = Vec::with_capacity(cell_count);
        for _ in 0..cell_count {
            let value = init.next_u64();
            cells.push((value ^ (value >> 32)) as u32);
        }
        let world_rng = Rng::from_raw_state(scheme.stream_state(seed, STREAM_WORLD));
        Ok(Self {
            header: Header {
                clock: 0,
                generation: 0,
                actions: 0,
                rng: world_rng,
            },
            cells,
        })
    }

    /// Returns the number of mutable cells.
    #[must_use]
    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Encodes this state into canonical little-endian bytes.
    #[must_use]
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_BYTES + self.cells.len() * 4);
        write_header(&mut out, &self.header, self.cells.len());
        write_cells(&mut out, self.cells.iter().copied());
        out
    }

    /// Decodes canonical bytes produced by [`Self::canonical_bytes`].
    ///
    /// # Errors
    ///
    /// Returns a [`ModelError`] for bad magic, unsupported version, invalid
    /// cell count, truncation or trailing bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, ModelError> {
        if bytes.len() < PREFIX_BYTES {
            return Err(ModelError::Truncated {
                expected: PREFIX_BYTES,
                available: bytes.len(),
            });
        }
        if bytes[..PAYLOAD_MAGIC.len()] != PAYLOAD_MAGIC {
            return Err(ModelError::BadMagic);
        }
        let version = read_u32_le(bytes, PAYLOAD_MAGIC.len());
        if version != PAYLOAD_VERSION {
            return Err(ModelError::UnsupportedVersion(version));
        }
        let cell_count_u64 = read_u64_le(bytes, PAYLOAD_MAGIC.len() + 4);
        let cell_count = usize::try_from(cell_count_u64)
            .map_err(|_| ModelError::InvalidCellCount(cell_count_u64))?;
        if cell_count == 0 {
            return Err(ModelError::ZeroCellCount);
        }
        let cells_bytes = cell_count
            .checked_mul(4)
            .ok_or(ModelError::InvalidCellCount(cell_count_u64))?;
        let expected = HEADER_BYTES
            .checked_add(cells_bytes)
            .ok_or(ModelError::InvalidCellCount(cell_count_u64))?;
        if bytes.len() < expected {
            return Err(ModelError::Truncated {
                expected,
                available: bytes.len(),
            });
        }
        if bytes.len() > expected {
            return Err(ModelError::TrailingBytes {
                count: bytes.len() - expected,
            });
        }
        let clock = read_u64_le(bytes, PREFIX_BYTES);
        let generation = read_u64_le(bytes, PREFIX_BYTES + 8);
        let actions = read_u64_le(bytes, PREFIX_BYTES + 16);
        let rng_state = read_u64_le(bytes, PREFIX_BYTES + 24);
        let rng_draws = read_u64_le(bytes, PREFIX_BYTES + 32);
        let mut cells = Vec::with_capacity(cell_count);
        for chunk in bytes[HEADER_BYTES..].as_chunks::<4>().0 {
            cells.push(u32::from_le_bytes(*chunk));
        }
        Ok(Self {
            header: Header {
                clock,
                generation,
                actions,
                rng: Rng::restore(rng_state, rng_draws),
            },
            cells,
        })
    }
}

/// Builds the header of a branch forked from `parent` and keyed by `tag`.
///
/// Clock and action counters are inherited; the generation increments and the
/// RNG stream is derived with `sim-core`'s frozen fork convention, starting at
/// zero draws. The parent RNG is never mutated.
#[must_use]
pub fn forked_header(parent: &Header, tag: u64) -> Header {
    Header {
        clock: parent.clock,
        generation: parent.generation.wrapping_add(1),
        actions: parent.actions,
        rng: Rng::from_raw_state(StreamScheme::fork_state(parent.rng.raw_state(), tag)),
    }
}

/// Formats a receipt digest label over canonical state bytes.
///
/// This is diagnostic metadata only; it is never stored in authoritative
/// state or canonical bytes.
#[must_use]
pub fn canonical_digest(bytes: &[u8]) -> String {
    format!("fnv1a64:{}", DigestAlgorithm::Fnv1a64.hash(bytes).to_hex())
}

/// Consumer-owned replay identity and digest configuration.
#[must_use]
pub fn replay_config() -> ReplayConfig {
    let identity = ArtifactIdentity::new(
        Identity::new(ENGINE_ID).expect("static engine identity is valid"),
        Identity::new(RULESET_ID).expect("static ruleset identity is valid"),
        Identity::new(SCHEMA_ID).expect("static schema identity is valid"),
        Identity::new(PROFILE_ID).expect("static profile identity is valid"),
    );
    ReplayConfig::new(identity, DigestAlgorithm::Fnv1a64)
}

/// `sim-replay` consumer hooks for the synthetic world payload.
///
/// The payload is the canonical state; the clock is the header clock; RNG
/// integrity covers raw state and draw count. This synthetic state has no
/// pending event schedule, so pending-work bytes are empty.
#[derive(Debug, Clone, Copy, Default)]
pub struct WorldConsumer;

impl ReplayConsumer for WorldConsumer {
    type State = World;
    type Error = ModelError;

    fn encode_state(&self, state: &Self::State) -> Result<Vec<u8>, Self::Error> {
        Ok(state.canonical_bytes())
    }

    fn decode_state(&self, payload: &[u8]) -> Result<Self::State, Self::Error> {
        World::decode(payload)
    }

    fn clock(&self, state: &Self::State) -> u64 {
        state.header.clock
    }

    fn rng_state_bytes(&self, state: &Self::State) -> Vec<u8> {
        let mut out = Vec::with_capacity(16);
        out.extend_from_slice(&state.header.rng.raw_state().to_le_bytes());
        out.extend_from_slice(&state.header.rng.draws().to_le_bytes());
        out
    }

    fn pending_work_bytes(&self, _state: &Self::State) -> Vec<u8> {
        Vec::new()
    }

    fn validate_state(&self, state: &Self::State) -> Result<(), Self::Error> {
        if state.cells.is_empty() {
            Err(ModelError::ZeroCellCount)
        } else {
            Ok(())
        }
    }
}

pub(crate) fn write_header(out: &mut Vec<u8>, header: &Header, cell_count: usize) {
    out.extend_from_slice(&PAYLOAD_MAGIC);
    out.extend_from_slice(&PAYLOAD_VERSION.to_le_bytes());
    out.extend_from_slice(&(cell_count as u64).to_le_bytes());
    out.extend_from_slice(&header.clock.to_le_bytes());
    out.extend_from_slice(&header.generation.to_le_bytes());
    out.extend_from_slice(&header.actions.to_le_bytes());
    out.extend_from_slice(&header.rng.raw_state().to_le_bytes());
    out.extend_from_slice(&header.rng.draws().to_le_bytes());
}

pub(crate) fn write_cells(out: &mut Vec<u8>, cells: impl Iterator<Item = u32>) {
    for cell in cells {
        out.extend_from_slice(&cell.to_le_bytes());
    }
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    let mut buffer = [0u8; 4];
    buffer.copy_from_slice(&bytes[offset..offset + 4]);
    u32::from_le_bytes(buffer)
}

fn read_u64_le(bytes: &[u8], offset: usize) -> u64 {
    let mut buffer = [0u8; 8];
    buffer.copy_from_slice(&bytes[offset..offset + 8]);
    u64::from_le_bytes(buffer)
}
