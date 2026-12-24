//! Consumer adapters for frozen legacy SplitMix64 stream conventions.
//!
//! Consumers own seed derivation, domain tags and stream IDs. [`StreamScheme`]
//! parameterizes the shared legacy SplitMix64 derivation with the consumer's
//! own format version tag and raw stream identifiers; no domain tags or
//! namespaces are defined here. The two adapters wrap [`Rng`] with the
//! distinct frozen bounded-sampling conventions and helper methods so legacy
//! sequences replay exactly.

use super::sampling::{lemire_bound_u64, modulo_bound_u64};
use super::splitmix::{GAMMA, Rng, mix64};

/// Salt folded into every legacy forked child state.
const FORK_SALT: u64 = 0x00FF_00FF_00FF_00FF;

/// Consumer-supplied version tag for legacy SplitMix64 stream derivation.
///
/// The three legacy derivation formulas are:
///
/// - `seed_state(seed) = mix64(version ^ seed * GAMMA)`
/// - `stream_state(seed, stream) = mix64(mix64(seed ^ version) ^ (stream + GAMMA))`
/// - `fork_state(state, tag) = mix64(state ^ (tag + GAMMA) ^ FORK_SALT)`
///
/// The version tag, all stream identifiers and every namespace allocation are
/// consumer-owned; this type only holds a caller-supplied 64-bit tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamScheme {
    version: u64,
}

impl StreamScheme {
    /// Creates a scheme with the consumer's format version tag.
    #[must_use]
    pub const fn new(version: u64) -> Self {
        Self { version }
    }

    /// Returns the consumer-supplied version tag.
    #[must_use]
    pub const fn version(&self) -> u64 {
        self.version
    }

    /// Raw state for a world-seed generator.
    #[must_use]
    pub const fn seed_state(&self, seed: u64) -> u64 {
        mix64(self.version ^ seed.wrapping_mul(GAMMA))
    }

    /// Raw state for a `(seed, stream_id)` generator.
    #[must_use]
    pub const fn stream_state(&self, seed: u64, stream: u64) -> u64 {
        mix64(mix64(seed ^ self.version) ^ stream.wrapping_add(GAMMA))
    }

    /// Raw state for a child forked from `state` and keyed by `tag`.
    ///
    /// The child starts with zero draws and does not mutate its parent.
    #[must_use]
    pub const fn fork_state(state: u64, tag: u64) -> u64 {
        mix64(state ^ tag.wrapping_add(GAMMA) ^ FORK_SALT)
    }
}

/// Legacy-style SplitMix64 stream adapter with multiply-high bounded sampling.
///
/// Reproduces the frozen legacy sequence for seed/stream/fork derivation and
/// the multiply-high (`Lemire`) bounded sampling, wide range, `f64`, chance
/// and shuffle helpers. This is an adapter for existing consumer sequences;
/// new work should use the versioned primitives directly and choose its own
/// domain tags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LemireStreamRng {
    scheme: StreamScheme,
    rng: Rng,
}

impl LemireStreamRng {
    /// Constructs an adapter from a raw state with zero draws.
    #[must_use]
    pub const fn from_raw_state(scheme: StreamScheme, state: u64) -> Self {
        Self {
            scheme,
            rng: Rng::from_raw_state(state),
        }
    }

    /// Restores an adapter from a saved raw state and draw count.
    #[must_use]
    pub const fn restore(scheme: StreamScheme, state: u64, draws: u64) -> Self {
        Self {
            scheme,
            rng: Rng::restore(state, draws),
        }
    }

    /// Derives a world-seed generator with the consumer's version tag.
    #[must_use]
    pub const fn from_seed(scheme: StreamScheme, seed: u64) -> Self {
        Self {
            scheme,
            rng: Rng::from_raw_state(scheme.seed_state(seed)),
        }
    }

    /// Derives a `(seed, stream_id)` generator with the consumer's version
    /// tag.
    #[must_use]
    pub const fn for_stream(scheme: StreamScheme, seed: u64, stream: u64) -> Self {
        Self {
            scheme,
            rng: Rng::from_raw_state(scheme.stream_state(seed, stream)),
        }
    }

    /// Derives a child generator keyed by `tag` without mutating the parent.
    #[must_use]
    pub const fn fork(&self, tag: u64) -> Self {
        Self {
            scheme: self.scheme,
            rng: Rng::from_raw_state(StreamScheme::fork_state(self.rng.raw_state(), tag)),
        }
    }

    /// Returns the consumer version scheme.
    #[must_use]
    pub const fn scheme(&self) -> StreamScheme {
        self.scheme
    }

    /// Returns the raw SplitMix64 state, for snapshot and restore.
    #[must_use]
    pub const fn raw_state(&self) -> u64 {
        self.rng.raw_state()
    }

    /// Number of 64-bit draws taken, including rejected bounded attempts.
    #[must_use]
    pub const fn draws(&self) -> u64 {
        self.rng.draws()
    }

    /// Draws the next 64-bit output.
    pub fn next_u64(&mut self) -> u64 {
        self.rng.next_u64()
    }

    /// Draws the next 32-bit output as the high half of a 64-bit draw.
    pub fn next_u32(&mut self) -> u32 {
        (self.rng.next_u64() >> 32) as u32
    }

    /// Legacy-style uniform integer in `[0, n)` using multiply-high rejection.
    ///
    /// Panics when `n == 0`. Unlike [`super::Rng::bounded_u64`], `below(1)`
    /// consumes one draw, preserving the frozen legacy draw sequence.
    pub fn below(&mut self, n: u64) -> u64 {
        assert!(n > 0, "below bound must be positive");
        lemire_bound_u64(n, || self.rng.next_u64())
    }

    /// Legacy-style uniform integer in the inclusive range `[lo, hi]`.
    ///
    /// Panics when `lo > hi` or when the inclusive span exceeds `u64::MAX`.
    pub fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        assert!(lo <= hi, "range_i64 bounds must be ordered");
        let span = (i128::from(hi) - i128::from(lo)) as u128 + 1;
        assert!(span <= u128::from(u64::MAX), "range too large");
        let offset = self.below(span as u64) as i64;
        lo.wrapping_add(offset)
    }

    /// Legacy-style uniform `f64` in `[0, 1)` built from 53 random bits.
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        (self.rng.next_u64() >> 11) as f64 * SCALE
    }

    /// Legacy-style Bernoulli test with probability `num / den`.
    ///
    /// Panics when `den == 0` or `num > den`. Always consumes one bounded
    /// draw, including when `num` is 0 or `den`.
    pub fn chance(&mut self, num: u64, den: u64) -> bool {
        assert!(den > 0, "chance requires a positive denominator");
        assert!(num <= den, "chance numerator must not exceed denominator");
        self.below(den) < num
    }

    /// Legacy-style Bernoulli test with clamping probability in `[0, 1]`.
    ///
    /// Probabilities `<= 0.0` return `false` and probabilities `>= 1.0` return
    /// `true` without drawing; other values (including NaN) consume one
    /// `next_f64` draw.
    pub fn chance_f64(&mut self, probability: f64) -> bool {
        if probability <= 0.0 {
            return false;
        }
        if probability >= 1.0 {
            return true;
        }
        self.next_f64() < probability
    }

    /// Legacy-style in-place Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for index in (1..items.len()).rev() {
            let other = self.below(index as u64 + 1) as usize;
            items.swap(index, other);
        }
    }
}

/// Legacy-style SplitMix64 stream adapter with modulo-rejection sampling.
///
/// Reproduces the frozen legacy sequence for seed/stream/fork derivation and
/// the modulo-rejection bounded sampling, inclusive `u64` range, chance and
/// unit-`f64` helpers. This is an adapter for existing consumer sequences; new
/// work should use the versioned primitives directly and choose its own domain
/// tags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuloStreamRng {
    scheme: StreamScheme,
    rng: Rng,
}

impl ModuloStreamRng {
    /// Constructs an adapter from a raw state with zero draws.
    #[must_use]
    pub const fn from_raw_state(scheme: StreamScheme, state: u64) -> Self {
        Self {
            scheme,
            rng: Rng::from_raw_state(state),
        }
    }

    /// Restores an adapter from a saved raw state and draw count.
    #[must_use]
    pub const fn restore(scheme: StreamScheme, state: u64, draws: u64) -> Self {
        Self {
            scheme,
            rng: Rng::restore(state, draws),
        }
    }

    /// Derives a world-seed generator with the consumer's version tag.
    #[must_use]
    pub const fn from_seed(scheme: StreamScheme, seed: u64) -> Self {
        Self {
            scheme,
            rng: Rng::from_raw_state(scheme.seed_state(seed)),
        }
    }

    /// Derives a `(seed, stream_id)` generator with the consumer's version
    /// tag.
    #[must_use]
    pub const fn for_stream(scheme: StreamScheme, seed: u64, stream: u64) -> Self {
        Self {
            scheme,
            rng: Rng::from_raw_state(scheme.stream_state(seed, stream)),
        }
    }

    /// Derives a child generator keyed by `tag` without mutating the parent.
    #[must_use]
    pub const fn fork(&self, tag: u64) -> Self {
        Self {
            scheme: self.scheme,
            rng: Rng::from_raw_state(StreamScheme::fork_state(self.rng.raw_state(), tag)),
        }
    }

    /// Returns the consumer version scheme.
    #[must_use]
    pub const fn scheme(&self) -> StreamScheme {
        self.scheme
    }

    /// Returns the raw SplitMix64 state, for snapshot and restore.
    #[must_use]
    pub const fn raw_state(&self) -> u64 {
        self.rng.raw_state()
    }

    /// Number of 64-bit draws taken, including rejected bounded attempts.
    #[must_use]
    pub const fn draws(&self) -> u64 {
        self.rng.draws()
    }

    /// Draws the next 64-bit output.
    pub fn next_u64(&mut self) -> u64 {
        self.rng.next_u64()
    }

    /// Draws the next 32-bit output as the high half of a 64-bit draw.
    pub fn next_u32(&mut self) -> u32 {
        (self.rng.next_u64() >> 32) as u32
    }

    /// Legacy-style uniform integer in `[0, bound)` using modulo rejection.
    ///
    /// Panics when `bound == 0`. A bound of 1 consumes one draw and returns 0,
    /// preserving the frozen legacy draw sequence.
    pub fn gen_below(&mut self, bound: u64) -> u64 {
        assert!(bound > 0, "gen_below bound must be positive");
        modulo_bound_u64(bound, || self.rng.next_u64())
    }

    /// Legacy-style uniform integer in the inclusive range `[low, high]`.
    ///
    /// Panics when `low > high` or when the inclusive span `high - low + 1`
    /// overflows `u64` (for example `between(0, u64::MAX)`).
    pub fn between(&mut self, low: u64, high: u64) -> u64 {
        assert!(low <= high, "between bounds must be ordered");
        let span = high
            .checked_sub(low)
            .and_then(|difference| difference.checked_add(1))
            .expect("between span overflows u64");
        low + self.gen_below(span)
    }

    /// Legacy-style Bernoulli test with probability `numerator / denominator`.
    ///
    /// Panics when `denominator == 0` or `numerator > denominator`. The
    /// certain cases 0 and 1 return without drawing, matching the frozen
    /// convention.
    pub fn chance(&mut self, numerator: u32, denominator: u32) -> bool {
        assert!(denominator > 0, "chance denominator must be positive");
        assert!(
            numerator <= denominator,
            "chance numerator must not exceed denominator"
        );
        if numerator == 0 {
            return false;
        }
        if numerator == denominator {
            return true;
        }
        self.gen_below(u64::from(denominator)) < u64::from(numerator)
    }

    /// Legacy-style uniform `f64` in `[0, 1)` built from 53 random bits.
    pub fn next_unit(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        (self.rng.next_u64() >> 11) as f64 * SCALE
    }
}
