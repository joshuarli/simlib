//! Deterministic pseudorandom number generation.
//!
//! `sim-core` exposes two independently authored, versioned primitives from
//! public specifications:
//!
//! - [`Rng`]: SplitMix64 (Steele, Lea, and Flood, 2014), 64-bit output,
//!   version 1, with unbiased bounded sampling.
//! - [`Pcg32`]: PCG-XSH-RR 64/32 (O'Neill, pcg-random.org), 32-bit output,
//!   version 1, with explicit `(state, inc)` construction.
//!
//! Both generators keep their entire state in the value: there is no global
//! state, no ambient entropy and no wall clock. [`Rng::raw_state`] and
//! [`Rng::restore`] (likewise [`Pcg32::raw_state`] and [`Pcg32::restore`])
//! snapshot and restore the state and draw counter exactly.
//!
//! Seed derivation, domain tags and stream ID allocation are consumer-owned.
//! [`StreamScheme`] and the [`LemireStreamRng`] and [`ModuloStreamRng`]
//! adapters reproduce frozen legacy SplitMix64 stream conventions when a
//! consumer supplies its own format version tag and raw stream identifiers.
//!
//! Draw accounting: every raw output (`next_u64`/`next_u32`) increments
//! [`Rng::draws`]/[`Pcg32::draws`] by one, including draws consumed by a
//! rejected bounded-sampling attempt.

mod adapters;
mod pcg32;
mod sampling;
mod splitmix;

pub use adapters::{LemireStreamRng, ModuloStreamRng, StreamScheme};
pub use pcg32::Pcg32;
pub use sampling::BoundError;
pub use splitmix::{Rng, mix64};
