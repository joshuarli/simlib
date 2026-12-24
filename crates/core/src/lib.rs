//! Deterministic simulation primitives.
//!
//! `sim-core` owns the low-level mechanisms every consumer shares: seeded
//! randomness ([`rng`]) and stable event ordering ([`queue`]). It is
//! `no_std` + `alloc` compatible and forbids `unsafe`.
//!
//! Domain state, seed namespaces, clocks and canonical encodings stay with
//! consumers. See `docs/contracts.md` for the public contract sketch and
//! slice ownership.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod queue;
pub mod rng;
