//! Synthetic observation-only policy evaluation study.
//!
//! This example consumer demonstrates one policy-evaluation contract on top
//! of the landed simlib primitives without adding a shared policy crate:
//!
//! - [`game`]: an independently authored two-player hidden-value bidding game
//!   whose public [`Observation`](game::Observation) type is disjoint from the
//!   private [`GameState`](game::GameState).
//! - [`policy`]: thin observation-only [`Policy`](policy::Policy) adapters, two
//!   distinct policies (uniform random and bounded search) and fail-closed
//!   integer [`DecisionBudget`](policy::DecisionBudget) accounting.
//! - [`eval`]: paired competitive evaluation that plays both seat perspectives
//!   of every matched seed under matched integer work budgets, reported through
//!   `sim-experiment` budget units.
//! - [`seeds`]: disjoint synthetic tuning, qualification and held-out fixture
//!   seeds sealed in a `sim-experiment` split catalog.
//! - [`manifests`]: separate per-metric manifest declarations.
//! - [`checkpoint`]: `sim-replay` checkpoint hooks over the game state.
//! - [`study`]: tuning on the tuning split only, separate qualification and
//!   holdout evaluations, calibration intervals, worker-count determinism and
//!   canonical deterministic JSON output.
//!
//! Search algorithms stay in this consumer crate.

#![forbid(unsafe_code)]

pub mod checkpoint;
pub mod eval;
pub mod game;
pub mod manifests;
pub mod policy;
pub mod seeds;
pub mod study;
