//! Synthetic adoption proof for `sim-core`'s SIM-09 identifiers and numerics.
//!
//! Two independently authored consumers keep their old exact representation
//! valid and produce identical results after adopting the shared primitives:
//!
//! - [`levy`]: a treasury levy computed from a per-mille rate. The legacy
//!   integer expression `revenue * levy_per_mille / 1000` remains valid; the
//!   adopted path uses [`sim_core::fixed::mul_div_round_i64`] with truncation
//!   and fails closed on overflow instead of wrapping.
//! - [`guild`]: a guild roster using a legacy bare slot-index table and a
//!   manually scaled Q16 tax share. The adopted path uses a
//!   [`sim_core::ids::Arena`] of typed generational identifiers and
//!   [`sim_core::fixed::FixedI64`] with 16 fractional bits. Stale handles are
//!   rejected explicitly and the Q16 results match the legacy integers exactly.
//!
//! Everything here is synthetic, deterministic and offline; no donor source,
//! data or identifiers appear.

pub mod guild;
pub mod levy;
