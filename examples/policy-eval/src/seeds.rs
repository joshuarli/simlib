//! Fixed synthetic fixture seeds and split catalog.
//!
//! All seeds here are independently authored synthetic integers for this
//! example. Each role owns its own disjoint block of seed values, and the
//! [`SplitCatalog`] construction re-validates that tuning, qualification and
//! holdout seeds are disjoint (no seed value may appear in two roles).
//! Holdout seeds are sealed fixture seeds: the study never tunes on them, and
//! the frozen search parameters are applied unchanged.

use sim_experiment::manifest::SeedPair;
use sim_experiment::split::{SplitCatalog, SplitError};

/// Split name shared by every manifest of this study.
pub const SPLIT_NAME: &str = "policy-study-splits";
/// Split version shared by every manifest of this study.
pub const SPLIT_VERSION: u32 = 1;

/// Tuning-split fixture seeds used only to select search parameters.
pub const TUNING_SEEDS: [u64; 16] = [
    110003, 110040, 110077, 110114, 110151, 110188, 110225, 110262, 110299, 110336, 110373, 110410,
    110447, 110484, 110521, 110558,
];

/// Qualification-split fixture seeds used to qualify the frozen policy.
pub const QUALIFICATION_SEEDS: [u64; 24] = [
    220009, 220046, 220083, 220120, 220157, 220194, 220231, 220268, 220305, 220342, 220379, 220416,
    220453, 220490, 220527, 220564, 220601, 220638, 220675, 220712, 220749, 220786, 220823, 220860,
];

/// Held-out fixture seeds used only for final confirmation.
pub const HOLDOUT_SEEDS: [u64; 24] = [
    330017, 330054, 330091, 330128, 330165, 330202, 330239, 330276, 330313, 330350, 330387, 330424,
    330461, 330498, 330535, 330572, 330609, 330646, 330683, 330720, 330757, 330794, 330831, 330868,
];

/// Wraps seed values as matched seed pairs (both arms share the seed).
#[must_use]
pub fn matched_pairs(seeds: &[u64]) -> Vec<SeedPair> {
    seeds.iter().copied().map(SeedPair::matched).collect()
}

/// Builds the sealed split catalog for the study fixtures.
///
/// # Errors
///
/// Returns [`SplitError`] if any role is empty, repeated or overlaps another
/// role; with the fixed disjoint tables above construction succeeds.
pub fn split_catalog() -> Result<SplitCatalog, SplitError> {
    SplitCatalog::new(
        SPLIT_NAME,
        SPLIT_VERSION,
        matched_pairs(&TUNING_SEEDS),
        matched_pairs(&QUALIFICATION_SEEDS),
        matched_pairs(&HOLDOUT_SEEDS),
    )
}
