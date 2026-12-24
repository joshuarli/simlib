//! Shared, independently authored synthetic study fixtures.
//!
//! No donor data: every value here is invented for these tests. The study
//! compares a reference arm against a faithful cheap candidate and a
//! misleading cheap candidate over frozen, distinct seed pairs.

#![allow(dead_code)]

use sim_experiment::manifest::{
    EngineIdentity, MetricDirection, ResourceUsage, RulesetIdentity, SeedPair,
};
use sim_experiment::split::SplitCatalog;
use sim_experiment::stats::Interval;
use sim_fidelity::{
    ArmObservation, CertificateKey, Decision, Horizon, InterventionClass, MetricClass,
    MetricIdentity, PairedRecord, Profile, ScenarioPopulation, SplitIdentity, Thresholds,
    UtilityWeights,
};

/// Tuning seed pairs (distinct seed values across all roles).
pub const TUNING_SEEDS: [u64; 4] = [3, 5, 7, 9];

/// Qualification seed pairs.
pub const QUALIFICATION_SEEDS: [u64; 8] = [101, 103, 105, 107, 109, 111, 113, 115];

/// Holdout seed pairs: sealed confirmation, never valid for tuning.
pub const HOLDOUT_SEEDS: [u64; 4] = [201, 203, 205, 207];

/// Reference values on the qualification split.
pub const QUALIFICATION_REFERENCE: [f64; 8] = [10.0, 12.0, 14.0, 11.0, 13.5, 15.0, 12.5, 14.5];

/// Reference values on the tuning split.
pub const TUNING_REFERENCE: [f64; 4] = [10.0, 12.0, 14.0, 11.0];

/// Reference values on the holdout split.
pub const HOLDOUT_REFERENCE: [f64; 4] = [10.0, 12.0, 14.0, 11.0];

/// Builds a matched seed pair for `seed`.
pub fn pair(seed: u64) -> SeedPair {
    SeedPair::matched(seed)
}

/// Builds matched seed pairs in declaration order.
pub fn pairs(seeds: &[u64]) -> Vec<SeedPair> {
    seeds.iter().map(|&seed| SeedPair::matched(seed)).collect()
}

/// The frozen synthetic split catalog.
pub fn catalog() -> SplitCatalog {
    SplitCatalog::new(
        "synthetic-split",
        2,
        pairs(&TUNING_SEEDS),
        pairs(&QUALIFICATION_SEEDS),
        pairs(&HOLDOUT_SEEDS),
    )
    .expect("synthetic catalog is valid")
}

/// Engine identity of the qualifying candidate.
pub fn engine() -> EngineIdentity {
    EngineIdentity {
        name: String::from("synthetic-engine"),
        version: String::from("1.0"),
    }
}

/// Ruleset identity of the qualifying candidate.
pub fn ruleset() -> RulesetIdentity {
    RulesetIdentity {
        name: String::from("synthetic-rules"),
        version: String::from("1.0"),
    }
}

/// Metric identity of the study.
pub fn metric() -> MetricIdentity {
    MetricIdentity::new(
        "latency-gap",
        MetricClass::DecisionSupport,
        MetricDirection::LowerIsBetter,
    )
    .expect("synthetic metric is valid")
}

/// Study horizon: 100 simulation steps.
pub fn horizon() -> Horizon {
    Horizon::new(100).expect("positive horizon")
}

/// Frozen scenario population token.
pub fn population() -> ScenarioPopulation {
    ScenarioPopulation::new("synthetic-scenarios").expect("valid population token")
}

/// Intervention class token.
pub fn intervention() -> InterventionClass {
    InterventionClass::new("policy-change").expect("valid intervention token")
}

/// Production adaptive-resolution profile.
pub fn production_profile() -> Profile {
    Profile::production_adaptive("adaptive-resolution").expect("valid profile")
}

/// Development screening profile.
pub fn screening_profile() -> Profile {
    Profile::development_screening("dev-screen").expect("valid profile")
}

/// Frozen split identity of the synthetic catalog.
pub fn split_identity(catalog: &SplitCatalog) -> SplitIdentity {
    SplitIdentity::new(catalog.name(), catalog.version()).expect("valid split identity")
}

/// Predeclared utility weights. False acceptances are weighed five times as
/// heavily as false rejections.
pub fn weights() -> UtilityWeights {
    UtilityWeights {
        true_accept: 1.0,
        true_reject: 1.0,
        false_accept: -5.0,
        false_reject: -1.0,
    }
}

/// Predeclared promotion thresholds.
pub fn thresholds() -> Thresholds {
    Thresholds {
        max_effect_size_error: 0.25,
        min_sign_agreement: 0.9,
        max_false_acceptance_rate: 0.1,
        max_false_rejection_rate: 0.1,
        min_interval_coverage: 0.8,
        min_decision_utility_ratio: 0.9,
        max_cpu_cost_ratio: 0.5,
        max_action_cost_ratio: 0.5,
        max_missing_fraction: 0.2,
        utility: weights(),
    }
}

/// Builds a certificate key for the synthetic study.
pub fn key_for(
    profile: Profile,
    metric: MetricIdentity,
    horizon: Horizon,
    catalog: &SplitCatalog,
) -> CertificateKey {
    CertificateKey::new(
        engine(),
        ruleset(),
        profile,
        population(),
        horizon,
        metric,
        intervention(),
        split_identity(catalog),
    )
    .expect("synthetic key is valid")
}

/// Production key on the qualification split.
pub fn production_key() -> CertificateKey {
    key_for(production_profile(), metric(), horizon(), &catalog())
}

/// Screening key on the tuning split.
pub fn screening_key() -> CertificateKey {
    key_for(screening_profile(), metric(), horizon(), &catalog())
}

/// Accept when the value is at least 13, reject otherwise.
pub fn decision_for(value: f64) -> Decision {
    if value >= 13.0 {
        Decision::Accept
    } else {
        Decision::Reject
    }
}

/// Reference arm cost per unit: 100 CPU units and 10 actions.
pub fn reference_cost() -> ResourceUsage {
    ResourceUsage {
        cpu_millis: 100,
        actions: 10,
    }
}

/// Faithful candidate arm cost per unit: 20 CPU units and 2 actions (0.2x).
pub fn faithful_cost() -> ResourceUsage {
    ResourceUsage {
        cpu_millis: 20,
        actions: 2,
    }
}

/// Misleading candidate arm cost per unit: 10 CPU units and 1 action (0.1x).
pub fn misleading_cost() -> ResourceUsage {
    ResourceUsage {
        cpu_millis: 10,
        actions: 1,
    }
}

/// Faithful cheap candidate: 1% low with a +/-0.5 interval, same decisions.
pub fn faithful_records(pairs: &[SeedPair], values: &[f64]) -> Vec<PairedRecord> {
    assert_eq!(pairs.len(), values.len());
    pairs
        .iter()
        .zip(values)
        .map(|(&pair, &reference_value)| {
            let candidate_value = (reference_value * 0.99 * 1_000_000.0).round() / 1_000_000.0;
            PairedRecord {
                pair,
                reference: ArmObservation::measured(
                    reference_value,
                    decision_for(reference_value),
                    reference_cost(),
                ),
                candidate: ArmObservation::measured_with_interval(
                    candidate_value,
                    decision_for(candidate_value),
                    Interval {
                        lower: candidate_value - 0.5,
                        upper: candidate_value + 0.5,
                    },
                    faithful_cost(),
                ),
            }
        })
        .collect()
}

/// Misleading cheap candidate: always reports 15 and accepts, with a tight
/// interval that misses almost every reference value.
pub fn misleading_records(pairs: &[SeedPair], values: &[f64]) -> Vec<PairedRecord> {
    assert_eq!(pairs.len(), values.len());
    pairs
        .iter()
        .zip(values)
        .map(|(&pair, &reference_value)| PairedRecord {
            pair,
            reference: ArmObservation::measured(
                reference_value,
                decision_for(reference_value),
                reference_cost(),
            ),
            candidate: ArmObservation::measured_with_interval(
                15.0,
                Decision::Accept,
                Interval {
                    lower: 14.9,
                    upper: 15.1,
                },
                misleading_cost(),
            ),
        })
        .collect()
}

/// Faithful records on the qualification split.
pub fn qualification_faithful() -> Vec<PairedRecord> {
    faithful_records(&pairs(&QUALIFICATION_SEEDS), &QUALIFICATION_REFERENCE)
}

/// Misleading records on the qualification split.
pub fn qualification_misleading() -> Vec<PairedRecord> {
    misleading_records(&pairs(&QUALIFICATION_SEEDS), &QUALIFICATION_REFERENCE)
}

/// Faithful records on the tuning split.
pub fn tuning_faithful() -> Vec<PairedRecord> {
    faithful_records(&pairs(&TUNING_SEEDS), &TUNING_REFERENCE)
}

/// Faithful records on the holdout split.
pub fn holdout_faithful() -> Vec<PairedRecord> {
    faithful_records(&pairs(&HOLDOUT_SEEDS), &HOLDOUT_REFERENCE)
}

/// Asserts two floats agree within 1e-9.
pub fn approx(left: f64, right: f64) {
    assert!(
        (left - right).abs() <= 1e-9,
        "expected {right}, found {left}"
    );
}
