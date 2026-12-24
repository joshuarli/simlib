//! Shared synthetic fixtures for `sim-experiment` integration tests.
//!
//! Every fixture here is independently authored for these tests with
//! synthetic names, synthetic digests and synthetic seed values.
#![allow(dead_code)]

use sim_experiment::manifest::{
    Arm, ArmBudgets, DecisionThreshold, Digest, EngineIdentity, EnvironmentSpec, EstimatorVersion,
    ExperimentManifest, Fidelity, MANIFEST_SCHEMA, MANIFEST_SCHEMA_VERSION, ManifestSpec,
    MetricDirection, MetricRange, MetricSpec, ProvenanceSpec, ResourceBudget, RngNamespace,
    RulesetIdentity, SeedPair, SplitDeclaration, SplitRole, StoppingRule, UncertaintyMethod,
};
use sim_experiment::split::SplitCatalog;
use sim_experiment::stats::MultipleComparison;

/// Synthetic fixed-width digest fixture.
pub fn fixture_digest(seed: u8) -> Digest {
    Digest {
        algorithm: String::from("fnv1a64"),
        value: format!("{:016x}", u64::from(seed) * 0x0101_0101_0101_0101),
    }
}

/// The two metrics declared by the standard synthetic manifest: a
/// higher-is-better `score` and a lower-is-better `latency`.
pub fn fixture_metrics() -> Vec<MetricSpec> {
    vec![
        MetricSpec {
            name: String::from("score"),
            unit: String::from("points"),
            direction: MetricDirection::HigherIsBetter,
            valid_range: Some(MetricRange {
                min: 0.0,
                max: 100.0,
            }),
        },
        MetricSpec {
            name: String::from("latency"),
            unit: String::from("ms"),
            direction: MetricDirection::LowerIsBetter,
            valid_range: Some(MetricRange {
                min: 0.0,
                max: 10_000.0,
            }),
        },
    ]
}

/// Builds a valid synthetic manifest specification for `role` and `seeds`.
pub fn base_spec(role: SplitRole, seeds: Vec<SeedPair>) -> ManifestSpec {
    let budget = ResourceBudget {
        cpu_millis: 500,
        actions: 1_000,
    };
    ManifestSpec {
        schema: String::from(MANIFEST_SCHEMA),
        schema_version: MANIFEST_SCHEMA_VERSION,
        engine: EngineIdentity {
            name: String::from("sim-fixture"),
            version: String::from("1.0.0"),
        },
        ruleset: RulesetIdentity {
            name: String::from("fixture-rules"),
            version: String::from("2026-01"),
        },
        initial_checkpoint_digest: fixture_digest(1),
        initial_content_digest: fixture_digest(2),
        intervention: Arm {
            id: String::from("treatment"),
            description: String::from("Synthetic intervention arm"),
        },
        control: Arm {
            id: String::from("baseline"),
            description: String::from("Synthetic control arm"),
        },
        split: SplitDeclaration {
            name: String::from("fixture-split"),
            version: 1,
            role,
        },
        seed_population: seeds,
        rng_namespace: RngNamespace {
            name: String::from("fixture.rng"),
            version: 1,
        },
        fidelity: Fidelity::Reference,
        metrics: fixture_metrics(),
        budgets: ArmBudgets {
            intervention: budget,
            control: budget,
        },
        stopping_rule: StoppingRule::FixedPopulation,
        uncertainty: UncertaintyMethod {
            bootstrap_resamples: 200,
            confidence_level: 0.95,
            bootstrap_seed: 42,
            multiple_comparison: MultipleComparison::HolmBonferroni,
        },
        decision_threshold: DecisionThreshold {
            alpha: 0.05,
            practical_effect: 1.0,
            min_valid_pair_fraction: 0.5,
        },
        estimator: EstimatorVersion::StandardV1,
        environment: EnvironmentSpec {
            target: String::from("synthetic-local"),
            toolchain: String::from("rustc 1.100.1"),
            offline: true,
        },
        provenance: ProvenanceSpec {
            origin: String::from("synthetic fixture authored for sim-experiment tests"),
            license: String::from("CC0-1.0"),
        },
    }
}

/// Validates the synthetic manifest for `role` and `seeds`.
pub fn fixture_manifest(role: SplitRole, seeds: Vec<SeedPair>) -> ExperimentManifest {
    ExperimentManifest::validate(base_spec(role, seeds)).expect("fixture manifest must validate")
}

/// Seals a split catalog whose tuning role is `tuning` and whose other roles
/// hold isolated synthetic seeds.
pub fn fixture_catalog(tuning: Vec<SeedPair>) -> SplitCatalog {
    SplitCatalog::new(
        "fixture-split",
        1,
        tuning,
        vec![SeedPair::matched(10_001)],
        vec![SeedPair::matched(10_002)],
    )
    .expect("fixture split catalog must validate")
}
