//! Synthetic experiment manifests and the sealed split catalog for the society
//! scenario.
//!
//! Every identity, seed, metric and budget is invented for this example. None
//! of it is donor data or an external parity claim.

use sim_experiment::manifest::{
    Arm, ArmBudgets, DecisionThreshold, Digest, EngineIdentity, EnvironmentSpec, EstimatorVersion,
    ExperimentManifest, Fidelity, MANIFEST_SCHEMA, MANIFEST_SCHEMA_VERSION, ManifestSpec,
    MetricDirection, MetricRange, MetricSpec, ProvenanceSpec, ResourceBudget, RngNamespace,
    RulesetIdentity, SeedPair, SplitDeclaration, SplitRole, StoppingRule, UncertaintyMethod,
};
use sim_experiment::split::SplitCatalog;
use sim_experiment::stats::MultipleComparison;

use crate::SocietyError;
use crate::model::{HORIZON_SEASONS, HOUSEHOLD_COUNT};

/// Synthetic split catalog name.
pub const SPLIT_NAME: &str = "society-synthetic-split";

/// Synthetic split catalog version.
pub const SPLIT_VERSION: u32 = 1;

/// Synthetic engine identity recorded in manifests and certificates.
pub const ENGINE_NAME: &str = "society-reference";

/// Synthetic engine version.
pub const ENGINE_VERSION: &str = "1.0.0";

/// Synthetic ruleset identity recorded in manifests and certificates.
pub const RULESET_NAME: &str = "society-rules";

/// Synthetic ruleset version.
pub const RULESET_VERSION: &str = "2026-synthetic-01";

/// Control arm identifier.
pub const CONTROL_ARM_ID: &str = "baseline-policy";

/// Intervention arm identifier.
pub const INTERVENTION_ARM_ID: &str = "mutual-aid-policy";

/// Declared mean-wellbeing metric name.
pub const MEAN_WELLBEING_METRIC: &str = "mean_wellbeing";

/// Declared destitute-household metric name.
pub const DESTITUTE_METRIC: &str = "destitute_households";

/// Synthetic tuning seed pairs.
pub const TUNING_SEEDS: [SeedPair; 2] = [SeedPair::matched(3101), SeedPair::matched(3102)];

/// Synthetic qualification seed pairs, including one independent pair.
pub const QUALIFICATION_SEEDS: [SeedPair; 6] = [
    SeedPair::matched(3201),
    SeedPair::independent(3202, 4202),
    SeedPair::matched(3203),
    SeedPair::matched(3204),
    SeedPair::matched(3205),
    SeedPair::matched(3206),
];

/// Synthetic holdout seed pairs.
pub const HOLDOUT_SEEDS: [SeedPair; 3] = [
    SeedPair::matched(3901),
    SeedPair::matched(3902),
    SeedPair::matched(3903),
];

/// Builds the sealed synthetic split catalog.
///
/// # Errors
///
/// Returns [`SocietyError::Split`] if the synthetic split is invalid.
pub fn split_catalog() -> Result<SplitCatalog, SocietyError> {
    Ok(SplitCatalog::new(
        SPLIT_NAME,
        SPLIT_VERSION,
        TUNING_SEEDS.to_vec(),
        QUALIFICATION_SEEDS.to_vec(),
        HOLDOUT_SEEDS.to_vec(),
    )?)
}

/// Returns the synthetic seed pairs belonging to `role`.
#[must_use]
pub fn pairs_for_role(role: SplitRole) -> Vec<SeedPair> {
    match role {
        SplitRole::Tuning => TUNING_SEEDS.to_vec(),
        SplitRole::Qualification => QUALIFICATION_SEEDS.to_vec(),
        SplitRole::Holdout => HOLDOUT_SEEDS.to_vec(),
    }
}

/// Declared metrics for the society experiment.
#[must_use]
pub fn metrics() -> Vec<MetricSpec> {
    vec![
        MetricSpec {
            name: String::from(MEAN_WELLBEING_METRIC),
            unit: String::from("points"),
            direction: MetricDirection::HigherIsBetter,
            valid_range: Some(MetricRange {
                min: 0.0,
                max: 1_000.0,
            }),
        },
        MetricSpec {
            name: String::from(DESTITUTE_METRIC),
            unit: String::from("households"),
            direction: MetricDirection::LowerIsBetter,
            valid_range: Some(MetricRange {
                min: 0.0,
                max: HOUSEHOLD_COUNT as f64,
            }),
        },
    ]
}

/// Builds the synthetic manifest specification for `role`.
#[must_use]
pub fn manifest_spec(role: SplitRole) -> ManifestSpec {
    let budget = ResourceBudget {
        cpu_millis: 5_000,
        actions: 5_000,
    };
    ManifestSpec {
        schema: String::from(MANIFEST_SCHEMA),
        schema_version: MANIFEST_SCHEMA_VERSION,
        engine: EngineIdentity {
            name: String::from(ENGINE_NAME),
            version: String::from(ENGINE_VERSION),
        },
        ruleset: RulesetIdentity {
            name: String::from(RULESET_NAME),
            version: String::from(RULESET_VERSION),
        },
        initial_checkpoint_digest: Digest::fnv1a64(b"society/synthetic-initial-state/v1"),
        initial_content_digest: Digest::fnv1a64(b"society/synthetic-content/v1"),
        intervention: Arm {
            id: String::from(INTERVENTION_ARM_ID),
            description: String::from("Synthetic mutual-aid policy arm"),
        },
        control: Arm {
            id: String::from(CONTROL_ARM_ID),
            description: String::from("Synthetic baseline policy arm"),
        },
        split: SplitDeclaration {
            name: String::from(SPLIT_NAME),
            version: SPLIT_VERSION,
            role,
        },
        seed_population: pairs_for_role(role),
        rng_namespace: RngNamespace {
            name: String::from("society.synthetic.rng"),
            version: 1,
        },
        fidelity: Fidelity::Reference,
        metrics: metrics(),
        budgets: ArmBudgets {
            intervention: budget,
            control: budget,
        },
        stopping_rule: StoppingRule::FixedHorizon {
            steps: u64::from(HORIZON_SEASONS),
        },
        uncertainty: UncertaintyMethod {
            bootstrap_resamples: 256,
            confidence_level: 0.95,
            bootstrap_seed: 7_301,
            multiple_comparison: MultipleComparison::HolmBonferroni,
        },
        decision_threshold: DecisionThreshold {
            alpha: 0.05,
            practical_effect: 5.0,
            min_valid_pair_fraction: 0.5,
        },
        estimator: EstimatorVersion::StandardV1,
        environment: EnvironmentSpec {
            target: String::from("synthetic-local-offline"),
            toolchain: String::from("rustc 1.100.1"),
            offline: true,
        },
        provenance: ProvenanceSpec {
            origin: String::from("independently authored synthetic society example"),
            license: String::from("CC0-1.0"),
        },
    }
}

/// Validates the manifest for `role`.
///
/// # Errors
///
/// Returns [`SocietyError::Manifest`] if the synthetic specification is
/// rejected.
pub fn manifest(role: SplitRole) -> Result<ExperimentManifest, SocietyError> {
    Ok(ExperimentManifest::validate(manifest_spec(role))?)
}
