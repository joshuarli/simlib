//! Synthetic experiment manifests and the sealed split catalog shared by both
//! consumers.
//!
//! Every identity, seed, metric and budget below is synthetic and
//! independently authored for this example.

use sim_experiment::manifest::{
    Arm, ArmBudgets, DecisionThreshold, Digest, EngineIdentity, EnvironmentSpec, EstimatorVersion,
    ExperimentManifest, Fidelity, MANIFEST_SCHEMA, MANIFEST_SCHEMA_VERSION, ManifestSpec,
    MetricDirection, MetricRange, MetricSpec, ProvenanceSpec, ResourceBudget, RngNamespace,
    RulesetIdentity, SeedPair, SplitDeclaration, SplitRole, StoppingRule, UncertaintyMethod,
};
use sim_experiment::split::SplitCatalog;
use sim_experiment::stats::MultipleComparison;

use crate::SuiteError;
use crate::days_polity;
use crate::seconds_economy;

/// Synthetic split catalog name.
pub const SPLIT_NAME: &str = "dual-consumer-synthetic-split";

/// Synthetic split catalog version.
pub const SPLIT_VERSION: u32 = 1;

/// Synthetic tuning seed pairs.
pub const TUNING_SEEDS: [SeedPair; 2] = [SeedPair::matched(1101), SeedPair::matched(1102)];

/// Synthetic qualification seed pairs, including one independent pair.
pub const QUALIFICATION_SEEDS: [SeedPair; 6] = [
    SeedPair::matched(1201),
    SeedPair::independent(1202, 2202),
    SeedPair::matched(1203),
    SeedPair::matched(1204),
    SeedPair::matched(1205),
    SeedPair::matched(1206),
];

/// Synthetic holdout seed pairs.
pub const HOLDOUT_SEEDS: [SeedPair; 3] = [
    SeedPair::matched(1901),
    SeedPair::matched(1902),
    SeedPair::matched(1903),
];

/// The two synthetic consumers exercised by this example.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsumerKind {
    /// Seconds-domain economy using `LemireStreamRng` and a `u64` seconds key.
    SecondsEconomy,
    /// Days-domain polity using `ModuloStreamRng` and a `(day, phase, priority)`
    /// key.
    DaysPolity,
}

impl ConsumerKind {
    /// Both consumers in proof order.
    pub const ALL: [Self; 2] = [Self::SecondsEconomy, Self::DaysPolity];

    /// Short consumer name used in receipts and assertions.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::SecondsEconomy => "seconds-economy",
            Self::DaysPolity => "days-polity",
        }
    }

    /// Manifest engine name for the consumer.
    #[must_use]
    pub const fn engine_name(self) -> &'static str {
        match self {
            Self::SecondsEconomy => seconds_economy::ENGINE_ID,
            Self::DaysPolity => days_polity::ENGINE_ID,
        }
    }

    /// Manifest ruleset name for the consumer.
    #[must_use]
    pub const fn ruleset_name(self) -> &'static str {
        match self {
            Self::SecondsEconomy => seconds_economy::RULESET_ID,
            Self::DaysPolity => days_polity::RULESET_ID,
        }
    }

    /// Manifest RNG namespace name.
    #[must_use]
    pub const fn rng_namespace(self) -> &'static str {
        match self {
            Self::SecondsEconomy => "dual-consumer.seconds-economy.rng",
            Self::DaysPolity => "dual-consumer.days-polity.rng",
        }
    }

    /// Declared experiment metrics for the consumer.
    #[must_use]
    pub fn metrics(self) -> Vec<MetricSpec> {
        match self {
            Self::SecondsEconomy => vec![
                MetricSpec {
                    name: String::from("goods_output"),
                    unit: String::from("units"),
                    direction: MetricDirection::HigherIsBetter,
                    valid_range: Some(MetricRange {
                        min: 0.0,
                        max: 1_000.0,
                    }),
                },
                MetricSpec {
                    name: String::from("unmet_demand"),
                    unit: String::from("units"),
                    direction: MetricDirection::LowerIsBetter,
                    valid_range: Some(MetricRange {
                        min: 0.0,
                        max: 1_000.0,
                    }),
                },
            ],
            Self::DaysPolity => vec![
                MetricSpec {
                    name: String::from("cohesion"),
                    unit: String::from("points"),
                    direction: MetricDirection::HigherIsBetter,
                    valid_range: Some(MetricRange {
                        min: 0.0,
                        max: 1_000.0,
                    }),
                },
                MetricSpec {
                    name: String::from("unrest"),
                    unit: String::from("units"),
                    direction: MetricDirection::LowerIsBetter,
                    valid_range: Some(MetricRange {
                        min: 0.0,
                        max: 1_000.0,
                    }),
                },
            ],
        }
    }
}

/// Builds the sealed synthetic split catalog.
///
/// # Errors
///
/// Returns a split catalog error if the synthetic split is invalid.
pub fn split_catalog() -> Result<SplitCatalog, SuiteError> {
    Ok(SplitCatalog::new(
        SPLIT_NAME,
        SPLIT_VERSION,
        TUNING_SEEDS.to_vec(),
        QUALIFICATION_SEEDS.to_vec(),
        HOLDOUT_SEEDS.to_vec(),
    )?)
}

/// Builds the manifest specification for `kind` on the declared split `role`.
#[must_use]
pub fn manifest_spec(kind: ConsumerKind, role: SplitRole) -> ManifestSpec {
    let budget = ResourceBudget {
        cpu_millis: 5_000,
        actions: 5_000,
    };
    ManifestSpec {
        schema: String::from(MANIFEST_SCHEMA),
        schema_version: MANIFEST_SCHEMA_VERSION,
        engine: EngineIdentity {
            name: String::from(kind.engine_name()),
            version: String::from("1.0.0"),
        },
        ruleset: RulesetIdentity {
            name: String::from(kind.ruleset_name()),
            version: String::from("2026-synthetic-01"),
        },
        initial_checkpoint_digest: Digest::fnv1a64(
            b"dual-consumer/synthetic-initial-checkpoint/v1",
        ),
        initial_content_digest: Digest::fnv1a64(b"dual-consumer/synthetic-initial-content/v1"),
        intervention: Arm {
            id: String::from("expanded-policy"),
            description: String::from("Synthetic intervention arm"),
        },
        control: Arm {
            id: String::from("baseline-policy"),
            description: String::from("Synthetic control arm"),
        },
        split: SplitDeclaration {
            name: String::from(SPLIT_NAME),
            version: SPLIT_VERSION,
            role,
        },
        seed_population: pairs_for_role(role),
        rng_namespace: RngNamespace {
            name: String::from(kind.rng_namespace()),
            version: 1,
        },
        fidelity: Fidelity::Reference,
        metrics: kind.metrics(),
        budgets: ArmBudgets {
            intervention: budget,
            control: budget,
        },
        stopping_rule: StoppingRule::FixedHorizon {
            steps: match kind {
                ConsumerKind::SecondsEconomy => seconds_economy::HORIZON_SECONDS,
                ConsumerKind::DaysPolity => days_polity::HORIZON_DAYS,
            },
        },
        uncertainty: UncertaintyMethod {
            bootstrap_resamples: 256,
            confidence_level: 0.95,
            bootstrap_seed: 7_301,
            multiple_comparison: MultipleComparison::HolmBonferroni,
        },
        decision_threshold: DecisionThreshold {
            alpha: 0.05,
            practical_effect: 1.0,
            min_valid_pair_fraction: 0.5,
        },
        estimator: EstimatorVersion::StandardV1,
        environment: EnvironmentSpec {
            target: String::from("synthetic-local-offline"),
            toolchain: String::from("rustc 1.100.1"),
            offline: true,
        },
        provenance: ProvenanceSpec {
            origin: String::from("independently authored synthetic dual-consumer example"),
            license: String::from("CC0-1.0"),
        },
    }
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

/// Validates the manifest for `kind` on the declared split `role`.
///
/// # Errors
///
/// Returns a manifest validation error if the synthetic specification is
/// rejected.
pub fn manifest(kind: ConsumerKind, role: SplitRole) -> Result<ExperimentManifest, SuiteError> {
    Ok(ExperimentManifest::validate(manifest_spec(kind, role))?)
}
