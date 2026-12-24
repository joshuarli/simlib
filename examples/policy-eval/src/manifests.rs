//! Experiment manifest declarations for the policy study.
//!
//! Qualification and holdout manifests share one design and differ only in
//! their split role and disjoint seed population. Both declare matched
//! integer budgets: the `cpu_millis` budget slot carries deterministic
//! decision work units charged by the policy adapters (never wall clock), and
//! `actions` carries the decision count. Every metric is declared separately
//! with its own direction and valid range; metrics are never pooled.

use sim_experiment::manifest::{
    Arm, ArmBudgets, DecisionThreshold, Digest, EngineIdentity, EnvironmentSpec, EstimatorVersion,
    ExperimentManifest, Fidelity, MANIFEST_SCHEMA, MANIFEST_SCHEMA_VERSION, ManifestError,
    ManifestSpec, MetricDirection, MetricRange, MetricSpec, ProvenanceSpec, ResourceBudget,
    RngNamespace, RulesetIdentity, SplitRole, StoppingRule, UncertaintyMethod,
};
use sim_experiment::split::SplitCatalog;
use sim_experiment::stats::MultipleComparison;

use crate::eval::{
    ARM_ACTION_LIMIT, ARM_WORK_LIMIT, CONTROL_ARM_ID, INTERVENTION_ARM_ID, METRIC_CALIBRATION_GAP,
    METRIC_PAYOFF_PER_DECISION, METRIC_WIN_RATE, METRIC_WORK_UNITS_PER_DECISION,
};
use crate::policy::{MAX_TUNING_SHADE, SEARCH_WORK_UNITS_PER_DECISION, SearchParameters};

/// Engine name token recorded in manifests.
pub const ENGINE_NAME: &str = "policy-eval";
/// Engine version token recorded in manifests.
pub const ENGINE_VERSION: &str = "0.1.0";
/// Ruleset name token recorded in manifests.
pub const RULESET_NAME: &str = "synthetic-bid-game";
/// Ruleset version token recorded in manifests.
pub const RULESET_VERSION: &str = "v1";

/// Bootstrap resamples used for paired metric uncertainty.
pub const BOOTSTRAP_RESAMPLES: u32 = 512;
/// Two-sided confidence level used for intervals and calibration.
pub const CONFIDENCE_LEVEL: f64 = 0.95;
/// Base seed for deterministic per-metric bootstrap streams.
pub const BOOTSTRAP_SEED: u64 = 0x504F_4C49_4359_0001;
/// Family-wise significance level for decisions.
pub const DECISION_ALPHA: f64 = 0.05;
/// Minimum practical effect in metric units for decisions.
pub const PRACTICAL_EFFECT: f64 = 0.05;
/// Required fraction of declared pairs with both arms valid.
pub const MIN_VALID_PAIR_FRACTION: f64 = 1.0;

/// Target environment token declared in manifests.
pub const TARGET_ENVIRONMENT: &str = "synthetic offline determinism gate";
/// Toolchain identifier declared in manifests.
pub const TOOLCHAIN_ID: &str = "rustc-1.100.1";
/// Provenance origin note for the independently authored synthetic inputs.
pub const PROVENANCE_ORIGIN: &str = "independently authored synthetic policy-eval example";
/// Provenance license classification for those inputs.
pub const PROVENANCE_LICENSE: &str = "synthetic public example";

/// FNV-1a digest of the declared initial game state description.
#[must_use]
pub fn initial_checkpoint_digest() -> Digest {
    Digest::fnv1a64(b"policy-eval/synthetic-bid-game/initial-state/v1")
}

/// FNV-1a digest of the declared synthetic fixture content description.
#[must_use]
pub fn initial_content_digest() -> Digest {
    Digest::fnv1a64(b"policy-eval/synthetic-fixture-seeds/v1")
}

/// Builds the manifest for `role` under `catalog` with frozen search
/// parameters.
///
/// The intervention arm description embeds the frozen shade so the manifest
/// semantic digest binds the evaluated search parameters. Both arms declare
/// the same matched budgets.
///
/// # Errors
///
/// Returns [`ManifestError`] when the catalog-derived declarations fail
/// manifest validation.
pub fn build_manifest(
    catalog: &SplitCatalog,
    role: SplitRole,
    search: SearchParameters,
) -> Result<ExperimentManifest, ManifestError> {
    let budget = ResourceBudget {
        cpu_millis: ARM_WORK_LIMIT,
        actions: ARM_ACTION_LIMIT,
    };
    let spec = ManifestSpec {
        schema: MANIFEST_SCHEMA.to_owned(),
        schema_version: MANIFEST_SCHEMA_VERSION,
        engine: EngineIdentity {
            name: ENGINE_NAME.to_owned(),
            version: ENGINE_VERSION.to_owned(),
        },
        ruleset: RulesetIdentity {
            name: RULESET_NAME.to_owned(),
            version: RULESET_VERSION.to_owned(),
        },
        initial_checkpoint_digest: initial_checkpoint_digest(),
        initial_content_digest: initial_content_digest(),
        intervention: Arm {
            id: INTERVENTION_ARM_ID.to_owned(),
            description: format!(
                "Bounded-search observation-only policy evaluated in both seats (frozen shade={}).",
                search.shade
            ),
        },
        control: Arm {
            id: CONTROL_ARM_ID.to_owned(),
            description: "Uniform observation-only baseline evaluated in both seats.".to_owned(),
        },
        split: catalog.declaration(role),
        seed_population: catalog.pairs_for(role).to_vec(),
        rng_namespace: RngNamespace {
            name: "policy-eval.seeds".to_owned(),
            version: 1,
        },
        fidelity: Fidelity::Reference,
        metrics: vec![
            MetricSpec {
                name: METRIC_WIN_RATE.to_owned(),
                unit: "wins_per_decision".to_owned(),
                direction: MetricDirection::HigherIsBetter,
                valid_range: Some(MetricRange { min: 0.0, max: 1.0 }),
            },
            MetricSpec {
                name: METRIC_WORK_UNITS_PER_DECISION.to_owned(),
                unit: "work_units_per_decision".to_owned(),
                direction: MetricDirection::LowerIsBetter,
                valid_range: Some(MetricRange {
                    min: 0.0,
                    max: f64::from(SEARCH_WORK_UNITS_PER_DECISION),
                }),
            },
            MetricSpec {
                name: METRIC_PAYOFF_PER_DECISION.to_owned(),
                unit: "utility_per_decision".to_owned(),
                direction: MetricDirection::HigherIsBetter,
                valid_range: Some(MetricRange {
                    min: -10.0,
                    max: 10.0,
                }),
            },
            MetricSpec {
                name: METRIC_CALIBRATION_GAP.to_owned(),
                unit: "probability_error".to_owned(),
                direction: MetricDirection::LowerIsBetter,
                valid_range: Some(MetricRange { min: 0.0, max: 1.0 }),
            },
        ],
        budgets: ArmBudgets {
            intervention: budget,
            control: budget,
        },
        stopping_rule: StoppingRule::FixedPopulation,
        uncertainty: UncertaintyMethod {
            bootstrap_resamples: BOOTSTRAP_RESAMPLES,
            confidence_level: CONFIDENCE_LEVEL,
            bootstrap_seed: BOOTSTRAP_SEED,
            multiple_comparison: MultipleComparison::HolmBonferroni,
        },
        decision_threshold: DecisionThreshold {
            alpha: DECISION_ALPHA,
            practical_effect: PRACTICAL_EFFECT,
            min_valid_pair_fraction: MIN_VALID_PAIR_FRACTION,
        },
        estimator: EstimatorVersion::StandardV1,
        environment: EnvironmentSpec {
            target: TARGET_ENVIRONMENT.to_owned(),
            toolchain: TOOLCHAIN_ID.to_owned(),
            offline: true,
        },
        provenance: ProvenanceSpec {
            origin: PROVENANCE_ORIGIN.to_owned(),
            license: PROVENANCE_LICENSE.to_owned(),
        },
    };
    ExperimentManifest::validate(spec)
}

/// Declared tuning shade grid bounds used by the tuning procedure.
#[must_use]
pub const fn tuning_grid() -> std::ops::RangeInclusive<u16> {
    0..=MAX_TUNING_SHADE
}
