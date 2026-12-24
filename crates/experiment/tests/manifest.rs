//! Manifest validation and encoding tests.

mod common;

use common::{base_spec, fixture_manifest};
use sim_experiment::canonical::fnv1a64_digest;
use sim_experiment::manifest::{
    Arm, ArmBudgets, ArmRole, DecisionThreshold, Digest, EstimatorVersion, ExperimentManifest,
    Fidelity, MANIFEST_SCHEMA, MANIFEST_SCHEMA_VERSION, ManifestError, ManifestSpec,
    MetricDirection, MetricRange, MetricSpec, ResourceBudget, ResourceKind, ResourceUsage,
    SeedMatching, SeedPair, SplitRole, StoppingRule, UncertaintyMethod,
};

fn assert_fixed_width_digest(value: &str) {
    let hex = value
        .strip_prefix("fnv1a64:")
        .expect("digest must carry the algorithm prefix");
    assert_eq!(hex.len(), 16, "digest must be fixed width: {value}");
    assert!(
        hex.bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
        "digest hex must be lowercase: {value}"
    );
}

#[test]
fn valid_manifest_exposes_every_prescribed_field() {
    let spec = base_spec(
        SplitRole::Qualification,
        vec![SeedPair::matched(14), SeedPair::matched(3)],
    );
    let manifest = ExperimentManifest::validate(spec).expect("valid manifest");
    assert_eq!(manifest.schema(), MANIFEST_SCHEMA);
    assert_eq!(manifest.schema_version(), MANIFEST_SCHEMA_VERSION);
    assert_eq!(manifest.engine().name, "sim-fixture");
    assert_eq!(manifest.engine().version, "1.0.0");
    assert_eq!(manifest.ruleset().name, "fixture-rules");
    assert_eq!(manifest.ruleset().version, "2026-01");
    assert_eq!(
        manifest.initial_checkpoint_digest().label(),
        "fnv1a64:0101010101010101"
    );
    assert_eq!(
        manifest.initial_content_digest().label(),
        "fnv1a64:0202020202020202"
    );
    assert_eq!(manifest.intervention().id, "treatment");
    assert_eq!(manifest.control().id, "baseline");
    assert_eq!(manifest.split().name, "fixture-split");
    assert_eq!(manifest.split().version, 1);
    assert_eq!(manifest.split().role, SplitRole::Qualification);
    assert_eq!(
        manifest.seed_population(),
        &[SeedPair::matched(14), SeedPair::matched(3)]
    );
    assert_eq!(manifest.rng_namespace().name, "fixture.rng");
    assert_eq!(manifest.rng_namespace().version, 1);
    assert_eq!(manifest.fidelity(), &Fidelity::Reference);
    assert_eq!(manifest.metrics(), common::fixture_metrics().as_slice());
    assert_eq!(
        manifest.budgets().intervention,
        ResourceBudget {
            cpu_millis: 500,
            actions: 1_000,
        }
    );
    assert_eq!(
        manifest.arm_budget(ArmRole::Control),
        ResourceBudget {
            cpu_millis: 500,
            actions: 1_000,
        }
    );
    assert_eq!(manifest.stopping_rule(), StoppingRule::FixedPopulation);
    assert_eq!(manifest.uncertainty().bootstrap_resamples, 200);
    assert_eq!(manifest.uncertainty().confidence_level, 0.95);
    assert_eq!(manifest.uncertainty().bootstrap_seed, 42);
    assert_eq!(manifest.decision_threshold().alpha, 0.05);
    assert_eq!(manifest.decision_threshold().practical_effect, 1.0);
    assert_eq!(manifest.decision_threshold().min_valid_pair_fraction, 0.5);
    assert_eq!(manifest.estimator(), EstimatorVersion::StandardV1);
    assert_eq!(manifest.environment().target, "synthetic-local");
    assert_eq!(manifest.environment().toolchain, "rustc 1.100.1");
    assert!(manifest.environment().offline);
    assert_eq!(
        manifest.provenance().origin,
        "synthetic fixture authored for sim-experiment tests"
    );
    assert_eq!(manifest.provenance().license, "CC0-1.0");
}

#[test]
fn semantic_encoding_orders_canonically_and_excludes_receipt_fields() {
    let manifest = fixture_manifest(
        SplitRole::Tuning,
        vec![SeedPair::matched(14), SeedPair::matched(3)],
    );
    let semantic = manifest.semantic_json();
    let full = manifest.full_json();
    assert!(semantic.starts_with(
        "{\"schema\":\"simlib.experiment.manifest\",\"schema_version\":1,\"engine\":{\"name\":\"sim-fixture\",\"version\":\"1.0.0\"}"
    ));
    assert!(!semantic.contains("\"environment\""), "{semantic}");
    assert!(!semantic.contains("\"provenance\""), "{semantic}");
    assert!(full.contains("\"environment\":{\"target\":\"synthetic-local\""));
    assert!(full.contains(
        "\"provenance\":{\"origin\":\"synthetic fixture authored for sim-experiment tests\""
    ));
    assert_eq!(
        manifest.semantic_digest(),
        fnv1a64_digest(semantic.as_bytes())
    );
    assert_eq!(manifest.full_digest(), fnv1a64_digest(full.as_bytes()));
    assert_fixed_width_digest(manifest.semantic_digest());
    assert_fixed_width_digest(manifest.full_digest());
    assert_ne!(manifest.semantic_digest(), manifest.full_digest());
    // Seed pairs serialize in canonical order regardless of declaration order.
    let early = semantic.find("\"control_seed\":3").unwrap();
    let late = semantic.find("\"control_seed\":14").unwrap();
    assert!(early < late, "{semantic}");
    // Metrics serialize canonically by name even though declared score first.
    let latency = semantic.find("\"name\":\"latency\"").unwrap();
    let score = semantic.find("\"name\":\"score\"").unwrap();
    assert!(latency < score, "{semantic}");
    // Every numeric parameter is rendered with fixed precision.
    assert!(semantic.contains("\"confidence_level\":0.950000000"));
    assert!(semantic.contains("\"alpha\":0.050000000"));
    assert!(semantic.contains("\"min\":0.000000000,\"max\":100.000000000"));
}

#[test]
fn manifest_digest_is_permutation_invariant_but_sensitive_to_semantics() {
    let first = fixture_manifest(
        SplitRole::Tuning,
        vec![SeedPair::matched(14), SeedPair::matched(3)],
    );
    let mut reordered_spec = base_spec(
        SplitRole::Tuning,
        vec![SeedPair::matched(3), SeedPair::matched(14)],
    );
    reordered_spec.metrics.reverse();
    let reordered = ExperimentManifest::validate(reordered_spec).unwrap();
    assert_eq!(first.semantic_json(), reordered.semantic_json());
    assert_eq!(first.semantic_digest(), reordered.semantic_digest());
    assert_eq!(first.full_digest(), reordered.full_digest());

    let mut other_environment = base_spec(
        SplitRole::Tuning,
        vec![SeedPair::matched(14), SeedPair::matched(3)],
    );
    other_environment.environment.target = String::from("other-target");
    other_environment.provenance.license = String::from("MIT");
    let other_environment = ExperimentManifest::validate(other_environment).unwrap();
    assert_eq!(first.semantic_digest(), other_environment.semantic_digest());
    assert_ne!(first.full_digest(), other_environment.full_digest());

    let mut other_engine = base_spec(
        SplitRole::Tuning,
        vec![SeedPair::matched(14), SeedPair::matched(3)],
    );
    other_engine.engine.version = String::from("1.0.1");
    let other_engine = ExperimentManifest::validate(other_engine).unwrap();
    assert_ne!(first.semantic_digest(), other_engine.semantic_digest());
    assert_ne!(first.full_digest(), other_engine.full_digest());
}

#[test]
fn validation_rejects_duplicate_and_missing_seed_pairs() {
    let mut empty = base_spec(SplitRole::Tuning, Vec::new());
    assert_eq!(
        ExperimentManifest::validate(empty.clone()).unwrap_err(),
        ManifestError::EmptySeedPopulation
    );

    let duplicate_pair = vec![SeedPair::matched(5), SeedPair::matched(5)];
    empty.seed_population = duplicate_pair.clone();
    assert_eq!(
        ExperimentManifest::validate(empty.clone()).unwrap_err(),
        ManifestError::DuplicateSeedPair {
            pair: SeedPair::matched(5)
        }
    );

    empty.seed_population = vec![SeedPair::matched(5), SeedPair::independent(5, 6)];
    assert_eq!(
        ExperimentManifest::validate(empty.clone()).unwrap_err(),
        ManifestError::DuplicateSeedValue { seed: 5 }
    );

    empty.seed_population = vec![SeedPair::independent(5, 6), SeedPair::independent(7, 6)];
    assert_eq!(
        ExperimentManifest::validate(empty.clone()).unwrap_err(),
        ManifestError::DuplicateSeedValue { seed: 6 }
    );

    let mismatched = SeedPair {
        control_seed: 10,
        intervention_seed: 11,
        matching: SeedMatching::MatchedExogenous,
    };
    empty.seed_population = vec![mismatched];
    assert_eq!(
        ExperimentManifest::validate(empty).unwrap_err(),
        ManifestError::InvalidSeedMatching { pair: mismatched }
    );
}

#[test]
fn validation_rejects_invalid_metric_values() {
    let mut spec = base_spec(SplitRole::Tuning, vec![SeedPair::matched(1)]);
    spec.metrics = Vec::new();
    assert_eq!(
        ExperimentManifest::validate(spec.clone()).unwrap_err(),
        ManifestError::EmptyMetrics
    );

    let mut duplicate = base_spec(SplitRole::Tuning, vec![SeedPair::matched(1)]);
    duplicate.metrics.push(MetricSpec {
        name: String::from("score"),
        unit: String::from("points"),
        direction: MetricDirection::HigherIsBetter,
        valid_range: None,
    });
    assert_eq!(
        ExperimentManifest::validate(duplicate).unwrap_err(),
        ManifestError::DuplicateMetric {
            metric: String::from("score")
        }
    );

    let mut inverted = base_spec(SplitRole::Tuning, vec![SeedPair::matched(1)]);
    inverted.metrics[0].valid_range = Some(MetricRange {
        min: 10.0,
        max: 5.0,
    });
    assert_eq!(
        ExperimentManifest::validate(inverted).unwrap_err(),
        ManifestError::InvalidMetricRange {
            metric: String::from("score")
        }
    );

    let mut nonfinite_range = base_spec(SplitRole::Tuning, vec![SeedPair::matched(1)]);
    nonfinite_range.metrics[0].valid_range = Some(MetricRange {
        min: f64::NAN,
        max: 5.0,
    });
    assert_eq!(
        ExperimentManifest::validate(nonfinite_range).unwrap_err(),
        ManifestError::NonFiniteParameter {
            field: "metric.valid_range.min"
        }
    );

    let mut bad_name = base_spec(SplitRole::Tuning, vec![SeedPair::matched(1)]);
    bad_name.metrics[0].name = String::from("bad name");
    assert_eq!(
        ExperimentManifest::validate(bad_name).unwrap_err(),
        ManifestError::InvalidField {
            field: "metric.name",
            reason: "must not contain whitespace or control characters"
        }
    );

    let mut bad_unit = base_spec(SplitRole::Tuning, vec![SeedPair::matched(1)]);
    bad_unit.metrics[0].unit = String::from("\n");
    assert_eq!(
        ExperimentManifest::validate(bad_unit).unwrap_err(),
        ManifestError::InvalidField {
            field: "metric.unit",
            reason: "must not contain control characters"
        }
    );
}

#[test]
fn validation_rejects_nonfinite_inputs() {
    let cases: Vec<(ManifestSpec, ManifestError)> = vec![
        (
            {
                let mut spec = base_spec(SplitRole::Tuning, vec![SeedPair::matched(1)]);
                spec.uncertainty.confidence_level = f64::NAN;
                spec
            },
            ManifestError::NonFiniteParameter {
                field: "uncertainty.confidence_level",
            },
        ),
        (
            {
                let mut spec = base_spec(SplitRole::Tuning, vec![SeedPair::matched(1)]);
                spec.uncertainty.confidence_level = f64::INFINITY;
                spec
            },
            ManifestError::NonFiniteParameter {
                field: "uncertainty.confidence_level",
            },
        ),
        (
            {
                let mut spec = base_spec(SplitRole::Tuning, vec![SeedPair::matched(1)]);
                spec.decision_threshold.alpha = f64::NAN;
                spec
            },
            ManifestError::NonFiniteParameter {
                field: "decision_threshold.alpha",
            },
        ),
        (
            {
                let mut spec = base_spec(SplitRole::Tuning, vec![SeedPair::matched(1)]);
                spec.decision_threshold.practical_effect = f64::INFINITY;
                spec
            },
            ManifestError::NonFiniteParameter {
                field: "decision_threshold.practical_effect",
            },
        ),
        (
            {
                let mut spec = base_spec(SplitRole::Tuning, vec![SeedPair::matched(1)]);
                spec.decision_threshold.min_valid_pair_fraction = f64::NAN;
                spec
            },
            ManifestError::NonFiniteParameter {
                field: "decision_threshold.min_valid_pair_fraction",
            },
        ),
    ];
    for (spec, expected) in cases {
        assert_eq!(
            ExperimentManifest::validate(spec).unwrap_err(),
            expected,
            "unexpected error for {expected}"
        );
    }
}

#[test]
fn validation_rejects_budget_mismatch_and_zero_budgets() {
    let mut mismatch = base_spec(SplitRole::Tuning, vec![SeedPair::matched(1)]);
    mismatch.budgets.control.cpu_millis = 499;
    assert_eq!(
        ExperimentManifest::validate(mismatch).unwrap_err(),
        ManifestError::BudgetMismatch {
            intervention: ResourceBudget {
                cpu_millis: 500,
                actions: 1_000,
            },
            control: ResourceBudget {
                cpu_millis: 499,
                actions: 1_000,
            },
        }
    );

    let mut mismatch_actions = base_spec(SplitRole::Tuning, vec![SeedPair::matched(1)]);
    mismatch_actions.budgets.intervention.actions = 999;
    assert_eq!(
        ExperimentManifest::validate(mismatch_actions).unwrap_err(),
        ManifestError::BudgetMismatch {
            intervention: ResourceBudget {
                cpu_millis: 500,
                actions: 999,
            },
            control: ResourceBudget {
                cpu_millis: 500,
                actions: 1_000,
            },
        }
    );

    let mut zero_intervention = base_spec(SplitRole::Tuning, vec![SeedPair::matched(1)]);
    zero_intervention.budgets.intervention.actions = 0;
    zero_intervention.budgets.control.actions = 0;
    assert_eq!(
        ExperimentManifest::validate(zero_intervention).unwrap_err(),
        ManifestError::InvalidBudget {
            arm: "intervention"
        }
    );

    let mut zero_control = base_spec(SplitRole::Tuning, vec![SeedPair::matched(1)]);
    zero_control.budgets.control.cpu_millis = 0;
    assert_eq!(
        ExperimentManifest::validate(zero_control).unwrap_err(),
        ManifestError::InvalidBudget { arm: "control" }
    );
}

#[test]
fn validation_rejects_other_domain_violations() {
    let base = || base_spec(SplitRole::Tuning, vec![SeedPair::matched(1)]);

    let mut spec = base();
    spec.schema = String::from("other.schema");
    assert_eq!(
        ExperimentManifest::validate(spec).unwrap_err(),
        ManifestError::UnsupportedSchema {
            found: String::from("other.schema")
        }
    );

    let mut spec = base();
    spec.schema_version = 2;
    assert_eq!(
        ExperimentManifest::validate(spec).unwrap_err(),
        ManifestError::UnsupportedVersion { found: 2 }
    );

    let mut spec = base();
    spec.control.id = String::from("treatment");
    assert_eq!(
        ExperimentManifest::validate(spec).unwrap_err(),
        ManifestError::ArmsNotDistinct
    );

    let mut spec = base();
    spec.split.version = 0;
    assert_eq!(
        ExperimentManifest::validate(spec).unwrap_err(),
        ManifestError::InvalidField {
            field: "split.version",
            reason: "must be at least one"
        }
    );

    let mut spec = base();
    spec.rng_namespace.version = 0;
    assert_eq!(
        ExperimentManifest::validate(spec).unwrap_err(),
        ManifestError::InvalidField {
            field: "rng_namespace.version",
            reason: "must be at least one"
        }
    );

    let mut spec = base();
    spec.uncertainty = UncertaintyMethod {
        bootstrap_resamples: 0,
        ..spec.uncertainty
    };
    assert_eq!(
        ExperimentManifest::validate(spec).unwrap_err(),
        ManifestError::InvalidParameter {
            field: "uncertainty.bootstrap_resamples",
            reason: "must be at least one"
        }
    );

    let mut spec = base();
    spec.uncertainty.confidence_level = 1.0;
    assert_eq!(
        ExperimentManifest::validate(spec).unwrap_err(),
        ManifestError::InvalidParameter {
            field: "uncertainty.confidence_level",
            reason: "must be inside (0, 1)"
        }
    );

    let mut spec = base();
    spec.decision_threshold = DecisionThreshold {
        alpha: 0.0,
        ..spec.decision_threshold
    };
    assert_eq!(
        ExperimentManifest::validate(spec).unwrap_err(),
        ManifestError::InvalidParameter {
            field: "decision_threshold.alpha",
            reason: "must be inside (0, 1)"
        }
    );

    let mut spec = base();
    spec.decision_threshold.practical_effect = -0.5;
    assert_eq!(
        ExperimentManifest::validate(spec).unwrap_err(),
        ManifestError::InvalidParameter {
            field: "decision_threshold.practical_effect",
            reason: "must be nonnegative"
        }
    );

    let mut spec = base();
    spec.decision_threshold.min_valid_pair_fraction = 0.0;
    assert_eq!(
        ExperimentManifest::validate(spec).unwrap_err(),
        ManifestError::InvalidParameter {
            field: "decision_threshold.min_valid_pair_fraction",
            reason: "must be inside (0, 1]"
        }
    );

    let mut spec = base();
    spec.decision_threshold.min_valid_pair_fraction = 1.5;
    assert_eq!(
        ExperimentManifest::validate(spec).unwrap_err(),
        ManifestError::InvalidParameter {
            field: "decision_threshold.min_valid_pair_fraction",
            reason: "must be inside (0, 1]"
        }
    );

    let mut spec = base();
    spec.environment.offline = false;
    assert_eq!(
        ExperimentManifest::validate(spec).unwrap_err(),
        ManifestError::InvalidField {
            field: "environment.offline",
            reason: "must be true for deterministic offline experiments"
        }
    );

    let mut spec = base();
    spec.stopping_rule = StoppingRule::FixedHorizon { steps: 0 };
    assert_eq!(
        ExperimentManifest::validate(spec).unwrap_err(),
        ManifestError::InvalidParameter {
            field: "stopping_rule.steps",
            reason: "must be positive"
        }
    );

    let mut spec = base();
    spec.fidelity = Fidelity::Approximate {
        profile: String::new(),
    };
    assert_eq!(
        ExperimentManifest::validate(spec).unwrap_err(),
        ManifestError::InvalidField {
            field: "fidelity.profile",
            reason: "must not be empty"
        }
    );

    let mut spec = base();
    spec.initial_checkpoint_digest = Digest {
        algorithm: String::from("fnv1a64"),
        value: String::from("ABCD"),
    };
    assert_eq!(
        ExperimentManifest::validate(spec).unwrap_err(),
        ManifestError::InvalidDigest {
            field: "initial_checkpoint_digest",
            reason: "digest value must be lowercase hexadecimal"
        }
    );

    let mut spec = base();
    spec.initial_content_digest = Digest {
        algorithm: String::from("fnv1a64"),
        value: String::from("abc"),
    };
    assert_eq!(
        ExperimentManifest::validate(spec).unwrap_err(),
        ManifestError::InvalidDigest {
            field: "initial_content_digest",
            reason: "digest value must have even length"
        }
    );

    let mut spec = base();
    spec.engine.name = String::from(" sim-fixture");
    assert_eq!(
        ExperimentManifest::validate(spec).unwrap_err(),
        ManifestError::InvalidField {
            field: "engine.name",
            reason: "must not contain whitespace or control characters"
        }
    );

    let mut spec = base();
    spec.intervention.description = String::new();
    assert_eq!(
        ExperimentManifest::validate(spec).unwrap_err(),
        ManifestError::InvalidField {
            field: "intervention.description",
            reason: "must not be empty"
        }
    );

    let mut spec = base();
    spec.provenance.origin = String::from("line\nbreak");
    assert_eq!(
        ExperimentManifest::validate(spec).unwrap_err(),
        ManifestError::InvalidField {
            field: "provenance.origin",
            reason: "must not contain control characters"
        }
    );

    let mut spec = base();
    spec.environment.toolchain = String::new();
    assert_eq!(
        ExperimentManifest::validate(spec).unwrap_err(),
        ManifestError::InvalidField {
            field: "environment.toolchain",
            reason: "must not be empty"
        }
    );
}

#[test]
fn approximate_fidelity_and_fixed_horizon_encode_explicitly() {
    let mut spec = base_spec(SplitRole::Holdout, vec![SeedPair::matched(2)]);
    spec.fidelity = Fidelity::Approximate {
        profile: String::from("fast-path"),
    };
    spec.stopping_rule = StoppingRule::FixedHorizon { steps: 250 };
    let manifest = ExperimentManifest::validate(spec).unwrap();
    assert_eq!(
        manifest.fidelity(),
        &Fidelity::Approximate {
            profile: String::from("fast-path")
        }
    );
    assert_eq!(manifest.fidelity().kind_str(), "approximate");
    assert_eq!(manifest.fidelity().profile(), Some("fast-path"));
    assert_eq!(manifest.stopping_rule().steps(), Some(250));
    assert!(
        manifest
            .semantic_json()
            .contains("\"fidelity\":{\"kind\":\"approximate\",\"profile\":\"fast-path\"}")
    );
    assert!(
        manifest
            .semantic_json()
            .contains("\"stopping_rule\":{\"kind\":\"fixed_horizon\",\"steps\":250}")
    );
}

#[test]
fn metric_direction_and_budget_checks_are_deterministic() {
    assert_eq!(MetricDirection::HigherIsBetter.orient(2.5), 2.5);
    assert_eq!(MetricDirection::LowerIsBetter.orient(2.5), -2.5);
    assert_eq!(
        MetricDirection::LowerIsBetter.orient_interval(2.0, 5.0),
        (-5.0, -2.0)
    );
    assert_eq!(
        MetricDirection::HigherIsBetter.orient_interval(-2.0, 5.0),
        (-2.0, 5.0)
    );

    let budget = ResourceBudget {
        cpu_millis: 100,
        actions: 20,
    };
    assert_eq!(
        budget.validate_usage(ResourceUsage {
            cpu_millis: 100,
            actions: 20,
        }),
        Ok(())
    );
    let over_cpu = budget
        .validate_usage(ResourceUsage {
            cpu_millis: 101,
            actions: 21,
        })
        .unwrap_err();
    assert_eq!(over_cpu.resource, ResourceKind::CpuMillis);
    assert_eq!((over_cpu.used, over_cpu.limit), (101, 100));
    let over_actions = budget
        .validate_usage(ResourceUsage {
            cpu_millis: 100,
            actions: 21,
        })
        .unwrap_err();
    assert_eq!(over_actions.resource, ResourceKind::Actions);
    assert_eq!((over_actions.used, over_actions.limit), (21, 20));

    // Budgets are part of the manifest identity.
    let mut distinct = base_spec(SplitRole::Tuning, vec![SeedPair::matched(1)]);
    distinct.budgets = ArmBudgets {
        intervention: ResourceBudget {
            cpu_millis: 501,
            actions: 1_000,
        },
        control: ResourceBudget {
            cpu_millis: 501,
            actions: 1_000,
        },
    };
    distinct.intervention = Arm {
        id: String::from("treatment"),
        description: String::from("Synthetic intervention arm"),
    };
    let baseline = fixture_manifest(SplitRole::Tuning, vec![SeedPair::matched(1)]);
    let distinct = ExperimentManifest::validate(distinct).unwrap();
    assert_ne!(baseline.semantic_digest(), distinct.semantic_digest());
}
