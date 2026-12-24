//! Synthetic end-to-end fidelity study: faithful and misleading candidates,
//! certificate issuance, invalidation, reference fallback and split rules.

mod common;

use common::*;
use sim_evidence::model::{RuleId, SourceClass, ValidationStatus};
use sim_evidence::qualify::QualificationPolicy;
use sim_experiment::manifest::{EngineIdentity, MetricDirection, RulesetIdentity, SplitRole};
use sim_fidelity::{
    ArmObservation, Certificate, CertificateKey, CertificateRegistry, Decision, EvaluationTarget,
    FidelityError, FidelitySelection, Horizon, InvalidationReason, MetricClass, MetricIdentity,
    PromotionOutcome, PromotionPolicy, ReferenceFallbackReason, RejectionReason, SCHEMA_VERSION,
    ScenarioPopulation, SelectionError, SplitBinding, SplitIdentity, evaluate, evidence_policy,
};

fn silent_weights_policy() -> PromotionPolicy {
    PromotionPolicy::new(thresholds()).expect("thresholds are valid")
}

fn promoted_certificate() -> Certificate {
    let policy = silent_weights_policy();
    let key = production_key();
    let split = catalog();
    let evaluation = evaluate(
        &EvaluationTarget {
            metric: metric(),
            horizon: horizon(),
        },
        &qualification_faithful(),
        &weights(),
    )
    .expect("faithful evaluation succeeds");
    let outcome = policy
        .assess(
            &key,
            &SplitBinding::new(&split, SplitRole::Qualification),
            &evaluation,
        )
        .expect("assessment succeeds");
    outcome
        .into_certificate()
        .expect("faithful candidate is promoted")
}

#[test]
fn faithful_cheap_candidate_is_promoted_and_certified() {
    let policy = silent_weights_policy();
    let key = production_key();
    let split = catalog();
    let target = EvaluationTarget {
        metric: metric(),
        horizon: horizon(),
    };
    let evaluation = evaluate(&target, &qualification_faithful(), &weights())
        .expect("faithful evaluation succeeds");

    assert_eq!(evaluation.declared_pairs, 8);
    assert_eq!(evaluation.usable_pairs, 8);
    assert_eq!(evaluation.missing_total(), 0);
    approx(evaluation.missing_fraction, 0.0);
    approx(evaluation.mean_reference, 12.8125);
    approx(evaluation.mean_candidate, 12.684375);
    approx(evaluation.mean_difference, -0.128125);
    approx(evaluation.mean_absolute_error, 0.128125);
    approx(evaluation.reference_sd, (21.46875_f64 / 7.0).sqrt());
    approx(
        evaluation.effect_size_error,
        0.128125 / (21.46875_f64 / 7.0).sqrt(),
    );
    approx(evaluation.sign_agreement_rate, 1.0);
    assert_eq!(evaluation.decision.true_accept, 4);
    assert_eq!(evaluation.decision.true_reject, 4);
    assert_eq!(evaluation.decision.false_accept, 0);
    assert_eq!(evaluation.decision.false_reject, 0);
    assert_eq!(evaluation.decision.agreement_rate, 1.0);
    assert_eq!(evaluation.decision.false_acceptance_rate, Some(0.0));
    assert_eq!(evaluation.decision.false_rejection_rate, Some(0.0));
    assert_eq!(evaluation.interval.covered, 8);
    assert_eq!(evaluation.interval.declared, 8);
    assert_eq!(evaluation.interval.missing, 0);
    assert_eq!(evaluation.interval.rate, Some(1.0));
    assert_eq!(
        evaluation.cost.reference,
        sim_experiment::manifest::ResourceUsage {
            cpu_millis: 800,
            actions: 80,
        }
    );
    assert_eq!(
        evaluation.cost.candidate,
        sim_experiment::manifest::ResourceUsage {
            cpu_millis: 160,
            actions: 16,
        }
    );
    assert_eq!(evaluation.cost.cpu_ratio, Some(0.2));
    assert_eq!(evaluation.cost.action_ratio, Some(0.2));
    approx(evaluation.utility.reference, 8.0);
    approx(evaluation.utility.candidate, 8.0);
    approx(evaluation.utility.ratio, 1.0);
    assert_eq!(
        evaluation.units(),
        split.pairs_for(SplitRole::Qualification)
    );

    let outcome = policy
        .assess(
            &key,
            &SplitBinding::new(&split, SplitRole::Qualification),
            &evaluation,
        )
        .expect("assessment succeeds");
    assert!(outcome.is_promoted());
    assert!(outcome.reasons().is_empty());
    let certificate = outcome.certificate().expect("certificate issued");
    assert_eq!(certificate.schema(), "simlib.fidelity.certificate");
    assert_eq!(certificate.schema_version(), SCHEMA_VERSION);
    assert_eq!(certificate.key(), &key);
    assert_eq!(certificate.thresholds(), &thresholds());
    assert_eq!(certificate.split_role(), SplitRole::Qualification);
    assert_eq!(certificate.source_class(), SourceClass::Synthetic);
    assert_eq!(certificate.summary().declared_pairs, 8);
    assert_eq!(certificate.summary().usable_pairs, 8);
    assert_eq!(
        certificate.summary().missing_fraction,
        evaluation.missing_fraction
    );
    assert_eq!(
        certificate.summary().effect_size_error,
        evaluation.effect_size_error
    );
    assert_eq!(
        certificate.summary().sign_agreement_rate,
        evaluation.sign_agreement_rate
    );
    assert_eq!(
        certificate.summary().false_acceptance_rate,
        evaluation.decision.false_acceptance_rate.expect("observed")
    );
    assert_eq!(
        certificate.summary().false_rejection_rate,
        evaluation.decision.false_rejection_rate.expect("observed")
    );
    assert_eq!(
        certificate.summary().interval_coverage_rate,
        evaluation.interval.rate.expect("observed")
    );
    assert_eq!(
        certificate.summary().decision_utility_ratio,
        evaluation.utility.ratio
    );
    assert_eq!(
        certificate.summary().cpu_cost_ratio,
        evaluation.cost.cpu_ratio.expect("observed")
    );
    assert_eq!(
        certificate.summary().action_cost_ratio,
        evaluation.cost.action_ratio.expect("observed")
    );
    assert!(certificate.digest().starts_with("fnv1a64:"));
    assert_eq!(certificate.digest().len(), "fnv1a64:".len() + 16);
    certificate
        .verify(&key, &thresholds())
        .expect("certificate verifies against its own key and thresholds");

    // A second identical assessment is deterministic: same digest.
    let again = policy
        .assess(
            &key,
            &SplitBinding::new(&split, SplitRole::Qualification),
            &evaluation,
        )
        .expect("assessment succeeds");
    assert_eq!(
        again.certificate().expect("certificate").digest(),
        certificate.digest()
    );
}

#[test]
fn registry_selects_current_certificate_for_certified_metric() {
    let certificate = promoted_certificate();
    let mut registry = CertificateRegistry::new();
    assert!(registry.is_empty());
    registry.insert(certificate.clone());
    assert_eq!(registry.len(), 1);

    let key = production_key();
    let selection = registry.select(&key, &thresholds());
    assert!(selection.is_certified());
    assert!(selection.reason().is_none());
    assert_eq!(
        selection.certificate().expect("certified").digest(),
        certificate.digest()
    );
    let required = registry
        .require(&key, &thresholds())
        .expect("certificate is current");
    assert_eq!(required.digest(), certificate.digest());
}

#[test]
fn misleading_cheap_candidate_is_rejected_with_exact_reasons() {
    let policy = silent_weights_policy();
    let key = production_key();
    let split = catalog();
    let target = EvaluationTarget {
        metric: metric(),
        horizon: horizon(),
    };
    let evaluation = evaluate(&target, &qualification_misleading(), &weights())
        .expect("misleading evaluation succeeds");

    assert_eq!(evaluation.decision.true_accept, 4);
    assert_eq!(evaluation.decision.true_reject, 0);
    assert_eq!(evaluation.decision.false_accept, 4);
    assert_eq!(evaluation.decision.false_reject, 0);
    assert_eq!(evaluation.decision.agreement_rate, 0.5);
    assert_eq!(evaluation.decision.false_acceptance_rate, Some(1.0));
    assert_eq!(evaluation.decision.false_rejection_rate, Some(0.0));
    assert_eq!(evaluation.interval.covered, 1);
    assert_eq!(evaluation.interval.declared, 8);
    assert_eq!(evaluation.interval.rate, Some(0.125));
    approx(
        evaluation.effect_size_error,
        (15.0 - 12.8125) / (21.46875_f64 / 7.0).sqrt(),
    );
    approx(evaluation.utility.reference, 8.0);
    approx(evaluation.utility.candidate, -16.0);
    approx(evaluation.utility.ratio, -2.0);
    assert_eq!(evaluation.cost.cpu_ratio, Some(0.1));
    assert_eq!(evaluation.cost.action_ratio, Some(0.1));

    let outcome = policy
        .assess(
            &key,
            &SplitBinding::new(&split, SplitRole::Qualification),
            &evaluation,
        )
        .expect("assessment succeeds");
    assert!(!outcome.is_promoted());
    assert!(outcome.certificate().is_none());
    let expected = vec![
        RejectionReason::EffectSizeErrorTooLarge {
            observed: evaluation.effect_size_error,
            limit: thresholds().max_effect_size_error,
        },
        RejectionReason::FalseAcceptanceRateTooHigh {
            observed: 1.0,
            limit: thresholds().max_false_acceptance_rate,
        },
        RejectionReason::IntervalCoverageTooLow {
            observed: 0.125,
            limit: thresholds().min_interval_coverage,
        },
        RejectionReason::DecisionUtilityTooLow {
            observed: evaluation.utility.ratio,
            limit: thresholds().min_decision_utility_ratio,
        },
    ];
    assert_eq!(outcome.reasons(), expected.as_slice());
    assert!(outcome.into_certificate().is_none());
}

#[test]
fn changed_ruleset_invalidates_certificate_and_forces_reference() {
    let certificate = promoted_certificate();
    let mut changed = production_key();
    changed.ruleset = RulesetIdentity {
        name: String::from("synthetic-rules"),
        version: String::from("1.1"),
    };
    let expected = InvalidationReason::RulesetChanged {
        certified: String::from("synthetic-rules:1.0"),
        current: String::from("synthetic-rules:1.1"),
    };
    assert_eq!(
        certificate.verify(&changed, &thresholds()),
        Err(expected.clone())
    );

    let mut registry = CertificateRegistry::new();
    registry.insert(certificate);
    let selection = registry.select(&changed, &thresholds());
    assert!(!selection.is_certified());
    assert!(selection.certificate().is_none());
    assert_eq!(
        selection.reason(),
        Some(&ReferenceFallbackReason::StaleCertificate {
            invalidation: expected.clone(),
        })
    );
    assert_eq!(
        registry
            .require(&changed, &thresholds())
            .map(|c| c.digest().to_owned()),
        Err(SelectionError::StaleCertificate(expected))
    );
}

#[test]
fn every_keyed_identity_change_invalidates_certificate() {
    let certificate = promoted_certificate();
    let base = production_key();

    let mut engine_changed = base.clone();
    engine_changed.engine = EngineIdentity {
        name: String::from("synthetic-engine"),
        version: String::from("1.1"),
    };
    let mut ruleset_changed = base.clone();
    ruleset_changed.ruleset = RulesetIdentity {
        name: String::from("synthetic-rules"),
        version: String::from("1.1"),
    };
    let mut profile_changed = base.clone();
    profile_changed.profile = screening_profile();
    let mut population_changed = base.clone();
    population_changed.scenario_population =
        ScenarioPopulation::new("other-scenarios").expect("valid token");
    let mut horizon_changed = base.clone();
    horizon_changed.horizon = Horizon::new(50).expect("positive horizon");
    let mut metric_name_changed = base.clone();
    metric_name_changed.metric = MetricIdentity::new(
        "throughput-gap",
        MetricClass::DecisionSupport,
        MetricDirection::LowerIsBetter,
    )
    .expect("valid metric");
    let mut metric_class_changed = base.clone();
    metric_class_changed.metric.class = MetricClass::CriticalInvariant;
    let mut metric_direction_changed = base.clone();
    metric_direction_changed.metric.direction = MetricDirection::HigherIsBetter;
    let mut intervention_changed = base.clone();
    intervention_changed.intervention_class =
        sim_fidelity::InterventionClass::new("other-change").expect("valid token");
    let mut split_changed = base.clone();
    split_changed.split = SplitIdentity::new("synthetic-split", 3).expect("valid split");

    let cases: Vec<(CertificateKey, InvalidationReason)> = vec![
        (
            engine_changed,
            InvalidationReason::EngineChanged {
                certified: String::from("synthetic-engine:1.0"),
                current: String::from("synthetic-engine:1.1"),
            },
        ),
        (
            ruleset_changed,
            InvalidationReason::RulesetChanged {
                certified: String::from("synthetic-rules:1.0"),
                current: String::from("synthetic-rules:1.1"),
            },
        ),
        (
            profile_changed,
            InvalidationReason::ProfileChanged {
                certified: String::from("production-adaptive:adaptive-resolution"),
                current: String::from("development-screening:dev-screen"),
            },
        ),
        (
            population_changed,
            InvalidationReason::ScenarioPopulationChanged {
                certified: String::from("synthetic-scenarios"),
                current: String::from("other-scenarios"),
            },
        ),
        (
            horizon_changed,
            InvalidationReason::HorizonChanged {
                certified: horizon(),
                current: Horizon::new(50).expect("positive horizon"),
            },
        ),
        (
            metric_class_changed,
            InvalidationReason::MetricClassChanged {
                certified: MetricClass::DecisionSupport,
                current: MetricClass::CriticalInvariant,
            },
        ),
        (
            metric_direction_changed,
            InvalidationReason::MetricDirectionChanged {
                certified: MetricDirection::LowerIsBetter,
                current: MetricDirection::HigherIsBetter,
            },
        ),
        (
            intervention_changed,
            InvalidationReason::InterventionClassChanged {
                certified: String::from("policy-change"),
                current: String::from("other-change"),
            },
        ),
        (
            split_changed,
            InvalidationReason::SplitChanged {
                certified: String::from("synthetic-split@v2"),
                current: String::from("synthetic-split@v3"),
            },
        ),
    ];

    let mut registry = CertificateRegistry::new();
    registry.insert(certificate.clone());
    for (changed_key, expected) in cases {
        assert_eq!(
            certificate.verify(&changed_key, &thresholds()),
            Err(expected.clone()),
            "verify must reject {expected:?}"
        );
        let selection = registry.select(&changed_key, &thresholds());
        assert!(!selection.is_certified());
        assert_eq!(
            selection.reason(),
            Some(&ReferenceFallbackReason::StaleCertificate {
                invalidation: expected.clone(),
            })
        );
        assert_eq!(
            registry
                .require(&changed_key, &thresholds())
                .map(|c| c.digest().to_owned()),
            Err(SelectionError::StaleCertificate(expected))
        );
    }

    // A different metric name is an unknown metric to the registry (there is
    // no certificate for it), while direct verification reports the exact
    // metric change. Both paths fall back to the reference.
    let expected_metric_change = InvalidationReason::MetricChanged {
        certified: String::from("latency-gap"),
        current: String::from("throughput-gap"),
    };
    assert_eq!(
        certificate.verify(&metric_name_changed, &thresholds()),
        Err(expected_metric_change)
    );
    let selection = registry.select(&metric_name_changed, &thresholds());
    assert!(!selection.is_certified());
    assert_eq!(
        selection.reason(),
        Some(&ReferenceFallbackReason::UncertifiedMetric {
            metric: String::from("throughput-gap"),
        })
    );
    assert_eq!(
        registry
            .require(&metric_name_changed, &thresholds())
            .map(|c| c.digest().to_owned()),
        Err(SelectionError::UncertifiedMetric {
            metric: String::from("throughput-gap"),
        })
    );
}

#[test]
fn changed_thresholds_invalidate_certificate() {
    let certificate = promoted_certificate();
    let key = production_key();

    let mut changed = thresholds();
    changed.max_effect_size_error = 0.26;
    let expected = InvalidationReason::ThresholdsChanged {
        field: "max_effect_size_error",
    };
    assert_eq!(certificate.verify(&key, &changed), Err(expected.clone()));

    let mut registry = CertificateRegistry::new();
    registry.insert(certificate.clone());
    assert_eq!(
        registry
            .require(&key, &changed)
            .map(|c| c.digest().to_owned()),
        Err(SelectionError::StaleCertificate(expected))
    );

    let mut changed_weight = thresholds();
    changed_weight.utility.false_accept = -4.0;
    assert_eq!(
        certificate.verify(&key, &changed_weight),
        Err(InvalidationReason::ThresholdsChanged {
            field: "utility.false_accept",
        })
    );

    // Identical thresholds still verify.
    assert_eq!(certificate.verify(&key, &thresholds()), Ok(()));
}

#[test]
fn metric_class_or_direction_change_never_upgrades_a_certificate() {
    let certificate = promoted_certificate();
    let mut registry = CertificateRegistry::new();
    registry.insert(certificate);
    let mut changed = production_key();
    changed.metric.class = MetricClass::CriticalInvariant;
    let selection = registry.select(&changed, &thresholds());
    assert!(!selection.is_certified());
    match selection.reason() {
        Some(ReferenceFallbackReason::StaleCertificate {
            invalidation: InvalidationReason::MetricClassChanged { .. },
        }) => {}
        other => panic!("expected stale metric-class invalidation, found {other:?}"),
    }
}

#[test]
fn uncertified_metric_is_forced_to_reference() {
    let mut registry = CertificateRegistry::new();
    registry.insert(promoted_certificate());

    let mut unknown_metric = production_key();
    unknown_metric.metric = MetricIdentity::new(
        "throughput-gap",
        MetricClass::DecisionSupport,
        MetricDirection::LowerIsBetter,
    )
    .expect("valid metric");
    let selection = registry.select(&unknown_metric, &thresholds());
    assert!(!selection.is_certified());
    assert!(selection.certificate().is_none());
    assert_eq!(
        selection.reason(),
        Some(&ReferenceFallbackReason::UncertifiedMetric {
            metric: String::from("throughput-gap"),
        })
    );
    assert_eq!(
        registry
            .require(&unknown_metric, &thresholds())
            .map(|c| c.digest().to_owned()),
        Err(SelectionError::UncertifiedMetric {
            metric: String::from("throughput-gap"),
        })
    );

    // An empty registry also forces the reference path explicitly.
    let empty = CertificateRegistry::new();
    let known_key = production_key();
    let selection = empty.select(&known_key, &thresholds());
    assert_eq!(
        selection.reason(),
        Some(&ReferenceFallbackReason::UncertifiedMetric {
            metric: String::from("latency-gap"),
        })
    );
    match selection {
        FidelitySelection::ReferenceFallback { .. } => {}
        FidelitySelection::Certified(_) => panic!("empty registry must not certify"),
    }
}

#[test]
fn registry_prefers_a_current_certificate_over_a_stale_one() {
    let policy = silent_weights_policy();
    let split = catalog();
    let evaluation = evaluate(
        &EvaluationTarget {
            metric: metric(),
            horizon: horizon(),
        },
        &qualification_faithful(),
        &weights(),
    )
    .expect("faithful evaluation succeeds");

    let stale_key = production_key();
    let stale = policy
        .assess(
            &stale_key,
            &SplitBinding::new(&split, SplitRole::Qualification),
            &evaluation,
        )
        .expect("assessment succeeds")
        .into_certificate()
        .expect("promoted");

    let mut current_key = production_key();
    current_key.ruleset = RulesetIdentity {
        name: String::from("synthetic-rules"),
        version: String::from("1.1"),
    };
    let current = policy
        .assess(
            &current_key,
            &SplitBinding::new(&split, SplitRole::Qualification),
            &evaluation,
        )
        .expect("assessment succeeds")
        .into_certificate()
        .expect("promoted");

    let mut registry = CertificateRegistry::new();
    registry.insert(current.clone());
    registry.insert(stale.clone());
    assert_eq!(registry.len(), 2);
    assert_eq!(
        registry
            .require(&current_key, &thresholds())
            .expect("current certificate applies")
            .digest(),
        current.digest()
    );
    // The registry holds certificates for two rulesets; the current key
    // selects the current certificate.
    let selected = registry.select(&current_key, &thresholds());
    assert_eq!(
        selected.certificate().map(|c| c.digest().to_owned()),
        Some(current.digest().to_owned())
    );
    // Selection is exact-key: the certificate issued for the old ruleset is
    // still the one that applies when the old ruleset is the current key.
    let old = registry.select(&stale_key, &thresholds());
    assert_eq!(
        old.certificate().map(|c| c.digest().to_owned()),
        Some(stale.digest().to_owned())
    );
    // With the current key active and only the stale certificate present, the
    // stale certificate is rejected explicitly and the reference is selected.
    let mut old_only = CertificateRegistry::new();
    old_only.insert(stale);
    let fallback = old_only.select(&current_key, &thresholds());
    assert!(!fallback.is_certified());
    match fallback.reason() {
        Some(ReferenceFallbackReason::StaleCertificate {
            invalidation: InvalidationReason::RulesetChanged { .. },
        }) => {}
        other => panic!("expected ruleset invalidation, found {other:?}"),
    }
    assert!(matches!(
        old_only.require(&current_key, &thresholds()),
        Err(SelectionError::StaleCertificate(
            InvalidationReason::RulesetChanged { .. }
        ))
    ));
}

#[test]
fn registry_orders_certificates_by_metric_name() {
    let policy = silent_weights_policy();
    let split = catalog();

    let beta_metric = MetricIdentity::new(
        "beta-gap",
        MetricClass::DecisionSupport,
        MetricDirection::LowerIsBetter,
    )
    .expect("valid metric");
    let alpha_metric = MetricIdentity::new(
        "alpha-gap",
        MetricClass::DecisionSupport,
        MetricDirection::LowerIsBetter,
    )
    .expect("valid metric");

    let make = |metric: MetricIdentity| -> Certificate {
        let key = key_for(production_profile(), metric, horizon(), &split);
        let beta_target = EvaluationTarget {
            metric: key.metric.clone(),
            horizon: horizon(),
        };
        let evaluation = evaluate(&beta_target, &qualification_faithful(), &weights())
            .expect("faithful evaluation succeeds");
        policy
            .assess(
                &key,
                &SplitBinding::new(&split, SplitRole::Qualification),
                &evaluation,
            )
            .expect("assessment succeeds")
            .into_certificate()
            .expect("promoted")
    };
    let beta = make(beta_metric);
    let alpha = make(alpha_metric);

    let mut registry = CertificateRegistry::new();
    registry.insert(beta);
    registry.insert(alpha);
    let names: Vec<&str> = registry
        .certificates()
        .iter()
        .map(|certificate| certificate.key().metric.name.as_str())
        .collect();
    assert_eq!(names, vec!["alpha-gap", "beta-gap"]);
}

#[test]
fn development_screening_is_tuning_only_and_never_production_resolution() {
    let policy = silent_weights_policy();
    let split = catalog();
    let screening_key = screening_key();
    let evaluation = evaluate(
        &EvaluationTarget {
            metric: metric(),
            horizon: horizon(),
        },
        &tuning_faithful(),
        &weights(),
    )
    .expect("tuning evaluation succeeds");
    let outcome = policy
        .assess(
            &screening_key,
            &SplitBinding::new(&split, SplitRole::Tuning),
            &evaluation,
        )
        .expect("assessment succeeds");
    let certificate = outcome.into_certificate().expect("screening passes");
    assert_eq!(certificate.split_role(), SplitRole::Tuning);
    assert_eq!(
        certificate.key().profile.kind(),
        sim_fidelity::ProfileKind::DevelopmentScreening
    );

    // A screening certificate never applies to the production profile.
    let mut registry = CertificateRegistry::new();
    registry.insert(certificate);
    let production_selection = registry.select(&production_key(), &thresholds());
    assert!(!production_selection.is_certified());
    match production_selection.reason() {
        Some(ReferenceFallbackReason::StaleCertificate {
            invalidation: InvalidationReason::ProfileChanged { .. },
        }) => {}
        other => panic!("expected profile invalidation, found {other:?}"),
    }
}

#[test]
fn screening_profile_is_rejected_outside_tuning_role() {
    let policy = silent_weights_policy();
    let split = catalog();
    let key = screening_key();
    let qualification_evaluation = evaluate(
        &EvaluationTarget {
            metric: metric(),
            horizon: horizon(),
        },
        &qualification_faithful(),
        &weights(),
    )
    .expect("evaluation succeeds");

    assert_eq!(
        policy.assess(
            &key,
            &SplitBinding::new(&split, SplitRole::Qualification),
            &qualification_evaluation
        ),
        Err(FidelityError::SplitRoleMismatch {
            profile: sim_fidelity::ProfileKind::DevelopmentScreening,
            required: SplitRole::Tuning,
            found: SplitRole::Qualification,
        })
    );

    // Holdout binding fails closed before any threshold check.
    let holdout_evaluation = evaluate(
        &EvaluationTarget {
            metric: metric(),
            horizon: horizon(),
        },
        &holdout_faithful(),
        &weights(),
    )
    .expect("evaluation succeeds");
    assert_eq!(
        policy.assess(
            &key,
            &SplitBinding::new(&split, SplitRole::Holdout),
            &holdout_evaluation
        ),
        Err(FidelityError::HoldoutTuningViolation { pair: pair(201) })
    );
}

#[test]
fn tuning_evaluation_with_holdout_seeds_is_a_holdout_tuning_violation() {
    let policy = silent_weights_policy();
    let split = catalog();
    let key = screening_key();
    let mut seeds = pairs(&TUNING_SEEDS);
    seeds.extend(pairs(&HOLDOUT_SEEDS[..2]));
    let values = [10.0, 12.0, 14.0, 11.0, 10.0, 12.0];
    let records = faithful_records(&seeds, &values);
    let evaluation = evaluate(
        &EvaluationTarget {
            metric: metric(),
            horizon: horizon(),
        },
        &records,
        &weights(),
    )
    .expect("evaluation succeeds");
    assert_eq!(
        policy.assess(
            &key,
            &SplitBinding::new(&split, SplitRole::Tuning),
            &evaluation
        ),
        Err(FidelityError::HoldoutTuningViolation { pair: pair(201) })
    );
}

#[test]
fn production_profile_requires_the_qualification_split() {
    let policy = silent_weights_policy();
    let split = catalog();
    let key = production_key();
    let tuning_evaluation = evaluate(
        &EvaluationTarget {
            metric: metric(),
            horizon: horizon(),
        },
        &tuning_faithful(),
        &weights(),
    )
    .expect("evaluation succeeds");

    assert_eq!(
        policy.assess(
            &key,
            &SplitBinding::new(&split, SplitRole::Tuning),
            &tuning_evaluation
        ),
        Err(FidelityError::SplitRoleMismatch {
            profile: sim_fidelity::ProfileKind::ProductionAdaptive,
            required: SplitRole::Qualification,
            found: SplitRole::Tuning,
        })
    );

    let holdout_evaluation = evaluate(
        &EvaluationTarget {
            metric: metric(),
            horizon: horizon(),
        },
        &holdout_faithful(),
        &weights(),
    )
    .expect("evaluation succeeds");
    assert_eq!(
        policy.assess(
            &key,
            &SplitBinding::new(&split, SplitRole::Holdout),
            &holdout_evaluation
        ),
        Err(FidelityError::SplitRoleMismatch {
            profile: sim_fidelity::ProfileKind::ProductionAdaptive,
            required: SplitRole::Qualification,
            found: SplitRole::Holdout,
        })
    );

    // Tuning units supplied to a qualification binding are a population
    // mismatch, not a license to qualify on tuning seeds.
    assert_eq!(
        policy.assess(
            &key,
            &SplitBinding::new(&split, SplitRole::Qualification),
            &tuning_evaluation
        ),
        Err(FidelityError::SplitPopulationMismatch {
            role: SplitRole::Qualification,
            declared: 8,
            supplied: 4,
            missing: 8,
            unexpected: 4,
        })
    );
}

#[test]
fn split_identity_and_target_mismatches_fail_closed() {
    let policy = silent_weights_policy();
    let split = catalog();
    let evaluation = evaluate(
        &EvaluationTarget {
            metric: metric(),
            horizon: horizon(),
        },
        &qualification_faithful(),
        &weights(),
    )
    .expect("evaluation succeeds");

    let mut wrong_split = production_key();
    wrong_split.split = SplitIdentity::new("synthetic-split", 3).expect("valid split");
    assert_eq!(
        policy.assess(
            &wrong_split,
            &SplitBinding::new(&split, SplitRole::Qualification),
            &evaluation
        ),
        Err(FidelityError::SplitIdentityMismatch {
            key: SplitIdentity::new("synthetic-split", 3).expect("valid split"),
            catalog: split_identity(&split),
        })
    );

    let key = production_key();
    let wrong_horizon = EvaluationTarget {
        metric: metric(),
        horizon: Horizon::new(50).expect("positive horizon"),
    };
    let wrong_target_eval = evaluate(&wrong_horizon, &qualification_faithful(), &weights())
        .expect("evaluation succeeds");
    assert_eq!(
        policy.assess(
            &key,
            &SplitBinding::new(&split, SplitRole::Qualification),
            &wrong_target_eval
        ),
        Err(FidelityError::EvaluationTargetMismatch {
            expected: key.target(),
            found: wrong_horizon,
        })
    );
}

#[test]
fn split_population_mismatch_counts_missing_and_unexpected_pairs() {
    let policy = silent_weights_policy();
    let split = catalog();
    let key = production_key();

    // Missing the last declared qualification pair.
    let mut short_seeds = pairs(&QUALIFICATION_SEEDS);
    short_seeds.pop();
    let short_values = &QUALIFICATION_REFERENCE[..7];
    let short_records = faithful_records(&short_seeds, short_values);
    let short_eval = evaluate(
        &EvaluationTarget {
            metric: metric(),
            horizon: horizon(),
        },
        &short_records,
        &weights(),
    )
    .expect("evaluation succeeds");
    assert_eq!(
        policy.assess(
            &key,
            &SplitBinding::new(&split, SplitRole::Qualification),
            &short_eval
        ),
        Err(FidelityError::SplitPopulationMismatch {
            role: SplitRole::Qualification,
            declared: 8,
            supplied: 7,
            missing: 1,
            unexpected: 0,
        })
    );

    // Swapping in a tuning pair: one missing qualification pair and one
    // unexpected foreign pair.
    let mut foreign_seeds = pairs(&QUALIFICATION_SEEDS);
    foreign_seeds[7] = pair(3);
    let foreign_records = faithful_records(&foreign_seeds, &QUALIFICATION_REFERENCE);
    let foreign_eval = evaluate(
        &EvaluationTarget {
            metric: metric(),
            horizon: horizon(),
        },
        &foreign_records,
        &weights(),
    )
    .expect("evaluation succeeds");
    assert_eq!(
        policy.assess(
            &key,
            &SplitBinding::new(&split, SplitRole::Qualification),
            &foreign_eval
        ),
        Err(FidelityError::SplitPopulationMismatch {
            role: SplitRole::Qualification,
            declared: 8,
            supplied: 8,
            missing: 1,
            unexpected: 1,
        })
    );
}

#[test]
fn certificate_is_validated_synthetic_evidence_without_parity_claims() {
    let certificate = promoted_certificate();
    let bundle = certificate.evidence_bundle().expect("bundle builds");
    bundle.validate().expect("bundle schema is valid");
    assert_eq!(bundle.claims.len(), 1);
    assert_eq!(bundle.evidence.len(), 1);

    let claim = &bundle.claims[0];
    let record = &bundle.evidence[0];
    assert_eq!(claim.source_class, SourceClass::Synthetic);
    assert_eq!(record.source_class, SourceClass::Synthetic);
    assert_eq!(claim.validation_status, ValidationStatus::Validated);
    assert_eq!(record.validation_status, ValidationStatus::Validated);
    assert_eq!(
        claim.id.as_str(),
        format!(
            "fidelity:claim:{}",
            certificate.digest().trim_start_matches("fnv1a64:")
        )
    );
    assert_eq!(record.claim_id, claim.id);
    assert_eq!(record.artifact_digest.algorithm(), "fnv1a64");
    assert_eq!(
        format!(
            "{}:{}",
            record.artifact_digest.algorithm(),
            record.artifact_digest.value()
        ),
        certificate.digest()
    );
    let fixture = claim
        .reference_fixture
        .as_ref()
        .expect("synthetic evidence pins a fixture");
    assert_eq!(
        fixture.digest(),
        record
            .reference_fixture
            .as_ref()
            .expect("evidence pins the same fixture")
            .digest()
    );
    assert_eq!(
        fixture.digest().value(),
        certificate.digest().trim_start_matches("fnv1a64:")
    );
    assert!(claim.oracle_version.is_none());
    assert!(record.oracle_version.is_none());
    assert!(claim.gaps.is_empty());
    assert_eq!(claim.rules.len(), 2);
    assert!(claim.statement.contains("latency-gap"));
    assert!(claim.statement.contains("100 steps"));
    assert!(
        claim
            .assumptions
            .contains(&String::from("reference-engine-defines-study-truth"))
    );
    assert!(
        claim
            .assumptions
            .contains(&String::from("split-role:qualification"))
    );

    let report = certificate.evidence_report().expect("report builds");
    assert!(report.is_qualified());
    assert_eq!(report.outcomes().len(), 1);
    assert!(
        report
            .outcome(&claim.id)
            .expect("claim outcome")
            .is_qualified()
    );

    let policy = evidence_policy().expect("policy builds");
    assert!(policy.supports(&RuleId::new("fidelity.predeclared-thresholds").expect("rule")));
    assert!(policy.supports(&RuleId::new("fidelity.frozen-split").expect("rule")));

    // A policy that does not support the certificate's rules refuses it.
    let unsupported = QualificationPolicy::new(Vec::<RuleId>::new());
    let refused = certificate
        .evidence_report_with_policy(&unsupported)
        .expect("report builds");
    assert!(!refused.is_qualified());
    assert!(refused.refused().next().is_some());
}

#[test]
fn certificate_digest_changes_when_the_evaluation_changes() {
    let policy = silent_weights_policy();
    let split = catalog();
    let key = production_key();
    let target = EvaluationTarget {
        metric: metric(),
        horizon: horizon(),
    };
    let faithful =
        evaluate(&target, &qualification_faithful(), &weights()).expect("evaluation succeeds");
    let first = policy
        .assess(
            &key,
            &SplitBinding::new(&split, SplitRole::Qualification),
            &faithful,
        )
        .expect("assessment succeeds")
        .into_certificate()
        .expect("promoted");

    // A slightly different faithful candidate changes the summary and digest.
    let mut records = qualification_faithful();
    for record in &mut records {
        let candidate_value = record.candidate.value.expect("measured");
        let shifted = candidate_value - 0.01;
        record.candidate = ArmObservation::measured_with_interval(
            shifted,
            signal_decision(shifted),
            sim_experiment::stats::Interval {
                lower: shifted - 0.5,
                upper: shifted + 0.5,
            },
            faithful_cost(),
        );
    }
    let shifted = evaluate(&target, &records, &weights()).expect("evaluation succeeds");
    let second = policy
        .assess(
            &key,
            &SplitBinding::new(&split, SplitRole::Qualification),
            &shifted,
        )
        .expect("assessment succeeds")
        .into_certificate()
        .expect("promoted");
    assert_ne!(first.digest(), second.digest());
    assert_ne!(
        first.summary().effect_size_error,
        second.summary().effect_size_error
    );
}

fn signal_decision(value: f64) -> Decision {
    if value >= 13.0 {
        Decision::Accept
    } else {
        Decision::Reject
    }
}

#[test]
fn promotion_outcome_accessors_agree_for_promoted_and_rejected() {
    let policy = silent_weights_policy();
    let split = catalog();
    let key = production_key();
    let target = EvaluationTarget {
        metric: metric(),
        horizon: horizon(),
    };
    let faithful =
        evaluate(&target, &qualification_faithful(), &weights()).expect("evaluation succeeds");
    let promoted = policy
        .assess(
            &key,
            &SplitBinding::new(&split, SplitRole::Qualification),
            &faithful,
        )
        .expect("assessment succeeds");
    assert!(matches!(promoted, PromotionOutcome::Promoted { .. }));
    assert!(promoted.is_promoted());
    assert!(promoted.certificate().is_some());
    assert!(promoted.reasons().is_empty());
    let certificate = promoted.into_certificate().expect("certificate");
    assert_eq!(certificate.key(), &key);

    let misleading =
        evaluate(&target, &qualification_misleading(), &weights()).expect("evaluation succeeds");
    let rejected = policy
        .assess(
            &key,
            &SplitBinding::new(&split, SplitRole::Qualification),
            &misleading,
        )
        .expect("assessment succeeds");
    assert!(matches!(rejected, PromotionOutcome::Rejected { .. }));
    assert!(!rejected.is_promoted());
    assert!(rejected.certificate().is_none());
    assert!(!rejected.reasons().is_empty());
    assert!(rejected.into_certificate().is_none());
}

#[test]
fn ruleset_change_is_reported_first_when_multiple_keys_change() {
    let certificate = promoted_certificate();
    let mut changed = production_key();
    changed.engine = EngineIdentity {
        name: String::from("synthetic-engine"),
        version: String::from("1.1"),
    };
    changed.ruleset = RulesetIdentity {
        name: String::from("synthetic-rules"),
        version: String::from("1.1"),
    };
    match certificate.verify(&changed, &thresholds()) {
        Err(InvalidationReason::EngineChanged { .. }) => {}
        other => panic!("expected engine invalidation first, found {other:?}"),
    }
}

#[test]
fn promotion_policy_rejects_invalid_thresholds_up_front() {
    let mut invalid = thresholds();
    invalid.min_sign_agreement = 1.5;
    assert_eq!(
        PromotionPolicy::new(invalid),
        Err(FidelityError::InvalidNumber {
            field: "min_sign_agreement",
            reason: "must be finite in [0, 1]",
        })
    );
    let mut invalid = thresholds();
    invalid.utility.true_accept = 0.0;
    assert_eq!(
        PromotionPolicy::new(invalid),
        Err(FidelityError::InvalidNumber {
            field: "utility.true_accept",
            reason: "must be positive",
        })
    );
}

#[test]
fn threshold_set_validation_accepts_the_predeclared_defaults() {
    thresholds()
        .validate()
        .expect("predeclared thresholds validate");
    assert_eq!(thresholds().first_difference(&thresholds()), None);
}
