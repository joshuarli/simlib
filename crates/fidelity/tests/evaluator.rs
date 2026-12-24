//! Focused evaluator tests: paired metrics, explicit missing handling, exact
//! cost units, decision utility and fail-closed validation.

mod common;

use common::*;
use sim_experiment::manifest::{
    MetricDirection, ResourceKind, ResourceUsage, SeedMatching, SeedPair,
};
use sim_experiment::stats::Interval;
use sim_fidelity::{
    ArmKind, ArmObservation, Decision, EvaluationTarget, FidelityError, MIN_USABLE_PAIRS,
    MetricClass, MetricIdentity, PairedRecord, PromotionPolicy, RejectionReason, Thresholds,
    UtilityWeights, evaluate,
};

fn target() -> EvaluationTarget {
    EvaluationTarget {
        metric: metric(),
        horizon: horizon(),
    }
}

fn unit(seed: u64, reference: ArmObservation, candidate: ArmObservation) -> PairedRecord {
    PairedRecord {
        pair: pair(seed),
        reference,
        candidate,
    }
}

fn check_with(thresholds: &Thresholds, records: &[PairedRecord]) -> Vec<RejectionReason> {
    let evaluation = evaluate(&target(), records, &weights()).expect("evaluation succeeds");
    PromotionPolicy::new(*thresholds)
        .expect("thresholds valid")
        .check(&evaluation)
}

#[test]
fn missing_observations_are_counted_explicitly_and_never_dropped() {
    let records = vec![
        unit(
            101,
            ArmObservation::measured(10.0, Decision::Reject, reference_cost()),
            ArmObservation::measured_with_interval(
                9.9,
                Decision::Reject,
                Interval {
                    lower: 9.4,
                    upper: 10.4,
                },
                faithful_cost(),
            ),
        ),
        unit(
            103,
            ArmObservation::missing(reference_cost()),
            ArmObservation::measured_with_interval(
                12.0,
                Decision::Reject,
                Interval {
                    lower: 11.5,
                    upper: 12.5,
                },
                faithful_cost(),
            ),
        ),
        unit(
            105,
            ArmObservation::measured(14.0, Decision::Accept, reference_cost()),
            ArmObservation::missing(faithful_cost()),
        ),
        unit(
            107,
            ArmObservation::missing(reference_cost()),
            ArmObservation::missing(faithful_cost()),
        ),
        unit(
            109,
            ArmObservation::measured(11.0, Decision::Reject, reference_cost()),
            ArmObservation::measured_with_interval(
                10.89,
                Decision::Reject,
                Interval {
                    lower: 10.39,
                    upper: 11.39,
                },
                faithful_cost(),
            ),
        ),
        unit(
            111,
            ArmObservation::measured(15.0, Decision::Accept, reference_cost()),
            ArmObservation::measured_with_interval(
                14.85,
                Decision::Accept,
                Interval {
                    lower: 14.35,
                    upper: 15.35,
                },
                faithful_cost(),
            ),
        ),
    ];
    let evaluation = evaluate(&target(), &records, &weights()).expect("evaluation succeeds");
    assert_eq!(evaluation.declared_pairs, 6);
    assert_eq!(evaluation.usable_pairs, 3);
    assert_eq!(evaluation.missing_reference, 1);
    assert_eq!(evaluation.missing_candidate, 1);
    assert_eq!(evaluation.missing_both, 1);
    assert_eq!(evaluation.missing_total(), 3);
    approx(evaluation.missing_fraction, 0.5);
    assert_eq!(evaluation.decision.true_accept, 1);
    assert_eq!(evaluation.decision.true_reject, 2);
    assert_eq!(evaluation.decision.false_accept, 0);
    assert_eq!(evaluation.decision.false_reject, 0);
    assert_eq!(evaluation.decision.false_acceptance_rate, Some(0.0));
    assert_eq!(evaluation.decision.false_rejection_rate, Some(0.0));
    assert_eq!(evaluation.interval.covered, 3);
    assert_eq!(evaluation.interval.declared, 3);
    assert_eq!(evaluation.interval.missing, 0);
    assert_eq!(
        evaluation.cost.reference,
        ResourceUsage {
            cpu_millis: 600,
            actions: 60,
        }
    );
    assert_eq!(
        evaluation.cost.candidate,
        ResourceUsage {
            cpu_millis: 120,
            actions: 12,
        }
    );
    assert_eq!(evaluation.cost.cpu_ratio, Some(0.2));
    assert_eq!(evaluation.cost.action_ratio, Some(0.2));
    assert_eq!(evaluation.units().len(), 6);
    assert_eq!(
        evaluation.units(),
        &[
            pair(101),
            pair(103),
            pair(105),
            pair(107),
            pair(109),
            pair(111),
        ]
    );
}

#[test]
fn missing_fraction_is_checked_inclusively_and_can_reject() {
    let records = vec![
        unit(
            101,
            ArmObservation::measured(10.0, Decision::Reject, reference_cost()),
            ArmObservation::measured_with_interval(
                9.9,
                Decision::Reject,
                Interval {
                    lower: 9.4,
                    upper: 10.4,
                },
                faithful_cost(),
            ),
        ),
        unit(
            103,
            ArmObservation::missing(reference_cost()),
            ArmObservation::measured_with_interval(
                12.0,
                Decision::Reject,
                Interval {
                    lower: 11.5,
                    upper: 12.5,
                },
                faithful_cost(),
            ),
        ),
        unit(
            105,
            ArmObservation::missing(reference_cost()),
            ArmObservation::missing(faithful_cost()),
        ),
        unit(
            107,
            ArmObservation::missing(reference_cost()),
            ArmObservation::measured_with_interval(
                10.89,
                Decision::Reject,
                Interval {
                    lower: 10.39,
                    upper: 11.39,
                },
                faithful_cost(),
            ),
        ),
        unit(
            109,
            ArmObservation::measured(14.0, Decision::Accept, reference_cost()),
            ArmObservation::measured_with_interval(
                13.86,
                Decision::Accept,
                Interval {
                    lower: 13.36,
                    upper: 14.36,
                },
                faithful_cost(),
            ),
        ),
        unit(
            111,
            ArmObservation::measured(15.0, Decision::Accept, reference_cost()),
            ArmObservation::measured_with_interval(
                14.85,
                Decision::Accept,
                Interval {
                    lower: 14.35,
                    upper: 15.35,
                },
                faithful_cost(),
            ),
        ),
    ];
    let evaluation = evaluate(&target(), &records, &weights()).expect("evaluation succeeds");
    approx(evaluation.missing_fraction, 0.5);

    let mut strict = thresholds();
    strict.max_missing_fraction = 0.4;
    let policy = PromotionPolicy::new(strict).expect("valid thresholds");
    assert_eq!(
        policy.check(&evaluation),
        vec![RejectionReason::MissingFractionTooHigh {
            observed: 0.5,
            limit: 0.4,
        }]
    );

    // Exactly at the declared maximum passes: bounds are inclusive.
    let mut inclusive = thresholds();
    inclusive.max_missing_fraction = 0.5;
    let policy = PromotionPolicy::new(inclusive).expect("valid thresholds");
    assert!(policy.check(&evaluation).is_empty());
}

#[test]
fn decision_rates_are_unobserved_when_the_reference_has_one_class_only() {
    let all_accept = vec![
        unit(
            101,
            ArmObservation::measured(10.0, Decision::Accept, reference_cost()),
            ArmObservation::measured_with_interval(
                9.9,
                Decision::Accept,
                Interval {
                    lower: 9.4,
                    upper: 10.4,
                },
                faithful_cost(),
            ),
        ),
        unit(
            103,
            ArmObservation::measured(12.0, Decision::Accept, reference_cost()),
            ArmObservation::measured_with_interval(
                11.88,
                Decision::Accept,
                Interval {
                    lower: 11.38,
                    upper: 12.38,
                },
                faithful_cost(),
            ),
        ),
    ];
    let evaluation = evaluate(&target(), &all_accept, &weights()).expect("evaluation succeeds");
    assert_eq!(evaluation.decision.false_acceptance_rate, None);
    assert_eq!(evaluation.decision.false_rejection_rate, Some(0.0));
    let reasons = check_with(&thresholds(), &all_accept);
    assert_eq!(reasons, vec![RejectionReason::FalseAcceptanceUnobserved]);

    let all_reject = vec![
        unit(
            101,
            ArmObservation::measured(10.0, Decision::Reject, reference_cost()),
            ArmObservation::measured_with_interval(
                9.9,
                Decision::Reject,
                Interval {
                    lower: 9.4,
                    upper: 10.4,
                },
                faithful_cost(),
            ),
        ),
        unit(
            103,
            ArmObservation::measured(12.0, Decision::Reject, reference_cost()),
            ArmObservation::measured_with_interval(
                11.88,
                Decision::Reject,
                Interval {
                    lower: 11.38,
                    upper: 12.38,
                },
                faithful_cost(),
            ),
        ),
    ];
    let evaluation = evaluate(&target(), &all_reject, &weights()).expect("evaluation succeeds");
    assert_eq!(evaluation.decision.false_acceptance_rate, Some(0.0));
    assert_eq!(evaluation.decision.false_rejection_rate, None);
    let reasons = check_with(&thresholds(), &all_reject);
    assert_eq!(reasons, vec![RejectionReason::FalseRejectionUnobserved]);
}

#[test]
fn intervals_missing_and_unobserved_are_reported_in_order() {
    let one_missing_one_missed = vec![
        unit(
            101,
            ArmObservation::measured(10.0, Decision::Reject, reference_cost()),
            ArmObservation::measured(10.0, Decision::Reject, faithful_cost()),
        ),
        unit(
            103,
            ArmObservation::measured(14.0, Decision::Accept, reference_cost()),
            ArmObservation::measured_with_interval(
                14.0,
                Decision::Accept,
                Interval {
                    lower: 13.0,
                    upper: 13.5,
                },
                faithful_cost(),
            ),
        ),
    ];
    let evaluation =
        evaluate(&target(), &one_missing_one_missed, &weights()).expect("evaluation succeeds");
    assert_eq!(evaluation.interval.declared, 1);
    assert_eq!(evaluation.interval.covered, 0);
    assert_eq!(evaluation.interval.missing, 1);
    assert_eq!(evaluation.interval.rate, Some(0.0));
    assert_eq!(
        check_with(&thresholds(), &one_missing_one_missed),
        vec![
            RejectionReason::IntervalsMissing { missing: 1 },
            RejectionReason::IntervalCoverageTooLow {
                observed: 0.0,
                limit: 0.8,
            },
        ]
    );

    let no_intervals = vec![
        unit(
            101,
            ArmObservation::measured(10.0, Decision::Reject, reference_cost()),
            ArmObservation::measured(9.9, Decision::Reject, faithful_cost()),
        ),
        unit(
            103,
            ArmObservation::measured(14.0, Decision::Accept, reference_cost()),
            ArmObservation::measured(13.86, Decision::Accept, faithful_cost()),
        ),
    ];
    let evaluation = evaluate(&target(), &no_intervals, &weights()).expect("evaluation succeeds");
    assert_eq!(evaluation.interval.declared, 0);
    assert_eq!(evaluation.interval.missing, 2);
    assert_eq!(evaluation.interval.rate, None);
    assert_eq!(
        check_with(&thresholds(), &no_intervals),
        vec![
            RejectionReason::IntervalsMissing { missing: 2 },
            RejectionReason::IntervalCoverageUnobserved,
        ]
    );
}

#[test]
fn cost_baseline_zero_is_explicit() {
    let mut records = qualification_faithful();
    for record in &mut records {
        record.reference.cost = ResourceUsage {
            cpu_millis: 0,
            actions: 10,
        };
    }
    let evaluation = evaluate(&target(), &records, &weights()).expect("evaluation succeeds");
    assert_eq!(evaluation.cost.cpu_ratio, None);
    assert_eq!(evaluation.cost.action_ratio, Some(0.2));
    assert_eq!(
        check_with(&thresholds(), &records),
        vec![RejectionReason::CostBaselineZero {
            resource: ResourceKind::CpuMillis,
        }]
    );

    let mut records = qualification_faithful();
    for record in &mut records {
        record.reference.cost = ResourceUsage {
            cpu_millis: 100,
            actions: 0,
        };
    }
    assert_eq!(
        check_with(&thresholds(), &records),
        vec![RejectionReason::CostBaselineZero {
            resource: ResourceKind::Actions,
        }]
    );

    let mut records = qualification_faithful();
    for record in &mut records {
        record.reference.cost = ResourceUsage {
            cpu_millis: 0,
            actions: 0,
        };
    }
    let evaluation = evaluate(&target(), &records, &weights()).expect("evaluation succeeds");
    assert_eq!(evaluation.cost.cpu_ratio, None);
    assert_eq!(evaluation.cost.action_ratio, None);
    assert_eq!(
        check_with(&thresholds(), &records),
        vec![
            RejectionReason::CostBaselineZero {
                resource: ResourceKind::CpuMillis,
            },
            RejectionReason::CostBaselineZero {
                resource: ResourceKind::Actions,
            },
        ]
    );
}

#[test]
fn utility_weights_mismatch_is_reported_before_threshold_checks() {
    let records = qualification_faithful();
    let evaluation = evaluate(&target(), &records, &weights()).expect("evaluation succeeds");
    let mut other = thresholds();
    other.utility.false_accept = -2.0;
    let policy = PromotionPolicy::new(other).expect("valid thresholds");
    assert_eq!(
        policy.check(&evaluation),
        vec![RejectionReason::UtilityWeightsMismatch]
    );
}

#[test]
fn critical_invariant_rejects_any_false_acceptance() {
    let critical_target = EvaluationTarget {
        metric: MetricIdentity::new(
            "latency-gap",
            MetricClass::CriticalInvariant,
            MetricDirection::LowerIsBetter,
        )
        .expect("valid metric"),
        horizon: horizon(),
    };
    let faithful = evaluate(&critical_target, &qualification_faithful(), &weights())
        .expect("evaluation succeeds");
    assert_eq!(faithful.decision.false_accept, 0);
    let policy = PromotionPolicy::new(thresholds()).expect("valid thresholds");
    assert!(policy.check(&faithful).is_empty());

    let misleading = evaluate(&critical_target, &qualification_misleading(), &weights())
        .expect("evaluation succeeds");
    assert_eq!(
        policy.check(&misleading),
        vec![
            RejectionReason::EffectSizeErrorTooLarge {
                observed: misleading.effect_size_error,
                limit: 0.25,
            },
            RejectionReason::CriticalInvariantFalseAcceptance { count: 4 },
            RejectionReason::FalseAcceptanceRateTooHigh {
                observed: 1.0,
                limit: 0.1,
            },
            RejectionReason::IntervalCoverageTooLow {
                observed: 0.125,
                limit: 0.8,
            },
            RejectionReason::DecisionUtilityTooLow {
                observed: misleading.utility.ratio,
                limit: 0.9,
            },
        ]
    );
}

#[test]
fn utility_weights_penalize_false_acceptance_more_than_false_rejection() {
    let records = vec![
        unit(
            101,
            ArmObservation::measured(10.0, Decision::Reject, reference_cost()),
            ArmObservation::measured(10.0, Decision::Accept, faithful_cost()),
        ),
        unit(
            103,
            ArmObservation::measured(14.0, Decision::Accept, reference_cost()),
            ArmObservation::measured(14.0, Decision::Reject, faithful_cost()),
        ),
        unit(
            105,
            ArmObservation::measured(12.0, Decision::Reject, reference_cost()),
            ArmObservation::measured(12.0, Decision::Reject, faithful_cost()),
        ),
        unit(
            107,
            ArmObservation::measured(15.0, Decision::Accept, reference_cost()),
            ArmObservation::measured(15.0, Decision::Accept, faithful_cost()),
        ),
    ];
    let evaluation = evaluate(&target(), &records, &weights()).expect("evaluation succeeds");
    assert_eq!(evaluation.decision.true_accept, 1);
    assert_eq!(evaluation.decision.true_reject, 1);
    assert_eq!(evaluation.decision.false_accept, 1);
    assert_eq!(evaluation.decision.false_reject, 1);
    assert_eq!(evaluation.decision.false_acceptance_rate, Some(0.5));
    assert_eq!(evaluation.decision.false_rejection_rate, Some(0.5));
    approx(evaluation.utility.reference, 4.0);
    approx(evaluation.utility.candidate, -4.0);
    approx(evaluation.utility.ratio, -1.0);
    assert_eq!(evaluation.utility.weights, weights());
}

#[test]
fn sign_agreement_handles_negative_zero_and_positive_values() {
    let records = vec![
        unit(
            101,
            ArmObservation::measured(-10.0, Decision::Reject, reference_cost()),
            ArmObservation::measured(-9.0, Decision::Reject, faithful_cost()),
        ),
        unit(
            103,
            ArmObservation::measured(0.0, Decision::Reject, reference_cost()),
            ArmObservation::measured(0.0, Decision::Reject, faithful_cost()),
        ),
        unit(
            105,
            ArmObservation::measured(4.0, Decision::Accept, reference_cost()),
            ArmObservation::measured(4.1, Decision::Accept, faithful_cost()),
        ),
        unit(
            107,
            ArmObservation::measured(8.0, Decision::Accept, reference_cost()),
            ArmObservation::measured(-8.0, Decision::Accept, faithful_cost()),
        ),
    ];
    let evaluation = evaluate(&target(), &records, &weights()).expect("evaluation succeeds");
    assert_eq!(evaluation.sign_agreements, 3);
    approx(evaluation.sign_agreement_rate, 0.75);
}

#[test]
fn evaluate_rejects_empty_studies_and_invalid_units() {
    assert_eq!(
        evaluate(&target(), &[], &weights()),
        Err(FidelityError::EmptyStudy)
    );

    let duplicated = vec![
        unit(
            101,
            ArmObservation::measured(10.0, Decision::Reject, reference_cost()),
            ArmObservation::measured(9.9, Decision::Reject, faithful_cost()),
        ),
        unit(
            101,
            ArmObservation::measured(14.0, Decision::Accept, reference_cost()),
            ArmObservation::measured(13.86, Decision::Accept, faithful_cost()),
        ),
    ];
    assert_eq!(
        evaluate(&target(), &duplicated, &weights()),
        Err(FidelityError::DuplicateUnit {
            control_seed: 101,
            intervention_seed: 101,
        })
    );

    let malformed = vec![PairedRecord {
        pair: SeedPair {
            control_seed: 5,
            intervention_seed: 6,
            matching: SeedMatching::MatchedExogenous,
        },
        reference: ArmObservation::measured(10.0, Decision::Reject, reference_cost()),
        candidate: ArmObservation::measured(9.9, Decision::Reject, faithful_cost()),
    }];
    assert_eq!(
        evaluate(&target(), &malformed, &weights()),
        Err(FidelityError::InvalidUnit {
            control_seed: 5,
            intervention_seed: 6,
            reason: "matched arm requires equal seeds",
        })
    );
}

#[test]
fn evaluate_rejects_nonfinite_values_and_invalid_intervals() {
    let nan_candidate = vec![
        unit(
            101,
            ArmObservation::measured(10.0, Decision::Reject, reference_cost()),
            ArmObservation::measured(f64::NAN, Decision::Reject, faithful_cost()),
        ),
        unit(
            103,
            ArmObservation::measured(14.0, Decision::Accept, reference_cost()),
            ArmObservation::measured(13.86, Decision::Accept, faithful_cost()),
        ),
    ];
    assert_eq!(
        evaluate(&target(), &nan_candidate, &weights()),
        Err(FidelityError::NonFiniteValue {
            control_seed: 101,
            arm: ArmKind::Candidate,
        })
    );

    let infinite_reference = vec![
        unit(
            101,
            ArmObservation::measured(f64::INFINITY, Decision::Reject, reference_cost()),
            ArmObservation::measured(9.9, Decision::Reject, faithful_cost()),
        ),
        unit(
            103,
            ArmObservation::measured(14.0, Decision::Accept, reference_cost()),
            ArmObservation::measured(13.86, Decision::Accept, faithful_cost()),
        ),
    ];
    assert_eq!(
        evaluate(&target(), &infinite_reference, &weights()),
        Err(FidelityError::NonFiniteValue {
            control_seed: 101,
            arm: ArmKind::Reference,
        })
    );

    let inverted_interval = vec![
        unit(
            101,
            ArmObservation::measured(10.0, Decision::Reject, reference_cost()),
            ArmObservation::measured_with_interval(
                9.9,
                Decision::Reject,
                Interval {
                    lower: 10.5,
                    upper: 9.5,
                },
                faithful_cost(),
            ),
        ),
        unit(
            103,
            ArmObservation::measured(14.0, Decision::Accept, reference_cost()),
            ArmObservation::measured(13.86, Decision::Accept, faithful_cost()),
        ),
    ];
    assert_eq!(
        evaluate(&target(), &inverted_interval, &weights()),
        Err(FidelityError::InvalidInterval {
            control_seed: 101,
            arm: ArmKind::Candidate,
        })
    );

    let nan_interval = vec![
        unit(
            101,
            ArmObservation::measured(10.0, Decision::Reject, reference_cost()),
            ArmObservation::measured_with_interval(
                9.9,
                Decision::Reject,
                Interval {
                    lower: f64::NAN,
                    upper: 10.5,
                },
                faithful_cost(),
            ),
        ),
        unit(
            103,
            ArmObservation::measured(14.0, Decision::Accept, reference_cost()),
            ArmObservation::measured(13.86, Decision::Accept, faithful_cost()),
        ),
    ];
    assert_eq!(
        evaluate(&target(), &nan_interval, &weights()),
        Err(FidelityError::InvalidInterval {
            control_seed: 101,
            arm: ArmKind::Candidate,
        })
    );
}

#[test]
fn evaluate_requires_decisions_on_usable_pairs() {
    let reference_missing_decision = vec![
        unit(
            101,
            ArmObservation {
                value: Some(10.0),
                decision: None,
                interval: None,
                cost: reference_cost(),
            },
            ArmObservation::measured(9.9, Decision::Reject, faithful_cost()),
        ),
        unit(
            103,
            ArmObservation::measured(14.0, Decision::Accept, reference_cost()),
            ArmObservation::measured(13.86, Decision::Accept, faithful_cost()),
        ),
    ];
    assert_eq!(
        evaluate(&target(), &reference_missing_decision, &weights()),
        Err(FidelityError::MissingDecision {
            control_seed: 101,
            arm: ArmKind::Reference,
        })
    );

    let candidate_missing_decision = vec![
        unit(
            101,
            ArmObservation::measured(10.0, Decision::Reject, reference_cost()),
            ArmObservation {
                value: Some(9.9),
                decision: None,
                interval: None,
                cost: faithful_cost(),
            },
        ),
        unit(
            103,
            ArmObservation::measured(14.0, Decision::Accept, reference_cost()),
            ArmObservation::measured(13.86, Decision::Accept, faithful_cost()),
        ),
    ];
    assert_eq!(
        evaluate(&target(), &candidate_missing_decision, &weights()),
        Err(FidelityError::MissingDecision {
            control_seed: 101,
            arm: ArmKind::Candidate,
        })
    );
}

#[test]
fn evaluate_requires_two_usable_pairs_with_reference_spread() {
    let one_usable = vec![
        unit(
            101,
            ArmObservation::missing(reference_cost()),
            ArmObservation::missing(faithful_cost()),
        ),
        unit(
            103,
            ArmObservation::missing(reference_cost()),
            ArmObservation::missing(faithful_cost()),
        ),
        unit(
            105,
            ArmObservation::measured(10.0, Decision::Reject, reference_cost()),
            ArmObservation::measured(9.9, Decision::Reject, faithful_cost()),
        ),
    ];
    assert_eq!(
        evaluate(&target(), &one_usable, &weights()),
        Err(FidelityError::InsufficientUsablePairs {
            usable: 1,
            required: MIN_USABLE_PAIRS,
        })
    );

    let constant_reference = vec![
        unit(
            101,
            ArmObservation::measured(5.0, Decision::Reject, reference_cost()),
            ArmObservation::measured(4.9, Decision::Reject, faithful_cost()),
        ),
        unit(
            103,
            ArmObservation::measured(5.0, Decision::Reject, reference_cost()),
            ArmObservation::measured(4.9, Decision::Reject, faithful_cost()),
        ),
    ];
    assert_eq!(
        evaluate(&target(), &constant_reference, &weights()),
        Err(FidelityError::ZeroReferenceSpread)
    );
}

#[test]
fn evaluate_validates_utility_weights_and_guards_cost_overflow() {
    let records = qualification_faithful();

    let mut weights_zero = weights();
    weights_zero.true_accept = 0.0;
    assert_eq!(
        evaluate(&target(), &records, &weights_zero),
        Err(FidelityError::InvalidNumber {
            field: "utility.true_accept",
            reason: "must be positive",
        })
    );

    let mut weights_nan = weights();
    weights_nan.false_accept = f64::NAN;
    assert_eq!(
        evaluate(&target(), &records, &weights_nan),
        Err(FidelityError::InvalidNumber {
            field: "utility.false_accept",
            reason: "must be finite",
        })
    );

    let overflowing = vec![
        unit(
            101,
            ArmObservation::measured(
                10.0,
                Decision::Reject,
                ResourceUsage {
                    cpu_millis: u64::MAX,
                    actions: 1,
                },
            ),
            ArmObservation::measured(9.9, Decision::Reject, faithful_cost()),
        ),
        unit(
            103,
            ArmObservation::measured(14.0, Decision::Accept, reference_cost()),
            ArmObservation::measured(13.86, Decision::Accept, faithful_cost()),
        ),
    ];
    assert_eq!(
        evaluate(&target(), &overflowing, &weights()),
        Err(FidelityError::CostOverflow)
    );
}

#[test]
fn evaluate_reports_precise_cost_ratios_and_utility_weights() {
    let records = qualification_faithful();
    let custom = UtilityWeights {
        true_accept: 2.0,
        true_reject: 3.0,
        false_accept: -1.0,
        false_reject: -2.0,
    };
    let evaluation = evaluate(&target(), &records, &custom).expect("evaluation succeeds");
    assert_eq!(evaluation.utility.weights, custom);
    approx(evaluation.utility.reference, 4.0 * 2.0 + 4.0 * 3.0);
    approx(evaluation.utility.candidate, 4.0 * 2.0 + 4.0 * 3.0);
    approx(evaluation.utility.ratio, 1.0);
    assert_eq!(evaluation.cost.reference.cpu_millis, 800);
    assert_eq!(evaluation.cost.candidate.cpu_millis, 160);
    assert_eq!(evaluation.cost.cpu_ratio, Some(0.2));
    assert_eq!(evaluation.cost.action_ratio, Some(0.2));
}
