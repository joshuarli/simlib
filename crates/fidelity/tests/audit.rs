//! Synthetic tests for deterministic audit sampling and the false-negative
//! measurement path. No donor data: every id and finding is invented.

use sim_core::rng::Rng;
use sim_experiment::stats::{Interval, StatsError, wilson_interval};
use sim_fidelity::{
    AUDIT_SAMPLING_ALGORITHM, AuditFinding, AuditSelection, AuditVerdict, FULL_AUDIT_BELOW,
    FidelityError, MIN_AUDIT_RATE, RejectionReason, ScreenedOutCandidate, finalize_audit,
    sample_audit,
};

fn approx(left: f64, right: f64) {
    assert!(
        (left - right).abs() <= 1e-9,
        "expected {right}, found {left}"
    );
}

fn screened(id: impl Into<String>) -> ScreenedOutCandidate {
    ScreenedOutCandidate::new(
        id,
        vec![RejectionReason::MissingFractionTooHigh {
            observed: 0.5,
            limit: 0.4,
        }],
    )
}

fn population(size: usize) -> Vec<ScreenedOutCandidate> {
    (0..size)
        .map(|index| screened(format!("cand-{index:04}")))
        .collect()
}

fn findings_for(selection: &AuditSelection, false_negatives: usize) -> Vec<AuditFinding> {
    selection
        .selected_ids()
        .iter()
        .enumerate()
        .map(|(index, id)| {
            let verdict = if index < false_negatives {
                AuditVerdict::FalseNegative
            } else {
                AuditVerdict::ConfirmedRejection
            };
            AuditFinding::new(id.clone(), verdict)
        })
        .collect()
}

fn assert_interval(left: Interval, right: Interval) {
    approx(left.lower, right.lower);
    approx(left.upper, right.upper);
}

#[test]
fn small_populations_are_audited_in_full() {
    assert_eq!(FULL_AUDIT_BELOW, 10);
    assert_eq!(MIN_AUDIT_RATE, 0.20);
    for size in 1..FULL_AUDIT_BELOW {
        let pop = population(size);
        let selection = sample_audit(&pop, MIN_AUDIT_RATE, 42).expect("small audit succeeds");
        assert_eq!(selection.population(), size);
        assert_eq!(selection.selected_count(), size);
        assert_eq!(selection.selection_probability(), 1.0);
        assert!(selection.is_full_audit());
        let expected: Vec<String> = pop.iter().map(|c| c.id.clone()).collect();
        assert_eq!(selection.selected_ids(), expected.as_slice());
    }

    // Ten candidates is no longer a full audit: 20% of 10 is exactly 2.
    let selection = sample_audit(&population(10), MIN_AUDIT_RATE, 42).expect("valid audit");
    assert_eq!(selection.selected_count(), 2);
    approx(selection.selection_probability(), 0.2);
    assert!(!selection.is_full_audit());
}

#[test]
fn sample_audit_is_deterministic_and_ignores_input_order() {
    let pop = population(50);
    let first = sample_audit(&pop, 0.2, 7).expect("valid audit");
    let second = sample_audit(&pop, 0.2, 7).expect("valid audit");
    assert_eq!(first, second);
    assert_eq!(first.selected_count(), 10);

    let mut reversed = pop.clone();
    reversed.reverse();
    let shuffled = sample_audit(&reversed, 0.2, 7).expect("valid audit");
    assert_eq!(shuffled.selected_ids(), first.selected_ids());
    assert_eq!(shuffled.population_digest(), first.population_digest());
    assert_eq!(
        shuffled.selection_probability(),
        first.selection_probability()
    );

    // A different seed reproduces a different draw over the same population.
    let other_seed = sample_audit(&pop, 0.2, 8).expect("valid audit");
    assert_ne!(other_seed.selected_ids(), first.selected_ids());
    assert_eq!(other_seed.population_digest(), first.population_digest());

    // Selected ids are canonical (sorted) and unique.
    let mut sorted = first.selected_ids().to_vec();
    sorted.sort();
    assert_eq!(sorted, first.selected_ids());
    sorted.dedup();
    assert_eq!(sorted.len(), first.selected_ids().len());
}

#[test]
fn selection_probability_is_recorded_exactly() {
    let pop = population(40);
    let selection = sample_audit(&pop, 0.25, 11).expect("valid audit");
    assert_eq!(selection.algorithm(), AUDIT_SAMPLING_ALGORITHM);
    assert_eq!(selection.algorithm_version(), 1);
    assert_eq!(selection.rng_version(), Rng::VERSION);
    assert_eq!(selection.requested_rate(), 0.25);
    assert_eq!(selection.seed(), 11);
    assert_eq!(selection.population(), 40);
    assert_eq!(selection.selected_count(), 10);
    approx(selection.selection_probability(), 0.25);
    let digest = selection.population_digest();
    assert!(digest.starts_with("fnv1a64:"), "unexpected digest {digest}");
    assert_eq!(digest.len(), "fnv1a64:".len() + 16);
}

#[test]
fn audit_count_rounds_up_and_respects_the_twenty_percent_floor() {
    // (population, requested rate, expected selected count)
    let cases = [
        (100, 0.2, 20),
        (10, 0.25, 3),
        (11, 0.2, 3),
        (11, 0.9, 10),
        (12, 0.25, 3),
        (13, 0.21, 3),
        (19, 0.2, 4),
        (21, 0.25, 6),
        (30, 0.2, 6),
        (30, 1.0, 30),
    ];
    for (size, rate, expected) in cases {
        let selection = sample_audit(&population(size), rate, 123).expect("valid audit parameters");
        assert_eq!(
            selection.selected_count(),
            expected,
            "population {size} at rate {rate}"
        );
        approx(
            selection.selection_probability(),
            expected as f64 / size as f64,
        );
    }
}

#[test]
fn sample_audit_rejects_rates_outside_the_declared_floor() {
    let pop = population(25);
    let cases = [
        (0.199, "below the 0.20 audit floor"),
        (0.0, "below the 0.20 audit floor"),
        (-0.1, "below the 0.20 audit floor"),
        (1.000_1, "above 1.0"),
        (f64::NAN, "must be finite"),
        (f64::INFINITY, "must be finite"),
        (f64::NEG_INFINITY, "must be finite"),
    ];
    for (rate, reason) in cases {
        let error = sample_audit(&pop, rate, 5).expect_err("rate must be rejected");
        if rate.is_finite() {
            assert_eq!(error, FidelityError::AuditRateOutOfRange { rate, reason });
        } else {
            // NaN never equals itself, so match the nonfinite cases structurally.
            assert!(
                matches!(
                    error,
                    FidelityError::AuditRateOutOfRange { reason: found, .. } if found == reason
                ),
                "unexpected error for rate {rate}: {error:?}"
            );
        }
    }

    // The floor and the full-audit rate are inclusive boundaries.
    assert!(sample_audit(&pop, 0.2, 5).is_ok());
    assert!(sample_audit(&pop, 1.0, 5).is_ok());
}

#[test]
fn sample_audit_rejects_empty_duplicate_unscreened_and_malformed_populations() {
    assert_eq!(
        sample_audit(&[], 0.2, 1),
        Err(FidelityError::EmptyAuditPopulation)
    );

    let duplicate = vec![screened("dup"), screened("other"), screened("dup")];
    assert_eq!(
        sample_audit(&duplicate, 0.2, 1),
        Err(FidelityError::DuplicateAuditCandidate {
            id: String::from("dup"),
        })
    );

    let unscreened = vec![ScreenedOutCandidate::new("kept", Vec::new())];
    assert_eq!(
        sample_audit(&unscreened, 0.2, 1),
        Err(FidelityError::UnscreenedAuditCandidate {
            id: String::from("kept"),
        })
    );

    for bad in ["", "has space", "slash/not-token", &"a".repeat(65)] {
        let pop = vec![screened(bad)];
        assert_eq!(
            sample_audit(&pop, 0.2, 1),
            Err(FidelityError::InvalidToken {
                kind: "audit candidate id",
                value: String::from(bad),
            })
        );
    }
}

#[test]
fn finalize_audit_measures_false_negatives_with_uncertainty() {
    let pop = population(50);
    let selection = sample_audit(&pop, 0.2, 23).expect("valid audit");
    let findings = findings_for(&selection, 2);
    let report = finalize_audit(&selection, &findings, 0.95).expect("findings cover selection");

    assert_eq!(report.audited(), 10);
    assert_eq!(report.unaudited(), 40);
    assert_eq!(report.false_negatives(), 2);
    assert_eq!(report.confirmed_rejections(), 8);
    approx(report.false_negative_rate(), 0.2);
    assert!(!report.is_clean());
    assert_eq!(report.confidence(), 0.95);

    let expected_interval = wilson_interval(2, 10, 0.95).expect("valid interval");
    assert_interval(report.false_negative_rate_interval(), expected_interval);
    assert!(report.false_negative_rate_interval().lower < 0.2);
    assert!(report.false_negative_rate_interval().upper > 0.2);
    assert!(report.false_negative_rate_interval().lower >= 0.0);
    assert!(report.false_negative_rate_interval().upper <= 1.0);

    approx(report.estimated_false_negatives_total(), 10.0);
    assert_interval(
        report.estimated_false_negatives_interval(),
        Interval {
            lower: expected_interval.lower * 50.0,
            upper: expected_interval.upper * 50.0,
        },
    );

    // Findings are attached in candidate-id order with no candidate dropped.
    let ids: Vec<&str> = report
        .findings()
        .iter()
        .map(|finding| finding.candidate_id.as_str())
        .collect();
    let selected: Vec<&str> = selection
        .selected_ids()
        .iter()
        .map(String::as_str)
        .collect();
    assert_eq!(ids, selected);
    let flagged: Vec<&str> = report.false_negative_ids().collect();
    assert_eq!(flagged, &selected[..2]);
}

#[test]
fn clean_audit_reports_zero_rate_and_still_records_uncertainty() {
    let pop = population(30);
    let selection = sample_audit(&pop, 0.2, 5).expect("valid audit");
    assert_eq!(selection.selected_count(), 6);
    let findings = findings_for(&selection, 0);
    let report = finalize_audit(&selection, &findings, 0.9).expect("findings cover selection");

    assert!(report.is_clean());
    assert_eq!(report.false_negatives(), 0);
    assert_eq!(report.confirmed_rejections(), 6);
    assert_eq!(report.false_negative_rate(), 0.0);
    assert_eq!(report.false_negative_ids().count(), 0);
    assert_eq!(report.estimated_false_negatives_total(), 0.0);
    let expected = wilson_interval(0, 6, 0.9).expect("valid interval");
    assert_interval(report.false_negative_rate_interval(), expected);
    assert_eq!(report.false_negative_rate_interval().lower, 0.0);
    assert!(report.false_negative_rate_interval().upper > 0.0);
    assert_eq!(report.unaudited(), 24);
}

#[test]
fn full_audit_leaves_nothing_unaudited_and_reports_the_exact_count_estimate() {
    let pop = population(6);
    let selection = sample_audit(&pop, 0.2, 99).expect("valid audit");
    assert!(selection.is_full_audit());
    let findings = findings_for(&selection, 1);
    let report = finalize_audit(&selection, &findings, 0.95).expect("findings cover selection");

    assert_eq!(report.audited(), 6);
    assert_eq!(report.unaudited(), 0);
    approx(report.false_negative_rate(), 1.0 / 6.0);
    // Every screened-out candidate was audited, so the population estimate is
    // the observed count and the interval is the rate interval scaled to the
    // population of six.
    approx(report.estimated_false_negatives_total(), 1.0);
    let expected = wilson_interval(1, 6, 0.95).expect("valid interval");
    assert_interval(report.false_negative_rate_interval(), expected);
    assert_interval(
        report.estimated_false_negatives_interval(),
        Interval {
            lower: expected.lower * 6.0,
            upper: expected.upper * 6.0,
        },
    );
    assert_eq!(
        report.false_negative_ids().collect::<Vec<_>>(),
        vec![selection.selected_ids()[0].as_str()]
    );
}

#[test]
fn false_negative_estimate_scales_to_the_screened_out_population() {
    let pop = population(100);
    let selection = sample_audit(&pop, 0.2, 9).expect("valid audit");
    assert_eq!(selection.selected_count(), 20);
    let findings = findings_for(&selection, 5);
    let report = finalize_audit(&selection, &findings, 0.95).expect("findings cover selection");

    assert_eq!(report.false_negatives(), 5);
    approx(report.false_negative_rate(), 0.25);
    approx(report.estimated_false_negatives_total(), 25.0);
    let expected = wilson_interval(5, 20, 0.95).expect("valid interval");
    assert_interval(
        report.estimated_false_negatives_interval(),
        Interval {
            lower: expected.lower * 100.0,
            upper: expected.upper * 100.0,
        },
    );
    assert_eq!(report.unaudited(), 80);
}

#[test]
fn finalize_audit_rejects_missing_duplicate_and_foreign_findings() {
    let pop = population(20);
    let selection = sample_audit(&pop, 0.2, 3).expect("valid audit");
    assert_eq!(selection.selected_count(), 4);
    let complete = findings_for(&selection, 1);

    // Missing finding for a selected candidate.
    assert_eq!(
        finalize_audit(&selection, &complete[..3], 0.95),
        Err(FidelityError::AuditFindingMismatch {
            reason: "missing finding for selected candidate",
        })
    );
    assert_eq!(
        finalize_audit(&selection, &[], 0.95),
        Err(FidelityError::AuditFindingMismatch {
            reason: "missing finding for selected candidate",
        })
    );

    // Duplicate finding for a selected candidate.
    let mut duplicate = complete.clone();
    duplicate.push(AuditFinding::new(
        selection.selected_ids()[0].clone(),
        AuditVerdict::ConfirmedRejection,
    ));
    assert_eq!(
        finalize_audit(&selection, &duplicate, 0.95),
        Err(FidelityError::AuditFindingMismatch {
            reason: "duplicate finding for selected candidate",
        })
    );

    // Finding for a candidate that was not selected (cannot cherry-pick).
    let mut foreign = complete.clone();
    foreign.push(AuditFinding::new(
        "cand-9999",
        AuditVerdict::ConfirmedRejection,
    ));
    assert_eq!(
        finalize_audit(&selection, &foreign, 0.95),
        Err(FidelityError::AuditFindingMismatch {
            reason: "finding for candidate that was not selected",
        })
    );

    // Findings supplied out of order are accepted and canonicalized.
    let mut reordered = complete;
    reordered.reverse();
    let report = finalize_audit(&selection, &reordered, 0.95).expect("complete coverage");
    assert_eq!(report.findings().len(), 4);
}

#[test]
fn finalize_audit_rejects_invalid_confidence() {
    let pop = population(20);
    let selection = sample_audit(&pop, 0.2, 3).expect("valid audit");
    let findings = findings_for(&selection, 0);
    for confidence in [0.0, 1.0, -0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert_eq!(
            finalize_audit(&selection, &findings, confidence),
            Err(FidelityError::Statistics(StatsError::InvalidConfidence)),
            "confidence {confidence} must be rejected"
        );
    }
    assert!(finalize_audit(&selection, &findings, 0.001).is_ok());
    assert!(finalize_audit(&selection, &findings, 0.999).is_ok());
}

#[test]
fn audit_record_encodes_selection_probability_and_findings() {
    let pop = population(50);
    let selection = sample_audit(&pop, 0.2, 23).expect("valid audit");
    let findings = findings_for(&selection, 2);
    let report = finalize_audit(&selection, &findings, 0.95).expect("findings cover selection");
    let encoded = report.encode_record().expect("audit record encodes");

    assert!(encoded.starts_with('{'), "record must be a JSON object");
    assert!(encoded.ends_with('}'), "record must be a JSON object");
    for fragment in [
        "\"schema\":\"simlib.fidelity.audit\"",
        "\"schema_version\":1",
        "\"algorithm\":\"splitmix64-partial-fisher-yates\"",
        "\"seed\":23",
        "\"requested_rate\":0.200000000",
        "\"population\":50",
        "\"audited\":10",
        "\"selection_probability\":0.200000000",
        "\"confidence\":0.950000000",
        "\"false_negatives\":2",
        "\"confirmed_rejections\":8",
        "\"false_negative_rate\":0.200000000",
    ] {
        assert!(
            encoded.contains(fragment),
            "record must contain {fragment}: {encoded}"
        );
    }
    // The unaudited count is derived, so it is not part of the record; the
    // record instead carries the population and audited counts and the
    // estimated total across the whole population.
    assert!(encoded.contains("\"estimated_false_negatives_total\":10.000000000"));
    assert_eq!(encoded.matches("\"verdict\":\"false-negative\"").count(), 2);
    assert_eq!(
        encoded
            .matches("\"verdict\":\"confirmed-rejection\"")
            .count(),
        8
    );
    assert_eq!(encoded.matches("\"candidate_id\":").count(), 10);
    assert!(encoded.contains(selection.population_digest()));
}

#[test]
fn population_digest_depends_only_on_the_population() {
    let pop = population(30);
    let selection = sample_audit(&pop, 0.2, 1).expect("valid audit");
    let same = sample_audit(&population(30), 0.5, 999).expect("valid audit");
    assert_eq!(selection.population_digest(), same.population_digest());
    let other = sample_audit(&population(31), 0.2, 1).expect("valid audit");
    assert_ne!(selection.population_digest(), other.population_digest());
}

#[test]
fn audit_selection_never_falls_below_the_twenty_percent_floor() {
    for size in [10, 11, 17, 25, 99, 100, 101, 1_000] {
        for rate in [0.2, 0.21, 0.5, 0.75, 1.0] {
            let pop = population(size);
            let selection = sample_audit(&pop, rate, 1).expect("valid audit");
            assert!(
                selection.selection_probability() >= MIN_AUDIT_RATE,
                "population {size} rate {rate} selected {}",
                selection.selected_count()
            );
            assert!(selection.selection_probability() <= 1.0);
            assert!(selection.selected_count() >= size.div_ceil(5));
            assert_eq!(
                selection.is_full_audit(),
                selection.selected_count() == size
            );
            approx(
                selection.selection_probability(),
                selection.selected_count() as f64 / size as f64,
            );
            let ids = selection.selected_ids();
            let mut unique = ids.to_vec();
            unique.sort();
            unique.dedup();
            assert_eq!(unique.len(), ids.len());
            let all: Vec<String> = pop.iter().map(|c| c.id.clone()).collect();
            assert!(ids.iter().all(|id| all.contains(id)));
        }
    }
}
