//! Paired statistics tests with hand-computed exact fixtures plus seeded
//! larger-sample checks.

use sim_core::rng::Rng;
use sim_experiment::stats::{
    BootstrapConfig, Interval, MultipleComparison, StatsError, adjust_p_values, confidence_z,
    derive_metric_bootstrap_seed, paired_mean_difference, percentile, sample_interval, sign_test,
    summarize, wilson_interval, wilson_interval_with_z,
};

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected} within {tolerance} of {actual} (delta {})",
        (actual - expected).abs()
    );
}

fn paired_from_differences(differences: &[f64]) -> (Vec<Option<f64>>, Vec<Option<f64>>) {
    let control = vec![Some(0.0); differences.len()];
    let intervention = differences.iter().map(|&d| Some(d)).collect();
    (control, intervention)
}

#[test]
fn percentile_uses_linear_interpolation_between_order_statistics() {
    let values = [4.0, 1.0, 3.0, 2.0];
    assert_eq!(percentile(&values, 0.0).unwrap(), 1.0);
    assert_eq!(percentile(&values, 0.25).unwrap(), 1.75);
    assert_eq!(percentile(&values, 0.5).unwrap(), 2.5);
    assert_eq!(percentile(&values, 0.75).unwrap(), 3.25);
    assert_eq!(percentile(&values, 1.0).unwrap(), 4.0);
    // h = 0.1 * 3 = 0.3 -> x[0] + 0.3 * (x[1] - x[0]) = 1.3.
    assert_close(percentile(&values, 0.1).unwrap(), 1.3, 1e-12);
    assert_eq!(percentile(&[7.0], 0.37).unwrap(), 7.0);
    assert_eq!(percentile(&[1.0, 3.0], 0.25).unwrap(), 1.5);
}

#[test]
fn percentile_rejects_empty_nonfinite_and_invalid_quantile() {
    assert_eq!(percentile(&[], 0.5), Err(StatsError::EmptyInput));
    assert_eq!(
        percentile(&[1.0, f64::NAN, 3.0], 0.5),
        Err(StatsError::NonFiniteInput { index: 1 })
    );
    assert_eq!(
        percentile(&[1.0, f64::INFINITY], 0.5),
        Err(StatsError::NonFiniteInput { index: 1 })
    );
    assert_eq!(percentile(&[1.0], -0.1), Err(StatsError::InvalidQuantile));
    assert_eq!(percentile(&[1.0], 1.1), Err(StatsError::InvalidQuantile));
    assert_eq!(
        percentile(&[1.0], f64::NAN),
        Err(StatsError::InvalidQuantile)
    );
}

#[test]
fn summarize_matches_hand_computed_values() {
    let summary = summarize(&[4.0, 1.0, 2.0, 3.0]).unwrap();
    assert_eq!(summary.count, 4);
    assert_eq!(summary.mean, 2.5);
    assert_eq!(summary.min, 1.0);
    assert_eq!(summary.max, 4.0);
    assert_eq!(summary.p25, 1.75);
    assert_eq!(summary.median, 2.5);
    assert_eq!(summary.p75, 3.25);
    // Variance = (2.25 + 0.25 + 0.25 + 2.25) / 3 = 5/3.
    assert_close(
        summary.sample_stddev.unwrap(),
        (5.0_f64 / 3.0).sqrt(),
        1e-12,
    );

    let single = summarize(&[5.0]).unwrap();
    assert_eq!(single.count, 1);
    assert_eq!(single.mean, 5.0);
    assert_eq!(single.min, 5.0);
    assert_eq!(single.max, 5.0);
    assert_eq!(single.p25, 5.0);
    assert_eq!(single.median, 5.0);
    assert_eq!(single.p75, 5.0);
    assert_eq!(single.sample_stddev, None);

    let pair = summarize(&[1.0, 3.0]).unwrap();
    assert_eq!(pair.mean, 2.0);
    assert_eq!(pair.p25, 1.5);
    assert_eq!(pair.median, 2.0);
    assert_eq!(pair.p75, 2.5);
    // Sample variance = ((1 - 2)^2 + (3 - 2)^2) / (2 - 1) = 2.
    assert_close(pair.sample_stddev.unwrap(), 2.0_f64.sqrt(), 1e-12);

    assert_eq!(summarize(&[]), Err(StatsError::EmptyInput));
    assert_eq!(
        summarize(&[1.0, 2.0, f64::NEG_INFINITY]),
        Err(StatsError::NonFiniteInput { index: 2 })
    );
}

#[test]
fn sample_interval_uses_linear_interpolation_endpoints() {
    // Confidence 0.5 gives tail quantiles 0.25 and 0.75.
    let interval = sample_interval(&[1.0, 2.0, 3.0, 4.0], 0.5).unwrap();
    assert_eq!(
        interval,
        Interval {
            lower: 1.75,
            upper: 3.25
        }
    );
    assert_eq!(
        sample_interval(&[2.0], 0.9).unwrap(),
        Interval {
            lower: 2.0,
            upper: 2.0
        }
    );
    assert_eq!(sample_interval(&[], 0.95), Err(StatsError::EmptyInput));
    for bad in [0.0, 1.0, -0.5, 1.5, f64::NAN, f64::INFINITY] {
        assert_eq!(
            sample_interval(&[1.0, 2.0], bad),
            Err(StatsError::InvalidConfidence)
        );
    }
}

#[test]
fn paired_mean_difference_constant_effect_is_exact() {
    let control = vec![Some(10.0), Some(20.0), Some(30.0)];
    let intervention = vec![Some(12.5), Some(22.5), Some(32.5)];
    let config = BootstrapConfig::new(7, 100, 0.95).unwrap();
    let result = paired_mean_difference(&control, &intervention, &config).unwrap();
    assert_eq!(result.pairs_total, 3);
    assert_eq!(result.pairs_valid, 3);
    assert_eq!(result.pairs_excluded, 0);
    assert_eq!(result.control_missing, 0);
    assert_eq!(result.intervention_missing, 0);
    assert_eq!(result.both_missing, 0);
    assert_eq!(result.mean_difference, 2.5);
    // Every resample of constant differences has mean 2.5 exactly.
    assert_eq!(
        result.bootstrap_interval,
        Interval {
            lower: 2.5,
            upper: 2.5
        }
    );
    assert_eq!(result.confidence, 0.95);
    assert_eq!(result.resamples, 100);
    assert_eq!(result.bootstrap_seed, 7);
}

#[test]
fn paired_mean_difference_excludes_missing_pairs_listwise() {
    // Pair 0: 2 - 1 = 1; pair 3: 8 - 4 = 4. Pairs 1, 2, 4 are excluded.
    let control = vec![Some(1.0), None, Some(3.0), Some(4.0), None];
    let intervention = vec![Some(2.0), Some(9.0), None, Some(8.0), None];
    let config = BootstrapConfig::new(3, 50, 0.9).unwrap();
    let result = paired_mean_difference(&control, &intervention, &config).unwrap();
    assert_eq!(result.pairs_total, 5);
    assert_eq!(result.pairs_valid, 2);
    assert_eq!(result.pairs_excluded, 3);
    assert_eq!(result.control_missing, 1);
    assert_eq!(result.intervention_missing, 1);
    assert_eq!(result.both_missing, 1);
    // Excluded pairs are never imputed as zero; mean is (1 + 4) / 2.
    assert_eq!(result.mean_difference, 2.5);
    assert!(result.bootstrap_interval.lower >= 1.0);
    assert!(result.bootstrap_interval.upper <= 4.0);
    assert!(result.bootstrap_interval.lower <= result.bootstrap_interval.upper);

    // A single valid pair yields a degenerate interval, not fabricated
    // uncertainty.
    let control = vec![Some(1.0), None, Some(3.0), None];
    let intervention = vec![Some(2.5), Some(9.0), None, None];
    let single = paired_mean_difference(&control, &intervention, &config).unwrap();
    assert_eq!(single.pairs_total, 4);
    assert_eq!(single.pairs_valid, 1);
    assert_eq!(single.pairs_excluded, 3);
    assert_eq!(single.control_missing, 1);
    assert_eq!(single.intervention_missing, 1);
    assert_eq!(single.both_missing, 1);
    assert_eq!(single.mean_difference, 1.5);
    assert_eq!(
        single.bootstrap_interval,
        Interval {
            lower: 1.5,
            upper: 1.5
        }
    );
}

#[test]
fn paired_mean_difference_fails_closed_on_invalid_inputs() {
    let config = BootstrapConfig::new(1, 10, 0.95).unwrap();
    assert_eq!(
        paired_mean_difference(&[Some(1.0)], &[Some(1.0), Some(2.0)], &config),
        Err(StatsError::LengthMismatch {
            control: 1,
            intervention: 2
        })
    );
    assert_eq!(
        paired_mean_difference(
            &[Some(1.0), Some(f64::NAN)],
            &[Some(2.0), Some(3.0)],
            &config
        ),
        Err(StatsError::NonFiniteInput { index: 1 })
    );
    assert_eq!(
        paired_mean_difference(&[Some(1.0)], &[Some(f64::INFINITY)], &config),
        Err(StatsError::NonFiniteInput { index: 0 })
    );
    assert_eq!(
        paired_mean_difference(&[None, None], &[None, Some(1.0)], &config),
        Err(StatsError::NoValidPairs)
    );

    let zero_resamples = BootstrapConfig {
        seed: 1,
        resamples: 0,
        confidence: 0.95,
    };
    assert_eq!(
        paired_mean_difference(&[Some(1.0)], &[Some(2.0)], &zero_resamples),
        Err(StatsError::InvalidResamples)
    );
    let bad_confidence = BootstrapConfig {
        seed: 1,
        resamples: 10,
        confidence: 1.0,
    };
    assert_eq!(
        paired_mean_difference(&[Some(1.0)], &[Some(2.0)], &bad_confidence),
        Err(StatsError::InvalidConfidence)
    );

    assert_eq!(
        BootstrapConfig::new(1, 0, 0.95),
        Err(StatsError::InvalidResamples)
    );
    for bad in [0.0, 1.0, -0.25, 1.25, f64::NAN, f64::INFINITY] {
        assert_eq!(
            BootstrapConfig::new(1, 10, bad),
            Err(StatsError::InvalidConfidence)
        );
    }
}

#[test]
fn paired_bootstrap_is_deterministic_and_seed_sensitive() {
    let control = vec![Some(0.0); 8];
    let intervention = vec![
        Some(1.0),
        Some(2.0),
        Some(3.0),
        Some(4.0),
        Some(5.0),
        Some(6.0),
        Some(7.0),
        Some(8.0),
    ];
    let first_config = BootstrapConfig::new(11, 500, 0.95).unwrap();
    let first = paired_mean_difference(&control, &intervention, &first_config).unwrap();
    let repeated = paired_mean_difference(&control, &intervention, &first_config).unwrap();
    assert_eq!(first, repeated);
    assert_eq!(first.mean_difference, 4.5);
    assert!(first.bootstrap_interval.lower <= first.bootstrap_interval.upper);
    assert!(first.bootstrap_interval.lower >= 1.0);
    assert!(first.bootstrap_interval.upper <= 8.0);

    let second_config = BootstrapConfig::new(12, 500, 0.95).unwrap();
    let second = paired_mean_difference(&control, &intervention, &second_config).unwrap();
    assert_eq!(second.mean_difference, 4.5);
    assert_ne!(first.bootstrap_interval, second.bootstrap_interval);
}

#[test]
fn metric_bootstrap_seeds_are_domain_separated_and_deterministic() {
    // Independently computed with FNV-1a 64 over
    // "simlib.experiment.bootstrap.v1\0" + little-endian seed + metric name.
    assert_eq!(
        derive_metric_bootstrap_seed(42, "score"),
        0xefa7_938b_465d_fb8f
    );
    assert_eq!(
        derive_metric_bootstrap_seed(42, "latency"),
        0x39e4_379f_83b7_7aeb
    );
    assert_ne!(
        derive_metric_bootstrap_seed(42, "score"),
        derive_metric_bootstrap_seed(43, "score")
    );
    assert_eq!(
        derive_metric_bootstrap_seed(42, "score"),
        derive_metric_bootstrap_seed(42, "score")
    );
}

#[test]
fn sign_test_matches_hand_computed_binomial_tails() {
    let case = |diffs: Vec<f64>| {
        let (control, intervention) = paired_from_differences(&diffs);
        sign_test(&control, &intervention).unwrap()
    };

    // 8 positive, 2 negative out of 10:
    // 2 * (C(10,0) + C(10,1) + C(10,2)) / 2^10 = 112 / 1024.
    let mut diffs = vec![1.0; 8];
    diffs.extend([-1.0; 2]);
    let result = case(diffs);
    assert_eq!(result.pairs_total, 10);
    assert_eq!(result.pairs_valid, 10);
    assert_eq!(result.positive, 8);
    assert_eq!(result.negative, 2);
    assert_eq!(result.ties, 0);
    assert_eq!(result.tested, 10);
    assert_eq!(result.p_value, Some(0.109375));

    // 9 positive, 1 negative: 2 * (1 + 10) / 1024 = 22 / 1024.
    let mut diffs = vec![1.0; 9];
    diffs.push(-1.0);
    let result = case(diffs);
    assert_eq!((result.positive, result.negative), (9, 1));
    assert_eq!(result.p_value, Some(0.021484_375));

    // 5/5: two-sided tail reaches 1 and is clamped.
    let result = case(vec![1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0]);
    assert_eq!((result.positive, result.negative), (5, 5));
    assert_eq!(result.p_value, Some(1.0));

    // 3/0: 2 * C(3,0) / 2^3 = 0.25.
    assert_eq!(case(vec![1.0, 1.0, 1.0]).p_value, Some(0.25));
    // 3/1: 2 * (C(4,0) + C(4,1)) / 16 = 10 / 16.
    assert_eq!(case(vec![1.0, 1.0, 1.0, -1.0]).p_value, Some(0.625));
    assert_eq!(case(vec![-1.0, -1.0, -1.0]).p_value, Some(0.25));
    assert_eq!(case(vec![-1.0; 4]).p_value, Some(0.125));
}

#[test]
fn sign_test_excludes_ties_and_reports_them_separately() {
    let (control, intervention) = paired_from_differences(&[1.0, 1.0, 1.0, 0.0, 0.0]);
    let result = sign_test(&control, &intervention).unwrap();
    assert_eq!(result.pairs_valid, 5);
    assert_eq!(result.positive, 3);
    assert_eq!(result.negative, 0);
    assert_eq!(result.ties, 2);
    assert_eq!(result.tested, 3);
    assert_eq!(result.p_value, Some(0.25));

    let (control, intervention) = paired_from_differences(&[0.0, 0.0, 0.0]);
    let all_ties = sign_test(&control, &intervention).unwrap();
    assert_eq!(all_ties.pairs_valid, 3);
    assert_eq!(all_ties.positive, 0);
    assert_eq!(all_ties.negative, 0);
    assert_eq!(all_ties.ties, 3);
    assert_eq!(all_ties.tested, 0);
    assert_eq!(all_ties.p_value, None);
}

#[test]
fn sign_test_counts_missing_pairs_and_rejects_invalid_inputs() {
    let control = vec![Some(0.0), None, Some(0.0)];
    let intervention = vec![Some(1.0), Some(2.0), None];
    let result = sign_test(&control, &intervention).unwrap();
    assert_eq!(result.pairs_total, 3);
    assert_eq!(result.pairs_valid, 1);
    assert_eq!(result.pairs_excluded, 2);
    assert_eq!(result.positive, 1);
    assert_eq!(result.negative, 0);
    assert_eq!(result.ties, 0);
    assert_eq!(result.tested, 1);
    assert_eq!(result.p_value, Some(1.0));

    assert_eq!(
        sign_test(&[Some(1.0)], &[Some(1.0), Some(2.0)]),
        Err(StatsError::LengthMismatch {
            control: 1,
            intervention: 2
        })
    );
    assert_eq!(
        sign_test(&[Some(1.0), Some(f64::NAN)], &[Some(2.0), Some(3.0)]),
        Err(StatsError::NonFiniteInput { index: 1 })
    );
    assert_eq!(
        sign_test(&[Some(1.0)], &[Some(f64::NEG_INFINITY)]),
        Err(StatsError::NonFiniteInput { index: 0 })
    );
}

fn reference_sign_p_exact(positive: u64, negative: u64) -> f64 {
    let total = positive + negative;
    let k = positive.min(negative);
    let mut binomial: u128 = 1;
    let mut tail: u128 = 1;
    for j in 1..=k {
        binomial = binomial * u128::from(total - j + 1) / u128::from(j);
        tail += binomial;
    }
    (2.0 * tail as f64 / 2.0_f64.powi(total as i32)).min(1.0)
}

fn reference_sign_p_float(positive: u64, negative: u64) -> f64 {
    let total = positive + negative;
    let k = positive.min(negative);
    let mut term = 1.0_f64;
    let mut tail = 1.0_f64;
    for j in 1..=k {
        term *= (total - j + 1) as f64 / j as f64;
        tail += term;
    }
    (2.0 * tail / 2.0_f64.powi(total as i32)).min(1.0)
}

#[test]
fn sign_test_larger_seeded_population_matches_independent_tail_sums() {
    // Exact integer branch at the documented n = 120 boundary.
    let mut differences = vec![1.0; 80];
    differences.extend(vec![-1.0; 40]);
    let (control, intervention) = paired_from_differences(&differences);
    let boundary = sign_test(&control, &intervention).unwrap();
    assert_eq!(boundary.tested, 120);
    assert_eq!(boundary.p_value, Some(reference_sign_p_exact(80, 40)));

    // Log-space branch above 120 tested pairs, seeded synthetic population.
    let mut rng = Rng::from_raw_state(0x1234_5678_9abc_def0);
    let mut differences = Vec::with_capacity(200);
    for _ in 0..200 {
        let value = (rng.next_u64() % 11) as i64 - 5;
        differences.push(value as f64);
    }
    let (control, intervention) = paired_from_differences(&differences);
    let result = sign_test(&control, &intervention).unwrap();
    let positive = differences.iter().filter(|&&d| d > 0.0).count() as u64;
    let negative = differences.iter().filter(|&&d| d < 0.0).count() as u64;
    let ties = differences.iter().filter(|&&d| d == 0.0).count() as u64;
    assert_eq!(result.positive, positive);
    assert_eq!(result.negative, negative);
    assert_eq!(result.ties, ties);
    assert_eq!(result.tested, positive + negative);
    assert_eq!(result.pairs_valid as u64, positive + negative + ties);
    assert!(result.tested > 120);
    let expected = reference_sign_p_float(positive, negative);
    assert_close(result.p_value.unwrap(), expected, 1e-10);
    assert!((0.0..=1.0).contains(&result.p_value.unwrap()));
}

#[test]
fn wilson_interval_exact_fixed_z_fixtures() {
    // z = 2, n = 10, p = 0.5:
    // centre = (0.5 + 4/20) / (1 + 4/10) = 0.5
    // margin = 2 * sqrt(0.25/10 + 4/400) / 1.4
    let interval = wilson_interval_with_z(5, 10, 2.0).unwrap();
    assert_close(interval.lower, 0.232_738_758_087_575_6, 1e-12);
    assert_close(interval.upper, 0.767_261_241_912_424_4, 1e-12);

    // 0/10 with z = 2 lowers to exactly zero and upper = 2/7.
    let zero = wilson_interval_with_z(0, 10, 2.0).unwrap();
    assert_eq!(zero.lower, 0.0);
    assert_close(zero.upper, 2.0 / 7.0, 1e-12);

    // 10/10 with z = 2 is the mirror image: lower = 5/7, upper = 1.
    let full = wilson_interval_with_z(10, 10, 2.0).unwrap();
    assert_close(full.lower, 5.0 / 7.0, 1e-12);
    assert_eq!(full.upper, 1.0);

    // z = 0 collapses to the point estimate.
    assert_eq!(
        wilson_interval_with_z(1, 2, 0.0).unwrap(),
        Interval {
            lower: 0.5,
            upper: 0.5
        }
    );
    assert_eq!(
        wilson_interval_with_z(0, 1, 0.0).unwrap(),
        Interval {
            lower: 0.0,
            upper: 0.0
        }
    );
}

#[test]
fn confidence_z_matches_known_normal_quantiles() {
    let cases = [
        (0.5, 0.674_489_750_196_081_7),
        (0.9, 1.644_853_626_951_472_2),
        (0.95, 1.959_963_984_540_054),
        (0.99, 2.575_829_303_548_900_4),
        (0.999, 3.290_526_731_491_894_5),
    ];
    for (confidence, expected) in cases {
        assert_close(confidence_z(confidence).unwrap(), expected, 1e-7);
    }
    for bad in [0.0, 1.0, -0.5, 1.5, f64::NAN, f64::INFINITY] {
        assert_eq!(confidence_z(bad), Err(StatsError::InvalidConfidence));
    }
}

fn reference_wilson(successes: u64, trials: u64, z: f64) -> Interval {
    let n = trials as f64;
    let p = successes as f64 / n;
    let z2 = z * z;
    let denominator = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denominator;
    let margin = z * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt() / denominator;
    Interval {
        lower: (center - margin).max(0.0),
        upper: (center + margin).min(1.0),
    }
}

#[test]
fn wilson_interval_uses_confidence_z_and_stays_nested_in_confidence() {
    let interval = wilson_interval(5, 10, 0.95).unwrap();
    let expected = reference_wilson(5, 10, confidence_z(0.95).unwrap());
    assert_close(interval.lower, expected.lower, 1e-12);
    assert_close(interval.upper, expected.upper, 1e-12);
    // Compare against the true normal quantile with the documented
    // approximation tolerance (~1e-9 relative).
    assert_close(interval.lower, 0.236_593_090_512_564, 1e-8);
    assert_close(interval.upper, 0.763_406_909_487_436_1, 1e-8);

    let zero = wilson_interval(0, 10, 0.95).unwrap();
    assert_eq!(zero.lower, 0.0);
    assert_close(zero.upper, 0.277_532_799_862_889_2, 1e-8);
}

#[test]
fn wilson_interval_larger_seeded_population_properties() {
    let mut rng = Rng::from_raw_state(0x0bad_c0de_1234_5678);
    let trials = [1_u64, 5, 17, 100, 250];
    for n in trials {
        let successes = rng.next_u64() % (n + 1);
        let p = successes as f64 / n as f64;
        let mut previous: Option<Interval> = None;
        for confidence in [0.8, 0.9, 0.95, 0.99] {
            let interval = wilson_interval(successes, n, confidence).unwrap();
            assert!(0.0 <= interval.lower);
            assert!(interval.lower <= p + 1e-12);
            assert!(p - 1e-12 <= interval.upper);
            assert!(interval.upper <= 1.0);
            let reference = reference_wilson(successes, n, confidence_z(confidence).unwrap());
            assert_close(interval.lower, reference.lower, 1e-12);
            assert_close(interval.upper, reference.upper, 1e-12);
            if let Some(outer) = previous {
                // Higher confidence yields a superset interval.
                assert!(interval.lower <= outer.lower + 1e-12);
                assert!(interval.upper >= outer.upper - 1e-12);
            }
            previous = Some(interval);
        }
    }
}

#[test]
fn wilson_interval_rejects_invalid_inputs() {
    assert_eq!(wilson_interval_with_z(1, 0, 2.0), Err(StatsError::NoTrials));
    assert_eq!(
        wilson_interval_with_z(11, 10, 2.0),
        Err(StatsError::SuccessesExceedTrials {
            successes: 11,
            trials: 10
        })
    );
    for bad_z in [-1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            wilson_interval_with_z(5, 10, bad_z),
            Err(StatsError::InvalidZ)
        );
    }
    for bad_confidence in [0.0, 1.0, -0.1, 2.0, f64::NAN] {
        assert_eq!(
            wilson_interval(5, 10, bad_confidence),
            Err(StatsError::InvalidConfidence)
        );
    }
    assert_eq!(
        wilson_interval(11, 10, 0.95),
        Err(StatsError::SuccessesExceedTrials {
            successes: 11,
            trials: 10
        })
    );
    assert_eq!(wilson_interval(0, 0, 0.95), Err(StatsError::NoTrials));
}

#[test]
fn multiple_comparison_adjustments_match_hand_computed_values() {
    let p_values = [0.01, 0.04, 0.03, 0.005];
    assert_eq!(
        adjust_p_values(&p_values, MultipleComparison::None).unwrap(),
        p_values
    );
    // Bonferroni multiplies by family size 4.
    assert_eq!(
        adjust_p_values(&p_values, MultipleComparison::Bonferroni).unwrap(),
        vec![0.04, 0.16, 0.12, 0.02]
    );
    // Holm step-down: sorted 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06,
    // 0.04*1=0.04 raised to running max 0.06.
    let holm = adjust_p_values(&p_values, MultipleComparison::HolmBonferroni).unwrap();
    assert_eq!(holm, vec![0.03, 0.06, 0.06, 0.02]);

    // Values clamp at one.
    assert_eq!(
        adjust_p_values(&[0.6, 0.5], MultipleComparison::Bonferroni).unwrap(),
        vec![1.0, 1.0]
    );
    assert_eq!(
        adjust_p_values(&[0.6, 0.5], MultipleComparison::HolmBonferroni).unwrap(),
        vec![1.0, 1.0]
    );
    // Ties are ordered by input index before the step-down multipliers.
    assert_eq!(
        adjust_p_values(&[0.02, 0.02, 0.01], MultipleComparison::HolmBonferroni).unwrap(),
        vec![0.04, 0.04, 0.03]
    );
    assert_eq!(
        adjust_p_values(&[], MultipleComparison::HolmBonferroni).unwrap(),
        Vec::<f64>::new()
    );
    for method in [
        MultipleComparison::None,
        MultipleComparison::Bonferroni,
        MultipleComparison::HolmBonferroni,
    ] {
        assert_eq!(adjust_p_values(&[], method).unwrap(), Vec::<f64>::new());
    }
}

#[test]
fn multiple_comparison_rejects_invalid_p_values() {
    assert_eq!(
        adjust_p_values(&[0.1, -0.01], MultipleComparison::HolmBonferroni),
        Err(StatsError::InvalidPValue { index: 1 })
    );
    assert_eq!(
        adjust_p_values(&[f64::NAN], MultipleComparison::Bonferroni),
        Err(StatsError::InvalidPValue { index: 0 })
    );
    assert_eq!(
        adjust_p_values(&[0.5, 1.1], MultipleComparison::None),
        Err(StatsError::InvalidPValue { index: 1 })
    );
    assert_eq!(
        adjust_p_values(&[f64::INFINITY], MultipleComparison::None),
        Err(StatsError::InvalidPValue { index: 0 })
    );
}

#[test]
fn multiple_comparison_larger_seeded_properties() {
    let mut rng = Rng::from_raw_state(0x00c0_ffee_0000_0001);
    let family: Vec<f64> = (0..20)
        .map(|_| (rng.next_u64() % 10_001) as f64 / 10_000.0)
        .collect();
    let none = adjust_p_values(&family, MultipleComparison::None).unwrap();
    let bonferroni = adjust_p_values(&family, MultipleComparison::Bonferroni).unwrap();
    let holm = adjust_p_values(&family, MultipleComparison::HolmBonferroni).unwrap();
    for index in 0..family.len() {
        assert_eq!(none[index], family[index]);
        assert_close(bonferroni[index], (family[index] * 20.0).min(1.0), 1e-15);
        assert!(holm[index] >= family[index] - 1e-15);
        assert!(holm[index] <= bonferroni[index] + 1e-15);
        assert!((0.0..=1.0).contains(&holm[index]));
        assert!((0.0..=1.0).contains(&bonferroni[index]));
    }
    // Holm adjusted values are nondecreasing when sorted by raw p-value.
    let mut order: Vec<(f64, f64)> = family.iter().copied().zip(holm.iter().copied()).collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0));
    for pair in order.windows(2) {
        assert!(pair[0].1 <= pair[1].1 + 1e-15);
    }
}

#[test]
fn correlated_episodes_must_be_aggregated_to_seed_level_units() {
    // Two independent seeds, five correlated episodes per seed. Averaging
    // within each seed gives one observation per seed.
    let mut seed_differences = Vec::new();
    for seed_episodes_intervention in [[1.0_f64; 5], [1.0_f64; 5]] {
        let mut intervention_sum = 0.0;
        for value in seed_episodes_intervention {
            intervention_sum += value;
        }
        seed_differences.push(intervention_sum / 5.0);
    }
    assert_eq!(seed_differences, vec![1.0, 1.0]);

    let control = seed_differences
        .iter()
        .map(|_| Some(0.0))
        .collect::<Vec<_>>();
    let intervention = seed_differences
        .iter()
        .map(|&d| Some(d))
        .collect::<Vec<_>>();
    let seed_level = sign_test(&control, &intervention).unwrap();
    assert_eq!(seed_level.pairs_valid, 2);
    assert_eq!(seed_level.tested, 2);
    assert_eq!(seed_level.p_value, Some(0.5));

    // Treating the ten correlated episodes as independent replications would
    // falsely report p = 2 / 2^10 = 0.001953125; that pseudo-replication is
    // rejected by the seed-level unit contract.
    let pooled = sign_test(&[Some(0.0); 10], &[Some(1.0); 10]).unwrap();
    assert_eq!(pooled.tested, 10);
    assert_eq!(pooled.p_value, Some(0.001_953_125));
    assert!(pooled.p_value.unwrap() < seed_level.p_value.unwrap());
}
