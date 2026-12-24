//! Versioned legacy estimator adapter tests.

use sim_experiment::legacy::{
    Estimator, legacy_paired_mean_difference, legacy_percentile, legacy_sample_interval,
    legacy_sign_test, legacy_summarize,
};
use sim_experiment::manifest::EstimatorVersion;
use sim_experiment::stats::{
    BootstrapConfig, Interval, MultipleComparison, PairedDifference, SignTestResult, StatsError,
    adjust_p_values, confidence_z, paired_mean_difference, percentile, sample_interval, sign_test,
    summarize, wilson_interval, wilson_interval_with_z,
};

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

fn some(values: &[f64]) -> Vec<Option<f64>> {
    values.iter().copied().map(Some).collect()
}

/// Independent SplitMix64 reference matching the documented generator.
struct ReferenceSplitMix64 {
    state: u64,
}

impl ReferenceSplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn legacy_reference_interval(
    differences: &[f64],
    seed: u64,
    resamples: u32,
    confidence: f64,
) -> Interval {
    let mut rng = ReferenceSplitMix64::new(seed);
    let mut means = Vec::with_capacity(resamples as usize);
    for _ in 0..resamples {
        let mut sum = 0.0;
        for _ in 0..differences.len() {
            let index = (rng.next_u64() % differences.len() as u64) as usize;
            sum += differences[index];
        }
        means.push(sum / differences.len() as f64);
    }
    means.sort_by(|a, b| a.total_cmp(b));
    let n = means.len();
    let rank = |q: f64| -> f64 {
        let raw = (q * n as f64).ceil();
        let clamped = if raw < 1.0 {
            1
        } else if raw > n as f64 {
            n
        } else {
            raw as usize
        };
        means[clamped - 1]
    };
    let tail = (1.0 - confidence) / 2.0;
    Interval {
        lower: rank(tail),
        upper: rank(1.0 - tail),
    }
}

#[test]
fn estimator_selector_maps_manifest_versions_explicitly() {
    assert_eq!(
        Estimator::from_version(EstimatorVersion::StandardV1),
        Estimator::StandardV1
    );
    assert_eq!(
        Estimator::from_version(EstimatorVersion::LegacyV1),
        Estimator::LegacyV1
    );
    assert_eq!(
        Estimator::StandardV1.version(),
        EstimatorVersion::StandardV1
    );
    assert_eq!(Estimator::LegacyV1.version(), EstimatorVersion::LegacyV1);
    assert_eq!(EstimatorVersion::StandardV1.as_str(), "standard_v1");
    assert_eq!(EstimatorVersion::LegacyV1.as_str(), "legacy_v1");
}

#[test]
fn percentile_conventions_differ_on_hand_computed_fixtures() {
    // Standard linear interpolation (R type 7) vs legacy nearest-rank.
    let values = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(percentile(&values, 0.25).unwrap(), 1.75);
    assert_eq!(percentile(&values, 0.50).unwrap(), 2.5);
    assert_eq!(percentile(&values, 0.75).unwrap(), 3.25);
    assert_eq!(legacy_percentile(&values, 0.25).unwrap(), 1.0);
    assert_eq!(legacy_percentile(&values, 0.50).unwrap(), 2.0);
    assert_eq!(legacy_percentile(&values, 0.75).unwrap(), 3.0);

    // Endpoints agree at q = 0 and q = 1.
    for q in [0.0, 1.0] {
        assert_eq!(
            percentile(&values, q).unwrap(),
            legacy_percentile(&values, q).unwrap()
        );
    }

    // Three values at q = 0.9: standard interpolates to 28, legacy snaps up to
    // the third order statistic.
    let three = [10.0, 20.0, 30.0];
    assert_eq!(percentile(&three, 0.9).unwrap(), 28.0);
    assert_eq!(legacy_percentile(&three, 0.9).unwrap(), 30.0);

    // Five values: 0.2 snaps to rank 1, 0.21 snaps to rank 2.
    let five = [1.0, 2.0, 3.0, 4.0, 5.0];
    assert_eq!(legacy_percentile(&five, 0.2).unwrap(), 1.0);
    assert_eq!(legacy_percentile(&five, 0.21).unwrap(), 2.0);

    // Selector dispatch matches the free functions and preserves conventions.
    for q in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] {
        assert_eq!(
            Estimator::StandardV1.percentile(&values, q).unwrap(),
            percentile(&values, q).unwrap()
        );
        assert_eq!(
            Estimator::LegacyV1.percentile(&values, q).unwrap(),
            legacy_percentile(&values, q).unwrap()
        );
    }
    assert_ne!(
        Estimator::StandardV1.percentile(&values, 0.25).unwrap(),
        Estimator::LegacyV1.percentile(&values, 0.25).unwrap()
    );
}

#[test]
fn legacy_summarize_uses_nearest_rank_quartiles() {
    let values = [1.0, 2.0, 3.0, 4.0];
    let standard = summarize(&values).unwrap();
    let legacy = legacy_summarize(&values).unwrap();
    assert_eq!(legacy.count, 4);
    assert_eq!(standard.count, 4);
    assert_eq!(legacy.min, 1.0);
    assert_eq!(legacy.max, 4.0);
    assert_eq!(legacy.mean, 2.5);
    assert_eq!(legacy.p25, 1.0);
    assert_eq!(legacy.median, 2.0);
    assert_eq!(legacy.p75, 3.0);
    assert_eq!(standard.p25, 1.75);
    assert_eq!(standard.median, 2.5);
    assert_eq!(standard.p75, 3.25);
    assert_close(legacy.sample_stddev.unwrap(), (5.0_f64 / 3.0).sqrt(), 1e-12);
    assert_eq!(legacy.sample_stddev, standard.sample_stddev);
    assert_eq!(
        Estimator::LegacyV1.summarize(&values).unwrap(),
        legacy_summarize(&values).unwrap()
    );
    assert_eq!(Estimator::StandardV1.summarize(&values).unwrap(), standard);

    let single = legacy_summarize(&[7.0]).unwrap();
    assert_eq!(single.sample_stddev, None);
    assert_eq!(single.p25, 7.0);
    assert_eq!(single.median, 7.0);
    assert_eq!(single.p75, 7.0);
}

#[test]
fn legacy_sample_interval_uses_nearest_rank_endpoints() {
    let values = [1.0, 2.0, 3.0, 4.0];
    // confidence 0.5 -> tail 0.25 -> legacy ranks 1 and 3.
    assert_eq!(
        legacy_sample_interval(&values, 0.5).unwrap(),
        Interval {
            lower: 1.0,
            upper: 3.0,
        }
    );
    assert_eq!(
        sample_interval(&values, 0.5).unwrap(),
        Interval {
            lower: 1.75,
            upper: 3.25,
        }
    );

    // Ten values, confidence 0.9: nearest-rank endpoints are min and max;
    // linear interpolation gives 1.45 and 9.55.
    let ten: Vec<f64> = (1..=10).map(f64::from).collect();
    assert_eq!(
        legacy_sample_interval(&ten, 0.9).unwrap(),
        Interval {
            lower: 1.0,
            upper: 10.0,
        }
    );
    let interpolated = sample_interval(&ten, 0.9).unwrap();
    assert_close(interpolated.lower, 1.45, 1e-12);
    assert_close(interpolated.upper, 9.55, 1e-12);

    assert_eq!(
        Estimator::LegacyV1.sample_interval(&values, 0.5).unwrap(),
        legacy_sample_interval(&values, 0.5).unwrap()
    );
    assert_eq!(
        Estimator::StandardV1.sample_interval(&values, 0.5).unwrap(),
        sample_interval(&values, 0.5).unwrap()
    );
}

#[test]
fn legacy_sign_test_folds_ties_into_non_positive_side() {
    // Nine positive differences and one tie: control all zero, intervention
    // nine ones and one zero.
    let mut intervention = vec![1.0; 9];
    intervention.push(0.0);
    let control = vec![0.0; 10];
    let standard = sign_test(&some(&control), &some(&intervention)).unwrap();
    let legacy = legacy_sign_test(&some(&control), &some(&intervention)).unwrap();

    // Standard: ties excluded, tested 9, p = 2 * C(9,0) / 2^9 = 2/512.
    assert_eq!(standard.positive, 9);
    assert_eq!(standard.negative, 0);
    assert_eq!(standard.ties, 1);
    assert_eq!(standard.tested, 9);
    assert_eq!(standard.p_value, Some(2.0 / 512.0));

    // Legacy: tie folded into non-positive side, tested 10,
    // p = 2 * (C(10,0) + C(10,1)) / 2^10 = 22/1024.
    assert_eq!(legacy.positive, 9);
    assert_eq!(legacy.negative, 0);
    assert_eq!(legacy.ties, 1);
    assert_eq!(legacy.tested, 10);
    assert_eq!(legacy.pairs_valid, 10);
    assert_eq!(legacy.p_value, Some(22.0 / 1024.0));

    assert_eq!(
        Estimator::LegacyV1
            .sign_test(&some(&control), &some(&intervention))
            .unwrap(),
        legacy
    );
    assert_eq!(
        Estimator::StandardV1
            .sign_test(&some(&control), &some(&intervention))
            .unwrap(),
        standard
    );

    // All ties: standard has no testable pairs, legacy tests three ties.
    let ties_control = vec![0.0; 3];
    let ties_intervention = vec![0.0; 3];
    let standard_ties = sign_test(&some(&ties_control), &some(&ties_intervention)).unwrap();
    let legacy_ties = legacy_sign_test(&some(&ties_control), &some(&ties_intervention)).unwrap();
    assert_eq!(standard_ties.tested, 0);
    assert_eq!(standard_ties.p_value, None);
    assert_eq!(legacy_ties.positive, 0);
    assert_eq!(legacy_ties.negative, 0);
    assert_eq!(legacy_ties.ties, 3);
    assert_eq!(legacy_ties.tested, 3);
    assert_eq!(legacy_ties.p_value, Some(0.25));
}

#[test]
fn legacy_paired_mean_difference_matches_reference_modulo_resampling() {
    // Differences [0, 0, 0, 100]: mean 25.
    let control = some(&[0.0, 0.0, 0.0, 0.0]);
    let intervention = some(&[0.0, 0.0, 0.0, 100.0]);
    let config = BootstrapConfig::new(7, 120, 0.9).unwrap();
    let result = legacy_paired_mean_difference(&control, &intervention, &config).unwrap();
    let expected_interval = legacy_reference_interval(&[0.0, 0.0, 0.0, 100.0], 7, 120, 0.9);
    assert_eq!(result.pairs_total, 4);
    assert_eq!(result.pairs_valid, 4);
    assert_eq!(result.pairs_excluded, 0);
    assert_eq!(result.mean_difference, 25.0);
    assert_eq!(result.bootstrap_seed, 7);
    assert_eq!(result.resamples, 120);
    assert_eq!(result.confidence, 0.9);
    assert_eq!(result.bootstrap_interval, expected_interval);
    assert!(result.bootstrap_interval.lower <= result.mean_difference);
    assert!(result.mean_difference <= result.bootstrap_interval.upper);

    // Determinism and selector dispatch.
    let again = legacy_paired_mean_difference(&control, &intervention, &config).unwrap();
    assert_eq!(result, again);
    let via_estimator = Estimator::LegacyV1
        .paired_mean_difference(&control, &intervention, &config)
        .unwrap();
    assert_eq!(via_estimator, result);
    let standard = paired_mean_difference(&control, &intervention, &config).unwrap();
    assert_eq!(
        Estimator::StandardV1
            .paired_mean_difference(&control, &intervention, &config)
            .unwrap(),
        standard
    );
    assert_eq!(standard.mean_difference, 25.0);
    // Nearest-rank endpoints sit at or below the interpolated endpoints.
    assert!(expected_interval.lower <= standard.bootstrap_interval.lower);
    assert!(expected_interval.upper <= standard.bootstrap_interval.upper);

    // Constant differences give a degenerate exact interval under both.
    let constant_control = some(&[10.0, 20.0, 30.0]);
    let constant_intervention = some(&[15.0, 25.0, 35.0]);
    let legacy_constant =
        legacy_paired_mean_difference(&constant_control, &constant_intervention, &config).unwrap();
    assert_eq!(legacy_constant.mean_difference, 5.0);
    assert_eq!(
        legacy_constant.bootstrap_interval,
        Interval {
            lower: 5.0,
            upper: 5.0,
        }
    );
}

#[test]
fn legacy_shared_formulas_match_standard_estimators() {
    let legacy_wilson = Estimator::LegacyV1.wilson_interval(5, 10, 0.95).unwrap();
    let standard_wilson = Estimator::StandardV1.wilson_interval(5, 10, 0.95).unwrap();
    assert_eq!(legacy_wilson, standard_wilson);
    assert_eq!(legacy_wilson, wilson_interval(5, 10, 0.95).unwrap());
    assert_eq!(
        legacy_wilson,
        wilson_interval_with_z(5, 10, confidence_z(0.95).unwrap()).unwrap()
    );
    // The inverse-normal approximation agrees with the true 95% quantile to
    // roughly 1e-9 relative.
    assert_close(legacy_wilson.lower, 0.236_593_090_512_564, 1e-8);
    assert_close(legacy_wilson.upper, 0.763_406_909_487_436_1, 1e-8);

    let p_values = [0.04, 0.01];
    assert_eq!(
        Estimator::LegacyV1
            .adjust_p_values(&p_values, MultipleComparison::HolmBonferroni)
            .unwrap(),
        adjust_p_values(&p_values, MultipleComparison::HolmBonferroni).unwrap()
    );
    assert_eq!(
        Estimator::LegacyV1
            .adjust_p_values(&p_values, MultipleComparison::HolmBonferroni)
            .unwrap(),
        vec![0.04, 0.02]
    );
}

#[test]
fn legacy_adapters_fail_closed_on_invalid_inputs() {
    assert_eq!(
        legacy_percentile(&[], 0.5).unwrap_err(),
        StatsError::EmptyInput
    );
    assert_eq!(
        legacy_percentile(&[1.0], 1.5).unwrap_err(),
        StatsError::InvalidQuantile
    );
    assert_eq!(
        legacy_percentile(&[f64::NAN], 0.5).unwrap_err(),
        StatsError::NonFiniteInput { index: 0 }
    );
    assert_eq!(legacy_summarize(&[]).unwrap_err(), StatsError::EmptyInput);
    assert_eq!(
        legacy_summarize(&[f64::INFINITY]).unwrap_err(),
        StatsError::NonFiniteInput { index: 0 }
    );
    assert_eq!(
        legacy_sample_interval(&[1.0], 1.0).unwrap_err(),
        StatsError::InvalidConfidence
    );
    assert_eq!(
        legacy_sample_interval(&[], 0.95).unwrap_err(),
        StatsError::EmptyInput
    );

    let config = BootstrapConfig::new(1, 10, 0.95).unwrap();
    assert_eq!(
        legacy_paired_mean_difference(&[Some(1.0)], &[Some(1.0), Some(2.0)], &config).unwrap_err(),
        StatsError::LengthMismatch {
            control: 1,
            intervention: 2,
        }
    );
    assert_eq!(
        legacy_paired_mean_difference(&[None], &[None], &config).unwrap_err(),
        StatsError::NoValidPairs
    );
    assert_eq!(
        legacy_sign_test(&[Some(f64::NAN)], &[Some(1.0)]).unwrap_err(),
        StatsError::NonFiniteInput { index: 0 }
    );
    assert_eq!(
        Estimator::LegacyV1
            .sign_test(&[Some(1.0)], &[Some(1.0), Some(2.0)])
            .unwrap_err(),
        StatsError::LengthMismatch {
            control: 1,
            intervention: 2,
        }
    );
}

#[test]
fn legacy_sign_test_result_shape_is_shared() {
    let control = some(&[0.0, 1.0]);
    let intervention = some(&[1.0, 1.0]);
    let legacy = legacy_sign_test(&control, &intervention).unwrap();
    let _expected: SignTestResult = legacy;
    assert_eq!(legacy.pairs_total, 2);
    assert_eq!(legacy.pairs_valid, 2);
    assert_eq!(legacy.pairs_excluded, 0);
    assert_eq!(legacy.tested, 2);

    let paired: PairedDifference = legacy_paired_mean_difference(
        &control,
        &intervention,
        &BootstrapConfig::new(3, 50, 0.95).unwrap(),
    )
    .unwrap();
    assert_eq!(paired.pairs_valid, 2);
    assert_eq!(paired.mean_difference, 0.5);
}
