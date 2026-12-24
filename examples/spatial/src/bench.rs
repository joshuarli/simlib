//! Deterministic workload measurement for the spatial grid.
//!
//! The benchmark does not record wall-clock time. It measures the exact
//! deterministic work a fixed seed cohort performs so measurements are
//! reproducible offline and comparable across hosts. `sim-experiment`
//! statistics helpers summarize the per-seed work samples, quantify the
//! paired rain-versus-baseline difference with a bootstrap interval, run an
//! exact sign test and apply a predeclared multiplicity adjustment.

use sim_experiment::canonical::{CANONICAL_DECIMAL_PLACES, JsonError, JsonWriter, fnv1a64_digest};
use sim_experiment::stats::{
    BootstrapConfig, Interval, MultipleComparison, PairedDifference, SignTestResult, StatsError,
    Summary, adjust_p_values, paired_mean_difference, percentile, sample_interval, sign_test,
    summarize,
};

use crate::SpatialError;
use crate::model::{WeatherPolicy, outcome, run};

/// Schema identifier of the canonical standalone measurement document.
pub const MEASUREMENT_SCHEMA: &str = "spatial.synthetic.measurement/1";

/// Ticks simulated for every workload seed.
pub const WORKLOAD_TICKS: u32 = 48;

/// Fixed synthetic seed cohort measured for both policies.
pub const WORKLOAD_SEEDS: [u64; 8] = [5_101, 5_102, 5_103, 5_104, 5_105, 5_106, 5_107, 5_108];

/// Seed of the deterministic bootstrap resampling stream.
pub const BOOTSTRAP_SEED: u64 = 9_101;

/// Number of bootstrap resamples.
pub const BOOTSTRAP_RESAMPLES: u32 = 256;

/// Confidence level of the paired bootstrap interval.
pub const BOOTSTRAP_CONFIDENCE: f64 = 0.95;

/// Confidence level of the per-policy sample intervals.
pub const SAMPLE_INTERVAL_CONFIDENCE: f64 = 0.90;

/// Quantile reported as the tail measurement.
pub const TAIL_QUANTILE: f64 = 0.95;

/// Metric names in canonical report order.
pub const METRIC_NAMES: [&str; 6] = [
    "events_processed",
    "events_scheduled",
    "rain_events",
    "ignitions",
    "burned_tiles",
    "canopies_removed",
];

/// Summary statistics of one policy's samples for one metric.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricStats {
    /// Count, mean, extrema, quartiles and sample standard deviation.
    pub summary: Summary,
    /// 95th percentile of the samples.
    pub p95: f64,
    /// 90% linear-interpolation sample interval.
    pub interval: Interval,
}

/// Paired baseline-versus-rain measurement of one metric.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricComparison {
    /// Metric identifier.
    pub name: String,
    /// Baseline-policy samples.
    pub baseline: MetricStats,
    /// Rain-policy samples.
    pub rain: MetricStats,
    /// Paired bootstrap mean difference (`rain - baseline`).
    pub paired: PairedDifference,
    /// Exact two-sided sign test on paired differences.
    pub sign: SignTestResult,
}

/// Complete deterministic measurement report.
#[derive(Debug, Clone, PartialEq)]
pub struct MeasurementSummary {
    /// Ticks simulated for every seed.
    pub ticks: u32,
    /// Fixed synthetic seed cohort.
    pub seeds: Vec<u64>,
    /// Per-metric paired comparisons in canonical order.
    pub metrics: Vec<MetricComparison>,
    /// Raw p-values aligned with `metrics`; `None` when no nonzero pair tested.
    pub raw_p_values: Vec<Option<f64>>,
    /// Holm-Bonferroni adjusted p-values aligned with `metrics`.
    pub adjusted_p_values: Vec<f64>,
    /// Multiplicity strategy applied to the raw p-values.
    pub multiplicity: MultipleComparison,
    /// Bootstrap configuration used for paired intervals.
    pub bootstrap: BootstrapConfig,
}

impl MetricStats {
    fn from_samples(samples: &[f64]) -> Result<Self, StatsError> {
        Ok(Self {
            summary: summarize(samples)?,
            p95: percentile(samples, TAIL_QUANTILE)?,
            interval: sample_interval(samples, SAMPLE_INTERVAL_CONFIDENCE)?,
        })
    }
}

/// Measures the fixed synthetic workload cohort under both weather policies.
///
/// # Errors
///
/// Returns [`SpatialError`] when model execution or a statistics helper
/// rejects its inputs.
pub fn measure_workloads() -> Result<MeasurementSummary, SpatialError> {
    let mut baseline_metrics: Vec<Vec<f64>> = vec![Vec::new(); METRIC_NAMES.len()];
    let mut rain_metrics: Vec<Vec<f64>> = vec![Vec::new(); METRIC_NAMES.len()];

    for &seed in &WORKLOAD_SEEDS {
        for (policy, target) in [
            (WeatherPolicy::Baseline, &mut baseline_metrics),
            (WeatherPolicy::Rain, &mut rain_metrics),
        ] {
            let result = run(seed, policy, WORKLOAD_TICKS)?;
            let derived = outcome(&result.state, &result.counters)?;
            target[0].push(result.counters.events_popped as f64);
            target[1].push(result.counters.events_scheduled as f64);
            target[2].push(f64::from(derived.rain_events));
            target[3].push(f64::from(derived.ignitions));
            target[4].push(f64::from(derived.burned_tiles));
            target[5].push(result.counters.canopies_removed as f64);
        }
    }

    let bootstrap =
        BootstrapConfig::new(BOOTSTRAP_SEED, BOOTSTRAP_RESAMPLES, BOOTSTRAP_CONFIDENCE)?;
    let mut metrics = Vec::with_capacity(METRIC_NAMES.len());
    let mut raw_p_values = Vec::with_capacity(METRIC_NAMES.len());
    let mut p_for_adjustment = Vec::with_capacity(METRIC_NAMES.len());

    for (index, name) in METRIC_NAMES.iter().enumerate() {
        let baseline = &baseline_metrics[index];
        let rain = &rain_metrics[index];
        let baseline_stats = MetricStats::from_samples(baseline)?;
        let rain_stats = MetricStats::from_samples(rain)?;
        let baseline_options: Vec<Option<f64>> = baseline.iter().copied().map(Some).collect();
        let rain_options: Vec<Option<f64>> = rain.iter().copied().map(Some).collect();
        let paired = paired_mean_difference(&baseline_options, &rain_options, &bootstrap)?;
        let sign = sign_test(&baseline_options, &rain_options)?;
        raw_p_values.push(sign.p_value);
        p_for_adjustment.push(sign.p_value.unwrap_or(1.0));
        metrics.push(MetricComparison {
            name: String::from(*name),
            baseline: baseline_stats,
            rain: rain_stats,
            paired,
            sign,
        });
    }

    let multiplicity = MultipleComparison::HolmBonferroni;
    let adjusted_p_values = adjust_p_values(&p_for_adjustment, multiplicity)?;

    Ok(MeasurementSummary {
        ticks: WORKLOAD_TICKS,
        seeds: WORKLOAD_SEEDS.to_vec(),
        metrics,
        raw_p_values,
        adjusted_p_values,
        multiplicity,
        bootstrap,
    })
}

fn write_fixed(writer: &mut JsonWriter, value: f64) -> Result<(), JsonError> {
    writer.fixed(value, CANONICAL_DECIMAL_PLACES)
}

fn write_fixed_opt(writer: &mut JsonWriter, value: Option<f64>) -> Result<(), JsonError> {
    match value {
        Some(value) => write_fixed(writer, value),
        None => writer.null(),
    }
}

fn write_interval(writer: &mut JsonWriter, interval: &Interval) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("lower")?;
    write_fixed(writer, interval.lower)?;
    writer.key("upper")?;
    write_fixed(writer, interval.upper)?;
    writer.end_object()
}

fn write_summary(writer: &mut JsonWriter, summary: &Summary) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("count")?;
    writer.u64(u64::try_from(summary.count).unwrap_or(u64::MAX))?;
    writer.key("mean")?;
    write_fixed(writer, summary.mean)?;
    writer.key("min")?;
    write_fixed(writer, summary.min)?;
    writer.key("max")?;
    write_fixed(writer, summary.max)?;
    writer.key("p25")?;
    write_fixed(writer, summary.p25)?;
    writer.key("median")?;
    write_fixed(writer, summary.median)?;
    writer.key("p75")?;
    write_fixed(writer, summary.p75)?;
    writer.key("sample_stddev")?;
    write_fixed_opt(writer, summary.sample_stddev)?;
    writer.end_object()
}

fn write_metric_stats(writer: &mut JsonWriter, stats: &MetricStats) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("summary")?;
    write_summary(writer, &stats.summary)?;
    writer.key("p95")?;
    write_fixed(writer, stats.p95)?;
    writer.key("interval")?;
    write_interval(writer, &stats.interval)?;
    writer.end_object()
}

fn write_paired(writer: &mut JsonWriter, paired: &PairedDifference) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("pairs_total")?;
    writer.u64(u64::try_from(paired.pairs_total).unwrap_or(u64::MAX))?;
    writer.key("pairs_valid")?;
    writer.u64(u64::try_from(paired.pairs_valid).unwrap_or(u64::MAX))?;
    writer.key("pairs_excluded")?;
    writer.u64(u64::try_from(paired.pairs_excluded).unwrap_or(u64::MAX))?;
    writer.key("control_missing")?;
    writer.u64(u64::try_from(paired.control_missing).unwrap_or(u64::MAX))?;
    writer.key("intervention_missing")?;
    writer.u64(u64::try_from(paired.intervention_missing).unwrap_or(u64::MAX))?;
    writer.key("both_missing")?;
    writer.u64(u64::try_from(paired.both_missing).unwrap_or(u64::MAX))?;
    writer.key("mean_difference")?;
    write_fixed(writer, paired.mean_difference)?;
    writer.key("bootstrap_interval")?;
    write_interval(writer, &paired.bootstrap_interval)?;
    writer.key("confidence")?;
    write_fixed(writer, paired.confidence)?;
    writer.key("resamples")?;
    writer.u64(u64::from(paired.resamples))?;
    writer.key("bootstrap_seed")?;
    writer.u64(paired.bootstrap_seed)?;
    writer.end_object()
}

fn write_sign_test(writer: &mut JsonWriter, sign: &SignTestResult) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("pairs_total")?;
    writer.u64(u64::try_from(sign.pairs_total).unwrap_or(u64::MAX))?;
    writer.key("pairs_valid")?;
    writer.u64(u64::try_from(sign.pairs_valid).unwrap_or(u64::MAX))?;
    writer.key("pairs_excluded")?;
    writer.u64(u64::try_from(sign.pairs_excluded).unwrap_or(u64::MAX))?;
    writer.key("positive")?;
    writer.u64(sign.positive)?;
    writer.key("negative")?;
    writer.u64(sign.negative)?;
    writer.key("ties")?;
    writer.u64(sign.ties)?;
    writer.key("tested")?;
    writer.u64(sign.tested)?;
    writer.key("p_value")?;
    write_fixed_opt(writer, sign.p_value)?;
    writer.end_object()
}

/// Writes the measurement fields into an already-open JSON object.
///
/// # Errors
///
/// Returns [`JsonError`] when the writer rejects the structure.
pub fn write_measurement_fields(
    writer: &mut JsonWriter,
    measurement: &MeasurementSummary,
) -> Result<(), JsonError> {
    writer.key("ticks")?;
    writer.u64(u64::from(measurement.ticks))?;
    writer.key("seeds")?;
    writer.begin_array()?;
    for &seed in &measurement.seeds {
        writer.u64(seed)?;
    }
    writer.end_array()?;
    writer.key("bootstrap")?;
    writer.begin_object()?;
    writer.key("seed")?;
    writer.u64(measurement.bootstrap.seed)?;
    writer.key("resamples")?;
    writer.u64(u64::from(measurement.bootstrap.resamples))?;
    writer.key("confidence")?;
    write_fixed(writer, measurement.bootstrap.confidence)?;
    writer.end_object()?;
    writer.key("multiplicity")?;
    writer.string(measurement.multiplicity.as_str())?;
    writer.key("metrics")?;
    writer.begin_array()?;
    for metric in &measurement.metrics {
        writer.begin_object()?;
        writer.key("name")?;
        writer.string(&metric.name)?;
        writer.key("baseline")?;
        write_metric_stats(writer, &metric.baseline)?;
        writer.key("rain")?;
        write_metric_stats(writer, &metric.rain)?;
        writer.key("paired")?;
        write_paired(writer, &metric.paired)?;
        writer.key("sign")?;
        write_sign_test(writer, &metric.sign)?;
        writer.end_object()?;
    }
    writer.end_array()?;
    writer.key("adjusted_p_values")?;
    writer.begin_array()?;
    for &p in &measurement.adjusted_p_values {
        write_fixed(writer, p)?;
    }
    writer.end_array()?;
    Ok(())
}

/// Renders the standalone canonical measurement document.
///
/// # Errors
///
/// Returns [`SpatialError`] when the canonical writer rejects the structure.
pub fn measurement_json(measurement: &MeasurementSummary) -> Result<String, SpatialError> {
    let mut writer = JsonWriter::new();
    writer.begin_object()?;
    writer.key("schema")?;
    writer.string(MEASUREMENT_SCHEMA)?;
    write_measurement_fields(&mut writer, measurement)?;
    writer.end_object()?;
    Ok(writer.finish()?)
}

/// Returns the FNV-1a 64 digest of the standalone measurement document.
///
/// # Errors
///
/// Returns [`SpatialError`] when rendering the document fails.
pub fn measurement_digest(measurement: &MeasurementSummary) -> Result<String, SpatialError> {
    Ok(fnv1a64_digest(measurement_json(measurement)?.as_bytes()))
}
