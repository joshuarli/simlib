//! Measured local timing and resident-set receipt for the synthetic study.
//!
//! The study's canonical document reports only declared integer work-unit
//! budgets and derived declared rates. This module adds a separate measured
//! receipt: elapsed wall time for paired effect evaluations measured with
//! `std::time::Instant` on the local machine, and process resident set size
//! read from the operating system. Timing and RSS are machine-dependent and
//! are never used in a qualification decision; the receipt is kept separate
//! from the deterministic study document and is labelled offline synthetic.

use std::hint::black_box;
use std::process::Command;
use std::time::Instant;

use sim_experiment::canonical::{CANONICAL_DECIMAL_PLACES, JsonWriter};

use crate::StudyError;
use crate::model::{ModelKind, ScenarioClass};

/// Schema identifier of the measured receipt JSON document.
pub const RECEIPT_SCHEMA: &str = "fidelity-study.synthetic.receipt/1";

/// Generic machine label recorded instead of the local hostname.
pub const RECEIPT_MACHINE: &str = "fidelity-study-offline-synthetic";

/// Warmup paired evaluations per model before timing.
pub const MEASURE_WARMUP: usize = 16;

/// Timed paired evaluations per model.
pub const MEASURE_REPETITIONS: usize = 512;

/// Measured timing of one model on one scenario class.
#[derive(Debug, Clone, PartialEq)]
pub struct MeasuredModel {
    /// Scenario class name.
    pub class: &'static str,
    /// Model name.
    pub model: &'static str,
    /// Declared integer work units per paired evaluation.
    pub declared_work_units: u64,
    /// Measured mean nanoseconds per paired two-arm evaluation.
    pub measured_ns_per_paired_evaluation: f64,
    /// Measured paired evaluations per CPU-hour at that rate.
    pub measured_evaluations_per_cpu_hour: f64,
}

/// Measured local receipt, separate from the deterministic study document.
#[derive(Debug, Clone, PartialEq)]
pub struct MeasuredReceipt {
    /// Receipt schema identifier.
    pub schema: &'static str,
    /// Generic offline synthetic machine label (never the hostname).
    pub machine: &'static str,
    /// Operating system family reported by the standard library.
    pub os: &'static str,
    /// CPU architecture reported by the standard library.
    pub arch: &'static str,
    /// Warmup paired evaluations per model.
    pub warmup: usize,
    /// Timed paired evaluations per model.
    pub repetitions: usize,
    /// Process resident set size before timing, in KiB when readable.
    pub rss_kib_before: Option<u64>,
    /// Process resident set size after timing, in KiB when readable.
    pub rss_kib_after: Option<u64>,
    /// Measured rows in deterministic class and model order.
    pub models: Vec<MeasuredModel>,
}

/// Runs the measured local timing and RSS receipt for the reference and
/// cohort models on both synthetic scenario classes.
#[must_use]
pub fn measure_receipt() -> MeasuredReceipt {
    let rss_kib_before = read_process_rss_kib();
    let mut models = Vec::with_capacity(4);
    for class in ScenarioClass::ALL {
        for model in [ModelKind::Reference, ModelKind::Cohort] {
            for _ in 0..MEASURE_WARMUP {
                black_box(model.effect(class, 11));
            }
            let mut acc: i64 = 0;
            let started = Instant::now();
            for seed in 0..MEASURE_REPETITIONS as u64 {
                let effect = model.effect(class, seed);
                acc = acc.wrapping_add(effect.trade_gain);
            }
            let elapsed_ns = started.elapsed().as_nanos() as f64;
            black_box(acc);
            let ns_per_eval = elapsed_ns / MEASURE_REPETITIONS as f64;
            let per_hour = if ns_per_eval > 0.0 {
                3_600_000_000_000.0 / ns_per_eval
            } else {
                0.0
            };
            models.push(MeasuredModel {
                class: class.name(),
                model: model.name(),
                declared_work_units: model.declared_work_units(),
                measured_ns_per_paired_evaluation: ns_per_eval,
                measured_evaluations_per_cpu_hour: per_hour,
            });
        }
    }
    let rss_kib_after = read_process_rss_kib();
    MeasuredReceipt {
        schema: RECEIPT_SCHEMA,
        machine: RECEIPT_MACHINE,
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        warmup: MEASURE_WARMUP,
        repetitions: MEASURE_REPETITIONS,
        rss_kib_before,
        rss_kib_after,
        models,
    }
}

/// Reads the current process resident set size in KiB.
///
/// On Linux the value comes from `/proc/self/status` (`VmRSS:`). Elsewhere it
/// is read with `ps -o rss= -p <pid>`. Returns `None` when the value cannot
/// be read; callers record the absence rather than substituting a guess.
#[must_use]
pub fn read_process_rss_kib() -> Option<u64> {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let value = rest.split_whitespace().next()?;
                return value.parse().ok();
            }
        }
    }
    let output = Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    text.trim().parse().ok()
}

fn fixed(writer: &mut JsonWriter, value: f64) -> Result<(), StudyError> {
    writer
        .fixed(value, CANONICAL_DECIMAL_PLACES)
        .map_err(StudyError::Json)
}

fn write_rss(writer: &mut JsonWriter, value: Option<u64>) -> Result<(), StudyError> {
    match value {
        Some(value) => writer.u64(value).map_err(StudyError::Json),
        None => writer.null().map_err(StudyError::Json),
    }
}

/// Serializes a measured receipt to canonical deterministic JSON.
///
/// # Errors
///
/// Returns [`StudyError::Json`] when canonical serialization fails.
pub fn receipt_json(receipt: &MeasuredReceipt) -> Result<String, StudyError> {
    let mut writer = JsonWriter::new();
    writer.begin_object().map_err(StudyError::Json)?;
    writer.key("schema").map_err(StudyError::Json)?;
    writer.string(receipt.schema).map_err(StudyError::Json)?;
    writer.key("machine").map_err(StudyError::Json)?;
    writer.string(receipt.machine).map_err(StudyError::Json)?;
    writer.key("os").map_err(StudyError::Json)?;
    writer.string(receipt.os).map_err(StudyError::Json)?;
    writer.key("arch").map_err(StudyError::Json)?;
    writer.string(receipt.arch).map_err(StudyError::Json)?;
    writer.key("warmup").map_err(StudyError::Json)?;
    writer
        .u64(receipt.warmup as u64)
        .map_err(StudyError::Json)?;
    writer.key("repetitions").map_err(StudyError::Json)?;
    writer
        .u64(receipt.repetitions as u64)
        .map_err(StudyError::Json)?;
    writer.key("rss_kib_before").map_err(StudyError::Json)?;
    write_rss(&mut writer, receipt.rss_kib_before)?;
    writer.key("rss_kib_after").map_err(StudyError::Json)?;
    write_rss(&mut writer, receipt.rss_kib_after)?;
    writer.key("models").map_err(StudyError::Json)?;
    writer.begin_array().map_err(StudyError::Json)?;
    for model in &receipt.models {
        writer.begin_object().map_err(StudyError::Json)?;
        writer.key("class").map_err(StudyError::Json)?;
        writer.string(model.class).map_err(StudyError::Json)?;
        writer.key("model").map_err(StudyError::Json)?;
        writer.string(model.model).map_err(StudyError::Json)?;
        writer
            .key("declared_work_units")
            .map_err(StudyError::Json)?;
        writer
            .u64(model.declared_work_units)
            .map_err(StudyError::Json)?;
        writer
            .key("measured_ns_per_paired_evaluation")
            .map_err(StudyError::Json)?;
        fixed(&mut writer, model.measured_ns_per_paired_evaluation)?;
        writer
            .key("measured_evaluations_per_cpu_hour")
            .map_err(StudyError::Json)?;
        fixed(&mut writer, model.measured_evaluations_per_cpu_hour)?;
        writer.end_object().map_err(StudyError::Json)?;
    }
    writer.end_array().map_err(StudyError::Json)?;
    writer.end_object().map_err(StudyError::Json)?;
    writer.finish().map_err(StudyError::Json)
}
