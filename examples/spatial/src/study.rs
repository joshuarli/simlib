//! End-to-end synthetic spatial study.
//!
//! The study runs fixed synthetic seeds over the spatial grid, captures and
//! restores replay checkpoints, demonstrates ordered first-divergence
//! attribution with subsystem labels and measures deterministic work with
//! paired statistics. Every value and digest is synthetic and deterministic.

use sim_experiment::canonical::{
    CANONICAL_DECIMAL_PLACES, JsonError, JsonWriter, fnv1a64_digest, format_fixed,
};

use crate::SpatialError;
use crate::bench::{self, MeasurementSummary, measure_workloads};
use crate::model::{DEFAULT_TICKS, WeatherPolicy, digest_state, outcome, run};
use crate::replay::{
    CONTINUITY_CHECKPOINTS, ContinuitySummary, DivergenceSummary, first_divergence,
    prefix_divergence, verify_continuity,
};

/// Schema identifier of the canonical spatial study document.
pub const STUDY_SCHEMA: &str = "spatial.synthetic.study/1";

/// Seeds reported in the model workload section of the study.
pub const STUDY_SEEDS: [u64; 4] = [4_301, 4_302, 4_303, 4_304];

/// Ticks simulated for every study seed.
pub const STUDY_TICKS: u32 = DEFAULT_TICKS;

/// Pinned FNV-1a 64 digest of the canonical study document.
pub const STUDY_DIGEST: &str = "fnv1a64:43ce5e0706f1ffe9";

/// Deterministic model result for one seed and weather policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkloadOutcome {
    /// Seed exercised.
    pub seed: u64,
    /// Weather policy exercised.
    pub policy: WeatherPolicy,
    /// Digest of the final canonical grid state.
    pub state_digest: String,
    /// Tiles whose canopy was removed by fire.
    pub burned_tiles: u32,
    /// Tiles whose canopy is still alive.
    pub healthy_tiles: u32,
    /// Tiles burning at the final tick.
    pub burning_tiles: u32,
    /// Successful ignitions over the run.
    pub ignitions: u32,
    /// Rain events processed over the run.
    pub rain_events: u32,
    /// Events popped and processed over the run.
    pub events_processed: u32,
    /// Events accepted into the queue over the run.
    pub events_scheduled: u64,
    /// Events popped and processed over the run.
    pub events_popped: u64,
    /// Tile progression updates performed over the run.
    pub tile_steps: u64,
    /// Spread events checked over the run.
    pub spread_checks: u64,
    /// Lightning ignition events attempted over the run.
    pub ignite_attempts: u64,
    /// Canopies removed after burning over the run.
    pub canopies_removed: u64,
}

/// Complete synthetic spatial study result.
#[derive(Debug, Clone, PartialEq)]
pub struct StudyResult {
    /// Deterministic model results for every study seed and policy.
    pub workloads: Vec<WorkloadOutcome>,
    /// Uninterrupted-versus-restored continuity proof.
    pub continuity: ContinuitySummary,
    /// First-divergence demonstration with a perturbed right-hand run.
    pub divergence: DivergenceSummary,
    /// Missing-checkpoint demonstration against a truncated prefix.
    pub prefix: DivergenceSummary,
    /// Deterministic workload measurement and paired statistics.
    pub measurement: MeasurementSummary,
    /// Digest of the standalone canonical measurement document.
    pub measurement_digest: String,
}

/// Runs the complete synthetic spatial study, failing closed on any rejected
/// gate.
///
/// # Errors
///
/// Returns [`SpatialError`] when model execution, replay, measurement or a
/// proof assertion fails.
pub fn run_study() -> Result<StudyResult, SpatialError> {
    let mut workloads = Vec::with_capacity(STUDY_SEEDS.len() * 2);
    for &seed in &STUDY_SEEDS {
        for policy in [WeatherPolicy::Baseline, WeatherPolicy::Rain] {
            let result = run(seed, policy, STUDY_TICKS)?;
            let derived = outcome(&result.state, &result.counters)?;
            workloads.push(WorkloadOutcome {
                seed,
                policy,
                state_digest: digest_state(&result.state)?,
                burned_tiles: derived.burned_tiles,
                healthy_tiles: derived.healthy_tiles,
                burning_tiles: derived.burning_tiles,
                ignitions: derived.ignitions,
                rain_events: derived.rain_events,
                events_processed: derived.events_processed,
                events_scheduled: result.counters.events_scheduled,
                events_popped: result.counters.events_popped,
                tile_steps: result.counters.tile_steps,
                spread_checks: result.counters.spread_checks,
                ignite_attempts: result.counters.ignite_attempts,
                canopies_removed: result.counters.canopies_removed,
            });
        }
    }

    let continuity = verify_continuity()?;
    if continuity.restored_ok != CONTINUITY_CHECKPOINTS
        || !continuity.clocks_match
        || !continuity.tail_matched
        || !continuity.equivalent
        || continuity.matched_checkpoints != continuity.compared_checkpoints
    {
        return Err(SpatialError::CheckFailed(String::from(
            "replay continuity proof did not match every restored continuation",
        )));
    }

    let divergence = first_divergence()?;
    if divergence.equivalent
        || divergence.divergence_checkpoint.is_none()
        || divergence.matched == 0
        || divergence.detail_kinds.is_empty()
        || divergence.labels.is_empty()
    {
        return Err(SpatialError::CheckFailed(String::from(
            "first-divergence demonstration did not report the expected divergence",
        )));
    }

    let prefix = prefix_divergence()?;
    if prefix.equivalent
        || prefix.divergence_checkpoint != Some(prefix.left_len - 1)
        || prefix.detail_kinds != ["missing_checkpoint"]
        || !prefix.labels.is_empty()
    {
        return Err(SpatialError::CheckFailed(String::from(
            "prefix comparison did not report the missing checkpoint",
        )));
    }

    let measurement = measure_workloads()?;
    let measurement_digest = bench::measurement_digest(&measurement)?;

    Ok(StudyResult {
        workloads,
        continuity,
        divergence,
        prefix,
        measurement,
        measurement_digest,
    })
}

fn write_str_slice(writer: &mut JsonWriter, values: &[&str]) -> Result<(), JsonError> {
    writer.begin_array()?;
    for &value in values {
        writer.string(value)?;
    }
    writer.end_array()
}

fn write_string_slice(writer: &mut JsonWriter, values: &[String]) -> Result<(), JsonError> {
    writer.begin_array()?;
    for value in values {
        writer.string(value)?;
    }
    writer.end_array()
}

fn write_workload(writer: &mut JsonWriter, workload: &WorkloadOutcome) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("seed")?;
    writer.u64(workload.seed)?;
    writer.key("policy")?;
    writer.string(workload.policy.as_str())?;
    writer.key("state_digest")?;
    writer.string(&workload.state_digest)?;
    writer.key("burned_tiles")?;
    writer.u64(u64::from(workload.burned_tiles))?;
    writer.key("healthy_tiles")?;
    writer.u64(u64::from(workload.healthy_tiles))?;
    writer.key("burning_tiles")?;
    writer.u64(u64::from(workload.burning_tiles))?;
    writer.key("ignitions")?;
    writer.u64(u64::from(workload.ignitions))?;
    writer.key("rain_events")?;
    writer.u64(u64::from(workload.rain_events))?;
    writer.key("events_processed")?;
    writer.u64(u64::from(workload.events_processed))?;
    writer.key("events_scheduled")?;
    writer.u64(workload.events_scheduled)?;
    writer.key("events_popped")?;
    writer.u64(workload.events_popped)?;
    writer.key("tile_steps")?;
    writer.u64(workload.tile_steps)?;
    writer.key("spread_checks")?;
    writer.u64(workload.spread_checks)?;
    writer.key("ignite_attempts")?;
    writer.u64(workload.ignite_attempts)?;
    writer.key("canopies_removed")?;
    writer.u64(workload.canopies_removed)?;
    writer.end_object()
}

fn write_continuity(writer: &mut JsonWriter, c: &ContinuitySummary) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("seed")?;
    writer.u64(c.seed)?;
    writer.key("policy")?;
    writer.string(c.policy.as_str())?;
    writer.key("checkpoints")?;
    writer.u64(u64::try_from(c.checkpoints).unwrap_or(u64::MAX))?;
    writer.key("stride")?;
    writer.u64(u64::from(c.stride))?;
    writer.key("total_ticks")?;
    writer.u64(u64::from(c.total_ticks))?;
    writer.key("checkpoint_digests")?;
    write_string_slice(writer, &c.checkpoint_digests)?;
    writer.key("restored_ok")?;
    writer.u64(u64::try_from(c.restored_ok).unwrap_or(u64::MAX))?;
    writer.key("clocks_match")?;
    writer.bool(c.clocks_match)?;
    writer.key("tail_matched")?;
    writer.bool(c.tail_matched)?;
    writer.key("compared_checkpoints")?;
    writer.u64(u64::try_from(c.compared_checkpoints).unwrap_or(u64::MAX))?;
    writer.key("matched_checkpoints")?;
    writer.u64(u64::try_from(c.matched_checkpoints).unwrap_or(u64::MAX))?;
    writer.key("equivalent")?;
    writer.bool(c.equivalent)?;
    writer.key("final_state_digest")?;
    writer.string(&c.final_state_digest)?;
    writer.end_object()
}

fn write_divergence(writer: &mut JsonWriter, d: &DivergenceSummary) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("seed")?;
    writer.u64(d.seed)?;
    writer.key("policy")?;
    writer.string(d.policy.as_str())?;
    writer.key("checkpoints")?;
    writer.u64(u64::try_from(d.checkpoints).unwrap_or(u64::MAX))?;
    writer.key("stride")?;
    writer.u64(u64::from(d.stride))?;
    writer.key("equivalence")?;
    writer.string(d.equivalence)?;
    writer.key("matched")?;
    writer.u64(u64::try_from(d.matched).unwrap_or(u64::MAX))?;
    writer.key("left_len")?;
    writer.u64(u64::try_from(d.left_len).unwrap_or(u64::MAX))?;
    writer.key("right_len")?;
    writer.u64(u64::try_from(d.right_len).unwrap_or(u64::MAX))?;
    writer.key("divergence_checkpoint")?;
    match d.divergence_checkpoint {
        Some(index) => writer.u64(u64::try_from(index).unwrap_or(u64::MAX))?,
        None => writer.null()?,
    }
    writer.key("detail_kinds")?;
    write_str_slice(writer, &d.detail_kinds)?;
    writer.key("labels")?;
    write_str_slice(writer, &d.labels)?;
    writer.key("equivalent")?;
    writer.bool(d.equivalent)?;
    writer.key("left_digests")?;
    write_string_slice(writer, &d.left_digests)?;
    writer.key("right_digests")?;
    write_string_slice(writer, &d.right_digests)?;
    writer.end_object()
}

/// Renders the canonical spatial study JSON document.
///
/// # Errors
///
/// Returns [`SpatialError`] when the canonical writer rejects the structure.
pub fn study_json(study: &StudyResult) -> Result<String, SpatialError> {
    let mut writer = JsonWriter::new();
    writer.begin_object()?;
    writer.key("schema")?;
    writer.string(STUDY_SCHEMA)?;

    writer.key("workloads")?;
    writer.begin_array()?;
    for workload in &study.workloads {
        write_workload(&mut writer, workload)?;
    }
    writer.end_array()?;

    writer.key("continuity")?;
    write_continuity(&mut writer, &study.continuity)?;

    writer.key("divergence")?;
    write_divergence(&mut writer, &study.divergence)?;

    writer.key("prefix")?;
    write_divergence(&mut writer, &study.prefix)?;

    writer.key("measurement_digest")?;
    writer.string(&study.measurement_digest)?;

    writer.key("measurement")?;
    writer.begin_object()?;
    bench::write_measurement_fields(&mut writer, &study.measurement)?;
    writer.end_object()?;

    writer.end_object()?;
    Ok(writer.finish()?)
}

/// Returns the FNV-1a 64 digest of the canonical study document.
///
/// # Errors
///
/// Returns [`SpatialError`] when rendering the document fails.
pub fn study_digest(study: &StudyResult) -> Result<String, SpatialError> {
    Ok(fnv1a64_digest(study_json(study)?.as_bytes()))
}

/// Formats a finite measurement value with the canonical decimal places.
#[must_use]
pub fn fixed(value: f64) -> String {
    format_fixed(value, CANONICAL_DECIMAL_PLACES).unwrap_or_else(|_| String::from("null"))
}

/// Formats an optional measurement value with the canonical decimal places.
#[must_use]
pub fn fixed_opt(value: Option<f64>) -> String {
    value.map_or_else(|| String::from("null"), fixed)
}
