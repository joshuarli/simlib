//! Executable synthetic spatial study.
//!
//! Runs the deterministic synthetic grid study through the landed simlib
//! layers and prints canonical results. Pass `--json` to print the complete
//! canonical study document instead. Exits unsuccessfully when any
//! fail-closed gate rejects the study.

#![forbid(unsafe_code)]

use std::process::ExitCode;

use spatial::study::{StudyResult, fixed, fixed_opt, run_study, study_digest, study_json};

fn print_summary(study: &StudyResult) {
    for workload in &study.workloads {
        println!(
            "workload seed={} policy={} state_digest={} burned={} healthy={} burning={} ignitions={} rain_events={} events_processed={} events_scheduled={} tile_steps={} canopies_removed={}",
            workload.seed,
            workload.policy.as_str(),
            workload.state_digest,
            workload.burned_tiles,
            workload.healthy_tiles,
            workload.burning_tiles,
            workload.ignitions,
            workload.rain_events,
            workload.events_processed,
            workload.events_scheduled,
            workload.tile_steps,
            workload.canopies_removed,
        );
    }

    let continuity = &study.continuity;
    println!(
        "continuity seed={} policy={} checkpoints={} stride={} total_ticks={} restored_ok={} clocks_match={} tail_matched={} compared_checkpoints={} matched_checkpoints={} equivalent={} final_state_digest={}",
        continuity.seed,
        continuity.policy.as_str(),
        continuity.checkpoints,
        continuity.stride,
        continuity.total_ticks,
        continuity.restored_ok,
        continuity.clocks_match,
        continuity.tail_matched,
        continuity.compared_checkpoints,
        continuity.matched_checkpoints,
        continuity.equivalent,
        continuity.final_state_digest,
    );

    let divergence = &study.divergence;
    println!(
        "divergence seed={} checkpoints={} matched={} checkpoint={} detail_kinds={} labels={} equivalent={}",
        divergence.seed,
        divergence.checkpoints,
        divergence.matched,
        divergence
            .divergence_checkpoint
            .map_or_else(|| String::from("null"), |index| index.to_string()),
        divergence.detail_kinds.join(","),
        divergence.labels.join(","),
        divergence.equivalent,
    );

    let prefix = &study.prefix;
    println!(
        "prefix checked={} checkpoint={} detail_kinds={} labels={} equivalent={}",
        prefix.checkpoints,
        prefix
            .divergence_checkpoint
            .map_or_else(|| String::from("null"), |index| index.to_string()),
        prefix.detail_kinds.join(","),
        prefix.labels.join(","),
        prefix.equivalent,
    );

    let measurement = &study.measurement;
    println!(
        "measurement ticks={} seeds={} multiplicity={} bootstrap_seed={} bootstrap_resamples={} bootstrap_confidence={} digest={}",
        measurement.ticks,
        measurement.seeds.len(),
        measurement.multiplicity.as_str(),
        measurement.bootstrap.seed,
        measurement.bootstrap.resamples,
        fixed(measurement.bootstrap.confidence),
        study.measurement_digest,
    );
    for (index, metric) in measurement.metrics.iter().enumerate() {
        println!(
            "metric name={} baseline_mean={} baseline_p95={} rain_mean={} rain_p95={} mean_difference={} interval=[{},{}] positive={} negative={} ties={} p_value={} adjusted_p={}",
            metric.name,
            fixed(metric.baseline.summary.mean),
            fixed(metric.baseline.p95),
            fixed(metric.rain.summary.mean),
            fixed(metric.rain.p95),
            fixed(metric.paired.mean_difference),
            fixed(metric.paired.bootstrap_interval.lower),
            fixed(metric.paired.bootstrap_interval.upper),
            metric.sign.positive,
            metric.sign.negative,
            metric.sign.ties,
            fixed_opt(metric.sign.p_value),
            fixed(measurement.adjusted_p_values[index]),
        );
    }
    println!(
        "spatial-study digest={}",
        study_digest(study).unwrap_or_else(|_| String::from("error"))
    );
}

fn main() -> ExitCode {
    let json = std::env::args().skip(1).any(|arg| arg == "--json");
    match run_study().and_then(|study| Ok((study_json(&study)?, study))) {
        Ok((document, study)) => {
            if json {
                println!("{document}");
            } else {
                print_summary(&study);
            }
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("spatial-study failed: {error}");
            ExitCode::FAILURE
        }
    }
}
