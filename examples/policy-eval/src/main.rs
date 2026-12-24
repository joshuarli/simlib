//! Executable policy evaluation study.
//!
//! Runs the deterministic study over the synthetic bidding game and prints
//! decisive canonical results for each split, metric and calibration row.
//! Pass `--json` to print the complete canonical study document instead.
//! Exits unsuccessfully when any fail-closed gate rejects the study.

use std::process::ExitCode;

use policy_eval::study::{
    SplitEvaluation, StudyError, StudyResult, TUNING_TIE_RULE, run_study, study_json,
};
use sim_experiment::canonical::{CANONICAL_DECIMAL_PLACES, fnv1a64_digest, format_fixed};
use sim_experiment::report::{MetricReport, MetricStatus};
use sim_experiment::stats::{Interval, Summary};

fn fixed(value: f64) -> String {
    format_fixed(value, CANONICAL_DECIMAL_PLACES).unwrap_or_else(|_| String::from("null"))
}

fn fixed_opt(value: Option<f64>) -> String {
    match value {
        Some(value) => fixed(value),
        None => String::from("null"),
    }
}

fn interval(interval: Interval) -> String {
    format!("[{},{}]", fixed(interval.lower), fixed(interval.upper))
}

fn interval_opt(value: Option<Interval>) -> String {
    match value {
        Some(bounds) => interval(bounds),
        None => String::from("null"),
    }
}

fn summary_mean(summary: Option<Summary>) -> String {
    match summary {
        Some(summary) => fixed(summary.mean),
        None => String::from("null"),
    }
}

fn print_metric(split: &str, metric: &MetricReport) {
    println!(
        "split={split} metric={} direction={} status={} decision={} pairs_valid={}/{} control_mean={} intervention_mean={} mean_difference={} oriented_difference={} oriented_interval={} adjusted_p={}",
        metric.name,
        metric.direction.as_str(),
        metric.status.as_str(),
        metric.decision.status.as_str(),
        metric.pairs_valid,
        metric.pairs_total,
        summary_mean(metric.control_summary),
        summary_mean(metric.intervention_summary),
        fixed_opt(metric.mean_difference),
        fixed_opt(metric.oriented_difference),
        interval_opt(metric.oriented_interval),
        fixed_opt(metric.adjusted_p_value),
    );
}

fn print_split(evaluation: &SplitEvaluation) {
    let split = evaluation.role.as_str();
    println!(
        "split={split} manifest_semantic_digest={} report_semantic_digest={} metrics_evaluated={} determinism serial_workers={} bounded_workers={} serial_executed_workers={} bounded_executed_workers={} semantic_equal={} serial_digest={} bounded_digest={}",
        evaluation.manifest.semantic_digest(),
        evaluation.report.semantic_digest(),
        evaluation
            .report
            .metrics()
            .iter()
            .filter(|metric| metric.status == MetricStatus::Evaluated)
            .count(),
        evaluation.determinism.serial_workers,
        evaluation.determinism.bounded_workers,
        evaluation.determinism.serial_executed_workers,
        evaluation.determinism.bounded_executed_workers,
        evaluation.determinism.semantic_equal,
        evaluation.determinism.serial_semantic_digest,
        evaluation.determinism.bounded_semantic_digest,
    );
    for metric in evaluation.report.metrics() {
        print_metric(split, metric);
    }
    for row in &evaluation.calibration {
        println!(
            "split={split} calibration policy={} decisions={} wins={} ties={} losses={} mean_predicted_win_probability={} observed_win_rate={} wilson_interval={} predicted_within_interval={} calibration_gap={}",
            row.policy_id,
            row.decisions,
            row.wins,
            row.ties,
            row.losses,
            fixed(row.mean_predicted_win_probability),
            fixed(row.observed_win_rate),
            interval(row.wilson_interval),
            row.predicted_within_interval,
            fixed(row.calibration_gap),
        );
    }
}

fn print_summary(study: &StudyResult, json: &str) {
    println!(
        "policy-study catalog_digest={} selected_shade={} tuning_rule={} tuning_candidates={}",
        study.catalog_digest,
        study.tuning.selected.shade,
        TUNING_TIE_RULE,
        study.tuning.rows.len()
    );
    for row in &study.tuning.rows {
        println!(
            "split=tuning shade={} decisions={} wins={} ties={} losses={} win_rate={} work_units_spent={} payoff_per_decision={} mean_predicted_win_probability={} calibration_gap={}",
            row.search.shade,
            row.totals.decisions,
            row.totals.wins,
            row.totals.ties,
            row.totals.losses,
            fixed(row.totals.win_rate()),
            row.totals.work_units_spent,
            fixed(row.totals.payoff_per_decision()),
            fixed(row.totals.mean_predicted_win_probability()),
            fixed(row.totals.calibration_gap()),
        );
    }
    print_split(&study.qualification);
    print_split(&study.holdout);
    println!(
        "replay seed={} restore_round={} matched_checkpoints={} equivalent={} restore_checkpoint_digest={}",
        study.replay.seed,
        study.replay.restore_round,
        study.replay.matched_checkpoints,
        study.replay.equivalent,
        study.replay.restore_checkpoint_digest,
    );
    println!("study_json_digest={}", fnv1a64_digest(json.as_bytes()));
}

fn run(json_only: bool) -> Result<(), StudyError> {
    let study = run_study()?;
    let json = study_json(&study)?;
    if json_only {
        println!("{json}");
    } else {
        print_summary(&study, &json);
    }
    Ok(())
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let json_only = match (args.next().as_deref(), args.next()) {
        (None, None) => false,
        (Some("--json"), None) => true,
        _ => {
            eprintln!("usage: policy-eval [--json]");
            return ExitCode::FAILURE;
        }
    };
    match run(json_only) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("policy-eval: FAILED: {error}");
            ExitCode::FAILURE
        }
    }
}
