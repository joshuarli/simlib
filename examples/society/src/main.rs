//! Executable synthetic society study.
//!
//! Runs the deterministic synthetic population study through the landed
//! simlib layers and prints canonical results. Pass `--json` to print the
//! complete canonical study document instead. Exits unsuccessfully when any
//! fail-closed gate rejects the study.

#![forbid(unsafe_code)]

use std::process::ExitCode;

use sim_experiment::canonical::{CANONICAL_DECIMAL_PLACES, format_fixed};
use society::study::{SplitSummary, StudyResult, run_study, study_json};

fn fixed(value: f64) -> String {
    format_fixed(value, CANONICAL_DECIMAL_PLACES).unwrap_or_else(|_| String::from("null"))
}

fn fixed_opt(value: Option<f64>) -> String {
    match value {
        Some(value) => fixed(value),
        None => String::from("null"),
    }
}

fn print_split(split: &SplitSummary) {
    let role = split.role.as_str();
    println!(
        "split={role} manifest_semantic_digest={} manifest_full_digest={} report_semantic_digest={} report_full_digest={}",
        split.manifest_semantic_digest,
        split.manifest_full_digest,
        split.report_semantic_digest,
        split.report_full_digest,
    );
}

fn print_summary(study: &StudyResult) {
    println!(
        "society-study catalog_digest={} splits={}",
        study.catalog_digest,
        study.splits.len()
    );
    for split in &study.splits {
        print_split(split);
    }
    println!(
        "determinism serial_semantic_digest={} bounded_semantic_digest={} semantic_equal={} runs_equal={} full_digests_differ={} bounded_configured_workers={} bounded_executed_workers={}",
        study.determinism.serial_semantic_digest,
        study.determinism.bounded_semantic_digest,
        study.determinism.semantic_equal,
        study.determinism.runs_equal,
        study.determinism.full_digests_differ,
        study.determinism.bounded_configured_workers,
        study.determinism.bounded_executed_workers,
    );
    let fidelity = &study.fidelity;
    println!(
        "fidelity reference_mean={} cohort_mean={} mean_difference={} effect_size_error={} sign_agreement={} interval_coverage={} decision_utility_ratio={} cpu_ratio={} action_ratio={} cohort_promoted={} certificate_digest={} certificate_verified={} registry_certified={} stale_thresholds_fallback={} unknown_metric_fallback={} flat_promoted={} certificate_evidence_qualified={}",
        fixed(fidelity.reference_mean),
        fixed(fidelity.cohort_mean),
        fixed(fidelity.cohort_mean_difference),
        fixed(fidelity.cohort_effect_size_error),
        fixed(fidelity.cohort_sign_agreement),
        fixed_opt(fidelity.cohort_interval_coverage),
        fixed_opt(fidelity.cohort_decision_utility_ratio),
        fixed_opt(fidelity.cohort_cpu_cost_ratio),
        fixed_opt(fidelity.cohort_action_cost_ratio),
        fidelity.cohort_promoted,
        fidelity.certificate_digest.as_deref().unwrap_or("null"),
        fidelity.certificate_verified,
        fidelity.registry_certified,
        fidelity.stale_thresholds_fallback,
        fidelity.unknown_metric_fallback,
        fidelity.flat_promoted,
        fidelity.certificate_evidence_qualified,
    );
    println!(
        "fidelity cohort_rejection_reasons={} flat_rejection_reasons={}",
        fidelity.cohort_rejection_reasons.join(","),
        fidelity.flat_rejection_reasons.join(","),
    );
    let audit = &study.audit;
    println!(
        "audit selected={} false_negatives={} confirmed_rejections={} false_negative_rate={} interval=[{},{}] unaudited={} is_clean={} record_digest={}",
        audit.selected_ids.join(","),
        audit.false_negatives,
        audit.confirmed_rejections,
        fixed(audit.false_negative_rate),
        fixed(audit.interval_lower),
        fixed(audit.interval_upper),
        audit.unaudited,
        audit.is_clean,
        audit.record_digest,
    );
    let evidence = &study.evidence;
    println!(
        "evidence certificate_qualified={} certificate_report_digest={} claim_qualified={} claim_grade={} claim_report_digest={} refused_claim_qualified={} refused_claim_reason={} refused_report_digest={}",
        evidence.certificate_qualified,
        evidence.certificate_report_digest,
        evidence.claim_qualified,
        evidence.claim_grade,
        evidence.claim_report_digest,
        evidence.refused_claim_qualified,
        evidence.refused_claim_reason,
        evidence.refused_report_digest,
    );
    let continuity = &study.continuity;
    println!(
        "continuity checkpoints={} matched={} tail_matched={} final_envelope_digest={}",
        continuity.checkpoints,
        continuity.matched,
        continuity.tail_matched,
        continuity.final_envelope_digest,
    );
    let divergence = &study.divergence;
    println!(
        "divergence checkpoint={} labels={} detail_kinds={}",
        divergence.checkpoint,
        divergence.labels.join(","),
        divergence.detail_kinds.join(","),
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
            eprintln!("society-study failed: {error}");
            ExitCode::FAILURE
        }
    }
}
