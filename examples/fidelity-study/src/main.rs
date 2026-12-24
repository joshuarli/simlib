//! Executable synthetic fidelity transfer study.
//!
//! Runs the deterministic synthetic economy study through the landed simlib
//! layers. By default it writes the canonical study document to
//! `target/fidelity-study/study.json`, writes a separate measured local
//! timing and resident-set receipt to `target/fidelity-study/receipt.json`,
//! and prints a deterministic summary. Pass `--json` to print the canonical
//! study document to standard output without writing artifacts. Exits
//! unsuccessfully when any fail-closed gate rejects the study.

#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;
use std::process::ExitCode;

use fidelity_study::measure::{MeasuredReceipt, measure_receipt, receipt_json};
use fidelity_study::study::{GateSummary, StudyResult, run_study, study_json};
use sim_experiment::canonical::{CANONICAL_DECIMAL_PLACES, format_fixed};
use sim_experiment::stats::Interval;

const OUTPUT_DIR: &str = "target/fidelity-study";
const STUDY_PATH: &str = "target/fidelity-study/study.json";
const RECEIPT_PATH: &str = "target/fidelity-study/receipt.json";

fn fixed(value: f64) -> String {
    format_fixed(value, CANONICAL_DECIMAL_PLACES).unwrap_or_else(|_| String::from("null"))
}

fn opt_u64(value: Option<u64>) -> String {
    match value {
        Some(value) => value.to_string(),
        None => String::from("null"),
    }
}

fn interval(bounds: Option<Interval>) -> String {
    match bounds {
        Some(bounds) => format!("[{},{}]", fixed(bounds.lower), fixed(bounds.upper)),
        None => String::from("null"),
    }
}

fn print_gates(gates: &GateSummary) {
    println!(
        "gates all_passed={} split_reports_verified={} reference_confirmation_passed={} critical_invariants_passed={} holdout_agreement_passed={} useful_decision_rate_passed={} audit_rate_passed={} continuity_passed={} evidence_passed={}",
        gates.all_passed,
        gates.split_reports_verified,
        gates.reference_confirmation_passed,
        gates.critical_invariants_passed,
        gates.holdout_agreement_passed,
        gates.useful_decision_rate_passed,
        gates.audit_rate_passed,
        gates.continuity_passed,
        gates.evidence_passed,
    );
    println!(
        "gates promotion_certificates={} rejected_candidate_metrics={} verified_split_runs={} reference_confirmed_accepts={} reference_unconfirmed_accepts={} critical_invariant_false_accepts={}",
        gates.promotion_certificates,
        gates.rejected_candidate_metrics,
        gates.verified_split_runs,
        gates.reference_confirmed_accepts,
        gates.reference_unconfirmed_accepts,
        gates.critical_invariant_false_accepts,
    );
    println!(
        "gates holdout_min_agreement_rate={} holdout_min_agreement_required={} useful_decision_rate_ratio_min={} useful_decision_rate_ratio_required={} audit_selected={} audit_population={} audit_false_negatives={} continuity_checkpoints_matched={} continuity_checkpoints_total={}",
        fixed(gates.holdout_min_agreement_rate),
        fixed(gates.holdout_min_agreement_required),
        fixed(gates.useful_decision_rate_ratio_min),
        fixed(gates.useful_decision_rate_ratio_required),
        gates.audit_selected,
        gates.audit_population,
        gates.audit_false_negatives,
        gates.continuity_checkpoints_matched,
        gates.continuity_checkpoints_total,
    );
}

fn print_study(study: &StudyResult) {
    println!(
        "fidelity-study schema={} digest={} all_passed={}",
        fidelity_study::study::STUDY_SCHEMA,
        study.digest,
        study.gates.all_passed,
    );
    for catalog in &study.catalogs {
        println!("catalog class={} digest={}", catalog.class, catalog.digest);
    }
    println!(
        "predeclaration digest={} min_holdout_agreement={} min_useful_decision_rate_ratio={} audit_rate={} audit_seed={} audit_confidence={} error_rate_confidence={}",
        study.predeclaration.digest,
        fixed(study.predeclaration.min_holdout_agreement),
        fixed(study.predeclaration.min_useful_decision_rate_ratio),
        fixed(study.predeclaration.audit_rate),
        study.predeclaration.audit_seed,
        fixed(study.predeclaration.audit_confidence),
        fixed(study.predeclaration.error_rate_confidence),
    );
    println!(
        "splits rows={} screening_rows={} qualification_rows={} holdout_rows={}",
        study.splits.len(),
        study.screening.len(),
        study.qualification.len(),
        study.holdout.len(),
    );
    for row in &study.qualification {
        println!(
            "qualification class={} model={} metric={} metric_class={} promoted={} usable_pairs={} agreement={} false_accept={} false_acceptance_rate={} false_acceptance_interval={} false_reject={} false_rejection_rate={} false_rejection_interval={} useful_decisions_per_cpu_hour={} reference_decisions_per_cpu_hour={} useful_ratio={} useful_gate_passed={} certificate_verified={} registry_certified={} stale_thresholds_fallback={} evidence_qualified={}",
            row.class,
            row.model,
            row.metric,
            row.metric_class,
            row.promoted,
            row.usable_pairs,
            fixed(row.sign_agreement),
            row.false_accept,
            row.false_acceptance_rate
                .map_or_else(|| String::from("null"), fixed),
            interval(row.false_acceptance_interval),
            row.false_reject,
            row.false_rejection_rate
                .map_or_else(|| String::from("null"), fixed),
            interval(row.false_rejection_interval),
            fixed(row.candidate_useful_decisions_per_cpu_hour),
            fixed(row.reference_declared_decisions_per_cpu_hour),
            fixed(row.useful_decision_rate_ratio),
            row.useful_decision_gate_passed,
            row.certificate_verified,
            row.registry_certified,
            row.stale_thresholds_fallback,
            match row.evidence_qualified {
                Some(true) => "true",
                Some(false) => "false",
                None => "null",
            },
        );
    }
    for check in &study.registry_checks {
        println!(
            "registry class={} promoted_rows={} verified_rows={} registry_certified_rows={} stale_thresholds_fallback={} changed_ruleset_fallback={} unknown_metric_fallback={} rejected_candidate_fallback={} rejected_candidate_reason={}",
            check.class,
            check.promoted_rows,
            check.verified_rows,
            check.registry_certified_rows,
            check.stale_thresholds_fallback,
            check.changed_ruleset_fallback,
            check.unknown_metric_fallback,
            check.rejected_candidate_fallback,
            check.rejected_candidate_reason,
        );
    }
    for row in &study.holdout {
        if row.certified {
            println!(
                "holdout class={} model={} metric={} metric_class={} deterministic_pairs={} indeterminate_pairs={} agree={} false_accept={} false_acceptance_rate={} false_acceptance_interval={} false_reject={} false_rejection_rate={} false_rejection_interval={} agreement_rate={} gate_passed={} critical_invariant_false_accept={}",
                row.class,
                row.model,
                row.metric,
                row.metric_class,
                row.deterministic_pairs,
                row.indeterminate_pairs,
                row.agree,
                row.false_accept,
                row.false_acceptance_rate
                    .map_or_else(|| String::from("null"), fixed),
                interval(row.false_acceptance_interval),
                row.false_reject,
                row.false_rejection_rate
                    .map_or_else(|| String::from("null"), fixed),
                interval(row.false_rejection_interval),
                row.agreement_rate
                    .map_or_else(|| String::from("null"), fixed),
                row.gate_passed,
                row.critical_invariant_false_accept,
            );
        }
    }
    let audit = &study.audit;
    println!(
        "audit population={} selected={} false_negatives={} confirmed_rejections={} false_negative_rate={} interval=[{},{}] unaudited={} is_clean={} record_digest={} selected_ids={}",
        audit.population,
        audit.selected_ids.len(),
        audit.false_negatives,
        audit.confirmed_rejections,
        fixed(audit.false_negative_rate),
        fixed(audit.interval_lower),
        fixed(audit.interval_upper),
        audit.unaudited,
        audit.is_clean,
        audit.record_digest,
        audit.selected_ids.join(","),
    );
    let evidence = &study.evidence;
    println!(
        "evidence certificates_total={} certificates_qualified={} certificates_all_synthetic={} claim_qualified={} claim_grade={} claim_report_digest={} refused_claim_qualified={} refused_claim_reason={} refused_report_digest={}",
        evidence.certificates_total,
        evidence.certificates_qualified,
        evidence.certificates_all_synthetic,
        evidence.claim_qualified,
        evidence.claim_grade,
        evidence.claim_report_digest,
        evidence.refused_claim_qualified,
        evidence.refused_claim_reason,
        evidence.refused_report_digest,
    );
    let continuity = &study.continuity;
    println!(
        "continuity seeds={} runs={} checkpoints={} matched={} tail_matched={} final_envelope_digest={}",
        continuity.seeds,
        continuity.runs,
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
    print_gates(&study.gates);
}

fn print_receipt(receipt: &MeasuredReceipt) {
    println!(
        "receipt schema={} machine={} os={} arch={} warmup={} repetitions={} rss_kib_before={} rss_kib_after={}",
        receipt.schema,
        receipt.machine,
        receipt.os,
        receipt.arch,
        receipt.warmup,
        receipt.repetitions,
        opt_u64(receipt.rss_kib_before),
        opt_u64(receipt.rss_kib_after),
    );
    for model in &receipt.models {
        println!(
            "receipt class={} model={} declared_work_units={} measured_ns_per_paired_evaluation={} measured_evaluations_per_cpu_hour={}",
            model.class,
            model.model,
            model.declared_work_units,
            fixed(model.measured_ns_per_paired_evaluation),
            fixed(model.measured_evaluations_per_cpu_hour),
        );
    }
}

fn write_artifact(path: &str, contents: &str) -> Result<(), String> {
    fs::create_dir_all(Path::new(OUTPUT_DIR))
        .map_err(|error| format!("create {OUTPUT_DIR} failed: {error}"))?;
    fs::write(path, contents).map_err(|error| format!("write {path} failed: {error}"))
}

fn run() -> Result<(), String> {
    let json = std::env::args().skip(1).any(|arg| arg == "--json");
    let study = run_study().map_err(|error| error.to_string())?;
    let document = study_json(&study).map_err(|error| error.to_string())?;
    if json {
        println!("{document}");
        return Ok(());
    }
    let receipt = measure_receipt();
    let receipt_document = receipt_json(&receipt).map_err(|error| error.to_string())?;
    write_artifact(STUDY_PATH, &format!("{document}\n"))?;
    write_artifact(RECEIPT_PATH, &format!("{receipt_document}\n"))?;
    print_study(&study);
    print_receipt(&receipt);
    println!(
        "artifacts study={STUDY_PATH} receipt={RECEIPT_PATH} study_digest={} receipt_digest={}",
        study.digest,
        sim_experiment::canonical::fnv1a64_digest(receipt_document.as_bytes()),
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("fidelity-study failed: {message}");
            ExitCode::FAILURE
        }
    }
}
