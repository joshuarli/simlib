//! Executable branching proof and release benchmark receipt.
//!
//! Usage:
//! - `branch-study` runs the semantic proof and the measured study, printing
//!   deterministic assertions and host receipts. It exits unsuccessfully when
//!   any semantic assertion or receipt command fails; timing values vary by
//!   host and are never asserted to equal fixed numbers.
//! - `branch-study --rss-probe <backend> <workload> <pages>` is the hidden
//!   fresh-process RSS child used by the study.

use std::process::ExitCode;

use branching::SuiteError;
use branching::bench::{self, BackendKind, GateDecision, StudyReport, WorkloadKind};
use branching::proof::{self, ProofReport};

fn print_proof(report: &ProofReport) {
    for workload in &report.workloads {
        println!(
            "proof workload={} pages={} actions_per_run={} branches={} snapshots={} rollbacks={} checkpoints_compared={} checkpoint_bytes_equal={} canonical_roundtrip={} final_digest={}",
            workload.workload,
            workload.page_count,
            workload.action_units,
            workload.branches_created,
            workload.snapshots,
            workload.rollbacks,
            workload.checkpoints_compared,
            workload.checkpoint_bytes_equal,
            workload.canonical_roundtrip,
            workload.final_digest
        );
    }
    println!(
        "proof isolation_checks={} rollback_checks={} repeated_divergence_generations={} repeated_divergence_checks={} drop_reclaim_checks={} cow_sharing_checks={} rng_coupling_checks={} encoding_rejection_checks={}",
        report.isolation_checks,
        report.rollback_checks,
        report.repeated_divergence_generations,
        report.repeated_divergence_checks,
        report.drop_reclaim_checks,
        report.cow_sharing_checks,
        report.rng_coupling_checks,
        report.encoding_rejection_checks
    );
}

fn print_gate(gate: &GateDecision) {
    println!(
        "gate representative={} other={} baseline={} candidate={} min_improvement_pct={:.2} max_regression_pct={:.2}",
        gate.representative.name(),
        gate.other.name(),
        gate.baseline.name(),
        gate.candidate.name(),
        gate.min_improvement_percent,
        gate.max_regression_percent
    );
    println!(
        "gate representative_branch_improvement_pct={:.2} representative_rss_improvement_pct={:.2} representative_branch_pass={} representative_rss_pass={} representative_improvement_pass={}",
        gate.rep_branch_improvement_percent,
        gate.rep_rss_improvement_percent,
        gate.rep_branch_pass,
        gate.rep_rss_pass,
        gate.rep_improvement_pass
    );
    println!(
        "gate other_branch_regression_pct={:.2} other_rss_regression_pct={:.2} other_branch_pass={} other_rss_pass={} other_regression_pass={}",
        gate.other_branch_regression_percent,
        gate.other_rss_regression_percent,
        gate.other_branch_pass,
        gate.other_rss_pass,
        gate.other_regression_pass
    );
    println!(
        "gate adopt_candidate={} verdict={}",
        gate.adopt_candidate, gate.verdict
    );
}

fn print_study(report: &StudyReport) {
    println!(
        "machine os={} arch={} os_version={} cpu_brand={:?} logical_cpus={}",
        report.machine.os,
        report.machine.arch,
        report.machine.os_version,
        report.machine.cpu_brand,
        report.machine.logical_cpus
    );
    println!(
        "study timing_rounds={} warmup_rounds={} rss_probe_repeats={}",
        report.timing_rounds, report.warmup_rounds, report.rss_probe_repeats
    );
    for workload in &report.workloads {
        println!(
            "study workload={} pages={} cells={} action_units={} branches={} snapshots={} rollbacks={} checkpoints={} canonical_bytes_len={} final_digest={}",
            workload.workload.name(),
            workload.spec.cell_pages,
            workload.spec.cell_count(),
            workload.action_units,
            workload.branches_created,
            workload.snapshots,
            workload.rollbacks,
            workload.checkpoints_recorded,
            workload.final_canonical_bytes,
            workload.final_digest
        );
        for backend in &workload.backends {
            let timing = &backend.timing;
            let rss = &backend.rss;
            println!(
                "study workload={} backend={} rounds={} branch_ns_median={} branch_ns_min={} branch_ns_max={} checkpoint_ns_median={} total_ns_median={} rss_initial_kib_median={} rss_peak_delta_kib_median={} rss_after_drop_delta_kib_median={} rss_cycle_growth_kib_median={}",
                workload.workload.name(),
                backend.backend.name(),
                timing.rounds,
                timing.branch_ns_median,
                timing.branch_ns_min,
                timing.branch_ns_max,
                timing.checkpoint_ns_median,
                timing.total_ns_median,
                rss.initial_kib_median,
                rss.peak_delta_kib_median,
                rss.after_drop_delta_kib_median,
                rss.cycle_growth_kib_median
            );
        }
    }
    print_gate(&report.gate);
}

fn run_rss_probe_mode(args: &[String]) -> Result<(), SuiteError> {
    if args.len() != 5 {
        return Err(SuiteError::Invariant(
            "usage: branch-study --rss-probe <backend> <workload> <pages>".to_owned(),
        ));
    }
    let backend = BackendKind::parse(&args[2])
        .ok_or_else(|| SuiteError::Invariant(format!("unknown RSS probe backend {}", args[2])))?;
    let workload = WorkloadKind::parse(&args[3])
        .ok_or_else(|| SuiteError::Invariant(format!("unknown RSS probe workload {}", args[3])))?;
    let pages = args[4]
        .parse::<usize>()
        .map_err(|error| SuiteError::Invariant(format!("invalid RSS probe pages: {error}")))?;
    bench::run_rss_probe_child_cli(backend, workload, pages)
}

fn run() -> Result<(), SuiteError> {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--rss-probe") {
        return run_rss_probe_mode(&args);
    }
    let proof_report = proof::prove_all()?;
    print_proof(&proof_report);
    let study_report = bench::run_study()?;
    print_study(&study_report);

    // The verdict is computed by the predeclared gate; assert only that the
    // decision matches its two conjuncts, never a timing value.
    let gate = &study_report.gate;
    if gate.adopt_candidate != (gate.rep_improvement_pass && gate.other_regression_pass) {
        return Err(SuiteError::Invariant(
            "gate verdict does not match its declared conditions".to_owned(),
        ));
    }
    println!(
        "branch-study: ok proof_workloads={} gate_verdict={}",
        proof_report.workloads.len(),
        gate.verdict
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("branch-study: FAILED: {error}");
            ExitCode::FAILURE
        }
    }
}
