//! Executable proof for the synthetic dual-consumer example.
//!
//! Exits unsuccessfully when any proof assertion fails.

use std::process::ExitCode;

use dual_consumer::SuiteError;
use dual_consumer::proof::{self, ConsumerProof};

fn print_proof(proof: &ConsumerProof) {
    println!(
        "consumer={} runs={} semantic_digest={} serial_full_digest={} parallel_full_digest={}",
        proof.kind.name(),
        proof.run_count,
        proof.semantic_digest,
        proof.serial_full_digest,
        proof.parallel_full_digest,
    );
    for (workers, digest) in &proof.worker_digests {
        println!(
            "consumer={} workers={} semantic_digest={}",
            proof.kind.name(),
            workers,
            digest
        );
    }
    for (name, status) in &proof.decisions {
        println!(
            "consumer={} metric={} decision={}",
            proof.kind.name(),
            name,
            status
        );
    }
    for (name, control, intervention) in &proof.means {
        println!(
            "consumer={} metric={} control_mean={} intervention_mean={}",
            proof.kind.name(),
            name,
            format_mean(*control),
            format_mean(*intervention)
        );
    }
    println!(
        "consumer={} continuity checkpoints={} matched={} tail_matched={}",
        proof.kind.name(),
        proof.continuity.checkpoints,
        proof.continuity.matched,
        proof.continuity.tail_matched
    );
    println!(
        "consumer={} direct_trace_digest={}",
        proof.kind.name(),
        proof.direct_trace_digest
    );
}

fn format_mean(value: f64) -> String {
    format!("{value:.6}")
}

fn run() -> Result<(), SuiteError> {
    let proofs = proof::prove_all()?;
    for proof in &proofs {
        print_proof(proof);
    }
    println!(
        "dual-consumer: ok consumers={} workers={:?}",
        proofs.len(),
        proof::WORKER_COUNTS
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("dual-consumer: FAILED: {error}");
            ExitCode::FAILURE
        }
    }
}
