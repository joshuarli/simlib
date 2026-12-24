//! Integration tests for the branching storage study.

use branching::bench::{
    BackendKind, GateInputs, PREDECLARED_THRESHOLDS, WorkloadKind, evaluate_gate, read_rss_kib,
};
use branching::model::{HEADER_BYTES, World, canonical_digest, forked_header};
use branching::proof;
use branching::storage::PAGE_CELLS;
use sim_core::rng::StreamScheme;

#[test]
fn proof_asserts_branching_semantics_across_workloads_and_backends() {
    let report = proof::prove_all().expect("branching semantic proof should pass");
    assert_eq!(report.workloads.len(), 2);
    for workload in &report.workloads {
        assert!(workload.checkpoint_bytes_equal);
        assert!(workload.canonical_roundtrip);
        assert!(workload.checkpoints_compared > 80);
        assert!(workload.action_units > 0);
        assert_eq!(workload.branches_created, 32);
        assert_eq!(workload.snapshots, 32);
        assert_eq!(workload.rollbacks, 32);
    }
    assert!(report.isolation_checks >= 24);
    assert!(report.rollback_checks >= 18);
    assert_eq!(report.repeated_divergence_generations, 48);
    assert!(report.repeated_divergence_checks >= 500);
    assert!(report.drop_reclaim_checks >= 9);
    assert_eq!(report.cow_sharing_checks, 8);
    assert!(report.rng_coupling_checks >= 30);
    assert!(report.encoding_rejection_checks >= 8);
}

#[test]
fn canonical_bytes_and_rng_fork_coupling_are_deterministic() {
    let cells = 4 * PAGE_CELLS;
    let world = World::from_seed(0x2026, cells).expect("nonzero state");
    let first = world.canonical_bytes();
    let second = world.canonical_bytes();
    assert_eq!(first, second);
    assert_eq!(first.len(), HEADER_BYTES + cells * 4);
    let decoded = World::decode(&first).expect("canonical bytes decode");
    assert_eq!(decoded.canonical_bytes(), first);
    assert_eq!(decoded.cell_count(), cells);
    assert_eq!(canonical_digest(&first), canonical_digest(&second));
    assert_eq!(world.header.clock, 0);
    assert_eq!(world.header.generation, 0);
    assert_eq!(world.header.actions, 0);
    assert_eq!(world.header.rng.draws(), 0);

    let parent_before = world.header.clone();
    let child_a = forked_header(&world.header, 7);
    let child_b = forked_header(&world.header, 8);
    assert_eq!(world.header, parent_before);
    assert_eq!(child_a.generation, 1);
    assert_eq!(child_a.clock, 0);
    assert_eq!(child_a.actions, 0);
    assert_eq!(child_a.rng.draws(), 0);
    assert_eq!(
        child_a.rng.raw_state(),
        StreamScheme::fork_state(parent_before.rng.raw_state(), 7)
    );
    assert_eq!(
        child_b.rng.raw_state(),
        StreamScheme::fork_state(parent_before.rng.raw_state(), 8)
    );
    assert_ne!(child_a.rng.raw_state(), child_b.rng.raw_state());
    assert_ne!(child_a.rng.raw_state(), parent_before.rng.raw_state());
}

#[test]
fn gate_policy_requires_improvement_and_bounded_regression() {
    let baseline = |rep_branch, rep_cand, rep_base_rss, rep_cand_rss| GateInputs {
        representative: WorkloadKind::Sparse,
        other: WorkloadKind::Dense,
        baseline: BackendKind::DeepClone,
        candidate: BackendKind::PageCow,
        rep_baseline_branch_ns: rep_branch,
        rep_candidate_branch_ns: rep_cand,
        rep_baseline_peak_delta_kib: rep_base_rss,
        rep_candidate_peak_delta_kib: rep_cand_rss,
        other_baseline_branch_ns: 1_000,
        other_candidate_branch_ns: 1_050,
        other_baseline_peak_delta_kib: 1_000,
        other_candidate_peak_delta_kib: 1_050,
    };
    let thresholds = PREDECLARED_THRESHOLDS;
    assert_eq!(thresholds.min_improvement_percent, 20.0);
    assert_eq!(thresholds.max_regression_percent, 5.0);

    let adopt = evaluate_gate(&baseline(1_000, 800, 1_000, 1_000), &thresholds);
    assert!(adopt.adopt_candidate);
    assert_eq!(adopt.verdict, "adopt-candidate");
    assert!(adopt.rep_branch_pass);

    let rss_only = evaluate_gate(&baseline(1_000, 990, 1_000, 790), &thresholds);
    assert!(rss_only.adopt_candidate);
    assert!(!rss_only.rep_branch_pass);
    assert!(rss_only.rep_rss_pass);

    let too_small = evaluate_gate(&baseline(1_000, 810, 1_000, 1_000), &thresholds);
    assert!(!too_small.adopt_candidate);
    assert_eq!(too_small.verdict, "retain-baseline");

    let mut regressed = baseline(1_000, 800, 1_000, 1_000);
    regressed.other_candidate_branch_ns = 1_061;
    let branch_regression = evaluate_gate(&regressed, &thresholds);
    assert!(!branch_regression.other_branch_pass);
    assert!(!branch_regression.adopt_candidate);
    assert_eq!(branch_regression.verdict, "retain-baseline");

    let mut rss_regressed = baseline(1_000, 800, 1_000, 1_000);
    rss_regressed.other_candidate_peak_delta_kib = 1_061;
    let rss_regression = evaluate_gate(&rss_regressed, &thresholds);
    assert!(!rss_regression.other_rss_pass);
    assert!(!rss_regression.adopt_candidate);

    assert!(read_rss_kib().expect("ps RSS receipt works") > 0);
}
