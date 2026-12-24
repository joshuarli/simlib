//! Semantic proof for all branching backends.
//!
//! The proof runs both mutation-density workloads on deep clone, serialized
//! replay checkpoint/reload and page copy-on-write, then asserts:
//!
//! - branch isolation between parent, siblings and descendants;
//! - exact rollback of bytes, counters and RNG state;
//! - repeated divergence across many generations;
//! - drop/reclaim accounting, including page-sharing reference counts for the
//!   copy-on-write candidate;
//! - RNG coupling through `sim-core`'s frozen fork derivation (parent
//!   untouched, children distinct, draws isolated);
//! - byte-identical canonical bytes at every checkpoint between baseline and
//!   candidate, canonical decode/encode round-trips and fail-closed rejection
//!   of malformed payloads.
//!
//! The proof uses a scaled state size for full retained-byte checkpoints; the
//! release benchmark additionally asserts byte-identical final canonical bytes
//! at the full benchmark size.

use sim_core::rng::StreamScheme;

use crate::SuiteError;
use crate::model::{ModelError, PAYLOAD_MAGIC, PAYLOAD_VERSION, World, canonical_digest};
use crate::storage::{BranchStore, CheckpointState, DeepCloneState, PAGE_CELLS, PageCowState};
use crate::workload::{PROOF_PAGE_COUNT, WorkloadOutcome, WorkloadSpec, apply_mutations, execute};

/// Number of generations in the dedicated repeated-divergence lineage check.
pub const REPEATED_DIVERGENCE_GENERATIONS: u32 = 48;

/// Result of proving one mutation-density workload across every backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkloadProof {
    /// Workload name.
    pub workload: &'static str,
    /// State page count used by the proof.
    pub page_count: usize,
    /// Deterministic mutation action units per run.
    pub action_units: u64,
    /// Branches created per run.
    pub branches_created: u64,
    /// Snapshots captured per run.
    pub snapshots: u64,
    /// Rollbacks restored per run.
    pub rollbacks: u64,
    /// Checkpoints compared byte-for-byte.
    pub checkpoints_compared: usize,
    /// Final canonical digest shared by every backend.
    pub final_digest: String,
    /// True when every backend's checkpoint bytes matched exactly.
    pub checkpoint_bytes_equal: bool,
    /// True when canonical decode/encode round-tripped every checkpoint.
    pub canonical_roundtrip: bool,
}

/// Complete semantic proof report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofReport {
    /// Per-workload cross-backend proofs.
    pub workloads: Vec<WorkloadProof>,
    /// Branch isolation assertions across all backends.
    pub isolation_checks: u64,
    /// Rollback assertions across all backends.
    pub rollback_checks: u64,
    /// Repeated-divergence generations verified per backend.
    pub repeated_divergence_generations: u32,
    /// Repeated-divergence assertions across all backends.
    pub repeated_divergence_checks: u64,
    /// Drop/reclaim assertions across all backends.
    pub drop_reclaim_checks: u64,
    /// Page copy-on-write sharing/localisation assertions.
    pub cow_sharing_checks: u64,
    /// RNG coupling assertions across all backends.
    pub rng_coupling_checks: u64,
    /// Canonical payload rejection assertions.
    pub encoding_rejection_checks: u64,
}

fn ensure(condition: bool, message: impl Into<String>) -> Result<(), SuiteError> {
    if condition {
        Ok(())
    } else {
        Err(SuiteError::Invariant(message.into()))
    }
}

fn assert_bytes_eq(left: &[u8], right: &[u8], context: &str) -> Result<(), SuiteError> {
    if left == right {
        Ok(())
    } else {
        Err(SuiteError::Invariant(format!(
            "{context}: canonical bytes differ ({} vs {} bytes)",
            left.len(),
            right.len()
        )))
    }
}

fn compare_checkpoint_bytes(
    baseline: &WorkloadOutcome,
    candidate: &WorkloadOutcome,
    context: &str,
) -> Result<usize, SuiteError> {
    ensure(
        baseline.checkpoints.len() == candidate.checkpoints.len(),
        format!("{context}: checkpoint count differs"),
    )?;
    let mut compared = 0usize;
    for (left, right) in baseline.checkpoints.iter().zip(&candidate.checkpoints) {
        ensure(
            left.label == right.label && left.len == right.len && left.digest == right.digest,
            format!("{context}: checkpoint metadata differs for {}", left.label),
        )?;
        let left_bytes = left.bytes.as_deref().ok_or_else(|| {
            SuiteError::Invariant(format!(
                "{context}: missing baseline bytes for {}",
                left.label
            ))
        })?;
        let right_bytes = right.bytes.as_deref().ok_or_else(|| {
            SuiteError::Invariant(format!(
                "{context}: missing candidate bytes for {}",
                right.label
            ))
        })?;
        assert_bytes_eq(
            left_bytes,
            right_bytes,
            &format!("{context} checkpoint {}", left.label),
        )?;
        compared += 1;
    }
    Ok(compared)
}

fn canonical_roundtrip_check(outcome: &WorkloadOutcome) -> Result<(), SuiteError> {
    for checkpoint in &outcome.checkpoints {
        let bytes = checkpoint.bytes.as_deref().ok_or_else(|| {
            SuiteError::Invariant(format!(
                "proof requires retained bytes for checkpoint {}",
                checkpoint.label
            ))
        })?;
        let decoded = World::decode(bytes)?;
        assert_bytes_eq(
            &decoded.canonical_bytes(),
            bytes,
            &format!("canonical roundtrip {}", checkpoint.label),
        )?;
        ensure(
            canonical_digest(bytes) == checkpoint.digest,
            format!("checkpoint digest mismatch for {}", checkpoint.label),
        )?;
    }
    Ok(())
}

fn prove_workload(spec: &WorkloadSpec) -> Result<WorkloadProof, SuiteError> {
    let deep = execute::<DeepCloneState>(spec, true)?;
    let checkpoint = execute::<CheckpointState>(spec, true)?;
    let cow = execute::<PageCowState>(spec, true)?;

    deep.outcome.assert_deterministic_eq(&checkpoint.outcome)?;
    deep.outcome.assert_deterministic_eq(&cow.outcome)?;

    let mut checkpoints_compared = compare_checkpoint_bytes(
        &deep.outcome,
        &checkpoint.outcome,
        &format!("{} deep-vs-checkpoint", spec.name),
    )?;
    checkpoints_compared += compare_checkpoint_bytes(
        &deep.outcome,
        &cow.outcome,
        &format!("{} deep-vs-page-cow", spec.name),
    )?;

    assert_bytes_eq(
        &deep.outcome.final_canonical,
        &checkpoint.outcome.final_canonical,
        &format!("{} final deep-vs-checkpoint", spec.name),
    )?;
    assert_bytes_eq(
        &deep.outcome.final_canonical,
        &cow.outcome.final_canonical,
        &format!("{} final deep-vs-page-cow", spec.name),
    )?;
    canonical_roundtrip_check(&deep.outcome)?;
    ensure(
        deep.outcome.final_digest == canonical_digest(&deep.outcome.final_canonical),
        format!("{} final digest mismatch", spec.name),
    )?;
    ensure(
        deep.outcome.final_canonical.len() == spec.canonical_bytes_len(),
        format!("{} final canonical byte length mismatch", spec.name),
    )?;

    Ok(WorkloadProof {
        workload: spec.name,
        page_count: spec.cell_pages,
        action_units: deep.outcome.action_units,
        branches_created: deep.outcome.branches_created,
        snapshots: deep.outcome.snapshots,
        rollbacks: deep.outcome.rollbacks,
        checkpoints_compared,
        final_digest: deep.outcome.final_digest,
        checkpoint_bytes_equal: true,
        canonical_roundtrip: true,
    })
}

fn check_isolation<S: BranchStore>(label: &str) -> Result<u64, SuiteError> {
    let spec = WorkloadSpec::sparse(4);
    let world = World::from_seed(0x1501, spec.cell_count())?;
    let parent = S::from_world(&world)?;
    let parent_bytes = parent.canonical_bytes();

    let mut left = parent.fork_branch(11)?;
    let mut right = parent.fork_branch(12)?;
    let right_before = right.canonical_bytes();

    let left_cell = left.cell(7);
    left.set_cell(7, left_cell ^ 0x00A5_5A5A);
    left.header_mut().rng.next_u64();
    let left_after = left.canonical_bytes();

    let mut checks = 0u64;
    ensure(
        left_after != parent_bytes,
        format!("{label}: left mutation did not change child bytes"),
    )?;
    checks += 1;
    assert_bytes_eq(
        &parent.canonical_bytes(),
        &parent_bytes,
        &format!("{label}: parent after left mutation"),
    )?;
    checks += 1;
    assert_bytes_eq(
        &right.canonical_bytes(),
        &right_before,
        &format!("{label}: sibling after left mutation"),
    )?;
    checks += 1;

    let right_cell = right.cell(PAGE_CELLS + 3);
    right.set_cell(PAGE_CELLS + 3, right_cell ^ 0x005A_A5A5);
    ensure(
        right.canonical_bytes() != right_before,
        format!("{label}: right mutation did not change child bytes"),
    )?;
    checks += 1;
    assert_bytes_eq(
        &left.canonical_bytes(),
        &left_after,
        &format!("{label}: sibling after right mutation"),
    )?;
    checks += 1;
    assert_bytes_eq(
        &parent.canonical_bytes(),
        &parent_bytes,
        &format!("{label}: parent after right mutation"),
    )?;
    checks += 1;

    let mut grandchild = left.fork_branch(13)?;
    grandchild.set_cell(0, grandchild.cell(0) ^ 0x0000_FFFF);
    assert_bytes_eq(
        &left.canonical_bytes(),
        &left_after,
        &format!("{label}: child after grandchild mutation"),
    )?;
    checks += 1;
    assert_bytes_eq(
        &parent.canonical_bytes(),
        &parent_bytes,
        &format!("{label}: parent after grandchild mutation"),
    )?;
    checks += 1;
    Ok(checks)
}

fn check_rollback<S: BranchStore>(label: &str) -> Result<u64, SuiteError> {
    let spec = WorkloadSpec::sparse(3);
    let world = World::from_seed(0x1502, spec.cell_count())?;
    let mut state = S::from_world(&world)?;
    let _ = apply_mutations(&mut state, &spec, 5)?;
    let snapshot = state.snapshot()?;
    let snapshot_bytes = state.canonical_bytes();
    let raw_state = state.header().rng.raw_state();
    let draws = state.header().rng.draws();
    let snapshot_actions = state.header().actions;
    let snapshot_clock = state.header().clock;

    let _ = apply_mutations(&mut state, &spec, 6)?;
    let mut checks = 0u64;
    ensure(
        state.canonical_bytes() != snapshot_bytes,
        format!("{label}: post-snapshot mutation did not change state"),
    )?;
    checks += 1;
    ensure(
        state.header().actions == snapshot_actions + 6
            && state.header().clock == snapshot_clock + 6,
        format!("{label}: action/clock counters did not advance with mutations"),
    )?;
    checks += 1;

    // A fork and child mutation between snapshot and rollback must not
    // corrupt the retained snapshot in any backend.
    let mut child = state.fork_branch(21)?;
    let _ = apply_mutations(&mut child, &spec, 4)?;
    state.rollback(&snapshot)?;
    assert_bytes_eq(
        &state.canonical_bytes(),
        &snapshot_bytes,
        &format!("{label}: rollback bytes"),
    )?;
    checks += 1;
    ensure(
        state.header().rng.raw_state() == raw_state && state.header().rng.draws() == draws,
        format!("{label}: rollback did not restore RNG state"),
    )?;
    checks += 1;
    ensure(
        state.header().actions == snapshot_actions && state.header().clock == snapshot_clock,
        format!("{label}: rollback did not restore action/clock counters"),
    )?;
    checks += 1;

    let _ = apply_mutations(&mut state, &spec, 3)?;
    state.rollback(&snapshot)?;
    assert_bytes_eq(
        &state.canonical_bytes(),
        &snapshot_bytes,
        &format!("{label}: repeated rollback bytes"),
    )?;
    checks += 1;
    drop(child);
    Ok(checks)
}

fn check_repeated_divergence<S: BranchStore>(label: &str) -> Result<(u64, Vec<u8>), SuiteError> {
    let spec = WorkloadSpec::sparse(4);
    let world = World::from_seed(0x1503, spec.cell_count())?;
    let mut lineage = S::from_world(&world)?;
    let mut checks = 0u64;

    for generation in 0..REPEATED_DIVERGENCE_GENERATIONS {
        let parent_bytes = lineage.canonical_bytes();
        let parent_raw = lineage.header().rng.raw_state();
        let parent_draws = lineage.header().rng.draws();
        let tag = u64::from(generation) + 1;
        let mut child = lineage.fork_branch(tag)?;
        ensure(
            child.header().generation == generation.saturating_add(1) as u64,
            format!("{label}: generation {generation} wrong child generation"),
        )?;
        checks += 1;
        assert_bytes_eq(
            &lineage.canonical_bytes(),
            &parent_bytes,
            &format!("{label}: parent after fork generation {generation}"),
        )?;
        checks += 1;
        ensure(
            lineage.header().rng.raw_state() == parent_raw
                && lineage.header().rng.draws() == parent_draws,
            format!("{label}: parent RNG mutated at fork generation {generation}"),
        )?;
        checks += 1;
        let child_before = child.canonical_bytes();
        let _ = apply_mutations(&mut child, &spec, 3)?;
        ensure(
            child.canonical_bytes() != child_before,
            format!("{label}: child did not diverge at generation {generation}"),
        )?;
        checks += 1;
        assert_bytes_eq(
            &lineage.canonical_bytes(),
            &parent_bytes,
            &format!("{label}: parent after child mutation generation {generation}"),
        )?;
        checks += 1;
        lineage = child;
    }
    Ok((checks, lineage.canonical_bytes()))
}

fn check_drop_reclaim<S: BranchStore>(label: &str) -> Result<u64, SuiteError> {
    let spec = WorkloadSpec::sparse(4);
    let world = World::from_seed(0x1504, spec.cell_count())?;
    let parent = S::from_world(&world)?;
    let parent_bytes = parent.canonical_bytes();

    let mut first_branch_bytes = None;
    {
        let mut branches = Vec::with_capacity(16);
        for index in 0..16u64 {
            let mut branch = parent.fork_branch(index + 1)?;
            let _ = apply_mutations(&mut branch, &spec, 2)?;
            let bytes = branch.canonical_bytes();
            if index == 0 {
                first_branch_bytes = Some(bytes.clone());
            }
            branches.push(branch);
        }
        assert_bytes_eq(
            &parent.canonical_bytes(),
            &parent_bytes,
            &format!("{label}: parent while branches live"),
        )?;
    }
    let parent_after_drop = parent.canonical_bytes();
    assert_bytes_eq(
        &parent_after_drop,
        &parent_bytes,
        &format!("{label}: parent after branch drop"),
    )?;

    let mut rebuilt = parent.fork_branch(1)?;
    let _ = apply_mutations(&mut rebuilt, &spec, 2)?;
    assert_bytes_eq(
        &rebuilt.canonical_bytes(),
        first_branch_bytes.as_deref().unwrap_or(&[]),
        &format!("{label}: deterministic fork after drop/reclaim"),
    )?;
    Ok(3)
}

fn check_page_cow_sharing() -> Result<u64, SuiteError> {
    let spec = WorkloadSpec::sparse(4);
    let world = World::from_seed(0x1505, spec.cell_count())?;
    let base = PageCowState::from_world(&world)?;
    let mut checks = 0u64;

    ensure(base.shared_page_count() == 0, "cow base should own pages")?;
    checks += 1;

    let mut branch = base.fork_branch(31)?;
    ensure(
        branch.shared_page_count() == 4,
        "cow fork should share all four pages",
    )?;
    checks += 1;

    let base_before = base.canonical_bytes();
    branch.set_cell(PAGE_CELLS + 9, branch.cell(PAGE_CELLS + 9) ^ 0x00FF_00FF);
    ensure(
        base.shared_page_count() == 3 && branch.shared_page_count() == 3,
        "cow single-page write should copy exactly one page",
    )?;
    checks += 1;
    assert_bytes_eq(
        &base.canonical_bytes(),
        &base_before,
        "cow base after branch write",
    )?;
    checks += 1;

    let snapshot = branch.snapshot()?;
    ensure(
        branch.shared_page_count() == 4,
        "cow snapshot should share all branch pages",
    )?;
    checks += 1;
    let snapshot_bytes = branch.canonical_bytes();
    branch.set_cell(3, branch.cell(3) ^ 0x0000_00FF);
    branch.rollback(&snapshot)?;
    assert_bytes_eq(
        &branch.canonical_bytes(),
        &snapshot_bytes,
        "cow rollback bytes",
    )?;
    checks += 1;
    drop(snapshot);
    ensure(
        branch.shared_page_count() == 3,
        "cow dropping snapshot should release its pages",
    )?;
    checks += 1;
    drop(branch);
    ensure(
        base.shared_page_count() == 0,
        "cow dropping branch should release shared pages",
    )?;
    checks += 1;
    Ok(checks)
}

fn rng_fork_state(parent_raw: u64, tag: u64) -> u64 {
    StreamScheme::fork_state(parent_raw, tag)
}

fn check_rng_coupling<S: BranchStore>(label: &str) -> Result<u64, SuiteError> {
    let spec = WorkloadSpec::sparse(2);
    let world = World::from_seed(0x1506, spec.cell_count())?;
    let parent = S::from_world(&world)?;
    let parent_bytes = parent.canonical_bytes();
    let parent_raw = parent.header().rng.raw_state();
    let parent_draws = parent.header().rng.draws();

    let mut child_a = parent.fork_branch(7)?;
    let child_b = parent.fork_branch(8)?;
    let mut checks = 0u64;

    ensure(
        child_a.header().rng.raw_state() == rng_fork_state(parent_raw, 7)
            && child_a.header().rng.draws() == 0,
        format!("{label}: child A RNG does not match sim-core fork derivation"),
    )?;
    checks += 1;
    ensure(
        child_b.header().rng.raw_state() == rng_fork_state(parent_raw, 8)
            && child_b.header().rng.raw_state() != child_a.header().rng.raw_state(),
        format!("{label}: child B RNG is not a distinct sim-core fork"),
    )?;
    checks += 1;
    ensure(
        child_a.header().generation == parent.header().generation.wrapping_add(1)
            && child_b.header().generation == parent.header().generation.wrapping_add(1),
        format!("{label}: forked generation counter is wrong"),
    )?;
    checks += 1;
    assert_bytes_eq(
        &parent.canonical_bytes(),
        &parent_bytes,
        &format!("{label}: parent bytes after forks"),
    )?;
    checks += 1;
    ensure(
        parent.header().rng.raw_state() == parent_raw
            && parent.header().rng.draws() == parent_draws,
        format!("{label}: parent RNG changed by forking"),
    )?;
    checks += 1;

    let child_b_bytes = child_b.canonical_bytes();
    let _ = child_a.header_mut().rng.next_u64();
    ensure(
        child_a.header().rng.draws() == 1
            && parent.header().rng.draws() == parent_draws
            && child_b.header().rng.draws() == 0,
        format!("{label}: RNG draws leaked between parent, child and sibling"),
    )?;
    checks += 1;
    assert_bytes_eq(
        &parent.canonical_bytes(),
        &parent_bytes,
        &format!("{label}: parent bytes after child draw"),
    )?;
    checks += 1;
    assert_bytes_eq(
        &child_b.canonical_bytes(),
        &child_b_bytes,
        &format!("{label}: sibling bytes after child draw"),
    )?;
    checks += 1;

    let a_raw = child_a.header().rng.raw_state();
    let a_draws = child_a.header().rng.draws();
    let grandchild = child_a.fork_branch(9)?;
    ensure(
        grandchild.header().rng.raw_state() == rng_fork_state(a_raw, 9)
            && grandchild.header().rng.draws() == 0,
        format!("{label}: grandchild RNG does not descend from child state"),
    )?;
    checks += 1;
    ensure(
        child_a.header().rng.raw_state() == a_raw && child_a.header().rng.draws() == a_draws,
        format!("{label}: child RNG changed by grandchild fork"),
    )?;
    checks += 1;
    Ok(checks)
}

fn check_canonical_encoding() -> Result<u64, SuiteError> {
    let spec = WorkloadSpec::sparse(2);
    let world = World::from_seed(0x1507, spec.cell_count())?;
    let bytes = world.canonical_bytes();
    let decoded = World::decode(&bytes)?;
    assert_bytes_eq(
        &decoded.canonical_bytes(),
        &bytes,
        "canonical world roundtrip",
    )?;
    let mut checks = 0u64;
    checks += 1;
    ensure(
        bytes[..PAYLOAD_MAGIC.len()] == PAYLOAD_MAGIC[..],
        "canonical payload magic mismatch",
    )?;
    checks += 1;

    let mut bad_magic = bytes.clone();
    bad_magic[0] ^= 1;
    ensure(
        World::decode(&bad_magic) == Err(ModelError::BadMagic),
        "bad magic was not rejected",
    )?;
    checks += 1;

    let mut bad_version = bytes.clone();
    bad_version[8..12].copy_from_slice(&(PAYLOAD_VERSION + 1).to_le_bytes());
    ensure(
        World::decode(&bad_version) == Err(ModelError::UnsupportedVersion(PAYLOAD_VERSION + 1)),
        "unsupported version was not rejected",
    )?;
    checks += 1;

    let mut zero_cells = bytes.clone();
    zero_cells[12..20].copy_from_slice(&0u64.to_le_bytes());
    ensure(
        World::decode(&zero_cells) == Err(ModelError::ZeroCellCount),
        "zero cell count was not rejected",
    )?;
    checks += 1;

    let truncated = &bytes[..bytes.len() - 1];
    ensure(
        matches!(World::decode(truncated), Err(ModelError::Truncated { .. })),
        "truncated payload was not rejected",
    )?;
    checks += 1;

    let mut trailing = bytes.clone();
    trailing.push(0);
    ensure(
        World::decode(&trailing) == Err(ModelError::TrailingBytes { count: 1 }),
        "trailing bytes were not rejected",
    )?;
    checks += 1;

    ensure(
        World::from_seed(1, 0) == Err(ModelError::ZeroCellCount),
        "zero-cell world construction was not rejected",
    )?;
    checks += 1;

    let mut huge_cells = bytes.clone();
    huge_cells[12..20].copy_from_slice(&u64::MAX.to_le_bytes());
    ensure(
        matches!(
            World::decode(&huge_cells),
            Err(ModelError::InvalidCellCount(u64::MAX))
        ),
        "unrepresentable cell count was not rejected",
    )?;
    checks += 1;
    Ok(checks)
}

/// Runs the complete branching semantic proof across all backends.
///
/// # Errors
///
/// Returns [`SuiteError::Storage`] or [`SuiteError::Invariant`] on the first
/// failed semantic assertion. A successful return proves only the tested
/// synthetic workloads; it does not claim external parity.
pub fn prove_all() -> Result<ProofReport, SuiteError> {
    let specs = [
        WorkloadSpec::sparse(PROOF_PAGE_COUNT),
        WorkloadSpec::dense(PROOF_PAGE_COUNT),
    ];
    let mut workloads = Vec::with_capacity(specs.len());
    for spec in &specs {
        workloads.push(prove_workload(spec)?);
    }

    let mut isolation_checks = 0u64;
    let mut rollback_checks = 0u64;
    let mut drop_reclaim_checks = 0u64;
    let mut rng_coupling_checks = 0u64;

    macro_rules! check_backend {
        ($state:ty, $label:literal) => {{
            isolation_checks += check_isolation::<$state>($label)?;
            rollback_checks += check_rollback::<$state>($label)?;
            drop_reclaim_checks += check_drop_reclaim::<$state>($label)?;
            rng_coupling_checks += check_rng_coupling::<$state>($label)?;
        }};
    }

    check_backend!(DeepCloneState, "deep-clone");
    check_backend!(CheckpointState, "checkpoint");
    check_backend!(PageCowState, "page-cow");

    let (deep_checks, deep_final) = check_repeated_divergence::<DeepCloneState>("deep-clone")?;
    let (checkpoint_checks, checkpoint_final) =
        check_repeated_divergence::<CheckpointState>("checkpoint")?;
    let (cow_checks, cow_final) = check_repeated_divergence::<PageCowState>("page-cow")?;
    assert_bytes_eq(
        &deep_final,
        &checkpoint_final,
        "repeated divergence deep-vs-checkpoint",
    )?;
    assert_bytes_eq(
        &deep_final,
        &cow_final,
        "repeated divergence deep-vs-page-cow",
    )?;
    let repeated_divergence_checks = deep_checks + checkpoint_checks + cow_checks;

    let cow_sharing_checks = check_page_cow_sharing()?;
    let encoding_rejection_checks = check_canonical_encoding()?;

    Ok(ProofReport {
        workloads,
        isolation_checks,
        rollback_checks,
        repeated_divergence_generations: REPEATED_DIVERGENCE_GENERATIONS,
        repeated_divergence_checks,
        drop_reclaim_checks,
        cow_sharing_checks,
        rng_coupling_checks,
        encoding_rejection_checks,
    })
}
