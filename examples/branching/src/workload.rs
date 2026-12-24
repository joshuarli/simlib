//! Deterministic branching workloads for the storage study.
//!
//! Both workloads drive the same branching lifecycle on every backend:
//!
//! 1. fork children from the current lineage with distinct `sim-core` RNG
//!    fork tags;
//! 2. mutate each child using its own forked RNG stream;
//! 3. snapshot, diverge after the snapshot, roll back to it and verify the
//!    restored canonical bytes;
//! 4. verify the parent lineage was untouched and carry one child forward as
//!    the next lineage generation, repeating divergence over many generations.
//!
//! Only mutation density differs: `sparse` concentrates writes in a few low
//! pages, while `dense` spreads churn across every page. Canonical state bytes
//! never contain timing or machine metadata; the integer action counters are
//! deterministic workload accounting, and wall-clock durations live only in
//! the returned receipt for [`crate::bench`].

use std::time::Instant;

use sim_core::rng::BoundError;

use crate::SuiteError;
use crate::model::{World, canonical_digest};
use crate::storage::{BranchStore, PAGE_CELLS};

/// Page count used by the release benchmark and long-run RSS probe.
pub const BENCH_PAGE_COUNT: usize = 128;

/// Page count used by the semantic proof so retained checkpoint bytes stay
/// small while still spanning many pages.
pub const PROOF_PAGE_COUNT: usize = 16;

/// Generations of repeated divergence in one workload run.
pub const GENERATIONS: u32 = 8;

/// Children forked from the current lineage in every generation.
pub const BRANCHES_PER_GENERATION: usize = 4;

/// Workload name for concentrated low-churn mutation.
pub const SPARSE_NAME: &str = "sparse";

/// Workload name for dispersed high-churn mutation.
pub const DENSE_NAME: &str = "dense";

/// Fixed seed for the sparse workload.
pub const SPARSE_SEED: u64 = 0x5350_4152_5345_0001;

/// Fixed seed for the dense workload.
pub const DENSE_SEED: u64 = 0x4445_4E53_4500_0002;

/// Writes per branch before its snapshot in the sparse workload.
pub const SPARSE_MUTATIONS: usize = 32;

/// Writes per branch after its snapshot (then rolled back) in the sparse
/// workload.
pub const SPARSE_POST_MUTATIONS: usize = 16;

/// Writes per branch before its snapshot at [`PROOF_PAGE_COUNT`].
pub const DENSE_PROOF_MUTATIONS: usize = 32;

/// Writes per branch after its snapshot at [`PROOF_PAGE_COUNT`].
pub const DENSE_PROOF_POST_MUTATIONS: usize = 16;

/// Parameters of one deterministic branching workload.
///
/// `cell_pages * PAGE_CELLS` cells are valid. `mutation_page_span` restricts
/// RNG-selected write targets to that many leading pages; the dense
/// constructor sets it to every page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkloadSpec {
    /// Stable workload name.
    pub name: &'static str,
    /// Root world seed.
    pub seed: u64,
    /// Number of fixed-size pages in the state.
    pub cell_pages: usize,
    /// Number of repeated divergence generations.
    pub generations: u32,
    /// Number of child branches forked per generation.
    pub branches_per_generation: usize,
    /// Mutations applied before each branch snapshot.
    pub mutations_before_snapshot: usize,
    /// Mutations applied after each branch snapshot and then rolled back.
    pub mutations_after_snapshot: usize,
    /// Leading pages eligible as RNG-selected mutation targets.
    pub mutation_page_span: usize,
}

impl WorkloadSpec {
    /// Builds the sparse low-churn profile over `cell_pages` pages.
    ///
    /// Writes stay concentrated in at most two pages, so a page copy-on-write
    /// backend should copy only a tiny fraction of the state per branch.
    #[must_use]
    pub const fn sparse(cell_pages: usize) -> Self {
        let span = if cell_pages < 2 { cell_pages } else { 2 };
        Self {
            name: SPARSE_NAME,
            seed: SPARSE_SEED,
            cell_pages,
            generations: GENERATIONS,
            branches_per_generation: BRANCHES_PER_GENERATION,
            mutations_before_snapshot: SPARSE_MUTATIONS,
            mutations_after_snapshot: SPARSE_POST_MUTATIONS,
            mutation_page_span: span,
        }
    }

    /// Builds the dense high-churn profile over `cell_pages` pages.
    ///
    /// Before-snapshot writes are `2 * cell_pages` spread across every page;
    /// after-snapshot writes are `cell_pages` spread across every page. At the
    /// proof state size (16 pages) this matches the sparse action count while
    /// dispersing it across all pages.
    #[must_use]
    pub const fn dense(cell_pages: usize) -> Self {
        Self {
            name: DENSE_NAME,
            seed: DENSE_SEED,
            cell_pages,
            generations: GENERATIONS,
            branches_per_generation: BRANCHES_PER_GENERATION,
            mutations_before_snapshot: cell_pages.saturating_mul(2),
            mutations_after_snapshot: cell_pages,
            mutation_page_span: cell_pages,
        }
    }

    /// Returns the number of logical cells.
    #[must_use]
    pub const fn cell_count(&self) -> usize {
        self.cell_pages * PAGE_CELLS
    }

    /// Returns the number of canonical bytes in one checkpointed state.
    #[must_use]
    pub const fn canonical_bytes_len(&self) -> usize {
        crate::model::HEADER_BYTES + self.cell_count() * 4
    }

    fn validate(&self) -> Result<(), SuiteError> {
        if self.cell_pages == 0 {
            return Err(SuiteError::Invariant(format!(
                "workload {} has zero pages",
                self.name
            )));
        }
        if self.branches_per_generation == 0 {
            return Err(SuiteError::Invariant(format!(
                "workload {} has zero branches per generation",
                self.name
            )));
        }
        if self.mutation_page_span == 0 || self.mutation_page_span > self.cell_pages {
            return Err(SuiteError::Invariant(format!(
                "workload {} mutation span {} is outside 1..={}",
                self.name, self.mutation_page_span, self.cell_pages
            )));
        }
        Ok(())
    }
}

/// One recorded canonical checkpoint.
///
/// `bytes` is retained only for the semantic proof; benchmark receipts keep
/// the label, length and digest to avoid holding hundreds of megabytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Checkpoint {
    /// Deterministic checkpoint label.
    pub label: String,
    /// Canonical byte length.
    pub len: usize,
    /// Diagnostic FNV-1a-64 digest label over the canonical bytes.
    pub digest: String,
    /// Exact canonical bytes when retained by the proof.
    pub bytes: Option<Vec<u8>>,
}

/// Deterministic outcome of one workload run on one backend.
///
/// Equal outcomes across backends prove identical logical branching
/// semantics; no timing or RSS value appears here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkloadOutcome {
    /// Workload name.
    pub workload: &'static str,
    /// Root seed.
    pub seed: u64,
    /// State cell count.
    pub cell_count: usize,
    /// State page count.
    pub page_count: usize,
    /// Integer mutation action count.
    pub action_units: u64,
    /// Branches forked.
    pub branches_created: u64,
    /// Snapshots captured.
    pub snapshots: u64,
    /// Rollbacks restored.
    pub rollbacks: u64,
    /// Number of checkpoints recorded.
    pub checkpoints_recorded: u64,
    /// Ordered canonical checkpoints.
    pub checkpoints: Vec<Checkpoint>,
    /// Final canonical bytes of the carried lineage.
    pub final_canonical: Vec<u8>,
    /// Diagnostic digest of [`Self::final_canonical`].
    pub final_digest: String,
}

impl WorkloadOutcome {
    /// Compares deterministic outcome fields without requiring retained bytes
    /// on every checkpoint.
    ///
    /// # Errors
    ///
    /// Returns [`SuiteError::Invariant`] when counters, labels, lengths or
    /// digest labels differ.
    pub fn assert_deterministic_eq(&self, other: &Self) -> Result<(), SuiteError> {
        if self.workload != other.workload
            || self.seed != other.seed
            || self.cell_count != other.cell_count
            || self.page_count != other.page_count
            || self.action_units != other.action_units
            || self.branches_created != other.branches_created
            || self.snapshots != other.snapshots
            || self.rollbacks != other.rollbacks
            || self.checkpoints_recorded != other.checkpoints_recorded
            || self.final_digest != other.final_digest
            || self.checkpoints.len() != other.checkpoints.len()
        {
            return Err(SuiteError::Invariant(format!(
                "workload {} outcome metadata differs between backends",
                self.workload
            )));
        }
        for (left, right) in self.checkpoints.iter().zip(&other.checkpoints) {
            if left.label != right.label || left.len != right.len || left.digest != right.digest {
                return Err(SuiteError::Invariant(format!(
                    "workload {} checkpoint {} differs between backends",
                    self.workload, left.label
                )));
            }
        }
        if self.final_canonical != other.final_canonical {
            return Err(SuiteError::Invariant(format!(
                "workload {} final canonical bytes differ between backends",
                self.workload
            )));
        }
        Ok(())
    }
}

/// Wall-clock receipt for one workload run, in nanoseconds.
///
/// These values are receipts only and never enter canonical state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TimingReceipt {
    /// Fork, mutation, snapshot and rollback time combined.
    pub branch_ns: u128,
    /// Canonical encoding and digest checkpoint time.
    pub checkpoint_ns: u128,
    /// Whole run wall-clock time.
    pub total_ns: u128,
}

/// Deterministic outcome plus wall-clock receipt of one run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkloadRun {
    /// Deterministic outcome.
    pub outcome: WorkloadOutcome,
    /// Wall-clock receipt.
    pub timing: TimingReceipt,
}

struct Recorder {
    retain_bytes: bool,
    checkpoints: Vec<Checkpoint>,
    checkpoint_ns: u128,
}

impl Recorder {
    fn new(retain_bytes: bool) -> Self {
        Self {
            retain_bytes,
            checkpoints: Vec::new(),
            checkpoint_ns: 0,
        }
    }

    fn capture<S: BranchStore>(
        &mut self,
        state: &S,
        label: String,
    ) -> Result<(Vec<u8>, String), SuiteError> {
        let start = Instant::now();
        let bytes = state.canonical_bytes();
        let digest = canonical_digest(&bytes);
        self.checkpoint_ns += start.elapsed().as_nanos();
        let len = bytes.len();
        let stored = if self.retain_bytes {
            Some(bytes.clone())
        } else {
            None
        };
        self.checkpoints.push(Checkpoint {
            label,
            len,
            digest: digest.clone(),
            bytes: stored,
        });
        Ok((bytes, digest))
    }
}

fn rng_bound_error(workload: &'static str, error: BoundError) -> SuiteError {
    SuiteError::Invariant(format!(
        "workload {workload} RNG bounded draw failed: {error}"
    ))
}

/// Applies `count` deterministic branch-local mutations to `state`.
///
/// Each write draws a target page from `spec.mutation_page_span`, a cell
/// within that page and a nonzero XOR mask from the state's forked RNG
/// stream. The write changes the cell value and advances the authoritative
/// integer counters (`header.actions` and `header.clock`) by one tick each.
/// Returns the integer action count.
///
/// # Errors
///
/// Returns [`SuiteError`] when the RNG rejects a bound (impossible after spec
/// validation) or the spec is invalid.
pub fn apply_mutations<S: BranchStore>(
    state: &mut S,
    spec: &WorkloadSpec,
    count: usize,
) -> Result<u64, SuiteError> {
    spec.validate()?;
    let mut actions = 0u64;
    for _ in 0..count {
        let page = state
            .header_mut()
            .rng
            .bounded_u64(spec.mutation_page_span as u64)
            .map_err(|error| rng_bound_error(spec.name, error))? as usize;
        let offset = state
            .header_mut()
            .rng
            .bounded_u64(PAGE_CELLS as u64)
            .map_err(|error| rng_bound_error(spec.name, error))? as usize;
        let random = state.header_mut().rng.next_u64();
        let index = page * PAGE_CELLS + offset;
        let current = state.cell(index);
        let value = current ^ ((random as u32) | 1);
        state.set_cell(index, value);
        let header = state.header_mut();
        header.actions = header.actions.wrapping_add(1);
        header.clock = header.clock.wrapping_add(1);
        actions += 1;
    }
    Ok(actions)
}

fn branch_tag(generation: u32, branch: usize) -> u64 {
    (u64::from(generation) << 32) | (branch as u64 + 1)
}

/// Executes one deterministic workload on backend `S`.
///
/// When `retain_checkpoint_bytes` is true, every [`Checkpoint::bytes`] holds
/// the exact canonical bytes for byte-for-byte cross-backend comparison. The
/// logical operations, action counts and checkpoint sequence are identical
/// regardless of that flag.
///
/// # Errors
///
/// Returns [`SuiteError`] when storage, canonical encoding or a semantic
/// isolation/divergence/rollback assertion fails.
pub fn execute<S: BranchStore>(
    spec: &WorkloadSpec,
    retain_checkpoint_bytes: bool,
) -> Result<WorkloadRun, SuiteError> {
    spec.validate()?;
    let total_start = Instant::now();
    let mut branch_ns = 0u128;
    let mut recorder = Recorder::new(retain_checkpoint_bytes);
    let mut action_units = 0u64;
    let mut branches_created = 0u64;
    let mut snapshots = 0u64;
    let mut rollbacks = 0u64;

    let world = World::from_seed(spec.seed, spec.cell_count())?;
    let mut lineage = S::from_world(&world)?;

    for generation in 0..spec.generations {
        let generation_label = format!("g{generation:02}");
        let (lineage_before, _) =
            recorder.capture(&lineage, format!("{generation_label}-lineage-before"))?;
        let mut branches = Vec::with_capacity(spec.branches_per_generation);

        for branch_index in 0..spec.branches_per_generation {
            let branch_label = format!("{generation_label}-b{branch_index}");
            let tag = branch_tag(generation, branch_index);

            let fork_start = Instant::now();
            let mut child = lineage.fork_branch(tag)?;
            branch_ns += fork_start.elapsed().as_nanos();
            branches_created += 1;

            let mutate_start = Instant::now();
            action_units += apply_mutations(&mut child, spec, spec.mutations_before_snapshot)?;
            branch_ns += mutate_start.elapsed().as_nanos();
            let (mutated_bytes, _) = recorder.capture(&child, format!("{branch_label}-mutated"))?;

            let snapshot_start = Instant::now();
            let snapshot = child.snapshot()?;
            branch_ns += snapshot_start.elapsed().as_nanos();
            snapshots += 1;

            let post_start = Instant::now();
            action_units += apply_mutations(&mut child, spec, spec.mutations_after_snapshot)?;
            branch_ns += post_start.elapsed().as_nanos();
            let (diverged_bytes, _) =
                recorder.capture(&child, format!("{branch_label}-diverged"))?;
            if diverged_bytes == mutated_bytes {
                return Err(SuiteError::Invariant(format!(
                    "workload {} {branch_label}: post-snapshot mutations did not change state",
                    spec.name
                )));
            }

            let rollback_start = Instant::now();
            child.rollback(&snapshot)?;
            branch_ns += rollback_start.elapsed().as_nanos();
            rollbacks += 1;
            let (restored_bytes, _) =
                recorder.capture(&child, format!("{branch_label}-rolled-back"))?;
            if restored_bytes != mutated_bytes {
                return Err(SuiteError::Invariant(format!(
                    "workload {} {branch_label}: rollback did not restore snapshot bytes",
                    spec.name
                )));
            }
            drop(snapshot);
            branches.push(child);
        }

        let (lineage_after, _) =
            recorder.capture(&lineage, format!("{generation_label}-lineage-after"))?;
        if lineage_after != lineage_before {
            return Err(SuiteError::Invariant(format!(
                "workload {} generation {generation}: branch mutations leaked into parent",
                spec.name
            )));
        }

        let mut branch_iterator = branches.into_iter();
        let next_lineage = branch_iterator
            .next()
            .ok_or_else(|| SuiteError::Invariant("missing branch for next lineage".to_owned()))?;
        drop(branch_iterator);
        lineage = next_lineage;
    }

    let (final_canonical, final_digest) = recorder.capture(&lineage, "final".to_owned())?;
    let total_ns = total_start.elapsed().as_nanos();
    let checkpoints_recorded = recorder.checkpoints.len() as u64;
    let outcome = WorkloadOutcome {
        workload: spec.name,
        seed: spec.seed,
        cell_count: spec.cell_count(),
        page_count: spec.cell_pages,
        action_units,
        branches_created,
        snapshots,
        rollbacks,
        checkpoints_recorded,
        checkpoints: recorder.checkpoints,
        final_canonical,
        final_digest,
    };
    Ok(WorkloadRun {
        outcome,
        timing: TimingReceipt {
            branch_ns,
            checkpoint_ns: recorder.checkpoint_ns,
            total_ns,
        },
    })
}
