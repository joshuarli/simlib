//! Branching storage backends with identical logical semantics.
//!
//! Every backend implements [`BranchStore`]. Fork, snapshot and rollback
//! produce the same canonical bytes as the logical [`World`] state; only the
//! storage representation and copy behaviour differ:
//!
//! - [`DeepCloneState`]: one flat `Vec<u32>` deep-cloned per branch/snapshot.
//! - [`CheckpointState`]: canonical bytes sealed/encoded/decoded/restored
//!   through a `sim-replay` envelope.
//! - [`PageCowState`]: fixed 4 KiB pages in `std::sync::Arc`; cloning shares
//!   pages and a write clones only the touched page (`Arc::make_mut`). No
//!   custom allocator and no unsafe code.

use std::error::Error;
use std::fmt;
use std::sync::Arc;

use sim_replay::Envelope;

use crate::model::{
    HEADER_BYTES, Header, ModelError, World, WorldConsumer, forked_header, replay_config,
    write_cells, write_header,
};

/// Number of `u32` cells in one copy-on-write page (4 KiB).
pub const PAGE_CELLS: usize = 1024;

/// Byte size of one copy-on-write page.
pub const PAGE_BYTES: usize = PAGE_CELLS * 4;

/// Fail-closed errors from branching storage operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StorageError {
    /// Canonical model encoding or decoding failed.
    Model(ModelError),
    /// A storage, replay envelope or assertion backend failed.
    Backend(String),
}

impl fmt::Display for StorageError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model(error) => write!(formatter, "model error: {error}"),
            Self::Backend(message) => write!(formatter, "storage error: {message}"),
        }
    }
}

impl Error for StorageError {}

impl From<ModelError> for StorageError {
    fn from(error: ModelError) -> Self {
        Self::Model(error)
    }
}

fn backend_error(error: impl fmt::Display) -> StorageError {
    StorageError::Backend(error.to_string())
}

/// Shared branching operations implemented by every storage backend.
///
/// Preconditions: cell indices passed to [`Self::cell`] and [`Self::set_cell`]
/// are below [`Self::cell_count`]; callers use indices derived from the
/// validated workload.
pub trait BranchStore: Sized {
    /// Snapshot representation used by [`Self::snapshot`] and
    /// [`Self::rollback`].
    type Snapshot;

    /// Builds a backend state from the logical world.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError`] when the state cannot be stored or validated.
    fn from_world(world: &World) -> Result<Self, StorageError>;

    /// Returns the logical header and RNG.
    fn header(&self) -> &Header;

    /// Returns the mutable logical header and RNG.
    fn header_mut(&mut self) -> &mut Header;

    /// Returns the number of logical cells.
    fn cell_count(&self) -> usize;

    /// Reads one logical cell.
    fn cell(&self, index: usize) -> u32;

    /// Writes one logical cell, applying copy-on-write where applicable.
    fn set_cell(&mut self, index: usize, value: u32);

    /// Creates an isolated child branch keyed by `tag`.
    ///
    /// The child inherits cells and counters, increments the generation and
    /// derives its RNG stream from the parent's current raw state and `tag`
    /// with zero draws. The parent is not mutated.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError`] when the backend clone, serialization or
    /// validation fails.
    fn fork_branch(&self, tag: u64) -> Result<Self, StorageError>;

    /// Captures an exact rollback snapshot of the current state.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError`] when the snapshot cannot be stored.
    fn snapshot(&self) -> Result<Self::Snapshot, StorageError>;

    /// Restores this branch to `snapshot` without touching other branches.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError`] when the snapshot cannot be decoded or
    /// validated; the branch is left unchanged on failure.
    fn rollback(&mut self, snapshot: &Self::Snapshot) -> Result<(), StorageError>;

    /// Encodes the logical state into the consumer's canonical bytes.
    fn canonical_bytes(&self) -> Vec<u8>;
}

/// Baseline: deep clone of one flat state array.
#[derive(Clone)]
pub struct DeepCloneState {
    world: World,
}

impl fmt::Debug for DeepCloneState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeepCloneState")
            .field("header", &self.world.header)
            .field("cell_count", &self.world.cells.len())
            .finish()
    }
}

impl DeepCloneState {
    /// Returns the underlying logical world.
    #[must_use]
    pub fn world(&self) -> &World {
        &self.world
    }
}

impl BranchStore for DeepCloneState {
    type Snapshot = Self;

    fn from_world(world: &World) -> Result<Self, StorageError> {
        if world.cells.is_empty() {
            return Err(StorageError::Model(ModelError::ZeroCellCount));
        }
        Ok(Self {
            world: world.clone(),
        })
    }

    fn header(&self) -> &Header {
        &self.world.header
    }

    fn header_mut(&mut self) -> &mut Header {
        &mut self.world.header
    }

    fn cell_count(&self) -> usize {
        self.world.cells.len()
    }

    fn cell(&self, index: usize) -> u32 {
        self.world.cells[index]
    }

    fn set_cell(&mut self, index: usize, value: u32) {
        self.world.cells[index] = value;
    }

    fn fork_branch(&self, tag: u64) -> Result<Self, StorageError> {
        let mut child = self.clone();
        child.world.header = forked_header(&self.world.header, tag);
        Ok(child)
    }

    fn snapshot(&self) -> Result<Self::Snapshot, StorageError> {
        Ok(self.clone())
    }

    fn rollback(&mut self, snapshot: &Self::Snapshot) -> Result<(), StorageError> {
        self.world.header = snapshot.world.header.clone();
        self.world.cells.clone_from(&snapshot.world.cells);
        Ok(())
    }

    fn canonical_bytes(&self) -> Vec<u8> {
        self.world.canonical_bytes()
    }
}

/// Baseline: serialized checkpoint and reload through a `sim-replay` envelope.
#[derive(Debug, Clone)]
pub struct CheckpointState {
    world: World,
    config: sim_replay::ReplayConfig,
}

impl CheckpointState {
    /// Returns the underlying logical world.
    #[must_use]
    pub fn world(&self) -> &World {
        &self.world
    }
}

impl BranchStore for CheckpointState {
    type Snapshot = Vec<u8>;

    fn from_world(world: &World) -> Result<Self, StorageError> {
        if world.cells.is_empty() {
            return Err(StorageError::Model(ModelError::ZeroCellCount));
        }
        Ok(Self {
            world: world.clone(),
            config: replay_config(),
        })
    }

    fn header(&self) -> &Header {
        &self.world.header
    }

    fn header_mut(&mut self) -> &mut Header {
        &mut self.world.header
    }

    fn cell_count(&self) -> usize {
        self.world.cells.len()
    }

    fn cell(&self, index: usize) -> u32 {
        self.world.cells[index]
    }

    fn set_cell(&mut self, index: usize, value: u32) {
        self.world.cells[index] = value;
    }

    fn fork_branch(&self, tag: u64) -> Result<Self, StorageError> {
        let envelope = self
            .config
            .capture(&WorldConsumer, &self.world)
            .map_err(backend_error)?;
        let bytes = envelope.encode();
        let decoded = Envelope::decode(&bytes).map_err(backend_error)?;
        let mut restored = self
            .config
            .restore(&WorldConsumer, &decoded)
            .map_err(backend_error)?;
        restored.header = forked_header(&self.world.header, tag);
        Ok(Self {
            world: restored,
            config: self.config.clone(),
        })
    }

    fn snapshot(&self) -> Result<Self::Snapshot, StorageError> {
        let envelope = self
            .config
            .capture(&WorldConsumer, &self.world)
            .map_err(backend_error)?;
        Ok(envelope.encode())
    }

    fn rollback(&mut self, snapshot: &Self::Snapshot) -> Result<(), StorageError> {
        let restored = self
            .config
            .restore_bytes(&WorldConsumer, snapshot)
            .map_err(backend_error)?;
        self.world = restored;
        Ok(())
    }

    fn canonical_bytes(&self) -> Vec<u8> {
        self.world.canonical_bytes()
    }
}

/// Candidate: page-granular copy-on-write over plain `Vec` pages.
#[derive(Clone)]
pub struct PageCowState {
    header: Header,
    pages: Vec<Arc<[u32; PAGE_CELLS]>>,
}

impl fmt::Debug for PageCowState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PageCowState")
            .field("header", &self.header)
            .field("page_count", &self.pages.len())
            .field("shared_page_count", &self.shared_page_count())
            .finish()
    }
}

impl PageCowState {
    /// Returns the number of fixed-size pages backing this state.
    #[must_use]
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// Returns how many of this state's pages are also referenced elsewhere.
    #[must_use]
    pub fn shared_page_count(&self) -> usize {
        self.pages
            .iter()
            .filter(|page| Arc::strong_count(page) > 1)
            .count()
    }
}

impl BranchStore for PageCowState {
    type Snapshot = Self;

    fn from_world(world: &World) -> Result<Self, StorageError> {
        if world.cells.is_empty() {
            return Err(StorageError::Model(ModelError::ZeroCellCount));
        }
        if !world.cells.len().is_multiple_of(PAGE_CELLS) {
            return Err(StorageError::Backend(format!(
                "cell count {} is not a multiple of page size {PAGE_CELLS}",
                world.cells.len()
            )));
        }
        let pages = world
            .cells
            .as_chunks::<PAGE_CELLS>()
            .0
            .iter()
            .map(|chunk| {
                let mut page = [0u32; PAGE_CELLS];
                page.copy_from_slice(chunk);
                Arc::new(page)
            })
            .collect();
        Ok(Self {
            header: world.header.clone(),
            pages,
        })
    }

    fn header(&self) -> &Header {
        &self.header
    }

    fn header_mut(&mut self) -> &mut Header {
        &mut self.header
    }

    fn cell_count(&self) -> usize {
        self.pages.len() * PAGE_CELLS
    }

    fn cell(&self, index: usize) -> u32 {
        self.pages[index / PAGE_CELLS][index % PAGE_CELLS]
    }

    fn set_cell(&mut self, index: usize, value: u32) {
        let page = Arc::make_mut(&mut self.pages[index / PAGE_CELLS]);
        page[index % PAGE_CELLS] = value;
    }

    fn fork_branch(&self, tag: u64) -> Result<Self, StorageError> {
        Ok(Self {
            header: forked_header(&self.header, tag),
            pages: self.pages.clone(),
        })
    }

    fn snapshot(&self) -> Result<Self::Snapshot, StorageError> {
        Ok(self.clone())
    }

    fn rollback(&mut self, snapshot: &Self::Snapshot) -> Result<(), StorageError> {
        self.pages.clone_from(&snapshot.pages);
        self.header = snapshot.header.clone();
        Ok(())
    }

    fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_BYTES + self.pages.len() * PAGE_BYTES);
        write_header(&mut out, &self.header, self.cell_count());
        for page in &self.pages {
            write_cells(&mut out, page.iter().copied());
        }
        out
    }
}
