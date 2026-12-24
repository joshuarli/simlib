//! Typed generational identifiers and a deterministic slot arena.
//!
//! [`Arena`] stores values in a slot table and issues typed [`GenerationalId`]
//! handles. Each slot records a generation counter that advances whenever the
//! slot is vacated, so a handle to a removed entity never becomes valid again
//! even after the same slot index is reused. Stale handles are rejected
//! explicitly: [`Arena::get`], [`Arena::get_mut`] and [`Arena::contains`]
//! report absence, and [`Arena::remove`] returns [`ArenaError::StaleId`]
//! without touching the current occupant.
//!
//! [`GenerationalId<T>`] carries a type parameter naming the stored value
//! type, so identifiers for different entity types cannot be mixed without an
//! explicit cast. An identifier belongs to the arena that issued it; simlib
//! models no global entity namespace and defines no global entity model.
//!
//! # Generation-wrap policy
//!
//! A slot starts at generation 0. Removing a live handle while its generation
//! is below the arena's generation limit increments the generation and makes
//! the slot reusable. Removing a handle at the limit retires the slot
//! permanently: it is never reused and no handle referring to that slot can
//! become valid again. The default limit is [`u32::MAX`], so a slot supports
//! 2^32 distinct generations before retirement. [`Arena::with_generation_limit`]
//! selects a smaller explicit limit; a limit of 0 makes every slot single-use.
//! Generation exhaustion therefore fails closed instead of wrapping to a
//! generation that could validate an old handle.
//!
//! # Deterministic iteration and reuse
//!
//! Slot reuse always picks the lowest vacant slot index, and canonical
//! iteration yields occupied slots in ascending slot index order. Allocation
//! and iteration order depend only on the operation history, never on hash
//! iteration order. Retired slots remain in the slot table as inert records
//! and are skipped by iteration.
//!
//! ```
//! use sim_core::ids::{Arena, ArenaError};
//!
//! let mut arena: Arena<&str> = Arena::new();
//! let first = arena.insert("first").unwrap();
//! assert_eq!(arena.get(first), Some(&"first"));
//! assert_eq!(arena.remove(first), Ok("first"));
//! assert_eq!(arena.remove(first), Err(ArenaError::StaleId));
//!
//! let second = arena.insert("second").unwrap();
//! assert_eq!((second.index(), second.generation()), (first.index(), 1));
//! assert_eq!(arena.get(first), None);
//! ```

use alloc::collections::BTreeSet;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;
use core::mem;

/// Typed generational identifier issued by an [`Arena`].
///
/// An identifier pairs a slot index with the generation recorded for that
/// slot when the value was inserted. It is valid only while the slot remains
/// occupied at exactly that generation. The `T` parameter names the stored
/// value type; identifiers for different value types are distinct types.
pub struct GenerationalId<T> {
    index: u32,
    generation: u32,
    marker: PhantomData<fn() -> T>,
}

impl<T> GenerationalId<T> {
    /// Reconstructs an identifier from raw parts, for example while decoding a
    /// consumer snapshot.
    ///
    /// The parts are not validated here. Arena access checks the slot index,
    /// occupancy and generation, and rejects anything stale.
    #[must_use]
    pub const fn from_raw(index: u32, generation: u32) -> Self {
        Self {
            index,
            generation,
            marker: PhantomData,
        }
    }

    /// Returns the slot index.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.index
    }

    /// Returns the slot generation recorded when the handle was issued.
    #[must_use]
    pub const fn generation(self) -> u32 {
        self.generation
    }
}

impl<T> Copy for GenerationalId<T> {}

impl<T> Clone for GenerationalId<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> PartialEq for GenerationalId<T> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.generation == other.generation
    }
}

impl<T> Eq for GenerationalId<T> {}

impl<T> Hash for GenerationalId<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
        self.generation.hash(state);
    }
}

impl<T> PartialOrd for GenerationalId<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for GenerationalId<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.index
            .cmp(&other.index)
            .then_with(|| self.generation.cmp(&other.generation))
    }
}

impl<T> fmt::Debug for GenerationalId<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GenerationalId")
            .field("index", &self.index)
            .field("generation", &self.generation)
            .finish()
    }
}

/// Errors produced by [`Arena`] operations that cannot return a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArenaError {
    /// The identifier does not refer to an occupied slot at its recorded
    /// generation: it was removed, its slot was reused at a newer generation,
    /// its slot was retired, or the identifier was never issued.
    StaleId,
    /// No further slot index is available in the arena's `u32` index space.
    CapacityExhausted,
}

impl fmt::Display for ArenaError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StaleId => formatter.write_str("stale generational identifier"),
            Self::CapacityExhausted => formatter.write_str("arena slot capacity exhausted"),
        }
    }
}

impl core::error::Error for ArenaError {}

enum Slot<T> {
    Occupied { generation: u32, value: T },
    Vacant { generation: u32 },
    Retired,
}

/// Deterministic slot arena issuing typed generational identifiers.
///
/// See the [module documentation](self) for the stale-handle and
/// generation-wrap contracts.
pub struct Arena<T> {
    slots: Vec<Slot<T>>,
    free: BTreeSet<u32>,
    live: usize,
    generation_limit: u32,
}

impl<T> Arena<T> {
    /// Creates an empty arena whose slots retire at generation [`u32::MAX`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_generation_limit(u32::MAX)
    }

    /// Creates an empty arena whose slots retire once removed at
    /// `generation_limit`.
    ///
    /// A limit of 0 makes every slot single-use: removing a value retires its
    /// slot instead of reusing it. A slot can be occupied at generations
    /// `0..=generation_limit`.
    #[must_use]
    pub fn with_generation_limit(generation_limit: u32) -> Self {
        Self {
            slots: Vec::new(),
            free: BTreeSet::new(),
            live: 0,
            generation_limit,
        }
    }

    /// Returns the generation at which removed slots retire.
    #[must_use]
    pub fn generation_limit(&self) -> u32 {
        self.generation_limit
    }

    /// Number of live values.
    #[must_use]
    pub fn len(&self) -> usize {
        self.live
    }

    /// Whether no value is live.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    /// Number of allocated slot records, including vacant and retired slots.
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Inserts `value` and returns its generational identifier.
    ///
    /// Reuses the lowest vacant slot index, or appends a new slot starting at
    /// generation 0.
    ///
    /// # Errors
    ///
    /// Returns [`ArenaError::CapacityExhausted`] when no slot index remains
    /// in the `u32` index space; the arena is left unchanged.
    pub fn insert(&mut self, value: T) -> Result<GenerationalId<T>, ArenaError> {
        if let Some(&index) = self.free.first() {
            let slot_index = usize::try_from(index).map_err(|_| ArenaError::CapacityExhausted)?;
            let generation = match &self.slots[slot_index] {
                Slot::Vacant { generation } => *generation,
                Slot::Occupied { .. } | Slot::Retired => {
                    unreachable!("free list only contains vacant slots")
                }
            };
            self.free.pop_first();
            self.slots[slot_index] = Slot::Occupied { generation, value };
            self.live += 1;
            return Ok(GenerationalId::from_raw(index, generation));
        }

        let index = u32::try_from(self.slots.len()).map_err(|_| ArenaError::CapacityExhausted)?;
        self.slots.push(Slot::Occupied {
            generation: 0,
            value,
        });
        self.live += 1;
        Ok(GenerationalId::from_raw(index, 0))
    }

    /// Borrows the value referred to by `id`, or `None` if `id` is stale.
    #[must_use]
    pub fn get(&self, id: GenerationalId<T>) -> Option<&T> {
        let slot = self.slots.get(usize::try_from(id.index()).ok()?)?;
        match slot {
            Slot::Occupied { generation, value } if *generation == id.generation() => Some(value),
            Slot::Occupied { .. } | Slot::Vacant { .. } | Slot::Retired => None,
        }
    }

    /// Mutably borrows the value referred to by `id`, or `None` if `id` is
    /// stale.
    #[must_use]
    pub fn get_mut(&mut self, id: GenerationalId<T>) -> Option<&mut T> {
        let slot = self.slots.get_mut(usize::try_from(id.index()).ok()?)?;
        match slot {
            Slot::Occupied { generation, value } if *generation == id.generation() => Some(value),
            Slot::Occupied { .. } | Slot::Vacant { .. } | Slot::Retired => None,
        }
    }

    /// Whether `id` refers to a live value at its recorded generation.
    #[must_use]
    pub fn contains(&self, id: GenerationalId<T>) -> bool {
        self.get(id).is_some()
    }

    /// Removes and returns the value referred to by `id`.
    ///
    /// On success the slot becomes vacant at generation `generation + 1`, or
    /// retires permanently when the removed generation equals the arena's
    /// generation limit.
    ///
    /// # Errors
    ///
    /// Returns [`ArenaError::StaleId`] if `id` is not currently live at its
    /// recorded generation. Stale removal leaves the arena, including any
    /// newer occupant of the same slot index, unchanged.
    pub fn remove(&mut self, id: GenerationalId<T>) -> Result<T, ArenaError> {
        let slot_index = usize::try_from(id.index()).map_err(|_| ArenaError::StaleId)?;
        let slot = self.slots.get_mut(slot_index).ok_or(ArenaError::StaleId)?;
        let matches = matches!(
            slot,
            Slot::Occupied { generation, .. } if *generation == id.generation()
        );
        if !matches {
            return Err(ArenaError::StaleId);
        }
        let Slot::Occupied {
            generation: current,
            value,
        } = mem::replace(slot, Slot::Retired)
        else {
            unreachable!("slot matched as occupied above");
        };
        if current < self.generation_limit {
            *slot = Slot::Vacant {
                generation: current + 1,
            };
            self.free.insert(id.index());
        }
        self.live -= 1;
        Ok(value)
    }

    /// Iterates over live values in canonical ascending slot index order.
    ///
    /// Vacant and retired slots are skipped. The order depends only on slot
    /// indices, never on hash iteration order.
    pub fn iter_canonical(&self) -> impl Iterator<Item = (GenerationalId<T>, &T)> {
        self.slots.iter().enumerate().filter_map(|(index, slot)| {
            let Slot::Occupied { generation, value } = slot else {
                return None;
            };
            let index = u32::try_from(index).ok()?;
            Some((GenerationalId::from_raw(index, *generation), value))
        })
    }

    /// Mutably iterates over live values in canonical ascending slot index
    /// order.
    ///
    /// Vacant and retired slots are skipped. The order depends only on slot
    /// indices, never on hash iteration order.
    pub fn iter_canonical_mut(&mut self) -> impl Iterator<Item = (GenerationalId<T>, &mut T)> {
        self.slots
            .iter_mut()
            .enumerate()
            .filter_map(|(index, slot)| {
                let Slot::Occupied { generation, value } = slot else {
                    return None;
                };
                let index = u32::try_from(index).ok()?;
                Some((GenerationalId::from_raw(index, *generation), value))
            })
    }
}

impl<T> Default for Arena<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: fmt::Debug> fmt::Debug for Arena<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Arena")
            .field("len", &self.live)
            .field("slot_count", &self.slots.len())
            .field("generation_limit", &self.generation_limit)
            .finish_non_exhaustive()
    }
}
