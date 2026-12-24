//! Guild roster and Q16 tax share: legacy slot table versus adopted arena and
//! fixed-point.

use sim_core::fixed::{FixedI64, NumericError, Rounding};
use sim_core::ids::{Arena, ArenaError, GenerationalId};

/// A guild member stored in either roster representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Member {
    /// Caller-owned member label; synthetic and domain-local.
    pub label: u32,
    /// Taxable income in whole currency units.
    pub income: i64,
}

/// Legacy roster addressed by bare slot indices.
///
/// The old exact representation is a `Vec<Option<Member>>` where a removed
/// slot becomes vacant and the lowest vacant index is reused. The returned
/// `usize` is a bare index: after reuse, an old index silently resolves to the
/// new occupant.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct LegacyRoster {
    slots: Vec<Option<Member>>,
}

impl LegacyRoster {
    /// Inserts `member` into the lowest vacant slot, or appends a new slot.
    #[must_use]
    pub fn insert(&mut self, member: Member) -> usize {
        if let Some(index) = self.slots.iter().position(Option::is_none) {
            self.slots[index] = Some(member);
            return index;
        }
        self.slots.push(Some(member));
        self.slots.len() - 1
    }

    /// Removes and returns the member at `index`, if any.
    pub fn remove(&mut self, index: usize) -> Option<Member> {
        self.slots.get_mut(index).and_then(Option::take)
    }

    /// Borrows the member at `index`, if any.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&Member> {
        self.slots.get(index).and_then(Option::as_ref)
    }

    /// Iterates over live members in ascending slot index order.
    pub fn live(&self) -> impl Iterator<Item = (usize, &Member)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(index, slot)| slot.as_ref().map(|member| (index, member)))
    }
}

/// Adopted roster backed by [`sim_core::ids::Arena`].
///
/// It wraps typed generational identifiers around the same slot-reuse policy.
/// Removed handles are rejected even after their slot index is reused, and
/// iteration follows canonical ascending slot index order.
#[derive(Debug)]
pub struct GuildRoster {
    arena: Arena<Member>,
}

impl Default for GuildRoster {
    fn default() -> Self {
        Self::new()
    }
}

impl GuildRoster {
    /// Creates an empty roster with the default generation limit.
    #[must_use]
    pub fn new() -> Self {
        Self {
            arena: Arena::new(),
        }
    }

    /// Creates an empty roster whose slots retire once removed at
    /// `generation_limit`.
    #[must_use]
    pub fn with_generation_limit(generation_limit: u32) -> Self {
        Self {
            arena: Arena::with_generation_limit(generation_limit),
        }
    }

    /// Inserts `member` and returns its typed generational identifier.
    ///
    /// # Errors
    ///
    /// Returns [`ArenaError::CapacityExhausted`] when no slot index remains.
    pub fn insert(&mut self, member: Member) -> Result<GenerationalId<Member>, ArenaError> {
        self.arena.insert(member)
    }

    /// Removes and returns the member at `id`.
    ///
    /// # Errors
    ///
    /// Returns [`ArenaError::StaleId`] if `id` is not live at its recorded
    /// generation, without disturbing any newer occupant of the slot.
    pub fn remove(&mut self, id: GenerationalId<Member>) -> Result<Member, ArenaError> {
        self.arena.remove(id)
    }

    /// Borrows the member at `id`, or `None` if `id` is stale.
    #[must_use]
    pub fn get(&self, id: GenerationalId<Member>) -> Option<&Member> {
        self.arena.get(id)
    }

    /// Iterates over live members and handles in canonical slot index order.
    pub fn live(&self) -> impl Iterator<Item = (GenerationalId<Member>, &Member)> {
        self.arena.iter_canonical()
    }
}

/// Legacy Q16 scale: one whole unit is `65_536` raw units.
pub const Q16_ONE: i64 = 1 << 16;

/// Legacy Q16 tax share: `income * rate_q16 / 65_536`.
///
/// This is the old exact representation, truncating toward zero with plain
/// integer division. It is defined for inputs whose product fits in `i64`.
#[must_use]
pub fn legacy_tax_q16(income: i64, rate_q16: i64) -> i64 {
    income * rate_q16 / Q16_ONE
}

/// Adopted Q16 tax share computed with [`FixedI64`] having 16 fractional bits.
///
/// `income` is converted to a Q16 value, multiplied by the Q16 `rate_q16` with
/// a single truncating rounding step and converted back to whole units. The
/// result equals [`legacy_tax_q16`] for every income whose Q16 representation
/// fits in `i64` (`|income| <= 2^47 - 1`) and every rate whose product with
/// that income fits.
///
/// # Errors
///
/// Returns [`NumericError::Overflow`] when `income` cannot be scaled by
/// `65_536` in an `i64` or when the rounded Q16 product does not fit.
pub fn adopted_tax_q16(income: i64, rate_q16: i64) -> Result<i64, NumericError> {
    let whole_income = FixedI64::<16>::checked_from_int(income)?;
    let rate = FixedI64::<16>::from_raw(rate_q16);
    let product = whole_income.checked_mul(rate, Rounding::Truncate)?;
    product.checked_to_int(Rounding::Truncate)
}
