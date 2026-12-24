//! Stable min-priority event queue.
//!
//! The ordering key is a consumer type (`K: Ord`); a monotonic insertion
//! sequence breaks ties so equal keys pop in insertion order. Payloads never
//! participate in ordering, and the queue owns no clock, phase, time unit or
//! handler state. Consumers supply their own key types and clock and own any
//! canonical byte encoding.
//!
//! # Ordering
//!
//! Events order by `(key, sequence)` ascending: the smallest key first and,
//! among equal keys, the earliest insertion ticket first. Scheduling an event
//! at a key equal to an already pending event (a same-time reschedule) orders
//! it after every earlier ticket at that key.
//!
//! ```
//! use sim_core::queue::EventQueue;
//!
//! let mut queue: EventQueue<u64, &str> = EventQueue::new();
//! queue.schedule(5, "later").unwrap();
//! queue.schedule(1, "first").unwrap();
//! queue.schedule(1, "same time, later ticket").unwrap();
//!
//! let (key, sequence, payload) = queue.pop().unwrap();
//! assert_eq!((key, sequence.value(), payload), (1, 1, "first"));
//! let (key, sequence, payload) = queue.pop().unwrap();
//! assert_eq!(
//!     (key, sequence.value(), payload),
//!     (1, 2, "same time, later ticket")
//! );
//! ```
//!
//! # Keys and validation
//!
//! `K: Ord` is the consumer's total ordering key; keys are valid by definition
//! of the consumer's `Ord` implementation, and the queue never inspects or
//! mutates key values beyond comparing them. Snapshot restore rejects entries
//! that violate queue invariants (non-canonical order, ticket out of range or
//! duplicated) and nothing else.
//!
//! # Tickets and overflow
//!
//! [`EventQueue::schedule`] assigns tickets `0, 1, 2, ...` by incrementing a
//! `next_sequence` counter. Valid tickets are `0..=u64::MAX - 1`; `u64::MAX`
//! is reserved as the exhausted sentinel. The last successful schedule issues
//! `Sequence(u64::MAX - 1)` and the next returns
//! [`QueueError::SequenceOverflow`] without mutating the queue or consuming a
//! ticket. Snapshot/restore preserves `next_sequence`, including the exhausted
//! state.
//!
//! # Due extraction and scheduling in the past
//!
//! The queue has no clock. Consumers pass a due predicate to
//! [`EventQueue::peek_due`] and [`EventQueue::pop_due`] that captures their own
//! clock or cursor. The predicate is evaluated against the earliest pending
//! key only, so a due predicate must be monotone with respect to key order: if
//! it accepts a key, it accepts every smaller key as well.
//!
//! Scheduling in the past is an explicit policy. [`EventQueue::schedule`]
//! accepts any key. [`EventQueue::schedule_checked`] takes the consumer's
//! current key and a [`PastPolicy`] that either rejects keys ordering strictly
//! before it or allows them, in which case they are immediately due.
//!
//! # Snapshots
//!
//! [`EventQueue::snapshot`] produces entries in canonical ascending
//! `(key, sequence)` order plus the next ticket. [`EventQueue::restore`]
//! validates that canonical order, that every ticket is unique and less than
//! `next_sequence`, and then reproduces identical pop and schedule behavior,
//! including the next ticket a restored queue issues.

use alloc::collections::BinaryHeap;
use alloc::vec::Vec;
use core::cmp::{Ordering, Reverse};

/// Monotonic insertion ticket assigned to a scheduled event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Sequence(u64);

impl Sequence {
    /// Returns the numeric ticket value.
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0
    }

    /// Reconstructs a ticket from its numeric value, for snapshot decoding.
    ///
    /// [`EventQueue::restore`] validates the tickets it accepts.
    #[must_use]
    pub const fn from_value(value: u64) -> Self {
        Self(value)
    }
}

/// Errors produced when scheduling an event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueError {
    /// The insertion sequence would overflow; no further event can be scheduled.
    SequenceOverflow,
    /// The event key ordered strictly before the consumer-supplied current
    /// time under [`PastPolicy::Reject`].
    ScheduledInPast,
}

/// Policy for scheduling an event whose key orders before the consumer's
/// current time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PastPolicy {
    /// Accept the event even when `key < now`; it is immediately due.
    Allow,
    /// Reject the event with [`QueueError::ScheduledInPast`].
    Reject,
}

/// Errors produced by [`EventQueue::restore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestoreError {
    /// Entries are not in strictly ascending canonical `(key, sequence)` order.
    OutOfOrder,
    /// An entry's sequence ticket is not less than the snapshot's
    /// `next_sequence`.
    SequenceOutOfRange,
    /// Two entries share the same sequence ticket.
    DuplicateSequence,
}

/// Canonical snapshot of a queue's pending events and next ticket.
///
/// Entries are stored in canonical ascending `(key, sequence)` order.
/// `next_sequence` is the ticket the next successful schedule on a restored
/// queue would receive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueueSnapshot<K, V> {
    entries: Vec<(K, Sequence, V)>,
    next_sequence: u64,
}

impl<K, V> QueueSnapshot<K, V> {
    /// Builds a snapshot from entries and the next insertion sequence.
    ///
    /// The entries are not validated here; [`EventQueue::restore`] performs
    /// all validation and fails closed.
    #[must_use]
    pub const fn new(entries: Vec<(K, Sequence, V)>, next_sequence: u64) -> Self {
        Self {
            entries,
            next_sequence,
        }
    }

    /// Returns the entries in canonical ascending `(key, sequence)` order.
    #[must_use]
    pub fn entries(&self) -> &[(K, Sequence, V)] {
        &self.entries
    }

    /// Consumes the snapshot and returns its entries.
    #[must_use]
    pub fn into_entries(self) -> Vec<(K, Sequence, V)> {
        self.entries
    }

    /// Returns the ticket the next successful schedule receives.
    #[must_use]
    pub const fn next_sequence(&self) -> u64 {
        self.next_sequence
    }
}

/// Heap entry ordered by key then insertion sequence; payload is ignored.
#[derive(Debug)]
struct Entry<K, V> {
    key: K,
    sequence: Sequence,
    payload: V,
}

impl<K: Ord, V> PartialEq for Entry<K, V> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl<K: Ord, V> Eq for Entry<K, V> {}

impl<K: Ord, V> PartialOrd for Entry<K, V> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<K: Ord, V> Ord for Entry<K, V> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.key
            .cmp(&other.key)
            .then(self.sequence.cmp(&other.sequence))
    }
}

fn cmp_key_sequence<K: Ord, V>(left: &(K, Sequence, V), right: &(K, Sequence, V)) -> Ordering {
    left.0.cmp(&right.0).then(left.1.cmp(&right.1))
}

/// Stable min-priority event queue.
#[derive(Debug)]
pub struct EventQueue<K, V> {
    heap: BinaryHeap<Reverse<Entry<K, V>>>,
    next_sequence: u64,
}

impl<K: Ord, V> Default for EventQueue<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Ord, V> EventQueue<K, V> {
    /// Creates an empty queue whose first ticket is `0`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            heap: BinaryHeap::new(),
            next_sequence: 0,
        }
    }

    /// Returns the ticket the next successful schedule receives.
    ///
    /// The value is `u64::MAX` once the ticket space is exhausted.
    #[must_use]
    pub const fn next_sequence(&self) -> u64 {
        self.next_sequence
    }

    /// Schedules `payload` at `key`, returning its stable insertion ticket.
    ///
    /// This method accepts any key, including keys before the consumer's
    /// current time. Use [`EventQueue::schedule_checked`] to enforce an explicit
    /// scheduling-in-past policy.
    ///
    /// # Errors
    ///
    /// Returns [`QueueError::SequenceOverflow`] once the insertion sequence is
    /// exhausted; the queue is unchanged and no ticket is consumed.
    pub fn schedule(&mut self, key: K, payload: V) -> Result<Sequence, QueueError> {
        if self.next_sequence == u64::MAX {
            return Err(QueueError::SequenceOverflow);
        }
        let sequence = Sequence(self.next_sequence);
        self.next_sequence += 1;
        self.heap.push(Reverse(Entry {
            key,
            sequence,
            payload,
        }));
        Ok(sequence)
    }

    /// Schedules `payload` at `key` under an explicit past policy relative to
    /// the consumer-supplied current key `now`.
    ///
    /// With [`PastPolicy::Reject`], a `key` ordering strictly before `now`
    /// returns [`QueueError::ScheduledInPast`] and leaves the queue and next
    /// ticket unchanged. A `key` equal to or after `now` is accepted.
    /// [`PastPolicy::Allow`] accepts any key; a past key is immediately due.
    ///
    /// The policy check runs before ticket allocation, so a rejected past key
    /// reports [`QueueError::ScheduledInPast`] even when the sequence space is
    /// exhausted.
    ///
    /// # Errors
    ///
    /// Returns [`QueueError::ScheduledInPast`] or
    /// [`QueueError::SequenceOverflow`] without mutating the queue.
    pub fn schedule_checked(
        &mut self,
        key: K,
        payload: V,
        now: &K,
        policy: PastPolicy,
    ) -> Result<Sequence, QueueError> {
        if policy == PastPolicy::Reject && key.cmp(now) == Ordering::Less {
            return Err(QueueError::ScheduledInPast);
        }
        self.schedule(key, payload)
    }

    /// Returns the smallest-key pending event without removing it.
    #[must_use]
    pub fn peek(&self) -> Option<(&K, Sequence, &V)> {
        self.heap.peek().map(|entry| {
            let entry = &entry.0;
            (&entry.key, entry.sequence, &entry.payload)
        })
    }

    /// Returns the earliest event if the consumer's due predicate accepts its
    /// key, without removing it.
    ///
    /// The predicate is evaluated only against the earliest pending key and
    /// must be monotone with respect to key order: if it accepts a key, it
    /// accepts every smaller key as well.
    #[must_use]
    pub fn peek_due<F>(&self, is_due: F) -> Option<(&K, Sequence, &V)>
    where
        F: FnOnce(&K) -> bool,
    {
        let earliest = self.peek()?;
        is_due(earliest.0).then_some(earliest)
    }

    /// Removes and returns the earliest event if the consumer's due predicate
    /// accepts its key.
    ///
    /// The predicate is evaluated only against the earliest pending key and
    /// must be monotone with respect to key order: if it accepts a key, it
    /// accepts every smaller key as well. Call in a loop with a clock or cursor
    /// to drain all due events.
    pub fn pop_due<F>(&mut self, is_due: F) -> Option<(K, Sequence, V)>
    where
        F: FnOnce(&K) -> bool,
    {
        if self.heap.peek().is_some_and(|entry| is_due(&entry.0.key)) {
            self.pop()
        } else {
            None
        }
    }

    /// Removes and returns the smallest-key event, earliest insertion first on
    /// ties.
    pub fn pop(&mut self) -> Option<(K, Sequence, V)> {
        self.heap.pop().map(|entry| {
            let entry = entry.0;
            (entry.key, entry.sequence, entry.payload)
        })
    }

    /// Number of pending events.
    #[must_use]
    pub fn len(&self) -> usize {
        self.heap.len()
    }

    /// Whether no events are pending.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    /// Iterates over pending events in canonical ascending `(key, sequence)`
    /// order.
    ///
    /// This sorts a temporary vector of references and is intended for
    /// canonical encoding or inspection, not hot-path iteration.
    pub fn iter_canonical(&self) -> impl Iterator<Item = (&K, Sequence, &V)> {
        let mut entries: Vec<&Entry<K, V>> = self.heap.iter().map(|entry| &entry.0).collect();
        entries.sort_unstable_by(|left, right| {
            left.key
                .cmp(&right.key)
                .then(left.sequence.cmp(&right.sequence))
        });
        entries
            .into_iter()
            .map(|entry| (&entry.key, entry.sequence, &entry.payload))
    }

    /// Returns a canonical snapshot of pending events and the next ticket.
    ///
    /// Entries are sorted by `(key, sequence)` ascending. The snapshot's
    /// `next_sequence` preserves the ticket the queue would issue next, so a
    /// restored queue schedules and pops identically to an uninterrupted run.
    #[must_use]
    pub fn snapshot(&self) -> QueueSnapshot<K, V>
    where
        K: Clone,
        V: Clone,
    {
        let mut entries: Vec<(K, Sequence, V)> = self
            .heap
            .iter()
            .map(|entry| {
                let entry = &entry.0;
                (entry.key.clone(), entry.sequence, entry.payload.clone())
            })
            .collect();
        entries.sort_unstable_by(cmp_key_sequence);
        QueueSnapshot::new(entries, self.next_sequence)
    }

    /// Consumes the queue and returns a canonical snapshot without cloning
    /// keys or payloads.
    #[must_use]
    pub fn into_snapshot(self) -> QueueSnapshot<K, V> {
        let Self {
            heap,
            next_sequence,
        } = self;
        let mut entries: Vec<(K, Sequence, V)> = heap
            .into_iter()
            .map(|entry| {
                let entry = entry.0;
                (entry.key, entry.sequence, entry.payload)
            })
            .collect();
        entries.sort_unstable_by(cmp_key_sequence);
        QueueSnapshot::new(entries, next_sequence)
    }

    /// Restores a queue from a canonical snapshot.
    ///
    /// Validation fails closed in this order: entries must be in strictly
    /// ascending `(key, sequence)` order, every ticket must be less than
    /// `next_sequence`, and tickets must be unique. `next_sequence` may be
    /// `u64::MAX`, which restores an exhausted queue that can still pop
    /// pending events but rejects further scheduling.
    ///
    /// # Errors
    ///
    /// Returns [`RestoreError`] when the snapshot violates queue invariants.
    pub fn restore(snapshot: QueueSnapshot<K, V>) -> Result<Self, RestoreError> {
        let QueueSnapshot {
            entries,
            next_sequence,
        } = snapshot;
        for pair in entries.windows(2) {
            if cmp_key_sequence(&pair[0], &pair[1]) != Ordering::Less {
                return Err(RestoreError::OutOfOrder);
            }
        }
        let mut sequences = Vec::with_capacity(entries.len());
        for entry in &entries {
            if entry.1.value() >= next_sequence {
                return Err(RestoreError::SequenceOutOfRange);
            }
            sequences.push(entry.1.value());
        }
        sequences.sort_unstable();
        if sequences.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(RestoreError::DuplicateSequence);
        }
        let heap: BinaryHeap<Reverse<Entry<K, V>>> = entries
            .into_iter()
            .map(|(key, sequence, payload)| {
                Reverse(Entry {
                    key,
                    sequence,
                    payload,
                })
            })
            .collect();
        Ok(Self {
            heap,
            next_sequence,
        })
    }
}
