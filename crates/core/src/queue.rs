//! Stable min-priority event queue.
//!
//! The ordering key is a consumer type; a monotonic insertion sequence breaks
//! ties so equal keys pop in insertion order. Payloads never participate in
//! ordering. SIM-00 establishes the minimal scheduling slice; SIM-02 owns the
//! full scheduler contract (snapshot/restore, due extraction, clock policies
//! and property tests).

use alloc::collections::BinaryHeap;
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
}

/// Errors produced when scheduling an event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueError {
    /// The insertion sequence would overflow; no further event can be scheduled.
    SequenceOverflow,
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
    /// Creates an empty queue.
    #[must_use]
    pub fn new() -> Self {
        Self {
            heap: BinaryHeap::new(),
            next_sequence: 0,
        }
    }

    /// Schedules `payload` at `key`, returning its stable insertion ticket.
    ///
    /// # Errors
    ///
    /// Returns [`QueueError::SequenceOverflow`] once the insertion sequence is
    /// exhausted.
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

    /// Returns the smallest-key pending event without removing it.
    #[must_use]
    pub fn peek(&self) -> Option<(&K, Sequence, &V)> {
        self.heap.peek().map(|entry| {
            let entry = &entry.0;
            (&entry.key, entry.sequence, &entry.payload)
        })
    }

    /// Removes and returns the smallest-key event, earliest insertion first on ties.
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
}
