//! Contract and oracle property tests for `sim_core::queue`.
//!
//! The oracle is a deliberately simple sorted `Vec` ordered by
//! `(key, sequence)`. Randomized schedules compare [`EventQueue`] against it
//! for two consumer-owned ordering schemes: `(seconds, sequence)` and
//! `(day, phase, priority, sequence)`, including equal keys, same-time
//! reschedules, past policies, due extraction, snapshot/restore mid-stream and
//! sequence exhaustion.

use core::cmp::Ordering;
use core::fmt::Debug;

use sim_core::queue::{EventQueue, PastPolicy, QueueError, QueueSnapshot, RestoreError, Sequence};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SecondsKey {
    at: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct DayKey {
    day: u32,
    phase: u8,
    priority: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Event {
    kind: u8,
    tag: u64,
    draws: u32,
}

fn event(kind: u8, tag: u64) -> Event {
    Event {
        kind,
        tag,
        draws: kind as u32,
    }
}

/// Deterministic test-only SplitMix64 generator for schedule generation.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: u64) -> u64 {
        assert!(bound > 0);
        self.next_u64() % bound
    }
}

fn random_event(rng: &mut SplitMix64) -> Event {
    Event {
        kind: rng.below(4) as u8,
        tag: rng.next_u64(),
        draws: rng.below(8) as u32,
    }
}

/// Sorted-vector oracle ordered by `(key, sequence)`.
#[derive(Debug)]
struct Oracle<K, V> {
    entries: Vec<(K, u64, V)>,
    next_sequence: u64,
}

impl<K: Ord + Clone, V: Clone> Oracle<K, V> {
    fn with_next_sequence(next_sequence: u64) -> Self {
        Self {
            entries: Vec::new(),
            next_sequence,
        }
    }

    fn schedule(&mut self, key: K, payload: V) -> Result<u64, QueueError> {
        if self.next_sequence == u64::MAX {
            return Err(QueueError::SequenceOverflow);
        }
        let sequence = self.next_sequence;
        self.next_sequence += 1;
        // The new ticket is larger than every existing ticket, so it belongs
        // after all entries with an equal key.
        let index = self
            .entries
            .partition_point(|(existing, _, _)| existing.cmp(&key) != Ordering::Greater);
        self.entries.insert(index, (key, sequence, payload));
        Ok(sequence)
    }

    fn schedule_checked(
        &mut self,
        key: K,
        payload: V,
        now: &K,
        policy: PastPolicy,
    ) -> Result<u64, QueueError> {
        if policy == PastPolicy::Reject && key.cmp(now) == Ordering::Less {
            return Err(QueueError::ScheduledInPast);
        }
        self.schedule(key, payload)
    }

    fn peek(&self) -> Option<(&K, u64, &V)> {
        self.entries
            .first()
            .map(|(key, seq, value)| (key, *seq, value))
    }

    fn pop(&mut self) -> Option<(K, u64, V)> {
        if self.entries.is_empty() {
            None
        } else {
            Some(self.entries.remove(0))
        }
    }

    fn peek_due<F: Fn(&K) -> bool>(&self, is_due: F) -> Option<(&K, u64, &V)> {
        let earliest = self.peek()?;
        is_due(earliest.0).then_some(earliest)
    }

    fn pop_due<F: Fn(&K) -> bool>(&mut self, is_due: F) -> Option<(K, u64, V)> {
        if self.peek().is_some_and(|(key, _, _)| is_due(key)) {
            self.pop()
        } else {
            None
        }
    }

    fn len(&self) -> usize {
        self.entries.len()
    }
}

fn compare_pop<K, V>(actual: Option<(K, Sequence, V)>, expected: Option<(K, u64, V)>)
where
    K: PartialEq + Debug,
    V: PartialEq + Debug,
{
    match (actual, expected) {
        (None, None) => {}
        (Some((actual_key, actual_seq, actual_payload)), Some((key, seq, payload))) => {
            assert_eq!(actual_key, key);
            assert_eq!(actual_seq.value(), seq);
            assert_eq!(actual_payload, payload);
        }
        (actual, expected) => panic!("pop mismatch: {actual:?} vs {expected:?}"),
    }
}

fn compare_peek<K, V>(actual: Option<(&K, Sequence, &V)>, expected: Option<(&K, u64, &V)>)
where
    K: PartialEq + Debug,
    V: PartialEq + Debug,
{
    match (actual, expected) {
        (None, None) => {}
        (Some((actual_key, actual_seq, actual_payload)), Some((key, seq, payload))) => {
            assert_eq!(actual_key, key);
            assert_eq!(actual_seq.value(), seq);
            assert_eq!(actual_payload, payload);
        }
        (actual, expected) => panic!("peek mismatch: {actual:?} vs {expected:?}"),
    }
}

fn assert_matches<K, V>(queue: &EventQueue<K, V>, oracle: &Oracle<K, V>)
where
    K: Ord + Clone + Debug,
    V: Clone + Debug + PartialEq,
{
    assert_eq!(queue.len(), oracle.len());
    assert_eq!(queue.is_empty(), oracle.entries.is_empty());
    assert_eq!(queue.next_sequence(), oracle.next_sequence);
    compare_peek(queue.peek(), oracle.peek());
}

fn assert_snapshot_matches<K, V>(queue: &EventQueue<K, V>, oracle: &Oracle<K, V>)
where
    K: Ord + Clone + Debug,
    V: Clone + Debug + PartialEq,
{
    let snapshot = queue.snapshot();
    assert_eq!(snapshot.next_sequence(), oracle.next_sequence);
    assert_eq!(snapshot.entries().len(), oracle.entries.len());
    for (index, (actual, expected)) in snapshot
        .entries()
        .iter()
        .zip(oracle.entries.iter())
        .enumerate()
    {
        assert_eq!(actual.0, expected.0, "snapshot key at {index}");
        assert_eq!(actual.1.value(), expected.1, "snapshot sequence at {index}");
        assert_eq!(actual.2, expected.2, "snapshot payload at {index}");
    }
    let canonical: Vec<(&K, u64, &V)> = queue
        .iter_canonical()
        .map(|(key, seq, payload)| (key, seq.value(), payload))
        .collect();
    assert_eq!(canonical.len(), oracle.entries.len());
    for (index, (actual, expected)) in canonical.iter().zip(oracle.entries.iter()).enumerate() {
        assert_eq!(*actual.0, expected.0, "canonical key at {index}");
        assert_eq!(actual.1, expected.1, "canonical sequence at {index}");
        assert_eq!(*actual.2, expected.2, "canonical payload at {index}");
    }
}

fn random_second(rng: &mut SplitMix64) -> u64 {
    match rng.below(12) {
        0 => u64::MAX,
        1 => u64::MAX - 1,
        2 => 0,
        3 => 1,
        _ => rng.below(8),
    }
}

fn random_day_key(rng: &mut SplitMix64) -> DayKey {
    match rng.below(12) {
        0 => DayKey {
            day: u32::MAX,
            phase: u8::MAX,
            priority: i32::MAX,
        },
        1 => DayKey {
            day: 0,
            phase: 0,
            priority: i32::MIN,
        },
        2 => DayKey {
            day: u32::MAX,
            phase: 0,
            priority: i32::MIN,
        },
        _ => DayKey {
            day: rng.below(4) as u32,
            phase: rng.below(4) as u8,
            priority: rng.below(5) as i32 - 2,
        },
    }
}

fn run_seconds_schedule(seed: u64, initial_next_sequence: u64, ops: u64) {
    let mut rng = SplitMix64::new(seed);
    let mut queue: EventQueue<SecondsKey, Event> =
        EventQueue::restore(QueueSnapshot::new(Vec::new(), initial_next_sequence))
            .expect("empty snapshot restores");
    let mut oracle: Oracle<SecondsKey, Event> = Oracle::with_next_sequence(initial_next_sequence);

    for op_index in 0..ops {
        let choice = rng.below(100);
        let key = SecondsKey {
            at: random_second(&mut rng),
        };
        let payload = random_event(&mut rng);
        match choice {
            0..=29 => {
                let actual = queue.schedule(key, payload);
                let expected = oracle.schedule(key, payload);
                assert_eq!(actual.map(Sequence::value), expected);
            }
            30..=54 => {
                let actual = queue.pop();
                let expected = oracle.pop();
                compare_pop(actual, expected);
            }
            55..=69 => {
                let clock = match rng.below(6) {
                    0 => u64::MAX,
                    _ => rng.below(9),
                };
                let actual = queue.pop_due(|k| k.at <= clock);
                let expected = oracle.pop_due(|k| k.at <= clock);
                let popped = actual.is_some();
                compare_pop(actual, expected);
                if popped && rng.below(2) == 0 {
                    // Same-time reschedule inside the clock cursor's key space.
                    let reschedule = SecondsKey { at: clock.min(8) };
                    let follow_up = random_event(&mut rng);
                    assert_eq!(
                        queue.schedule(reschedule, follow_up).map(Sequence::value),
                        oracle.schedule(reschedule, follow_up)
                    );
                }
            }
            70..=79 => {
                assert_matches(&queue, &oracle);
            }
            80..=84 => {
                let cursor = rng.below(9);
                let actual = queue.peek_due(|k| k.at <= cursor);
                let expected = oracle.peek_due(|k| k.at <= cursor);
                compare_peek(actual, expected);
            }
            85..=99 => {
                let now = SecondsKey { at: rng.below(9) };
                let policy = if rng.below(2) == 0 {
                    PastPolicy::Reject
                } else {
                    PastPolicy::Allow
                };
                let actual = queue.schedule_checked(key, payload, &now, policy);
                let expected = oracle.schedule_checked(key, payload, &now, policy);
                assert_eq!(actual.map(Sequence::value), expected);
            }
            _ => unreachable!("choice is below 100"),
        }

        if op_index % 17 == 0 {
            assert_matches(&queue, &oracle);
        }
        if op_index % 53 == 0 {
            assert_snapshot_matches(&queue, &oracle);
            let snapshot = queue.snapshot();
            queue = EventQueue::restore(snapshot).expect("own snapshot restores");
            assert_matches(&queue, &oracle);
        }
    }

    assert_matches(&queue, &oracle);
    assert_snapshot_matches(&queue, &oracle);
    let snapshot = queue.snapshot();
    let mut restored = EventQueue::restore(snapshot).expect("own snapshot restores");
    while let Some(actual) = restored.pop() {
        let expected = oracle.pop();
        compare_pop(Some(actual), expected);
    }
    assert!(oracle.entries.is_empty());
}

fn day_phase_due(key: &DayKey, cursor: (u32, u8)) -> bool {
    (key.day, key.phase) <= cursor
}

fn random_day_cursor(rng: &mut SplitMix64) -> (u32, u8) {
    match rng.below(8) {
        0 => (u32::MAX, u8::MAX),
        1 => (0, 0),
        _ => (rng.below(4) as u32, rng.below(4) as u8),
    }
}

fn run_days_schedule(seed: u64, initial_next_sequence: u64, ops: u64) {
    let mut rng = SplitMix64::new(seed);
    let mut queue: EventQueue<DayKey, Event> =
        EventQueue::restore(QueueSnapshot::new(Vec::new(), initial_next_sequence))
            .expect("empty snapshot restores");
    let mut oracle: Oracle<DayKey, Event> = Oracle::with_next_sequence(initial_next_sequence);

    for op_index in 0..ops {
        let choice = rng.below(100);
        let key = random_day_key(&mut rng);
        let payload = random_event(&mut rng);
        match choice {
            0..=29 => {
                let actual = queue.schedule(key, payload);
                let expected = oracle.schedule(key, payload);
                assert_eq!(actual.map(Sequence::value), expected);
            }
            30..=54 => {
                let actual = queue.pop();
                let expected = oracle.pop();
                compare_pop(actual, expected);
            }
            55..=69 => {
                let cursor = random_day_cursor(&mut rng);
                let actual = queue.pop_due(|k| day_phase_due(k, cursor));
                let expected = oracle.pop_due(|k| day_phase_due(k, cursor));
                let popped = actual.is_some();
                compare_pop(actual, expected);
                if popped && rng.below(2) == 0 {
                    let reschedule = DayKey {
                        day: cursor.0.min(3),
                        phase: cursor.1.min(3),
                        priority: rng.below(5) as i32 - 2,
                    };
                    let follow_up = random_event(&mut rng);
                    assert_eq!(
                        queue.schedule(reschedule, follow_up).map(Sequence::value),
                        oracle.schedule(reschedule, follow_up)
                    );
                }
            }
            70..=79 => {
                assert_matches(&queue, &oracle);
            }
            80..=84 => {
                let cursor = random_day_cursor(&mut rng);
                let actual = queue.peek_due(|k| day_phase_due(k, cursor));
                let expected = oracle.peek_due(|k| day_phase_due(k, cursor));
                compare_peek(actual, expected);
            }
            85..=99 => {
                let now = DayKey {
                    day: rng.below(4) as u32,
                    phase: rng.below(4) as u8,
                    priority: rng.below(5) as i32 - 2,
                };
                let policy = if rng.below(2) == 0 {
                    PastPolicy::Reject
                } else {
                    PastPolicy::Allow
                };
                let actual = queue.schedule_checked(key, payload, &now, policy);
                let expected = oracle.schedule_checked(key, payload, &now, policy);
                assert_eq!(actual.map(Sequence::value), expected);
            }
            _ => unreachable!("choice is below 100"),
        }

        if op_index % 17 == 0 {
            assert_matches(&queue, &oracle);
        }
        if op_index % 53 == 0 {
            assert_snapshot_matches(&queue, &oracle);
            let snapshot = queue.snapshot();
            queue = EventQueue::restore(snapshot).expect("own snapshot restores");
            assert_matches(&queue, &oracle);
        }
    }

    assert_matches(&queue, &oracle);
    assert_snapshot_matches(&queue, &oracle);
    let snapshot = queue.snapshot();
    let mut restored = EventQueue::restore(snapshot).expect("own snapshot restores");
    while let Some(actual) = restored.pop() {
        let expected = oracle.pop();
        compare_pop(Some(actual), expected);
    }
    assert!(oracle.entries.is_empty());
}

#[test]
fn oracle_property_seconds_scheme() {
    const SCHEDULES: u64 = 128;
    const BOUNDARY_SCHEDULES: u64 = 8;
    const OPS: u64 = 1_000;

    for schedule_index in 0..SCHEDULES {
        let seed = 0x51E0_0000_u64 ^ schedule_index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        run_seconds_schedule(seed, 0, OPS);
    }
    for boundary_index in 0..BOUNDARY_SCHEDULES {
        let seed = 0xB0D0_0000_u64 ^ boundary_index.wrapping_mul(0xD1B5_4A32_D192_ED03);
        run_seconds_schedule(seed, u64::MAX - 25, OPS);
    }
}

#[test]
fn oracle_property_days_scheme() {
    const SCHEDULES: u64 = 128;
    const BOUNDARY_SCHEDULES: u64 = 8;
    const OPS: u64 = 1_000;

    for schedule_index in 0..SCHEDULES {
        let seed = 0xDAE0_0000_u64 ^ schedule_index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        run_days_schedule(seed, 0, OPS);
    }
    for boundary_index in 0..BOUNDARY_SCHEDULES {
        let seed = 0xB0D1_0000_u64 ^ boundary_index.wrapping_mul(0xD1B5_4A32_D192_ED03);
        run_days_schedule(seed, u64::MAX - 25, OPS);
    }
}

#[test]
fn new_queue_is_empty_and_snapshots_cleanly() {
    let mut queue: EventQueue<SecondsKey, Event> = EventQueue::new();
    assert_eq!(queue.len(), 0);
    assert!(queue.is_empty());
    assert_eq!(queue.next_sequence(), 0);
    assert_eq!(queue.peek(), None);
    assert_eq!(queue.pop(), None);
    assert_eq!(queue.pop_due(|_| true), None);
    assert_eq!(queue.peek_due(|_| true), None);

    let snapshot = queue.snapshot();
    assert_eq!(snapshot.next_sequence(), 0);
    assert!(snapshot.entries().is_empty());

    let mut restored: EventQueue<SecondsKey, Event> =
        EventQueue::restore(snapshot).expect("empty snapshot restores");
    assert!(restored.is_empty());
    let sequence = restored
        .schedule(SecondsKey { at: 4 }, event(1, 7))
        .expect("schedule on fresh queue");
    assert_eq!(sequence.value(), 0);

    let default_queue: EventQueue<SecondsKey, Event> = EventQueue::default();
    assert!(default_queue.is_empty());
}

#[test]
fn single_event_round_trip() {
    let mut queue: EventQueue<SecondsKey, Event> = EventQueue::new();
    let key = SecondsKey { at: 12 };
    let payload = event(3, 99);
    let sequence = queue.schedule(key, payload).expect("schedule");
    assert_eq!(sequence.value(), 0);
    assert_eq!(queue.len(), 1);
    assert!(!queue.is_empty());
    assert_eq!(queue.peek(), Some((&key, sequence, &payload)));

    let snapshot = queue.snapshot();
    assert_eq!(snapshot.next_sequence(), 1);
    assert_eq!(snapshot.entries(), &[(key, sequence, payload)]);

    let restored = EventQueue::restore(snapshot).expect("restore");
    assert_eq!(restored.len(), 1);
    assert_eq!(restored.peek(), Some((&key, sequence, &payload)));

    assert_eq!(queue.pop(), Some((key, sequence, payload)));
    assert!(queue.is_empty());
    assert_eq!(queue.pop(), None);
}

#[test]
fn all_equal_keys_pop_in_insertion_order() {
    let mut queue: EventQueue<SecondsKey, Event> = EventQueue::new();
    let key = SecondsKey { at: 7 };
    for tag in 0..64_u64 {
        queue.schedule(key, event(1, tag)).expect("schedule");
    }
    assert_eq!(queue.len(), 64);

    let snapshot = queue.snapshot();
    for (index, entry) in snapshot.entries().iter().enumerate() {
        assert_eq!(entry.0, key);
        assert_eq!(entry.1.value(), index as u64);
        assert_eq!(entry.2.tag, index as u64);
    }

    for tag in 0..64_u64 {
        let (popped_key, sequence, payload) = queue.pop().expect("pending event");
        assert_eq!(popped_key, key);
        assert_eq!(sequence.value(), tag);
        assert_eq!(payload.tag, tag);
    }
    assert!(queue.is_empty());
}

#[test]
fn payload_never_participates_in_ordering() {
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct NoOrdPayload(u64);

    impl PartialOrd for NoOrdPayload {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    impl Ord for NoOrdPayload {
        fn cmp(&self, _other: &Self) -> Ordering {
            panic!("payload must never participate in queue ordering");
        }
    }

    let mut queue: EventQueue<SecondsKey, NoOrdPayload> = EventQueue::new();
    queue
        .schedule(SecondsKey { at: 5 }, NoOrdPayload(9))
        .unwrap(); // seq 0
    queue
        .schedule(SecondsKey { at: 5 }, NoOrdPayload(1))
        .unwrap(); // seq 1
    queue
        .schedule(SecondsKey { at: 2 }, NoOrdPayload(50))
        .unwrap(); // seq 2
    queue
        .schedule(SecondsKey { at: 5 }, NoOrdPayload(5))
        .unwrap(); // seq 3
    queue
        .schedule(SecondsKey { at: 2 }, NoOrdPayload(0))
        .unwrap(); // seq 4

    let expected = [
        (SecondsKey { at: 2 }, 2, 50),
        (SecondsKey { at: 2 }, 4, 0),
        (SecondsKey { at: 5 }, 0, 9),
        (SecondsKey { at: 5 }, 1, 1),
        (SecondsKey { at: 5 }, 3, 5),
    ];
    for (key, sequence, payload) in expected {
        let actual = queue.pop().expect("pending event");
        assert_eq!(actual.0, key);
        assert_eq!(actual.1.value(), sequence);
        assert_eq!(actual.2, NoOrdPayload(payload));
    }
    assert!(queue.is_empty());
}

#[test]
fn key_orders_before_sequence_for_both_schemes() {
    let mut seconds: EventQueue<SecondsKey, Event> = EventQueue::new();
    for (at, tag) in [(5, 0), (1, 1), (5, 2), (1, 3), (3, 4)] {
        seconds
            .schedule(SecondsKey { at }, event(1, tag))
            .expect("schedule");
    }
    let popped: Vec<(u64, u64)> = core::iter::from_fn(|| seconds.pop())
        .map(|(key, _seq, payload)| (key.at, payload.tag))
        .collect();
    assert_eq!(popped, [(1, 1), (1, 3), (3, 4), (5, 0), (5, 2)]);

    let mut days: EventQueue<DayKey, Event> = EventQueue::new();
    let schedule = [
        DayKey {
            day: 2,
            phase: 0,
            priority: 0,
        },
        DayKey {
            day: 1,
            phase: 2,
            priority: -5,
        },
        DayKey {
            day: 1,
            phase: 1,
            priority: 100,
        },
        DayKey {
            day: 1,
            phase: 2,
            priority: -5,
        },
        DayKey {
            day: 1,
            phase: 2,
            priority: -10,
        },
        DayKey {
            day: 1,
            phase: 1,
            priority: -100,
        },
    ];
    for (tag, key) in schedule.iter().enumerate() {
        days.schedule(*key, event(1, tag as u64)).expect("schedule");
    }
    let popped: Vec<(u64, u64)> = core::iter::from_fn(|| days.pop())
        .map(|(key, _, payload)| ((key.day as u64) * 1_000 + key.phase as u64, payload.tag))
        .collect();
    // Day 1 phase 1: priority -100 (tag 5) before priority 100 (tag 2).
    // Day 1 phase 2: priority -10 (tag 4) before priority -5 (tag 1, tag 3).
    assert_eq!(
        popped,
        [
            (1_001, 5),
            (1_001, 2),
            (1_002, 4),
            (1_002, 1),
            (1_002, 3),
            (2_000, 0),
        ]
    );
}

#[test]
fn same_time_reschedule_keeps_stable_order() {
    let mut queue: EventQueue<SecondsKey, Event> = EventQueue::new();
    let at_five = SecondsKey { at: 5 };
    queue.schedule(at_five, event(1, 0)).unwrap(); // seq 0
    queue.schedule(at_five, event(1, 1)).unwrap(); // seq 1
    queue.schedule(SecondsKey { at: 3 }, event(1, 2)).unwrap(); // seq 2
    queue.schedule(at_five, event(1, 3)).unwrap(); // seq 3

    let mut popped = Vec::new();
    while let Some((key, sequence, payload)) = queue.pop_due(|k| k.at <= 3) {
        popped.push((key.at, sequence.value(), payload.tag));
    }
    assert_eq!(popped, [(3, 2, 2)]);

    // Rescheduling at the current time queues behind every earlier ticket at
    // that same key.
    let follow_up = queue.schedule(at_five, event(2, 4)).unwrap();
    assert_eq!(follow_up.value(), 4);
    popped.clear();
    while let Some((key, sequence, payload)) = queue.pop_due(|k| k.at <= 5) {
        popped.push((key.at, sequence.value(), payload.tag));
    }
    assert_eq!(popped, [(5, 0, 0), (5, 1, 1), (5, 3, 3), (5, 4, 4)]);
    assert!(queue.is_empty());
}

#[test]
fn ticket_sequence_increments_and_preserves_through_pops() {
    let mut queue: EventQueue<SecondsKey, Event> = EventQueue::new();
    for at in [5, 1, 3] {
        queue.schedule(SecondsKey { at }, event(1, at)).unwrap();
    }
    assert_eq!(queue.next_sequence(), 3);
    let popped = queue.pop().expect("pop");
    assert_eq!(popped.0.at, 1);
    assert_eq!(popped.1.value(), 1);
    assert_eq!(queue.next_sequence(), 3);

    let next = queue
        .schedule(SecondsKey { at: 0 }, event(1, 99))
        .expect("schedule");
    assert_eq!(next.value(), 3);

    let snapshot = queue.snapshot();
    assert_eq!(snapshot.next_sequence(), 4);
    let mut restored = EventQueue::restore(snapshot).expect("restore");
    let after_restore = restored
        .schedule(SecondsKey { at: 9 }, event(1, 100))
        .expect("schedule after restore");
    assert_eq!(after_restore.value(), 4);
}

#[test]
fn sequence_overflow_boundary_and_error_leaves_queue_unchanged() {
    let key = SecondsKey { at: 1 };
    let payload = event(1, 7);
    let entries = vec![(key, Sequence::from_value(u64::MAX - 2), payload)];
    let snapshot = QueueSnapshot::new(entries, u64::MAX - 1);
    let mut queue: EventQueue<SecondsKey, Event> =
        EventQueue::restore(snapshot).expect("near-boundary snapshot restores");
    assert_eq!(queue.next_sequence(), u64::MAX - 1);

    let last = queue
        .schedule(SecondsKey { at: 2 }, event(2, 8))
        .expect("last valid ticket");
    assert_eq!(last.value(), u64::MAX - 1);
    assert_eq!(queue.next_sequence(), u64::MAX);

    let len_before = queue.len();
    assert_eq!(
        queue.schedule(SecondsKey { at: 3 }, event(3, 9)),
        Err(QueueError::SequenceOverflow)
    );
    assert_eq!(queue.len(), len_before);
    assert_eq!(queue.peek().expect("pending").0, &key);

    let snapshot = queue.snapshot();
    assert_eq!(snapshot.next_sequence(), u64::MAX);
    let mut restored: EventQueue<SecondsKey, Event> =
        EventQueue::restore(snapshot).expect("exhausted snapshot restores");
    assert_eq!(
        restored.schedule(SecondsKey { at: 4 }, event(4, 10)),
        Err(QueueError::SequenceOverflow)
    );
    // Exhaustion rejects new schedules but pending events still pop in order.
    let first = restored.pop().expect("first pending");
    assert_eq!(first.0, key);
    assert_eq!(first.1.value(), u64::MAX - 2);
    let second = restored.pop().expect("second pending");
    assert_eq!(second.1.value(), u64::MAX - 1);
    assert!(restored.is_empty());
    assert_eq!(
        restored.schedule(SecondsKey { at: 5 }, event(5, 11)),
        Err(QueueError::SequenceOverflow)
    );

    let empty_exhausted = QueueSnapshot::<SecondsKey, Event>::new(Vec::new(), u64::MAX);
    let mut empty: EventQueue<SecondsKey, Event> =
        EventQueue::restore(empty_exhausted).expect("exhausted empty snapshot restores");
    assert!(empty.is_empty());
    assert_eq!(
        empty.schedule(SecondsKey { at: 0 }, event(0, 0)),
        Err(QueueError::SequenceOverflow)
    );
}

#[test]
fn sequence_overflow_reports_after_past_policy_check() {
    let snapshot = QueueSnapshot::<SecondsKey, Event>::new(Vec::new(), u64::MAX);
    let mut queue: EventQueue<SecondsKey, Event> = EventQueue::restore(snapshot).expect("restore");
    let now = SecondsKey { at: 5 };

    assert_eq!(
        queue.schedule_checked(SecondsKey { at: 3 }, event(1, 1), &now, PastPolicy::Reject),
        Err(QueueError::ScheduledInPast)
    );
    assert_eq!(
        queue.schedule_checked(SecondsKey { at: 5 }, event(1, 2), &now, PastPolicy::Reject),
        Err(QueueError::SequenceOverflow)
    );
    assert_eq!(
        queue.schedule_checked(SecondsKey { at: 3 }, event(1, 3), &now, PastPolicy::Allow),
        Err(QueueError::SequenceOverflow)
    );
}

#[test]
fn snapshot_is_canonical_and_restores_identical_behavior() {
    fn build() -> EventQueue<SecondsKey, Event> {
        let mut queue = EventQueue::new();
        for (at, tag) in [(5, 0), (1, 1), (3, 2), (1, 3), (2, 4), (1, 5)] {
            queue.schedule(SecondsKey { at }, event(1, tag)).unwrap();
        }
        queue
    }

    let mut queue = build();
    let snapshot = queue.snapshot();
    assert_eq!(snapshot.next_sequence(), 6);
    let canonical: Vec<(u64, u64, u64)> = snapshot
        .entries()
        .iter()
        .map(|(key, seq, payload)| (key.at, seq.value(), payload.tag))
        .collect();
    assert_eq!(
        canonical,
        [
            (1, 1, 1),
            (1, 3, 3),
            (1, 5, 5),
            (2, 4, 4),
            (3, 2, 2),
            (5, 0, 0)
        ]
    );
    assert_eq!(snapshot, queue.snapshot());
    assert_eq!(snapshot, build().into_snapshot());

    let borrowed: Vec<(&SecondsKey, Sequence, &Event)> = queue.iter_canonical().collect();
    assert_eq!(borrowed.len(), snapshot.entries().len());
    for (actual, expected) in borrowed.iter().zip(snapshot.entries().iter()) {
        assert_eq!(actual.0, &expected.0);
        assert_eq!(actual.1, expected.1);
        assert_eq!(actual.2, &expected.2);
    }

    let mut restored = EventQueue::restore(snapshot).expect("restore");
    while let Some(actual) = restored.pop() {
        let expected = queue.pop().expect("original still has event");
        assert_eq!(actual.0, expected.0);
        assert_eq!(actual.1, expected.1);
        assert_eq!(actual.2, expected.2);
    }
    assert!(queue.is_empty());
    assert!(restored.is_empty());
    assert_eq!(restored.next_sequence(), 6);
    assert_eq!(
        restored
            .schedule(SecondsKey { at: 9 }, event(1, 9))
            .unwrap()
            .value(),
        6
    );
}

#[test]
fn restore_rejects_invalid_snapshots() {
    let k1 = SecondsKey { at: 1 };
    let k2 = SecondsKey { at: 2 };

    let unordered = QueueSnapshot::new(
        vec![
            (k2, Sequence::from_value(1), event(1, 2)),
            (k1, Sequence::from_value(0), event(1, 1)),
        ],
        2,
    );
    assert_eq!(
        EventQueue::<SecondsKey, Event>::restore(unordered).unwrap_err(),
        RestoreError::OutOfOrder
    );

    let duplicate_pair = QueueSnapshot::new(
        vec![
            (k1, Sequence::from_value(0), event(1, 1)),
            (k1, Sequence::from_value(0), event(1, 2)),
        ],
        2,
    );
    assert_eq!(
        EventQueue::<SecondsKey, Event>::restore(duplicate_pair).unwrap_err(),
        RestoreError::OutOfOrder
    );

    let out_of_range = QueueSnapshot::new(vec![(k1, Sequence::from_value(5), event(1, 1))], 5);
    assert_eq!(
        EventQueue::<SecondsKey, Event>::restore(out_of_range).unwrap_err(),
        RestoreError::SequenceOutOfRange
    );

    let zero_next = QueueSnapshot::new(vec![(k1, Sequence::from_value(0), event(1, 1))], 0);
    assert_eq!(
        EventQueue::<SecondsKey, Event>::restore(zero_next).unwrap_err(),
        RestoreError::SequenceOutOfRange
    );

    let duplicate_sequence = QueueSnapshot::new(
        vec![
            (k1, Sequence::from_value(5), event(1, 1)),
            (k2, Sequence::from_value(5), event(1, 2)),
        ],
        6,
    );
    assert_eq!(
        EventQueue::<SecondsKey, Event>::restore(duplicate_sequence).unwrap_err(),
        RestoreError::DuplicateSequence
    );

    let sparse = QueueSnapshot::new(
        vec![
            (k1, Sequence::from_value(5), event(1, 1)),
            (k2, Sequence::from_value(7), event(1, 2)),
        ],
        9,
    );
    let mut restored =
        EventQueue::<SecondsKey, Event>::restore(sparse).expect("sparse tickets are valid");
    assert_eq!(restored.len(), 2);
    assert_eq!(restored.next_sequence(), 9);
    assert_eq!(
        restored
            .schedule(SecondsKey { at: 3 }, event(1, 3))
            .unwrap()
            .value(),
        9
    );
}

#[test]
fn scheduling_in_past_policy_rejects_without_consuming_ticket() {
    let mut queue: EventQueue<SecondsKey, Event> = EventQueue::new();
    let now = SecondsKey { at: 10 };

    assert_eq!(
        queue.schedule_checked(SecondsKey { at: 9 }, event(1, 1), &now, PastPolicy::Reject),
        Err(QueueError::ScheduledInPast)
    );
    assert!(queue.is_empty());
    assert_eq!(queue.next_sequence(), 0);

    // A key equal to now is not in the past.
    let at_now = queue
        .schedule_checked(SecondsKey { at: 10 }, event(1, 2), &now, PastPolicy::Reject)
        .expect("key == now is accepted");
    assert_eq!(at_now.value(), 0);
    let after_now = queue
        .schedule_checked(SecondsKey { at: 11 }, event(1, 3), &now, PastPolicy::Reject)
        .expect("key > now is accepted");
    assert_eq!(after_now.value(), 1);

    let later_now = SecondsKey { at: 20 };
    assert_eq!(
        queue.schedule_checked(
            SecondsKey { at: 19 },
            event(1, 4),
            &later_now,
            PastPolicy::Reject
        ),
        Err(QueueError::ScheduledInPast)
    );
    let next = queue
        .schedule_checked(
            SecondsKey { at: 20 },
            event(1, 5),
            &later_now,
            PastPolicy::Reject,
        )
        .expect("rejected schedule does not consume a ticket");
    assert_eq!(next.value(), 2);

    // Unconditional schedule preserves SIM-00 semantics: any key is accepted.
    let past = queue
        .schedule(SecondsKey { at: 1 }, event(1, 6))
        .expect("schedule accepts past keys");
    assert_eq!(past.value(), 3);
    assert_eq!(queue.peek().expect("pending").0, &SecondsKey { at: 1 });
}

#[test]
fn scheduling_in_past_allowed_is_immediately_due() {
    let mut queue: EventQueue<SecondsKey, Event> = EventQueue::new();
    let now = SecondsKey { at: 10 };
    let sequence = queue
        .schedule_checked(SecondsKey { at: 2 }, event(1, 1), &now, PastPolicy::Allow)
        .expect("allow accepts past key");
    assert_eq!(sequence.value(), 0);
    queue
        .schedule_checked(SecondsKey { at: 12 }, event(1, 2), &now, PastPolicy::Allow)
        .expect("allow accepts future key");

    assert_eq!(
        queue
            .peek_due(|k| k.at <= now.at)
            .map(|(k, s, p)| (k.at, s.value(), p.tag)),
        Some((2, 0, 1))
    );
    let popped = queue
        .pop_due(|k| k.at <= now.at)
        .expect("past key is due at now");
    assert_eq!((popped.0.at, popped.1.value(), popped.2.tag), (2, 0, 1));
    assert_eq!(queue.pop_due(|k| k.at <= now.at), None);
    assert_eq!(queue.peek().expect("future remains").0.at, 12);
}

#[test]
fn due_extraction_respects_cursor_and_ties() {
    let mut queue: EventQueue<SecondsKey, Event> = EventQueue::new();
    for (at, tag) in [(0, 0), (1, 1), (1, 2), (2, 3), (3, 4)] {
        queue.schedule(SecondsKey { at }, event(1, tag)).unwrap();
    }

    // The predicate sees only the earliest key: a predicate that rejects the
    // earliest key does not scan later events, even when one would match.
    assert_eq!(queue.peek_due(|k| k.at == 2), None);
    assert_eq!(queue.pop_due(|k| k.at == 2), None);
    assert_eq!(queue.len(), 5);

    assert_eq!(
        queue
            .peek_due(|k| k.at <= 1)
            .map(|(k, s, p)| (k.at, s.value(), p.tag)),
        Some((0, 0, 0))
    );
    let first = queue.pop_due(|k| k.at == 0).expect("due at 0");
    assert_eq!((first.0.at, first.1.value(), first.2.tag), (0, 0, 0));
    assert_eq!(queue.peek_due(|k| k.at == 0), None);

    let mut due = Vec::new();
    while let Some((key, sequence, payload)) = queue.pop_due(|k| k.at <= 2) {
        due.push((key.at, sequence.value(), payload.tag));
    }
    assert_eq!(due, [(1, 1, 1), (1, 2, 2), (2, 3, 3)]);
    assert_eq!(queue.peek_due(|k| k.at <= 2), None);
    assert_eq!(
        queue
            .peek_due(|k| k.at <= 3)
            .map(|(k, s, p)| (k.at, s.value(), p.tag)),
        Some((3, 4, 4))
    );

    let last = queue.pop_due(|k| k.at <= 3).expect("due at 3");
    assert_eq!(last.0.at, 3);
    assert_eq!(queue.pop_due(|_| true), None);
}

#[test]
fn due_extraction_day_phase_priorities() {
    let mut queue: EventQueue<DayKey, Event> = EventQueue::new();
    let entries = [
        (
            DayKey {
                day: 1,
                phase: 1,
                priority: 5,
            },
            0,
        ),
        (
            DayKey {
                day: 1,
                phase: 1,
                priority: -3,
            },
            1,
        ),
        (
            DayKey {
                day: 1,
                phase: 2,
                priority: 0,
            },
            2,
        ),
        (
            DayKey {
                day: 2,
                phase: 1,
                priority: 0,
            },
            3,
        ),
    ];
    for (key, tag) in entries {
        queue.schedule(key, event(1, tag)).unwrap();
    }

    let now = (1_u32, 1_u8);
    assert_eq!(
        queue
            .peek_due(|k| day_phase_due(k, now))
            .map(|(k, s, p)| (k.priority, s.value(), p.tag)),
        Some((-3, 1, 1))
    );
    let mut popped = Vec::new();
    while let Some((key, sequence, payload)) = queue.pop_due(|k| day_phase_due(k, (1, 1))) {
        popped.push((
            key.day,
            key.phase,
            key.priority,
            sequence.value(),
            payload.tag,
        ));
    }
    assert_eq!(popped, [(1, 1, -3, 1, 1), (1, 1, 5, 0, 0)]);
    assert_eq!(queue.peek_due(|k| day_phase_due(k, (1, 1))), None);

    let mut popped = Vec::new();
    while let Some((key, sequence, payload)) = queue.pop_due(|k| day_phase_due(k, (1, 2))) {
        popped.push((
            key.day,
            key.phase,
            key.priority,
            sequence.value(),
            payload.tag,
        ));
    }
    assert_eq!(popped, [(1, 2, 0, 2, 2)]);

    // Same-time reschedule at the same day/phase/priority orders by ticket.
    let same_key = DayKey {
        day: 2,
        phase: 1,
        priority: 0,
    };
    let rescheduled = queue.schedule(same_key, event(2, 4)).unwrap();
    assert_eq!(rescheduled.value(), 4);
    let mut popped = Vec::new();
    while let Some((key, sequence, payload)) = queue.pop_due(|k| day_phase_due(k, (2, 1))) {
        popped.push((key.day, key.phase, payload.tag, sequence.value()));
    }
    assert_eq!(popped, [(2, 1, 3, 3), (2, 1, 4, 4)]);
    assert!(queue.is_empty());
}

fn simulate_seconds_trace(seed: u64, restore_every: Option<u64>) -> Vec<(u64, u64, u64)> {
    let mut rng = SplitMix64::new(seed);
    let mut queue: EventQueue<SecondsKey, Event> = EventQueue::new();
    for _ in 0..300 {
        let key = SecondsKey { at: rng.below(30) };
        queue.schedule(key, random_event(&mut rng)).unwrap();
    }
    let mut trace = Vec::new();
    let mut clock = 0_u64;
    let mut step = 0_u64;
    while clock < 30 {
        while let Some((key, sequence, payload)) = queue.pop_due(|k| k.at <= clock) {
            trace.push((key.at, sequence.value(), payload.tag));
            if payload.kind == 1 {
                let follow_up = Event {
                    kind: 2,
                    tag: payload.tag.wrapping_add(1_000),
                    draws: 1,
                };
                queue
                    .schedule(SecondsKey { at: key.at }, follow_up)
                    .expect("same-time reschedule");
            }
        }
        clock += 1;
        step += 1;
        if let Some(every) = restore_every
            && step.is_multiple_of(every)
        {
            let snapshot = queue.snapshot();
            queue = EventQueue::restore(snapshot).expect("mid-stream snapshot restores");
        }
    }
    trace
}

#[test]
fn restore_resume_matches_uninterrupted_trace_with_checkpoints() {
    for seed in [1_u64, 42, 0xDEAD_BEEF] {
        let uninterrupted = simulate_seconds_trace(seed, None);
        assert!(!uninterrupted.is_empty());
        for checkpoint_every in [1_u64, 4, 10] {
            let resumed = simulate_seconds_trace(seed, Some(checkpoint_every));
            assert_eq!(
                resumed, uninterrupted,
                "seed {seed} checkpoints {checkpoint_every}"
            );
        }
    }
}
