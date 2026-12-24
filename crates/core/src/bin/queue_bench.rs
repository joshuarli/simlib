//! Release benchmark receipt for the SIM-02 event queue.
//!
//! Measures schedule-then-pop throughput for the two representative ordering
//! schemes (seconds + sequence and day + phase + priority + sequence), median
//! of seven rounds with warmup. The benchmark performs no wall-clock reads in
//! simulation state; timing is a host receipt only.

#![forbid(unsafe_code)]

use std::hint::black_box;
use std::time::Instant;

use sim_core::queue::EventQueue;
use sim_core::rng::Rng;

const ROUNDS: usize = 7;
const EVENTS_PER_ROUND: usize = 250_000;

/// Seconds-plus-sequence ordering key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SecondsKey {
    at: u64,
}

/// Day-plus-phase-plus-priority ordering key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct DaysKey {
    day: u32,
    phase: u8,
    priority: u8,
}

fn median(values: &mut [u128]) -> u128 {
    values.sort_unstable();
    values[values.len() / 2]
}

fn seconds_keys(seed: u64, count: usize) -> Vec<SecondsKey> {
    let mut rng = Rng::from_raw_state(seed);
    (0..count)
        .map(|_| SecondsKey {
            at: rng.next_u64() % 1_000_000,
        })
        .collect()
}

fn days_keys(seed: u64, count: usize) -> Vec<DaysKey> {
    let mut rng = Rng::from_raw_state(seed);
    (0..count)
        .map(|_| {
            let value = rng.next_u64();
            DaysKey {
                day: (value % 100_000) as u32,
                phase: ((value >> 20) % 24) as u8,
                priority: ((value >> 32) % 8) as u8,
            }
        })
        .collect()
}

fn run_scheme<K: Ord + Copy>(scheme: &str, keys: &[K]) {
    let mut warmup: EventQueue<K, u32> = EventQueue::new();
    for (index, key) in keys.iter().enumerate() {
        let _ = black_box(warmup.schedule(*key, index as u32));
    }
    while let Some(item) = black_box(warmup.pop()) {
        black_box(item);
    }
    let mut samples = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        let start = Instant::now();
        let mut queue: EventQueue<K, u32> = EventQueue::new();
        for (index, key) in keys.iter().enumerate() {
            let _ = black_box(queue.schedule(*key, index as u32));
        }
        let mut checksum = 0u64;
        while let Some((key, sequence, payload)) = black_box(queue.pop()) {
            black_box(key);
            checksum ^= sequence.value() ^ u64::from(payload);
        }
        black_box(checksum);
        samples.push(start.elapsed().as_nanos());
    }
    let median_ns = median(&mut samples);
    let events = keys.len() as f64;
    let ns_per_event = median_ns as f64 / events;
    println!(
        "queue_bench: scheme={scheme} events_per_round={EVENTS_PER_ROUND} rounds={ROUNDS} \
         median_ns={median_ns} ns_per_event={ns_per_event:.1} events_per_sec={:.0}",
        1e9 / ns_per_event
    );
}

fn main() {
    run_scheme(
        "seconds-sequence",
        &seconds_keys(0x0123_4567_89ab_cdef, EVENTS_PER_ROUND),
    );
    run_scheme(
        "day-phase-priority-sequence",
        &days_keys(0x0f1e_2d3c_4b5a_6978, EVENTS_PER_ROUND),
    );
}
