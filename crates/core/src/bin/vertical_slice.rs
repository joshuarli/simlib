//! Minimal seed-to-event-to-canonical-result example for `sim-core`.
//!
//! Reads a synthetic two-domain fixture (integer seconds with same-second
//! ties, integer days with phases), schedules its events on [`EventQueue`],
//! draws event values from a seeded [`Rng`] in pop order, and prints the
//! canonical trace and digest. This is SIM-00's executable vertical slice, not
//! the full RNG or scheduler contract.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use sim_core::queue::{EventQueue, Sequence};
use sim_core::rng::Rng;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const BENCH_WARMUP: usize = 100;
const BENCH_ROUNDS: usize = 7;
const BENCH_EVENTS_PER_ROUND: usize = 100_000;

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Key {
    Seconds(SecondsKey),
    Days(DayKey),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Event {
    kind: u8,
    tag: u64,
    draws: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Domain {
    Seconds,
    Days,
}

impl Domain {
    fn as_str(self) -> &'static str {
        match self {
            Self::Seconds => "seconds",
            Self::Days => "days",
        }
    }
}

struct Fixture {
    domain: Domain,
    seed: u64,
    stream: u64,
    events: Vec<(Key, Event)>,
}

fn field<T>(fields: &[&str], index: usize, number: usize) -> Result<T, String>
where
    T: core::str::FromStr,
    T::Err: core::fmt::Display,
{
    fields[index]
        .parse::<T>()
        .map_err(|error| format!("line {number}: field {}: {error}", index + 1))
}

fn parse_fixture(text: &str) -> Result<Fixture, String> {
    let mut domain = None;
    let mut seed = None;
    let mut stream = None;
    let mut events = Vec::new();
    let mut in_events = false;
    for (index, raw) in text.lines().enumerate() {
        let line = raw.trim();
        let number = index + 1;
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if in_events {
            if line.starts_with("expect-") {
                break;
            }
            let fields: Vec<&str> = line.split_whitespace().collect();
            let key_event = match domain {
                Some(Domain::Seconds) => {
                    if fields.len() != 4 {
                        return Err(format!("line {number}: expected 4 columns"));
                    }
                    let key = Key::Seconds(SecondsKey {
                        at: field(&fields, 0, number)?,
                    });
                    let event = Event {
                        kind: field(&fields, 1, number)?,
                        tag: field(&fields, 2, number)?,
                        draws: field(&fields, 3, number)?,
                    };
                    (key, event)
                }
                Some(Domain::Days) => {
                    if fields.len() != 6 {
                        return Err(format!("line {number}: expected 6 columns"));
                    }
                    let key = Key::Days(DayKey {
                        day: field(&fields, 0, number)?,
                        phase: field(&fields, 1, number)?,
                        priority: field(&fields, 2, number)?,
                    });
                    let event = Event {
                        kind: field(&fields, 3, number)?,
                        tag: field(&fields, 4, number)?,
                        draws: field(&fields, 5, number)?,
                    };
                    (key, event)
                }
                None => return Err(format!("line {number}: event before domain header")),
            };
            events.push(key_event);
            continue;
        }
        if line == "events:" {
            in_events = true;
        } else if let Some(value) = line.strip_prefix("domain=") {
            domain = Some(match value {
                "seconds" => Domain::Seconds,
                "days" => Domain::Days,
                other => return Err(format!("line {number}: unknown domain `{other}`")),
            });
        } else if let Some(value) = line.strip_prefix("seed=") {
            seed = Some(
                value
                    .parse::<u64>()
                    .map_err(|error| format!("line {number}: {error}"))?,
            );
        } else if let Some(value) = line.strip_prefix("stream=") {
            stream = Some(
                value
                    .parse::<u64>()
                    .map_err(|error| format!("line {number}: {error}"))?,
            );
        } else if !line.contains('=') {
            return Err(format!("line {number}: unexpected header `{line}`"));
        }
    }
    Ok(Fixture {
        domain: domain.ok_or_else(|| "missing domain header".to_string())?,
        seed: seed.ok_or_else(|| "missing seed header".to_string())?,
        stream: stream.ok_or_else(|| "missing stream header".to_string())?,
        events,
    })
}

struct TraceLine {
    key: Key,
    sequence: Sequence,
    kind: u8,
    tag: u64,
    draws: u64,
    value: u64,
}

struct Outcome {
    lines: Vec<TraceLine>,
    rng_state: u64,
    rng_draws: u64,
    canonical: Vec<u8>,
}

/// Slice-local demo derivation. Consumer seed namespaces stay consumer-owned;
/// SIM-01 defines the versioned RNG contract.
fn demo_seed_state(seed: u64, stream: u64) -> u64 {
    seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ stream
}

fn encode_line(
    out: &mut Vec<u8>,
    key: Key,
    sequence: Sequence,
    kind: u8,
    tag: u64,
    draws: u64,
    value: u64,
) {
    match key {
        Key::Seconds(k) => out.extend_from_slice(&k.at.to_le_bytes()),
        Key::Days(k) => {
            out.extend_from_slice(&k.day.to_le_bytes());
            out.push(k.phase);
            out.extend_from_slice(&k.priority.to_le_bytes());
        }
    }
    out.extend_from_slice(&sequence.value().to_le_bytes());
    out.push(kind);
    out.extend_from_slice(&tag.to_le_bytes());
    out.extend_from_slice(&draws.to_le_bytes());
    out.extend_from_slice(&value.to_le_bytes());
}

fn simulate(fixture: &Fixture) -> Outcome {
    let mut queue: EventQueue<Key, Event> = EventQueue::new();
    for &(key, event) in &fixture.events {
        queue
            .schedule(key, event)
            .expect("fixture fits the sequence space");
    }
    let mut rng = Rng::from_raw_state(demo_seed_state(fixture.seed, fixture.stream));
    let mut lines = Vec::new();
    let mut canonical = Vec::new();
    while let Some((key, sequence, event)) = queue.pop() {
        let mut value = 0u64;
        for _ in 0..event.draws {
            value = value.rotate_left(7) ^ rng.next_u64();
        }
        let draws = rng.draws();
        encode_line(
            &mut canonical,
            key,
            sequence,
            event.kind,
            event.tag,
            draws,
            value,
        );
        lines.push(TraceLine {
            key,
            sequence,
            kind: event.kind,
            tag: event.tag,
            draws,
            value,
        });
        if event.kind == 1 {
            let follow_up = Event {
                kind: 2,
                tag: event.tag.wrapping_add(1000),
                draws: 1,
            };
            queue
                .schedule(key, follow_up)
                .expect("fixture fits the sequence space");
        }
    }
    let rng_state = rng.raw_state();
    let rng_draws = rng.draws();
    canonical.extend_from_slice(&rng_state.to_le_bytes());
    canonical.extend_from_slice(&rng_draws.to_le_bytes());
    Outcome {
        lines,
        rng_state,
        rng_draws,
        canonical,
    }
}

fn format_trace_line(line: &TraceLine) -> String {
    let seq = line.sequence.value();
    match line.key {
        Key::Seconds(key) => format!(
            "sec={} seq={seq} kind={} tag={} draws={} value={:016x}",
            key.at, line.kind, line.tag, line.draws, line.value
        ),
        Key::Days(key) => format!(
            "day={} phase={} prio={} seq={seq} kind={} tag={} draws={} value={:016x}",
            key.day, key.phase, key.priority, line.kind, line.tag, line.draws, line.value
        ),
    }
}

fn render(fixture: &Fixture, outcome: &Outcome) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "domain={}", fixture.domain.as_str());
    let _ = writeln!(out, "seed={}", fixture.seed);
    let _ = writeln!(out, "stream={}", fixture.stream);
    let _ = writeln!(out, "trace:");
    for line in &outcome.lines {
        let _ = writeln!(out, "{}", format_trace_line(line));
    }
    let _ = writeln!(out, "rng_state={:016x}", outcome.rng_state);
    let _ = writeln!(out, "rng_draws={}", outcome.rng_draws);
    let _ = writeln!(out, "digest=fnv1a64:{:016x}", fnv1a64(&outcome.canonical));
    out
}

fn bench(fixture: &Fixture, path: &Path) {
    for _ in 0..BENCH_WARMUP {
        black_box(simulate(black_box(fixture)));
    }
    let events = simulate(fixture).lines.len().max(1);
    let repeat = (BENCH_EVENTS_PER_ROUND / events).max(1);
    let mut samples = Vec::with_capacity(BENCH_ROUNDS);
    for _ in 0..BENCH_ROUNDS {
        let start = Instant::now();
        for _ in 0..repeat {
            black_box(simulate(black_box(fixture)));
        }
        samples.push(start.elapsed().as_nanos());
    }
    samples.sort_unstable();
    let median_ns = samples[BENCH_ROUNDS / 2];
    let per_event_ns = median_ns as f64 / (repeat * events) as f64;
    println!(
        "bench: fixture={} events={events} repeat={repeat} rounds={BENCH_ROUNDS} \
         median_ns={median_ns} ns_per_event={per_event_ns:.1} events_per_sec={:.0}",
        path.display(),
        1e9 / per_event_ns
    );
}

fn default_fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/seconds_domain.fixture")
}

fn main() -> ExitCode {
    let mut bench_mode = false;
    let mut path: Option<PathBuf> = None;
    for arg in env::args().skip(1) {
        match arg.as_str() {
            "--bench" => bench_mode = true,
            "--help" | "-h" => {
                println!(
                    "usage: vertical_slice [FIXTURE] [--bench]\n\
                     Runs the SIM-00 seed-to-event-to-canonical-result slice.\n\
                     Default fixture: fixtures/seconds_domain.fixture"
                );
                return ExitCode::SUCCESS;
            }
            other if path.is_none() => path = Some(PathBuf::from(other)),
            other => {
                eprintln!("error: unexpected argument `{other}`");
                return ExitCode::from(2);
            }
        }
    }
    let path = path.unwrap_or_else(default_fixture_path);
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) => {
            eprintln!("error: cannot read {}: {error}", path.display());
            return ExitCode::from(2);
        }
    };
    let fixture = match parse_fixture(&text) {
        Ok(fixture) => fixture,
        Err(error) => {
            eprintln!("error: {}: {error}", path.display());
            return ExitCode::from(2);
        }
    };
    if bench_mode {
        bench(&fixture, &path);
    } else {
        let outcome = simulate(&fixture);
        print!("{}", render(&fixture, &outcome));
    }
    ExitCode::SUCCESS
}
