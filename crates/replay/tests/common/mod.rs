//! Shared independently authored synthetic consumer for `sim-replay` tests.
//!
//! The consumer simulates a tiny integer-tick world with an event list,
//! xorshift RNG and score. Its canonical payload and integrity views use
//! fixed-width little-endian encoding. It is test-only synthetic data and
//! independent of any donor project.

#![allow(dead_code)]

use std::cell::Cell;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use sim_replay::{
    ArtifactIdentity, DigestAlgorithm, Envelope, Identity, ReplayConfig, ReplayConsumer,
};

pub const ENGINE: &str = "synthetic-engine";
pub const RULESET: &str = "ruleset-v1";
pub const SCHEMA: &str = "schema-v1";
pub const PROFILE: &str = "profile-native";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConsumerError(pub &'static str);

impl fmt::Display for ConsumerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for ConsumerError {}

pub fn make_identity(engine: &str, ruleset: &str, schema: &str, profile: &str) -> ArtifactIdentity {
    ArtifactIdentity::new(
        Identity::new(engine).expect("valid test engine"),
        Identity::new(ruleset).expect("valid test ruleset"),
        Identity::new(schema).expect("valid test schema"),
        Identity::new(profile).expect("valid test profile"),
    )
}

pub fn native_identity() -> ArtifactIdentity {
    make_identity(ENGINE, RULESET, SCHEMA, PROFILE)
}

pub fn native_config(algorithm: DigestAlgorithm) -> ReplayConfig {
    ReplayConfig::new(native_identity(), algorithm)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingEvent {
    pub due: u64,
    pub seq: u64,
    pub kind: u16,
    pub payload: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimState {
    pub tick: u64,
    pub rng_state: u64,
    pub rng_draws: u64,
    pub score: u64,
    pub next_seq: u64,
    pub pending: Vec<PendingEvent>,
}

pub fn initial_state() -> SimState {
    SimState {
        tick: 0,
        rng_state: 0x0123_4567_89ab_cdef,
        rng_draws: 0,
        score: 0,
        next_seq: 3,
        pending: vec![
            PendingEvent {
                due: 2,
                seq: 0,
                kind: 1,
                payload: 10,
            },
            PendingEvent {
                due: 3,
                seq: 1,
                kind: 2,
                payload: 20,
            },
            PendingEvent {
                due: 5,
                seq: 2,
                kind: 1,
                payload: 30,
            },
        ],
    }
}

fn schedule(state: &mut SimState, event: PendingEvent) {
    let position = state
        .pending
        .partition_point(|existing| (existing.due, existing.seq) < (event.due, event.seq));
    state.pending.insert(position, event);
}

fn next_random(state: &mut SimState) -> u64 {
    let mut value = state.rng_state;
    value ^= value >> 12;
    value ^= value << 25;
    value ^= value >> 27;
    state.rng_state = value;
    state.rng_draws += 1;
    value.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

pub fn run_tick(state: &mut SimState) {
    state.tick += 1;
    while let Some(index) = state
        .pending
        .iter()
        .enumerate()
        .filter(|(_, event)| event.due <= state.tick)
        .min_by_key(|(_, event)| (event.due, event.seq))
        .map(|(index, _)| index)
    {
        let event = state.pending.remove(index);
        let draw = next_random(state);
        state.score = state.score.wrapping_add(draw).wrapping_add(event.payload);
        if event.kind == 1 && state.next_seq < 100_000 {
            let follow = PendingEvent {
                due: state.tick + 2 + (draw % 3),
                seq: state.next_seq,
                kind: if draw & 1 == 0 { 1 } else { 2 },
                payload: (draw ^ event.payload) & 0xffff,
            };
            state.next_seq += 1;
            schedule(state, follow);
        }
    }
    if state.tick.is_multiple_of(2) && state.next_seq < 100_000 {
        let event = PendingEvent {
            due: state.tick + 3,
            seq: state.next_seq,
            kind: 2,
            payload: state.tick.wrapping_mul(17),
        };
        state.next_seq += 1;
        schedule(state, event);
    }
}

pub fn run_ticks(state: &mut SimState, ticks: u64) {
    for _ in 0..ticks {
        run_tick(state);
    }
}

pub fn payload_bytes(state: &SimState) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"SYN1");
    out.extend_from_slice(&state.tick.to_le_bytes());
    out.extend_from_slice(&state.rng_state.to_le_bytes());
    out.extend_from_slice(&state.rng_draws.to_le_bytes());
    out.extend_from_slice(&state.score.to_le_bytes());
    out.extend_from_slice(&state.next_seq.to_le_bytes());
    let count = u32::try_from(state.pending.len()).expect("test pending count fits in u32");
    out.extend_from_slice(&count.to_le_bytes());
    for event in &state.pending {
        out.extend_from_slice(&event.due.to_le_bytes());
        out.extend_from_slice(&event.seq.to_le_bytes());
        out.extend_from_slice(&event.kind.to_le_bytes());
        out.extend_from_slice(&event.payload.to_le_bytes());
    }
    out
}

pub fn rng_bytes(state: &SimState) -> Vec<u8> {
    let mut out = Vec::with_capacity(16);
    out.extend_from_slice(&state.rng_state.to_le_bytes());
    out.extend_from_slice(&state.rng_draws.to_le_bytes());
    out
}

pub fn pending_bytes(state: &SimState) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&state.next_seq.to_le_bytes());
    let count = u32::try_from(state.pending.len()).expect("test pending count fits in u32");
    out.extend_from_slice(&count.to_le_bytes());
    for event in &state.pending {
        out.extend_from_slice(&event.due.to_le_bytes());
        out.extend_from_slice(&event.seq.to_le_bytes());
        out.extend_from_slice(&event.kind.to_le_bytes());
        out.extend_from_slice(&event.payload.to_le_bytes());
    }
    out
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], ConsumerError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(ConsumerError("payload size overflow"))?;
        if end > self.bytes.len() {
            return Err(ConsumerError("truncated consumer payload"));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u16(&mut self) -> Result<u16, ConsumerError> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn u32(&mut self) -> Result<u32, ConsumerError> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn u64(&mut self) -> Result<u64, ConsumerError> {
        let bytes = self.take(8)?;
        let mut array = [0u8; 8];
        array.copy_from_slice(bytes);
        Ok(u64::from_le_bytes(array))
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }
}

pub fn decode_payload(payload: &[u8]) -> Result<SimState, ConsumerError> {
    let mut cursor = Cursor::new(payload);
    if cursor.take(4)? != b"SYN1" {
        return Err(ConsumerError("bad consumer payload magic"));
    }
    let tick = cursor.u64()?;
    let rng_state = cursor.u64()?;
    let rng_draws = cursor.u64()?;
    let score = cursor.u64()?;
    let next_seq = cursor.u64()?;
    let count = usize::try_from(cursor.u32()?).map_err(|_| ConsumerError("bad count"))?;
    if count > cursor.remaining() / 26 {
        return Err(ConsumerError("pending count exceeds payload"));
    }
    let mut pending = Vec::with_capacity(count);
    for _ in 0..count {
        pending.push(PendingEvent {
            due: cursor.u64()?,
            seq: cursor.u64()?,
            kind: cursor.u16()?,
            payload: cursor.u64()?,
        });
    }
    if cursor.remaining() != 0 {
        return Err(ConsumerError("trailing consumer payload bytes"));
    }
    Ok(SimState {
        tick,
        rng_state,
        rng_draws,
        score,
        next_seq,
        pending,
    })
}

pub struct SyntheticConsumer {
    pub decode_calls: Cell<u32>,
    pub fail_validation: bool,
}

impl SyntheticConsumer {
    pub fn new() -> Self {
        Self {
            decode_calls: Cell::new(0),
            fail_validation: false,
        }
    }
}

impl ReplayConsumer for SyntheticConsumer {
    type State = SimState;
    type Error = ConsumerError;

    fn encode_state(&self, state: &SimState) -> Result<Vec<u8>, ConsumerError> {
        Ok(payload_bytes(state))
    }

    fn decode_state(&self, payload: &[u8]) -> Result<SimState, ConsumerError> {
        self.decode_calls.set(self.decode_calls.get() + 1);
        decode_payload(payload)
    }

    fn clock(&self, state: &SimState) -> u64 {
        state.tick
    }

    fn rng_state_bytes(&self, state: &SimState) -> Vec<u8> {
        rng_bytes(state)
    }

    fn pending_work_bytes(&self, state: &SimState) -> Vec<u8> {
        pending_bytes(state)
    }

    fn validate_state(&self, state: &SimState) -> Result<(), ConsumerError> {
        if self.fail_validation {
            return Err(ConsumerError("forced validation failure"));
        }
        if state.rng_state == 0 {
            return Err(ConsumerError("rng state must be nonzero"));
        }
        if state
            .pending
            .windows(2)
            .any(|window| (window[0].due, window[0].seq) > (window[1].due, window[1].seq))
        {
            return Err(ConsumerError("pending work must be sorted"));
        }
        Ok(())
    }
}

pub fn probe_differences(left: &Envelope, right: &Envelope) -> Vec<&'static str> {
    let mut labels = Vec::new();
    let left_state = decode_payload(left.payload()).expect("left test payload decodes");
    let right_state = decode_payload(right.payload()).expect("right test payload decodes");
    if left.clock() != right.clock() || left_state.tick != right_state.tick {
        labels.push("clock");
    }
    if left_state.rng_state != right_state.rng_state
        || left_state.rng_draws != right_state.rng_draws
        || (left.digest_algorithm() == right.digest_algorithm()
            && left.rng_integrity() != right.rng_integrity())
    {
        labels.push("rng");
    }
    if left_state.score != right_state.score {
        labels.push("score");
    }
    if left_state.next_seq != right_state.next_seq
        || left_state.pending != right_state.pending
        || (left.digest_algorithm() == right.digest_algorithm()
            && left.pending_work_integrity() != right.pending_work_integrity())
    {
        labels.push("pending_work");
    }
    labels
}

pub struct TestDir {
    path: PathBuf,
}

impl TestDir {
    pub fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("sim-replay-tests-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create test directory");
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}
