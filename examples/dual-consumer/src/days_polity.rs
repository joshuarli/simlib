//! Synthetic days-domain polity consumer.
//!
//! A small, independently authored toy polity that adopts `sim-core::rng`'s
//! [`ModuloStreamRng`] convention (consumer-owned version tag, stream
//! identifiers and domain tags) and `sim-core::queue::EventQueue` keyed by
//! `(day, phase, priority)`. All identifiers, constants and rules are
//! synthetic.

use sim_core::queue::{EventQueue, QueueError, QueueSnapshot, Sequence};
use sim_core::rng::{ModuloStreamRng, StreamScheme};
use sim_replay::{ArtifactIdentity, DigestAlgorithm, Identity, ReplayConfig, ReplayConsumer};

use crate::ConsumerError;
use crate::bytes::{Reader, write_i64, write_u8, write_u32, write_u64};

/// Consumer-owned legacy stream scheme version tag (`"POL1"`).
pub const SCHEME_VERSION: u64 = 0x504F_4C31;

/// Base consumer-owned stream identifier for per-day scheduling streams.
pub const STREAM_SCHEDULE_BASE: u64 = 0x504F_0000;

/// Consumer-owned stream identifier for the running event draws.
pub const STREAM_EVENT: u64 = 0x504F_1000;

/// Consumer-owned domain tag for petition forks.
pub const TAG_PETITION: u64 = 0x504F_2001;

/// Consumer-owned domain tag for council forks.
pub const TAG_COUNCIL: u64 = 0x504F_2002;

/// Consumer-owned domain tag for decree forks.
pub const TAG_DECREE: u64 = 0x504F_2003;

/// Default horizon in days for one polity run.
pub const HORIZON_DAYS: u64 = 30;

/// Days advanced between replay checkpoints.
pub const CHECKPOINT_SLICE_DAYS: u64 = 1;

/// Consumer-owned replay identities.
pub const ENGINE_ID: &str = "dual-consumer.days-polity";
/// Consumer-owned ruleset identity.
pub const RULESET_ID: &str = "synthetic-polity-rules-v1";
/// Consumer-owned checkpoint schema identity.
pub const SCHEMA_ID: &str = "days-polity/state/v1";
/// Consumer-owned fidelity profile identity.
pub const PROFILE_ID: &str = "synthetic-reference";

/// Payload header identifying the consumer schema and layout version.
const PAYLOAD_MAGIC: &[u8; 4] = b"POL1";
/// Payload layout version byte.
const PAYLOAD_VERSION: u8 = 1;

/// Consumer-owned day phases ordered by the derived key ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Phase {
    /// Morning petitions.
    Dawn,
    /// Midday council session.
    Court,
    /// Evening decree.
    Dusk,
    /// Reserved night phase (no events scheduled by default).
    Night,
}

impl Phase {
    /// Canonical payload tag for checkpoint encoding.
    const fn tag(self) -> u8 {
        match self {
            Self::Dawn => 1,
            Self::Court => 2,
            Self::Dusk => 3,
            Self::Night => 4,
        }
    }

    /// Decodes a canonical payload tag.
    fn from_tag(tag: u8) -> Result<Self, ConsumerError> {
        match tag {
            1 => Ok(Self::Dawn),
            2 => Ok(Self::Court),
            3 => Ok(Self::Dusk),
            4 => Ok(Self::Night),
            _ => Err(ConsumerError::new("unknown polity phase tag")),
        }
    }
}

/// Consumer-owned event ordering key: day, then phase, then priority.
///
/// Lower priority values order first among events sharing a day and phase;
/// equal keys pop in insertion-ticket order inside the queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct DayKey {
    /// Day number.
    pub day: u64,
    /// Phase within the day.
    pub phase: Phase,
    /// Urgency within the phase (lower pops first).
    pub priority: u8,
}

/// Event kinds scheduled on the polity's day-keyed queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolityEventKind {
    /// Local petition asking for relief from the treasury.
    Petition,
    /// Council session adding cohesion and revenue.
    Council,
    /// Evening decree calming unrest and scheduling the next day.
    Decree,
}

impl PolityEventKind {
    /// Canonical payload tag for checkpoint encoding.
    const fn tag(self) -> u8 {
        match self {
            Self::Petition => 1,
            Self::Council => 2,
            Self::Decree => 3,
        }
    }

    /// Decodes a canonical payload tag.
    fn from_tag(tag: u8) -> Result<Self, ConsumerError> {
        match tag {
            1 => Ok(Self::Petition),
            2 => Ok(Self::Council),
            3 => Ok(Self::Decree),
            _ => Err(ConsumerError::new("unknown polity event tag")),
        }
    }
}

/// Event payload scheduled at a [`DayKey`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolityEvent {
    /// Event kind.
    pub kind: PolityEventKind,
    /// Consumer-owned weight drawn when the day was scheduled.
    pub weight: u32,
}

/// Consumer-owned policy parameters distinguishing the two experiment arms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolityPolicy {
    /// Maximum treasury units released per petition.
    pub relief_cap: u32,
}

impl PolityPolicy {
    /// Baseline policy (one unit of relief per petition).
    pub const CONTROL: Self = Self { relief_cap: 1 };
    /// Intervention policy (two units of relief per petition).
    pub const INTERVENTION: Self = Self { relief_cap: 2 };
}

/// Canonical polity state captured and restored through `sim-replay`.
#[derive(Debug)]
pub struct PolityState {
    /// World seed used to derive per-day schedule streams.
    pub seed: u64,
    /// Clock in whole days.
    pub day: u64,
    /// Cumulative cohesion.
    pub cohesion: i64,
    /// Cumulative unmet petition demand.
    pub unrest: u64,
    /// Treasury balance.
    pub treasury: i64,
    /// Cumulative treasury units spent on relief.
    pub relief_spent: u64,
    /// Actions executed since seeding.
    pub actions: u64,
    /// Active policy.
    pub policy: PolityPolicy,
    /// Running event stream.
    pub rng: ModuloStreamRng,
    /// Pending events keyed by day, phase and priority.
    pub queue: EventQueue<DayKey, PolityEvent>,
}

fn queue_error(_: QueueError) -> ConsumerError {
    ConsumerError::new("polity queue scheduling failed")
}

impl PolityState {
    /// Creates the initial state for `seed` and `policy`.
    ///
    /// Day-zero events are scheduled from a per-day consumer stream. The
    /// running state draws from the event stream; all stream identifiers are
    /// consumer-owned.
    ///
    /// # Errors
    ///
    /// Returns a consumer error if the initial events cannot be scheduled.
    pub fn try_new(seed: u64, policy: PolityPolicy) -> Result<Self, ConsumerError> {
        let scheme = StreamScheme::new(SCHEME_VERSION);
        let mut state = Self {
            seed,
            day: 0,
            cohesion: 0,
            unrest: 0,
            treasury: 0,
            relief_spent: 0,
            actions: 0,
            policy,
            rng: ModuloStreamRng::for_stream(scheme, seed, STREAM_EVENT),
            queue: EventQueue::new(),
        };
        state.schedule_day(0)?;
        Ok(state)
    }

    fn schedule_day(&mut self, day: u64) -> Result<(), ConsumerError> {
        let scheme = StreamScheme::new(SCHEME_VERSION);
        let stream_id = STREAM_SCHEDULE_BASE.wrapping_add(day);
        let mut schedule = ModuloStreamRng::for_stream(scheme, self.seed, stream_id);
        let petition_weight = 1 + u32::try_from(schedule.gen_below(4))
            .map_err(|_| ConsumerError::new("polity weight overflow"))?;
        let council_weight = 1 + u32::try_from(schedule.gen_below(3))
            .map_err(|_| ConsumerError::new("polity weight overflow"))?;
        let decree_weight = 1 + u32::try_from(schedule.gen_below(2))
            .map_err(|_| ConsumerError::new("polity weight overflow"))?;
        self.queue
            .schedule(
                DayKey {
                    day,
                    phase: Phase::Dawn,
                    priority: 10,
                },
                PolityEvent {
                    kind: PolityEventKind::Petition,
                    weight: petition_weight,
                },
            )
            .map_err(queue_error)?;
        self.queue
            .schedule(
                DayKey {
                    day,
                    phase: Phase::Court,
                    priority: 5,
                },
                PolityEvent {
                    kind: PolityEventKind::Council,
                    weight: council_weight,
                },
            )
            .map_err(queue_error)?;
        self.queue
            .schedule(
                DayKey {
                    day,
                    phase: Phase::Dusk,
                    priority: 20,
                },
                PolityEvent {
                    kind: PolityEventKind::Decree,
                    weight: decree_weight,
                },
            )
            .map_err(queue_error)?;
        Ok(())
    }

    /// Advances the polity by `days` whole days.
    ///
    /// Every event keyed strictly before the target day is popped in
    /// ascending `(day, phase, priority, insertion ticket)` order and
    /// executed. The final clock is exactly `self.day + days`.
    ///
    /// # Errors
    ///
    /// Returns a consumer error if scheduling the next day fails.
    pub fn advance_days(&mut self, days: u64) -> Result<(), ConsumerError> {
        let target_day = self
            .day
            .checked_add(days)
            .ok_or(ConsumerError::new("polity day overflow"))?;
        while let Some((key, _ticket, event)) = self.queue.pop_due(|due| due.day < target_day) {
            self.day = self.day.max(key.day);
            self.execute(key, event)?;
            self.actions += 1;
        }
        self.day = self.day.max(target_day);
        Ok(())
    }

    fn execute(&mut self, key: DayKey, event: PolityEvent) -> Result<(), ConsumerError> {
        match event.kind {
            PolityEventKind::Petition => {
                let mut draw = self.rng.fork(TAG_PETITION);
                let _ = self.rng.next_u64();
                let extra = u32::try_from(draw.gen_below(2))
                    .map_err(|_| ConsumerError::new("polity demand overflow"))?;
                let demand = event.weight + extra;
                let relief = demand.min(self.policy.relief_cap);
                let available = u32::try_from(self.treasury.max(0)).unwrap_or(u32::MAX);
                let spent = relief.min(available);
                self.treasury -= i64::from(spent);
                self.relief_spent += u64::from(spent);
                self.unrest += u64::from(demand - spent);
            }
            PolityEventKind::Council => {
                let mut draw = self.rng.fork(TAG_COUNCIL);
                let _ = self.rng.next_u64();
                let shift = u64::from(event.weight) + draw.gen_below(3);
                self.cohesion += i64::try_from(shift)
                    .map_err(|_| ConsumerError::new("polity cohesion overflow"))?;
                let revenue = u64::from(event.weight) + draw.gen_below(2);
                self.treasury += i64::try_from(revenue)
                    .map_err(|_| ConsumerError::new("polity treasury overflow"))?;
            }
            PolityEventKind::Decree => {
                let mut draw = self.rng.fork(TAG_DECREE);
                let _ = self.rng.next_u64();
                if draw.chance(1, 2) {
                    self.unrest = self.unrest.saturating_sub(1);
                }
                let available = u32::try_from(self.treasury.max(0)).unwrap_or(u32::MAX);
                let invested = event.weight.min(available);
                self.treasury -= i64::from(invested);
                let legitimacy = u64::from(event.weight) + u64::from(invested);
                self.cohesion += i64::try_from(legitimacy)
                    .map_err(|_| ConsumerError::new("polity legitimacy overflow"))?;
                let next_day = key
                    .day
                    .checked_add(1)
                    .ok_or(ConsumerError::new("polity day overflow"))?;
                self.schedule_day(next_day)?;
            }
        }
        Ok(())
    }

    /// Encodes the canonical queue snapshot bytes used for pending-work
    /// integrity.
    fn encode_pending(&self) -> Vec<u8> {
        let snapshot = self.queue.snapshot();
        let mut out = Vec::new();
        write_u64(&mut out, snapshot.next_sequence());
        write_u32(
            &mut out,
            u32::try_from(snapshot.entries().len()).unwrap_or(u32::MAX),
        );
        for (key, ticket, event) in snapshot.entries() {
            write_u64(&mut out, key.day);
            write_u8(&mut out, key.phase.tag());
            write_u8(&mut out, key.priority);
            write_u64(&mut out, ticket.value());
            write_u8(&mut out, event.kind.tag());
            write_u32(&mut out, event.weight);
        }
        out
    }

    fn decode_queue(
        reader: &mut Reader<'_>,
    ) -> Result<EventQueue<DayKey, PolityEvent>, ConsumerError> {
        let next_sequence = reader.u64()?;
        let count = reader.u32()?;
        let mut entries: Vec<(DayKey, Sequence, PolityEvent)> = Vec::new();
        for _ in 0..count {
            let day = reader.u64()?;
            let phase = Phase::from_tag(reader.u8()?)?;
            let priority = reader.u8()?;
            let ticket = Sequence::from_value(reader.u64()?);
            let kind = PolityEventKind::from_tag(reader.u8()?)?;
            let weight = reader.u32()?;
            entries.push((
                DayKey {
                    day,
                    phase,
                    priority,
                },
                ticket,
                PolityEvent { kind, weight },
            ));
        }
        EventQueue::restore(QueueSnapshot::new(entries, next_sequence))
            .map_err(|_| ConsumerError::new("invalid polity queue snapshot"))
    }
}

/// Runs the synthetic polity for `horizon_days` from `seed`.
///
/// # Errors
///
/// Returns a consumer error when deterministic scheduling or accounting fails.
pub fn run_polity(
    seed: u64,
    policy: PolityPolicy,
    horizon_days: u64,
) -> Result<PolityState, ConsumerError> {
    let mut state = PolityState::try_new(seed, policy)?;
    state.advance_days(horizon_days)?;
    Ok(state)
}

/// Consumer hooks for polity checkpoints.
#[derive(Debug, Clone, Copy, Default)]
pub struct PolityConsumer;

impl PolityConsumer {
    /// Builds the replay configuration for the polity consumer.
    ///
    /// # Errors
    ///
    /// Returns a consumer error when a static identity fails validation.
    pub fn config(algorithm: DigestAlgorithm) -> Result<ReplayConfig, ConsumerError> {
        let identity = ArtifactIdentity::new(
            Identity::new(ENGINE_ID).map_err(|_| ConsumerError::new("invalid polity identity"))?,
            Identity::new(RULESET_ID).map_err(|_| ConsumerError::new("invalid polity identity"))?,
            Identity::new(SCHEMA_ID).map_err(|_| ConsumerError::new("invalid polity identity"))?,
            Identity::new(PROFILE_ID).map_err(|_| ConsumerError::new("invalid polity identity"))?,
        );
        Ok(ReplayConfig::new(identity, algorithm))
    }
}

impl ReplayConsumer for PolityConsumer {
    type State = PolityState;
    type Error = ConsumerError;

    fn encode_state(&self, state: &Self::State) -> Result<Vec<u8>, Self::Error> {
        let mut out = Vec::new();
        out.extend_from_slice(PAYLOAD_MAGIC);
        write_u8(&mut out, PAYLOAD_VERSION);
        write_u64(&mut out, state.seed);
        write_u64(&mut out, state.day);
        write_i64(&mut out, state.cohesion);
        write_u64(&mut out, state.unrest);
        write_i64(&mut out, state.treasury);
        write_u64(&mut out, state.relief_spent);
        write_u64(&mut out, state.actions);
        write_u32(&mut out, state.policy.relief_cap);
        write_u64(&mut out, state.rng.raw_state());
        write_u64(&mut out, state.rng.draws());
        out.extend_from_slice(&state.encode_pending());
        Ok(out)
    }

    fn decode_state(&self, payload: &[u8]) -> Result<Self::State, Self::Error> {
        let mut reader = Reader::new(payload);
        let magic = reader.take(4)?;
        if magic != PAYLOAD_MAGIC {
            return Err(ConsumerError::new("bad polity payload magic"));
        }
        if reader.u8()? != PAYLOAD_VERSION {
            return Err(ConsumerError::new("unsupported polity payload version"));
        }
        let seed = reader.u64()?;
        let day = reader.u64()?;
        let cohesion = reader.i64()?;
        let unrest = reader.u64()?;
        let treasury = reader.i64()?;
        let relief_spent = reader.u64()?;
        let actions = reader.u64()?;
        let relief_cap = reader.u32()?;
        let raw_state = reader.u64()?;
        let draws = reader.u64()?;
        let queue = PolityState::decode_queue(&mut reader)?;
        if reader.remaining() != 0 {
            return Err(ConsumerError::new("trailing bytes in polity payload"));
        }
        Ok(PolityState {
            seed,
            day,
            cohesion,
            unrest,
            treasury,
            relief_spent,
            actions,
            policy: PolityPolicy { relief_cap },
            rng: ModuloStreamRng::restore(StreamScheme::new(SCHEME_VERSION), raw_state, draws),
            queue,
        })
    }

    fn clock(&self, state: &Self::State) -> u64 {
        state.day
    }

    fn rng_state_bytes(&self, state: &Self::State) -> Vec<u8> {
        let mut out = Vec::new();
        write_u64(&mut out, state.rng.raw_state());
        write_u64(&mut out, state.rng.draws());
        out
    }

    fn pending_work_bytes(&self, state: &Self::State) -> Vec<u8> {
        state.encode_pending()
    }

    fn validate_state(&self, state: &Self::State) -> Result<(), Self::Error> {
        if state.treasury < 0 {
            return Err(ConsumerError::new("negative polity treasury"));
        }
        if state.cohesion < 0 {
            return Err(ConsumerError::new("negative polity cohesion"));
        }
        if state
            .queue
            .iter_canonical()
            .any(|(key, _, _)| key.day < state.day)
        {
            return Err(ConsumerError::new("polity event scheduled before clock"));
        }
        Ok(())
    }
}
