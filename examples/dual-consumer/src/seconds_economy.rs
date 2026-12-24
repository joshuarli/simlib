//! Synthetic seconds-domain economy consumer.
//!
//! A small, independently authored toy economy that adopts `sim-core::rng`'s
//! [`LemireStreamRng`] convention (consumer-owned version tag, stream
//! identifiers and domain tags) and `sim-core::queue::EventQueue` keyed by
//! integer seconds. All identifiers, constants and rules are synthetic.

use sim_core::queue::{EventQueue, QueueError, QueueSnapshot, Sequence};
use sim_core::rng::{LemireStreamRng, StreamScheme};
use sim_replay::{ArtifactIdentity, DigestAlgorithm, Identity, ReplayConfig, ReplayConsumer};

use crate::ConsumerError;
use crate::bytes::{Reader, write_i64, write_u8, write_u32, write_u64};

/// Consumer-owned legacy stream scheme version tag (`"SEC1"`).
pub const SCHEME_VERSION: u64 = 0x5345_4331;

/// Consumer-owned stream identifier for the initial schedule draw.
pub const STREAM_SCHEDULE: u64 = 0x5345_0001;

/// Consumer-owned stream identifier for the running event draws.
pub const STREAM_EVENT: u64 = 0x5345_0002;

/// Consumer-owned domain tag for harvest forks.
pub const TAG_HARVEST: u64 = 0x5345_1001;

/// Consumer-owned domain tag for market forks.
pub const TAG_MARKET: u64 = 0x5345_1002;

/// Default horizon in seconds for one economy run.
pub const HORIZON_SECONDS: u64 = 240;

/// Seconds advanced between replay checkpoints.
pub const CHECKPOINT_SLICE_SECONDS: u64 = 24;

/// Coin spent to import one missing unit of demand.
const IMPORT_COST: i64 = 4;

/// Maximum units imported after a single market event.
const MAX_IMPORT_PER_MARKET: u64 = 2;

/// Consumer-owned replay identities.
pub const ENGINE_ID: &str = "dual-consumer.seconds-economy";
/// Consumer-owned ruleset identity.
pub const RULESET_ID: &str = "synthetic-economy-rules-v1";
/// Consumer-owned checkpoint schema identity.
pub const SCHEMA_ID: &str = "seconds-economy/state/v1";
/// Consumer-owned fidelity profile identity.
pub const PROFILE_ID: &str = "synthetic-reference";

/// Payload header identifying the consumer schema and layout version.
const PAYLOAD_MAGIC: &[u8; 4] = b"SEC1";
/// Payload layout version byte.
const PAYLOAD_VERSION: u8 = 1;

/// Event kinds scheduled on the economy's seconds-keyed queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EconomyEventKind {
    /// Generate goods and schedule the next harvest and market.
    Harvest,
    /// Sell stock into demand and collect levy revenue.
    Market,
}

impl EconomyEventKind {
    /// Canonical payload tag for checkpoint encoding.
    const fn tag(self) -> u8 {
        match self {
            Self::Harvest => 1,
            Self::Market => 2,
        }
    }

    /// Decodes a canonical payload tag.
    fn from_tag(tag: u8) -> Result<Self, ConsumerError> {
        match tag {
            1 => Ok(Self::Harvest),
            2 => Ok(Self::Market),
            _ => Err(ConsumerError::new("unknown economy event tag")),
        }
    }
}

/// Event payload scheduled at an integer-second key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EconomyEvent {
    /// Event kind.
    pub kind: EconomyEventKind,
    /// Demand carried by a market event (unused by harvest events).
    pub demand: u32,
}

/// Consumer-owned policy parameters distinguishing the two experiment arms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EconomyPolicy {
    /// Levy collected from market revenue, in per-mille units.
    pub levy_per_mille: u32,
}

impl EconomyPolicy {
    /// Baseline policy (80 per mille levy).
    pub const CONTROL: Self = Self { levy_per_mille: 80 };
    /// Intervention policy (160 per mille levy funding imports).
    pub const INTERVENTION: Self = Self {
        levy_per_mille: 160,
    };
}

/// Canonical economy state captured and restored through `sim-replay`.
#[derive(Debug)]
pub struct EconomyState {
    /// Clock in whole seconds.
    pub now_seconds: u64,
    /// Goods currently in stock.
    pub stock: i64,
    /// Coin currently in the treasury.
    pub coin: i64,
    /// Cumulative goods produced.
    pub produced: u64,
    /// Cumulative unmet demand units that could not be imported.
    pub shortfall: u64,
    /// Cumulative units imported from the treasury.
    pub imported: u64,
    /// Actions executed since seeding.
    pub actions: u64,
    /// Active policy.
    pub policy: EconomyPolicy,
    /// Running event stream.
    pub rng: LemireStreamRng,
    /// Pending events keyed by integer seconds.
    pub queue: EventQueue<u64, EconomyEvent>,
}

fn queue_error(_: QueueError) -> ConsumerError {
    ConsumerError::new("economy queue scheduling failed")
}

impl EconomyState {
    /// Creates the initial state for `seed` and `policy`.
    ///
    /// The initial schedule delay comes from the consumer's schedule stream
    /// and the running state draws from the event stream; both stream
    /// identifiers are consumer-owned.
    ///
    /// # Errors
    ///
    /// Returns a consumer error if the initial event cannot be scheduled.
    pub fn try_new(seed: u64, policy: EconomyPolicy) -> Result<Self, ConsumerError> {
        let scheme = StreamScheme::new(SCHEME_VERSION);
        let mut schedule = LemireStreamRng::for_stream(scheme, seed, STREAM_SCHEDULE);
        let first_delay = 3 + schedule.below(4);
        let mut queue = EventQueue::new();
        queue
            .schedule(
                first_delay,
                EconomyEvent {
                    kind: EconomyEventKind::Harvest,
                    demand: 0,
                },
            )
            .map_err(queue_error)?;
        Ok(Self {
            now_seconds: 0,
            stock: 0,
            coin: 0,
            produced: 0,
            shortfall: 0,
            imported: 0,
            actions: 0,
            policy,
            rng: LemireStreamRng::for_stream(scheme, seed, STREAM_EVENT),
            queue,
        })
    }

    /// Advances the economy to `target_seconds`.
    ///
    /// Every event whose key is at or before `target_seconds` is popped in
    /// ascending `(key, insertion ticket)` order and executed, advancing the
    /// consumer clock to each event key before execution. The final clock is
    /// exactly `target_seconds`.
    ///
    /// # Errors
    ///
    /// Returns a consumer error if scheduling a follow-up event fails.
    pub fn advance_to(&mut self, target_seconds: u64) -> Result<(), ConsumerError> {
        while let Some((key, _ticket, event)) = self.queue.pop_due(|due| *due <= target_seconds) {
            self.now_seconds = self.now_seconds.max(key);
            self.execute(key, event)?;
            self.actions += 1;
        }
        self.now_seconds = self.now_seconds.max(target_seconds);
        Ok(())
    }

    fn execute(&mut self, key: u64, event: EconomyEvent) -> Result<(), ConsumerError> {
        match event.kind {
            EconomyEventKind::Harvest => {
                let mut draw = self.rng.fork(TAG_HARVEST);
                let _ = self.rng.next_u64();
                let yield_units = 2 + draw.below(5);
                self.stock += i64::try_from(yield_units)
                    .map_err(|_| ConsumerError::new("economy yield exceeds supported range"))?;
                self.produced += yield_units;
                let market_delay = 2 + draw.below(4);
                let demand = 2 + draw.below(4);
                self.queue
                    .schedule(
                        key + market_delay,
                        EconomyEvent {
                            kind: EconomyEventKind::Market,
                            demand: u32::try_from(demand)
                                .map_err(|_| ConsumerError::new("economy demand overflow"))?,
                        },
                    )
                    .map_err(queue_error)?;
                let next_harvest = key + 5 + draw.below(5);
                self.queue
                    .schedule(
                        next_harvest,
                        EconomyEvent {
                            kind: EconomyEventKind::Harvest,
                            demand: 0,
                        },
                    )
                    .map_err(queue_error)?;
            }
            EconomyEventKind::Market => {
                let mut draw = self.rng.fork(TAG_MARKET);
                let _ = self.rng.next_u64();
                let demand = u64::from(event.demand);
                let sold = u64::try_from(self.stock.max(0))
                    .unwrap_or(u64::MAX)
                    .min(demand);
                self.stock -= i64::try_from(sold)
                    .map_err(|_| ConsumerError::new("economy stock accounting overflow"))?;
                let revenue = sold * (3 + draw.below(4));
                let levy = revenue * u64::from(self.policy.levy_per_mille) / 1000;
                self.coin += i64::try_from(levy)
                    .map_err(|_| ConsumerError::new("economy levy accounting overflow"))?;
                let missing = demand - sold;
                let affordable = if self.coin > 0 {
                    u64::try_from(self.coin / IMPORT_COST).unwrap_or(u64::MAX)
                } else {
                    0
                };
                let imported = missing.min(affordable).min(MAX_IMPORT_PER_MARKET);
                if imported > 0 {
                    self.imported += imported;
                    self.shortfall += missing - imported;
                    self.coin -= i64::try_from(imported)
                        .map_err(|_| ConsumerError::new("economy import overflow"))?
                        * IMPORT_COST;
                } else {
                    self.shortfall += missing;
                }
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
            write_u64(&mut out, *key);
            write_u64(&mut out, ticket.value());
            write_u8(&mut out, event.kind.tag());
            write_u32(&mut out, event.demand);
        }
        out
    }

    fn decode_queue(
        reader: &mut Reader<'_>,
    ) -> Result<EventQueue<u64, EconomyEvent>, ConsumerError> {
        let next_sequence = reader.u64()?;
        let count = reader.u32()?;
        let mut entries: Vec<(u64, Sequence, EconomyEvent)> = Vec::new();
        for _ in 0..count {
            let key = reader.u64()?;
            let ticket = Sequence::from_value(reader.u64()?);
            let kind = EconomyEventKind::from_tag(reader.u8()?)?;
            let demand = reader.u32()?;
            entries.push((key, ticket, EconomyEvent { kind, demand }));
        }
        EventQueue::restore(QueueSnapshot::new(entries, next_sequence))
            .map_err(|_| ConsumerError::new("invalid economy queue snapshot"))
    }
}

/// Runs the synthetic economy for `horizon_seconds` from `seed`.
///
/// # Errors
///
/// Returns a consumer error when deterministic scheduling or accounting fails.
pub fn run_economy(
    seed: u64,
    policy: EconomyPolicy,
    horizon_seconds: u64,
) -> Result<EconomyState, ConsumerError> {
    let mut state = EconomyState::try_new(seed, policy)?;
    state.advance_to(horizon_seconds)?;
    Ok(state)
}

/// Consumer hooks for economy checkpoints.
#[derive(Debug, Clone, Copy, Default)]
pub struct EconomyConsumer;

impl EconomyConsumer {
    /// Builds the replay configuration for the economy consumer.
    ///
    /// # Errors
    ///
    /// Returns a consumer error when a static identity fails validation.
    pub fn config(algorithm: DigestAlgorithm) -> Result<ReplayConfig, ConsumerError> {
        let identity = ArtifactIdentity::new(
            Identity::new(ENGINE_ID).map_err(|_| ConsumerError::new("invalid economy identity"))?,
            Identity::new(RULESET_ID)
                .map_err(|_| ConsumerError::new("invalid economy identity"))?,
            Identity::new(SCHEMA_ID).map_err(|_| ConsumerError::new("invalid economy identity"))?,
            Identity::new(PROFILE_ID)
                .map_err(|_| ConsumerError::new("invalid economy identity"))?,
        );
        Ok(ReplayConfig::new(identity, algorithm))
    }
}

impl ReplayConsumer for EconomyConsumer {
    type State = EconomyState;
    type Error = ConsumerError;

    fn encode_state(&self, state: &Self::State) -> Result<Vec<u8>, Self::Error> {
        let mut out = Vec::new();
        out.extend_from_slice(PAYLOAD_MAGIC);
        write_u8(&mut out, PAYLOAD_VERSION);
        write_u64(&mut out, state.now_seconds);
        write_i64(&mut out, state.stock);
        write_i64(&mut out, state.coin);
        write_u64(&mut out, state.produced);
        write_u64(&mut out, state.shortfall);
        write_u64(&mut out, state.imported);
        write_u64(&mut out, state.actions);
        write_u32(&mut out, state.policy.levy_per_mille);
        write_u64(&mut out, state.rng.raw_state());
        write_u64(&mut out, state.rng.draws());
        out.extend_from_slice(&state.encode_pending());
        Ok(out)
    }

    fn decode_state(&self, payload: &[u8]) -> Result<Self::State, Self::Error> {
        let mut reader = Reader::new(payload);
        let magic = reader.take(4)?;
        if magic != PAYLOAD_MAGIC {
            return Err(ConsumerError::new("bad economy payload magic"));
        }
        if reader.u8()? != PAYLOAD_VERSION {
            return Err(ConsumerError::new("unsupported economy payload version"));
        }
        let now_seconds = reader.u64()?;
        let stock = reader.i64()?;
        let coin = reader.i64()?;
        let produced = reader.u64()?;
        let shortfall = reader.u64()?;
        let imported = reader.u64()?;
        let actions = reader.u64()?;
        let levy_per_mille = reader.u32()?;
        let raw_state = reader.u64()?;
        let draws = reader.u64()?;
        let queue = EconomyState::decode_queue(&mut reader)?;
        if reader.remaining() != 0 {
            return Err(ConsumerError::new("trailing bytes in economy payload"));
        }
        Ok(EconomyState {
            now_seconds,
            stock,
            coin,
            produced,
            shortfall,
            imported,
            actions,
            policy: EconomyPolicy { levy_per_mille },
            rng: LemireStreamRng::restore(StreamScheme::new(SCHEME_VERSION), raw_state, draws),
            queue,
        })
    }

    fn clock(&self, state: &Self::State) -> u64 {
        state.now_seconds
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
        if state.stock < 0 {
            return Err(ConsumerError::new("negative economy stock"));
        }
        if state.coin < 0 {
            return Err(ConsumerError::new("negative economy treasury"));
        }
        if state
            .queue
            .iter_canonical()
            .any(|(key, _, _)| *key <= state.now_seconds)
        {
            return Err(ConsumerError::new(
                "economy event scheduled at or before clock",
            ));
        }
        Ok(())
    }
}
