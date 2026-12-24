//! Deterministic synthetic spatial grid model.
//!
//! A fixed 16x16 grid of canopy tiles evolves over ticks. Weather and fire
//! are scheduled ahead into a `sim-core` [`EventQueue`] ordered by
//! `(tick, phase)` plus insertion ticket; live canopies are held in a
//! `sim-core` [`Arena`] with a zero generation limit, so a burned tile's
//! handle is retired permanently and can never address a later occupant.
//! Every random draw comes from a `sim-core` SplitMix64 stream and the state
//! has a canonical little-endian encoding.
//!
//! The model is synthetic and independently authored for this example. Its
//! numbers are chosen only to make fire outcomes and event workload vary
//! deterministically across fixed seeds.

use std::fmt;

use sim_core::ids::{Arena, ArenaError, GenerationalId};
use sim_core::queue::{EventQueue, PastPolicy, QueueSnapshot, Sequence};
use sim_core::rng::{Rng, mix64};

/// Grid width in tiles.
pub const WIDTH: usize = 16;

/// Grid height in tiles.
pub const HEIGHT: usize = 16;

/// Total number of tiles in the grid.
pub const TILE_COUNT: usize = WIDTH * HEIGHT;

/// Default schedule horizon in ticks.
pub const DEFAULT_TICKS: u32 = 48;

/// Canonical state encoding version.
pub const STATE_VERSION: u8 = 1;

/// Consumer-owned seed domain tag mixed with the caller seed.
pub const SEED_DOMAIN: u64 = 0x5350_4154_4941_4C31;

/// Maximum tile moisture.
pub const MAX_MOISTURE: u16 = 200;

/// Maximum tile fuel.
pub const MAX_FUEL: u16 = 120;

/// Ticks between scheduling a rain event and processing it.
pub const RAIN_LEAD_TICKS: u32 = 2;

/// Ticks between scheduling an ignition event and processing it.
pub const IGNITE_LEAD_TICKS: u32 = 1;

/// Ticks between scheduling a spread event and processing it.
pub const SPREAD_LEAD_TICKS: u32 = 1;

/// Ticks at which the initial synthetic ignitions are scheduled.
pub const INITIAL_IGNITION_TICKS: [u32; 2] = [2, 6];

/// Minimum water carried by a rain event.
pub const RAIN_WATER_MIN: u16 = 12;

/// Number of water amounts above the minimum a rain event may carry.
pub const RAIN_WATER_SPAN: u64 = 9;

/// Lightning strikes occur when one bounded draw in this range is zero.
pub const LIGHTNING_ODDS: u64 = 6;

/// Wet tiles above this moisture do not ignite from lightning.
pub const IGNITION_MOISTURE_MAX: u16 = 110;

/// Wet tiles above this moisture do not ignite from spread.
pub const SPREAD_MOISTURE_MAX: u16 = 55;

/// Ticks a tile burns before its canopy is removed.
pub const BURN_DURATION_TICKS: u8 = 3;

/// Fuel lost by a burning tile each tick.
pub const BURN_FUEL_LOSS: u16 = 6;

/// Moisture lost by every non-burning tile each tick.
pub const EVAPORATION_PER_TICK: u16 = 1;

/// Extra moisture lost by a burning tile each tick.
pub const BURN_MOISTURE_LOSS: u16 = 2;

/// Event phase for scheduled rain.
pub const PHASE_RAIN: u8 = 0;

/// Event phase for scheduled lightning ignition.
pub const PHASE_IGNITE: u8 = 1;

/// Event phase for scheduled fire spread.
pub const PHASE_SPREAD: u8 = 2;

/// Upper bound on pending queue entries accepted by decoding.
pub const MAX_PENDING_EVENTS: usize = 4_096;

/// Failure of a spatial model encode, decode, validation or step operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelError {
    message: String,
}

impl ModelError {
    /// Creates an error with a concrete diagnostic message.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Returns the diagnostic message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for ModelError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for ModelError {}

impl From<ArenaError> for ModelError {
    fn from(error: ArenaError) -> Self {
        Self::new(format!("arena operation failed: {error}"))
    }
}

/// Weather policy arm for the spatial scenario.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeatherPolicy {
    /// No scheduled rain; only lightning and fire spread.
    Baseline,
    /// Scheduled rain bursts in addition to lightning and fire spread.
    Rain,
}

impl WeatherPolicy {
    /// Stable lowercase policy identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Rain => "rain",
        }
    }

    /// Parses a policy identifier.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "baseline" => Some(Self::Baseline),
            "rain" => Some(Self::Rain),
            _ => None,
        }
    }

    const fn tag(self) -> u8 {
        match self {
            Self::Baseline => 0,
            Self::Rain => 1,
        }
    }

    fn from_tag(tag: u8) -> Result<Self, ModelError> {
        match tag {
            0 => Ok(Self::Baseline),
            1 => Ok(Self::Rain),
            other => Err(ModelError::new(format!(
                "unknown weather policy tag {other}"
            ))),
        }
    }
}

/// Live tree canopy occupying one tile slot in the arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Canopy {
    /// Tile occupied by this canopy.
    pub tile: u16,
}

/// One tile's deterministic state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tile {
    /// Current moisture in `0..=MAX_MOISTURE`.
    pub moisture: u16,
    /// Remaining fuel in `0..=MAX_FUEL`; burned tiles have zero fuel.
    pub fuel: u16,
    /// Whether the tile is currently burning.
    pub burning: bool,
    /// Ticks burned so far while burning.
    pub burn_ticks: u8,
}

/// Ordering key for scheduled events: tick first, then phase, then insertion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct EventKey {
    /// Tick at which the event becomes due.
    pub tick: u32,
    /// Phase within the tick; lower phases run first.
    pub phase: u8,
}

/// Scheduled spatial event payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    /// Rain adds water to a tile's moisture.
    Rain {
        /// Target tile.
        tile: u16,
        /// Water added, bounded by `MAX_MOISTURE`.
        water: u16,
    },
    /// Lightning attempts to ignite a tile.
    Ignite {
        /// Target tile.
        tile: u16,
    },
    /// Fire attempts to spread from one tile to an adjacent tile.
    Spread {
        /// Burning source tile.
        from: u16,
        /// Adjacent target tile.
        to: u16,
    },
}

impl Event {
    /// Returns the phase required for this event kind.
    #[must_use]
    pub const fn phase(self) -> u8 {
        match self {
            Self::Rain { .. } => PHASE_RAIN,
            Self::Ignite { .. } => PHASE_IGNITE,
            Self::Spread { .. } => PHASE_SPREAD,
        }
    }
}

/// Complete authoritative spatial grid state.
///
/// The canopy arena and event queue are not `Clone`; use
/// [`encode_state`]/[`decode_state`] or replay capture/restore to copy state.
#[derive(Debug)]
pub struct GridState {
    /// Number of completed ticks; also the replay clock.
    pub tick: u32,
    /// Weather policy arm encoded into the state.
    pub policy: WeatherPolicy,
    /// Row-major tiles, length [`TILE_COUNT`].
    pub tiles: Vec<Tile>,
    /// Live canopies indexed by tile; removed slots retire permanently.
    pub canopies: Arena<Canopy>,
    /// Pending scheduled events.
    pub queue: EventQueue<EventKey, Event>,
    /// Deterministic SplitMix64 stream.
    pub rng: Rng,
}

/// Deterministic counters of work performed by a run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WorkCounters {
    /// Ticks advanced.
    pub ticks: u32,
    /// Events accepted into the queue.
    pub events_scheduled: u64,
    /// Events popped and processed.
    pub events_popped: u64,
    /// Tile progression updates performed (one per tile per tick).
    pub tile_steps: u64,
    /// Spread events checked.
    pub spread_checks: u64,
    /// Lightning ignition events attempted.
    pub ignite_attempts: u64,
    /// Successful ignitions.
    pub ignitions: u64,
    /// Rain events processed.
    pub rain_events: u64,
    /// Canopies removed after burning.
    pub canopies_removed: u64,
}

/// Deterministic outcome digest of a completed run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Outcome {
    /// Tiles whose canopy was removed by fire.
    pub burned_tiles: u32,
    /// Tiles whose canopy is still alive.
    pub healthy_tiles: u32,
    /// Tiles burning at the final tick.
    pub burning_tiles: u32,
    /// Total successful ignitions over the run.
    pub ignitions: u32,
    /// Total rain events over the run.
    pub rain_events: u32,
    /// Total events processed over the run.
    pub events_processed: u32,
}

/// Result of running one seed and policy for a fixed number of ticks.
#[derive(Debug)]
pub struct RunResult {
    /// Final state.
    pub state: GridState,
    /// Deterministic work counters.
    pub counters: WorkCounters,
    /// Derived outcome.
    pub outcome: Outcome,
}

/// Returns the generational handle for a tile's canonical canopy slot.
///
/// Because the canopy arena uses a zero generation limit, every handle is
/// issued at generation 0 and a removed slot retires permanently.
#[must_use]
pub const fn canopy_handle(tile: u16) -> GenerationalId<Canopy> {
    GenerationalId::from_raw(tile as u32, 0)
}

/// Returns the valid adjacent tiles of `tile` in canonical order: up, down,
/// left, right.
#[must_use]
pub fn neighbors(tile: u16) -> Vec<u16> {
    let index = usize::from(tile);
    if index >= TILE_COUNT {
        return Vec::new();
    }
    let row = index / WIDTH;
    let column = index % WIDTH;
    let mut out = Vec::with_capacity(4);
    if row > 0 {
        out.push((index - WIDTH) as u16);
    }
    if row + 1 < HEIGHT {
        out.push((index + WIDTH) as u16);
    }
    if column > 0 {
        out.push((index - 1) as u16);
    }
    if column + 1 < WIDTH {
        out.push((index + 1) as u16);
    }
    out
}

/// Whether `to` is an adjacent tile of `from`.
#[must_use]
pub fn is_adjacent(from: u16, to: u16) -> bool {
    neighbors(from).contains(&to)
}

fn bounded_u16(rng: &mut Rng, bound: u64) -> Result<u16, ModelError> {
    let value = rng
        .bounded_u64(bound)
        .map_err(|error| ModelError::new(format!("bounded draw failed: {error}")))?;
    u16::try_from(value).map_err(|_| ModelError::new("bounded draw overflowed u16"))
}

/// Builds the deterministic initial state for `seed` and `policy`.
///
/// # Errors
///
/// Returns [`ModelError`] if initialization invariants fail.
pub fn initial_state(seed: u64, policy: WeatherPolicy) -> Result<GridState, ModelError> {
    let mut rng = Rng::from_raw_state(mix64(seed ^ SEED_DOMAIN));
    let mut tiles = Vec::with_capacity(TILE_COUNT);
    for _ in 0..TILE_COUNT {
        let moisture = 30 + bounded_u16(&mut rng, 71)?;
        let fuel = 30 + bounded_u16(&mut rng, 71)?;
        tiles.push(Tile {
            moisture,
            fuel,
            burning: false,
            burn_ticks: 0,
        });
    }
    let mut canopies = Arena::with_generation_limit(0);
    for index in 0..TILE_COUNT {
        let tile =
            u16::try_from(index).map_err(|_| ModelError::new("tile index overflowed u16"))?;
        let issued = canopies.insert(Canopy { tile })?;
        if issued != canopy_handle(tile) {
            return Err(ModelError::new("initial canopy handle mismatch"));
        }
    }
    let mut queue = EventQueue::new();
    for &tick in &INITIAL_IGNITION_TICKS {
        let tile = bounded_u16(&mut rng, TILE_COUNT as u64)?;
        queue
            .schedule(
                EventKey {
                    tick,
                    phase: PHASE_IGNITE,
                },
                Event::Ignite { tile },
            )
            .map_err(|error| {
                ModelError::new(format!("initial event schedule failed: {error:?}"))
            })?;
    }
    let state = GridState {
        tick: 0,
        policy,
        tiles,
        canopies,
        queue,
        rng,
    };
    validate_state(&state)?;
    Ok(state)
}

/// Schedules an event into the queue under the explicit reject-past policy.
///
/// # Errors
///
/// Returns [`ModelError`] when the key is in the past or the sequence space is
/// exhausted.
pub fn schedule_event(
    state: &mut GridState,
    counters: &mut WorkCounters,
    key: EventKey,
    event: Event,
) -> Result<(), ModelError> {
    let now = EventKey {
        tick: state.tick,
        phase: PHASE_SPREAD,
    };
    state
        .queue
        .schedule_checked(key, event, &now, PastPolicy::Reject)
        .map_err(|error| ModelError::new(format!("event schedule rejected: {error:?}")))?;
    counters.events_scheduled += 1;
    Ok(())
}

/// Attempts to ignite `tile` if its canopy is live, it is not burning and its
/// moisture is at most `moisture_limit`.
///
/// Returns whether the tile ignited.
///
/// # Errors
///
/// Returns [`ModelError`] when the tile index is out of range or a spread
/// event cannot be scheduled.
pub fn try_ignite(
    state: &mut GridState,
    counters: &mut WorkCounters,
    tile: u16,
    moisture_limit: u16,
) -> Result<bool, ModelError> {
    let index = usize::from(tile);
    if index >= TILE_COUNT {
        return Err(ModelError::new("ignite tile out of range"));
    }
    if state.canopies.get(canopy_handle(tile)).is_none() {
        return Ok(false);
    }
    let tile_state = state.tiles[index];
    if tile_state.burning || tile_state.fuel == 0 || tile_state.moisture > moisture_limit {
        return Ok(false);
    }
    state.tiles[index].burning = true;
    state.tiles[index].burn_ticks = 0;
    counters.ignitions += 1;
    let spread_tick = state
        .tick
        .checked_add(SPREAD_LEAD_TICKS)
        .ok_or_else(|| ModelError::new("spread tick overflow"))?;
    let key = EventKey {
        tick: spread_tick,
        phase: PHASE_SPREAD,
    };
    for target in neighbors(tile) {
        schedule_event(
            state,
            counters,
            key,
            Event::Spread {
                from: tile,
                to: target,
            },
        )?;
    }
    Ok(true)
}

/// Advances the grid by one tick: schedules weather and lightning, drains due
/// events in queue order, then progresses burning and non-burning tiles in
/// canonical index order.
///
/// # Errors
///
/// Returns [`ModelError`] on overflow, invalid events or failed canopy
/// removal.
pub fn step(state: &mut GridState, counters: &mut WorkCounters) -> Result<(), ModelError> {
    let tick = state
        .tick
        .checked_add(1)
        .ok_or_else(|| ModelError::new("tick overflow"))?;
    state.tick = tick;
    counters.ticks = counters.ticks.saturating_add(1);

    if state.policy == WeatherPolicy::Rain {
        for _ in 0..2 {
            let tile = bounded_u16(&mut state.rng, TILE_COUNT as u64)?;
            let water = RAIN_WATER_MIN + bounded_u16(&mut state.rng, RAIN_WATER_SPAN)?;
            let rain_tick = tick
                .checked_add(RAIN_LEAD_TICKS)
                .ok_or_else(|| ModelError::new("rain tick overflow"))?;
            let key = EventKey {
                tick: rain_tick,
                phase: PHASE_RAIN,
            };
            schedule_event(state, counters, key, Event::Rain { tile, water })?;
        }
    }

    let strike = state
        .rng
        .bounded_u64(LIGHTNING_ODDS)
        .map_err(|error| ModelError::new(format!("lightning draw failed: {error}")))?;
    if strike == 0 {
        let tile = bounded_u16(&mut state.rng, TILE_COUNT as u64)?;
        let ignite_tick = tick
            .checked_add(IGNITE_LEAD_TICKS)
            .ok_or_else(|| ModelError::new("ignite tick overflow"))?;
        let key = EventKey {
            tick: ignite_tick,
            phase: PHASE_IGNITE,
        };
        schedule_event(state, counters, key, Event::Ignite { tile })?;
    }

    while let Some((_key, _sequence, event)) = state.queue.pop_due(|key| key.tick <= tick) {
        counters.events_popped += 1;
        match event {
            Event::Rain { tile, water } => {
                counters.rain_events += 1;
                let index = usize::from(tile);
                if index >= TILE_COUNT {
                    return Err(ModelError::new("rain event tile out of range"));
                }
                let tile_state = &mut state.tiles[index];
                tile_state.moisture = tile_state.moisture.saturating_add(water).min(MAX_MOISTURE);
            }
            Event::Ignite { tile } => {
                counters.ignite_attempts += 1;
                let _ = try_ignite(state, counters, tile, IGNITION_MOISTURE_MAX)?;
            }
            Event::Spread { from, to } => {
                counters.spread_checks += 1;
                if !is_adjacent(from, to) {
                    return Err(ModelError::new("spread event between non-adjacent tiles"));
                }
                let _ = try_ignite(state, counters, to, SPREAD_MOISTURE_MAX)?;
            }
        }
    }

    for index in 0..TILE_COUNT {
        counters.tile_steps += 1;
        let tile_state = state.tiles[index];
        if tile_state.burning {
            let next_ticks = tile_state.burn_ticks.saturating_add(1);
            let moisture = tile_state.moisture.saturating_sub(BURN_MOISTURE_LOSS);
            let fuel = tile_state.fuel.saturating_sub(BURN_FUEL_LOSS);
            if next_ticks >= BURN_DURATION_TICKS || fuel == 0 {
                let tile = u16::try_from(index)
                    .map_err(|_| ModelError::new("tile index overflowed u16"))?;
                state.canopies.remove(canopy_handle(tile))?;
                counters.canopies_removed += 1;
                state.tiles[index] = Tile {
                    moisture,
                    fuel: 0,
                    burning: false,
                    burn_ticks: 0,
                };
            } else {
                state.tiles[index] = Tile {
                    moisture,
                    fuel,
                    burning: true,
                    burn_ticks: next_ticks,
                };
            }
        } else {
            state.tiles[index].moisture = tile_state.moisture.saturating_sub(EVAPORATION_PER_TICK);
            state.tiles[index].burn_ticks = 0;
        }
    }
    Ok(())
}

/// Derives the outcome summary from a final state and its work counters.
///
/// # Errors
///
/// Returns [`ModelError`] if a counter does not fit in `u32`.
pub fn outcome(state: &GridState, counters: &WorkCounters) -> Result<Outcome, ModelError> {
    let healthy = u32::try_from(state.canopies.len())
        .map_err(|_| ModelError::new("healthy tile count overflow"))?;
    let total = u32::try_from(TILE_COUNT).map_err(|_| ModelError::new("tile count overflow"))?;
    let burning = u32::try_from(state.tiles.iter().filter(|tile| tile.burning).count())
        .map_err(|_| ModelError::new("burning tile count overflow"))?;
    Ok(Outcome {
        burned_tiles: total.saturating_sub(healthy),
        healthy_tiles: healthy,
        burning_tiles: burning,
        ignitions: u32::try_from(counters.ignitions).unwrap_or(u32::MAX),
        rain_events: u32::try_from(counters.rain_events).unwrap_or(u32::MAX),
        events_processed: u32::try_from(counters.events_popped).unwrap_or(u32::MAX),
    })
}

/// Runs `seed` under `policy` for `ticks` ticks.
///
/// # Errors
///
/// Returns [`ModelError`] if initialization, stepping or outcome derivation
/// fails.
pub fn run(seed: u64, policy: WeatherPolicy, ticks: u32) -> Result<RunResult, ModelError> {
    let mut state = initial_state(seed, policy)?;
    let mut counters = WorkCounters::default();
    for _ in 0..ticks {
        step(&mut state, &mut counters)?;
    }
    let outcome = outcome(&state, &counters)?;
    Ok(RunResult {
        state,
        counters,
        outcome,
    })
}

/// Perturbs the first live non-burning canopy's fuel deterministically.
///
/// Used by the first-divergence demonstration and replay tests. The state
/// remains valid after the perturbation.
///
/// # Errors
///
/// Returns [`ModelError`] when no live non-burning canopy exists or validation
/// fails.
pub fn perturb_state(state: &mut GridState) -> Result<(), ModelError> {
    for index in 0..TILE_COUNT {
        let tile =
            u16::try_from(index).map_err(|_| ModelError::new("tile index overflowed u16"))?;
        if state.canopies.get(canopy_handle(tile)).is_none() || state.tiles[index].burning {
            continue;
        }
        let fuel = state.tiles[index].fuel;
        let changed = if fuel > 5 { fuel - 5 } else { fuel + 5 };
        if changed == 0 || changed > MAX_FUEL {
            continue;
        }
        state.tiles[index].fuel = changed;
        validate_state(state)?;
        return Ok(());
    }
    Err(ModelError::new("no live canopy available for perturbation"))
}

/// Validates all state invariants, failing closed on any violation.
///
/// # Errors
///
/// Returns [`ModelError`] describing the first violated invariant.
pub fn validate_state(state: &GridState) -> Result<(), ModelError> {
    if state.tiles.len() != TILE_COUNT {
        return Err(ModelError::new("grid tile count mismatch"));
    }
    if state.canopies.generation_limit() != 0 {
        return Err(ModelError::new("canopy arena must retire removed slots"));
    }
    if state.canopies.slot_count() != TILE_COUNT {
        return Err(ModelError::new("canopy slot count mismatch"));
    }
    let mut burned = 0usize;
    for (index, tile) in state.tiles.iter().enumerate() {
        if tile.moisture > MAX_MOISTURE {
            return Err(ModelError::new("tile moisture out of range"));
        }
        if tile.fuel > MAX_FUEL {
            return Err(ModelError::new("tile fuel out of range"));
        }
        if tile.burn_ticks > BURN_DURATION_TICKS {
            return Err(ModelError::new("tile burn counter out of range"));
        }
        if tile.burning && tile.burn_ticks >= BURN_DURATION_TICKS {
            return Err(ModelError::new("burning tile exhausted its burn counter"));
        }
        if !tile.burning && tile.burn_ticks != 0 {
            return Err(ModelError::new("non-burning tile has a burn counter"));
        }
        let tile_index =
            u16::try_from(index).map_err(|_| ModelError::new("tile index overflowed u16"))?;
        match state.canopies.get(canopy_handle(tile_index)) {
            Some(canopy) => {
                if canopy.tile != tile_index {
                    return Err(ModelError::new("canopy tile mismatch"));
                }
                if tile.fuel == 0 {
                    return Err(ModelError::new("live canopy has no fuel"));
                }
            }
            None => {
                burned += 1;
                if tile.burning {
                    return Err(ModelError::new("burning tile has no canopy"));
                }
                if tile.fuel != 0 {
                    return Err(ModelError::new("burned tile retains fuel"));
                }
            }
        }
    }
    if state.canopies.len() + burned != TILE_COUNT {
        return Err(ModelError::new("canopy count mismatch"));
    }
    for (key, _sequence, event) in state.queue.iter_canonical() {
        if key.tick <= state.tick {
            return Err(ModelError::new("pending event is not in the future"));
        }
        if key.phase != event.phase() {
            return Err(ModelError::new("pending event phase mismatch"));
        }
        match *event {
            Event::Rain { tile, water } => {
                if usize::from(tile) >= TILE_COUNT {
                    return Err(ModelError::new("pending rain tile out of range"));
                }
                if water == 0 || water > MAX_MOISTURE {
                    return Err(ModelError::new("pending rain water out of range"));
                }
            }
            Event::Ignite { tile } => {
                if usize::from(tile) >= TILE_COUNT {
                    return Err(ModelError::new("pending ignite tile out of range"));
                }
            }
            Event::Spread { from, to } => {
                if usize::from(from) >= TILE_COUNT || usize::from(to) >= TILE_COUNT {
                    return Err(ModelError::new("pending spread tile out of range"));
                }
                if !is_adjacent(from, to) {
                    return Err(ModelError::new("pending spread is not adjacent"));
                }
            }
        }
    }
    Ok(())
}

fn push_event(out: &mut Vec<u8>, event: Event) {
    match event {
        Event::Rain { tile, water } => {
            out.push(0);
            out.extend_from_slice(&tile.to_le_bytes());
            out.extend_from_slice(&water.to_le_bytes());
        }
        Event::Ignite { tile } => {
            out.push(1);
            out.extend_from_slice(&tile.to_le_bytes());
        }
        Event::Spread { from, to } => {
            out.push(2);
            out.extend_from_slice(&from.to_le_bytes());
            out.extend_from_slice(&to.to_le_bytes());
        }
    }
}

/// Canonical encoding of the pending queue and its next ticket.
///
/// Shared by the state payload and the replay pending-work integrity view.
#[must_use]
pub(crate) fn encode_pending(queue: &EventQueue<EventKey, Event>) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&queue.next_sequence().to_le_bytes());
    let entries: Vec<(EventKey, Sequence, Event)> = queue
        .iter_canonical()
        .map(|(key, sequence, event)| (*key, sequence, *event))
        .collect();
    out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    for (key, sequence, event) in entries {
        out.extend_from_slice(&key.tick.to_le_bytes());
        out.push(key.phase);
        out.extend_from_slice(&sequence.value().to_le_bytes());
        push_event(&mut out, event);
    }
    out
}

struct Reader<'a> {
    bytes: &'a [u8],
    cursor: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, cursor: 0 }
    }

    fn take(&mut self, count: usize, what: &str) -> Result<&'a [u8], ModelError> {
        let end = self
            .cursor
            .checked_add(count)
            .ok_or_else(|| ModelError::new("state cursor overflow"))?;
        let slice = self
            .bytes
            .get(self.cursor..end)
            .ok_or_else(|| ModelError::new(format!("truncated state field: {what}")))?;
        self.cursor = end;
        Ok(slice)
    }

    fn u8(&mut self, what: &str) -> Result<u8, ModelError> {
        Ok(self.take(1, what)?[0])
    }

    fn u16(&mut self, what: &str) -> Result<u16, ModelError> {
        let bytes = self.take(2, what)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn u32(&mut self, what: &str) -> Result<u32, ModelError> {
        let bytes = self.take(4, what)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn u64(&mut self, what: &str) -> Result<u64, ModelError> {
        let bytes = self.take(8, what)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    fn finish(&self) -> Result<(), ModelError> {
        if self.cursor == self.bytes.len() {
            Ok(())
        } else {
            Err(ModelError::new("trailing bytes in state payload"))
        }
    }
}

fn decode_event(reader: &mut Reader<'_>) -> Result<Event, ModelError> {
    match reader.u8("event_tag")? {
        0 => Ok(Event::Rain {
            tile: reader.u16("rain_tile")?,
            water: reader.u16("rain_water")?,
        }),
        1 => Ok(Event::Ignite {
            tile: reader.u16("ignite_tile")?,
        }),
        2 => Ok(Event::Spread {
            from: reader.u16("spread_from")?,
            to: reader.u16("spread_to")?,
        }),
        other => Err(ModelError::new(format!("unknown event tag {other}"))),
    }
}

/// Encodes `state` into canonical little-endian bytes.
///
/// # Errors
///
/// Returns [`ModelError`] when the state violates an invariant.
pub fn encode_state(state: &GridState) -> Result<Vec<u8>, ModelError> {
    validate_state(state)?;
    let mut out = Vec::new();
    out.push(STATE_VERSION);
    out.push(state.policy.tag());
    out.extend_from_slice(&state.tick.to_le_bytes());
    out.extend_from_slice(&state.rng.raw_state().to_le_bytes());
    out.extend_from_slice(&state.rng.draws().to_le_bytes());
    let slot_count = u32::try_from(state.canopies.slot_count())
        .map_err(|_| ModelError::new("canopy slot count overflow"))?;
    out.extend_from_slice(&slot_count.to_le_bytes());
    for index in 0..state.canopies.slot_count() {
        let tile = u16::try_from(index)
            .map_err(|_| ModelError::new("canopy slot index overflowed u16"))?;
        match state.canopies.get(canopy_handle(tile)) {
            Some(canopy) => {
                out.push(1);
                out.extend_from_slice(&canopy.tile.to_le_bytes());
            }
            None => out.push(0),
        }
    }
    for tile in &state.tiles {
        out.extend_from_slice(&tile.moisture.to_le_bytes());
        out.extend_from_slice(&tile.fuel.to_le_bytes());
        out.push(u8::from(tile.burning));
        out.push(tile.burn_ticks);
    }
    out.extend_from_slice(&encode_pending(&state.queue));
    Ok(out)
}

/// Decodes canonical state bytes, validating every field and restoring the
/// exact queue and canopy arena state.
///
/// # Errors
///
/// Returns [`ModelError`] on truncation, trailing bytes, unknown tags,
/// out-of-range fields or violated invariants.
pub fn decode_state(bytes: &[u8]) -> Result<GridState, ModelError> {
    let mut reader = Reader::new(bytes);
    let version = reader.u8("version")?;
    if version != STATE_VERSION {
        return Err(ModelError::new(format!(
            "unsupported spatial state version {version}"
        )));
    }
    let policy = WeatherPolicy::from_tag(reader.u8("policy")?)?;
    let tick = reader.u32("tick")?;
    let raw_state = reader.u64("rng_state")?;
    let draws = reader.u64("rng_draws")?;
    let rng = Rng::restore(raw_state, draws);
    let slot_count = usize::try_from(reader.u32("canopy_slot_count")?)
        .map_err(|_| ModelError::new("canopy slot count overflow"))?;
    if slot_count != TILE_COUNT {
        return Err(ModelError::new("canopy slot count does not match grid"));
    }
    let mut canopies = Arena::with_generation_limit(0);
    for index in 0..slot_count {
        let tile = u16::try_from(index)
            .map_err(|_| ModelError::new("canopy slot index overflowed u16"))?;
        let expected = canopy_handle(tile);
        match reader.u8("canopy_tag")? {
            1 => {
                let stored = reader.u16("canopy_tile")?;
                if stored != tile {
                    return Err(ModelError::new("canopy tile does not match slot"));
                }
                let issued = canopies.insert(Canopy { tile })?;
                if issued != expected {
                    return Err(ModelError::new("restored canopy handle mismatch"));
                }
            }
            0 => {
                let issued = canopies.insert(Canopy { tile })?;
                if issued != expected {
                    return Err(ModelError::new("restored retired canopy handle mismatch"));
                }
                canopies.remove(issued)?;
            }
            other => {
                return Err(ModelError::new(format!("unknown canopy tag {other}")));
            }
        }
    }
    let mut tiles = Vec::with_capacity(TILE_COUNT);
    for _ in 0..TILE_COUNT {
        let moisture = reader.u16("tile_moisture")?;
        let fuel = reader.u16("tile_fuel")?;
        let burning = match reader.u8("tile_burning")? {
            0 => false,
            1 => true,
            other => return Err(ModelError::new(format!("unknown burning tag {other}"))),
        };
        let burn_ticks = reader.u8("tile_burn_ticks")?;
        tiles.push(Tile {
            moisture,
            fuel,
            burning,
            burn_ticks,
        });
    }
    let next_sequence = reader.u64("queue_next_sequence")?;
    let len = usize::try_from(reader.u64("queue_len")?)
        .map_err(|_| ModelError::new("queue length overflow"))?;
    if len > MAX_PENDING_EVENTS {
        return Err(ModelError::new("queue length exceeds bound"));
    }
    let mut entries = Vec::with_capacity(len);
    for _ in 0..len {
        let event_tick = reader.u32("event_tick")?;
        let phase = reader.u8("event_phase")?;
        let sequence = Sequence::from_value(reader.u64("event_sequence")?);
        let event = decode_event(&mut reader)?;
        entries.push((
            EventKey {
                tick: event_tick,
                phase,
            },
            sequence,
            event,
        ));
    }
    reader.finish()?;
    let queue = EventQueue::restore(QueueSnapshot::new(entries, next_sequence))
        .map_err(|error| ModelError::new(format!("queue restore rejected: {error:?}")))?;
    let state = GridState {
        tick,
        policy,
        tiles,
        canopies,
        queue,
        rng,
    };
    validate_state(&state)?;
    Ok(state)
}

/// Returns the FNV-1a 64 identity digest of the canonical state encoding.
///
/// # Errors
///
/// Returns [`ModelError`] when the state cannot be encoded.
pub fn digest_state(state: &GridState) -> Result<String, ModelError> {
    Ok(sim_experiment::canonical::fnv1a64_digest(&encode_state(
        state,
    )?))
}
