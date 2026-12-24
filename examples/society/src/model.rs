//! Deterministic synthetic society model.
//!
//! A society is a fixed canonically ordered population of households. Each
//! season a shared weather stream decides whether rain fails, each household
//! produces and consumes grain, wellbeing and resilience respond to whether the
//! household covered its consumption, and under the mutual-aid policy surplus
//! households donate grain to households below the deficit line. Occasional
//! festivals are scheduled ahead of time and stored as pending events.
//!
//! Two executables share the same rules:
//!
//! - [`run_reference`] steps every household individually (the reference arm);
//! - [`run_cohort`] steps fixed-size cohorts of averaged households (the cheap
//!   approximate candidate arm).
//!
//! Both are deterministic integer simulations driven by a `sim-core` SplitMix64
//! stream. All values are synthetic and chosen only to make the example's
//! metrics vary across fixed seeds.

use std::fmt;

use sim_core::rng::Rng;

/// Number of households in the canonical population.
pub const HOUSEHOLD_COUNT: usize = 48;

/// Households combined into one averaged cohort by the cheap candidate model.
pub const COHORT_SIZE: usize = 3;

/// Number of cohorts in the cheap candidate model.
pub const COHORT_COUNT: usize = HOUSEHOLD_COUNT / COHORT_SIZE;

/// Default horizon in seasons.
pub const HORIZON_SEASONS: u32 = 12;

/// Domain salt folded into the initial RNG state.
const SEED_SALT: u64 = 0x534F_4349_4554_5901;

/// Production per resident in a normal season.
pub const PRODUCTION_PER_RESIDENT: i64 = 3;

/// Production per resident in a drought season.
pub const DROUGHT_PRODUCTION_PER_RESIDENT: i64 = 1;

/// Consumption per resident every season.
pub const CONSUMPTION_PER_RESIDENT: i64 = 2;

/// Weather draws strictly below this value (out of 100) are droughts.
pub const DROUGHT_LIMIT: u64 = 30;

/// Festival scheduling draws strictly below this value (out of 100) succeed.
pub const FESTIVAL_LIMIT: u64 = 12;

/// Grain each household receives from a festival.
pub const FESTIVAL_GRAIN: i64 = 4;

/// Wellbeing each household gains from a festival.
pub const FESTIVAL_WELLBEING: i64 = 8;

/// Pending-event kind reserved for festivals.
pub const FESTIVAL_KIND: u8 = 0;

/// Households strictly above this grain store donate under mutual aid.
pub const AID_SURPLUS_KEEP: i64 = 6;

/// Households strictly below this grain store receive under mutual aid.
pub const AID_DEFICIT_BELOW: i64 = 2;

/// Wellbeing lost per unit of uncovered consumption.
pub const SHORTFALL_PENALTY: i64 = 18;

/// Wellbeing gained per resident when consumption is covered.
pub const COVERED_WELLBEING_PER_RESIDENT: i64 = 2;

/// Wellbeing gained from a household's resilience when consumption is covered.
pub const RESILIENCE_WELLBEING_DIVISOR: i64 = 16;

/// Lower bound of the resilience scale.
pub const RESILIENCE_MIN: u8 = 40;

/// Upper bound of the resilience scale.
pub const RESILIENCE_MAX: u8 = 100;

/// Lower bound of the wellbeing scale.
pub const WELLBEING_MIN: i64 = 0;

/// Upper bound of the wellbeing scale.
pub const WELLBEING_MAX: i64 = 1000;

/// Households strictly below this wellbeing are counted as destitute.
pub const DESTITUTE_BELOW: i64 = 250;

/// Decision threshold on mean wellbeing: a scenario accepts the policy when
/// mean wellbeing is at least this value.
///
/// The synthetic value is fixed so the qualification seeds exercise both
/// accepting and rejecting reference decisions.
pub const MEAN_WELLBEING_DECISION: f64 = 463.0;

/// Policy arm applied to the society.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    /// Households keep their own grain; no redistribution happens.
    Baseline,
    /// Surplus grain above [`AID_SURPLUS_KEEP`] is donated to households below
    /// [`AID_DEFICIT_BELOW`].
    MutualAid,
}

impl Policy {
    /// Canonical lowercase policy label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::MutualAid => "mutual-aid",
        }
    }

    /// Stable single-byte encoding used in canonical state bytes.
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::Baseline => 0,
            Self::MutualAid => 1,
        }
    }

    /// Decodes a single-byte policy code.
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Baseline),
            1 => Some(Self::MutualAid),
            _ => None,
        }
    }
}

impl fmt::Display for Policy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.label())
    }
}

/// One household in the canonical population.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Household {
    /// Residents in the household.
    pub residents: u16,
    /// Grain currently stored.
    pub grain: i64,
    /// Wellbeing points in `WELLBEING_MIN..=WELLBEING_MAX`.
    pub wellbeing: i64,
    /// Resilience in `RESILIENCE_MIN..=RESILIENCE_MAX`.
    pub resilience: u8,
}

/// One pending event scheduled for a future season.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendingEvent {
    /// Season the event fires in.
    pub season: u32,
    /// Event kind; [`FESTIVAL_KIND`] is the only defined kind.
    pub kind: u8,
}

/// Complete authoritative society state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SocietyState {
    /// Fixed seed the society was created from.
    pub seed: u64,
    /// Number of completed seasons (the simulation clock).
    pub season: u32,
    /// Policy applied at every season.
    pub policy: Policy,
    /// Canonically ordered households.
    pub households: Vec<Household>,
    /// Pending events sorted by `(season, kind)`.
    pub pending: Vec<PendingEvent>,
    /// Shared weather and festival RNG stream.
    pub rng: Rng,
    /// Deterministic work-unit counter of model operations.
    pub actions: u64,
}

/// Failure of a canonical society state encode or decode operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelError(&'static str);

impl ModelError {
    /// Creates a model error with a static diagnostic message.
    #[must_use]
    pub const fn new(message: &'static str) -> Self {
        Self(message)
    }

    /// Returns the static diagnostic message.
    #[must_use]
    pub const fn message(self) -> &'static str {
        self.0
    }
}

impl fmt::Display for ModelError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for ModelError {}

/// Canonical byte length of one encoded household.
const HOUSEHOLD_BYTES: usize = 2 + 8 + 8 + 1;

/// Canonical byte length of one encoded pending event.
const PENDING_BYTES: usize = 4 + 1;

/// Version byte at the head of canonical state bytes.
pub const STATE_ENCODING_VERSION: u8 = 1;

/// Computes the fixed initial RNG state for `seed`.
#[must_use]
pub fn initial_rng(seed: u64) -> Rng {
    Rng::from_raw_state(sim_core::rng::mix64(seed ^ SEED_SALT))
}

/// Draws a uniform integer in `[0, bound)` from `rng`.
///
/// Every bound passed by this model is a small nonzero constant.
#[must_use]
pub fn below(rng: &mut Rng, bound: u64) -> u64 {
    rng.bounded_u64(bound).unwrap_or(0)
}

fn clamp_wellbeing(value: i64) -> i64 {
    value.clamp(WELLBEING_MIN, WELLBEING_MAX)
}

fn clamp_resilience(value: i64) -> u8 {
    let bounded = value.clamp(i64::from(RESILIENCE_MIN), i64::from(RESILIENCE_MAX));
    u8::try_from(bounded).unwrap_or(RESILIENCE_MIN)
}

/// Builds the deterministic initial state for `seed` under `policy`.
#[must_use]
pub fn initial_state(seed: u64, policy: Policy) -> SocietyState {
    let mut rng = initial_rng(seed);
    let mut households = Vec::with_capacity(HOUSEHOLD_COUNT);
    for _ in 0..HOUSEHOLD_COUNT {
        let residents = u16::try_from(1 + below(&mut rng, 4)).unwrap_or(1);
        let grain = 5 + i64::try_from(below(&mut rng, 5)).unwrap_or(0);
        let wellbeing = 240 + i64::try_from(below(&mut rng, 181)).unwrap_or(0);
        let resilience = u8::try_from(60 + below(&mut rng, 41)).unwrap_or(RESILIENCE_MIN);
        households.push(Household {
            residents,
            grain,
            wellbeing: clamp_wellbeing(wellbeing),
            resilience,
        });
    }
    SocietyState {
        seed,
        season: 0,
        policy,
        households,
        pending: Vec::new(),
        rng,
        actions: 0,
    }
}

fn apply_festival(households: &mut [Household]) {
    for household in households {
        household.grain += FESTIVAL_GRAIN;
        household.wellbeing = clamp_wellbeing(household.wellbeing + FESTIVAL_WELLBEING);
    }
}

fn consume_and_produce(households: &mut [Household], yield_per_resident: i64, aid: bool) -> u64 {
    let mut actions = 0u64;
    for household in households.iter_mut() {
        let residents = i64::from(household.residents);
        household.grain += residents * yield_per_resident;
        let need = residents * CONSUMPTION_PER_RESIDENT;
        actions += 1;
        if household.grain >= need {
            household.grain -= need;
            let gain = residents * COVERED_WELLBEING_PER_RESIDENT
                + i64::from(household.resilience) / RESILIENCE_WELLBEING_DIVISOR;
            household.wellbeing = clamp_wellbeing(household.wellbeing + gain);
            household.resilience = clamp_resilience(i64::from(household.resilience) + 1);
        } else {
            let shortfall = need - household.grain;
            household.grain = 0;
            household.wellbeing =
                clamp_wellbeing(household.wellbeing - shortfall * SHORTFALL_PENALTY);
            household.resilience = clamp_resilience(i64::from(household.resilience) - 4);
        }
    }
    if aid {
        for index in 0..households.len() {
            while households[index].grain < AID_DEFICIT_BELOW {
                let mut donor: Option<usize> = None;
                let mut donor_grain = AID_SURPLUS_KEEP;
                for (candidate, household) in households.iter().enumerate() {
                    if household.grain > donor_grain {
                        donor_grain = household.grain;
                        donor = Some(candidate);
                    }
                }
                let Some(donor) = donor else {
                    break;
                };
                households[donor].grain -= 1;
                households[index].grain += 1;
                actions += 1;
            }
        }
    }
    actions
}

/// Advances `state` by one season using the shared weather and event draws.
fn advance_with_yield(
    state: &mut SocietyState,
    yield_per_resident: i64,
    aid: bool,
    festival_households: impl Fn(&mut [Household]),
) {
    let current = state.season;
    let mut due = 0usize;
    while due < state.pending.len() && state.pending[due].season == current {
        due += 1;
    }
    if due > 0 {
        if state.pending[..due]
            .iter()
            .any(|event| event.kind == FESTIVAL_KIND)
        {
            festival_households(&mut state.households);
        }
        state.pending.drain(..due);
    }
    let festival_draw = below(&mut state.rng, 100);
    if festival_draw < FESTIVAL_LIMIT {
        let delay = 1 + u32::try_from(below(&mut state.rng, 2)).unwrap_or(0);
        state.pending.push(PendingEvent {
            season: current + delay,
            kind: FESTIVAL_KIND,
        });
        state
            .pending
            .sort_by_key(|event| (event.season, event.kind));
    }
    let actions = consume_and_produce(&mut state.households, yield_per_resident, aid);
    state.actions += actions;
    state.season += 1;
}

/// Advances `state` by one season of the reference per-household model.
pub fn advance_season(state: &mut SocietyState) {
    let drought = below(&mut state.rng, 100) < DROUGHT_LIMIT;
    let yield_per_resident = if drought {
        DROUGHT_PRODUCTION_PER_RESIDENT
    } else {
        PRODUCTION_PER_RESIDENT
    };
    advance_with_yield(
        state,
        yield_per_resident,
        state.policy == Policy::MutualAid,
        apply_festival,
    );
}

/// Mean household wellbeing in `state`.
#[must_use]
pub fn mean_wellbeing(state: &SocietyState) -> f64 {
    if state.households.is_empty() {
        return 0.0;
    }
    let sum: i64 = state
        .households
        .iter()
        .map(|household| household.wellbeing)
        .sum();
    sum as f64 / state.households.len() as f64
}

/// Number of households strictly below [`DESTITUTE_BELOW`].
#[must_use]
pub fn destitute_count(state: &SocietyState) -> usize {
    state
        .households
        .iter()
        .filter(|household| household.wellbeing < DESTITUTE_BELOW)
        .count()
}

/// Deterministic outcome of one society run.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    /// Mean household wellbeing after the horizon.
    pub mean_wellbeing: f64,
    /// Number of destitute households after the horizon.
    pub destitute: usize,
    /// Deterministic work units consumed.
    pub actions: u64,
    /// Canonical FNV-1a-64 digest of the final encoded state.
    pub digest: String,
}

/// Runs the reference model for `seasons` seasons from `seed`.
#[must_use]
pub fn run_reference(seed: u64, policy: Policy, seasons: u32) -> Outcome {
    let mut state = initial_state(seed, policy);
    for _ in 0..seasons {
        advance_season(&mut state);
    }
    Outcome {
        mean_wellbeing: mean_wellbeing(&state),
        destitute: destitute_count(&state),
        actions: state.actions,
        digest: canonical_digest(&state),
    }
}

fn round_mean_i64(sum: i64, count: usize) -> i64 {
    let count = i64::try_from(count).unwrap_or(1);
    if count == 0 {
        return 0;
    }
    if sum >= 0 {
        (sum + count / 2) / count
    } else {
        (sum - count / 2) / count
    }
}

fn round_mean_u64(sum: u64, count: usize) -> u16 {
    let count = u64::try_from(count).unwrap_or(1);
    if count == 0 {
        return 1;
    }
    u16::try_from((sum + count / 2) / count).unwrap_or(1)
}

/// Builds the cohort-averaged representation of the reference initial state.
fn cohort_state(seed: u64, policy: Policy) -> SocietyState {
    let reference = initial_state(seed, policy);
    let mut households = Vec::with_capacity(COHORT_COUNT);
    for cohort in 0..COHORT_COUNT {
        let slice = &reference.households[cohort * COHORT_SIZE..(cohort + 1) * COHORT_SIZE];
        let residents: u64 = slice.iter().map(|h| u64::from(h.residents)).sum();
        let grain: i64 = slice.iter().map(|h| h.grain).sum();
        let wellbeing: i64 = slice.iter().map(|h| h.wellbeing).sum();
        let resilience: i64 = slice.iter().map(|h| i64::from(h.resilience)).sum();
        households.push(Household {
            residents: round_mean_u64(residents, slice.len()),
            grain: round_mean_i64(grain, slice.len()),
            wellbeing: round_mean_i64(wellbeing, slice.len()),
            resilience: clamp_resilience(round_mean_i64(resilience, slice.len())),
        });
    }
    SocietyState {
        seed,
        season: 0,
        policy,
        households,
        pending: reference.pending,
        rng: initial_rng(seed),
        actions: 0,
    }
}

/// Runs the cheap cohort model for `seasons` seasons from `seed`.
///
/// Weather and festival scheduling consume the same RNG draws as the reference
/// model, but only [`COHORT_COUNT`] averaged households are stepped per season
/// instead of [`HOUSEHOLD_COUNT`] individual households.
#[must_use]
pub fn run_cohort(seed: u64, policy: Policy, seasons: u32) -> Outcome {
    let mut state = cohort_state(seed, policy);
    let aid = policy == Policy::MutualAid;
    for _ in 0..seasons {
        let drought = below(&mut state.rng, 100) < DROUGHT_LIMIT;
        let yield_per_resident = if drought {
            DROUGHT_PRODUCTION_PER_RESIDENT
        } else {
            PRODUCTION_PER_RESIDENT
        };
        advance_with_yield(&mut state, yield_per_resident, aid, |cohorts| {
            apply_festival(cohorts);
        });
    }
    Outcome {
        mean_wellbeing: mean_wellbeing(&state),
        destitute: destitute_count(&state),
        actions: state.actions,
        digest: canonical_digest(&state),
    }
}

/// A fixed, deliberately misleading cheap estimate that ignores the population.
///
/// The estimate always reports the midpoint of the wellbeing scale and a
/// constant destitute count. It exists so the example can show a cheap model
/// that fails the predeclared fidelity thresholds and enters the audit pool.
#[must_use]
pub fn run_flat_estimate(policy: Policy, seasons: u32) -> Outcome {
    let _ = (policy, seasons);
    Outcome {
        mean_wellbeing: 410.0,
        destitute: 0,
        actions: 1,
        digest: String::from("fnv1a64:0000000000000000"),
    }
}

fn push_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_i64(out: &mut Vec<u8>, value: i64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// Encodes `state` into canonical little-endian bytes.
///
/// The encoding carries the seed, season, policy, RNG state and draw count,
/// action counter, every household in canonical order and every pending event
/// in canonical order. It contains no timing or host metadata.
#[must_use]
pub fn encode_state(state: &SocietyState) -> Vec<u8> {
    let mut out = Vec::with_capacity(
        1 + 8
            + 4
            + 1
            + 8
            + 8
            + 8
            + 2
            + HOUSEHOLD_BYTES * state.households.len()
            + 2
            + PENDING_BYTES * state.pending.len(),
    );
    out.push(STATE_ENCODING_VERSION);
    push_u64(&mut out, state.seed);
    push_u32(&mut out, state.season);
    out.push(state.policy.code());
    push_u64(&mut out, state.rng.raw_state());
    push_u64(&mut out, state.rng.draws());
    push_u64(&mut out, state.actions);
    push_u16(&mut out, u16::try_from(state.households.len()).unwrap_or(0));
    for household in &state.households {
        push_u16(&mut out, household.residents);
        push_i64(&mut out, household.grain);
        push_i64(&mut out, household.wellbeing);
        out.push(household.resilience);
    }
    push_u16(&mut out, u16::try_from(state.pending.len()).unwrap_or(0));
    for event in &state.pending {
        push_u32(&mut out, event.season);
        out.push(event.kind);
    }
    out
}

struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], ModelError> {
        let end = self
            .offset
            .checked_add(len)
            .ok_or_else(|| ModelError::new("state bytes overflow"))?;
        if end > self.bytes.len() {
            return Err(ModelError::new("state bytes are truncated"));
        }
        let slice = &self.bytes[self.offset..end];
        self.offset = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, ModelError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, ModelError> {
        let bytes: [u8; 2] = self
            .take(2)?
            .try_into()
            .map_err(|_| ModelError::new("invalid u16"))?;
        Ok(u16::from_le_bytes(bytes))
    }

    fn u32(&mut self) -> Result<u32, ModelError> {
        let bytes: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| ModelError::new("invalid u32"))?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn u64(&mut self) -> Result<u64, ModelError> {
        let bytes: [u8; 8] = self
            .take(8)?
            .try_into()
            .map_err(|_| ModelError::new("invalid u64"))?;
        Ok(u64::from_le_bytes(bytes))
    }

    fn i64(&mut self) -> Result<i64, ModelError> {
        let bytes: [u8; 8] = self
            .take(8)?
            .try_into()
            .map_err(|_| ModelError::new("invalid i64"))?;
        Ok(i64::from_le_bytes(bytes))
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.offset)
    }
}

/// Decodes canonical state bytes produced by [`encode_state`].
///
/// # Errors
///
/// Returns [`ModelError`] when the version, length, count, policy code or any
/// household field violates the state contract.
pub fn decode_state(bytes: &[u8]) -> Result<SocietyState, ModelError> {
    let mut reader = Reader::new(bytes);
    if reader.u8()? != STATE_ENCODING_VERSION {
        return Err(ModelError::new("unknown state encoding version"));
    }
    let seed = reader.u64()?;
    let season = reader.u32()?;
    let policy =
        Policy::from_code(reader.u8()?).ok_or_else(|| ModelError::new("unknown policy code"))?;
    let rng_state = reader.u64()?;
    let rng_draws = reader.u64()?;
    let actions = reader.u64()?;
    let household_count = usize::from(reader.u16()?);
    if household_count > HOUSEHOLD_COUNT {
        return Err(ModelError::new("household count exceeds the population"));
    }
    let mut households = Vec::with_capacity(household_count);
    for _ in 0..household_count {
        let residents = reader.u16()?;
        let grain = reader.i64()?;
        let wellbeing = reader.i64()?;
        let resilience = reader.u8()?;
        if residents == 0 || residents > 64 {
            return Err(ModelError::new("household residents out of range"));
        }
        if !(WELLBEING_MIN..=WELLBEING_MAX).contains(&wellbeing) {
            return Err(ModelError::new("household wellbeing out of range"));
        }
        if !(RESILIENCE_MIN..=RESILIENCE_MAX).contains(&resilience) {
            return Err(ModelError::new("household resilience out of range"));
        }
        households.push(Household {
            residents,
            grain,
            wellbeing,
            resilience,
        });
    }
    let pending_count = usize::from(reader.u16()?);
    if pending_count > 64 {
        return Err(ModelError::new("pending event count out of range"));
    }
    let mut pending = Vec::with_capacity(pending_count);
    for _ in 0..pending_count {
        let season = reader.u32()?;
        let kind = reader.u8()?;
        if kind != FESTIVAL_KIND {
            return Err(ModelError::new("unknown pending event kind"));
        }
        pending.push(PendingEvent { season, kind });
    }
    if reader.remaining() != 0 {
        return Err(ModelError::new("state bytes have trailing data"));
    }
    if pending
        .windows(2)
        .any(|pair| pair[0].season > pair[1].season)
    {
        return Err(ModelError::new("pending events are not in canonical order"));
    }
    Ok(SocietyState {
        seed,
        season,
        policy,
        households,
        pending,
        rng: Rng::restore(rng_state, rng_draws),
        actions,
    })
}

/// Returns the canonical FNV-1a-64 digest label over encoded `state`.
#[must_use]
pub fn canonical_digest(state: &SocietyState) -> String {
    sim_experiment::canonical::fnv1a64_digest(&encode_state(state))
}
