//! Synthetic agent-economy models for the multi-fidelity transfer study.
//!
//! The scenario is invented for this example. It is an integer agent economy
//! with eight agents, two goods cohorts (even-indexed producers and odd-indexed
//! consumers), an order-book style price that reacts to excess demand and a
//! reserve account per agent. All arithmetic is integer with explicit
//! truncating division and clamping; no wall clock, floating point or external
//! data enters the simulation.
//!
//! Two scenario classes differ in scarcity:
//!
//! - `scarce`: low stipends relative to rent and volatile prices;
//! - `abundant`: higher stipends and a larger reserve floor.
//!
//! Three model levels are defined for paired treatment/control effects:
//!
//! - [`ModelKind::Reference`] (L2): exact per-agent simulation;
//! - [`ModelKind::Cohort`] (L1): two aggregated cohorts with the same price
//!   and trade mechanics;
//! - [`ModelKind::Static`] (L0): closed-form constant estimate.
//!
//! Three deliberately biased cohort variants
//! ([`ModelKind::CohortPrice2`], [`ModelKind::CohortAvgReserve`],
//! [`ModelKind::CohortTradeBonus`]) and [`ModelKind::Static`] exist to be
//! screened, rejected and audited by `sim-fidelity`.

use std::fmt;

use sim_core::rng::Rng;
use sim_experiment::manifest::ResourceUsage;
use sim_fidelity::{Decision, MetricClass};

/// Number of agents in one economy.
pub const AGENT_COUNT: usize = 8;

/// Number of ticks in the fixed horizon.
pub const HORIZON_TICKS: usize = 12;

/// Domain tag XORed into every synthetic seed before parameter derivation.
pub const PARAM_TAG: u64 = 0x5349_4D30_3800_0001;

/// Failure of an economy state encode, decode or validation operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EconomyError {
    message: String,
}

impl EconomyError {
    /// Builds an economy error with a caller-supplied message.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Returns the error message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for EconomyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for EconomyError {}

/// Scenario class of the synthetic agent economy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScenarioClass {
    /// Scarce economy: low stipends, high price volatility.
    Scarce,
    /// Abundant economy: higher stipends and reserve floor.
    Abundant,
}

impl ScenarioClass {
    /// Both scenario classes in deterministic order.
    pub const ALL: [Self; 2] = [Self::Scarce, Self::Abundant];

    /// Stable lowercase class name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Scarce => "scarce",
            Self::Abundant => "abundant",
        }
    }

    /// Parses a class name.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "scarce" => Some(Self::Scarce),
            "abundant" => Some(Self::Abundant),
            _ => None,
        }
    }

    /// Returns the fixed parameters of this class.
    #[must_use]
    pub const fn params(self) -> ClassParams {
        match self {
            Self::Scarce => ClassParams {
                price_step: 55,
                min_price: 200,
                max_price: 1_400,
                base_price: 720,
                rent: 3,
                control_stipend: 0,
                treat_stipend: 1,
                reserve_base: 10,
                reserve_var: 8,
                reserve_agent_var: 7,
                floor: -20,
                prod_base: 3,
                prod_span: 3,
                need_base: 2,
                need_span: 2,
            },
            Self::Abundant => ClassParams {
                price_step: 35,
                min_price: 150,
                max_price: 1_000,
                base_price: 520,
                rent: 3,
                control_stipend: 2,
                treat_stipend: 3,
                reserve_base: 8,
                reserve_var: 7,
                reserve_agent_var: 5,
                floor: 0,
                prod_base: 4,
                prod_span: 3,
                need_base: 3,
                need_span: 2,
            },
        }
    }
}

/// Fixed integer parameters of one scenario class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClassParams {
    /// Price step applied per unit of excess demand scaled by agent count.
    pub price_step: i64,
    /// Minimum price clamp.
    pub min_price: i64,
    /// Maximum price clamp.
    pub max_price: i64,
    /// Base initial price.
    pub base_price: i64,
    /// Per-tick rent charged to every agent.
    pub rent: i64,
    /// Per-tick stipend in the control arm.
    pub control_stipend: i64,
    /// Per-tick stipend in the treatment arm.
    pub treat_stipend: i64,
    /// Base reserve level.
    pub reserve_base: i64,
    /// Reserve variation span.
    pub reserve_var: i64,
    /// Per-agent reserve variation span.
    pub reserve_agent_var: i64,
    /// Required reserve floor.
    pub floor: i64,
    /// Producer productivity base.
    pub prod_base: i64,
    /// Producer productivity span.
    pub prod_span: i64,
    /// Consumer need base.
    pub need_base: i64,
    /// Consumer need span.
    pub need_span: i64,
}

/// One agent's parameters and mutable goods holdings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Agent {
    /// Goods currently held.
    pub goods: i64,
    /// Goods produced each tick (zero for consumers).
    pub prod: i64,
    /// Goods consumed each tick.
    pub need: i64,
    /// Target goods holding used for supply and demand.
    pub target: i64,
}

/// Deterministically derived initial economy state for one class and seed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Params {
    /// Scenario class.
    pub class: ScenarioClass,
    /// Initial agents before treatment modification.
    pub agents: Vec<Agent>,
    /// Initial price.
    pub initial_price: i64,
    /// Initial reserve per agent.
    pub initial_reserves: Vec<i64>,
    /// RNG raw state after parameter derivation, used for tick shocks.
    pub rng_state: u64,
}

fn tdiv(numerator: i64, denominator: i64) -> i64 {
    numerator / denominator
}

fn clamp(value: i64, low: i64, high: i64) -> i64 {
    value.clamp(low, high)
}

/// Derives the initial economy parameters for `class` and `seed`.
#[must_use]
pub fn make_params(class: ScenarioClass, seed: u64) -> Params {
    let params = class.params();
    let mut rng = Rng::from_raw_state(seed ^ PARAM_TAG);
    let mut agents = Vec::with_capacity(AGENT_COUNT);
    for index in 0..AGENT_COUNT {
        if index % 2 == 0 {
            let prod = params.prod_base + (rng.next_u64() % params.prod_span as u64) as i64;
            let need = 1;
            let goods = 2 + (rng.next_u64() % 4) as i64;
            let target = 2 + (rng.next_u64() % 3) as i64;
            agents.push(Agent {
                goods,
                prod,
                need,
                target,
            });
        } else {
            let need = params.need_base + (rng.next_u64() % params.need_span as u64) as i64;
            let goods = 1 + (rng.next_u64() % 4) as i64;
            let target = need + 1 + (rng.next_u64() % 3) as i64;
            agents.push(Agent {
                goods,
                prod: 0,
                need,
                target,
            });
        }
    }
    let initial_price = params.base_price + (rng.next_u64() % 5) as i64 * 20;
    let rng_state = rng.raw_state();
    let reserve_base = params.reserve_base + (rng.next_u64() % params.reserve_var as u64) as i64;
    let mut initial_reserves = Vec::with_capacity(AGENT_COUNT);
    for _ in 0..AGENT_COUNT {
        initial_reserves
            .push(reserve_base + (rng.next_u64() % params.reserve_agent_var as u64) as i64);
    }
    Params {
        class,
        agents,
        initial_price,
        initial_reserves,
        rng_state,
    }
}

/// Applies the treatment arm's extra consumer need and target.
#[must_use]
pub fn treat_agents(params: &Params, treat: bool) -> Vec<Agent> {
    let mut agents = params.agents.clone();
    if treat {
        for (index, agent) in agents.iter_mut().enumerate() {
            if index % 2 == 1 {
                agent.need += 1;
                agent.target += 1;
            }
        }
    }
    agents
}

/// One arm's simulation outcome for one class, seed and model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunOutcome {
    /// Total goods traded.
    pub trades: i64,
    /// Truncated mean price over the horizon.
    pub mean_price: i64,
    /// Minimum reserve reached over the horizon.
    pub min_reserve: i64,
}

/// Treatment effect vector for one class, seed and model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Effects {
    /// Treatment minus control trades.
    pub trade_gain: i64,
    /// Treatment minus control mean price.
    pub price_shift: i64,
    /// Minimum of control and treatment reserve level minus the class floor.
    pub reserve_margin: i64,
}

/// Cohort model options for the biased variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CohortConfig {
    /// Price step numerator multiplier.
    pub price_num: i64,
    /// Price step denominator multiplier.
    pub price_den: i64,
    /// Whether to use the mean initial reserve instead of the minimum.
    pub mean_reserve: bool,
    /// Extra trades added to the treatment arm.
    pub trade_bonus: i64,
}

impl Default for CohortConfig {
    fn default() -> Self {
        Self {
            price_num: 1,
            price_den: 1,
            mean_reserve: false,
            trade_bonus: 0,
        }
    }
}

/// Model kind evaluated in the study.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ModelKind {
    /// L2 exact per-agent reference.
    Reference,
    /// L1 two-cohort aggregate model.
    Cohort,
    /// L1 variant with doubled price response.
    CohortPrice2,
    /// L1 variant using the mean initial reserve.
    CohortAvgReserve,
    /// L1 variant adding a fixed treatment trade bonus.
    CohortTradeBonus,
    /// L0 closed-form static estimate.
    Static,
}

impl ModelKind {
    /// Candidate models in deterministic report order (reference excluded).
    pub const CANDIDATES: [Self; 5] = [
        Self::Cohort,
        Self::CohortPrice2,
        Self::CohortAvgReserve,
        Self::CohortTradeBonus,
        Self::Static,
    ];

    /// All models including the reference in deterministic order.
    pub const ALL: [Self; 6] = [
        Self::Reference,
        Self::Cohort,
        Self::CohortPrice2,
        Self::CohortAvgReserve,
        Self::CohortTradeBonus,
        Self::Static,
    ];

    /// Stable token name usable in profiles and reports.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::Cohort => "cohort",
            Self::CohortPrice2 => "cohort-price2",
            Self::CohortAvgReserve => "cohort-avg-reserve",
            Self::CohortTradeBonus => "cohort-trade-bonus",
            Self::Static => "static",
        }
    }

    /// Parses a model name.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "reference" => Some(Self::Reference),
            "cohort" => Some(Self::Cohort),
            "cohort-price2" => Some(Self::CohortPrice2),
            "cohort-avg-reserve" => Some(Self::CohortAvgReserve),
            "cohort-trade-bonus" => Some(Self::CohortTradeBonus),
            "static" => Some(Self::Static),
            _ => None,
        }
    }

    /// Declared integer work units per paired effect evaluation.
    ///
    /// These are caller-supplied budget units, not measured wall-clock CPU
    /// time: reference 2 arms x 8 agents x 12 ticks = 192, cohort 2 arms x 2
    /// cohorts x 12 ticks = 48, static 2 arms x 1 formula x 12 ticks = 24.
    #[must_use]
    pub const fn declared_work_units(self) -> u64 {
        match self {
            Self::Reference => 192,
            Self::Cohort | Self::CohortPrice2 | Self::CohortAvgReserve | Self::CohortTradeBonus => {
                48
            }
            Self::Static => 24,
        }
    }

    /// Declared integer action units per paired effect evaluation (work units
    /// divided by eight: one action per economy tick unit).
    #[must_use]
    pub const fn declared_action_units(self) -> u64 {
        self.declared_work_units() / 8
    }

    /// Returns the declared resource usage for one paired effect evaluation.
    #[must_use]
    pub const fn usage(self) -> ResourceUsage {
        ResourceUsage {
            cpu_millis: self.declared_work_units(),
            actions: self.declared_action_units(),
        }
    }

    /// Runs one arm (control or treatment) of this model.
    #[must_use]
    pub fn run(self, class: ScenarioClass, seed: u64, treat: bool) -> RunOutcome {
        match self {
            Self::Reference => run_reference(class, seed, treat),
            Self::Cohort => run_cohort(class, seed, treat, CohortConfig::default()),
            Self::CohortPrice2 => run_cohort(
                class,
                seed,
                treat,
                CohortConfig {
                    price_num: 2,
                    ..CohortConfig::default()
                },
            ),
            Self::CohortAvgReserve => run_cohort(
                class,
                seed,
                treat,
                CohortConfig {
                    mean_reserve: true,
                    ..CohortConfig::default()
                },
            ),
            Self::CohortTradeBonus => run_cohort(
                class,
                seed,
                treat,
                CohortConfig {
                    trade_bonus: 8,
                    ..CohortConfig::default()
                },
            ),
            Self::Static => run_static(class, seed, treat),
        }
    }

    /// Computes the paired treatment-minus-control effect vector.
    #[must_use]
    pub fn effect(self, class: ScenarioClass, seed: u64) -> Effects {
        effect(class, seed, self)
    }
}

/// Checkpointable exact per-agent reference state for one arm.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceState {
    /// Scenario class.
    pub class: ScenarioClass,
    /// Seed the economy was derived from.
    pub seed: u64,
    /// Whether the treatment arm was applied.
    pub treat: bool,
    /// Per-agent fixed attributes.
    pub agents: Vec<Agent>,
    /// Per-agent mutable goods holdings.
    pub goods: Vec<i64>,
    /// Current price.
    pub price: i64,
    /// Per-agent reserve accounts.
    pub reserves: Vec<i64>,
    /// Minimum reserve reached so far.
    pub min_reserve: i64,
    /// Accumulated trades.
    pub trades: i64,
    /// Sum of per-tick prices.
    pub price_sum: i64,
    /// Ticks advanced.
    pub tick: u64,
    /// Raw SplitMix64 state after the last tick draw.
    pub rng_state: u64,
}

impl ReferenceState {
    /// Builds the initial state of one arm.
    #[must_use]
    pub fn initial(class: ScenarioClass, seed: u64, treat: bool) -> Self {
        let params = make_params(class, seed);
        let agents = treat_agents(&params, treat);
        let goods = agents.iter().map(|agent| agent.goods).collect();
        let reserves = params.initial_reserves.clone();
        let min_reserve = reserves.iter().copied().min().unwrap_or(0);
        Self {
            class,
            seed,
            treat,
            agents,
            goods,
            price: params.initial_price,
            reserves,
            min_reserve,
            trades: 0,
            price_sum: 0,
            tick: 0,
            rng_state: params.rng_state,
        }
    }

    /// Advances one tick.
    pub fn advance_tick(&mut self) {
        let fixed = self.class.params();
        let mut rng = Rng::from_raw_state(self.rng_state);
        let shock = (rng.next_u64() % 5) as i64 - 2;
        for (index, agent) in self.agents.iter().enumerate() {
            self.goods[index] += agent.prod;
        }
        let supply: i64 = (0..AGENT_COUNT)
            .map(|index| (self.goods[index] - self.agents[index].target).max(0))
            .sum();
        let demand: i64 = (0..AGENT_COUNT)
            .map(|index| (self.agents[index].target - self.goods[index]).max(0))
            .sum();
        self.price = clamp(
            self.price + tdiv((demand - supply) * fixed.price_step, AGENT_COUNT as i64) + shock * 2,
            fixed.min_price,
            fixed.max_price,
        );
        let mut surplus: Vec<i64> = (0..AGENT_COUNT)
            .map(|index| (self.goods[index] - self.agents[index].target).max(0))
            .collect();
        let mut deficit: Vec<i64> = (0..AGENT_COUNT)
            .map(|index| (self.agents[index].target - self.goods[index]).max(0))
            .collect();
        let mut seller = 0_usize;
        loop {
            while seller < AGENT_COUNT && surplus[seller] == 0 {
                seller += 1;
            }
            let mut buyer = 0_usize;
            while buyer < AGENT_COUNT && deficit[buyer] == 0 {
                buyer += 1;
            }
            if seller >= AGENT_COUNT || buyer >= AGENT_COUNT || seller == buyer {
                break;
            }
            let quantity = surplus[seller].min(deficit[buyer]);
            self.goods[seller] -= quantity;
            self.goods[buyer] += quantity;
            surplus[seller] -= quantity;
            deficit[buyer] -= quantity;
            self.trades += quantity;
        }
        self.price_sum += self.price;
        for (index, agent) in self.agents.iter().enumerate() {
            self.goods[index] -= self.goods[index].min(agent.need);
        }
        let stipend = if self.treat {
            fixed.treat_stipend
        } else {
            fixed.control_stipend
        };
        for reserve in &mut self.reserves {
            *reserve += stipend - fixed.rent;
            if *reserve < self.min_reserve {
                self.min_reserve = *reserve;
            }
        }
        self.rng_state = rng.raw_state();
        self.tick += 1;
    }

    /// Returns the outcome after the full horizon has been advanced.
    #[must_use]
    pub fn outcome(&self) -> RunOutcome {
        RunOutcome {
            trades: self.trades,
            mean_price: tdiv(self.price_sum, HORIZON_TICKS as i64),
            min_reserve: self.min_reserve,
        }
    }

    /// Validates state invariants.
    ///
    /// # Errors
    ///
    /// Returns an economy error when lengths, tick or class are invalid.
    pub fn validate(&self) -> Result<(), EconomyError> {
        if self.agents.len() != AGENT_COUNT
            || self.goods.len() != AGENT_COUNT
            || self.reserves.len() != AGENT_COUNT
        {
            return Err(EconomyError::new("reference state has wrong agent count"));
        }
        if self.tick > HORIZON_TICKS as u64 {
            return Err(EconomyError::new("reference state tick is out of range"));
        }
        let fixed = self.class.params();
        if self.price < fixed.min_price || self.price > fixed.max_price {
            return Err(EconomyError::new("reference state price is out of range"));
        }
        Ok(())
    }

    /// Encodes the state into canonical little-endian bytes.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(128 + AGENT_COUNT * 56);
        out.extend_from_slice(b"FSEREF01");
        out.push(encode_class(self.class));
        out.push(u8::from(self.treat));
        out.extend_from_slice(&self.seed.to_le_bytes());
        out.extend_from_slice(&self.tick.to_le_bytes());
        out.extend_from_slice(&self.rng_state.to_le_bytes());
        out.extend_from_slice(&self.price.to_le_bytes());
        out.extend_from_slice(&self.min_reserve.to_le_bytes());
        out.extend_from_slice(&self.trades.to_le_bytes());
        out.extend_from_slice(&self.price_sum.to_le_bytes());
        for agent in &self.agents {
            out.extend_from_slice(&agent.prod.to_le_bytes());
            out.extend_from_slice(&agent.need.to_le_bytes());
            out.extend_from_slice(&agent.target.to_le_bytes());
        }
        for goods in &self.goods {
            out.extend_from_slice(&goods.to_le_bytes());
        }
        for reserve in &self.reserves {
            out.extend_from_slice(&reserve.to_le_bytes());
        }
        out
    }

    /// Decodes canonical bytes produced by [`Self::encode`].
    ///
    /// # Errors
    ///
    /// Returns an economy error on bad magic, length or invariant failure.
    pub fn decode(bytes: &[u8]) -> Result<Self, EconomyError> {
        let mut reader = ByteReader::new(bytes);
        if reader.take(8)? != b"FSEREF01" {
            return Err(EconomyError::new("reference state magic mismatch"));
        }
        let class = decode_class(reader.take(1)?[0])?;
        let treat = reader.flag()?;
        let seed = reader.u64()?;
        let tick = reader.u64()?;
        let rng_state = reader.u64()?;
        let price = reader.i64()?;
        let min_reserve = reader.i64()?;
        let trades = reader.i64()?;
        let price_sum = reader.i64()?;
        let mut agents = Vec::with_capacity(AGENT_COUNT);
        for _ in 0..AGENT_COUNT {
            let prod = reader.i64()?;
            let need = reader.i64()?;
            let target = reader.i64()?;
            agents.push(Agent {
                goods: 0,
                prod,
                need,
                target,
            });
        }
        let mut goods = Vec::with_capacity(AGENT_COUNT);
        for _ in 0..AGENT_COUNT {
            goods.push(reader.i64()?);
        }
        let mut reserves = Vec::with_capacity(AGENT_COUNT);
        for _ in 0..AGENT_COUNT {
            reserves.push(reader.i64()?);
        }
        if !reader.is_empty() {
            return Err(EconomyError::new("reference state has trailing bytes"));
        }
        let state = Self {
            class,
            seed,
            treat,
            agents,
            goods,
            price,
            reserves,
            min_reserve,
            trades,
            price_sum,
            tick,
            rng_state,
        };
        state.validate()?;
        Ok(state)
    }
}

/// Checkpointable two-cohort aggregate state for one arm.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CohortState {
    /// Scenario class.
    pub class: ScenarioClass,
    /// Seed the economy was derived from.
    pub seed: u64,
    /// Whether the treatment arm was applied.
    pub treat: bool,
    /// Cohort model options.
    pub config: CohortConfig,
    /// Producer and consumer cohorts.
    pub cohorts: [Agent; 2],
    /// Current price.
    pub price: i64,
    /// Initial reserve baseline used by the cohort reserve formula.
    pub base_reserve: i64,
    /// Accumulated trades before the optional treatment trade bonus.
    pub trades: i64,
    /// Sum of per-tick prices.
    pub price_sum: i64,
    /// Ticks advanced.
    pub tick: u64,
    /// Raw SplitMix64 state after the last tick draw.
    pub rng_state: u64,
}

impl CohortState {
    /// Builds the initial state of one arm.
    #[must_use]
    pub fn initial(class: ScenarioClass, seed: u64, treat: bool, config: CohortConfig) -> Self {
        let params = make_params(class, seed);
        let agents = treat_agents(&params, treat);
        let mut cohorts = [Agent {
            goods: 0,
            prod: 0,
            need: 0,
            target: 0,
        }; 2];
        for (cohort_index, indices) in [[0_usize, 2, 4, 6], [1_usize, 3, 5, 7]]
            .into_iter()
            .enumerate()
        {
            let mut cohort = Agent {
                goods: 0,
                prod: 0,
                need: 0,
                target: 0,
            };
            for index in indices {
                cohort.goods += agents[index].goods;
                cohort.prod += agents[index].prod;
                cohort.need += agents[index].need;
                cohort.target += agents[index].target;
            }
            cohorts[cohort_index] = cohort;
        }
        let base_reserve = if config.mean_reserve {
            tdiv(
                params.initial_reserves.iter().sum::<i64>(),
                AGENT_COUNT as i64,
            )
        } else {
            params.initial_reserves.iter().copied().min().unwrap_or(0)
        };
        Self {
            class,
            seed,
            treat,
            config,
            cohorts,
            price: params.initial_price,
            base_reserve,
            trades: 0,
            price_sum: 0,
            tick: 0,
            rng_state: params.rng_state,
        }
    }

    /// Advances one tick.
    pub fn advance_tick(&mut self) {
        let fixed = self.class.params();
        let mut rng = Rng::from_raw_state(self.rng_state);
        let shock = (rng.next_u64() % 5) as i64 - 2;
        for cohort in &mut self.cohorts {
            cohort.goods += cohort.prod;
        }
        let supply = (self.cohorts[0].goods - self.cohorts[0].target).max(0);
        let demand = (self.cohorts[1].target - self.cohorts[1].goods).max(0);
        let delta = tdiv(
            (demand - supply) * fixed.price_step * self.config.price_num,
            (AGENT_COUNT as i64) * self.config.price_den,
        );
        self.price = clamp(
            self.price + delta + shock * 2,
            fixed.min_price,
            fixed.max_price,
        );
        let quantity = supply.min(demand);
        self.cohorts[0].goods -= quantity;
        self.cohorts[1].goods += quantity;
        self.trades += quantity;
        self.price_sum += self.price;
        for cohort in &mut self.cohorts {
            cohort.goods -= cohort.goods.min(cohort.need);
        }
        self.rng_state = rng.raw_state();
        self.tick += 1;
    }

    /// Returns the outcome after the full horizon has been advanced.
    #[must_use]
    pub fn outcome(&self) -> RunOutcome {
        let fixed = self.class.params();
        let stipend = if self.treat {
            fixed.treat_stipend
        } else {
            fixed.control_stipend
        };
        RunOutcome {
            trades: self.trades
                + if self.treat {
                    self.config.trade_bonus
                } else {
                    0
                },
            mean_price: tdiv(self.price_sum, HORIZON_TICKS as i64),
            min_reserve: self.base_reserve + HORIZON_TICKS as i64 * (stipend - fixed.rent),
        }
    }

    /// Validates state invariants.
    ///
    /// # Errors
    ///
    /// Returns an economy error when tick or price are invalid.
    pub fn validate(&self) -> Result<(), EconomyError> {
        if self.tick > HORIZON_TICKS as u64 {
            return Err(EconomyError::new("cohort state tick is out of range"));
        }
        if self.config.price_den <= 0 || self.config.price_num <= 0 {
            return Err(EconomyError::new("cohort state has invalid price config"));
        }
        let fixed = self.class.params();
        if self.price < fixed.min_price || self.price > fixed.max_price {
            return Err(EconomyError::new("cohort state price is out of range"));
        }
        Ok(())
    }

    /// Encodes the state into canonical little-endian bytes.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(120);
        out.extend_from_slice(b"FSECOH01");
        out.push(encode_class(self.class));
        out.push(u8::from(self.treat));
        out.push(u8::from(self.config.mean_reserve));
        out.extend_from_slice(&self.seed.to_le_bytes());
        out.extend_from_slice(&self.tick.to_le_bytes());
        out.extend_from_slice(&self.rng_state.to_le_bytes());
        out.extend_from_slice(&self.price.to_le_bytes());
        out.extend_from_slice(&self.base_reserve.to_le_bytes());
        out.extend_from_slice(&self.trades.to_le_bytes());
        out.extend_from_slice(&self.price_sum.to_le_bytes());
        out.extend_from_slice(&self.config.price_num.to_le_bytes());
        out.extend_from_slice(&self.config.price_den.to_le_bytes());
        out.extend_from_slice(&self.config.trade_bonus.to_le_bytes());
        for cohort in &self.cohorts {
            out.extend_from_slice(&cohort.goods.to_le_bytes());
            out.extend_from_slice(&cohort.prod.to_le_bytes());
            out.extend_from_slice(&cohort.need.to_le_bytes());
            out.extend_from_slice(&cohort.target.to_le_bytes());
        }
        out
    }

    /// Decodes canonical bytes produced by [`Self::encode`].
    ///
    /// # Errors
    ///
    /// Returns an economy error on bad magic, length or invariant failure.
    pub fn decode(bytes: &[u8]) -> Result<Self, EconomyError> {
        let mut reader = ByteReader::new(bytes);
        if reader.take(8)? != b"FSECOH01" {
            return Err(EconomyError::new("cohort state magic mismatch"));
        }
        let class = decode_class(reader.take(1)?[0])?;
        let treat = reader.flag()?;
        let mean_reserve = reader.flag()?;
        let seed = reader.u64()?;
        let tick = reader.u64()?;
        let rng_state = reader.u64()?;
        let price = reader.i64()?;
        let base_reserve = reader.i64()?;
        let trades = reader.i64()?;
        let price_sum = reader.i64()?;
        let price_num = reader.i64()?;
        let price_den = reader.i64()?;
        let trade_bonus = reader.i64()?;
        let mut cohorts = [Agent {
            goods: 0,
            prod: 0,
            need: 0,
            target: 0,
        }; 2];
        for cohort in &mut cohorts {
            cohort.goods = reader.i64()?;
            cohort.prod = reader.i64()?;
            cohort.need = reader.i64()?;
            cohort.target = reader.i64()?;
        }
        if !reader.is_empty() {
            return Err(EconomyError::new("cohort state has trailing bytes"));
        }
        let state = Self {
            class,
            seed,
            treat,
            config: CohortConfig {
                price_num,
                price_den,
                mean_reserve,
                trade_bonus,
            },
            cohorts,
            price,
            base_reserve,
            trades,
            price_sum,
            tick,
            rng_state,
        };
        state.validate()?;
        Ok(state)
    }
}

fn encode_class(class: ScenarioClass) -> u8 {
    match class {
        ScenarioClass::Scarce => 0,
        ScenarioClass::Abundant => 1,
    }
}

fn decode_class(tag: u8) -> Result<ScenarioClass, EconomyError> {
    match tag {
        0 => Ok(ScenarioClass::Scarce),
        1 => Ok(ScenarioClass::Abundant),
        _ => Err(EconomyError::new("unknown scenario class tag")),
    }
}

struct ByteReader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> ByteReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], EconomyError> {
        let end = self
            .offset
            .checked_add(count)
            .ok_or_else(|| EconomyError::new("state length overflow"))?;
        if end > self.bytes.len() {
            return Err(EconomyError::new("state bytes are truncated"));
        }
        let slice = &self.bytes[self.offset..end];
        self.offset = end;
        Ok(slice)
    }

    fn u64(&mut self) -> Result<u64, EconomyError> {
        let mut buf = [0_u8; 8];
        buf.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(buf))
    }

    fn i64(&mut self) -> Result<i64, EconomyError> {
        let mut buf = [0_u8; 8];
        buf.copy_from_slice(self.take(8)?);
        Ok(i64::from_le_bytes(buf))
    }

    fn flag(&mut self) -> Result<bool, EconomyError> {
        match self.take(1)?[0] {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(EconomyError::new("state flag must be 0 or 1")),
        }
    }

    fn is_empty(&self) -> bool {
        self.offset == self.bytes.len()
    }
}

/// Runs the exact per-agent reference model for one arm.
#[must_use]
pub fn run_reference(class: ScenarioClass, seed: u64, treat: bool) -> RunOutcome {
    let mut state = ReferenceState::initial(class, seed, treat);
    for _ in 0..HORIZON_TICKS {
        state.advance_tick();
    }
    state.outcome()
}

/// Runs the two-cohort aggregate model for one arm.
#[must_use]
pub fn run_cohort(
    class: ScenarioClass,
    seed: u64,
    treat: bool,
    config: CohortConfig,
) -> RunOutcome {
    let mut state = CohortState::initial(class, seed, treat, config);
    for _ in 0..HORIZON_TICKS {
        state.advance_tick();
    }
    state.outcome()
}

/// Runs the closed-form L0 static estimate for one arm.
#[must_use]
pub fn run_static(class: ScenarioClass, seed: u64, treat: bool) -> RunOutcome {
    let params = make_params(class, seed);
    let fixed = class.params();
    let agents = treat_agents(&params, treat);
    let stipend = if treat {
        fixed.treat_stipend
    } else {
        fixed.control_stipend
    };
    let prod: i64 = agents.iter().map(|agent| agent.prod).sum();
    let goods: i64 = agents.iter().map(|agent| agent.goods).sum();
    let trades =
        HORIZON_TICKS as i64 * prod + goods + if treat { HORIZON_TICKS as i64 * 4 } else { 0 };
    let mean_reserve = tdiv(
        params.initial_reserves.iter().sum::<i64>(),
        AGENT_COUNT as i64,
    ) + HORIZON_TICKS as i64 * (stipend - fixed.rent);
    RunOutcome {
        trades,
        mean_price: fixed.base_price,
        min_reserve: mean_reserve,
    }
}

/// Computes the paired treatment-minus-control effect vector for `model`.
#[must_use]
pub fn effect(class: ScenarioClass, seed: u64, model: ModelKind) -> Effects {
    let control = model.run(class, seed, false);
    let treatment = model.run(class, seed, true);
    Effects {
        trade_gain: treatment.trades - control.trades,
        price_shift: treatment.mean_price - control.mean_price,
        reserve_margin: control.min_reserve.min(treatment.min_reserve) - class.params().floor,
    }
}

/// Metric evaluated by the fidelity screen and holdout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MetricKind {
    /// Treatment-minus-control trades (higher is better).
    TradeGain,
    /// Treatment-minus-control mean price (lower is better).
    PriceShift,
    /// Reserve margin above the class floor (higher is better).
    ReserveMargin,
}

impl MetricKind {
    /// All metrics in deterministic report order.
    pub const ALL: [Self; 3] = [Self::TradeGain, Self::PriceShift, Self::ReserveMargin];

    /// Stable metric name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::TradeGain => "trade_gain",
            Self::PriceShift => "price_shift",
            Self::ReserveMargin => "reserve_margin",
        }
    }

    /// Extracts the metric value from an effect vector.
    #[must_use]
    pub const fn value(self, effects: Effects) -> i64 {
        match self {
            Self::TradeGain => effects.trade_gain,
            Self::PriceShift => effects.price_shift,
            Self::ReserveMargin => effects.reserve_margin,
        }
    }

    /// Fidelity metric class.
    #[must_use]
    pub const fn fidelity_class(self) -> MetricClass {
        match self {
            Self::TradeGain | Self::PriceShift => MetricClass::DecisionSupport,
            Self::ReserveMargin => MetricClass::CriticalInvariant,
        }
    }

    /// Predeclared practical effect threshold for `class`.
    #[must_use]
    pub const fn threshold(self, class: ScenarioClass) -> i64 {
        match (self, class) {
            (Self::TradeGain, ScenarioClass::Scarce) => 12,
            (Self::TradeGain, ScenarioClass::Abundant) => 10,
            (Self::PriceShift, ScenarioClass::Scarce) => 300,
            (Self::PriceShift, ScenarioClass::Abundant) => 220,
            (Self::ReserveMargin, _) => 0,
        }
    }

    /// Near-zero indeterminate band around zero effect.
    #[must_use]
    pub const fn band(self) -> i64 {
        match self {
            Self::TradeGain => 6,
            Self::PriceShift => 20,
            Self::ReserveMargin => 1,
        }
    }

    /// Candidate-supplied interval half-width in effect units.
    #[must_use]
    pub fn half_width(self) -> f64 {
        match self {
            Self::TradeGain => 2.0,
            Self::PriceShift => 100.0,
            Self::ReserveMargin => 1.0,
        }
    }

    /// Whether larger values are beneficial.
    #[must_use]
    pub const fn higher_is_better(self) -> bool {
        match self {
            Self::TradeGain | Self::ReserveMargin => true,
            Self::PriceShift => false,
        }
    }

    /// Binary fidelity decision for `class` and effect `value`.
    #[must_use]
    pub const fn decision(self, class: ScenarioClass, value: i64) -> Decision {
        let threshold = self.threshold(class);
        let accepted = if self.higher_is_better() {
            value >= threshold
        } else {
            value <= threshold
        };
        if accepted {
            Decision::Accept
        } else {
            Decision::Reject
        }
    }

    /// Three-way holdout classification: near-zero effects are indeterminate.
    #[must_use]
    pub const fn classify(self, class: ScenarioClass, value: i64) -> Classification {
        if value.abs() < self.band() {
            Classification::Indeterminate
        } else {
            match self.decision(class, value) {
                Decision::Accept => Classification::Accept,
                Decision::Reject => Classification::Reject,
            }
        }
    }
}

/// Three-way holdout classification of one effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Classification {
    /// Clear beneficial effect at or beyond the threshold.
    Accept,
    /// Clear non-beneficial effect.
    Reject,
    /// Near-zero ambiguous effect excluded from agreement denominators.
    Indeterminate,
}

impl Classification {
    /// Stable lowercase label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Accept => "accept",
            Self::Reject => "reject",
            Self::Indeterminate => "indeterminate",
        }
    }
}
