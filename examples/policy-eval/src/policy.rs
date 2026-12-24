//! Observation-only policy adapters and integer decision budgets.
//!
//! Every policy in this example implements [`Policy`], whose only game input
//! is [`Observation`]: a copy of public fields with
//! no reference to the game state or its private market value. Search logic
//! stays in this consumer crate; nothing here is extracted into a shared
//! policy library.
//!
//! Two independently authored policies are provided:
//!
//! - [`UniformPolicy`]: draws a legal bid uniformly from its own deterministic
//!   per-decision stream derived from the match seed, round and seat. It
//!   predicts a constant `1/2` round-win probability.
//! - [`SearchPolicy`]: a bounded search over every legal bid using the exact
//!   posterior of the hidden market value conditioned on the public signal
//!   and a declared uniform-opponent reference model. It predicts the
//!   reference-model probability that its bid wins the round contract.
//!
//! Both policies charge deterministic integer work units through
//! [`DecisionBudget`]; no wall clock is read anywhere in the library.

use sim_core::rng::{Rng, mix64};

use crate::game::{
    Action, ActionError, BID_DOMAIN, MAX_BID, MAX_VALUE, NOISE_RADIUS, NOISE_SPAN, Observation,
};

/// Identifier of the uniform random policy.
pub const UNIFORM_POLICY_ID: &str = "uniform-policy";

/// Identifier of the bounded-search heuristic policy.
pub const SEARCH_POLICY_ID: &str = "bounded-search-policy";

/// Work units charged by the bounded search per decision: one unit for the
/// posterior computation plus one unit per candidate bid evaluated.
pub const SEARCH_WORK_UNITS_PER_DECISION: u32 = 1 + SEARCH_CANDIDATE_COUNT;

/// Number of legal bid candidates evaluated by the bounded search.
pub const SEARCH_CANDIDATE_COUNT: u32 = MAX_BID as u32 + 1;

/// Consumer-owned domain tag for the uniform policy's decision streams.
const UNIFORM_DOMAIN: u64 = 0x554E_4946_4F52_4D01;

/// A probability in integer basis points (`0..=10_000`).
///
/// Predictions stay integer in authoritative computation so no floating-point
/// rounding enters decisions or canonical state; conversion to `f64` happens
/// only when a calibration metric is reported.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Probability(u16);

impl Probability {
    /// The symmetric `1/2` probability (`5_000` basis points).
    pub const HALF: Self = Self(5_000);

    /// Constructs a probability from basis points.
    ///
    /// # Errors
    ///
    /// Returns [`PolicyError::InvalidProbability`] when `basis_points` exceeds
    /// `10_000`.
    pub fn from_basis_points(basis_points: u16) -> Result<Self, PolicyError> {
        if basis_points > 10_000 {
            return Err(PolicyError::InvalidProbability { basis_points });
        }
        Ok(Self(basis_points))
    }

    /// Constructs a probability from an exact ratio, rounded half up to the
    /// nearest basis point.
    ///
    /// # Errors
    ///
    /// Returns [`PolicyError::InvalidProbabilityRatio`] when `denominator` is
    /// zero or `numerator > denominator`.
    pub fn from_ratio(numerator: u32, denominator: u32) -> Result<Self, PolicyError> {
        if denominator == 0 || numerator > denominator {
            return Err(PolicyError::InvalidProbabilityRatio {
                numerator,
                denominator,
            });
        }
        let numerator = u64::from(numerator);
        let denominator = u64::from(denominator);
        let scaled = (numerator * 10_000 + denominator / 2) / denominator;
        Ok(Self(scaled as u16))
    }

    /// Returns the basis-point value.
    #[must_use]
    pub const fn basis_points(self) -> u16 {
        self.0
    }

    /// Converts the probability to an `f64` in `[0, 1]` for reporting.
    #[must_use]
    pub fn as_f64(self) -> f64 {
        f64::from(self.0) / 10_000.0
    }
}

/// The budget dimension that rejected a work-unit charge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetDimension {
    /// The per-decision work limit.
    PerDecision,
    /// The total run work limit.
    Total,
}

impl BudgetDimension {
    /// Returns the canonical lowercase code.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PerDecision => "per_decision",
            Self::Total => "total",
        }
    }
}

/// A fail-closed work-budget rejection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BudgetExhausted {
    /// Dimension whose limit would be exceeded.
    pub dimension: BudgetDimension,
    /// Units requested by the rejected charge.
    pub requested: u32,
    /// Units already spent in that dimension.
    pub used: u32,
    /// Declared limit of that dimension.
    pub limit: u32,
}

impl std::fmt::Display for BudgetExhausted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "decision work budget exceeded ({}) used {} requested {} limit {}",
            self.dimension.as_str(),
            self.used,
            self.requested,
            self.limit
        )
    }
}

impl std::error::Error for BudgetExhausted {}

/// Deterministic integer work-unit budget for one policy's decisions.
///
/// The match driver calls [`Self::begin_decision`] before each decision; the
/// policy charges every unit of work with [`Self::spend`]. Rejections never
/// mutate the budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecisionBudget {
    total_limit: u32,
    per_decision_limit: u32,
    total_spent: u32,
    current_spent: u32,
}

impl DecisionBudget {
    /// Creates a budget with total and per-decision integer work-unit limits.
    #[must_use]
    pub const fn new(total_limit: u32, per_decision_limit: u32) -> Self {
        Self {
            total_limit,
            per_decision_limit,
            total_spent: 0,
            current_spent: 0,
        }
    }

    /// Resets the per-decision counter; called by the match driver before each
    /// decision.
    pub const fn begin_decision(&mut self) {
        self.current_spent = 0;
    }

    /// Charges `units` of work, failing closed when a limit would be exceeded.
    ///
    /// # Errors
    ///
    /// Returns [`BudgetExhausted`] when the per-decision or total limit would
    /// be exceeded. The per-decision limit is checked first for deterministic
    /// failure reporting.
    pub fn spend(&mut self, units: u32) -> Result<(), BudgetExhausted> {
        if units == 0 {
            return Ok(());
        }
        let per_decision = self.current_spent.checked_add(units);
        if !matches!(per_decision, Some(value) if value <= self.per_decision_limit) {
            return Err(BudgetExhausted {
                dimension: BudgetDimension::PerDecision,
                requested: units,
                used: self.current_spent,
                limit: self.per_decision_limit,
            });
        }
        let total = self.total_spent.checked_add(units);
        if !matches!(total, Some(value) if value <= self.total_limit) {
            return Err(BudgetExhausted {
                dimension: BudgetDimension::Total,
                requested: units,
                used: self.total_spent,
                limit: self.total_limit,
            });
        }
        self.total_spent = total.unwrap_or(self.total_limit);
        self.current_spent = per_decision.unwrap_or(self.per_decision_limit);
        Ok(())
    }

    /// Returns the units spent across all decisions so far.
    #[must_use]
    pub const fn total_spent(&self) -> u32 {
        self.total_spent
    }

    /// Returns the units spent in the current decision so far.
    #[must_use]
    pub const fn current_spent(&self) -> u32 {
        self.current_spent
    }

    /// Returns the total work limit.
    #[must_use]
    pub const fn total_limit(&self) -> u32 {
        self.total_limit
    }

    /// Returns the per-decision work limit.
    #[must_use]
    pub const fn per_decision_limit(&self) -> u32 {
        self.per_decision_limit
    }
}

/// Fail-closed policy adapter error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PolicyError {
    /// A work-unit charge exceeded a budget limit.
    Budget(BudgetExhausted),
    /// A bounded sampler unexpectedly failed.
    Sampling,
    /// A probability exceeded basis-point range.
    InvalidProbability {
        /// Rejected basis-point value.
        basis_points: u16,
    },
    /// A probability ratio was invalid.
    InvalidProbabilityRatio {
        /// Rejected numerator.
        numerator: u32,
        /// Rejected denominator.
        denominator: u32,
    },
    /// An action violated the legal bid range.
    InvalidAction(ActionError),
    /// A declared policy model invariant was violated.
    Model(&'static str),
}

impl std::fmt::Display for PolicyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Budget(error) => write!(f, "{error}"),
            Self::Sampling => f.write_str("policy sampler failed"),
            Self::InvalidProbability { basis_points } => {
                write!(f, "probability {basis_points} exceeds 10000 basis points")
            }
            Self::InvalidProbabilityRatio {
                numerator,
                denominator,
            } => write!(f, "invalid probability ratio {numerator}/{denominator}"),
            Self::InvalidAction(error) => write!(f, "{error}"),
            Self::Model(reason) => write!(f, "policy model invariant failed: {reason}"),
        }
    }
}

impl std::error::Error for PolicyError {}

impl From<BudgetExhausted> for PolicyError {
    fn from(error: BudgetExhausted) -> Self {
        Self::Budget(error)
    }
}

impl From<ActionError> for PolicyError {
    fn from(error: ActionError) -> Self {
        Self::InvalidAction(error)
    }
}

/// One policy decision: a legal bid and the predicted probability that the
/// policy's bid wins the round contract (strictly outbids the opponent; equal
/// bids award no contract).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Decision {
    /// Chosen legal bid.
    pub action: Action,
    /// Predicted probability of winning the round contract.
    pub predicted_round_win: Probability,
}

/// Observation-only policy adapter.
///
/// The policy receives only [`Observation`] and a mutable work budget. It has
/// no handle to the game state, the private market value or the game's random
/// stream; policies own any deterministic decision streams they need. A
/// policy implementation cannot reach a private field through the
/// observation:
///
/// ```compile_fail
/// use policy_eval::game::Observation;
/// use policy_eval::policy::{Decision, DecisionBudget, Policy, PolicyError};
///
/// struct PeekPolicy;
///
/// impl Policy for PeekPolicy {
///     fn id(&self) -> &'static str {
///         "peek-policy"
///     }
///
///     fn decide(
///         &self,
///         observation: &Observation,
///         _budget: &mut DecisionBudget,
///     ) -> Result<Decision, PolicyError> {
///         let _hidden = observation.market_value;
///         Err(PolicyError::Model("unreachable"))
///     }
/// }
/// ```
pub trait Policy: Send + Sync {
    /// Stable policy identifier used in receipts and manifests.
    fn id(&self) -> &'static str;

    /// Chooses one legal action from public observation alone.
    ///
    /// # Errors
    ///
    /// Returns [`PolicyError`] when the policy fails closed, for example on
    /// budget exhaustion.
    fn decide(
        &self,
        observation: &Observation,
        budget: &mut DecisionBudget,
    ) -> Result<Decision, PolicyError>;
}

/// Uniform random observer-only baseline policy.
///
/// The decision stream is derived afresh for every `(round, seat)` from the
/// policy's own `decision_seed`, so the policy holds no mutable state and can
/// be reconstructed after a checkpoint restore.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UniformPolicy {
    decision_seed: u64,
}

impl UniformPolicy {
    /// Creates the policy for a match seed.
    #[must_use]
    pub const fn for_match(match_seed: u64) -> Self {
        Self {
            decision_seed: mix64(match_seed ^ UNIFORM_DOMAIN),
        }
    }

    /// Returns the derived decision-stream seed.
    #[must_use]
    pub const fn decision_seed(&self) -> u64 {
        self.decision_seed
    }

    fn decision_rng(&self, observation: &Observation) -> Rng {
        let key = (u64::from(observation.round) << 8) | observation.seat.index() as u64;
        Rng::from_raw_state(mix64(self.decision_seed ^ key))
    }
}

impl Policy for UniformPolicy {
    fn id(&self) -> &'static str {
        UNIFORM_POLICY_ID
    }

    fn decide(
        &self,
        observation: &Observation,
        budget: &mut DecisionBudget,
    ) -> Result<Decision, PolicyError> {
        budget.spend(1)?;
        let mut rng = self.decision_rng(observation);
        let bid = rng
            .bounded_u64(BID_DOMAIN)
            .map_err(|_| PolicyError::Sampling)? as u16;
        Ok(Decision {
            action: Action::new(bid)?,
            predicted_round_win: Probability::HALF,
        })
    }
}

/// Tunable parameters of the bounded-search heuristic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SearchParameters {
    /// Bid shading applied after the search: the chosen bid is lowered by up
    /// to this many steps without going below zero.
    pub shade: u16,
}

/// Largest shade considered by the tuning grid.
pub const MAX_TUNING_SHADE: u16 = 3;

/// Bounded-search heuristic policy.
///
/// For each public signal the policy enumerates the exact posterior of the
/// hidden market value given the declared synthetic signal model, evaluates
/// every legal bid under the expected payout against a declared
/// uniform-opponent reference model, and picks the highest-scoring bid. Equal
/// scores keep the smallest bid (deterministic tie rule). The search is fully
/// bounded: one work unit for the posterior and one per candidate bid, for
/// [`SEARCH_WORK_UNITS_PER_DECISION`] units per decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchPolicy {
    parameters: SearchParameters,
}

impl SearchPolicy {
    /// Creates a search policy with frozen tunable parameters.
    #[must_use]
    pub const fn new(parameters: SearchParameters) -> Self {
        Self { parameters }
    }

    /// Returns the frozen tunable parameters.
    #[must_use]
    pub const fn parameters(&self) -> SearchParameters {
        self.parameters
    }
}

struct Posterior {
    count: u32,
    sum_value: u32,
}

fn posterior_for_signal(signal: u16) -> Result<Posterior, PolicyError> {
    if signal > MAX_VALUE {
        return Err(PolicyError::Model("public signal outside value range"));
    }
    let mut count = 0_u32;
    let mut sum_value = 0_u32;
    for value in 0..=MAX_VALUE {
        for noise_index in 0..NOISE_SPAN {
            let noise = noise_index as i16 - NOISE_RADIUS;
            let raw = value as i16 + noise;
            let clamped = raw.clamp(0, MAX_VALUE as i16) as u16;
            if clamped == signal {
                count += 1;
                sum_value += u32::from(value);
            }
        }
    }
    if count == 0 {
        return Err(PolicyError::Model("empty public posterior"));
    }
    Ok(Posterior { count, sum_value })
}

impl Policy for SearchPolicy {
    fn id(&self) -> &'static str {
        SEARCH_POLICY_ID
    }

    fn decide(
        &self,
        observation: &Observation,
        budget: &mut DecisionBudget,
    ) -> Result<Decision, PolicyError> {
        budget.spend(1)?;
        let posterior = posterior_for_signal(observation.public_signal)?;
        let count = i64::from(posterior.count);
        let sum_value = i64::from(posterior.sum_value);
        let mut best_bid = 0_u16;
        let mut best_score = i64::MIN;
        for bid in 0..=MAX_BID {
            budget.spend(1)?;
            let bid_value = i64::from(bid);
            // Proportional to `P(win) * (E[value | signal] - bid)` with
            // `P(win) = bid / BID_DOMAIN` under the uniform reference model.
            let score = bid_value * (sum_value - bid_value * count);
            if score > best_score {
                best_score = score;
                best_bid = bid;
            }
        }
        let bid = best_bid.saturating_sub(self.parameters.shade);
        let predicted_round_win = Probability::from_ratio(u32::from(bid), BID_DOMAIN as u32)?;
        Ok(Decision {
            action: Action::new(bid)?,
            predicted_round_win,
        })
    }
}
