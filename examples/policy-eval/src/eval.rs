//! Paired competitive match driver and experiment-executor world.
//!
//! One evaluation run of an arm plays the arm's policy against the other
//! policy in **both** seats of the same matched seed (the perspective swap):
//! the evaluated policy sits in seat 0 for one match and seat 1 for the
//! swapped match, and each match uses a fresh game state and fresh per-match
//! decision budgets. Metrics and resource usage are aggregated over both
//! matches of the run.
//!
//! Search logic stays here in the consumer; the only shared contract is the
//! observation-only [`Policy`] trait from [`crate::policy`].

use std::collections::BTreeMap;

use sim_experiment::executor::{World, WorldOutcome, WorldTask};
use sim_experiment::manifest::{ArmRole, ExperimentManifest, ResourceUsage};

use crate::game::{Action, GameError, GameState, ROUNDS_PER_MATCH, Seat};
use crate::policy::{
    DecisionBudget, Policy, PolicyError, SEARCH_POLICY_ID, SEARCH_WORK_UNITS_PER_DECISION,
    SearchParameters, SearchPolicy, UNIFORM_POLICY_ID, UniformPolicy,
};

/// Metric name: fraction of decisions in which the evaluated bid strictly
/// outbid the opponent (ties count as no win).
pub const METRIC_WIN_RATE: &str = "win_rate";
/// Metric name: deterministic decision work units spent per decision.
pub const METRIC_WORK_UNITS_PER_DECISION: &str = "decision_work_units_per_decision";
/// Metric name: mean game utility earned per decision (winning bid earns
/// `value - bid`, losing or tied decisions earn zero).
pub const METRIC_PAYOFF_PER_DECISION: &str = "payoff_per_decision";
/// Metric name: absolute difference between mean predicted round-win
/// probability in basis points and the observed win rate.
pub const METRIC_CALIBRATION_GAP: &str = "calibration_gap";

/// Manifest arm identifier of the uniform baseline perspective.
pub const CONTROL_ARM_ID: &str = "uniform-baseline";
/// Manifest arm identifier of the bounded-search perspective.
pub const INTERVENTION_ARM_ID: &str = "bounded-search";

/// Per-decision integer work-unit limit shared by both arms.
pub const PER_DECISION_WORK_LIMIT: u32 = SEARCH_WORK_UNITS_PER_DECISION;

/// Integer work-unit limit for one match (one policy, one seat).
pub const MATCH_WORK_LIMIT: u32 = PER_DECISION_WORK_LIMIT * ROUNDS_PER_MATCH as u32;

/// Integer work-unit limit for one arm run (two seat perspectives).
pub const ARM_WORK_LIMIT: u64 = 2 * MATCH_WORK_LIMIT as u64;

/// Action (decision) limit for one arm run (two seat perspectives).
pub const ARM_ACTION_LIMIT: u64 = 2 * ROUNDS_PER_MATCH as u64;

/// Integer decision-work budget for one match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BudgetLimits {
    /// Total work units allowed for the match.
    pub total_work_units: u32,
    /// Work units allowed for any single decision.
    pub per_decision_work_units: u32,
}

impl BudgetLimits {
    /// Default matched limits: [`MATCH_WORK_LIMIT`] total and
    /// [`PER_DECISION_WORK_LIMIT`] per decision.
    pub const MATCH: Self = Self {
        total_work_units: MATCH_WORK_LIMIT,
        per_decision_work_units: PER_DECISION_WORK_LIMIT,
    };
}

/// Which policy a run evaluates as "the evaluated seat".
///
/// The opposing seat always plays the other policy; the search policy uses
/// the frozen [`SearchParameters`] passed to [`play_match`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvaluatedPolicy {
    /// Uniform baseline policy.
    Uniform,
    /// Bounded-search policy with frozen parameters.
    Search,
}

impl EvaluatedPolicy {
    /// Returns the stable policy identifier reported for this perspective.
    #[must_use]
    pub fn policy_id(self) -> &'static str {
        match self {
            Self::Uniform => UNIFORM_POLICY_ID,
            Self::Search => SEARCH_POLICY_ID,
        }
    }
}

/// Side of a match that failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchSide {
    /// The evaluated policy.
    Evaluated,
    /// The opposing policy.
    Opponent,
}

impl MatchSide {
    /// Returns the canonical lowercase code.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Evaluated => "evaluated",
            Self::Opponent => "opponent",
        }
    }
}

/// Fail-closed match failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatchFailure {
    /// A policy adapter failed closed.
    Policy {
        /// Which side failed.
        side: MatchSide,
        /// Adapter error.
        error: PolicyError,
    },
    /// The game engine failed closed.
    Game(GameError),
}

impl MatchFailure {
    /// Returns a stable single-token failure code for world receipts.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::Policy { side, error } => {
                let kind = match error {
                    PolicyError::Budget(_) => "policy_budget_exceeded",
                    PolicyError::Sampling => "policy_sampling_failed",
                    PolicyError::InvalidProbability { .. }
                    | PolicyError::InvalidProbabilityRatio { .. }
                    | PolicyError::InvalidAction(_)
                    | PolicyError::Model(_) => "policy_invalid_decision",
                };
                match side {
                    MatchSide::Evaluated => match kind {
                        "policy_budget_exceeded" => "evaluated_policy_budget_exceeded",
                        "policy_sampling_failed" => "evaluated_policy_sampling_failed",
                        _ => "evaluated_policy_invalid_decision",
                    },
                    MatchSide::Opponent => match kind {
                        "policy_budget_exceeded" => "opponent_policy_budget_exceeded",
                        "policy_sampling_failed" => "opponent_policy_sampling_failed",
                        _ => "opponent_policy_invalid_decision",
                    },
                }
            }
            Self::Game(GameError::Sampling) => "game_sampling_failed",
            Self::Game(GameError::MatchComplete) => "game_match_complete",
        }
    }
}

impl std::fmt::Display for MatchFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Policy { side, error } => {
                write!(f, "{} policy failed: {error}", side.as_str())
            }
            Self::Game(error) => write!(f, "game failed: {error}"),
        }
    }
}

impl std::error::Error for MatchFailure {}

/// Totals observed for one evaluated policy across both seat perspectives of
/// one matched seed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PerspectiveTotals {
    /// Decisions taken by the evaluated policy (both seatings).
    pub decisions: u32,
    /// Decisions in which the evaluated bid strictly outbid the opponent.
    pub wins: u32,
    /// Decisions with equal bids (no contract).
    pub ties: u32,
    /// Decisions in which the opponent strictly outbid the evaluated bid.
    pub losses: u32,
    /// Sum of predicted round-win probabilities in basis points.
    pub predicted_basis_points_sum: u64,
    /// Deterministic decision work units spent by the evaluated policy.
    pub work_units_spent: u32,
    /// Accumulated utility of the evaluated policy across both matches.
    pub payoff: i32,
}

impl PerspectiveTotals {
    /// All-zero totals used before merging seat perspectives.
    pub const ZERO: Self = Self {
        decisions: 0,
        wins: 0,
        ties: 0,
        losses: 0,
        predicted_basis_points_sum: 0,
        work_units_spent: 0,
        payoff: 0,
    };

    /// Merges another observation of the same policy into these totals.
    pub fn merge(&mut self, other: &Self) {
        self.decisions += other.decisions;
        self.wins += other.wins;
        self.ties += other.ties;
        self.losses += other.losses;
        self.predicted_basis_points_sum += other.predicted_basis_points_sum;
        self.work_units_spent += other.work_units_spent;
        self.payoff += other.payoff;
    }

    /// Returns the resource usage reported to the experiment executor.
    ///
    /// The executor's integer `cpu_millis` budget slot carries deterministic
    /// decision work units charged by the policy adapters; no wall clock is
    /// read. `actions` carries the integer decision count.
    #[must_use]
    pub const fn resource_usage(&self) -> ResourceUsage {
        ResourceUsage {
            cpu_millis: self.work_units_spent as u64,
            actions: self.decisions as u64,
        }
    }

    /// Returns the observed win rate over both seat perspectives.
    #[must_use]
    pub fn win_rate(&self) -> f64 {
        f64::from(self.wins) / f64::from(self.decisions)
    }

    /// Returns the deterministic work units spent per decision.
    #[must_use]
    pub fn work_units_per_decision(&self) -> f64 {
        f64::from(self.work_units_spent) / f64::from(self.decisions)
    }

    /// Returns the mean game utility earned per decision.
    #[must_use]
    pub fn payoff_per_decision(&self) -> f64 {
        f64::from(self.payoff) / f64::from(self.decisions)
    }

    /// Returns the mean predicted round-win probability in `[0, 1]`.
    #[must_use]
    pub fn mean_predicted_win_probability(&self) -> f64 {
        self.predicted_basis_points_sum as f64 / (f64::from(self.decisions) * 10_000.0)
    }

    /// Returns the absolute calibration gap between mean predicted and
    /// observed round-win probability.
    #[must_use]
    pub fn calibration_gap(&self) -> f64 {
        (self.mean_predicted_win_probability() - self.win_rate()).abs()
    }

    /// Returns the declared metric map for this arm run.
    #[must_use]
    pub fn metrics(&self) -> BTreeMap<String, f64> {
        let mut metrics = BTreeMap::new();
        metrics.insert(METRIC_WIN_RATE.to_owned(), self.win_rate());
        metrics.insert(
            METRIC_WORK_UNITS_PER_DECISION.to_owned(),
            self.work_units_per_decision(),
        );
        metrics.insert(
            METRIC_PAYOFF_PER_DECISION.to_owned(),
            self.payoff_per_decision(),
        );
        metrics.insert(METRIC_CALIBRATION_GAP.to_owned(), self.calibration_gap());
        metrics
    }
}

/// Plays one match with `evaluated` in `evaluated_seat` against the opposing
/// policy on the same seed.
///
/// Each policy receives its own fresh [`DecisionBudget`] for this match. Both
/// policies must decide before either bid is revealed (simultaneous move).
///
/// # Errors
///
/// Returns [`MatchFailure`] when either policy fails closed or the game
/// rejects a round.
pub fn play_match(
    seed: u64,
    evaluated_seat: Seat,
    evaluated: EvaluatedPolicy,
    search: SearchParameters,
    limits: BudgetLimits,
) -> Result<PerspectiveTotals, MatchFailure> {
    let uniform = UniformPolicy::for_match(seed);
    let search_policy = SearchPolicy::new(search);
    let (evaluated_policy, opponent_policy): (&dyn Policy, &dyn Policy) = match evaluated {
        EvaluatedPolicy::Uniform => (&uniform, &search_policy),
        EvaluatedPolicy::Search => (&search_policy, &uniform),
    };
    let mut state = GameState::new(seed).map_err(MatchFailure::Game)?;
    let mut evaluated_budget =
        DecisionBudget::new(limits.total_work_units, limits.per_decision_work_units);
    let mut opponent_budget =
        DecisionBudget::new(limits.total_work_units, limits.per_decision_work_units);
    let opponent_seat = evaluated_seat.opponent();
    let mut totals = PerspectiveTotals::ZERO;
    while !state.is_terminal() {
        let evaluated_observation = state.observation(evaluated_seat);
        let opponent_observation = state.observation(opponent_seat);
        evaluated_budget.begin_decision();
        let evaluated_decision = evaluated_policy
            .decide(&evaluated_observation, &mut evaluated_budget)
            .map_err(|error| MatchFailure::Policy {
                side: MatchSide::Evaluated,
                error,
            })?;
        opponent_budget.begin_decision();
        let opponent_decision = opponent_policy
            .decide(&opponent_observation, &mut opponent_budget)
            .map_err(|error| MatchFailure::Policy {
                side: MatchSide::Opponent,
                error,
            })?;
        let mut actions = [Action::ZERO; 2];
        actions[evaluated_seat.index()] = evaluated_decision.action;
        actions[opponent_seat.index()] = opponent_decision.action;
        let resolution = state.resolve_round(actions).map_err(MatchFailure::Game)?;
        totals.decisions += 1;
        totals.predicted_basis_points_sum +=
            u64::from(evaluated_decision.predicted_round_win.basis_points());
        match resolution.winner {
            Some(winner) if winner == evaluated_seat => totals.wins += 1,
            None => totals.ties += 1,
            Some(_) => totals.losses += 1,
        }
        totals.payoff += resolution.payoffs[evaluated_seat.index()];
    }
    totals.work_units_spent = evaluated_budget.total_spent();
    Ok(totals)
}

/// Evaluates `evaluated` against the opposing policy on both seat
/// perspectives of `seed`.
///
/// # Errors
///
/// Returns [`MatchFailure`] if either seat perspective fails closed.
pub fn evaluate_policy_pair(
    seed: u64,
    evaluated: EvaluatedPolicy,
    search: SearchParameters,
    limits: BudgetLimits,
) -> Result<PerspectiveTotals, MatchFailure> {
    let first = play_match(seed, Seat::Zero, evaluated, search, limits)?;
    let second = play_match(seed, Seat::One, evaluated, search, limits)?;
    let mut totals = first;
    totals.merge(&second);
    Ok(totals)
}

/// Experiment executor world for this study.
///
/// The control arm evaluates the uniform baseline perspective and the
/// intervention arm evaluates the bounded-search perspective; both arms play
/// the same matchup on the task seed and swap seat perspectives internally.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolicyWorld {
    /// Frozen bounded-search parameters used by both arms.
    pub search: SearchParameters,
    /// Match decision-work limits enforced by the policy adapters.
    pub limits: BudgetLimits,
}

impl World for PolicyWorld {
    fn run(&self, _manifest: &ExperimentManifest, task: &WorldTask) -> WorldOutcome {
        let evaluated = match task.arm {
            ArmRole::Control => EvaluatedPolicy::Uniform,
            ArmRole::Intervention => EvaluatedPolicy::Search,
        };
        match evaluate_policy_pair(task.seed(), evaluated, self.search, self.limits) {
            Ok(totals) => WorldOutcome::completed(totals.metrics(), totals.resource_usage()),
            Err(failure) => WorldOutcome::failed(
                failure.code(),
                ResourceUsage {
                    cpu_millis: 0,
                    actions: 0,
                },
            ),
        }
    }
}
