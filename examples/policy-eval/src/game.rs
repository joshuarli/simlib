//! Synthetic two-player hidden-value bidding game.
//!
//! The game is independently authored for this example. Each match runs a
//! fixed number of simultaneous-move rounds over a small integer bid domain:
//!
//! 1. The game privately draws a hidden market value in `0..=MAX_VALUE` and a
//!    noise term in `-NOISE_RADIUS..=NOISE_RADIUS`, then publishes the clamped
//!    signal `clamp(value + noise, 0, MAX_VALUE)`.
//! 2. Both seats choose a bid in `0..=MAX_BID` from the public signal alone.
//!    The bids are simultaneous: neither seat sees the other's bid.
//! 3. The strictly higher bid wins the round contract and earns
//!    `value - bid` utility; the lower bid earns nothing; equal bids award no
//!    contract to either seat (deterministic tie rule). Utility is therefore
//!    not constant-sum, only "zero-sum-ish".
//!
//! Private state (the hidden value, the game's private stream and accumulated
//! scores) lives in [`GameState`]. The only game view a policy ever receives
//! is [`Observation`], a distinct public struct that holds the round index,
//! the seat and the published signal and has no reference or accessor into
//! `GameState`. See [`crate::policy::Policy`] for the compile-time boundary.

use sim_core::rng::{Rng, mix64};

/// Largest legal bid, inclusive.
pub const MAX_BID: u16 = 10;

/// Number of legal bids (`0..=MAX_BID`).
pub const BID_DOMAIN: u64 = MAX_BID as u64 + 1;

/// Largest hidden market value, inclusive.
pub const MAX_VALUE: u16 = 10;

/// Number of hidden values (`0..=MAX_VALUE`).
pub const VALUE_DOMAIN: u64 = MAX_VALUE as u64 + 1;

/// Radius of the additive public-signal noise.
pub const NOISE_RADIUS: i16 = 2;

/// Number of noise terms (`-NOISE_RADIUS..=NOISE_RADIUS`).
pub const NOISE_SPAN: u16 = (NOISE_RADIUS * 2 + 1) as u16;

/// Rounds played in one match.
pub const ROUNDS_PER_MATCH: u16 = 24;

/// Consumer-owned domain tag for the game's private stream.
const GAME_STREAM_DOMAIN: u64 = 0x4741_4D45_5354_5201;

/// Version byte of the canonical game-state payload.
const STATE_PAYLOAD_VERSION: u8 = 1;

/// Canonical payload length in bytes.
pub(crate) const STATE_PAYLOAD_LEN: usize = 1 + 2 + 2 + 2 + 8 + 8 + 4 + 4;

/// A seat in a two-player match.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Seat {
    /// First seat.
    Zero,
    /// Second seat.
    One,
}

impl Seat {
    /// Returns the zero-based seat index.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Zero => 0,
            Self::One => 1,
        }
    }

    /// Returns the other seat.
    #[must_use]
    pub const fn opponent(self) -> Self {
        match self {
            Self::Zero => Self::One,
            Self::One => Self::Zero,
        }
    }

    /// Returns the seat for a zero-based index.
    #[must_use]
    pub const fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::Zero),
            1 => Some(Self::One),
            _ => None,
        }
    }

    /// Returns the canonical seat code used in reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Zero => "seat0",
            Self::One => "seat1",
        }
    }
}

/// Public observation handed to a policy.
///
/// Every field is public information shared by both seats at decision time.
/// The struct is deliberately disjoint from [`GameState`]: it carries no
/// hidden market value, no game stream state and no score, and no method
/// reaches back into the game state. This is the only game input a policy
/// receives.
///
/// Private state is not reachable through an observation, as this
/// `compile_fail` proof records:
///
/// ```compile_fail
/// use policy_eval::game::Observation;
///
/// fn read_hidden_value(observation: &Observation) -> u16 {
///     observation.market_value
/// }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Observation {
    /// Zero-based round index within the match.
    pub round: u16,
    /// Total rounds in the match.
    pub rounds_total: u16,
    /// Seat that must decide.
    pub seat: Seat,
    /// Published noisy signal of this round's hidden value.
    pub public_signal: u16,
}

/// A validated legal bid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Action {
    bid: u16,
}

impl Action {
    /// The lowest legal bid (`0`).
    pub const ZERO: Self = Self { bid: 0 };

    /// Wraps a bid, rejecting values outside `0..=MAX_BID`.
    ///
    /// # Errors
    ///
    /// Returns [`ActionError::BidOutOfRange`] when `bid > MAX_BID`.
    pub fn new(bid: u16) -> Result<Self, ActionError> {
        if bid > MAX_BID {
            return Err(ActionError::BidOutOfRange { bid });
        }
        Ok(Self { bid })
    }

    /// Returns the bid value.
    #[must_use]
    pub const fn bid(self) -> u16 {
        self.bid
    }
}

/// Illegal action construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionError {
    /// Bid exceeded [`MAX_BID`].
    BidOutOfRange {
        /// Rejected bid.
        bid: u16,
    },
}

impl std::fmt::Display for ActionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BidOutOfRange { bid } => {
                write!(f, "bid {bid} exceeds legal maximum {MAX_BID}")
            }
        }
    }
}

impl std::error::Error for ActionError {}

/// Match engine failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameError {
    /// The game's deterministic stream rejected its declared nonzero bound.
    Sampling,
    /// A round was resolved after the terminal round.
    MatchComplete,
}

impl std::fmt::Display for GameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Sampling => f.write_str("game sampling stream rejected a declared bound"),
            Self::MatchComplete => f.write_str("match already completed all rounds"),
        }
    }
}

impl std::error::Error for GameError {}

/// Canonical game-state payload codec failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateCodecError {
    /// Payload length did not match the fixed canonical layout.
    Length {
        /// Expected byte length.
        expected: usize,
        /// Observed byte length.
        found: usize,
    },
    /// Payload version byte was not supported.
    UnsupportedVersion {
        /// Observed version byte.
        found: u8,
    },
    /// A decoded field violated a game invariant.
    InvalidField {
        /// Field name.
        field: &'static str,
    },
}

impl std::fmt::Display for StateCodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Length { expected, found } => {
                write!(
                    f,
                    "game-state payload is {found} bytes, expected {expected}"
                )
            }
            Self::UnsupportedVersion { found } => {
                write!(f, "unsupported game-state payload version {found}")
            }
            Self::InvalidField { field } => write!(f, "invalid game-state field {field}"),
        }
    }
}

impl std::error::Error for StateCodecError {}

/// Outcome of resolving one simultaneous round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoundResolution {
    /// Zero-based round index resolved.
    pub round: u16,
    /// Bids supplied by `[seat0, seat1]`.
    pub bids: [u16; 2],
    /// Strictly higher bidder, or `None` for a tie (no contract awarded).
    pub winner: Option<Seat>,
    /// Utility awarded to `[seat0, seat1]` this round.
    pub payoffs: [i32; 2],
}

/// Authoritative state of one match, including private market state.
///
/// The hidden market value, the private stream and both scores are private
/// fields. Policies never receive this type; only the match driver and the
/// replay checkpoint hooks read it. The private fields are unreachable from
/// outside this module:
///
/// ```compile_fail
/// use policy_eval::game::GameState;
///
/// fn peek_hidden_value(state: &GameState) -> u16 {
///     state.market_value
/// }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GameState {
    round_index: u16,
    market_value: u16,
    public_signal: u16,
    stream: Rng,
    scores: [i32; 2],
}

impl GameState {
    /// Starts a match for `seed` and draws the first round's hidden state.
    ///
    /// # Errors
    ///
    /// Returns [`GameError::Sampling`] only if a declared nonzero bound is
    /// rejected, which cannot happen for the fixed domains.
    pub fn new(seed: u64) -> Result<Self, GameError> {
        let mut state = Self {
            round_index: 0,
            market_value: 0,
            public_signal: 0,
            stream: Rng::from_raw_state(mix64(seed ^ GAME_STREAM_DOMAIN)),
            scores: [0, 0],
        };
        state.draw_round()?;
        Ok(state)
    }

    fn draw_round(&mut self) -> Result<(), GameError> {
        let value = self
            .stream
            .bounded_u64(VALUE_DOMAIN)
            .map_err(|_| GameError::Sampling)? as u16;
        let noise_index = self
            .stream
            .bounded_u64(NOISE_SPAN as u64)
            .map_err(|_| GameError::Sampling)? as i16;
        let noise = noise_index - NOISE_RADIUS;
        let clamped = (value as i16 + noise).clamp(0, MAX_VALUE as i16) as u16;
        self.market_value = value;
        self.public_signal = clamped;
        Ok(())
    }

    /// Returns the zero-based index of the current round.
    #[must_use]
    pub const fn round(&self) -> u16 {
        self.round_index
    }

    /// Returns the number of rounds not yet resolved.
    #[must_use]
    pub const fn remaining_rounds(&self) -> u16 {
        ROUNDS_PER_MATCH - self.round_index
    }

    /// Returns whether all rounds are resolved.
    #[must_use]
    pub const fn is_terminal(&self) -> bool {
        self.round_index >= ROUNDS_PER_MATCH
    }

    /// Returns the accumulated scores `[seat0, seat1]`.
    #[must_use]
    pub const fn scores(&self) -> [i32; 2] {
        self.scores
    }

    /// Returns the published signal of the current round.
    #[must_use]
    pub const fn public_signal(&self) -> u16 {
        self.public_signal
    }

    /// Returns the public observation for `seat` in the current round.
    #[must_use]
    pub const fn observation(&self, seat: Seat) -> Observation {
        Observation {
            round: self.round_index,
            rounds_total: ROUNDS_PER_MATCH,
            seat,
            public_signal: self.public_signal,
        }
    }

    /// Resolves the current round from both seats' simultaneous bids and
    /// advances to the next round, drawing its hidden state.
    ///
    /// # Errors
    ///
    /// Returns [`GameError::MatchComplete`] when called after the final
    /// round has been resolved, or [`GameError::Sampling`] when the stream
    /// rejects a declared bound.
    pub fn resolve_round(&mut self, actions: [Action; 2]) -> Result<RoundResolution, GameError> {
        if self.is_terminal() {
            return Err(GameError::MatchComplete);
        }
        let round = self.round_index;
        let bids = [actions[0].bid, actions[1].bid];
        let winner = if bids[0] > bids[1] {
            Some(Seat::Zero)
        } else if bids[1] > bids[0] {
            Some(Seat::One)
        } else {
            None
        };
        let mut payoffs = [0_i32; 2];
        if let Some(winner) = winner {
            let index = winner.index();
            let payoff = i32::from(self.market_value) - i32::from(bids[index]);
            payoffs[index] = payoff;
            self.scores[index] += payoff;
        }
        self.round_index += 1;
        if self.round_index < ROUNDS_PER_MATCH {
            self.draw_round()?;
        }
        Ok(RoundResolution {
            round,
            bids,
            winner,
            payoffs,
        })
    }

    pub(crate) fn encode_state_bytes(&self) -> [u8; STATE_PAYLOAD_LEN] {
        let mut out = [0_u8; STATE_PAYLOAD_LEN];
        let mut offset = 0;
        out[offset] = STATE_PAYLOAD_VERSION;
        offset += 1;
        out[offset..offset + 2].copy_from_slice(&self.round_index.to_le_bytes());
        offset += 2;
        out[offset..offset + 2].copy_from_slice(&self.market_value.to_le_bytes());
        offset += 2;
        out[offset..offset + 2].copy_from_slice(&self.public_signal.to_le_bytes());
        offset += 2;
        out[offset..offset + 8].copy_from_slice(&self.stream.raw_state().to_le_bytes());
        offset += 8;
        out[offset..offset + 8].copy_from_slice(&self.stream.draws().to_le_bytes());
        offset += 8;
        out[offset..offset + 4].copy_from_slice(&self.scores[0].to_le_bytes());
        offset += 4;
        out[offset..offset + 4].copy_from_slice(&self.scores[1].to_le_bytes());
        out
    }

    pub(crate) fn decode_state_bytes(payload: &[u8]) -> Result<Self, StateCodecError> {
        if payload.len() != STATE_PAYLOAD_LEN {
            return Err(StateCodecError::Length {
                expected: STATE_PAYLOAD_LEN,
                found: payload.len(),
            });
        }
        if payload[0] != STATE_PAYLOAD_VERSION {
            return Err(StateCodecError::UnsupportedVersion { found: payload[0] });
        }
        let mut offset = 1;
        let round_index = read_u16(payload, &mut offset);
        let market_value = read_u16(payload, &mut offset);
        let public_signal = read_u16(payload, &mut offset);
        let state = read_u64(payload, &mut offset);
        let draws = read_u64(payload, &mut offset);
        let score0 = read_i32(payload, &mut offset);
        let score1 = read_i32(payload, &mut offset);
        if round_index > ROUNDS_PER_MATCH {
            return Err(StateCodecError::InvalidField {
                field: "round_index",
            });
        }
        if market_value > MAX_VALUE {
            return Err(StateCodecError::InvalidField {
                field: "market_value",
            });
        }
        if public_signal > MAX_VALUE {
            return Err(StateCodecError::InvalidField {
                field: "public_signal",
            });
        }
        Ok(Self {
            round_index,
            market_value,
            public_signal,
            stream: Rng::restore(state, draws),
            scores: [score0, score1],
        })
    }

    pub(crate) fn validate_state(&self) -> Result<(), StateCodecError> {
        if self.round_index > ROUNDS_PER_MATCH {
            return Err(StateCodecError::InvalidField {
                field: "round_index",
            });
        }
        if self.market_value > MAX_VALUE {
            return Err(StateCodecError::InvalidField {
                field: "market_value",
            });
        }
        if self.public_signal > MAX_VALUE {
            return Err(StateCodecError::InvalidField {
                field: "public_signal",
            });
        }
        Ok(())
    }

    pub(crate) fn rng_state_bytes(&self) -> [u8; 16] {
        let mut out = [0_u8; 16];
        out[..8].copy_from_slice(&self.stream.raw_state().to_le_bytes());
        out[8..].copy_from_slice(&self.stream.draws().to_le_bytes());
        out
    }
}

fn read_u16(payload: &[u8], offset: &mut usize) -> u16 {
    let mut bytes = [0_u8; 2];
    bytes.copy_from_slice(&payload[*offset..*offset + 2]);
    *offset += 2;
    u16::from_le_bytes(bytes)
}

fn read_u64(payload: &[u8], offset: &mut usize) -> u64 {
    let mut bytes = [0_u8; 8];
    bytes.copy_from_slice(&payload[*offset..*offset + 8]);
    *offset += 8;
    u64::from_le_bytes(bytes)
}

fn read_i32(payload: &[u8], offset: &mut usize) -> i32 {
    let mut bytes = [0_u8; 4];
    bytes.copy_from_slice(&payload[*offset..*offset + 4]);
    *offset += 4;
    i32::from_le_bytes(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::{DecisionBudget, Policy, SearchParameters, SearchPolicy, UniformPolicy};

    fn injected_state(
        round_index: u16,
        market_value: u16,
        public_signal: u16,
        seed: u64,
    ) -> GameState {
        GameState {
            round_index,
            market_value,
            public_signal,
            stream: Rng::from_raw_state(seed),
            scores: [0, 0],
        }
    }

    #[test]
    fn observations_and_decisions_are_invariant_across_private_information_sets() {
        // Same public information set (round, seat, published signal) with
        // different hidden values, private streams and scores: observations and
        // both policies' decisions must be identical. The sweep covers every
        // round, signal and hidden value, and checks the private state differs.
        for round in 0..ROUNDS_PER_MATCH {
            for signal in 0..=MAX_VALUE {
                let base = injected_state(round, 0, signal, 0x1111);
                assert_eq!(base.market_value, 0);
                for value in 1..=MAX_VALUE {
                    let other = injected_state(round, value, signal, 0x2222 + u64::from(value));
                    assert_ne!(base, other);
                    assert_eq!(other.market_value, value);
                    for seat in [Seat::Zero, Seat::One] {
                        let base_obs = base.observation(seat);
                        let other_obs = other.observation(seat);
                        assert_eq!(base_obs, other_obs);

                        let uniform = UniformPolicy::for_match(42);
                        let search = SearchPolicy::new(SearchParameters { shade: 1 });
                        for policy in [&uniform as &dyn Policy, &search as &dyn Policy] {
                            let mut base_budget = DecisionBudget::new(100, 20);
                            let mut other_budget = DecisionBudget::new(100, 20);
                            let base_decision = policy
                                .decide(&base_obs, &mut base_budget)
                                .expect("base decision");
                            let other_decision = policy
                                .decide(&other_obs, &mut other_budget)
                                .expect("other decision");
                            assert_eq!(base_decision, other_decision);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn winning_bid_pays_hidden_value_minus_bid() {
        let mut state = injected_state(0, 7, 7, 5);
        let resolution = state
            .resolve_round([Action::new(3).expect("bid"), Action::new(8).expect("bid")])
            .expect("resolve");
        assert_eq!(resolution.winner, Some(Seat::One));
        assert_eq!(resolution.payoffs, [0, -1]);
        assert_eq!(state.scores(), [0, -1]);

        let mut state = injected_state(0, 9, 9, 5);
        let resolution = state
            .resolve_round([Action::new(2).expect("bid"), Action::new(8).expect("bid")])
            .expect("resolve");
        assert_eq!(resolution.winner, Some(Seat::One));
        assert_eq!(resolution.payoffs, [0, 1]);
        assert_eq!(state.scores(), [0, 1]);
    }

    #[test]
    fn game_state_payload_round_trips_and_rejects_corruption() {
        let mut state = GameState::new(1234).expect("state");
        for _ in 0..4 {
            state
                .resolve_round([Action::new(3).expect("bid"), Action::new(6).expect("bid")])
                .expect("resolve");
        }
        let bytes = state.encode_state_bytes();
        let decoded = GameState::decode_state_bytes(&bytes).expect("decode");
        assert_eq!(decoded, state);

        let mut truncated = bytes.to_vec();
        truncated.pop();
        assert_eq!(
            GameState::decode_state_bytes(&truncated),
            Err(StateCodecError::Length {
                expected: STATE_PAYLOAD_LEN,
                found: STATE_PAYLOAD_LEN - 1,
            })
        );

        let mut bad_version = bytes;
        bad_version[0] = 9;
        assert_eq!(
            GameState::decode_state_bytes(&bad_version),
            Err(StateCodecError::UnsupportedVersion { found: 9 })
        );

        let mut bad_signal = bytes;
        bad_signal[5..7].copy_from_slice(&(MAX_VALUE + 1).to_le_bytes());
        assert_eq!(
            GameState::decode_state_bytes(&bad_signal),
            Err(StateCodecError::InvalidField {
                field: "public_signal"
            })
        );
    }
}
