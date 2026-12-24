//! Independent fixtures and property tests for `sim_core::ids` and
//! `sim_core::fixed`.
//!
//! Arithmetic expectations are hand-computed exact integers. The randomized
//! tests compare every public operation against a deliberately different
//! reference implementation built on `i128` Euclidean division rather than
//! the library's signed truncating-division algorithm.

use sim_core::fixed::{FixedI64, NumericError, Rounding, div_round_i64, mul_div_round_i64};
use sim_core::ids::{Arena, ArenaError, GenerationalId};

const ALL_ROUNDINGS: [Rounding; 5] = [
    Rounding::Truncate,
    Rounding::Floor,
    Rounding::Ceil,
    Rounding::HalfEven,
    Rounding::HalfAwayFromZero,
];

type Outcomes = [Result<i64, NumericError>; 5];

const fn ok(value: i64) -> Result<i64, NumericError> {
    Ok(value)
}

const OVER: Result<i64, NumericError> = Err(NumericError::Overflow);
const ZERO_DIV: Result<i64, NumericError> = Err(NumericError::DivisionByZero);

fn raw_of<const FRAC_BITS: u32>(
    result: Result<FixedI64<FRAC_BITS>, NumericError>,
) -> Result<i64, NumericError> {
    result.map(FixedI64::raw)
}

fn raw_opt<const FRAC_BITS: u32>(result: Result<FixedI64<FRAC_BITS>, NumericError>) -> Option<i64> {
    result.ok().map(FixedI64::raw)
}

fn to_i64(value: Result<i128, NumericError>) -> Result<i64, NumericError> {
    match value {
        Ok(value) => i64::try_from(value).map_err(|_| NumericError::Overflow),
        Err(error) => Err(error),
    }
}

/// Independent exact-rounding oracle using Euclidean division.
///
/// The test inputs are derived from `i64` values, so negating a negative
/// denominator in `i128` is always exact.
fn oracle_div_round(numer: i128, denom: i128, rounding: Rounding) -> Result<i128, NumericError> {
    if denom == 0 {
        return Err(NumericError::DivisionByZero);
    }
    let (n, d) = if denom < 0 {
        (
            numer.checked_neg().ok_or(NumericError::Overflow)?,
            denom.checked_neg().ok_or(NumericError::Overflow)?,
        )
    } else {
        (numer, denom)
    };
    let floor = n.div_euclid(d);
    let remainder = n.rem_euclid(d);
    let ceil = if remainder == 0 {
        floor
    } else {
        floor.checked_add(1).ok_or(NumericError::Overflow)?
    };
    let rounded = match rounding {
        Rounding::Truncate => {
            if n >= 0 {
                floor
            } else {
                ceil
            }
        }
        Rounding::Floor => floor,
        Rounding::Ceil => ceil,
        Rounding::HalfEven | Rounding::HalfAwayFromZero => {
            if remainder == 0 {
                floor
            } else {
                let twice = remainder * 2;
                match twice.cmp(&d) {
                    core::cmp::Ordering::Less => floor,
                    core::cmp::Ordering::Greater => ceil,
                    core::cmp::Ordering::Equal => match rounding {
                        Rounding::HalfEven => {
                            if floor & 1 == 0 {
                                floor
                            } else {
                                ceil
                            }
                        }
                        Rounding::HalfAwayFromZero => {
                            if n >= 0 {
                                ceil
                            } else {
                                floor
                            }
                        }
                        _ => unreachable!("handled above"),
                    },
                }
            }
        }
    };
    Ok(rounded)
}

fn oracle_div_i64(numer: i64, denom: i64, rounding: Rounding) -> Result<i64, NumericError> {
    to_i64(oracle_div_round(
        i128::from(numer),
        i128::from(denom),
        rounding,
    ))
}

fn oracle_mul_div_i64(
    value: i64,
    numer: i64,
    denom: i64,
    rounding: Rounding,
) -> Result<i64, NumericError> {
    let product = i128::from(value) * i128::from(numer);
    to_i64(oracle_div_round(product, i128::from(denom), rounding))
}

/// Test-only deterministic SplitMix64 generator for op and input selection.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn index(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound as u64) as usize
    }
}

const EDGES: [i64; 22] = [
    0,
    1,
    -1,
    2,
    -2,
    3,
    -3,
    5,
    -5,
    1000,
    -1000,
    2_147_483_647,
    -2_147_483_648,
    i64::MAX,
    i64::MAX - 1,
    i64::MIN,
    i64::MIN + 1,
    i64::MAX / 2,
    i64::MIN / 2,
    4_294_967_295,
    -4_294_967_296,
    67_280_421_310_721,
];

fn pick_i64(rng: &mut SplitMix64) -> i64 {
    match rng.next_u64() % 4 {
        0 => EDGES[rng.index(EDGES.len())],
        1 => i64::from(rng.next_u64() as i32),
        2 => i64::from(rng.next_u64() as u16) - 32_768,
        _ => rng.next_u64() as i64,
    }
}

fn pick_rounding(rng: &mut SplitMix64) -> Rounding {
    ALL_ROUNDINGS[rng.index(ALL_ROUNDINGS.len())]
}

#[test]
fn hand_computed_div_rounding_table() {
    let cases: [(i64, i64, Outcomes); 28] = [
        (7, 2, [ok(3), ok(3), ok(4), ok(4), ok(4)]),
        (-7, 2, [ok(-3), ok(-4), ok(-3), ok(-4), ok(-4)]),
        (7, -2, [ok(-3), ok(-4), ok(-3), ok(-4), ok(-4)]),
        (-7, -2, [ok(3), ok(3), ok(4), ok(4), ok(4)]),
        (5, 2, [ok(2), ok(2), ok(3), ok(2), ok(3)]),
        (-5, 2, [ok(-2), ok(-3), ok(-2), ok(-2), ok(-3)]),
        (5, -2, [ok(-2), ok(-3), ok(-2), ok(-2), ok(-3)]),
        (-5, -2, [ok(2), ok(2), ok(3), ok(2), ok(3)]),
        (1, 2, [ok(0), ok(0), ok(1), ok(0), ok(1)]),
        (-1, 2, [ok(0), ok(-1), ok(0), ok(0), ok(-1)]),
        (1, 3, [ok(0), ok(0), ok(1), ok(0), ok(0)]),
        (-1, 3, [ok(0), ok(-1), ok(0), ok(0), ok(0)]),
        (2, 3, [ok(0), ok(0), ok(1), ok(1), ok(1)]),
        (-2, 3, [ok(0), ok(-1), ok(0), ok(-1), ok(-1)]),
        (1, -3, [ok(0), ok(-1), ok(0), ok(0), ok(0)]),
        (-1, -3, [ok(0), ok(0), ok(1), ok(0), ok(0)]),
        (2, -3, [ok(0), ok(-1), ok(0), ok(-1), ok(-1)]),
        (-2, -3, [ok(0), ok(0), ok(1), ok(1), ok(1)]),
        (0, 5, [ok(0), ok(0), ok(0), ok(0), ok(0)]),
        (0, -5, [ok(0), ok(0), ok(0), ok(0), ok(0)]),
        (i64::MAX, 1, [ok(i64::MAX); 5]),
        (i64::MIN, 1, [ok(i64::MIN); 5]),
        (i64::MIN, -1, [OVER; 5]),
        (i64::MAX, -1, [ok(i64::MIN + 1); 5]),
        (
            i64::MAX,
            2,
            [
                ok(4_611_686_018_427_387_903),
                ok(4_611_686_018_427_387_903),
                ok(4_611_686_018_427_387_904),
                ok(4_611_686_018_427_387_904),
                ok(4_611_686_018_427_387_904),
            ],
        ),
        (
            i64::MIN + 1,
            2,
            [
                ok(-4_611_686_018_427_387_903),
                ok(-4_611_686_018_427_387_904),
                ok(-4_611_686_018_427_387_903),
                ok(-4_611_686_018_427_387_904),
                ok(-4_611_686_018_427_387_904),
            ],
        ),
        (i64::MAX, i64::MIN, [ok(0), ok(-1), ok(0), ok(-1), ok(-1)]),
        (i64::MIN, i64::MAX, [ok(-1), ok(-2), ok(-1), ok(-1), ok(-1)]),
    ];

    for (numer, denom, expected) in cases {
        for (index, &rounding) in ALL_ROUNDINGS.iter().enumerate() {
            assert_eq!(
                div_round_i64(numer, denom, rounding),
                expected[index],
                "div {numer} / {denom} with {rounding:?}"
            );
            assert_eq!(
                div_round_i64(numer, denom, rounding),
                oracle_div_i64(numer, denom, rounding),
                "oracle div {numer} / {denom} with {rounding:?}"
            );
        }
    }
}

#[test]
fn division_by_zero_fails_closed_for_every_rounding() {
    let pairs = [
        (0, 0),
        (1, 0),
        (-1, 0),
        (i64::MAX, 0),
        (i64::MIN, 0),
        (i64::MIN + 1, 0),
    ];
    for (numer, denom) in pairs {
        for rounding in ALL_ROUNDINGS {
            assert_eq!(
                div_round_i64(numer, denom, rounding),
                Err(NumericError::DivisionByZero)
            );
            assert_eq!(
                mul_div_round_i64(numer, i64::MAX, denom, rounding),
                Err(NumericError::DivisionByZero)
            );
            assert_eq!(
                FixedI64::<8>::checked_from_ratio(numer, denom, rounding),
                Err(NumericError::DivisionByZero)
            );
        }
    }
}

#[test]
fn hand_computed_mul_div_and_overflow_boundaries() {
    let cases: [(i64, i64, i64, Outcomes); 12] = [
        // Product exceeds i64 but the exact result fits.
        (i64::MAX, 2, 2, [ok(i64::MAX); 5]),
        (i64::MIN, 2, 2, [ok(i64::MIN); 5]),
        (i64::MIN, -2, 2, [OVER; 5]),
        (i64::MIN, -1, 1, [OVER; 5]),
        (0, i64::MIN, i64::MIN, [ok(0); 5]),
        (
            i64::MAX,
            1,
            2,
            [
                ok(4_611_686_018_427_387_903),
                ok(4_611_686_018_427_387_903),
                ok(4_611_686_018_427_387_904),
                ok(4_611_686_018_427_387_904),
                ok(4_611_686_018_427_387_904),
            ],
        ),
        (i64::MIN, 1, 2, [ok(-4_611_686_018_427_387_904); 5]),
        // Exact (i64::MAX + 0.5): trunc/floor fit, ceil/half-even/half-away
        // need 2^63 and overflow.
        (
            4_294_967_295,
            4_294_967_297,
            2,
            [ok(i64::MAX), ok(i64::MAX), OVER, OVER, OVER],
        ),
        // Exact -(i64::MAX + 0.5) = i64::MIN + 0.5; fits because i64::MIN is
        // even, so half-even and half-away take different neighbors.
        (
            -4_294_967_295,
            4_294_967_297,
            2,
            [
                ok(i64::MIN + 1),
                ok(i64::MIN),
                ok(i64::MIN + 1),
                ok(i64::MIN),
                ok(i64::MIN),
            ],
        ),
        // Exact i64::MIN - 0.5 (274_177 * 67_280_421_310_721 = 2^64 + 1):
        // floor and half-away overflow; the others round to i64::MIN.
        (
            -274_177,
            67_280_421_310_721,
            2,
            [ok(i64::MIN), OVER, ok(i64::MIN), ok(i64::MIN), OVER],
        ),
        (i64::MAX, i64::MAX, 1, [OVER; 5]),
        (
            i64::MAX,
            1,
            i64::MIN,
            [ok(0), ok(-1), ok(0), ok(-1), ok(-1)],
        ),
    ];

    for (value, numer, denom, expected) in cases {
        for (index, &rounding) in ALL_ROUNDINGS.iter().enumerate() {
            assert_eq!(
                mul_div_round_i64(value, numer, denom, rounding),
                expected[index],
                "mul_div {value} * {numer} / {denom} with {rounding:?}"
            );
            assert_eq!(
                mul_div_round_i64(value, numer, denom, rounding),
                oracle_mul_div_i64(value, numer, denom, rounding),
                "oracle mul_div {value} * {numer} / {denom} with {rounding:?}"
            );
        }
    }
}

#[test]
fn seeded_rounding_oracle() {
    let mut rng = SplitMix64::new(0x51_4D_30_39_5F_52_4F_55);
    for iteration in 0..4_096 {
        let numer = pick_i64(&mut rng);
        let value = pick_i64(&mut rng);
        let mut denom = pick_i64(&mut rng);
        if denom == 0 {
            denom = EDGES[iteration % EDGES.len()].max(1);
        }
        if iteration % 29 == 0 {
            denom = 0;
        }
        let rounding = pick_rounding(&mut rng);
        assert_eq!(
            div_round_i64(numer, denom, rounding),
            oracle_div_i64(numer, denom, rounding),
            "case {iteration}: div {numer} / {denom} with {rounding:?}"
        );
        assert_eq!(
            mul_div_round_i64(value, numer, denom, rounding),
            oracle_mul_div_i64(value, numer, denom, rounding),
            "case {iteration}: mul_div {value} * {numer} / {denom} with {rounding:?}"
        );
    }
}

#[test]
fn fixed_q2_hand_computed_fixture() {
    type Q2 = FixedI64<2>;
    let raw = |value: i64| Q2::from_raw(value);

    assert_eq!(Q2::default(), raw(0));
    assert_eq!(raw(-3).raw(), -3);
    assert!(raw(1) < raw(2));
    assert!(raw(-2) < raw(-1));

    // checked_from_int: raw = value * 4.
    assert_eq!(Q2::checked_from_int(3).map(Q2::raw), Ok(12));
    assert_eq!(Q2::checked_from_int(-1).map(Q2::raw), Ok(-4));
    assert_eq!(Q2::checked_from_int(0).map(Q2::raw), Ok(0));
    assert_eq!(
        Q2::checked_from_int(2_305_843_009_213_693_951).map(Q2::raw),
        Ok(9_223_372_036_854_775_804)
    );
    assert_eq!(
        Q2::checked_from_int(2_305_843_009_213_693_952),
        Err(NumericError::Overflow)
    );
    assert_eq!(Q2::checked_from_int(i64::MAX), Err(NumericError::Overflow));
    assert_eq!(Q2::checked_from_int(i64::MIN), Err(NumericError::Overflow));

    // checked_from_ratio: raw = round(numer * 4 / denom).
    let ratio_cases: [(i64, i64, Outcomes); 12] = [
        (1, 2, [ok(2); 5]),
        (1, 8, [ok(0), ok(0), ok(1), ok(0), ok(1)]),
        (-1, 8, [ok(0), ok(-1), ok(0), ok(0), ok(-1)]),
        (3, 8, [ok(1), ok(1), ok(2), ok(2), ok(2)]),
        (-3, 8, [ok(-1), ok(-2), ok(-1), ok(-2), ok(-2)]),
        (5, 8, [ok(2), ok(2), ok(3), ok(2), ok(3)]),
        (-5, 8, [ok(-2), ok(-3), ok(-2), ok(-2), ok(-3)]),
        (1, 3, [ok(1), ok(1), ok(2), ok(1), ok(1)]),
        (2, 3, [ok(2), ok(2), ok(3), ok(3), ok(3)]),
        (1, -8, [ok(0), ok(-1), ok(0), ok(0), ok(-1)]),
        (i64::MAX, 4, [ok(i64::MAX); 5]),
        (i64::MAX, 1, [OVER; 5]),
    ];
    for (numer, denom, expected) in ratio_cases {
        for (index, &rounding) in ALL_ROUNDINGS.iter().enumerate() {
            assert_eq!(
                raw_of(Q2::checked_from_ratio(numer, denom, rounding)),
                expected[index],
                "from_ratio {numer} / {denom} with {rounding:?}"
            );
        }
    }
    assert_eq!(
        raw_of(Q2::checked_from_ratio(i64::MIN, 1, Rounding::Truncate)),
        OVER
    );
    assert_eq!(
        raw_of(Q2::checked_from_ratio(i64::MIN, -1, Rounding::Truncate)),
        OVER
    );

    // checked_add / checked_sub / checked_neg.
    assert_eq!(raw_of(raw(12).checked_add(raw(-4))), ok(8));
    assert_eq!(raw_of(raw(12).checked_sub(raw(-4))), ok(16));
    assert_eq!(raw(5).checked_neg().map(Q2::raw), Ok(-5));
    assert_eq!(raw(0).checked_neg().map(Q2::raw), Ok(0));
    assert_eq!(
        raw(i64::MAX).checked_add(raw(1)),
        Err(NumericError::Overflow)
    );
    assert_eq!(
        raw(i64::MAX).checked_sub(raw(-1)),
        Err(NumericError::Overflow)
    );
    assert_eq!(
        raw(i64::MIN).checked_add(raw(-1)),
        Err(NumericError::Overflow)
    );
    assert_eq!(
        raw(i64::MIN).checked_sub(raw(1)),
        Err(NumericError::Overflow)
    );
    assert_eq!(raw(i64::MIN).checked_neg(), Err(NumericError::Overflow));

    // checked_mul: raw result = round(a * b / 4).
    let mul_cases: [(i64, i64, Outcomes); 8] = [
        (6, 9, [ok(13), ok(13), ok(14), ok(14), ok(14)]),
        (-6, 9, [ok(-13), ok(-14), ok(-13), ok(-14), ok(-14)]),
        (5, 2, [ok(2), ok(2), ok(3), ok(2), ok(3)]),
        (-5, 2, [ok(-2), ok(-3), ok(-2), ok(-2), ok(-3)]),
        (0, i64::MAX, [ok(0); 5]),
        (i64::MAX, 4, [ok(i64::MAX); 5]),
        (i64::MIN, 4, [ok(i64::MIN); 5]),
        (i64::MIN, 8, [OVER; 5]),
    ];
    for (left, right, expected) in mul_cases {
        for (index, &rounding) in ALL_ROUNDINGS.iter().enumerate() {
            assert_eq!(
                raw_of(raw(left).checked_mul(raw(right), rounding)),
                expected[index],
                "mul {left} * {right} with {rounding:?}"
            );
        }
    }
    assert_eq!(
        raw_of(raw(i64::MAX).checked_mul(raw(5), Rounding::Truncate)),
        OVER
    );
    assert_eq!(
        raw_of(raw(i64::MIN).checked_mul(raw(-4), Rounding::Truncate)),
        OVER
    );

    // checked_div: raw result = round(a * 4 / b).
    let div_cases: [(i64, i64, Outcomes); 9] = [
        (1, 2, [ok(2); 5]),
        (1, 8, [ok(0), ok(0), ok(1), ok(0), ok(1)]),
        (-1, 8, [ok(0), ok(-1), ok(0), ok(0), ok(-1)]),
        (6, 8, [ok(3); 5]),
        (6, -8, [ok(-3); 5]),
        (1, 0, [ZERO_DIV; 5]),
        (i64::MAX, 4, [ok(i64::MAX); 5]),
        (i64::MIN, 8, [ok(-4_611_686_018_427_387_904); 5]),
        (i64::MIN, 4, [ok(i64::MIN); 5]),
    ];
    for (left, right, expected) in div_cases {
        for (index, &rounding) in ALL_ROUNDINGS.iter().enumerate() {
            assert_eq!(
                raw_of(raw(left).checked_div(raw(right), rounding)),
                expected[index],
                "div {left} / {right} with {rounding:?}"
            );
        }
    }
    assert_eq!(
        raw_of(raw(i64::MAX).checked_div(raw(1), Rounding::Truncate)),
        OVER
    );
    assert_eq!(
        raw_of(raw(i64::MIN).checked_div(raw(-4), Rounding::Truncate)),
        OVER
    );

    // checked_mul_ratio: raw result = round(a * numer / denom).
    assert_eq!(
        raw_of(raw(6).checked_mul_ratio(3, 2, Rounding::Truncate)),
        ok(9)
    );
    assert_eq!(
        raw_of(raw(5).checked_mul_ratio(1, 2, Rounding::Truncate)),
        ok(2)
    );
    assert_eq!(
        raw_of(raw(5).checked_mul_ratio(1, 2, Rounding::HalfEven)),
        ok(2)
    );
    assert_eq!(
        raw_of(raw(5).checked_mul_ratio(1, 2, Rounding::HalfAwayFromZero)),
        ok(3)
    );
    assert_eq!(
        raw_of(raw(5).checked_mul_ratio(1, 2, Rounding::Floor)),
        ok(2)
    );
    assert_eq!(
        raw_of(raw(5).checked_mul_ratio(1, 2, Rounding::Ceil)),
        ok(3)
    );
    assert_eq!(
        raw_of(raw(5).checked_mul_ratio(1, 0, Rounding::Truncate)),
        ZERO_DIV
    );
    assert_eq!(
        raw_of(raw(i64::MAX).checked_mul_ratio(2, 1, Rounding::Truncate)),
        OVER
    );
    assert_eq!(
        raw_of(raw(i64::MAX).checked_mul_ratio(1, 2, Rounding::Truncate)),
        ok(4_611_686_018_427_387_903)
    );

    // checked_to_int: raw 6 = 1.5, raw -10 = -2.5.
    let to_int_cases: [(i64, Outcomes); 10] = [
        (2, [ok(0), ok(0), ok(1), ok(0), ok(1)]),
        (-2, [ok(0), ok(-1), ok(0), ok(0), ok(-1)]),
        (6, [ok(1), ok(1), ok(2), ok(2), ok(2)]),
        (-6, [ok(-1), ok(-2), ok(-1), ok(-2), ok(-2)]),
        (10, [ok(2), ok(2), ok(3), ok(2), ok(3)]),
        (-10, [ok(-2), ok(-3), ok(-2), ok(-2), ok(-3)]),
        (0, [ok(0); 5]),
        (3, [ok(0), ok(0), ok(1), ok(1), ok(1)]),
        (-3, [ok(0), ok(-1), ok(0), ok(-1), ok(-1)]),
        (
            i64::MAX,
            [
                ok(2_305_843_009_213_693_951),
                ok(2_305_843_009_213_693_951),
                ok(2_305_843_009_213_693_952),
                ok(2_305_843_009_213_693_952),
                ok(2_305_843_009_213_693_952),
            ],
        ),
    ];
    for (value, expected) in to_int_cases {
        for (index, &rounding) in ALL_ROUNDINGS.iter().enumerate() {
            assert_eq!(
                raw(value).checked_to_int(rounding),
                expected[index],
                "to_int {value} with {rounding:?}"
            );
        }
    }
    assert_eq!(
        raw(i64::MIN).checked_to_int(Rounding::Truncate),
        Ok(-2_305_843_009_213_693_952)
    );
}

#[test]
fn fixed_scale_extremes() {
    // Scale 0 is plain integer arithmetic.
    type Q0 = FixedI64<0>;
    assert_eq!(Q0::checked_from_int(7).map(Q0::raw), Ok(7));
    assert_eq!(Q0::checked_from_int(i64::MAX).map(Q0::raw), Ok(i64::MAX));
    assert_eq!(Q0::checked_from_int(i64::MIN).map(Q0::raw), Ok(i64::MIN));
    assert_eq!(
        raw_of(Q0::checked_from_ratio(7, 2, Rounding::Truncate)),
        ok(3)
    );
    assert_eq!(
        raw_of(Q0::checked_from_ratio(7, 2, Rounding::HalfEven)),
        ok(4)
    );
    // 7 / 3 = 2.333...: truncation, floor and both nearest modes agree on 2.
    let seven_thirds: Outcomes = [ok(2), ok(2), ok(3), ok(2), ok(2)];
    for (index, &rounding) in ALL_ROUNDINGS.iter().enumerate() {
        assert_eq!(
            Q0::from_raw(7)
                .checked_mul(Q0::from_raw(3), rounding)
                .map(Q0::raw),
            Ok(21)
        );
        assert_eq!(Q0::from_raw(7).checked_to_int(rounding), Ok(7));
        assert_eq!(
            Q0::from_raw(7)
                .checked_div(Q0::from_raw(3), rounding)
                .map(Q0::raw),
            seven_thirds[index],
            "scale 0 div 7 / 3 with {rounding:?}"
        );
    }

    // Maximum supported scale 63: raw = value * 2^63.
    type Q63 = FixedI64<63>;
    assert_eq!(Q63::checked_from_int(0).map(Q63::raw), Ok(0));
    assert_eq!(Q63::checked_from_int(1), Err(NumericError::Overflow));
    // -1 * 2^63 is exactly i64::MIN, so the negative endpoint is representable.
    assert_eq!(Q63::checked_from_int(-1).map(Q63::raw), Ok(i64::MIN));
    assert_eq!(
        raw_of(Q63::checked_from_ratio(1, 2, Rounding::HalfEven)),
        ok(4_611_686_018_427_387_904)
    );
    assert_eq!(
        raw_of(Q63::checked_from_ratio(-1, 1, Rounding::Truncate)),
        ok(i64::MIN)
    );
    assert_eq!(
        raw_of(Q63::checked_from_ratio(1, 1, Rounding::Truncate)),
        OVER
    );
    let half = Q63::from_raw(4_611_686_018_427_387_904);
    assert_eq!(
        raw_of(half.checked_mul(half, Rounding::Truncate)),
        ok(2_305_843_009_213_693_952)
    );
    assert_eq!(raw_of(half.checked_div(half, Rounding::Truncate)), OVER);
    assert_eq!(half.checked_to_int(Rounding::HalfEven), Ok(0));
    assert_eq!(half.checked_to_int(Rounding::HalfAwayFromZero), Ok(1));
    assert_eq!(half.checked_to_int(Rounding::Truncate), Ok(0));
    assert_eq!(half.checked_to_int(Rounding::Ceil), Ok(1));
    assert_eq!(half.checked_to_int(Rounding::Floor), Ok(0));
    assert_eq!(
        Q63::from_raw(i64::MAX).checked_to_int(Rounding::HalfEven),
        Ok(1)
    );
    assert_eq!(
        Q63::from_raw(i64::MIN).checked_to_int(Rounding::Truncate),
        Ok(-1)
    );
}

fn check_fixed_scale<const FRAC_BITS: u32>(rng: &mut SplitMix64, cases: usize) {
    let scale = 1i128 << FRAC_BITS;
    for case in 0..cases {
        let raw_a = pick_i64(rng);
        let raw_b = pick_i64(rng);
        let numer = pick_i64(rng);
        let mut denom = pick_i64(rng);
        if denom == 0 {
            denom = 1;
        }
        if case % 37 == 0 {
            denom = 0;
        }
        let rounding = pick_rounding(rng);

        let a = FixedI64::<FRAC_BITS>::from_raw(raw_a);
        let b = FixedI64::<FRAC_BITS>::from_raw(raw_b);

        let expected_add = raw_a.checked_add(raw_b);
        let expected_sub = raw_a.checked_sub(raw_b);
        let expected_neg = raw_a.checked_neg();
        assert_eq!(
            raw_opt(a.checked_add(b)),
            expected_add,
            "scale {FRAC_BITS} case {case}: add {raw_a} + {raw_b}"
        );
        assert_eq!(
            raw_opt(a.checked_sub(b)),
            expected_sub,
            "scale {FRAC_BITS} case {case}: sub {raw_a} - {raw_b}"
        );
        assert_eq!(
            raw_opt(a.checked_neg()),
            expected_neg,
            "scale {FRAC_BITS} case {case}: neg {raw_a}"
        );

        let expected_mul = to_i64(oracle_div_round(
            i128::from(raw_a) * i128::from(raw_b),
            scale,
            rounding,
        ));
        assert_eq!(
            raw_of(a.checked_mul(b, rounding)),
            expected_mul,
            "scale {FRAC_BITS} case {case}: mul {raw_a} * {raw_b} with {rounding:?}"
        );

        let expected_div = if raw_b == 0 {
            Err(NumericError::DivisionByZero)
        } else {
            to_i64(oracle_div_round(
                i128::from(raw_a) << FRAC_BITS,
                i128::from(raw_b),
                rounding,
            ))
        };
        assert_eq!(
            raw_of(a.checked_div(b, rounding)),
            expected_div,
            "scale {FRAC_BITS} case {case}: div {raw_a} / {raw_b} with {rounding:?}"
        );

        let expected_ratio = if denom == 0 {
            Err(NumericError::DivisionByZero)
        } else {
            to_i64(oracle_div_round(
                i128::from(numer) << FRAC_BITS,
                i128::from(denom),
                rounding,
            ))
        };
        assert_eq!(
            raw_of(FixedI64::<FRAC_BITS>::checked_from_ratio(
                numer, denom, rounding
            )),
            expected_ratio,
            "scale {FRAC_BITS} case {case}: from_ratio {numer} / {denom} with {rounding:?}"
        );

        let expected_ratio_scale = if denom == 0 {
            Err(NumericError::DivisionByZero)
        } else {
            to_i64(oracle_div_round(
                i128::from(raw_a) * i128::from(numer),
                i128::from(denom),
                rounding,
            ))
        };
        assert_eq!(
            raw_of(a.checked_mul_ratio(numer, denom, rounding)),
            expected_ratio_scale,
            "scale {FRAC_BITS} case {case}: mul_ratio {raw_a} * {numer} / {denom} with {rounding:?}"
        );

        let expected_to_int = to_i64(oracle_div_round(i128::from(raw_a), scale, rounding));
        assert_eq!(
            a.checked_to_int(rounding),
            expected_to_int,
            "scale {FRAC_BITS} case {case}: to_int {raw_a} with {rounding:?}"
        );
    }
}

#[test]
fn seeded_fixed_point_oracle_across_scales() {
    let mut rng = SplitMix64::new(0x51_4D_30_39_5F_46_49_58);
    check_fixed_scale::<0>(&mut rng, 256);
    check_fixed_scale::<1>(&mut rng, 256);
    check_fixed_scale::<2>(&mut rng, 256);
    check_fixed_scale::<8>(&mut rng, 256);
    check_fixed_scale::<16>(&mut rng, 256);
    check_fixed_scale::<31>(&mut rng, 256);
    check_fixed_scale::<63>(&mut rng, 256);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Goblin {
    hp: u32,
}

#[test]
fn arena_lifecycle_and_stale_id_rejection() {
    let mut arena: Arena<Goblin> = Arena::new();
    assert!(arena.is_empty());
    assert_eq!(arena.len(), 0);
    assert_eq!(arena.slot_count(), 0);
    assert_eq!(arena.generation_limit(), u32::MAX);

    let first = arena.insert(Goblin { hp: 10 }).unwrap();
    let second = arena.insert(Goblin { hp: 20 }).unwrap();
    assert_eq!((first.index(), first.generation()), (0, 0));
    assert_eq!((second.index(), second.generation()), (1, 0));
    assert_eq!(arena.len(), 2);
    assert_eq!(arena.slot_count(), 2);
    assert_eq!(arena.get(first), Some(&Goblin { hp: 10 }));
    assert_eq!(arena.get_mut(first).map(|goblin| goblin.hp), Some(10));
    assert!(arena.contains(first));

    let moved = first;
    arena.get_mut(moved).unwrap().hp = 7;
    assert_eq!(arena.get(first), Some(&Goblin { hp: 7 }));

    assert_eq!(arena.remove(first), Ok(Goblin { hp: 7 }));
    assert_eq!(arena.remove(first), Err(ArenaError::StaleId));
    assert_eq!(arena.get(first), None);
    assert_eq!(arena.get_mut(first), None);
    assert!(!arena.contains(first));
    assert_eq!(arena.len(), 1);

    // Out-of-range and future-generation raw IDs are rejected.
    assert_eq!(
        arena.remove(GenerationalId::<Goblin>::from_raw(99, 0)),
        Err(ArenaError::StaleId)
    );
    assert_eq!(arena.get(GenerationalId::<Goblin>::from_raw(0, 1)), None);
    assert_eq!(
        arena.remove(GenerationalId::<Goblin>::from_raw(0, 1)),
        Err(ArenaError::StaleId)
    );

    // Reuse picks the lowest vacant slot with the bumped generation.
    let reused = arena.insert(Goblin { hp: 30 }).unwrap();
    assert_eq!((reused.index(), reused.generation()), (0, 1));
    assert_eq!(arena.slot_count(), 2);
    assert_eq!(arena.len(), 2);

    // A stale handle still pointing at the reused slot index is rejected and
    // does not disturb the new occupant.
    assert_eq!(arena.remove(first), Err(ArenaError::StaleId));
    assert_eq!(arena.get(reused), Some(&Goblin { hp: 30 }));
    let forged = GenerationalId::<Goblin>::from_raw(0, 0);
    assert_eq!(arena.get(forged), None);
    assert_eq!(arena.remove(forged), Err(ArenaError::StaleId));
    assert_eq!(arena.get(second), Some(&Goblin { hp: 20 }));
}

#[test]
fn arena_deterministic_reuse_and_canonical_iteration() {
    let mut arena: Arena<u32> = Arena::default();
    let ids: [GenerationalId<u32>; 5] = [
        arena.insert(10).unwrap(),
        arena.insert(11).unwrap(),
        arena.insert(12).unwrap(),
        arena.insert(13).unwrap(),
        arena.insert(14).unwrap(),
    ];
    assert_eq!(arena.remove(ids[3]), Ok(13));
    assert_eq!(arena.remove(ids[1]), Ok(11));
    assert_eq!(arena.remove(ids[4]), Ok(14));
    assert_eq!(arena.remove(ids[1]), Err(ArenaError::StaleId));

    // Free slots are {1, 3, 4}; reuse always takes the lowest index first.
    let reused_one = arena.insert(21).unwrap();
    let reused_three = arena.insert(23).unwrap();
    assert_eq!((reused_one.index(), reused_one.generation()), (1, 1));
    assert_eq!((reused_three.index(), reused_three.generation()), (3, 1));
    assert_eq!(arena.len(), 4);
    assert_eq!(arena.slot_count(), 5);

    let expected = [
        (GenerationalId::from_raw(0, 0), 10),
        (GenerationalId::from_raw(1, 1), 21),
        (GenerationalId::from_raw(2, 0), 12),
        (GenerationalId::from_raw(3, 1), 23),
    ];
    let iterated: Vec<(GenerationalId<u32>, u32)> = arena
        .iter_canonical()
        .map(|(id, value)| (id, *value))
        .collect();
    assert_eq!(iterated, expected);

    // IDs order canonically by (index, generation).
    let mut sorted = ids.to_vec();
    sorted.push(reused_one);
    sorted.push(reused_three);
    sorted.sort();
    let sorted_pairs: Vec<(u32, u32)> = sorted
        .iter()
        .map(|id| (id.index(), id.generation()))
        .collect();
    assert_eq!(
        sorted_pairs,
        vec![(0, 0), (1, 0), (1, 1), (2, 0), (3, 0), (3, 1), (4, 0)]
    );

    // Mutable canonical iteration visits the same order and updates in place.
    let visited: Vec<(u32, u32)> = arena
        .iter_canonical_mut()
        .map(|(id, value)| {
            *value += 100;
            (id.index(), id.generation())
        })
        .collect();
    assert_eq!(visited, vec![(0, 0), (1, 1), (2, 0), (3, 1)]);
    assert_eq!(arena.get(ids[0]), Some(&110));
    assert_eq!(arena.get(reused_one), Some(&121));
    assert_eq!(arena.get(ids[2]), Some(&112));
    assert_eq!(arena.get(reused_three), Some(&123));

    // Removing index 0 and inserting fills 0 before the older vacant index 4.
    assert_eq!(arena.remove(ids[0]), Ok(110));
    let reused_zero = arena.insert(30).unwrap();
    assert_eq!((reused_zero.index(), reused_zero.generation()), (0, 1));
    assert_eq!(arena.get(ids[0]), None);
}

#[test]
fn arena_generation_wrap_policy_retires_slots() {
    let mut arena: Arena<u8> = Arena::with_generation_limit(2);
    assert_eq!(arena.generation_limit(), 2);

    let first = arena.insert(1).unwrap();
    assert_eq!((first.index(), first.generation()), (0, 0));
    assert_eq!(arena.remove(first), Ok(1));

    let second = arena.insert(2).unwrap();
    assert_eq!((second.index(), second.generation()), (0, 1));
    assert_eq!(arena.remove(second), Ok(2));

    let third = arena.insert(3).unwrap();
    assert_eq!((third.index(), third.generation()), (0, 2));
    assert_eq!(arena.remove(third), Ok(3));

    // The slot was removed at the generation limit, so it retires. Old IDs
    // (including generation 0) never become valid again.
    for stale in [first, second, third] {
        assert_eq!(arena.get(stale), None);
        assert_eq!(arena.remove(stale), Err(ArenaError::StaleId));
    }
    assert!(arena.is_empty());
    assert_eq!(arena.slot_count(), 1);
    assert_eq!(arena.iter_canonical().count(), 0);

    // A new insert allocates a fresh slot instead of wrapping slot 0 to gen 0.
    let fresh = arena.insert(4).unwrap();
    assert_eq!((fresh.index(), fresh.generation()), (1, 0));
    assert_eq!(arena.len(), 1);
    assert_eq!(arena.slot_count(), 2);
    assert_eq!(arena.get(fresh), Some(&4));
    assert_eq!(arena.get(first), None);
    assert_eq!(arena.remove(first), Err(ArenaError::StaleId));

    // Limit 0 makes every slot single-use.
    let mut single_use: Arena<u8> = Arena::with_generation_limit(0);
    let a = single_use.insert(9).unwrap();
    assert_eq!((a.index(), a.generation()), (0, 0));
    assert_eq!(single_use.remove(a), Ok(9));
    let b = single_use.insert(8).unwrap();
    assert_eq!((b.index(), b.generation()), (1, 0));
    assert_eq!(single_use.get(a), None);
    assert_eq!(single_use.remove(a), Err(ArenaError::StaleId));
    assert_eq!(single_use.slot_count(), 2);
    assert_eq!(single_use.len(), 1);
}

#[test]
fn typed_ids_distinguish_domains() {
    #[derive(Debug, PartialEq, Eq)]
    struct Alpha(u32);
    #[derive(Debug, PartialEq, Eq)]
    struct Beta(u32);

    let mut alphas: Arena<Alpha> = Arena::new();
    let mut betas: Arena<Beta> = Arena::new();
    let alpha: GenerationalId<Alpha> = alphas.insert(Alpha(1)).unwrap();
    let beta: GenerationalId<Beta> = betas.insert(Beta(2)).unwrap();

    // Same raw parts, distinct types: alpha cannot be passed to betas at
    // compile time, and each arena only resolves its own handle.
    assert_eq!(
        (alpha.index(), alpha.generation()),
        (beta.index(), beta.generation())
    );
    assert_eq!(alphas.get(alpha), Some(&Alpha(1)));
    assert_eq!(betas.get(beta), Some(&Beta(2)));
    assert_eq!(alphas.remove(alpha), Ok(Alpha(1)));
    assert_eq!(betas.get(beta), Some(&Beta(2)));
}
