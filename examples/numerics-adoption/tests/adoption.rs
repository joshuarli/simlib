//! Adoption proof: legacy exact representations and adopted `sim-core`
//! primitives produce identical results inside the legacy operating range,
//! and the adopted path fails closed outside it.

use numerics_adoption::guild::{
    GuildRoster, LegacyRoster, Member, Q16_ONE, adopted_tax_q16, legacy_tax_q16,
};
use numerics_adoption::levy::{adopted_levy, legacy_levy};
use sim_core::fixed::NumericError;
use sim_core::ids::{ArenaError, GenerationalId};

#[test]
fn levy_adoption_matches_legacy_and_hand_computed_values() {
    // Hand-computed exact integer expectations: floor(revenue * levy / 1000).
    let hand_cases: [(u64, u32, u64); 9] = [
        (0, 80, 0),
        (1, 999, 0),
        (5, 999, 4),
        (36, 80, 2),
        (36, 160, 5),
        (125, 80, 10),
        (999, 80, 79),
        (1000, 1000, 1000),
        (12_345, 80, 987),
    ];
    for (revenue, levy_per_mille, expected) in hand_cases {
        assert_eq!(
            legacy_levy(revenue, levy_per_mille),
            expected,
            "legacy levy {revenue} * {levy_per_mille} / 1000"
        );
        assert_eq!(
            adopted_levy(revenue, levy_per_mille),
            Ok(i64::try_from(expected).unwrap()),
            "adopted levy {revenue} * {levy_per_mille} / 1000"
        );
    }

    // Sweep the legacy operating range: both paths agree on every value.
    let rates = [0, 1, 37, 80, 160, 500, 999, 1000, 1001];
    for revenue in 0..=600u64 {
        for rate in rates {
            let legacy = legacy_levy(revenue, rate);
            let adopted = adopted_levy(revenue, rate);
            assert_eq!(
                adopted,
                Ok(i64::try_from(legacy).unwrap()),
                "levy {revenue} * {rate} / 1000"
            );
        }
    }

    // The i128 intermediate keeps the exact quotient when the product exceeds
    // i64 but the final levy fits: i64::MAX * 1000 / 1000 = i64::MAX.
    assert_eq!(adopted_levy(i64::MAX as u64, 1000), Ok(i64::MAX));
    // A rate above per-mille rounds above i64::MAX and fails closed.
    assert_eq!(
        adopted_levy(i64::MAX as u64, 1001),
        Err(NumericError::Overflow)
    );
    // Values outside the signed range fail closed instead of wrapping.
    assert_eq!(adopted_levy(1u64 << 63, 1), Err(NumericError::Overflow));
    assert_eq!(adopted_levy(u64::MAX, 1), Err(NumericError::Overflow));
}

#[test]
fn guild_roster_adoption_matches_legacy_live_view_and_rejects_stale_ids() {
    let alice = Member {
        label: 1,
        income: 100,
    };
    let bruno = Member {
        label: 2,
        income: 200,
    };
    let cira = Member {
        label: 3,
        income: 300,
    };
    let dax = Member {
        label: 4,
        income: 400,
    };

    let mut legacy = LegacyRoster::default();
    let mut adopted = GuildRoster::new();

    let a_idx = legacy.insert(alice);
    let a_id = adopted.insert(alice).unwrap();
    let b_idx = legacy.insert(bruno);
    let b_id = adopted.insert(bruno).unwrap();
    let c_idx = legacy.insert(cira);
    let c_id = adopted.insert(cira).unwrap();
    assert_eq!((a_idx, b_idx, c_idx), (0, 1, 2));
    assert_eq!((a_id.index(), a_id.generation()), (0, 0));
    assert_eq!((b_id.index(), b_id.generation()), (1, 0));
    assert_eq!((c_id.index(), c_id.generation()), (2, 0));

    // Both representations remove slot 1 and reuse it for the next insert.
    assert_eq!(legacy.remove(b_idx), Some(bruno));
    assert_eq!(adopted.remove(b_id), Ok(bruno));
    let d_idx = legacy.insert(dax);
    let d_id = adopted.insert(dax).unwrap();
    assert_eq!((d_idx, d_id.index(), d_id.generation()), (1, 1, 1));

    // Live views are identical in canonical slot order.
    let legacy_live: Vec<(usize, Member)> = legacy
        .live()
        .map(|(index, member)| (index, *member))
        .collect();
    let adopted_live: Vec<(u32, Member)> = adopted
        .live()
        .map(|(id, member)| (id.index(), *member))
        .collect();
    assert_eq!(legacy_live, vec![(0, alice), (1, dax), (2, cira)]);
    assert_eq!(adopted_live, vec![(0, alice), (1, dax), (2, cira)]);

    // The old bare index silently resolves to the new occupant; the stale
    // generational handle is rejected without disturbing that occupant.
    assert_eq!(legacy.get(b_idx), Some(&dax));
    assert_eq!(adopted.get(b_id), None);
    assert_eq!(adopted.remove(b_id), Err(ArenaError::StaleId));
    assert_eq!(adopted.get(d_id), Some(&dax));

    // A forged handle with an older generation at a live slot index is stale.
    let forged = GenerationalId::<Member>::from_raw(1, 0);
    assert_eq!(adopted.get(forged), None);
    assert_eq!(adopted.remove(forged), Err(ArenaError::StaleId));
    assert_eq!(adopted.get(d_id), Some(&dax));

    // Removing at the slot's generation limit retires it; new inserts take a
    // fresh slot index instead of wrapping to a generation old handles hold.
    let mut retiring = GuildRoster::with_generation_limit(1);
    let first = retiring.insert(alice).unwrap();
    assert_eq!(retiring.remove(first), Ok(alice));
    let second = retiring.insert(bruno).unwrap();
    assert_eq!((second.index(), second.generation()), (0, 1));
    assert_eq!(retiring.remove(second), Ok(bruno));
    let third = retiring.insert(cira).unwrap();
    assert_eq!((third.index(), third.generation()), (1, 0));
    for stale in [first, second] {
        assert_eq!(retiring.get(stale), None);
        assert_eq!(retiring.remove(stale), Err(ArenaError::StaleId));
    }
    assert_eq!(retiring.get(third), Some(&cira));
}

#[test]
fn q16_tax_adoption_matches_legacy_and_hand_computed_values() {
    // Hand-computed exact integer expectations: trunc(income * rate_q16 / 65536).
    let hand_cases = [
        (0, Q16_ONE, 0),
        (100, 0, 0),
        (100, Q16_ONE, 100),
        (100, 32_768, 50),
        (7, 98_304, 10),
        (1000, 21_845, 333),
        (3, 21_845, 0),
        (1, 1, 0),
        (-100, 32_768, -50),
        (-7, 98_304, -10),
        (65_535, Q16_ONE, 65_535),
        (65_536, Q16_ONE, 65_536),
    ];
    for (income, rate_q16, expected) in hand_cases {
        assert_eq!(
            legacy_tax_q16(income, rate_q16),
            expected,
            "legacy tax {income} * {rate_q16} / 65536"
        );
        assert_eq!(
            adopted_tax_q16(income, rate_q16),
            Ok(expected),
            "adopted tax {income} * {rate_q16} / 65536"
        );
    }

    // Sweep positive and negative incomes across representative Q16 rates.
    let rates = [
        0, 1, 16_384, 21_845, 32_768, 49_152, Q16_ONE, 65_537, 98_304, 131_072,
    ];
    for income in -400..=400i64 {
        for rate_q16 in rates {
            let legacy = legacy_tax_q16(income, rate_q16);
            assert_eq!(
                adopted_tax_q16(income, rate_q16),
                Ok(legacy),
                "tax {income} * {rate_q16} / 65536"
            );
        }
    }

    // Positive and negative Q16 boundary: |income| = 2^47 - 1 scales to
    // +/-(2^63 - 2^16) raw units and still matches the legacy integer result.
    let max_income = (1i64 << 47) - 1;
    assert_eq!(legacy_tax_q16(max_income, Q16_ONE), max_income);
    assert_eq!(adopted_tax_q16(max_income, Q16_ONE), Ok(max_income));
    assert_eq!(legacy_tax_q16(-max_income, Q16_ONE), -max_income);
    assert_eq!(adopted_tax_q16(-max_income, Q16_ONE), Ok(-max_income));
    assert_eq!(legacy_tax_q16(-(1i64 << 47), Q16_ONE), -(1i64 << 47));
    assert_eq!(adopted_tax_q16(-(1i64 << 47), Q16_ONE), Ok(-(1i64 << 47)));

    // One step past the Q16 whole-unit boundary: the legacy product would
    // overflow i64, and the adopted path fails closed.
    assert_eq!(
        adopted_tax_q16(1i64 << 47, Q16_ONE),
        Err(NumericError::Overflow)
    );
    // Even a representable income overflows when the Q16 product exceeds i64.
    assert_eq!(
        adopted_tax_q16(1i64 << 46, 2 * Q16_ONE),
        Err(NumericError::Overflow)
    );
}
