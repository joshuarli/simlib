//! Public synthetic dual-consumer tests.
//!
//! These tests exercise the example crate's two independently authored
//! synthetic consumers against the landed simlib crates. All seeds, values and
//! identifiers are synthetic.

use dual_consumer::days_polity::{
    DayKey, HORIZON_DAYS, Phase, PolityConsumer, PolityEvent, PolityEventKind, PolityPolicy,
    SCHEME_VERSION as POLITY_SCHEME_VERSION, STREAM_EVENT as POLITY_STREAM_EVENT, run_polity,
};
use dual_consumer::manifests::{ConsumerKind, QUALIFICATION_SEEDS};
use dual_consumer::proof::{WORKER_COUNTS, golden, prove_all, prove_consumer};
use dual_consumer::seconds_economy::{
    EconomyConsumer, EconomyEvent, EconomyEventKind, EconomyPolicy, HORIZON_SECONDS,
    SCHEME_VERSION as ECONOMY_SCHEME_VERSION, STREAM_EVENT as ECONOMY_STREAM_EVENT, run_economy,
};
use sim_core::queue::EventQueue;
use sim_core::rng::{LemireStreamRng, ModuloStreamRng, StreamScheme};
use sim_replay::ReplayConsumer;

#[test]
fn both_consumers_pass_the_end_to_end_proof() {
    let proofs = prove_all().expect("dual-consumer proof must pass");
    assert_eq!(proofs.len(), 2);
    for proof in &proofs {
        let expected = golden(proof.kind);
        assert_eq!(proof.semantic_digest, expected.semantic_digest);
        assert_eq!(proof.serial_full_digest, expected.serial_full_digest);
        assert_eq!(proof.direct_trace_digest, expected.direct_trace_digest);
        assert_eq!(proof.run_count, QUALIFICATION_SEEDS.len() * 2);
        assert_eq!(proof.worker_digests.len(), WORKER_COUNTS.len());
        for (workers, digest) in &proof.worker_digests {
            assert_eq!(
                digest,
                &proof.semantic_digest,
                "{} workers={workers} semantic digest differs from serial",
                proof.kind.name()
            );
        }
        assert_eq!(proof.continuity.checkpoints, 6);
        assert_eq!(proof.continuity.matched, 6);
        assert!(proof.continuity.tail_matched);
    }
}

#[test]
fn proof_is_repeatable_without_external_state() {
    let first = prove_consumer(ConsumerKind::SecondsEconomy).expect("first proof");
    let second = prove_consumer(ConsumerKind::SecondsEconomy).expect("second proof");
    assert_eq!(first.semantic_digest, second.semantic_digest);
    assert_eq!(first.serial_full_digest, second.serial_full_digest);
    assert_eq!(first.parallel_full_digest, second.parallel_full_digest);
    assert_eq!(first.direct_trace_digest, second.direct_trace_digest);
    assert_eq!(first.means, second.means);
    assert_eq!(first.decisions, second.decisions);
}

#[test]
fn consumer_rng_conventions_are_deterministic_and_distinct() {
    let economy_scheme = StreamScheme::new(ECONOMY_SCHEME_VERSION);
    let polity_scheme = StreamScheme::new(POLITY_SCHEME_VERSION);
    let seed = 31_337;
    let mut economy_a = LemireStreamRng::for_stream(economy_scheme, seed, ECONOMY_STREAM_EVENT);
    let mut economy_b = LemireStreamRng::for_stream(economy_scheme, seed, ECONOMY_STREAM_EVENT);
    let mut polity_a = ModuloStreamRng::for_stream(polity_scheme, seed, POLITY_STREAM_EVENT);
    let mut polity_b = ModuloStreamRng::for_stream(polity_scheme, seed, POLITY_STREAM_EVENT);
    let mut economy_values = Vec::new();
    let mut polity_values = Vec::new();
    for _ in 0..32 {
        let a = economy_a.below(17);
        assert_eq!(a, economy_b.below(17));
        economy_values.push(a);
        let b = polity_a.gen_below(17);
        assert_eq!(b, polity_b.gen_below(17));
        polity_values.push(b);
    }
    assert_eq!(economy_a.draws(), 32);
    assert_eq!(polity_a.draws(), 32);
    assert_ne!(
        economy_values, polity_values,
        "the two consumer ownership conventions must not collide"
    );

    // Restoring from raw state continues the stream exactly.
    let state = economy_a.raw_state();
    let draws = economy_a.draws();
    let mut restored = LemireStreamRng::restore(economy_scheme, state, draws);
    assert_eq!(economy_a.next_u64(), restored.next_u64());
}

#[test]
fn event_queues_order_by_each_consumers_key() {
    // Seconds-domain key: plain seconds.
    let mut seconds: EventQueue<u64, EconomyEvent> = EventQueue::new();
    for (second, demand) in [(30u64, 1u32), (10, 2), (20, 3)] {
        seconds
            .schedule(
                second,
                EconomyEvent {
                    kind: EconomyEventKind::Market,
                    demand,
                },
            )
            .expect("schedule");
    }
    let seconds_order: Vec<(u64, u32)> = std::iter::from_fn(|| seconds.pop())
        .map(|(key, _, event)| (key, event.demand))
        .collect();
    assert_eq!(seconds_order, vec![(10, 2), (20, 3), (30, 1)]);

    // Days-domain key: (day, phase, priority), ties by ticket order.
    let mut days: EventQueue<DayKey, PolityEvent> = EventQueue::new();
    let event = |kind| PolityEvent { kind, weight: 0 };
    let key = |day, phase, priority| DayKey {
        day,
        phase,
        priority,
    };
    days.schedule(key(2, Phase::Dawn, 0), event(PolityEventKind::Petition))
        .expect("schedule");
    days.schedule(key(1, Phase::Dusk, 5), event(PolityEventKind::Decree))
        .expect("schedule");
    days.schedule(key(1, Phase::Dawn, 9), event(PolityEventKind::Petition))
        .expect("schedule");
    days.schedule(key(1, Phase::Dawn, 1), event(PolityEventKind::Council))
        .expect("schedule");
    let days_order: Vec<(DayKey, PolityEventKind)> = std::iter::from_fn(|| days.pop())
        .map(|(key, _, event)| (key, event.kind))
        .collect();
    assert_eq!(
        days_order,
        vec![
            (key(1, Phase::Dawn, 1), PolityEventKind::Council),
            (key(1, Phase::Dawn, 9), PolityEventKind::Petition),
            (key(1, Phase::Dusk, 5), PolityEventKind::Decree),
            (key(2, Phase::Dawn, 0), PolityEventKind::Petition),
        ]
    );
}

#[test]
fn direct_runs_are_repeatable_and_state_round_trips() {
    let economy_a = run_economy(1_201, EconomyPolicy::CONTROL, HORIZON_SECONDS).expect("run");
    let economy_b = run_economy(1_201, EconomyPolicy::CONTROL, HORIZON_SECONDS).expect("run");
    assert_eq!(economy_a.now_seconds, HORIZON_SECONDS);
    assert_eq!(economy_a.stock, economy_b.stock);
    assert_eq!(economy_a.coin, economy_b.coin);
    assert_eq!(economy_a.produced, economy_b.produced);
    assert_eq!(economy_a.shortfall, economy_b.shortfall);
    assert_eq!(economy_a.imported, economy_b.imported);
    assert_eq!(economy_a.actions, economy_b.actions);
    assert_eq!(economy_a.rng.raw_state(), economy_b.rng.raw_state());
    let economy_bytes = EconomyConsumer.encode_state(&economy_a).expect("encode");
    let economy_restored = EconomyConsumer
        .decode_state(&economy_bytes)
        .expect("decode");
    EconomyConsumer
        .validate_state(&economy_restored)
        .expect("valid");
    assert_eq!(
        economy_restored.produced, economy_a.produced,
        "economy state survives encode/decode"
    );

    let polity_a = run_polity(1_201, PolityPolicy::CONTROL, HORIZON_DAYS).expect("run");
    let polity_b = run_polity(1_201, PolityPolicy::CONTROL, HORIZON_DAYS).expect("run");
    assert_eq!(polity_a.day, HORIZON_DAYS);
    assert_eq!(polity_a.cohesion, polity_b.cohesion);
    assert_eq!(polity_a.unrest, polity_b.unrest);
    assert_eq!(polity_a.treasury, polity_b.treasury);
    assert_eq!(polity_a.relief_spent, polity_b.relief_spent);
    let polity_bytes = PolityConsumer.encode_state(&polity_a).expect("encode");
    let polity_restored = PolityConsumer.decode_state(&polity_bytes).expect("decode");
    PolityConsumer
        .validate_state(&polity_restored)
        .expect("valid");
    assert_eq!(polity_restored.cohesion, polity_a.cohesion);

    // The two consumer policies must not be observationally identical.
    let economy_intervention =
        run_economy(1_201, EconomyPolicy::INTERVENTION, HORIZON_SECONDS).expect("run");
    assert_ne!(economy_a.shortfall, economy_intervention.shortfall);
    let polity_intervention =
        run_polity(1_201, PolityPolicy::INTERVENTION, HORIZON_DAYS).expect("run");
    assert_ne!(polity_a.unrest, polity_intervention.unrest);
}
