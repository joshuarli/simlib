//! End-to-end tests for the synthetic spatial grid example.
//!
//! Every expected value and digest below was produced by this crate's own
//! synthetic model and fixed seeds. Nothing here is donor data or an external
//! parity claim.

use sim_experiment::canonical::{CANONICAL_DECIMAL_PLACES, fnv1a64_digest, format_fixed};
use sim_replay::ReplayConsumer;
use spatial::SpatialError;
use spatial::bench::{
    METRIC_NAMES, WORKLOAD_SEEDS, WORKLOAD_TICKS, measure_workloads, measurement_digest,
    measurement_json,
};
use spatial::model::{
    Event, EventKey, MAX_MOISTURE, TILE_COUNT, WeatherPolicy, WorkCounters, canopy_handle,
    decode_state, digest_state, encode_state, initial_state, is_adjacent, neighbors, outcome,
    perturb_state, run, schedule_event, step, try_ignite, validate_state,
};
use spatial::replay::{
    CHECKPOINT_STRIDE, CONTINUITY_CHECKPOINTS, CONTINUITY_SEED, DIVERGENCE_CHECKPOINTS,
    DIVERGENCE_PERTURB_AFTER, DIVERGENCE_SEED, SpatialConsumer, capture_checkpoints,
    envelope_digest, first_divergence, prefix_divergence, replay_config, verify_continuity,
};
use spatial::study::{STUDY_DIGEST, STUDY_SCHEMA, fixed, fixed_opt, run_study, study_json};

fn fixed_value(value: f64) -> String {
    format_fixed(value, CANONICAL_DECIMAL_PLACES).expect("finite synthetic value")
}

#[test]
fn study_produces_pinned_values_and_digests() {
    let study = run_study().expect("synthetic spatial study succeeds");

    assert_eq!(study.workloads.len(), 8);
    let expected = [
        (
            4_301,
            "baseline",
            "fnv1a64:1f998294c7d62dcb",
            198,
            58,
            0,
            198,
            0,
            757,
            755,
        ),
        (
            4_301,
            "rain",
            "fnv1a64:16818c8048174440",
            205,
            51,
            2,
            207,
            92,
            877,
            882,
        ),
        (
            4_302,
            "baseline",
            "fnv1a64:21ad15965ed4dd46",
            196,
            60,
            0,
            196,
            0,
            751,
            750,
        ),
        (
            4_302,
            "rain",
            "fnv1a64:d992e4417c2bfe8a",
            136,
            120,
            3,
            139,
            92,
            629,
            640,
        ),
        (
            4_303,
            "baseline",
            "fnv1a64:629dcd23bd998137",
            143,
            113,
            0,
            143,
            0,
            558,
            557,
        ),
        (
            4_303,
            "rain",
            "fnv1a64:defc3d1895f9152e",
            143,
            113,
            0,
            143,
            92,
            656,
            658,
        ),
        (
            4_304,
            "baseline",
            "fnv1a64:2d9f62f43f7555cc",
            187,
            69,
            1,
            188,
            0,
            715,
            713,
        ),
        (
            4_304,
            "rain",
            "fnv1a64:5f97c88709d59df7",
            188,
            68,
            6,
            194,
            92,
            820,
            833,
        ),
    ];
    for (
        workload,
        (seed, policy, digest, burned, healthy, burning, ignitions, rain, events, scheduled),
    ) in study.workloads.iter().zip(expected)
    {
        assert_eq!(workload.seed, seed);
        assert_eq!(workload.policy.as_str(), policy);
        assert_eq!(workload.state_digest, digest);
        assert_eq!(workload.burned_tiles, burned);
        assert_eq!(workload.healthy_tiles, healthy);
        assert_eq!(workload.burning_tiles, burning);
        assert_eq!(workload.ignitions, ignitions);
        assert_eq!(workload.rain_events, rain);
        assert_eq!(workload.events_processed, events);
        assert_eq!(workload.events_scheduled, scheduled);
        assert_eq!(workload.events_popped, u64::from(events));
        assert_eq!(workload.tile_steps, TILE_COUNT as u64 * 48);
        assert_eq!(workload.canopies_removed, u64::from(burned));
    }

    let continuity = &study.continuity;
    assert_eq!(continuity.seed, CONTINUITY_SEED);
    assert_eq!(continuity.checkpoints, CONTINUITY_CHECKPOINTS);
    assert_eq!(continuity.stride, CHECKPOINT_STRIDE);
    assert_eq!(continuity.total_ticks, 30);
    assert_eq!(
        continuity.checkpoint_digests,
        [
            "fnv1a64:f2a7c7db8864387d",
            "fnv1a64:17c2183bd127413c",
            "fnv1a64:9e717b0a97d91826",
            "fnv1a64:18785ae51b258bfe",
        ]
    );
    assert_eq!(continuity.restored_ok, 4);
    assert!(continuity.clocks_match);
    assert!(continuity.tail_matched);
    assert_eq!(continuity.compared_checkpoints, 6);
    assert_eq!(continuity.matched_checkpoints, 6);
    assert!(continuity.equivalent);
    assert_eq!(continuity.final_state_digest, "fnv1a64:3b21401632051b76");

    let divergence = &study.divergence;
    assert_eq!(divergence.seed, DIVERGENCE_SEED);
    assert_eq!(divergence.checkpoints, DIVERGENCE_CHECKPOINTS);
    assert_eq!(divergence.matched, 2);
    assert_eq!(divergence.divergence_checkpoint, Some(2));
    assert_eq!(divergence.detail_kinds, ["payload"]);
    assert_eq!(divergence.labels, ["tiles"]);
    assert!(!divergence.equivalent);
    assert_eq!(
        divergence.left_digests,
        [
            "fnv1a64:ced736e0e4c2d1b8",
            "fnv1a64:fd61f3c0f1fe43d4",
            "fnv1a64:56a778c1a09973f0",
            "fnv1a64:f702157875786b1a",
        ]
    );
    assert_eq!(
        divergence.right_digests,
        [
            "fnv1a64:ced736e0e4c2d1b8",
            "fnv1a64:fd61f3c0f1fe43d4",
            "fnv1a64:b009d1c839d463d6",
            "fnv1a64:74782e37d4154e65",
        ]
    );

    let prefix = &study.prefix;
    assert_eq!(prefix.matched, 3);
    assert_eq!(prefix.left_len, 4);
    assert_eq!(prefix.right_len, 3);
    assert_eq!(prefix.divergence_checkpoint, Some(3));
    assert_eq!(prefix.detail_kinds, ["missing_checkpoint"]);
    assert!(prefix.labels.is_empty());
    assert!(!prefix.equivalent);

    assert_eq!(study.measurement_digest, "fnv1a64:b5b08f295b4bc0fe");
    let document = study_json(&study).expect("canonical study json");
    assert!(document.starts_with(&format!("{{\"schema\":\"{STUDY_SCHEMA}\"")));
    assert!(document.contains("\"measurement_digest\":\"fnv1a64:b5b08f295b4bc0fe\""));
    assert!(document.ends_with('}'));
    assert_eq!(fnv1a64_digest(document.as_bytes()), STUDY_DIGEST);
    assert_eq!(STUDY_DIGEST, "fnv1a64:43ce5e0706f1ffe9");
}

#[test]
fn study_is_deterministic() {
    let first = run_study().expect("first study");
    let second = run_study().expect("second study");
    assert_eq!(first, second);
    let first_json = study_json(&first).expect("first json");
    let second_json = study_json(&second).expect("second json");
    assert_eq!(first_json, second_json);
    assert_eq!(fnv1a64_digest(first_json.as_bytes()), STUDY_DIGEST);
}

#[test]
fn model_runs_are_pinned() {
    let baseline = run(4_301, WeatherPolicy::Baseline, 48).expect("baseline run");
    assert_eq!(baseline.outcome.burned_tiles, 198);
    assert_eq!(baseline.outcome.healthy_tiles, 58);
    assert_eq!(baseline.outcome.burning_tiles, 0);
    assert_eq!(baseline.outcome.ignitions, 198);
    assert_eq!(baseline.outcome.rain_events, 0);
    assert_eq!(baseline.outcome.events_processed, 757);
    assert_eq!(baseline.counters.events_scheduled, 755);
    assert_eq!(baseline.counters.events_popped, 757);
    assert_eq!(baseline.counters.tile_steps, TILE_COUNT as u64 * 48);
    assert_eq!(baseline.counters.spread_checks, 748);
    assert_eq!(baseline.counters.canopies_removed, 198);
    assert_eq!(
        digest_state(&baseline.state).expect("state digest"),
        "fnv1a64:1f998294c7d62dcb"
    );

    let rain = run(4_301, WeatherPolicy::Rain, 48).expect("rain run");
    assert_eq!(rain.outcome.burned_tiles, 205);
    assert_eq!(rain.outcome.healthy_tiles, 51);
    assert_eq!(rain.outcome.burning_tiles, 2);
    assert_eq!(rain.outcome.ignitions, 207);
    assert_eq!(rain.outcome.rain_events, 92);
    assert_eq!(rain.outcome.events_processed, 877);
    assert_eq!(rain.counters.events_scheduled, 882);
    assert_eq!(rain.counters.events_popped, 877);
    assert_eq!(
        digest_state(&rain.state).expect("state digest"),
        "fnv1a64:16818c8048174440"
    );

    // Identical seeds produce identical values and digests.
    let repeat = run(4_301, WeatherPolicy::Rain, 48).expect("repeat run");
    assert_eq!(repeat.outcome, rain.outcome);
    assert_eq!(repeat.counters, rain.counters);
    assert_eq!(
        digest_state(&repeat.state).expect("state digest"),
        digest_state(&rain.state).expect("state digest")
    );
}

#[test]
fn canopy_arena_retires_burned_tiles_permanently() {
    let result = run(4_301, WeatherPolicy::Baseline, 48).expect("baseline run");
    let state = &result.state;
    assert_eq!(state.canopies.len(), 58);
    assert_eq!(state.canopies.slot_count(), TILE_COUNT);
    assert_eq!(state.canopies.generation_limit(), 0);

    let burned_index = state
        .tiles
        .iter()
        .position(|tile| tile.fuel == 0 && !tile.burning)
        .expect("a burned tile");
    let burned_tile = u16::try_from(burned_index).expect("tile index");
    assert!(state.canopies.get(canopy_handle(burned_tile)).is_none());
    let live_tile = state
        .tiles
        .iter()
        .position(|tile| tile.fuel > 0)
        .expect("a live tile");
    let live_tile = u16::try_from(live_tile).expect("tile index");
    assert_eq!(
        state.canopies.get(canopy_handle(live_tile)),
        Some(&spatial::model::Canopy { tile: live_tile })
    );
    assert_eq!(state.canopies.iter_canonical().count(), 58);
    validate_state(state).expect("final state validates");
}

#[test]
fn model_state_round_trip_and_validation() {
    let result = run(4_302, WeatherPolicy::Rain, 24).expect("rain run");
    let bytes = encode_state(&result.state).expect("encode state");
    assert_eq!(
        fnv1a64_digest(&bytes),
        digest_state(&result.state).expect("state digest")
    );
    let decoded = decode_state(&bytes).expect("decode state");
    validate_state(&decoded).expect("decoded state validates");
    assert_eq!(
        digest_state(&decoded).expect("decoded digest"),
        digest_state(&result.state).expect("state digest")
    );
    assert_eq!(decoded.tick, 24);
    assert_eq!(decoded.policy, WeatherPolicy::Rain);
    assert_eq!(decoded.tiles, result.state.tiles);
    assert_eq!(decoded.rng.raw_state(), result.state.rng.raw_state());
    assert_eq!(decoded.rng.draws(), result.state.rng.draws());
    assert_eq!(decoded.canopies.len(), result.state.canopies.len());
    assert_eq!(decoded.queue.len(), result.state.queue.len());

    // Trailing bytes and impossible field values fail closed.
    let mut with_trailing = bytes.clone();
    with_trailing.push(0);
    assert!(decode_state(&with_trailing).is_err());
    assert!(decode_state(&bytes[..bytes.len() - 1]).is_err());

    let mut invalid = initial_state(4_302, WeatherPolicy::Rain).expect("initial state");
    invalid.tiles[0].moisture = MAX_MOISTURE + 1;
    assert!(validate_state(&invalid).is_err());
    assert!(encode_state(&invalid).is_err());

    let mut perturbed = initial_state(4_302, WeatherPolicy::Rain).expect("initial state");
    let before = digest_state(&perturbed).expect("before digest");
    perturb_state(&mut perturbed).expect("perturb state");
    validate_state(&perturbed).expect("perturbed state validates");
    assert_ne!(digest_state(&perturbed).expect("after digest"), before);
}

#[test]
fn replay_continuity_and_first_divergence_contracts() {
    let continuity = verify_continuity().expect("continuity proof");
    assert_eq!(continuity.checkpoints, 4);
    assert_eq!(continuity.restored_ok, 4);
    assert!(continuity.clocks_match);
    assert!(continuity.tail_matched);
    assert_eq!(continuity.compared_checkpoints, 6);
    assert_eq!(continuity.matched_checkpoints, 6);
    assert!(continuity.equivalent);
    assert_eq!(continuity.final_state_digest, "fnv1a64:3b21401632051b76");

    let first = capture_checkpoints(4_101, WeatherPolicy::Rain, 4, 6).expect("checkpoints");
    let second = capture_checkpoints(4_101, WeatherPolicy::Rain, 4, 6).expect("checkpoints");
    assert_eq!(first, second);
    assert_eq!(first.len(), 4);
    assert_eq!(first[0].clock(), 6);
    assert_eq!(first[3].clock(), 24);
    assert_eq!(envelope_digest(&first[0]), "fnv1a64:f2a7c7db8864387d");

    let config = replay_config().expect("replay config");
    let consumer = SpatialConsumer;
    let restored = config
        .restore(&consumer, &first[1])
        .expect("restore checkpoint");
    assert_eq!(consumer.clock(&restored), 12);
    let mut uninterrupted = initial_state(4_101, WeatherPolicy::Rain).expect("initial state");
    let mut step_counters = WorkCounters::default();
    for _ in 0..12 {
        step(&mut uninterrupted, &mut step_counters).expect("step");
    }
    assert_eq!(
        digest_state(&restored).expect("restored digest"),
        digest_state(&uninterrupted).expect("uninterrupted digest")
    );
    assert_eq!(
        encode_state(&restored).expect("restored encode"),
        encode_state(&uninterrupted).expect("uninterrupted encode")
    );

    let divergence = first_divergence().expect("first divergence");
    assert_eq!(divergence.seed, DIVERGENCE_SEED);
    assert_eq!(divergence.matched, 2);
    assert_eq!(divergence.divergence_checkpoint, Some(2));
    assert_eq!(divergence.detail_kinds, ["payload"]);
    assert_eq!(divergence.labels, ["tiles"]);
    assert!(!divergence.equivalent);
    assert_eq!(divergence.left_digests[2], "fnv1a64:56a778c1a09973f0");
    assert_eq!(divergence.right_digests[2], "fnv1a64:b009d1c839d463d6");
    assert_eq!(DIVERGENCE_PERTURB_AFTER, 1);

    let prefix = prefix_divergence().expect("prefix divergence");
    assert_eq!(prefix.matched, 3);
    assert_eq!(prefix.left_len, 4);
    assert_eq!(prefix.right_len, 3);
    assert_eq!(prefix.divergence_checkpoint, Some(3));
    assert_eq!(prefix.detail_kinds, ["missing_checkpoint"]);
    assert!(prefix.labels.is_empty());
    assert!(!prefix.equivalent);
}

#[test]
fn measurement_is_deterministic_and_pinned() {
    let first = measure_workloads().expect("first measurement");
    let second = measure_workloads().expect("second measurement");
    assert_eq!(first, second);
    assert_eq!(first.ticks, WORKLOAD_TICKS);
    assert_eq!(first.seeds, WORKLOAD_SEEDS);
    assert_eq!(first.metrics.len(), METRIC_NAMES.len());
    for (metric, name) in first.metrics.iter().zip(METRIC_NAMES) {
        assert_eq!(metric.name, name);
        assert_eq!(metric.baseline.summary.count, 8);
        assert_eq!(metric.rain.summary.count, 8);
    }

    let rain_events = &first.metrics[2];
    assert_eq!(rain_events.name, "rain_events");
    assert_eq!(
        fixed_value(rain_events.baseline.summary.mean),
        "0.000000000"
    );
    assert_eq!(fixed_value(rain_events.rain.summary.mean), "92.000000000");
    assert_eq!(
        fixed_value(rain_events.paired.mean_difference),
        "92.000000000"
    );
    assert_eq!(rain_events.sign.positive, 8);
    assert_eq!(rain_events.sign.negative, 0);
    assert_eq!(rain_events.sign.ties, 0);
    assert_eq!(
        fixed_value(rain_events.sign.p_value.expect("p value")),
        "0.007812500"
    );
    assert_eq!(fixed_value(first.adjusted_p_values[2]), "0.046875000");

    let events = &first.metrics[0];
    assert_eq!(events.name, "events_processed");
    assert_eq!(fixed_value(events.baseline.summary.mean), "726.375000000");
    assert_eq!(fixed_value(events.rain.summary.mean), "697.750000000");
    assert_eq!(fixed_value(events.paired.mean_difference), "-28.625000000");
    assert_eq!(
        fixed_value(events.paired.bootstrap_interval.lower),
        "-269.468750000"
    );
    assert_eq!(
        fixed_value(events.paired.bootstrap_interval.upper),
        "134.828125000"
    );
    assert_eq!(fixed(events.baseline.p95), "841.450000000");
    assert_eq!(fixed(events.rain.p95), "909.050000000");
    assert_eq!(fixed(first.bootstrap.confidence), "0.950000000");

    let document = measurement_json(&first).expect("measurement json");
    assert!(document.starts_with("{\"schema\":\"spatial.synthetic.measurement/1\""));
    assert_eq!(
        measurement_digest(&first).expect("digest"),
        "fnv1a64:b5b08f295b4bc0fe"
    );
    assert_eq!(
        fnv1a64_digest(document.as_bytes()),
        "fnv1a64:b5b08f295b4bc0fe"
    );
    assert_eq!(fixed(1.0 / 3.0), "0.333333333");
    assert_eq!(fixed_opt(None), "null");
}

#[test]
fn queue_and_model_errors_fail_closed() {
    let mut state = initial_state(4_301, WeatherPolicy::Baseline).expect("initial state");
    let mut counters = WorkCounters::default();
    assert!(is_adjacent(0, 1));
    assert!(is_adjacent(0, 16));
    assert!(!is_adjacent(0, 17));
    assert_eq!(neighbors(0), vec![16, 1]);
    assert_eq!(neighbors(255), vec![239, 254]);

    // Scheduling into the past is rejected and leaves counters untouched.
    let past = EventKey { tick: 0, phase: 0 };
    assert!(schedule_event(&mut state, &mut counters, past, Event::Ignite { tile: 0 }).is_err());
    assert_eq!(counters.events_scheduled, 0);

    // A future event is accepted and later pops in queue order.
    let future = EventKey { tick: 1, phase: 0 };
    schedule_event(
        &mut state,
        &mut counters,
        future,
        Event::Rain { tile: 3, water: 7 },
    )
    .expect("future event schedules");
    assert_eq!(counters.events_scheduled, 1);
    assert_eq!(state.queue.len(), 3);
    let before = state.tiles[3].moisture;
    step(&mut state, &mut counters).expect("step");
    assert_eq!(state.tick, 1);
    assert_eq!(
        state.tiles[3].moisture,
        (before + 7).min(MAX_MOISTURE).saturating_sub(1)
    );
    assert_eq!(counters.rain_events, 1);

    // Out-of-range ignitions fail closed; deterministic policies parse both ways.
    assert!(try_ignite(&mut state, &mut counters, TILE_COUNT as u16, 100).is_err());
    assert_eq!(
        WeatherPolicy::parse("baseline"),
        Some(WeatherPolicy::Baseline)
    );
    assert_eq!(WeatherPolicy::parse("rain"), Some(WeatherPolicy::Rain));
    assert_eq!(WeatherPolicy::parse("fire"), None);

    let derived = outcome(&state, &counters).expect("outcome");
    assert_eq!(
        derived.burned_tiles + derived.healthy_tiles,
        TILE_COUNT as u32
    );
    assert!(matches!(
        SpatialError::CheckFailed(String::from("x"))
            .to_string()
            .as_str(),
        "check failed: x"
    ));
    assert_eq!(spatial::model::ModelError::new("bad").to_string(), "bad");
}
