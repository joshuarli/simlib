# simlib contracts

Coordinator-owned public contract sketch for campaign SIM: crate boundaries,
slice write ownership, API direction, fixture provenance and local gates.
Lanes implement inside their owned paths and report proposed contract changes
to the coordinator instead of editing shared files.

The plan and resume handoff is [docs/roadmap.md](roadmap.md); its Decisions and
Acceptance sections are binding.

## Principles

- Safe Rust: `#![forbid(unsafe_code)]`, no `unsafe` anywhere. Deterministic and
  offline: no wall clock in authoritative state, no ambient entropy, no global
  state, no network in simulation.
- `sim-core` is `#![no_std]` + `alloc` (core/alloc-compatible). Host
  orchestration and file IO opt in to `std`. No serde or other dependency in
  `sim-core`. Other crates default to zero external dependencies: the workspace
  builds with `--locked --offline`, and adding a dependency needs a concrete
  consumer plus coordinator agreement (workspace manifests and lockfile are
  coordinator-owned).
- Consumers own domain state, seed namespaces, clocks, phase types, policies
  and canonical byte encodings. simlib owns mechanisms. Never force a consumer
  to change an authoritative sequence, ordering, serialization contract or
  experiment result for API uniformity.
- Public/private boundary: independent algorithms from public specifications
  and independently authored code. Never copy donor source, fixtures, seed
  corpora, private refs or reports into tracked files. Local donor pins,
  baseline logs and adapter experiments stay in ignored `.work/` only.
- Conventional commits: `type(scope): lowercase imperative subject`, at most 72
  characters, no trailing period; slice ID in the body. Never force push.

## Slice ownership

Paths are write boundaries. A lane writes only its owned paths in its own
worktree under `/Users/josh/repos/simlib/.work/wt/<lane>`.

| Slice | Owned paths | Acceptance |
| --- | --- | --- |
| SIM-00 | workspace root (`Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `Makefile`, `.gitignore`), `docs/contracts.md`, `scripts/`, `fixtures/`, `crates/core/{Cargo.toml,src/lib.rs,src/bin/vertical_slice.rs,tests/vertical_slice.rs}` | `make quick`; `make provenance`; local donor baselines |
| SIM-01 | `crates/core/src/rng*.rs`, `crates/core/tests/rng*.rs`, `tasks/rng.mk` | `make rng`; legacy-vector parity for two consumer adapters (local) |
| SIM-02 | `crates/core/src/queue*.rs`, `crates/core/tests/queue*.rs`, `tasks/queue.mk` | `make queue`; oracle property tests for both ordering schemes |
| SIM-03 | `crates/experiment/**` | `make experiment` |
| SIM-04 | `crates/replay/**` | `make replay` |
| SIM-05 | `crates/evidence/**` | `make evidence` |
| SIM-06 | `examples/dual-consumer/**`, local donor worktrees | `make dual-consumer` |
| SIM-07 | `crates/fidelity/**` | `make fidelity` |
| SIM-08 | `examples/fidelity-study/**` | `make fidelity-study` |
| SIM-09 | `crates/core/src/{ids,fixed}*.rs`, `crates/core/tests/numerics*.rs`, `examples/numerics-adoption/**`, `tasks/numerics.mk` | `make numerics` |
| SIM-10 | `examples/branching/**`, optional `crates/storage/**` | `make branch-study` |

SIM-10 note: the predeclared gate retained the deep-clone baseline. `examples/branching` owns a synthetic canonical layout (`SIMBRNCH` v1, little-endian header + u32 cells) and a `BranchStore` fork contract (inherit clock/actions, increment generation, child RNG from `sim-core` fork derivation with zero draws, parent untouched), exact snapshot/rollback, and canonical bytes excluding timing/RSS. RSS is measured safely in fresh child processes (`ps -o rss=`) because `unsafe` is forbidden; macOS allocator retention means OS-level reclaim is not observable and is never claimed. No `crates/storage` was created: page-COW improved sparse branching (+78% branch CPU, +97.7% live-pool RSS) but regressed dense branching (+130% branch CPU), failing the predeclared <=5% regression gate. Revisit only when a consumer profile proves sparse-dominated branching without dense regression.
| SIM-11 | `examples/policy-eval/**` | `make policy-study` |

SIM-11 note: `examples/policy-eval` holds an observation-only policy evaluation study, not a shared policy crate. The public `Observation` is disjoint from the private `GameState` (compile-fail doctests pin the separation). Policies see observations plus a fail-closed integer `DecisionBudget`; decision work units map to `ResourceBudget.cpu_millis` with `actions` as the decision count. Evaluation pairs both seat perspectives of every matched seed under matched budgets, with disjoint sealed tuning/qualification/holdout seeds from a `sim-experiment` split catalog, tuning authorized only on the tuning split, separate per-metric manifests, and deterministic tie rules (`max_payoff_then_smallest_shade`; smallest bid on equal bids; no contract on equal bids). Calibration is a decision-level Wilson interval against one fixed synthetic reference model, so it is not a general policy or game-parity claim. Search algorithms stay in the consumer crate; no `crates/policy` exists while there is a single consumer.
| SIM-12 | `examples/spatial/**`, `examples/society/**`, local donor adapters | `make transfer` |
| SIM-13 | coordinator integration and qualification entrypoints | `make check`; `make qualify`; `make bench` |

SIM-12 note: `examples/society` and `examples/spatial` are public synthetic scenarios that establish API usefulness only (synthetic source class, no private game assets and no parity claim). `society` exercises `sim-experiment` manifests/splits, `sim-fidelity` evaluation/certificates/promotion/rejection and audit, `sim-evidence` qualification/refusal, and `sim-replay` checkpoints with first divergence; `spatial` exercises `sim-core` queue/ids, `sim-replay` first divergence and checkpoints, and benchmark/measurement helpers. Both keep their own domains and impose no scheduler, RNG or ordered-map swap. Local donor adapters and qualification runs live only under ignored `.work/transfer-local/`; at landing both local donor qualifications were parked/unqualified (native baselines only, no adapted parity run), so no donor adoption or parity is claimed.

SIM-13 note: `make qualify` is the manual integrated qualification gate over the pinned toolchain and provenance, `make check`, both Linux musl `no_std` checks and release cross-builds, container-executed musl tests, two clean release builds compared by executable SHA-256, a paired release benchmark receipt, and every slice gate. Receipts stay under ignored `target/qualification/`. The release benchmark pins host, commit, rustc/cargo and load, prints median and p95 for full workloads plus queue/RNG microbenchmarks and artifact sizes separately, and marks `timing_comparable=false` on a loaded host rather than passing a performance gate. The exact-donor-path <=5% median CPU regression gate is skipped (not applicable) because no donor adoption is present at receipt time; the release candidate is labeled synthetic-only. First external adoption: CK3lab C9-S23 at CK3lab `d61fc35` pins `sim-core` at `36a6b8b` with its existing digests preserved, and Tornlab C13-2 at Tornlab `9b37fdb` pins the same revision with its digests preserved (see roadmap Status). Post-adoption re-qualification on the shared host had no quiet window (`timing_comparable=false`, load1 floor 9.4 and 11+ at run time); interleaved paired pre/post runs are the evidence instead: both consumers sit within the <=5% median CPU gate (CK3lab p50 paired ratio median 1.0036 over 30 pairs with allocations and digest exact; Tornlab elapsed ratio median 0.9915 over 18 pairs with digests exact). The absolute CK3lab baseline file predates adoption and was captured under different host load, so paired ratios are the comparable signal. No consumer has requested further simlib changes; development is frozen to concrete downstream requirements. A local exploratory donor cohort probe was run only in ignored `.work/` and is unpublished/unqualified, so no donor results or parity are claimed. `buildlib.toml` exposes workspace, provenance, quick and qualify checks for buildlib/xsh without dispatch or external services.

Workspace members are `crates/*` and `examples/*`: a slice creates its crate directory (with
`Cargo.toml` using `workspace = true` package fields and `[lints] workspace =
true`) without editing the root manifest. `Cargo.lock` is regenerated by the
coordinator at integration. Slice make targets live in `tasks/<slice>.mk`, which
the root `Makefile` includes automatically, so lanes never edit the root
`Makefile`.

## Public API sketch

Signatures are a direction, not a frozen spelling; lanes refine names and
internals inside their owned files. What is binding: the semantic contracts and
zero-dependency, deterministic offline behavior.

### `sim-core::rng` (SIM-01)

- Versioned SplitMix64 (`Rng`) and PCG-XSH-RR 64/32 (`Pcg32`) primitives.
  Explicit raw state/restore and draw accounting; no implicit global state or
  ambient entropy.
- `Rng`: `from_raw_state(u64)`, `raw_state()`, `restore(raw)`/constructor,
  `draws() -> u64`, `next_u64()`. Bounded sampling must be unbiased and
  deterministic (rejection), with explicit behavior for zero/one bounds and
  max-width bounds.
- `Pcg32`: explicit `(state, inc)` construction, `next_u32()`, raw state and
  draw accounting.
- Seed derivation, domain tags, stream ID allocation and legacy seed mixing stay
  consumer-owned; keep them in consumer wrappers/adapters, not one imposed
  algorithm. Preserve legacy random sequences exactly.
- Tests: independent reference vectors, >=10,000 draws per algorithm, 100
  seed/stream pairs, restoration at varying offsets, edge bounds. Benchmarks
  report draws/sec and zero allocations per draw.
- Landed: `crates/core/src/rng.rs` + `rng/{splitmix,pcg32,sampling,adapters}.rs`.
  `Rng` (SplitMix64 v1, `mix64`, `from_raw_state`, `raw_state`, `restore`,
  `draws`, `next_u64`, `bounded_u64`, `bounded_u32`) and `Pcg32` (PCG-XSH-RR 64/32
  v1, explicit `(state, inc)`, `next_u32`, `bounded_u32`). Draw accounting counts
  every raw draw including rejected sampling attempts. `BoundError::Zero` for
  bound 0; bound 1 returns 0. `StreamScheme` holds the consumer-supplied version
  tag and derives seed/stream/fork raw states with the frozen legacy SplitMix64
  composition (`mix64(version ^ seed * GAMMA)`,
  `mix64(mix64(seed ^ version) ^ (stream + GAMMA))`,
  `mix64(state ^ (tag + GAMMA) ^ FORK_SALT)` where `FORK_SALT` is the shared
  frozen convention constant); `LemireStreamRng` and `ModuloStreamRng` wrap `Rng`
  with the two frozen bounded-sampling conventions and helpers. No domain tags
  or stream namespaces are defined in simlib.
  Tests: `make rng` -> 30 adapters + 9 reference + 6 sampling; 10,000-draw streams,
  100 seed/stream pairs, restore at varying offsets, rejection sequences,
  bound 0/1/max-width, panics on invalid ranges. Public tests use synthesized
  version tags and neutral seeds only. Bench (`target/release/rng_bench`, median
  of 7 rounds x 25,000,000 draws): splitmix64 0.505 ns/draw (1.98e9 draws/sec),
  pcg32 1.139 ns/draw (8.78e8 draws/sec) on this machine; RSS-delta allocation
  check 0/16 KiB over 50M draws with a live positive control.
- Local-only verification (ignored `.work/`, unpublished): both adapters
  reproduced 479/479 captured legacy vectors from the read-only donor checkouts
  at their pinned HEADs.

### `sim-core::queue` (SIM-02)

- Typed generic ordering key `K: Ord` and monotonic insertion sequence
  tie-break; payload never participates in ordering.
- Stable insertion (`schedule`), `peek`, `pop`, explicit sequence-overflow
  rejection, snapshot/restore and canonical snapshot order (key then
  sequence), due extraction (`peek_due`/`pop_due`), explicit
  scheduling-in-past policy (`schedule_checked` + `PastPolicy`), same-time
  event handling.
- Tickets are `0..=u64::MAX - 1`; `u64::MAX` is the exhausted sentinel
  preserved across snapshots. `QueueError::{SequenceOverflow, ScheduledInPast}`
  and `RestoreError::{OutOfOrder, SequenceOutOfRange, DuplicateSequence}`;
  restore fails closed. The past-policy check precedes ticket allocation.
- Due extraction takes a consumer predicate evaluated only against the
  earliest pending key and requires key-order monotonicity.
- Separate the queue from simulation clocks and handlers; clocks, phase types
  and seconds/days stay consumer types. No forced migration for consumers with
  range/cancellation usage.
- Compare against a simple sorted-vector oracle over >=100 randomized schedules
  with >=1,000 operations each, including equal keys, same-time reschedules and
  boundary conditions. Two fixtures: seconds+sequence and
  day+phase+priority+sequence.

### `sim-core::ids` and `sim-core::fixed` (SIM-09)

- `ids`: `GenerationalId<T>` pairs slot index and generation with a type
  parameter naming the stored value type (no global entity namespace or
  entity model). `Arena<T>` (no_std + alloc) rejects stale handles explicitly
  on `get`/`get_mut`/`contains` (absence) and `remove`
  (`ArenaError::StaleId`, current occupant untouched); slot reuse always picks
  the lowest vacant index; `iter_canonical`/`iter_canonical_mut` iterate
  occupied slots in ascending index order (no hash-order dependence).
- Generation-wrap policy fails closed: removing a live handle below the
  arena's generation limit increments the generation and makes the slot
  reusable; removing at the limit retires the slot permanently (never reused,
  no old handle can become valid). Default limit `u32::MAX`; explicit
  `with_generation_limit` (0 = single-use slots).
- `fixed`: `Rounding::{Truncate, Floor, Ceil, HalfEven, HalfAwayFromZero}`,
  fail-closed `NumericError::{DivisionByZero, Overflow}`, exact `i128`
  intermediates `div_round_i64`/`mul_div_round_i64`, and
  `FixedI64<FRAC_BITS>` (`FRAC_BITS <= 63`, const-asserted) with checked
  add/sub/neg/mul/div/from_int/from_ratio/to_int/mul_ratio. No floats, no
  wrapping or saturation; division-by-zero is rejected before rounding.
- Tests: `make numerics` -> 11 focused `sim-core --test numerics` tests
  (hand-computed rounding tables, overflow/zero-denominator/extreme inputs at
  scales 0/1/2/8/16/31/63, stale-ID/aliasing/reuse/canonical-order/wrap
  fixtures, seeded randomized oracles against an independent Euclidean-division
  `i128` reference), 6 doc-tests, 3 `numerics-adoption` tests.
- Two-caller caveat (recorded honestly): at landing, landed code had fewer
  than two natural callers for these types (one ratio caller in
  `examples/dual-consumer` which stays untouched because its digests are
  pinned). Adoption is demonstrated by the independently authored
  `examples/numerics-adoption` (levy ratio consumer, guild arena + Q16
  consumer) preserving legacy exact results; real-consumer qualification
  remains pending.

### `sim-experiment` (SIM-03)

- Immutable manifest: schema/version, engine and ruleset identities, initial
  checkpoint/content digests, intervention/control, seed population and split
  identity, RNG namespace, fidelity, metrics and direction, resource budgets,
  stopping rule, uncertainty method, decision threshold, environment and
  provenance.
- Validation fails closed: duplicate or missing seed pairs, invalid metric
  values, nonfinite inputs, budget mismatch. Never silently drop failed runs.
- Statistics: typed summary/percentile, paired mean difference and bootstrap
  interval, sign test, Wilson interval. Document bootstrap assumptions,
  multiple-comparison strategy, missing-data policy, and practical effect vs
  significance. Independent seed-level units (cluster/episode-aware); never
  treat correlated agents as independent replications.
- Sealed split validation (tuning / qualification / holdout), deterministic
  report assembly with stable ordering and fixed-width encodings, explicit
  invalid/missing results. Semantic run IDs exclude timing and machine
  metadata; execution receipts include them.
- Preserve legacy estimators via versioned adapters where conventions differ.
- Executor initially serial and bounded parallel local worlds; same semantic
  results at 1 and N workers.
- Landed: `crates/experiment` (`sim-experiment`, std, `forbid(unsafe_code)`,
  depends on `sim-core` only) + `tasks/experiment.mk`.
  `manifest`: immutable fail-closed manifest (schema/version, engine/ruleset
  identities, checkpoint/content digests, arms, seed population + split,
  RNG namespace, fidelity, metrics + direction, CPU/action budgets, stopping
  rule, uncertainty method, threshold, environment, provenance) with semantic
  digest (excludes environment/provenance) and full digest (includes them).
  `stats`: R type-7 linear-interpolation `percentile`, `summarize`,
  `paired_mean_difference` with seeded percentile bootstrap
  (`derive_metric_bootstrap_seed(base_seed, metric)`),
  `sign_test` (exact two-sided), `wilson_interval`/`wilson_interval_with_z`/
  `confidence_z`, `adjust_p_values` with `MultipleComparison::{Holm, Bonferroni,
  None}`. `legacy::{LegacyV1, StandardV1}` preserve nearest-rank percentile,
  modulo bootstrap resampling and ties folded into the sign test's
  non-positive side. `split::SplitCatalog` seals tuning/qualification/holdout,
  rejects foreign seeds, missing pairs and holdout tuning, issues
  `TuningAuthorization` bound to the catalog digest. `executor::execute` runs
  serial or bounded-parallel worlds with identical semantic results,
  deterministic semantic `SemanticRunId`, explicit `RunFailure`/`RunStatus`,
  active CPU/action budget enforcement and a separate `ExecutionReceipt`.
  `report::run_experiment` assembles a canonical zero-dependency JSON report
  (FNV-1a 64 identity digests, 9-decimal fixed precision, explicit nulls and
  failed runs; semantic digest excludes receipt metadata).
  Tests: `make experiment` -> 81 tests (lib 1, canonical 10, executor 8,
  legacy 9, manifest 10, report 14, split 7, stats 22); hand-computed tiny
  fixtures plus seeded larger tests; executor identical at 1, 4, 5 and 100
  workers. No donor parity claim.

### `sim-replay` (SIM-04)

- Artifact envelope records format version, codec and digest algorithm;
  consumer canonical bytes are opaque payloads. Digest verified before decode.
- Checkpoint carries schema/ruleset identity, clock, RNG and pending-work
  integrity validated by the consumer.
- Atomic file replacement for host tools; reject unknown/incompatible versions
  unless an explicit tested migration; reject corruption, truncation and
  malformed sizes.
- Compare ordered checkpoints, then identify first divergence via
  consumer-defined field/subsystem probes. Distinguish native deterministic
  replay, model/reference equivalence and external oracle parity.
- Continuation vs uninterrupted at >=10 checkpoints; event and RNG continuity.
- No requirement for a shared hash algorithm; algorithm and codec are
  identified in the envelope.
- Landed: `crates/replay` (`sim-replay`, std for host file IO only,
  `forbid(unsafe_code)`, no external deps). Envelope `simlib.replay` v1,
  magic `SIMREPLY`, fixed-width little-endian header (u16 version, u8 codec tag,
  u8 digest tag, u64 payload length, u64 clock, length-prefixed engine/ruleset/
  schema/profile identities, RNG + pending-work integrity digests, payload
  digest over header + payload, opaque payload). `CodecId::Raw` only (no
  compression); `DigestAlgorithm::{Fnv1a64, Sha256}` independently implemented
  with public spec vectors; digest verified before the consumer decoder runs.
  `ReplayConsumer`/`ReplayConfig` capture+restore checkpoints; `compare_checkpoints`
  returns first divergence with `SubsystemProbe` labels and `ReplayEquivalence::{
  NativeDeterministic, ModelReference, ExternalOracleParity}`. `file` module:
  temp file in same directory + fsync + rename atomic replace, `write_atomic_with`
  interruption hook, `read_artifact` verifies on read. 27 tests (`make replay`:
  6 unit + 6 continuation incl. 12 checkpoints + 15 envelope).

### `sim-evidence` (SIM-05)

- Synthetic claim/evidence schema: claim, source class, assumptions, reference
  fixture, oracle version, validation status, coverage and gap.
- Source classes distinguish proven invariants, fixture-backed behavior,
  inferred, synthetic, unknown and external parity; no automatic upgrade.
- Fail closed on gaps; reject incompatible claim/evidence combinations, missing
  claims, unsupported rules and digest changes.
- Compact coverage report and evidence-grade filter. External game-specific
  import belongs in consumers.
- Landed: `crates/evidence` (`sim-evidence`, `no_std` + alloc, no deps).
  `SourceClass::{Unknown, Inferred, Synthetic, FixtureBacked, ProvenInvariant,
  ExternalParity}` with `rank()` only used for report filtering, never for
  promotion. `qualify`/`qualify_with_fixtures` fail closed with explicit
  `QualificationRefusal` values: missing evidence/claims, non-validated status,
  unknown class, weaker evidence than claim, unsupported/unvalidated rules,
  assumption mismatch, recorded gaps, missing/empty coverage, fixture and
  oracle mismatches, fixture digest changes. `QualificationPolicy` starts empty
  (no supported rules). External parity requires matching explicit oracle
  versions. 29 tests in `crates/evidence/tests/evidence.rs`; `make evidence` ok.

### `examples/dual-consumer` (SIM-06)

- Public, synthetic dual-consumer vertical slice (`make dual-consumer`): two
  independently authored consumers with distinct conventions, each on the
  landed library — `seconds-economy` (`StreamScheme` + `LemireStreamRng`,
  `EventQueue<u64, ...>` keyed by `(tick, phase, seq)`) and `days-polity`
  (`ModuloStreamRng`, `EventQueue<DayKey, ...>`). Consumer version tags, stream
  ids and domain tags are consumer-owned; the library needed no contract gap
  for either convention.
- Both run through `run_experiment` (manifest, stats/report, sealed split),
  `execute_serial` and `execute_bounded(N)` for N in {2,3,5,8}, and sim-replay
  checkpoints (6 per consumer, uninterrupted vs resumed via
  `compare_checkpoints`). The proof asserts golden semantic digests equal
  across worker counts and 6/6 matched continuity rather than printing only.
- `sim-experiment` reports expose `full_json` whose `report` sub-object equals
  `semantic_json`; semantic digests exclude receipt metadata, so worker counts
  change full digests but not semantic ones.
- Local-only donor qualification (read-only donor worktrees under `.work/wt/`,
  artifacts in ignored `.work/donor-adapters/`) is unpublished and not a
  public parity claim; its summary and adapter contract observations stay in
  ignored `.work/donor-adapters/SUMMARY.md`.
- Adapter observations recorded for any future API change (no change made while
  frozen): consumer wrappers rely on `StreamScheme` const constructors and on
  `draws` counting every raw draw including rejected sampling attempts;
  `EventQueue` is not `Clone`, so both consumer kernels clone through
  `snapshot()`/`restore()`, which rely on `QueueSnapshot::into_entries()`
  returning canonical firing order and on `restore` accepting only unique
  sequence tickets below `next_sequence`.

### `sim-fidelity` (SIM-07, depends on 03–05)

- Pure qualification evaluator, promotion policy, certificate invalidation and
  audit sample selection.
- Certificates keyed by engine/ruleset, profile, scenario population, horizon,
  metric, intervention class and error/decision thresholds; invalidate on
  change until requalified. Unknown/unqualified metrics use the reference.
- Separate development screening profiles from production adaptive resolution;
  independently frozen tuning/qualification/holdout sets; never tune on
  holdouts. Audit randomized rejected candidates and measure false negatives.
  Record uncertainty and failed metrics.
- Landed: `crates/fidelity` (`sim-fidelity`, std, `forbid(unsafe_code)`, deps
  `sim-core`, `sim-evidence`, `sim-experiment`). `evaluator::evaluate` computes
  paired standardized effect-size error, sign and decision agreement, false
  acceptance/rejection counts and rates, interval coverage, integer CPU/action
  cost (no wall clock) and decision utility, with explicit missing-pair
  accounting and fail-closed invalid input. `model` defines profiles
  (`development-screening` vs `production-adaptive`), frozen scenario
  populations, horizons, metric identities/classes, intervention classes,
  predeclared `Thresholds`, certificate keys and invalidation/fallback reasons.
  `policy` issues certificates bound to engine/ruleset/profile/population/
  horizon/metric/intervention class/split/thresholds, validated as
  `SourceClass::Synthetic` evidence, with fail-closed verification, stale
  certificate rejection and explicit reference fallback for uncertified
  metrics; development screening is tuning-only and holdout tuning is rejected.
  `audit` samples screened-out candidates deterministically (canonical id order,
  SplitMix64 partial Fisher-Yates, 20% floor, full audit under 10, exact
  recorded inclusion probability) and measures false negatives with Wilson
  uncertainty and exact finding coverage. 52 tests (`make fidelity`: audit 15,
  evaluator 15, study 22). No game parity claim.

## Build and gates

- Pinned toolchain `1.100.1` (`rust-toolchain.toml`), edition 2024, declared
  `rust-version = "1.100"`, committed `Cargo.lock`, all cargo invocations
  `--locked --offline`.
- Root targets: `make quick` (lint + workspace tests + reference digest +
  elapsed), `make lint`, `make test`, `make doc`, `make check` (lint + test +
  doc), `make bench`, `make provenance`, `make clean`.
- Qualification targets: `make no-std` checks `sim-core` and `sim-evidence`
  against both Linux musl targets; `make release-build` builds the release
  workspace offline; `make musl` cross-builds the release workspace for both
  Linux musl targets with the repository `.cargo/config.toml` bundled
  `rust-lld` (the recipe clears `CARGO_ENCODED_RUSTFLAGS` so developer-level
  rustflags do not break musl linking); `make musl-tests` compiles every test
  binary for both targets and executes each in an architecture-matched labeled
  container, writing `target/qualification/musl-tests.txt` and printing an
  explicit skip when Docker is absent (cross-compilation is never reported as
  execution); `make release-repro` builds the workspace release target twice
  into separate ignored target directories and fails unless every release
  executable matches in size and SHA-256; `make release-bench` writes
  `target/qualification/release-bench.txt` with host, commit, dirty state,
  load, `timing_comparable`, median/p95, CPU/RSS, queue/RNG microbenchmarks and
  allocation checks; `make queue-bench` runs the release event-queue
  microbenchmark; `make qualify` runs the integrated manual gate.
- Slice gates: `make <slice>` from `tasks/<slice>.mk`; each runs the slice's
  focused tests (and benchmark receipt where the slice calls for it).
- Allocation evidence: `rng_bench` reports RSS-delta checks with a live positive
  control over 50M draws (16 KiB allowance); per-workload allocation counters are
  not instrumented because `unsafe` is forbidden, so RSS is reported for every
  measured workload and the counter limitation is recorded in the receipt.
- Manual-only: full release benchmarks, musl cross-builds, container test runs
  and qualification runs are never defaults. A benchmark taken while host load
  exceeds the quiet threshold is kept as a receipt only (`timing_comparable=false`),
  never promoted to a regression result. Local donor access is not a gate on
  synthetic acceptance; local donor qualification results stay in ignored
  `.work/` and the release candidate is labeled synthetic-only until at least
  two independently usable consumers adopt it.

## Fixtures and provenance

- Every file under `fixtures/` is listed in `fixtures/PROVENANCE.tsv` with
  `path`, `source_class`, `origin`, `license` and `sha256`.
  Allowed source classes: `synthetic-independently-authored`,
  `public-specification`. `make provenance` fails closed on unclassified
  files, missing fields, digest mismatch, duplicate rows or private donor
  identifiers in fixture content.
- Public fixtures are synthetic or assembled from public specifications. Donor
  vectors and baselines are captured locally under `.work/` and never tracked;
  public tests may only include independently authored or licensed-cleared
  vectors.
- `fixtures/seconds_domain.fixture` and `fixtures/days_domain.fixture` are the
  SIM-00 synthetic two-domain fixtures (integer seconds with ties; integer days
  with phases). The `vertical_slice` binary is their reference runner.

## Local donor workspace rules

- Donor main checkouts are read-only. Baseline runs use an external
  `CARGO_TARGET_DIR` under simlib `.work/`, `--locked --offline`.
- Adapter experiments happen only in local worktrees under the donor's own
  `.work/wt/`, are never pushed, and are reported as unqualified when access or
  a run is missing.
- `docs/roadmap.md` Status records only public-safe facts (commands, exit
  codes, elapsed time); private donor pins, content and results stay in ignored
  `.work/`.

## Lane contract

- One writer per owned path set; commit only on the lane branch, conventional
  commits with the slice ID in the body, push the lane branch before handoff.
- Report exact commands, exit codes and decisive output; state skipped targets
  and uncertainty. The coordinator independently reviews the diff against the
  base, the commit subjects and the gates before integrating to `main`.
