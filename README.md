# simlib

Deterministic computational research primitives for headless simulations.

The objective is reusable, independently consumable Rust libraries for seeded randomness, stable event ordering, reproducible experiments, replay, evidence and qualified multi-fidelity simulation. Domain mechanics, authoritative state, policies and presentation remain in their respective consumers. This is not a general-purpose game engine.

The first campaign targets two independently integrated consumers, followed by a shared exact-reference/accelerated-profile qualification loop. Existing behavior and serialization contracts are preserved; approximate models are trusted only for measured, explicitly qualified purposes.

**Status:** SIM-00 through SIM-13 have landed: workspace and pinned toolchain, `sim-core` (SplitMix64/PCG32, bounded sampling, stable event queue, generational ids, checked fixed-point), `sim-experiment`, `sim-replay`, `sim-evidence`, `sim-fidelity`, the `dual-consumer`, `numerics-adoption`, `branching`, `policy-eval`, `society`, `spatial` and `fidelity-study` synthetic examples, and an integrated local qualification gate. CK3lab (C9-S23) and Tornlab (C13-2) adopted `sim-core` at revision `36a6b8b` with existing digests preserved and passed paired post-adoption qualification within the <=5% median CPU gate; the campaign is concluded and the library is frozen to concrete downstream requirements. The release candidate stays labelled **synthetic-only**: no external game parity, donor adoption or production qualification is claimed. See [the roadmap](docs/roadmap.md) for the execution sequence, donor roles, acceptance criteria and environment limits. Agents start with [AGENTS.md](AGENTS.md); public contracts live in [docs/contracts.md](docs/contracts.md).

## Compatibility

- Rust 1.100.1 pinned via `rust-toolchain.toml` (edition 2024, `rust-version = "1.100"`), offline builds against the committed `Cargo.lock`.
- `sim-core` and `sim-evidence` are `no_std` + `alloc` checkable for both Linux musl targets. Other workspace crates use `std` hosts.
- Host release builds were validated on macOS arm64. Linux musl `aarch64-unknown-linux-musl` and `x86_64-unknown-linux-musl` release binaries cross-build and were executed in labeled architecture-matched containers, not on native Linux hosts.
- Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option (the Rust convention).

## Qualification commands

All commands run offline against the lockfile and write receipts under ignored `target/qualification/`; tracked docs summarize results without private data.

- `make check` — formatting, clippy with `-D warnings`, workspace tests and rustdoc with `-D warnings`.
- `make qualify` — manual integrated gate: toolchain, provenance, `make check`, `make no-std`, `make musl`, `make musl-tests`, release build, `make release-repro`, `make release-bench` and every slice gate. Manual-only, never a default.
- `make no-std` — `cargo check` of `sim-core` and `sim-evidence` against both Linux musl targets.
- `make musl` — release cross-build of the whole workspace for both Linux musl targets (the local `.cargo/config.toml` selects the bundled `rust-lld`; the recipe clears user rustflags for these targets).
- `make musl-tests` — compiles every workspace test binary for both Linux musl targets and runs each inside an architecture-matched labeled container (`DOCKER=/path/to/docker` overrides discovery). Missing Docker prints an explicit skip; cross-compilation alone is never reported as execution.
- `make release-repro` — two clean host release builds in separate target directories; fails unless every release executable matches in name, size and SHA-256.
- `make release-bench` — manual paired release timing/RSS receipt (default 9 measured repetitions, 1 warmup), with host, commit, load and `timing_comparable` recorded. The exact-donor-path 5% CPU gate is explicitly skipped while donor adoption is absent; timings from a loaded host are receipts only. The receipt labels the release candidate synthetic-only.
- `make bench` — release vertical-slice microbenchmark over both fixtures (median of 7 rounds). `make queue-bench` — release event-queue microbenchmark for both ordering schemes. These are micro-measurements, not consumer workload claims.
- `buildlib.toml` — read-only `buildlib`/`xsh` readiness profiles (`dev`: workspace, provenance and quick; `qualify`: workspace and the manual qualification gate) using existing local commands only; no dispatch or external services.

Allocation tracking: `rng_bench` records an RSS-delta allocation check with a live positive control (zero-growth allowance 16 KiB over 50M draws). Per-workload allocation counters are not instrumented because workspace binaries forbid unsafe code; RSS is reported for every measured workload and the counter is recorded as a limitation. Fuzzing is not wired: fuzzing requires `cargo-fuzz`, which is not installed in this environment, and is recorded as a skipped target.
