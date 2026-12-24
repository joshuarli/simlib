# simlib

Deterministic computational research primitives for headless simulations.

The objective is reusable, independently consumable Rust libraries for seeded randomness, stable event ordering, reproducible experiments, replay, evidence and qualified multi-fidelity simulation. Domain mechanics, authoritative state, policies and presentation remain in their respective consumers. This is not a general-purpose game engine.

The first campaign targets two independently integrated consumers, followed by a shared exact-reference/accelerated-profile qualification loop. Existing behavior and serialization contracts are preserved; approximate models are trusted only for measured, explicitly qualified purposes.

**Status:** SIM-00 landed: workspace, pinned toolchain, synthetic two-domain fixtures and the `sim-core` vertical slice (`make quick`, `make provenance`). See [the roadmap](docs/roadmap.md) for the execution sequence, donor roles, acceptance criteria and environment limits. Agents start with [AGENTS.md](AGENTS.md); public contracts live in [docs/contracts.md](docs/contracts.md).

Tier 3 independent research infrastructure. No license is implied by public repository visibility; external redistribution remains subject to explicit licensing.
