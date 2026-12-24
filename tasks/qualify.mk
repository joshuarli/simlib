# SIM-13 integrated qualification gate. Manual-only: never a default target.
# Receipts land under ignored target/qualification/. A loaded host still records
# its benchmark receipt, but marks timing_comparable=false instead of passing a
# performance gate.
.PHONY: qualify no-std release-build musl musl-tests release-repro release-bench queue-bench

TRIPLES := aarch64-unknown-linux-musl x86_64-unknown-linux-musl
PYTHON ?= python3
DOCKER ?= $(shell command -v docker 2>/dev/null || true)

qualify: toolchain provenance check no-std musl musl-tests release-build release-repro release-bench ## Run integrated local qualification gates offline (manual)
	$(MAKE) --no-print-directory rng queue experiment replay evidence fidelity numerics branch-study policy-study transfer dual-consumer fidelity-study

no-std: toolchain ## Check no_std core crates against both Linux musl targets
	for triple in $(TRIPLES); do \
		$(CARGO) check --locked --offline -p sim-core -p sim-evidence --target $$triple || exit 1; \
	done

release-build: toolchain ## Build the release workspace offline
	$(CARGO) build --workspace --release --locked --offline

queue-bench: toolchain ## Run the release event-queue microbenchmark
	$(CARGO) build --release --locked --offline --bin queue_bench
	target/release/queue_bench

musl: toolchain ## Cross-build the release workspace for both Linux musl targets
	for triple in $(TRIPLES); do \
		env CARGO_ENCODED_RUSTFLAGS= $(CARGO) build --workspace --release --locked --offline --target $$triple || exit 1; \
	done

musl-tests: toolchain ## Execute Linux musl tests in architecture-matched containers when Docker is available
	@if [ -z "$(DOCKER)" ]; then \
		echo "musl-tests: skipped (no docker on PATH; set DOCKER=/path/to/docker)"; \
	else \
		DOCKER="$(DOCKER)" $(PYTHON) scripts/musl-tests.py; \
	fi

release-repro: toolchain ## Rebuild release twice clean and compare every executable SHA-256
	$(PYTHON) scripts/release-repro.py

release-bench: release-build musl ## Run paired release benchmark receipt on a quiet host (manual)
	$(PYTHON) scripts/release-bench.py
