# SIM-13 integrated qualification gate. Manual-only: release benchmarks,
# musl cross-builds and container runs stay separate documented commands.
.PHONY: qualify

qualify: toolchain provenance check ## Run integrated local qualification gates offline (manual)
	$(CARGO) build --workspace --release --locked --offline
	$(MAKE) --no-print-directory rng queue experiment replay evidence fidelity numerics branch-study policy-study transfer dual-consumer fidelity-study
