# SIM-10 branching storage study gate.
.PHONY: branch-study
branch-study: toolchain ## Run branching semantic proof and release benchmark study offline
	$(CARGO) test -p branching --locked --offline
	$(CARGO) build --release --locked --offline --bin branch-study
	target/release/branch-study
