# SIM-12 selective transfer gate.
.PHONY: transfer

transfer: toolchain ## Run synthetic society and spatial example tests offline
	$(CARGO) test --locked --offline -p society -p spatial
	$(CARGO) run --locked --offline -p society --bin society-study
	$(CARGO) run --locked --offline -p spatial --bin spatial-study
