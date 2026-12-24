# SIM-08 fidelity study slice gate.
.PHONY: fidelity-study

fidelity-study: toolchain ## Run the synthetic fidelity transfer study and its tests offline
	$(CARGO) test -p fidelity-study --locked --offline
	$(CARGO) run -p fidelity-study --locked --offline
