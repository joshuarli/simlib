# SIM-07 fidelity slice gate.
.PHONY: fidelity
fidelity: toolchain ## Run focused sim-fidelity tests offline against the lockfile
	$(CARGO) test -p sim-fidelity --locked --offline
