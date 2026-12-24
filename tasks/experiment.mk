# SIM-03 experiment slice gate.
.PHONY: experiment
experiment: toolchain ## Run focused sim-experiment tests offline against the lockfile
	$(CARGO) test -p sim-experiment --locked --offline
