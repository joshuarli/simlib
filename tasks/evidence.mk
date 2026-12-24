.PHONY: evidence
evidence: toolchain ## Run focused sim-evidence schema, qualification and report tests
	$(CARGO) test -p sim-evidence --locked --offline
