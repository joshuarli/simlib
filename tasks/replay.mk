.PHONY: replay

replay: toolchain ## Run focused sim-replay tests offline against the lockfile
	$(CARGO) test -p sim-replay --locked --offline
