.PHONY: queue

queue: toolchain ## Run SIM-02 queue contract and oracle property tests offline
	$(CARGO) test --locked --offline -p sim-core --test queue
