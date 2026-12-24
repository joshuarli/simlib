.PHONY: dual-consumer

dual-consumer: toolchain ## Run the synthetic dual-consumer end-to-end proof and its tests offline
	$(CARGO) test -p dual-consumer --locked --offline
	$(CARGO) run -p dual-consumer --locked --offline
