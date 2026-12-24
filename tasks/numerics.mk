.PHONY: numerics

numerics: toolchain ## Run focused SIM-09 identifiers/numerics tests and the adoption proof
	$(CARGO) test --locked --offline -p sim-core --test numerics
	$(CARGO) test --locked --offline -p sim-core --doc
	$(CARGO) test --locked --offline -p numerics-adoption
