.PHONY: rng

rng: toolchain ## Run focused RNG tests and print the draws/sec allocation receipt
	$(CARGO) test --locked --offline -p sim-core --test rng_reference --test rng_sampling --test rng_adapters
	$(CARGO) build --release --locked --offline --bin rng_bench
	target/release/rng_bench
