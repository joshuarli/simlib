# SIM-11 policy evaluation slice gate.
.PHONY: policy-study

policy-study: toolchain ## Run the synthetic policy evaluation study and its tests offline
	$(CARGO) test -p policy-eval --locked --offline
	$(CARGO) run -p policy-eval --locked --offline
