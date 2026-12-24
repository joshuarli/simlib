# simlib developer tasks. Logic lives in Cargo or scripts; make only dispatches.
# `make help` lists targets. Local gates run offline against the lockfile.

SHELL := bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help
MAKEFLAGS += --no-print-directory

# Use the pinned toolchain even when no rustup shim is on PATH.
TOOLCHAIN := 1.100.1
RUSTUP ?= $(shell command -v rustup 2>/dev/null || true)
ifneq ($(RUSTUP),)
  RUST_CARGO := $(shell $(RUSTUP) which --toolchain $(TOOLCHAIN) cargo 2>/dev/null || true)
  ifneq ($(RUST_CARGO),)
    export PATH := $(patsubst %/,%,$(dir $(RUST_CARGO))):$(PATH)
  endif
endif
CARGO ?= cargo

# Slice-owned gates live in tasks/<slice>.mk so lanes keep disjoint files.
include $(wildcard tasks/*.mk)

FIXTURES := fixtures/seconds_domain.fixture fixtures/days_domain.fixture
REFERENCE_FIXTURE := fixtures/seconds_domain.fixture

.PHONY: help toolchain lint test doc check provenance bench quick clean

help: ## List targets
	@grep -hE '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*## "}{printf "  %-12s %s\n", $$1, $$2}'

toolchain: ## Verify the pinned Rust toolchain is active
	@case "$$(rustc --version)" in "rustc $(TOOLCHAIN) "*) ;; *) echo "error: need rustc $(TOOLCHAIN), got $$(rustc --version)" >&2; exit 1;; esac

lint: toolchain ## Format and lint checks (fmt --check, clippy -D warnings)
	$(CARGO) fmt --all -- --check
	$(CARGO) clippy --workspace --all-targets --locked --offline -- -D warnings

test: toolchain ## Run workspace tests offline against the lockfile
	$(CARGO) test --workspace --locked --offline

doc: toolchain ## Build documentation denying warnings
	RUSTDOCFLAGS="-D warnings" $(CARGO) doc --workspace --no-deps --locked --offline

check: lint test doc ## Full local static and test gate

provenance: ## Verify fixtures carry source/license classification and digests
	scripts/provenance.sh

bench: toolchain ## Run the release vertical-slice benchmark (median of 7 rounds)
	$(CARGO) build --release --locked --offline --bin vertical_slice
	@for fixture in $(FIXTURES); do target/release/vertical_slice "$$fixture" --bench; done

quick: ## Fast bounded gate: lint, tests, reference digest and elapsed time
	@start=$$(date +%s); \
	$(MAKE) --no-print-directory lint test; \
	digest=$$(target/debug/vertical_slice $(REFERENCE_FIXTURE) | sed -n 's/^digest=//p'); \
	end=$$(date +%s); \
	echo "quick: ok gate=lint+test fixture=$(REFERENCE_FIXTURE) digest=$$digest elapsed=$$((end-start))s"

clean: ## Remove build output
	$(CARGO) clean
