.DEFAULT_GOAL := help
.PHONY: help test verify verify-extraction check deploy odaq-release

WORKERS ?= 32
ODAQ_SOURCE ?= 64f2f2e7f8bc43a788d534a6c95a1372eacccf3b
CANDIDATE_DIR ?=
OUT_DIR ?=

help:
	@echo "make test and make verify (alias check) read the same hosted Rust, Lean and offline ODAQ checks for a clean HEAD."
	@echo "make verify-extraction reads the separate hosted proof when extraction inputs change."
	@echo "make odaq-release runs full 210-trial ODAQ candidate qualification on an approved Linux worker and writes odaq.json + odaq.sha256."
	@echo "The receipt reader requires rustc and bakery. Deployment is unavailable."
	@echo "On a qualification worker, release --cuda-apply ENTRY LOG binds the worker digest."
	@echo "Use release --cuda-check CUDA_JSON --require-structured to audit the matrix. Add --require-passing to reject failures."

test verify verify-extraction: target/suite
	@target/suite "$@"

odaq-release:
	@test "$$(uname -s)" = "Linux" || { echo "BLOCKED make odaq-release requires an approved Linux worker (refused on $$(uname -s))" >&2; exit 2; }
	@command -v cargo >/dev/null 2>&1 || { echo "BLOCKED make odaq-release requires cargo (pinned Rust toolchain from rust-toolchain.toml)" >&2; exit 2; }
	@cargo build --locked --bin check_stage --bin replay_odaq --bin odaq_release
	@WORKERS="$(WORKERS)" ODAQ_SOURCE="$(ODAQ_SOURCE)" CANDIDATE_DIR="$(CANDIDATE_DIR)" OUT_DIR="$(OUT_DIR)" target/debug/odaq_release

RUSTC ?= rustc
target/suite: src/bin/suite.rs scripts/required_steps.rs rust-toolchain.toml
	@mkdir -p "$(@D)"
	@$(RUSTC) --edition=2024 "$<" -o "$@"

target/context: scripts/context.rs rust-toolchain.toml
	@mkdir -p "$(@D)"
	@$(RUSTC) --edition=2024 "$(CURDIR)/$<" -o "$@"

check: verify

deploy:
	@echo "BLOCKED this project has no deployment path" >&2
	@exit 2

.PHONY: rust-tests
rust-tests:
	@test "$$(uname -s)" = "Linux" || { echo "BLOCKED make rust-tests runs on a Linux devbox, not $$(uname -s); run it through devbox run" >&2; exit 2; }
	@mkdir -p target
	@$(RUSTC) --edition=2024 scripts/rust_tests.rs -o target/rust_tests
	@target/rust_tests

.PHONY: maintenance-help
help: maintenance-help
maintenance-help:
	@echo "make rust-tests runs the ordinary Rust tests on a Linux devbox with the pinned toolchain, checked by SHA-256."
	@echo "make check-deps checks update rules. make audit queries GitHub and OSV for advisories."
	@echo "make cite prints BibTeX for this commit. make update-citation refreshes the citation."

.PHONY: cite update-citation check-deps audit
cite:
	@cargo run --quiet --locked --bin citation -- --bibtex

update-citation:
	@cargo run --quiet --locked --bin citation -- --write

check-deps:
	@cargo run --quiet --locked --bin dependencies

audit:
	@cargo run --quiet --locked --bin dependencies -- --audit

.PHONY: kani kani-help
help: kani-help
kani-help:
	@echo "make kani checks the boundary scanner on short inputs, and the historical frame list, with Kani 0.68.0; BLOCKED without it."

kani:
	@mkdir -p target
	@$(RUSTC) --edition=2024 scripts/kani_gate.rs -o target/kani_gate
	@target/kani_gate

.PHONY: extraction-proof extraction-help
help: extraction-help
extraction-help:
	@echo "make extraction-proof extracts the five-sample gate with Charon and Aeneas, checks it in Lean and runs its mutation control; tools come from PATH."

extraction-proof:
	@command -v cargo >/dev/null 2>&1 || { echo "BLOCKED make extraction-proof: cargo is not on PATH" >&2; exit 2; }
	@cargo build --quiet --locked --bin extraction_proof
	@target/debug/extraction_proof

.PHONY: mutants mutants-help
help: mutants-help
mutants-help:
	@echo "make mutants checks that tests notice changes to score, clipping and receipt code (cargo-mutants 27.1.0, about 1900 mutants). SLICE=name picks slices; MUTANT_JOBS=4 sets workers."

SLICE ?=
MUTANT_JOBS ?= 4
mutants:
	@mkdir -p target
	@$(RUSTC) --edition=2024 scripts/mutants.rs -o target/mutants_runner
	@MUTANT_JOBS="$(MUTANT_JOBS)" target/mutants_runner $(SLICE)
