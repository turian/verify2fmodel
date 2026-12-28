.DEFAULT_GOAL := help
.PHONY: help test verify verify-extraction check deploy odaq-release

WORKERS ?= 32
ODAQ_SOURCE ?= 64f2f2e7f8bc43a788d534a6c95a1372eacccf3b
CANDIDATE_DIR ?=
OUT_DIR ?=

help:
	@echo "make test and make verify (alias check) read the same hosted Rust, Lean and offline ODAQ checks for a clean HEAD."
	@echo "make verify-extraction reads the separate hosted proof when extraction inputs change."
	@echo "make odaq-release runs full 210-trial ODAQ candidate qualification on an approved Linux worker and writes odaq.json + odaq.sha256. It also saves private McGill answers, or reuses pinned ones from stage/."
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

target/context: scripts/context.rs scripts/context_sources.rs scripts/product.rs rust-toolchain.toml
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

# Targets for a verification devbox. They never install a tool. A missing or
# wrong-version tool prints BLOCKED and exits 2.
FUZZ_NIGHTLY := nightly-2026-11-25
FUZZ_RUNS ?= 1000000
FUZZ_SEED ?= 1
# A devbox has the nightly behind with-rust-nightly and no rustup.
FUZZ_CARGO = $(if $(shell command -v with-rust-nightly 2>/dev/null),with-rust-nightly cargo,cargo +$(FUZZ_NIGHTLY))
FUZZ = $(FUZZ_CARGO) fuzz
FUZZ_FLAGS := --fuzz-dir weekly --features readers
# rustc links with cc.
NEED_CC = command -v cc >/dev/null 2>&1 || { echo "BLOCKED make $@ requires a C compiler (cc)" >&2; exit 2; }
fuzz fuzz-controls rounding lean-proof: export RUSTUP_AUTO_INSTALL := 0
# libFuzzer builds check overflow and debug assertions, so the controls do too.
fuzz-controls: export CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS := true
fuzz-controls: export CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS := true

.PHONY: verification-help fuzz fuzz-controls rounding lean-proof
help: verification-help
verification-help:
	@echo "make fuzz compares the ODAQ receipt and clipped-score readers with restated rules (FUZZ_RUNS, FUZZ_SEED)."
	@echo "make fuzz-controls runs the same comparison on fixed inputs with planted wrong rules, on stable Rust."
	@echo "make rounding perturbs, with Verrou, the score reducers, calibration and clip. Nothing here scores audio."
	@echo "make lean-proof builds the Lean model and runs check_lake, check_axioms and check_statement. No Aeneas."

fuzz:
	@$(FUZZ_CARGO) --version 2>/dev/null | grep -q -- -nightly || { echo "BLOCKED make fuzz requires the $(FUZZ_NIGHTLY) toolchain" >&2; exit 2; }
	@$(FUZZ) --version 2>/dev/null | grep -qx 'cargo-fuzz 0.13.2' || { echo "BLOCKED make fuzz requires cargo-fuzz 0.13.2" >&2; exit 2; }
	@mkdir -p target
	@$(MAKE) --no-print-directory fuzz-controls
	@for spec in receipt:4096 score:64; do name=$${spec%:*}; log=target/fuzz-$$name.log; $(FUZZ) run $(FUZZ_FLAGS) $$name -- -runs=$(FUZZ_RUNS) -seed=$(FUZZ_SEED) -max_len=$${spec#*:} -len_control=0 -print_final_stats=1 >$$log 2>&1 || { tail -n 60 $$log >&2; exit 1; }; grep -E '^stat::number_of_executed_units:[[:space:]]+$(FUZZ_RUNS)$$' $$log || { echo "$$name did not run $(FUZZ_RUNS) cases" >&2; exit 1; }; done
	@git diff --exit-code -- weekly/Cargo.lock

fuzz-controls:
	@command -v cargo >/dev/null 2>&1 || { echo "BLOCKED make fuzz-controls requires cargo" >&2; exit 2; }
	@$(NEED_CC)
	@command -v c++ >/dev/null 2>&1 || { echo "BLOCKED make fuzz-controls requires a C++ compiler (c++)" >&2; exit 2; }
	@cargo fetch --locked
	@cargo fetch --locked --manifest-path weekly/Cargo.toml
	@cargo run --release --locked --manifest-path weekly/Cargo.toml --features readers --bin reader-controls

VALGRIND ?= valgrind
rounding:
	@$(VALGRIND) --version 2>/dev/null | grep -qx 'valgrind-3.26.0' && $(VALGRIND) --quiet --tool=verrou true || { echo "BLOCKED make rounding requires Verrou 2.7.0 on valgrind 3.26.0" >&2; exit 2; }
	@$(RUSTC) --version >/dev/null 2>&1 || { echo "BLOCKED make rounding requires rustc" >&2; exit 2; }
	@$(NEED_CC)
	@mkdir -p target
	@$(RUSTC) --edition=2024 -O weekly/scores.rs -o target/rounding-scores
	@VALGRIND="$(VALGRIND)" target/rounding-scores

LEAN_VERSION = $(shell cut -d: -f2 lean-toolchain | tr -d v)
lean-proof:
	@lean --version 2>/dev/null | grep -qF 'version $(LEAN_VERSION),' || { echo "BLOCKED make lean-proof requires Lean $(LEAN_VERSION)" >&2; exit 2; }
	@bwrap --unshare-user --unshare-net --ro-bind / / true || { echo "BLOCKED make lean-proof requires a bubblewrap that can isolate the network" >&2; exit 2; }
	@cargo --version >/dev/null 2>&1 || { echo "BLOCKED make lean-proof requires cargo" >&2; exit 2; }
	@$(NEED_CC)
	@cargo build --locked --bin check_lake --bin check_axioms --bin check_statement
	@lake build Model Challenge StatementChecks
	@target/debug/check_lake
	@target/debug/check_axioms
	@target/debug/check_statement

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
