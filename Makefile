.DEFAULT_GOAL := help
.PHONY: help test verify verify-extraction check deploy odaq-release

WORKERS ?= 32
ODAQ_SOURCE ?= 64f2f2e7f8bc43a788d534a6c95a1372eacccf3b
CANDIDATE_DIR ?=
OUT_DIR ?=
ODAQ_BIN_DIR ?= $(if $(DEVBOX_DATA_DIR),$(DEVBOX_DATA_DIR)/bin,$(if $(DEVBOX_DATA_IN),$(DEVBOX_DATA_IN)/bin,))

help:
	@echo "make test and make verify (alias check) read the same hosted Rust, Lean and offline ODAQ checks for a clean HEAD."
	@echo "make verify-extraction reads the separate hosted proof when extraction inputs change."
	@echo "make odaq-release runs full 210-trial ODAQ candidate qualification on an approved Linux worker and writes odaq.json + odaq.sha256."
	@echo "The receipt reader requires rustc and bakery. Deployment is unavailable."

test verify verify-extraction: target/suite
	@target/suite "$@"

odaq-release:
	@test "$$(uname -s)" = "Linux" || { echo "BLOCKED make odaq-release requires an approved Linux worker (refused on $$(uname -s))" >&2; exit 2; }
	@if command -v cargo >/dev/null 2>&1; then cargo build --locked --bin check_stage --bin replay_odaq --bin odaq_release && WORKERS="$(WORKERS)" ODAQ_SOURCE="$(ODAQ_SOURCE)" CANDIDATE_DIR="$(CANDIDATE_DIR)" OUT_DIR="$(OUT_DIR)" target/debug/odaq_release; elif [ -n "$(ODAQ_BIN_DIR)" ] && [ -x "$(ODAQ_BIN_DIR)/odaq_release" ]; then WORKERS="$(WORKERS)" ODAQ_SOURCE="$(ODAQ_SOURCE)" CANDIDATE_DIR="$(CANDIDATE_DIR)" OUT_DIR="$(OUT_DIR)" "$(ODAQ_BIN_DIR)/odaq_release"; else echo "BLOCKED make odaq-release requires cargo or prebuilt verifier binaries in DEVBOX_DATA_DIR/bin" >&2; exit 2; fi

RUSTC ?= rustc
target/suite: src/bin/suite.rs rust-toolchain.toml
	@mkdir -p "$(@D)"
	@$(RUSTC) --edition=2024 "$<" -o "$@"

target/context: scripts/context.rs rust-toolchain.toml
	@mkdir -p "$(@D)"
	@$(RUSTC) --edition=2024 "$(CURDIR)/$<" -o "$@"

check: verify

deploy:
	@echo "BLOCKED this project has no deployment path" >&2
	@exit 2

.PHONY: maintenance-help
help: maintenance-help
maintenance-help:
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
