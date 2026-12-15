.DEFAULT_GOAL := help
.PHONY: help test verify verify-extraction check deploy

help:
	@echo "make test and make verify (alias check) read the same hosted Rust, Lean and offline ODAQ checks for a clean HEAD."
	@echo "make verify-extraction reads the separate hosted proof when extraction inputs change."
	@echo "The receipt reader requires rustc and bakery. Full ODAQ replay is a separate manual workflow. Deployment is unavailable."

test verify verify-extraction: target/suite
	@target/suite "$@"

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
