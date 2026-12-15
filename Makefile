.DEFAULT_GOAL := help
.PHONY: help test verify verify-extraction check deploy

help:
	@echo "make odaq-release compares 16 and 24 workers offline on the Octave profile. See adapters/odaq/README.md."
	@echo "make test and make verify (alias check) read the same hosted Rust, Lean and offline ODAQ checks for a clean HEAD."
	@echo "make verify-extraction reads the separate hosted proof when extraction inputs change."
	@echo "The receipt reader requires rustc and bakery. Full ODAQ replay is a separate manual workflow. Deployment is unavailable."

test verify verify-extraction:
	@command -v rustc >/dev/null || { echo "BLOCKED install rustc to read hosted results" >&2; exit 2; }
	@set -eu; dir=$$(mktemp -d); trap 'rm -f "$$dir/suite"; rmdir "$$dir"' EXIT; \
	rustc --edition=2024 src/bin/suite.rs -o "$$dir/suite"; \
	"$$dir/suite" "$@"

check: verify

deploy:
	@echo "BLOCKED this project has no deployment path" >&2; exit 2

.PHONY: maintenance-help
help: maintenance-help
maintenance-help:
	@echo "make check-deps checks update rules. make audit queries GitHub and OSV for advisories."
	@echo "make cite prints BibTeX for this commit. make update-citation refreshes the citation."

.PHONY: cite update-citation check-deps audit check-uv
cite update-citation check-deps audit: check-uv
check-uv:
	@test "$$(uv --version | cut -d' ' -f2)" = "0.13.10" || { echo "Expected uv 0.13.10" >&2; exit 2; }

cite:
	@uv run --no-build --script scripts/citation.py --bibtex

update-citation:
	@uv run --no-build --script scripts/citation.py --write

check-deps:
	@uv run --no-build --script scripts/dependencies.py

audit:
	@uv run --no-build --script scripts/dependencies.py --audit

.PHONY: odaq-release
odaq-release:
	@timeout -k 10s 40m python3 -IB adapters/odaq/octave.py
