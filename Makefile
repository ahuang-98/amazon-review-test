# Run from the project root. Override PYTHON if using a virtual environment.
PYTHON ?= python3

.PHONY: check test audit check-export

check: test audit

test:
	$(PYTHON) -m unittest discover -v

audit:
	$(PYTHON) audit_reviews.py

# Requires the private CSV from the Athena sampling query.
check-export:
	$(PYTHON) audit_reviews.py --athena data/reviews.csv

.PHONY: setup verify validate finish
setup:
	bash scripts/setup.sh

verify:
	uv run --locked python -m pytest -q

validate:
	bash scripts/run_pipeline.sh --reuse

finish:
	bash scripts/finish.sh
