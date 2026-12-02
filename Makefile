# Developer targets for bash users; scripts/dev.ps1 mirrors these for PowerShell.
# Usage: make test | make lint | make api | make dash | make labeler | make seed | make eval

PYTHON ?= python
ARGS ?=

.PHONY: help api dash labeler seed test lint eval

help:
	@echo "make api      start the FastAPI service on :8000"
	@echo "make dash     start the Next.js dashboard on :3000"
	@echo "make labeler  start the Bluesky labeler bridge on :4100"
	@echo "make seed     seed 30 demo posts into the local database"
	@echo "make test     pytest -q"
	@echo "make lint     ruff check + ruff format --check"
	@echo "make eval     python -m eval.run --gates 1 2 --scorer fake"

api:
	hhd api $(ARGS)

dash:
	cd dashboard && (test -d node_modules || npm install) && npm run dev

labeler:
	cd labeler && (test -d node_modules || npm install) && npm run start

seed:
	$(PYTHON) scripts/seed_demo.py $(ARGS)

test:
	$(PYTHON) -m pytest -q $(ARGS)

lint:
	ruff check src tests eval scripts
	ruff format --check src tests eval scripts

eval:
	$(PYTHON) -m eval.run --gates 1 2 --scorer fake $(ARGS)
