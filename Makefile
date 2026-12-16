.PHONY: lint typecheck test test-eval reproduce-fast reproduce-full up down

PYTHON ?= python

lint:
	ruff check src tests scripts

typecheck:
	mypy src

test:
	pytest tests/unit tests/kernels tests/eval tests/chaos -q

test-eval:
	pytest tests/eval -v

reproduce-fast:
	$(PYTHON) scripts/reproduce_all.py --mode fast

reproduce-full:
	$(PYTHON) scripts/reproduce_all.py --mode full

up:
	docker compose --profile app up -d

down:
	docker compose --profile app down
