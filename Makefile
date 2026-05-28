.DEFAULT_GOAL := help
SHELL := /bin/bash

VENV ?= .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.PHONY: help bootstrap install dev test lint format type-check db-up db-down seed clean eval ui

help: ## Show this help
	@awk 'BEGIN {FS = ":.*##"; printf "Usage:\n  make <target>\n\nTargets:\n"} \
		/^[a-zA-Z_-]+:.*##/ { printf "  %-15s %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

bootstrap: ## Full setup: venv, deps, docker, schema, sample data
	./scripts/bootstrap.sh

install: ## Create venv and install runtime deps
	python3.11 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -e .

dev: ## Create venv and install dev deps
	python3.11 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"

test: ## Run pytest
	$(PY) -m pytest

lint: ## Run ruff (no autofix)
	$(PY) -m ruff check src tests

format: ## Run ruff format + autofix
	$(PY) -m ruff format src tests
	$(PY) -m ruff check --fix src tests

type-check: ## Run mypy
	$(PY) -m mypy src/sentinel

db-up: ## Start Postgres + pgvector
	docker compose -f docker/docker-compose.yml up -d postgres

db-down: ## Stop Postgres
	docker compose -f docker/docker-compose.yml down

seed: ## Apply schema + load postmortems + runbooks
	$(PY) scripts/seed_db.py

eval: ## Replay the golden set and write eval_results.json
	$(PY) -m sentinel.cli eval replay --output eval_results.json

eval-baseline: ## Promote current eval_results.json to the committed baseline
	@test -f eval_results.json || (echo "run 'make eval' first"; exit 1)
	cp eval_results.json eval_baseline.json
	git add eval_baseline.json eval_results.json
	git commit -m "eval: update baseline $$(date -u +%Y-%m-%d)"
	@echo "baseline committed. push with: git push"

ui: ## Launch the Streamlit demo
	$(PY) -m streamlit run src/sentinel/ui/streamlit_app.py

clean: ## Remove caches and build artifacts
	rm -rf .pytest_cache .mypy_cache .ruff_cache __pycache__ \
		src/*.egg-info build dist coverage.xml htmlcov \
		**/__pycache__ 2>/dev/null || true
