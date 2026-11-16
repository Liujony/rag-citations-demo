PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin

.PHONY: install dev test eval bench docker-build docker-run clean

install:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements-dev.txt

dev: install
	$(BIN)/uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

test: install
	$(BIN)/pytest -q

eval: install
	$(BIN)/python scripts/eval.py

bench: install
	$(BIN)/python scripts/bench.py --runs 40

docker-build:
	docker build -t rag-citations-demo .

docker-run:
	docker run --rm -p 8000:8000 rag-citations-demo

clean:
	rm -rf $(VENV) .pytest_cache **/__pycache__ eval-results.json bench-results.json
