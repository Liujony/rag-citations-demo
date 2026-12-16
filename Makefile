PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
PG_DSN ?= postgresql://rag:rag@127.0.0.1:5433/rag

.PHONY: install dev test eval bench pg-up pg-down pg-wait pgvector-demo pgvector-local docker-build docker-run clean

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

# --- pgvector mode -----------------------------------------------------------------
# pg-up / pg-down / pg-wait: the Postgres + pgvector container from docker-compose.yml.
# pgvector-demo: container up, psycopg installed, server started in pgvector mode.
# pgvector-local: the same retrieval path against the in-process store, no Docker.

pg-up:
	docker compose up -d pg

pg-down:
	docker compose down

pg-wait:
	@for i in $$(seq 1 30); do \
		docker compose exec -T pg pg_isready -U rag -d rag >/dev/null 2>&1 && echo "postgres ready" && exit 0; \
		sleep 1; \
	done; echo "postgres did not become ready in 30s" >&2; exit 1

pgvector-demo: install pg-up pg-wait
	$(BIN)/pip install -q 'psycopg[binary]'
	RAG_PG_DSN=$(PG_DSN) $(BIN)/python -m app.cli --retrieval pgvector

pgvector-local: install
	RAG_VECTOR_STORE=memory $(BIN)/python -m app.cli --retrieval pgvector

docker-build:
	docker build -t rag-citations-demo .

docker-run:
	docker run --rm -p 8000:8000 rag-citations-demo

clean:
	rm -rf $(VENV) .pytest_cache **/__pycache__ eval-results.json bench-results.json
