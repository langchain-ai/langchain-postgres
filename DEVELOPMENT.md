# Setting up a Development Environment

This document details how to set up a local development environment that will
allow you to contribute changes to the project.

Acquire sources and create virtualenv.
```shell
git clone https://github.com/langchain-ai/langchain-postgres
cd langchain-postgres
uv venv --python=3.13
source .venv/bin/activate
```

Install package in editable mode.
```shell
uv sync --group test
```

Start PostgreSQL/PGVector.
```shell
docker run --rm -it --name pgvector-container \
  -e POSTGRES_USER=langchain \
  -e POSTGRES_PASSWORD=langchain \
  -e POSTGRES_DB=langchain_test \
  -p 6024:5432 pgvector/pgvector:pg16 \
  postgres -c log_statement=all
```

Invoke test cases.
```shell
export POSTGRES_PORT=6024
pytest -vvv
```

## Benchmark metadata-filtered vector searches

Use a disposable pgvector database with the connection settings above. Run the
benchmark explicitly from the repository root.

```shell
uv run --frozen --group test --group benchmark pytest tests/benchmarks/pgvector_filters.py --benchmark-json=before.json
```

Each backend gets the same 4,096 precomputed vectors. The benchmark reports
end-to-end latency for the nearest five documents with no filter, equality
(64 matching rows), a range (32 rows), and a conjunction (32 rows). It covers
both `PGVector`'s JSONB metadata (psycopg) and `PGVectorStore`'s typed
metadata columns (asyncpg).
Each search has a known result order. Data loading, PostgreSQL statistics
collection, and result checks are outside the timed calls.

For a comparison, run the same command on the other revision with
`--benchmark-json=after.json`, then compare the two files.

```shell
uv run --group benchmark pytest-benchmark compare before.json after.json
```

Compare the same case on the same PostgreSQL instance with the same database
settings. The benchmark uses each store's default indexes and warms each search
before timing. It deletes its own collection or table after the run. The legacy
store's shared tables and the pgvector extension remain in the test database.
