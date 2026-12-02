"""Opt-in, database-backed benchmarks for filtered similarity searches."""

import asyncio
from collections.abc import Iterator
from contextlib import ExitStack
from uuid import uuid4

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from psycopg import sql
from pytest_benchmark.fixture import BenchmarkFixture
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url

from langchain_postgres import Column, PGEngine, PGVector, PGVectorStore
from langchain_postgres.v2.indexes import DistanceStrategy
from langchain_postgres.vectorstores import DistanceStrategy as LegacyDistanceStrategy
from tests.utils import VECTORSTORE_CONNECTION_STRING, syncpg_client

ROWS = 4096
LIMIT = 5


@pytest.fixture(scope="module", params=["PGVector", "PGVectorStore"])
def store(request: pytest.FixtureRequest) -> Iterator[PGVector | PGVectorStore]:
    name = f"bench_filters_{uuid4().hex}"
    embeddings = DeterministicFakeEmbedding(size=2)
    with ExitStack() as cleanup:
        vectorstore: PGVector | PGVectorStore
        if request.param == "PGVector":
            pool = create_engine(VECTORSTORE_CONNECTION_STRING)
            cleanup.callback(pool.dispose)
            vectorstore = PGVector(
                connection=pool,
                collection_name=name,
                embeddings=embeddings,
                distance_strategy=LegacyDistanceStrategy.EUCLIDEAN,
            )
            cleanup.callback(vectorstore.delete_collection)
            relation = "langchain_pg_embedding"
        else:
            url = make_url(VECTORSTORE_CONNECTION_STRING)
            engine = PGEngine.from_connection_string(
                url.set(drivername="postgresql+asyncpg")
            )
            cleanup.callback(lambda: asyncio.run(engine.close()))
            engine.init_vectorstore_table(
                name,
                2,
                metadata_columns=[
                    Column("bucket", "INTEGER"),
                    Column("ordinal", "INTEGER"),
                ],
            )
            cleanup.callback(engine.drop_table, name)
            vectorstore = PGVectorStore.create_sync(
                engine,
                embeddings,
                name,
                metadata_columns=["bucket", "ordinal"],
                distance_strategy=DistanceStrategy.EUCLIDEAN,
            )
            relation = name

        for start in range(0, ROWS, 256):
            rows = range(start, min(start + 256, ROWS))
            vectorstore.add_embeddings(
                texts=[str(i) for i in rows],
                embeddings=[[float(i), 1.0] for i in rows],
                metadatas=[{"bucket": i % 64, "ordinal": i} for i in rows],
            )
        with syncpg_client() as conn:
            conn.execute(sql.SQL("ANALYZE {}").format(sql.Identifier(relation)))
        yield vectorstore


@pytest.mark.parametrize(
    ("metadata_filter", "expected"),
    [
        pytest.param(None, list(range(LIMIT)), id="unfiltered"),
        pytest.param(
            {"bucket": 17}, [17 + i * 64 for i in range(LIMIT)], id="equality"
        ),
        pytest.param(
            {"ordinal": {"$gte": ROWS - 32}},
            list(range(ROWS - 32, ROWS - 32 + LIMIT)),
            id="range",
        ),
        pytest.param(
            {"$and": [{"bucket": 17}, {"ordinal": {"$gte": ROWS // 2}}]},
            [ROWS // 2 + 17 + i * 64 for i in range(LIMIT)],
            id="conjunction",
        ),
    ],
)
def test_filtered_search(
    benchmark: BenchmarkFixture,
    store: PGVector | PGVectorStore,
    metadata_filter: dict | None,
    expected: list[int],
) -> None:
    def search() -> list[Document]:
        return store.similarity_search_by_vector(
            [0.0, 1.0], k=LIMIT, filter=metadata_filter
        )

    # Warm the connection and catch a filter that silently returns the wrong rows.
    assert [int(doc.page_content) for doc in search()] == expected
    docs = benchmark(search)
    assert [int(doc.page_content) for doc in docs] == expected
