from typing import Iterable
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from langchain_postgres.v2.async_vectorstore import AsyncPGVectorStore


@pytest.mark.parametrize("method", ["aadd_texts", "aadd_embeddings"])
@pytest.mark.parametrize("use_iterator", [False, True])
@pytest.mark.parametrize("ids", [None, ["id-1", "id-2"]])
async def test_add_preserves_text_iterables(
    method: str, use_iterator: bool, ids: list[str] | None
) -> None:
    mock_conn = AsyncMock()
    mock_engine = MagicMock()
    mock_engine.connect.return_value.__aenter__.return_value = mock_conn
    create_key = getattr(AsyncPGVectorStore, "_AsyncPGVectorStore__create_key")
    vectorstore = AsyncPGVectorStore(
        create_key,
        engine=mock_engine,
        embedding_service=DeterministicFakeEmbedding(size=2),
        table_name="test_table",
    )
    texts = ["first", "second"]
    iterable: Iterable[str] = iter(texts) if use_iterator else texts
    if method == "aadd_texts":
        added_ids = await vectorstore.aadd_texts(iterable, ids=ids)
    else:
        added_ids = await vectorstore.aadd_embeddings(
            iterable, [[1.0, 0.0], [0.0, 1.0]], ids=ids
        )

    assert len(added_ids) == len(texts)
    assert len(set(added_ids)) == len(texts)
    assert mock_conn.execute.await_count == len(texts)
    assert [
        call.args[1]["content"] for call in mock_conn.execute.await_args_list
    ] == texts
    assert [
        call.args[1]["langchain_id"] for call in mock_conn.execute.await_args_list
    ] == added_ids
    if ids is not None:
        assert added_ids == ids
