# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

"""Unit tests for LanceDBVectorStore SQL filter conversion and document deletion."""

from __future__ import annotations

from typing import Any

from gepa.adapters.generic_rag_adapter.vector_stores.lancedb_store import LanceDBVectorStore


def _make_store(table: Any = None) -> LanceDBVectorStore:
    # Bypass __init__ because lancedb is an optional runtime dependency.
    store = object.__new__(LanceDBVectorStore)
    store.db = None
    store.table_name = "test_docs"
    store.embedding_function = None
    store.table = table
    return store


def test_convert_filters_formats_booleans_as_sql_literals() -> None:
    store = _make_store()
    assert store._convert_filters({"active": True, "deleted": False}) == "active = true AND deleted = false"


def test_convert_filters_handles_booleans_mixed_lists_and_escaping() -> None:
    store = _make_store()
    assert store._convert_filters({"path": ["a\\b", "c'd"]}) == "path IN ('a\\\\b', 'c''d')"
    assert store._convert_filters({"flag": [True, False]}) == "flag IN (true, false)"
    assert store._convert_filters({"mixed": ["x", 1, True]}) == "mixed IN ('x', 1, true)"
    assert store._convert_filters({"tag": []}) == "false"


def test_delete_documents_passes_sql_where_string() -> None:
    recorded: list[Any] = []

    class FakeTable:
        def delete(self, where: str) -> None:
            recorded.append(where)

    store = _make_store(table=FakeTable())

    assert store.delete_documents(["doc'1"]) is True
    assert store.delete_documents(["doc_1", "doc_2"]) is True
    assert recorded == ["id IN ('doc''1')", "id IN ('doc_1', 'doc_2')"]


def test_delete_documents_handles_empty_ids_and_missing_table() -> None:
    recorded: list[Any] = []

    class FakeTable:
        def delete(self, where: str) -> None:
            recorded.append(where)

    store_with_table = _make_store(table=FakeTable())
    assert store_with_table.delete_documents([]) is True
    assert recorded == []

    store_without_table = _make_store(table=None)
    assert store_without_table.delete_documents(["doc_1"]) is True
