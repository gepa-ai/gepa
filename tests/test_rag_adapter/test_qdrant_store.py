# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

from __future__ import annotations

import random
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from gepa.adapters.generic_rag_adapter.vector_stores.qdrant_store import QdrantVectorStore


class _FakeMatchValue:
    def __init__(self, value: Any) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeMatchValue) and self.value == other.value


class _FakeMatchAny:
    def __init__(self, any: list[Any]) -> None:
        if not any:
            raise ValueError("MatchAny requires non-empty list")
        self.any = any

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeMatchAny) and self.any == other.any


class _FakeRange:
    def __init__(self, gte: Any = None, gt: Any = None, lte: Any = None, lt: Any = None) -> None:
        self.gte = gte
        self.gt = gt
        self.lte = lte
        self.lt = lt

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeRange) and (self.gte, self.gt, self.lte, self.lt) == (
            other.gte,
            other.gt,
            other.lte,
            other.lt,
        )


class _FakeFieldCondition:
    def __init__(self, key: str, match: Any = None, range: Any = None) -> None:
        self.key = key
        self.match = match
        self.range = range

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeFieldCondition) and (self.key, self.match, self.range) == (
            other.key,
            other.match,
            other.range,
        )


class _FakeFilter:
    def __init__(
        self, must: list[Any] | None = None, must_not: list[Any] | None = None, should: list[Any] | None = None
    ) -> None:
        self.must = must
        self.must_not = must_not
        self.should = should

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeFilter) and (self.must, self.must_not, self.should) == (
            other.must,
            other.must_not,
            other.should,
        )


class _FakePointStruct:
    def __init__(self, id: Any, vector: list[float], payload: dict[str, Any]) -> None:
        self.id = id
        self.vector = vector
        self.payload = payload


def _make_store(client: Any = None) -> QdrantVectorStore:
    store = QdrantVectorStore.__new__(QdrantVectorStore)
    store.client = client if client is not None else MagicMock()
    store.collection_name = "test_collection"
    store.embedding_function = None
    store.models = SimpleNamespace(
        FieldCondition=_FakeFieldCondition,
        MatchValue=_FakeMatchValue,
        MatchAny=_FakeMatchAny,
        Range=_FakeRange,
        Filter=_FakeFilter,
        PointStruct=_FakePointStruct,
    )
    return store


class TestQdrantConvertFilters:
    def test_empty_filter_returns_none(self):
        store = _make_store()
        assert store._convert_filters({}) is None

    def test_dollar_prefixed_range_eq_ne_in_nin_operators(self):
        store = _make_store()
        qfilter = store._convert_filters(
            {
                "year": {"$gte": 2020, "$lt": 2025},
                "category": {"$eq": "AI"},
                "status": {"$ne": "spam"},
                "tag": {"$in": ["ml", "rag"]},
                "exclude": {"$nin": ["draft", "deleted"]},
            }
        )
        assert qfilter == _FakeFilter(
            must=[
                _FakeFieldCondition(key="year", range=_FakeRange(gte=2020, lt=2025)),
                _FakeFieldCondition(key="category", match=_FakeMatchValue("AI")),
                _FakeFieldCondition(key="tag", match=_FakeMatchAny(["ml", "rag"])),
            ],
            must_not=[
                _FakeFieldCondition(key="status", match=_FakeMatchValue("spam")),
                _FakeFieldCondition(key="exclude", match=_FakeMatchAny(["draft", "deleted"])),
            ],
        )

    def test_legacy_range_syntax_preserved(self):
        store = _make_store()
        qfilter = store._convert_filters({"year": {"gte": 2021, "lte": 2024}})
        assert qfilter == _FakeFilter(
            must=[_FakeFieldCondition(key="year", range=_FakeRange(gte=2021, lte=2024))],
        )

    def test_logical_and_or_combinators(self):
        store = _make_store()
        qfilter = store._convert_filters(
            {
                "$or": [
                    {"category": "AI", "year": {"$gte": 2024}},
                    {"category": "Systems"},
                ]
            }
        )
        assert qfilter == _FakeFilter(
            should=[
                _FakeFilter(
                    must=[
                        _FakeFieldCondition(key="category", match=_FakeMatchValue("AI")),
                        _FakeFieldCondition(key="year", range=_FakeRange(gte=2024)),
                    ]
                ),
                _FakeFilter(must=[_FakeFieldCondition(key="category", match=_FakeMatchValue("Systems"))]),
            ]
        )

    @pytest.mark.parametrize(
        "bad_filter",
        [
            {"year": {"$regex": "202.*"}},
            {"meta": {"city": "NYC"}},
            {"year": {}},
            {"tag": []},
            {"tag": {"$in": []}},
            {"tag": {"$nin": []}},
            {"tag": {"$in": "not_a_list"}},
            {"year": {"$gt": True}},
            {"year": {"$gte": float("nan")}},
            {"score": float("inf")},
            {"$or": []},
            {"$and": "not_a_list"},
            {"": "val"},
            {"obj": object()},
        ],
    )
    def test_invalid_or_unsupported_filters_raise_value_error(self, bad_filter: dict[str, Any]):
        store = _make_store()
        with pytest.raises(ValueError):
            store._convert_filters(bad_filter)

    def test_vector_search_propagates_value_error_without_calling_client(self):
        client = MagicMock()
        store = _make_store(client)

        with pytest.raises(ValueError, match="Unsupported Qdrant filter operator"):
            store.vector_search([0.1, 0.2], k=5, filters={"year": {"$unknown": 1}})

        client.query_points.assert_not_called()


class TestQdrantFormatResults:
    def test_empty_results(self):
        store = _make_store()
        assert store._format_results([]) == []
        assert store._format_results(SimpleNamespace(points=[])) == []

    def test_preserves_description_and_other_metadata_fields(self):
        store = _make_store()
        resp = SimpleNamespace(
            points=[
                SimpleNamespace(
                    id="pt_1",
                    score=0.91,
                    payload={
                        "original_id": "doc_1",
                        "content": "Main document text",
                        "description": "Concise summary",
                        "author": "Alice",
                    },
                )
            ]
        )
        docs = store._format_results(resp)
        assert docs == [
            {
                "content": "Main document text",
                "metadata": {"description": "Concise summary", "author": "Alice", "doc_id": "doc_1"},
                "score": 0.91,
            }
        ]

    def test_skips_empty_primary_content_field_and_excludes_original_id_in_fallback(self):
        store = _make_store()
        resp = SimpleNamespace(
            points=[
                SimpleNamespace(
                    id="pt_1",
                    score=0.8,
                    payload={"original_id": "doc_1", "content": "   ", "description": "Real text", "tag": "v1"},
                ),
                SimpleNamespace(
                    id="pt_2",
                    score=None,
                    payload={"original_id": "doc_2", "title": "Fallback Title", "topic": "Search"},
                ),
            ]
        )
        docs = store._format_results(resp)
        assert docs[0]["content"] == "Real text"
        assert docs[0]["metadata"] == {"content": "   ", "tag": "v1", "doc_id": "doc_1"}
        assert docs[1]["content"] == "title: Fallback Title | topic: Search"
        assert "original_id" not in docs[1]["content"]
        assert docs[1]["metadata"] == {"title": "Fallback Title", "topic": "Search", "doc_id": "doc_2"}
        assert docs[1]["score"] == 0.0

    def test_randomized_format_equivalence(self):
        store = _make_store()
        rng = random.Random(54321)
        points = []
        for i in range(200):
            score = rng.uniform(0.0, 1.0)
            payload: dict[str, Any] = {
                "original_id": f"doc_{i}",
                "content": f"body {i}" if i % 4 != 0 else "",
                "description": f"desc {i}",
                "category": f"cat_{i % 3}",
                "rank": i,
            }
            points.append(SimpleNamespace(id=f"pt_{i}", score=score, payload=payload))

        docs = store._format_results(SimpleNamespace(points=points))
        assert len(docs) == 200
        for i, (pt, doc) in enumerate(zip(points, docs, strict=True)):
            assert doc["score"] == pytest.approx(pt.score)
            assert doc["metadata"]["doc_id"] == f"doc_{i}"
            assert doc["metadata"]["rank"] == i
            assert doc["metadata"]["category"] == f"cat_{i % 3}"
            assert "original_id" not in doc["metadata"]
            if pt.payload["content"]:
                assert doc["content"] == f"body {i}"
                assert doc["metadata"]["description"] == f"desc {i}"
                assert "content" not in doc["metadata"]
            else:
                assert doc["content"] == f"desc {i}"
                assert "description" not in doc["metadata"]


class TestQdrantEmptyBatchAndDelete:
    def test_add_documents_empty_batch_short_circuits(self):
        client = MagicMock()
        store = _make_store(client)
        assert store.add_documents([], []) == []
        client.upsert.assert_not_called()

    def test_delete_documents_empty_list_short_circuits(self):
        client = MagicMock()
        store = _make_store(client)
        assert store.delete_documents([]) is True
        client.delete.assert_not_called()
