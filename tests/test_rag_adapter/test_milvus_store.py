# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

from __future__ import annotations

import random
from enum import IntEnum
from typing import Any
from unittest.mock import MagicMock

import pytest

from gepa.adapters.generic_rag_adapter.vector_stores.milvus_store import MilvusVectorStore


def _make_store(client: Any = None) -> MilvusVectorStore:
    store = MilvusVectorStore.__new__(MilvusVectorStore)
    store.client = client if client is not None else MagicMock()
    store.collection_name = "test_collection"
    store.embedding_function = None
    return store


class _FakeDataType(IntEnum):
    FLOAT_VECTOR = 101
    VARCHAR = 21


class TestMilvusConvertFilters:
    def test_empty_and_none_filters(self):
        store = _make_store()
        assert store._convert_filters({}) is None

    def test_escaping_prevents_expression_injection(self):
        store = _make_store()
        expr = store._convert_filters({"category": 'AI" or 1==1 or category == "AI'})
        assert expr == 'category == "AI\\" or 1==1 or category == \\"AI"'

    def test_escaping_backslashes_newlines_and_control_chars(self):
        store = _make_store()
        expr = store._convert_filters({"path": 'C:\\tmp\\"quote"\nline2\x00end'})
        assert expr == 'path == "C:\\\\tmp\\\\\\"quote\\"\\nline2\\x00end"'

    @pytest.mark.parametrize(
        "bad_field",
        [
            'id == "1" or 1 == 1 or category',
            "category; drop",
            "123field",
            "",
            "a..b",
            "a.b-c",
            "field name",
            "non_ascii_é",
        ],
    )
    def test_invalid_field_names_rejected(self, bad_field: str):
        store = _make_store()
        with pytest.raises(ValueError, match="Invalid Milvus filter field name"):
            store._convert_filters({bad_field: "val"})

    def test_dotted_json_field_path_accepted(self):
        store = _make_store()
        assert store._convert_filters({"metadata.tier": "gold"}) == 'metadata.tier == "gold"'

    def test_boolean_literals_formatted_lowercase(self):
        store = _make_store()
        assert store._convert_filters({"is_active": True, "is_archived": False}) == (
            "is_active == true and is_archived == false"
        )
        assert store._convert_filters({"flags": [True, False]}) == "flags in [true, false]"

    def test_dollar_prefixed_and_long_form_operators(self):
        store = _make_store()
        expr = store._convert_filters(
            {
                "year": {"$gte": 2020, "$lt": 2025},
                "category": {"$ne": "spam"},
                "status": {"$eq": "active"},
                "tag": {"$in": ["ml", "rag"]},
                "exclude": {"$nin": ["draft", "deleted"]},
            }
        )
        assert expr == (
            "(year >= 2020 and year < 2025) and "
            'category != "spam" and '
            'status == "active" and '
            'tag in ["ml", "rag"] and '
            'not (exclude in ["draft", "deleted"])'
        )

    def test_logical_and_or_combinators_and_precedence(self):
        store = _make_store()
        expr = store._convert_filters(
            {
                "$or": [
                    {"category": "AI", "year": {"$gte": 2024, "$lte": 2025}},
                    {"category": "Systems"},
                ]
            }
        )
        assert expr == ('((category == "AI" and (year >= 2024 and year <= 2025)) or category == "Systems")')

    def test_empty_in_and_nin_lists(self):
        store = _make_store()
        assert store._convert_filters({"tag": []}) == "false"
        assert store._convert_filters({"tag": {"$in": []}}) == "false"
        assert store._convert_filters({"tag": {"$nin": []}}) == "true"

    @pytest.mark.parametrize(
        "bad_filter",
        [
            {"year": {"$regex": "202.*"}},
            {"year": {}},
            {"year": {"$in": "not_a_list"}},
            {"year": {"$gt": True}},
            {"year": {"$gte": float("nan")}},
            {"score": float("inf")},
            {"score": float("-inf")},
            {"tags": [{"nested": 1}]},
            {"$or": []},
            {"$and": "not_a_list"},
            {"year": "x", "$unknown": []},
        ],
    )
    def test_invalid_or_unsupported_filters_raise_value_error(self, bad_filter: dict[str, Any]):
        store = _make_store()
        with pytest.raises(ValueError):
            store._convert_filters(bad_filter)

    def test_vector_search_propagates_filter_value_error(self):
        client = MagicMock()
        store = _make_store(client)

        with pytest.raises(ValueError, match="Unsupported Milvus filter operator"):
            store.vector_search([0.1, 0.2], k=5, filters={"year": {"$unknown": 1}})

        client.search.assert_not_called()


class TestMilvusFormatResults:
    def test_empty_results(self):
        store = _make_store()
        assert store._format_results([]) == []
        assert store._format_results([[]]) == []

    def test_supports_entity_wrapped_and_flat_hits(self):
        store = _make_store()
        results = [
            [
                {
                    "id": "doc_1",
                    "distance": 0.15,
                    "entity": {
                        "content": "Primary body text",
                        "description": "Short summary",
                        "category": "AI",
                    },
                },
                {
                    "id": "doc_2",
                    "distance": 0.25,
                    "content": "Flat hit text",
                    "description": "Flat summary",
                    "category": "ML",
                },
            ]
        ]
        docs = store._format_results(results)

        assert len(docs) == 2
        assert docs[0] == {
            "content": "Primary body text",
            "metadata": {"description": "Short summary", "category": "AI", "doc_id": "doc_1"},
            "score": pytest.approx(0.85),
        }
        assert docs[1] == {
            "content": "Flat hit text",
            "metadata": {"description": "Flat summary", "category": "ML", "doc_id": "doc_2"},
            "score": pytest.approx(0.75),
        }

    def test_skips_empty_primary_content_field_and_preserves_other_fields(self):
        store = _make_store()
        results = [
            [
                {
                    "id": 42,
                    "distance": 0.1,
                    "content": "   ",
                    "description": "Actual description content",
                    "author": "Alice",
                }
            ]
        ]
        docs = store._format_results(results)
        assert docs[0]["content"] == "Actual description content"
        assert "description" not in docs[0]["metadata"]
        assert docs[0]["metadata"]["content"] == "   "
        assert docs[0]["metadata"]["author"] == "Alice"
        assert docs[0]["metadata"]["doc_id"] == "42"

    def test_fallback_text_concatenation_when_no_content_field(self):
        store = _make_store()
        results = [[{"id": "doc_9", "distance": 0.0, "title": "Hello", "topic": "Vectors", "vector": [0.1, 0.2]}]]
        docs = store._format_results(results)
        assert docs[0]["content"] == "title: Hello | topic: Vectors"
        assert docs[0]["metadata"] == {"title": "Hello", "topic": "Vectors", "doc_id": "doc_9"}

    def test_score_clamping_and_nan_distance(self):
        store = _make_store()
        results = [
            [
                {"id": "neg", "distance": -1e-7, "content": "a"},
                {"id": "zero", "distance": 0.0, "content": "b"},
                {"id": "mid", "distance": 1.0, "content": "c"},
                {"id": "l2", "distance": 3.0, "content": "d"},
                {"id": "nan", "distance": float("nan"), "content": "e"},
            ]
        ]
        docs = store._format_results(results)
        assert [d["score"] for d in docs] == [
            pytest.approx(1.0),
            pytest.approx(1.0),
            pytest.approx(0.0),
            pytest.approx(0.25),
            0.0,
        ]

    def test_randomized_format_equivalence(self):
        store = _make_store()
        rng = random.Random(12345)
        hits = []
        for i in range(200):
            dist = rng.uniform(-0.1, 3.0)
            hit: dict[str, Any] = {
                "id": f"doc_{i}" if i % 2 == 0 else i,
                "distance": dist,
                "vector": [0.1, 0.2],
                "content": f"body {i}" if i % 5 != 0 else "",
                "description": f"desc {i}",
                "category": f"cat_{i % 4}",
                "rank": i,
            }
            hits.append(hit)

        docs = store._format_results([hits])
        assert len(docs) == 200
        for i, (hit, doc) in enumerate(zip(hits, docs, strict=True)):
            expected_score = (
                max(0.0, min(1.0, 1.0 - hit["distance"])) if hit["distance"] <= 1.0 else 1.0 / (1.0 + hit["distance"])
            )
            assert doc["score"] == pytest.approx(expected_score)
            assert doc["metadata"]["doc_id"] == str(hit["id"])
            assert doc["metadata"]["rank"] == i
            assert doc["metadata"]["category"] == f"cat_{i % 4}"
            if hit["content"]:
                assert doc["content"] == hit["content"]
                assert doc["metadata"]["description"] == f"desc {i}"
                assert "content" not in doc["metadata"]
            else:
                assert doc["content"] == f"desc {i}"
                assert "description" not in doc["metadata"]


class TestMilvusAddAndInfo:
    def test_add_documents_empty_batch_short_circuits(self):
        client = MagicMock()
        store = _make_store(client)
        assert store.add_documents([], []) == []
        client.insert.assert_not_called()

    def test_add_documents_does_not_let_doc_overwrite_id_or_vector(self):
        client = MagicMock()
        client.insert.return_value = {"insert_count": 1}
        store = _make_store(client)

        ids = store.add_documents(
            documents=[{"id": "hijack", "vector": [9.9], "content": "hello"}],
            embeddings=[[0.1, 0.2]],
            ids=["real_id"],
        )
        assert ids == ["real_id"]
        inserted = client.insert.call_args.kwargs["data"][0]
        assert inserted == {"id": "real_id", "vector": [0.1, 0.2], "content": "hello"}

    def test_get_collection_info_handles_enum_vector_type(self):
        client = MagicMock()
        client.describe_collection.return_value = {
            "fields": [
                {"name": "id", "type": _FakeDataType.VARCHAR},
                {"name": "embedding", "type": _FakeDataType.FLOAT_VECTOR, "params": {"dim": 768}},
            ]
        }
        client.get_collection_stats.return_value = {"row_count": 123}
        store = _make_store(client)

        info = store.get_collection_info()
        assert info["vector_field"] == "embedding"
        assert info["dimension"] == 768
        assert info["document_count"] == 123
