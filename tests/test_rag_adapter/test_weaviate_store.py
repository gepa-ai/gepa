import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from gepa.adapters.generic_rag_adapter.vector_stores.weaviate_store import WeaviateVectorStore


class _FakePropertyFilter:
    def __init__(self, prop: str, ops: list[tuple[str, object]] | None = None):
        self.prop = prop
        self.ops = ops if ops is not None else []

    def _add(self, op: str, val: object) -> "_FakePropertyFilter":
        return _FakePropertyFilter(self.prop, [*self.ops, (op, val)])

    def equal(self, val):
        return self._add("equal", val)

    def not_equal(self, val):
        return self._add("not_equal", val)

    def greater_than(self, val):
        return self._add("greater_than", val)

    def greater_or_equal(self, val):
        return self._add("greater_or_equal", val)

    def less_than(self, val):
        return self._add("less_than", val)

    def less_or_equal(self, val):
        return self._add("less_or_equal", val)

    def contains_any(self, val):
        return self._add("contains_any", val)

    def like(self, val):
        return self._add("like", val)

    def __and__(self, other: "_FakeFilter") -> "_FakeFilter":
        if isinstance(other, _FakePropertyFilter):
            return _FakeFilter([self, other])
        return _FakeFilter([self, *other.conditions])


class _FakeFilter:
    def __init__(self, conditions: list[_FakePropertyFilter]):
        self.conditions = conditions

    def __and__(self, other: "_FakeFilter | _FakePropertyFilter") -> "_FakeFilter":
        if isinstance(other, _FakePropertyFilter):
            return _FakeFilter([*self.conditions, other])
        return _FakeFilter([*self.conditions, *other.conditions])


class _FakeMetadataQuery:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _StrictWeaviateV4HybridQuery:
    """Mimics Weaviate v4 _HybridQuery.hybrid signature: accepts `filters`, rejects `where`."""

    def __init__(self, objects=None):
        self.calls: list[dict] = []
        self._objects = objects if objects is not None else []

    def hybrid(
        self,
        *,
        query: str,
        alpha: float = 0.5,
        limit: int = 5,
        filters=None,
        return_metadata=None,
        return_properties=None,
    ):
        self.calls.append(
            {
                "query": query,
                "alpha": alpha,
                "limit": limit,
                "filters": filters,
                "return_metadata": return_metadata,
                "return_properties": return_properties,
            }
        )
        return SimpleNamespace(objects=self._objects)


class _StrictWeaviateV4NearVectorQuery:
    """Mimics Weaviate v4 _NearVectorQuery: returns QueryReturn with NO `.where()` method."""

    def __init__(self, objects=None):
        self.calls: list[dict] = []
        self._objects = objects if objects is not None else []

    def near_vector(self, *, near_vector, limit=5, filters=None, return_metadata=None):
        self.calls.append(
            {
                "near_vector": near_vector,
                "limit": limit,
                "filters": filters,
                "return_metadata": return_metadata,
            }
        )
        # Return plain QueryReturn-like object without `.where`
        return SimpleNamespace(objects=self._objects)


def _make_fake_weaviate_module():
    fake_weaviate = types.ModuleType("weaviate")
    fake_classes = types.ModuleType("weaviate.classes")
    fake_query = types.ModuleType("weaviate.classes.query")
    fake_query.Filter = SimpleNamespace(by_property=lambda prop: _FakePropertyFilter(prop))  # type: ignore[attr-defined]
    fake_query.MetadataQuery = _FakeMetadataQuery  # type: ignore[attr-defined]
    fake_classes.query = fake_query  # type: ignore[attr-defined]
    fake_weaviate.classes = fake_classes  # type: ignore[attr-defined]
    return {
        "weaviate": fake_weaviate,
        "weaviate.classes": fake_classes,
        "weaviate.classes.query": fake_query,
    }


def _make_store(objects=None):
    fake_mods = _make_fake_weaviate_module()
    with (
        patch.dict(sys.modules, fake_mods),
        patch("importlib.util.find_spec", return_value=MagicMock()),
    ):
        nv_query = _StrictWeaviateV4NearVectorQuery(objects=objects)
        hyb_query = _StrictWeaviateV4HybridQuery(objects=objects)
        fetch_mock = MagicMock(side_effect=AssertionError("fetch_objects RPC should not be called"))
        config_obj = SimpleNamespace(
            vectorizer_config={"text2vec": "enabled"},
            properties=[SimpleNamespace(name="content"), SimpleNamespace(name="category")],
            dimension=384,
        )
        collection = SimpleNamespace(
            query=SimpleNamespace(
                near_vector=nv_query.near_vector,
                hybrid=hyb_query.hybrid,
                fetch_objects=fetch_mock,
            ),
            config=SimpleNamespace(get=MagicMock(return_value=config_obj)),
            aggregate=SimpleNamespace(over_all=MagicMock(return_value=SimpleNamespace(total_count=42))),
        )
        # Track calls explicitly via wrapper functions on SimpleNamespace
        nv_calls: list[dict] = []
        hyb_calls: list[dict] = []

        def _nv(**kwargs):
            nv_calls.append(kwargs)
            return nv_query.near_vector(**kwargs)

        def _hyb(**kwargs):
            hyb_calls.append(kwargs)
            return hyb_query.hybrid(**kwargs)

        collection.query = SimpleNamespace(near_vector=_nv, hybrid=_hyb, fetch_objects=fetch_mock)
        client = SimpleNamespace(collections=SimpleNamespace(get=MagicMock(return_value=collection)))
        store = WeaviateVectorStore(client=client, collection_name="TestDocs")
        return store, collection, nv_calls, hyb_calls, fetch_mock


def test_vector_search_uses_v4_filters_kwarg_and_requests_metadata():
    obj = SimpleNamespace(
        properties={"content": "Weaviate v4 guide", "category": "db"},
        uuid="u-1",
        metadata=SimpleNamespace(distance=0.4, score=None),
    )
    store, _, nv_calls, _, _ = _make_store(objects=[obj])

    docs = store.vector_search([0.1, 0.2, 0.3], k=3, filters={"category": "db", "year": {"gte": 2024}})

    assert len(nv_calls) == 1
    call = nv_calls[0]
    assert call["near_vector"] == [0.1, 0.2, 0.3]
    assert call["limit"] == 3
    assert isinstance(call["filters"], _FakeFilter)
    assert len(call["filters"].conditions) == 2
    assert call["return_metadata"].kwargs == {"score": True, "distance": True}
    assert len(docs) == 1
    assert docs[0]["content"] == "Weaviate v4 guide"
    assert docs[0]["score"] == pytest.approx(0.8)
    assert docs[0]["metadata"] == {"category": "db", "doc_id": "u-1"}


def test_hybrid_search_uses_v4_filters_kwarg_not_where():
    obj = SimpleNamespace(
        properties={"content": "Hybrid retrieval", "source": "docs"},
        uuid="u-2",
        metadata=SimpleNamespace(score=0.91, explain_score="ok"),
    )
    store, _, _, hyb_calls, _ = _make_store(objects=[obj])

    docs = store.hybrid_search("retrieval", k=4, alpha=0.7, filters={"source": "docs"})

    assert len(hyb_calls) == 1
    call = hyb_calls[0]
    assert call["query"] == "retrieval"
    assert call["alpha"] == 0.7
    assert call["limit"] == 4
    assert isinstance(call["filters"], _FakePropertyFilter)
    assert call["filters"].ops == [("equal", "docs")]
    assert docs[0]["score"] == pytest.approx(0.91)


def test_convert_filters_supports_short_and_dollar_operators_and_rejects_unknown():
    store, _, _, _, _ = _make_store()

    f_single = store._convert_filters({"score": {"$gte": 0.5}})
    assert isinstance(f_single, _FakePropertyFilter)
    assert f_single.ops == [("greater_or_equal", 0.5)]

    f_all = store._convert_filters(
        {
            "a": {"eq": 1},
            "b": {"ne": 2},
            "c": {"gt": 3, "lte": 4},
            "d": {"lt": 5, "gte": 0},
            "e": {"in": ["x", "y"]},
            "f": ["p", "q"],
            "g": {"$like": "foo*"},
        }
    )
    assert isinstance(f_all, _FakeFilter)
    assert [(c.prop, c.ops) for c in f_all.conditions] == [
        ("a", [("equal", 1)]),
        ("b", [("not_equal", 2)]),
        ("c", [("greater_than", 3)]),
        ("c", [("less_or_equal", 4)]),
        ("d", [("less_than", 5)]),
        ("d", [("greater_or_equal", 0)]),
        ("e", [("contains_any", ["x", "y"])]),
        ("f", [("contains_any", ["p", "q"])]),
        ("g", [("like", "foo*")]),
    ]

    with pytest.raises(ValueError, match="Unsupported Weaviate filter operator"):
        store._convert_filters({"a": {"$regex": ".*"}})

    with pytest.raises(ValueError, match="requires a sequence"):
        store._convert_filters({"a": {"$in": "not-a-list"}})


def test_format_results_excludes_matched_description_and_handles_missing_metadata():
    obj_desc = SimpleNamespace(
        properties={"title": "Doc", "description": "Body text", "tag": "rag"},
        uuid="u-desc",
        metadata=None,
    )
    store, _, _, _, _ = _make_store()

    docs = store._format_results([obj_desc])
    assert len(docs) == 1
    assert docs[0]["content"] == "Body text"
    assert "description" not in docs[0]["metadata"]
    assert docs[0]["metadata"] == {"title": "Doc", "tag": "rag", "doc_id": "u-desc"}
    assert docs[0]["score"] == 0.0


def test_get_collection_info_and_supports_hybrid_search_issue_no_search_or_vector_fetch_rpcs():
    store, collection, nv_calls, hyb_calls, fetch_mock = _make_store()

    info = store.get_collection_info()
    assert info["name"] == "TestDocs"
    assert info["document_count"] == 42
    assert info["dimension"] == 384
    assert info["supports_hybrid_search"] is True
    assert info["properties"] == ["content", "category"]

    # Repeated capability checks must execute zero live search or vector-fetch RPCs
    for _ in range(1000):
        assert store.supports_hybrid_search() is True

    assert len(nv_calls) == 0
    assert len(hyb_calls) == 0
    assert fetch_mock.call_count == 0
    assert collection.config.get.call_count == 1
    assert collection.aggregate.over_all.call_count == 1


def test_similarity_search_delegates_filters_and_handles_v4_vector_config_dict():
    obj = SimpleNamespace(
        properties={"text": "Semantic doc", "topic": "ml"},
        uuid="u-sim",
        metadata=SimpleNamespace(score=0.77, distance=None),
    )
    store, collection, nv_calls, hyb_calls, fetch_mock = _make_store(objects=[obj])
    # Mimic Weaviate v4 named-vector config where vector_config is a dict (no vector_index_config attr)
    collection.config.get.return_value = SimpleNamespace(
        vector_config={"default": SimpleNamespace()},
        vectorizer_config={"text2vec": "enabled"},
        properties=[SimpleNamespace(name="text"), SimpleNamespace(name="topic")],
    )
    store.embedding_function = lambda q: [0.5, 0.5]

    docs = store.similarity_search("semantic", k=2, filters={"topic": "ml"})
    assert len(nv_calls) == 1
    assert nv_calls[0]["near_vector"] == [0.5, 0.5]
    assert nv_calls[0]["limit"] == 2
    assert isinstance(nv_calls[0]["filters"], _FakePropertyFilter)
    assert docs[0]["content"] == "Semantic doc"
    assert docs[0]["score"] == pytest.approx(0.77)

    info = store.get_collection_info()
    assert "error" not in info
    assert info["document_count"] == 42
    assert info["supports_hybrid_search"] is True
    assert len(hyb_calls) == 0
    assert fetch_mock.call_count == 0
