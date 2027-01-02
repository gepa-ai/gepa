# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

import math
from typing import Any

from gepa.adapters.generic_rag_adapter.vector_store_interface import VectorStoreInterface

_CONTENT_FIELDS: tuple[str, ...] = ("content", "text", "document", "body", "description")

_RANGE_OPS: dict[str, str] = {
    "$gt": "gt",
    "gt": "gt",
    "greater_than": "gt",
    "$gte": "gte",
    "gte": "gte",
    "greater_equal": "gte",
    "$lt": "lt",
    "lt": "lt",
    "less_than": "lt",
    "$lte": "lte",
    "lte": "lte",
    "less_equal": "lte",
}
_EQ_OPS: frozenset[str] = frozenset(("$eq", "eq", "equal"))
_NE_OPS: frozenset[str] = frozenset(("$ne", "ne", "not_equal"))
_IN_OPS: frozenset[str] = frozenset(("$in", "in"))
_NIN_OPS: frozenset[str] = frozenset(("$nin", "nin", "not_in"))


def _validate_qdrant_numeric(value: Any, op: str) -> int | float:
    """Validate that a Qdrant range bound is a finite int/float (excluding bool)."""
    t = type(value)
    if t is int:
        return value
    if t is float:
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float is not supported for operator {op!r}: {value!r}")
        return value
    raise ValueError(f"Operator {op!r} requires a finite numeric value, got {t.__name__}")


class QdrantVectorStore(VectorStoreInterface):
    """
    Qdrant implementation of the VectorStoreInterface.

    Qdrant is an open-source vector database with excellent filtering capabilities
    and support for both REST and gRPC APIs. It excels at handling complex metadata
    filtering alongside vector similarity search.
    """

    def __init__(self, client, collection_name: str, embedding_function=None):
        """
        Initialize QdrantVectorStore.

        Args:
            client: QdrantClient instance
            collection_name: Name of the collection to use
            embedding_function: Optional function to compute embeddings for queries
        """
        import importlib.util

        if importlib.util.find_spec("qdrant_client") is None:
            raise ImportError(
                "Qdrant client is required for QdrantVectorStore. Install with: pip install litellm qdrant-client"
            )

        from qdrant_client.http import models

        self.client = client
        self.collection_name = collection_name
        self.embedding_function = embedding_function
        self.models = models

        # Verify collection exists
        try:
            self.client.get_collection(collection_name)
        except Exception as e:
            raise ValueError(
                f"Collection '{collection_name}' not found. Please create the collection first. Error: {e!s}"
            ) from e

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Search for documents similar to the query text using embeddings."""
        if self.embedding_function is None:
            raise ValueError("No embedding function provided for similarity search")

        # Compute embeddings for the query
        try:
            query_vector = self.embedding_function(query)
            if hasattr(query_vector, "tolist"):
                query_vector = query_vector.tolist()
        except Exception as e:
            raise RuntimeError(f"Failed to compute embeddings for query: {e!s}") from e

        # Use vector search with computed embeddings
        return self.vector_search(query_vector, k, filters)

    def vector_search(
        self,
        query_vector: list[float],
        k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Search using a pre-computed query vector."""
        qdrant_filter = self._convert_filters(filters) if filters else None

        try:
            # Use modern query_points API
            results = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=qdrant_filter,
                limit=k,
                with_payload=True,
                with_vectors=False,
                score_threshold=None,
            )

            return self._format_results(results)

        except Exception as e:
            raise RuntimeError(f"Qdrant vector search failed: {e!s}") from e

    def add_documents(
        self,
        documents: list[dict[str, Any]],
        embeddings: list[list[float]],
        ids: list[str] | None = None,
    ) -> list[str]:
        """Add documents with their embeddings to the collection."""
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")

        if not documents:
            return []

        # Generate IDs if not provided - use integers for Qdrant compatibility
        if ids is None:
            ids = list(range(len(documents)))
            string_ids = [f"doc_{i}" for i in range(len(documents))]
        else:
            if len(ids) != len(documents):
                raise ValueError("Number of IDs must match number of documents")
            # Convert string IDs to integers for Qdrant, but keep original strings in payload
            string_ids = ids
            ids = list(range(len(documents)))

        # Create Qdrant points
        point_cls = self.models.PointStruct
        points = [
            point_cls(
                id=ids[i],  # Use integer ID for Qdrant
                vector=embedding,
                payload={**doc, "original_id": string_ids[i]},
            )
            for i, (doc, embedding) in enumerate(zip(documents, embeddings, strict=False))
        ]

        try:
            # Upsert points to collection
            result = self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,  # Wait for operation to complete
            )

            if result.status.name != "COMPLETED":
                raise RuntimeError(f"Upsert operation failed: {result.status}")

            return string_ids  # Return original string IDs

        except Exception as e:
            raise RuntimeError(f"Failed to add documents to Qdrant: {e!s}") from e

    def delete_documents(self, ids: list[str]) -> bool:
        """Delete documents by their IDs."""
        if not ids:
            return True

        try:
            # Create filter to match documents by original_id
            delete_filter = self.models.Filter(
                must=[self.models.FieldCondition(key="original_id", match=self.models.MatchAny(any=ids))]
            )

            result = self.client.delete(
                collection_name=self.collection_name,
                points_selector=self.models.FilterSelector(filter=delete_filter),
                wait=True,
            )

            return result.status.name == "COMPLETED"

        except Exception as e:
            raise RuntimeError(f"Failed to delete documents from Qdrant: {e!s}") from e

    def get_collection_info(self) -> dict[str, Any]:
        """Get metadata about the Qdrant collection."""
        try:
            # Get collection info
            info = self.client.get_collection(self.collection_name)

            # Get collection statistics
            points_count = info.points_count or 0
            vectors_config = info.config.params.vectors

            # Handle both named and unnamed vector configs
            if isinstance(vectors_config, dict):
                # Named vectors
                vector_info = next(iter(vectors_config.values())) if vectors_config else None
                dimension = vector_info.size if vector_info else 0
                distance = vector_info.distance.name if vector_info else "UNKNOWN"
            else:
                # Single vector config
                dimension = vectors_config.size if vectors_config else 0
                distance = vectors_config.distance.name if vectors_config else "UNKNOWN"

            return {
                "name": self.collection_name,
                "document_count": points_count,
                "dimension": dimension,
                "vector_store_type": "qdrant",
                "distance_metric": distance.lower(),
                "status": info.status.name,
            }

        except Exception as e:
            # Fallback info if detailed info fails
            return {
                "name": self.collection_name,
                "document_count": 0,
                "dimension": 0,
                "vector_store_type": "qdrant",
                "error": str(e),
            }

    def supports_hybrid_search(self) -> bool:
        """Qdrant supports hybrid search through payload filtering."""
        return True

    def hybrid_search(
        self,
        query: str,
        k: int = 5,
        alpha: float = 0.5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Hybrid search combining vector similarity and keyword matching.

        Note: Qdrant doesn't have built-in hybrid search like some other databases,
        but we can combine vector search with payload filtering for similar functionality.
        """
        # For now, implement as filtered vector search
        # In the future, this could be enhanced with text search capabilities
        return self.similarity_search(query, k, filters)

    def _format_results(self, results) -> list[dict[str, Any]]:
        """Convert Qdrant results to standardized format."""
        # Handle both direct points list and QueryResponse
        points = results.points if hasattr(results, "points") else results

        if not points:
            return []

        documents: list[dict[str, Any]] = []
        append = documents.append
        content_fields = _CONTENT_FIELDS

        for point in points:
            # Extract content from payload
            payload = point.payload or {}

            # Get content from the first non-empty content field (fast-path "content")
            content: Any = ""
            matched_field: str | None = None
            if "content" in payload:
                val = payload["content"]
                if val is not None and (type(val) is not str or val.strip()):
                    content = val if type(val) is str else str(val)
                    matched_field = "content"
            if matched_field is None:
                for field in content_fields:
                    if field in payload:
                        val = payload[field]
                        if val is not None and (type(val) is not str or val.strip()):
                            content = val if type(val) is str else str(val)
                            matched_field = field
                            break

            # Copy payload dict in C and pop original_id + the matched content field
            # so legitimate metadata fields (e.g. description) are preserved.
            metadata = payload.copy()
            orig_id = metadata.pop("original_id", None)
            if matched_field is not None:
                metadata.pop(matched_field, None)

            # If no content field found, combine non-empty text properties (excluding original_id)
            if matched_field is None:
                text_properties = [
                    f"{key}: {value}" for key, value in metadata.items() if type(value) is str and value.strip()
                ]
                content = " | ".join(text_properties)

            metadata["doc_id"] = orig_id if orig_id is not None else str(point.id)

            # Convert score (Qdrant returns similarity score, higher is better)
            raw_score = getattr(point, "score", None)
            score = float(raw_score) if raw_score is not None else 0.0

            append(
                {
                    "content": content,
                    "metadata": metadata,
                    "score": score,
                }
            )

        return documents

    def _convert_filters(self, filters: dict[str, Any]) -> Any:
        """Convert generic filters to Qdrant filter format."""
        if not filters:
            return None
        if not isinstance(filters, dict):
            raise ValueError(f"filters must be a dict, got {type(filters).__name__}")

        models = self.models
        field_condition_cls = models.FieldCondition
        match_value_cls = models.MatchValue
        match_any_cls = models.MatchAny
        range_cls = models.Range
        filter_cls = models.Filter

        must_conditions: list[Any] = []
        must_not_conditions: list[Any] = []
        should_conditions: list[Any] = []

        range_ops = _RANGE_OPS
        eq_ops = _EQ_OPS
        ne_ops = _NE_OPS
        in_ops = _IN_OPS
        nin_ops = _NIN_OPS

        for key, value in filters.items():
            if key in ("$and", "and"):
                if not isinstance(value, list) or not value:
                    raise ValueError(f"Operator {key!r} requires a non-empty list of filter dicts")
                for sub in value:
                    sub_filter = self._convert_filters(sub)
                    if sub_filter is not None:
                        must_conditions.append(sub_filter)
                continue

            if key in ("$or", "or"):
                if not isinstance(value, list) or not value:
                    raise ValueError(f"Operator {key!r} requires a non-empty list of filter dicts")
                for sub in value:
                    sub_filter = self._convert_filters(sub)
                    if sub_filter is not None:
                        should_conditions.append(sub_filter)
                continue

            if not isinstance(key, str) or not key:
                raise ValueError(f"Invalid Qdrant filter field name: {key!r}")

            t = type(value)
            if t is str or t is int or t is bool or t is float:
                if t is float and not math.isfinite(value):
                    raise ValueError(f"Non-finite float is not supported in Qdrant filters: {value!r}")
                must_conditions.append(field_condition_cls(key=key, match=match_value_cls(value=value)))
            elif t is list or t is tuple:
                if not value:
                    raise ValueError(f"Filter list for field {key!r} must not be empty")
                must_conditions.append(field_condition_cls(key=key, match=match_any_cls(any=list(value))))
            elif t is dict:
                if not value:
                    raise ValueError(f"Empty filter operator dict for field {key!r}")
                range_bounds: dict[str, int | float] = {}
                for op, op_val in value.items():
                    range_key = range_ops.get(op)
                    if range_key is not None:
                        range_bounds[range_key] = _validate_qdrant_numeric(op_val, op)
                    elif op in eq_ops:
                        if type(op_val) is float and not math.isfinite(op_val):
                            raise ValueError(f"Non-finite float is not supported in Qdrant filters: {op_val!r}")
                        must_conditions.append(field_condition_cls(key=key, match=match_value_cls(value=op_val)))
                    elif op in ne_ops:
                        if type(op_val) is float and not math.isfinite(op_val):
                            raise ValueError(f"Non-finite float is not supported in Qdrant filters: {op_val!r}")
                        must_not_conditions.append(field_condition_cls(key=key, match=match_value_cls(value=op_val)))
                    elif op in in_ops:
                        if not isinstance(op_val, list | tuple):
                            raise ValueError(f"Operator {op!r} requires a list or tuple, got {type(op_val).__name__}")
                        if not op_val:
                            raise ValueError(f"Operator {op!r} requires a non-empty list for field {key!r}")
                        must_conditions.append(field_condition_cls(key=key, match=match_any_cls(any=list(op_val))))
                    elif op in nin_ops:
                        if not isinstance(op_val, list | tuple):
                            raise ValueError(f"Operator {op!r} requires a list or tuple, got {type(op_val).__name__}")
                        if not op_val:
                            raise ValueError(f"Operator {op!r} requires a non-empty list for field {key!r}")
                        must_not_conditions.append(field_condition_cls(key=key, match=match_any_cls(any=list(op_val))))
                    else:
                        raise ValueError(f"Unsupported Qdrant filter operator: {op!r}")

                if range_bounds:
                    must_conditions.append(
                        field_condition_cls(
                            key=key,
                            range=range_cls(
                                gte=range_bounds.get("gte"),
                                gt=range_bounds.get("gt"),
                                lte=range_bounds.get("lte"),
                                lt=range_bounds.get("lt"),
                            ),
                        )
                    )
            else:
                raise ValueError(f"Unsupported filter value type for field {key!r}: {t.__name__}")

        filter_kwargs: dict[str, Any] = {}
        if must_conditions:
            filter_kwargs["must"] = must_conditions
        if must_not_conditions:
            filter_kwargs["must_not"] = must_not_conditions
        if should_conditions:
            filter_kwargs["should"] = should_conditions

        if filter_kwargs:
            return filter_cls(**filter_kwargs)

        return None

    @classmethod
    def create_local(
        cls, collection_name: str, embedding_function=None, path: str = ":memory:", vector_size: int = 384
    ):
        """Create a local Qdrant vector store (useful for testing)."""
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.http import models
        except ImportError as e:
            raise ImportError("Qdrant client is required. Install with: pip install litellm qdrant-client") from e

        client = QdrantClient(path=path)

        # Create collection if it doesn't exist
        try:
            client.get_collection(collection_name)
        except Exception:
            # Collection doesn't exist, create it
            client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
            )

        return cls(client, collection_name, embedding_function)

    @classmethod
    def create_remote(
        cls,
        collection_name: str,
        embedding_function=None,
        host: str = "localhost",
        port: int = 6333,
        api_key: str | None = None,
        vector_size: int = 384,
    ):
        """Create a remote Qdrant vector store."""
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.http import models
        except ImportError as e:
            raise ImportError("Qdrant client is required. Install with: pip install litellm qdrant-client") from e

        client = QdrantClient(host=host, port=port, api_key=api_key)

        # Create collection if it doesn't exist
        try:
            client.get_collection(collection_name)
        except Exception:
            # Collection doesn't exist, create it
            client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
            )

        return cls(client, collection_name, embedding_function)
