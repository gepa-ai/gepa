# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

import math
from typing import Any

from gepa.adapters.generic_rag_adapter.vector_store_interface import VectorStoreInterface

_CONTENT_FIELDS: tuple[str, ...] = ("content", "text", "document", "body", "description")

_RANGE_OPS: dict[str, str] = {
    "$gt": ">",
    "gt": ">",
    "greater_than": ">",
    "$gte": ">=",
    "gte": ">=",
    "greater_equal": ">=",
    "$lt": "<",
    "lt": "<",
    "less_than": "<",
    "$lte": "<=",
    "lte": "<=",
    "less_equal": "<=",
}
_EQ_OPS: frozenset[str] = frozenset(("$eq", "eq", "equal"))
_NE_OPS: frozenset[str] = frozenset(("$ne", "ne", "not_equal"))
_IN_OPS: frozenset[str] = frozenset(("$in", "in"))
_NIN_OPS: frozenset[str] = frozenset(("$nin", "nin", "not_in"))

_CONTROL_ESCAPE_TABLE: dict[int, str] = {
    ord("\n"): "\\n",
    ord("\r"): "\\r",
    ord("\t"): "\\t",
    ord("\b"): "\\b",
    ord("\f"): "\\f",
    **{i: f"\\x{i:02x}" for i in range(0x20) if i not in (8, 9, 10, 12, 13)},
    0x7F: "\\x7f",
}


def _escape_milvus_string(value: str) -> str:
    """Escape a Python string for a Milvus double-quoted expression literal."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    if not escaped.isprintable():
        escaped = escaped.translate(_CONTROL_ESCAPE_TABLE)
    return escaped


def _is_valid_milvus_field(key: Any) -> bool:
    """Return True if *key* is a safe ASCII Milvus field identifier or dotted JSON path."""
    if type(key) is not str or not key:
        return False
    if key.isascii() and key.isidentifier():
        return True
    if "." in key:
        return all(part and part.isascii() and part.isidentifier() for part in key.split("."))
    return False


def _format_milvus_list(values: list[Any] | tuple[Any, ...]) -> str:
    """Format a sequence of scalar values for a Milvus IN list."""
    isfinite = math.isfinite
    parts: list[str] = []
    append = parts.append
    for v in values:
        t = type(v)
        if t is str:
            append(f'"{_escape_milvus_string(v)}"')
        elif t is bool:
            append("true" if v else "false")
        elif t is int:
            append(str(v))
        elif t is float:
            if not isfinite(v):
                raise ValueError(f"Non-finite float is not supported in Milvus filters: {v!r}")
            append(str(v))
        else:
            raise ValueError(f"Unsupported Milvus filter value type: {t.__name__}")
    return ", ".join(parts)


class MilvusVectorStore(VectorStoreInterface):
    """
    Milvus implementation of the VectorStoreInterface.

    Milvus is a cloud-native vector database built for scalable similarity search
    and AI applications. It provides excellent performance for large-scale deployments
    and supports various index types and distance metrics.
    """

    def __init__(self, client, collection_name: str, embedding_function=None):
        """
        Initialize MilvusVectorStore.

        Args:
            client: MilvusClient instance
            collection_name: Name of the collection to use
            embedding_function: Optional function to compute embeddings for queries
        """
        import importlib.util

        if importlib.util.find_spec("pymilvus") is None:
            raise ImportError(
                "Milvus client is required for MilvusVectorStore. Install with: pip install litellm pymilvus"
            )

        self.client = client
        self.collection_name = collection_name
        self.embedding_function = embedding_function

        # Verify collection exists
        if not self.client.has_collection(collection_name):
            raise ValueError(f"Collection '{collection_name}' not found. Please create the collection first.")

        # Load collection into memory for search operations
        try:
            self.client.load_collection(collection_name)
        except Exception:
            # Collection might already be loaded, which is fine
            pass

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
        # Convert and validate filters before invoking the backend so invalid
        # filter arguments raise ValueError directly.
        filter_expr = self._convert_filters(filters) if filters else None

        try:
            # Perform vector search
            results = self.client.search(
                collection_name=self.collection_name,
                data=[query_vector],  # Milvus expects list of vectors
                limit=k,
                filter=filter_expr,
                output_fields=["*"],  # Return all fields
            )

            return self._format_results(results)

        except Exception as e:
            raise RuntimeError(f"Milvus vector search failed: {e!s}") from e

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

        # Generate IDs if not provided
        if ids is None:
            ids = [f"doc_{i}" for i in range(len(documents))]
        elif len(ids) != len(documents):
            raise ValueError("Number of IDs must match number of documents")

        # Prepare data for insertion without letting doc keys overwrite id/vector
        data_to_insert = [
            {
                **doc,
                "id": doc_id,
                "vector": embedding,
            }
            for doc_id, doc, embedding in zip(ids, documents, embeddings, strict=False)
        ]

        try:
            # Insert data into collection
            result = self.client.insert(collection_name=self.collection_name, data=data_to_insert)

            # Check if insertion was successful
            if "insert_count" in result and result["insert_count"] == len(data_to_insert):
                return ids
            else:
                raise RuntimeError(
                    f"Insertion failed. Expected {len(data_to_insert)}, got {result.get('insert_count', 0)}"
                )

        except Exception as e:
            raise RuntimeError(f"Failed to add documents to Milvus: {e!s}") from e

    def delete_documents(self, ids: list[str]) -> bool:
        """Delete documents by their IDs."""
        try:
            # Use parameterized ID-based deletion to avoid injection
            result = self.client.delete(collection_name=self.collection_name, ids=ids)

            return "delete_count" in result and result["delete_count"] > 0

        except Exception as e:
            raise RuntimeError(f"Failed to delete documents from Milvus: {e!s}") from e

    def get_collection_info(self) -> dict[str, Any]:
        """Get metadata about the Milvus collection."""
        try:
            # Get collection description
            description = self.client.describe_collection(self.collection_name)

            # Get collection statistics
            stats = self.client.get_collection_stats(self.collection_name)

            # Extract vector field information (supports both string type names and pymilvus DataType enums)
            vector_field = None
            dimension = 0
            for field in description.get("fields", []):
                field_type = field.get("type")
                if field_type == "FloatVector" or getattr(field_type, "name", None) == "FLOAT_VECTOR":
                    vector_field = field.get("name", "vector")
                    dimension = field.get("params", {}).get("dim", 0) or field.get("dim", 0)
                    break

            return {
                "name": self.collection_name,
                "document_count": stats.get("row_count", 0),
                "dimension": dimension,
                "vector_store_type": "milvus",
                "vector_field": vector_field,
                "schema": description,
            }

        except Exception as e:
            # Fallback info if detailed info fails
            return {
                "name": self.collection_name,
                "document_count": 0,
                "dimension": 0,
                "vector_store_type": "milvus",
                "error": str(e),
            }

    def supports_hybrid_search(self) -> bool:
        """Milvus supports hybrid search through dense + sparse vectors."""
        return True

    def hybrid_search(
        self,
        query: str,
        k: int = 5,
        alpha: float = 0.5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Hybrid search combining vector similarity and other search methods.

        Note: This implementation focuses on vector search with filtering.
        Full hybrid search with sparse vectors would require additional setup.
        """
        # For now, implement as filtered vector search
        # Future enhancement could include sparse vector search for text matching
        return self.similarity_search(query, k, filters)

    def _format_results(self, results) -> list[dict[str, Any]]:
        """Convert Milvus results to standardized format."""
        # Milvus returns nested list: results[0] contains hits for first query vector
        if not results or not results[0]:
            return []

        hits = results[0]  # Get hits for our single query vector
        documents: list[dict[str, Any]] = []
        append = documents.append
        content_fields = _CONTENT_FIELDS

        for hit in hits:
            # MilvusClient.search() nests output fields under hit["entity"]; also
            # support flat hit dicts for backward compatibility with custom mocks.
            raw_entity = hit.get("entity")
            if type(raw_entity) is dict:
                fields = raw_entity
                hit_id = hit.get("id")
                if hit_id is None:
                    hit_id = raw_entity.get("id", "")
                distance = hit.get("distance")
                if distance is None:
                    distance = raw_entity.get("distance", 0.0)
            else:
                fields = hit
                hit_id = hit.get("id", "")
                distance = hit.get("distance", 0.0)

            # Extract content from the first non-empty content field (fast-path "content")
            content: Any = ""
            matched_field: str | None = None
            if "content" in fields:
                val = fields["content"]
                if val is not None and (type(val) is not str or val.strip()):
                    content = val if type(val) is str else str(val)
                    matched_field = "content"
            if matched_field is None:
                for field in content_fields:
                    if field in fields:
                        val = fields[field]
                        if val is not None and (type(val) is not str or val.strip()):
                            content = val if type(val) is str else str(val)
                            matched_field = field
                            break

            # If no content field found, combine non-empty text fields
            if matched_field is None:
                text_properties = [
                    f"{key}: {value}"
                    for key, value in fields.items()
                    if type(value) is str and value.strip() and key not in ("id", "distance", "vector")
                ]
                content = " | ".join(text_properties)

            # Copy fields dict in C and pop only system keys + the matched content
            # field so legitimate metadata fields (e.g. description) are preserved.
            metadata = fields.copy()
            pop = metadata.pop
            pop("id", None)
            pop("distance", None)
            pop("vector", None)
            if fields is not hit:
                pop("entity", None)
            if matched_field is not None:
                pop(matched_field, None)
            metadata["doc_id"] = hit_id if type(hit_id) is str else str(hit_id)

            # Convert distance to similarity score (Milvus returns distance, lower is better)
            # For cosine distance: similarity = 1 - distance
            # For L2 distance: similarity = 1 / (1 + distance)
            if distance == distance:  # fast NaN guard
                if distance <= 1.0:
                    score = 1.0 - distance
                    if score < 0.0:
                        score = 0.0
                    elif score > 1.0:
                        score = 1.0
                else:
                    score = 1.0 / (1.0 + distance)
            else:
                score = 0.0

            append(
                {
                    "content": content,
                    "metadata": metadata,
                    "score": score,
                }
            )

        return documents

    def _convert_filters(self, filters: dict[str, Any]) -> str | None:
        """Convert generic filters to a safe Milvus boolean expression."""
        return self._convert_filters_impl(filters, wrap_multi=False)

    def _convert_filters_impl(self, filters: dict[str, Any], *, wrap_multi: bool) -> str | None:
        if not filters:
            return None
        if not isinstance(filters, dict):
            raise ValueError(f"filters must be a dict, got {type(filters).__name__}")

        expressions: list[str] = []
        append = expressions.append
        escape_str = _escape_milvus_string
        isfinite = math.isfinite
        range_ops = _RANGE_OPS
        eq_ops = _EQ_OPS
        ne_ops = _NE_OPS
        in_ops = _IN_OPS
        nin_ops = _NIN_OPS

        for key, value in filters.items():
            if key in ("$and", "and"):
                if not isinstance(value, list) or not value:
                    raise ValueError(f"Operator {key!r} requires a non-empty list of filter dicts")
                sub_exprs = [
                    expr for sub in value if (expr := self._convert_filters_impl(sub, wrap_multi=False)) is not None
                ]
                if sub_exprs:
                    clause = " and ".join(sub_exprs)
                    append(f"({clause})" if len(sub_exprs) > 1 else clause)
                continue

            if key in ("$or", "or"):
                if not isinstance(value, list) or not value:
                    raise ValueError(f"Operator {key!r} requires a non-empty list of filter dicts")
                sub_exprs = [
                    expr for sub in value if (expr := self._convert_filters_impl(sub, wrap_multi=True)) is not None
                ]
                if sub_exprs:
                    clause = " or ".join(sub_exprs)
                    append(f"({clause})" if len(sub_exprs) > 1 or wrap_multi else clause)
                continue

            if not _is_valid_milvus_field(key):
                raise ValueError(f"Invalid Milvus filter field name: {key!r}")

            t = type(value)
            if t is str:
                append(f'{key} == "{escape_str(value)}"')
            elif t is int:
                append(f"{key} == {value}")
            elif t is bool:
                append(f"{key} == {'true' if value else 'false'}")
            elif t is float:
                if not isfinite(value):
                    raise ValueError(f"Non-finite float is not supported in Milvus filters: {value!r}")
                append(f"{key} == {value}")
            elif t is list or t is tuple:
                if not value:
                    append("false")
                else:
                    append(f"{key} in [{_format_milvus_list(value)}]")
            elif t is dict:
                if not value:
                    raise ValueError(f"Empty filter operator dict for field {key!r}")
                op_conditions: list[str] = []
                op_append = op_conditions.append
                for op, op_val in value.items():
                    sym = range_ops.get(op)
                    if sym is not None:
                        vt = type(op_val)
                        if vt is int:
                            op_append(f"{key} {sym} {op_val}")
                        elif vt is float:
                            if not isfinite(op_val):
                                raise ValueError(f"Non-finite float is not supported for operator {op!r}: {op_val!r}")
                            op_append(f"{key} {sym} {op_val}")
                        else:
                            raise ValueError(f"Operator {op!r} requires a finite numeric value, got {vt.__name__}")
                    elif op in eq_ops:
                        vt = type(op_val)
                        if vt is str:
                            op_append(f'{key} == "{escape_str(op_val)}"')
                        elif vt is bool:
                            op_append(f"{key} == {'true' if op_val else 'false'}")
                        elif vt is int:
                            op_append(f"{key} == {op_val}")
                        elif vt is float:
                            if not isfinite(op_val):
                                raise ValueError(f"Non-finite float is not supported in Milvus filters: {op_val!r}")
                            op_append(f"{key} == {op_val}")
                        else:
                            raise ValueError(f"Unsupported Milvus filter value type: {vt.__name__}")
                    elif op in ne_ops:
                        vt = type(op_val)
                        if vt is str:
                            op_append(f'{key} != "{escape_str(op_val)}"')
                        elif vt is bool:
                            op_append(f"{key} != {'true' if op_val else 'false'}")
                        elif vt is int:
                            op_append(f"{key} != {op_val}")
                        elif vt is float:
                            if not isfinite(op_val):
                                raise ValueError(f"Non-finite float is not supported in Milvus filters: {op_val!r}")
                            op_append(f"{key} != {op_val}")
                        else:
                            raise ValueError(f"Unsupported Milvus filter value type: {vt.__name__}")
                    elif op in in_ops:
                        if not isinstance(op_val, list | tuple):
                            raise ValueError(f"Operator {op!r} requires a list or tuple, got {type(op_val).__name__}")
                        if not op_val:
                            op_append("false")
                        else:
                            op_append(f"{key} in [{_format_milvus_list(op_val)}]")
                    elif op in nin_ops:
                        if not isinstance(op_val, list | tuple):
                            raise ValueError(f"Operator {op!r} requires a list or tuple, got {type(op_val).__name__}")
                        if not op_val:
                            op_append("true")
                        else:
                            op_append(f"not ({key} in [{_format_milvus_list(op_val)}])")
                    else:
                        raise ValueError(f"Unsupported Milvus filter operator: {op!r}")
                clause = " and ".join(op_conditions)
                append(f"({clause})" if len(op_conditions) > 1 else clause)
            else:
                raise ValueError(f"Unsupported filter value type for field {key!r}: {t.__name__}")

        if expressions:
            clause = " and ".join(expressions)
            return f"({clause})" if wrap_multi and len(expressions) > 1 else clause

        return None

    @classmethod
    def create_local(
        cls, collection_name: str, embedding_function=None, vector_size: int = 384, uri: str = "./milvus_demo.db"
    ):
        """Create a local Milvus vector store (Milvus Lite)."""
        try:
            from pymilvus import DataType, MilvusClient
        except ImportError as e:
            raise ImportError("Milvus client is required. Install with: pip install litellm pymilvus") from e

        client = MilvusClient(uri=uri)

        # Create collection if it doesn't exist
        if not client.has_collection(collection_name):
            # Create collection with explicit schema to avoid max_length issues
            schema = client.create_schema(auto_id=False, enable_dynamic_field=True)

            # Add ID field (string)
            schema.add_field(
                field_name="id",
                datatype=DataType.VARCHAR,
                is_primary=True,
                max_length=512,  # Maximum length for ID strings
            )

            # Add vector field
            schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=vector_size)

            # Add content field
            schema.add_field(
                field_name="content",
                datatype=DataType.VARCHAR,
                max_length=65535,  # Large max length for content
            )

            # Create collection with schema
            client.create_collection(
                collection_name=collection_name,
                schema=schema,
            )

            # Create index for vector field
            index_params = client.prepare_index_params()
            index_params.add_index(field_name="vector", metric_type="COSINE")
            client.create_index(collection_name=collection_name, index_params=index_params)

        return cls(client, collection_name, embedding_function)

    @classmethod
    def create_remote(
        cls,
        collection_name: str,
        embedding_function=None,
        uri: str = "http://localhost:19530",
        user: str = "",
        password: str = "",
        token: str = "",
        vector_size: int = 384,
    ):
        """Create a remote Milvus vector store."""
        try:
            from pymilvus import DataType, MilvusClient
        except ImportError as e:
            raise ImportError("Milvus client is required. Install with: pip install litellm pymilvus") from e

        # Connect to remote Milvus
        client = MilvusClient(
            uri=uri,
            user=user if user else None,
            password=password if password else None,
            token=token if token else None,
        )

        # Create collection if it doesn't exist
        if not client.has_collection(collection_name):
            # Create collection with explicit schema to avoid max_length issues
            schema = client.create_schema(auto_id=False, enable_dynamic_field=True)

            # Add ID field (string)
            schema.add_field(
                field_name="id",
                datatype=DataType.VARCHAR,
                is_primary=True,
                max_length=512,  # Maximum length for ID strings
            )

            # Add vector field
            schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=vector_size)

            # Add content field
            schema.add_field(
                field_name="content",
                datatype=DataType.VARCHAR,
                max_length=65535,  # Large max length for content
            )

            # Create collection with schema
            client.create_collection(
                collection_name=collection_name,
                schema=schema,
            )

            # Create index for vector field
            index_params = client.prepare_index_params()
            index_params.add_index(field_name="vector", metric_type="COSINE")
            client.create_index(collection_name=collection_name, index_params=index_params)

        return cls(client, collection_name, embedding_function)
