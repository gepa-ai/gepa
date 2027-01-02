# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

from typing import Any

from gepa.adapters.generic_rag_adapter.vector_store_interface import VectorStoreInterface


class WeaviateVectorStore(VectorStoreInterface):
    """
    Weaviate implementation of the VectorStoreInterface.

    Weaviate is a cloud-native, modular, real-time vector database
    with powerful search capabilities including hybrid search.
    Supports both Weaviate Cloud Services and self-hosted deployments.
    """

    def __init__(self, client, collection_name: str, embedding_function=None):
        """
        Initialize WeaviateVectorStore.

        Args:
            client: Weaviate client instance (WeaviateClient from weaviate-client)
            collection_name: Name of the collection/class to use
            embedding_function: Optional function to compute embeddings for queries
        """
        import importlib.util

        if importlib.util.find_spec("weaviate") is None:
            raise ImportError(
                "Weaviate client is required for WeaviateVectorStore. Install with: pip install litellm weaviate-client"
            )

        import weaviate.classes as wvc

        self.client = client
        self.collection_name = collection_name
        self.wvc = wvc
        self.embedding_function = embedding_function

        # Get the collection
        try:
            self.collection = self.client.collections.get(collection_name)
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
        weaviate_filters = self._convert_filters(filters) if filters else None

        try:
            query_kwargs: dict[str, Any] = {
                "near_vector": query_vector,
                "limit": k,
            }
            if weaviate_filters is not None:
                query_kwargs["filters"] = weaviate_filters
            metadata_query_cls = getattr(getattr(self.wvc, "query", None), "MetadataQuery", None)
            if metadata_query_cls is not None:
                query_kwargs["return_metadata"] = metadata_query_cls(score=True, distance=True)

            response = self.collection.query.near_vector(**query_kwargs)

            # Handle GenerativeReturn object - access .objects attribute
            if hasattr(response, "objects"):
                results = response.objects
            else:
                results = response

            return self._format_results(results)

        except Exception as e:
            raise RuntimeError(f"Weaviate vector search failed: {e!s}") from e

    def hybrid_search(
        self,
        query: str,
        k: int = 5,
        alpha: float = 0.5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Hybrid semantic + keyword search using Weaviate's native hybrid search.

        Args:
            query: Text query to search for
            k: Number of documents to return
            alpha: Weight for semantic vs keyword search (0.0 = pure keyword, 1.0 = pure semantic)
            filters: Optional metadata filters
        """
        weaviate_filters = self._convert_filters(filters) if filters else None

        try:
            query_kwargs: dict[str, Any] = {
                "query": query,
                "alpha": alpha,
                "limit": k,
                "return_metadata": self.wvc.query.MetadataQuery(score=True, explain_score=True),
                "return_properties": ["content", "*"],
            }
            if weaviate_filters is not None:
                query_kwargs["filters"] = weaviate_filters

            results = self.collection.query.hybrid(**query_kwargs)

            return self._format_results(results)

        except Exception as e:
            raise RuntimeError(f"Weaviate hybrid search failed: {e!s}") from e

    def get_collection_info(self) -> dict[str, Any]:
        """Get metadata about the Weaviate collection without issuing search or vector-fetch RPCs."""
        try:
            # Get collection configuration
            config = self.collection.config.get()

            # Count objects in collection
            count_result = self.collection.aggregate.over_all(total_count=True)
            total_count = count_result.total_count

            # Check hybrid search capability locally without triggering a live query/vectorizer RPC
            supports_hybrid = self.supports_hybrid_search()

            return {
                "name": self.collection_name,
                "document_count": total_count,
                "dimension": getattr(config, "dimension", 0) or 0,
                "vector_store_type": "weaviate",
                "supports_hybrid_search": supports_hybrid,
                "vectorizer": getattr(config, "vectorizer_config", None),
                "properties": [prop.name for prop in getattr(config, "properties", [])],
            }

        except Exception as e:
            # Fallback info if detailed info fails
            return {
                "name": self.collection_name,
                "document_count": 0,
                "dimension": 0,
                "vector_store_type": "weaviate",
                "error": str(e),
            }

    def supports_hybrid_search(self) -> bool:
        """Weaviate natively supports hybrid search; check query interface without live RPCs."""
        query_ns = getattr(self.collection, "query", None)
        return callable(getattr(query_ns, "hybrid", None))

    def supports_metadata_filtering(self) -> bool:
        """Weaviate supports metadata filtering with v4 Filter objects."""
        return True

    def _resolve_filter_class(self) -> Any:
        """Resolve Weaviate v4 public Filter class."""
        query_ns = getattr(self.wvc, "query", None)
        filter_cls = getattr(query_ns, "Filter", None)
        if filter_cls is not None:
            return filter_cls
        from weaviate.classes.query import Filter

        return Filter

    def _convert_filters(self, filters: dict[str, Any]) -> Any:
        """
        Convert generic filters to Weaviate v4 Filter objects.

        Generic format: {"key": "value", "key2": {"$gt": 5}} or {"key2": {"gt": 5}}
        """
        if not filters:
            return None

        filter_cls = self._resolve_filter_class()
        filter_conditions = []

        for key, value in filters.items():
            if isinstance(value, dict):
                # Handle operator-based filters (both $-prefixed and bare forms)
                for op, op_value in value.items():
                    if op in ("$eq", "eq", "equal"):
                        filter_conditions.append(filter_cls.by_property(key).equal(op_value))
                    elif op in ("$ne", "ne", "not_equal"):
                        filter_conditions.append(filter_cls.by_property(key).not_equal(op_value))
                    elif op in ("$gt", "gt", "greater_than"):
                        filter_conditions.append(filter_cls.by_property(key).greater_than(op_value))
                    elif op in ("$gte", "gte", "greater_equal"):
                        filter_conditions.append(filter_cls.by_property(key).greater_or_equal(op_value))
                    elif op in ("$lt", "lt", "less_than"):
                        filter_conditions.append(filter_cls.by_property(key).less_than(op_value))
                    elif op in ("$lte", "lte", "less_equal"):
                        filter_conditions.append(filter_cls.by_property(key).less_or_equal(op_value))
                    elif op in ("$in", "in", "contains_any"):
                        if isinstance(op_value, list | tuple | set):
                            filter_conditions.append(filter_cls.by_property(key).contains_any(list(op_value)))
                        else:
                            raise ValueError(
                                f"Operator '{op}' requires a sequence of values, got {type(op_value).__name__}"
                            )
                    elif op in ("$like", "like"):
                        filter_conditions.append(filter_cls.by_property(key).like(op_value))
                    else:
                        raise ValueError(f"Unsupported Weaviate filter operator: {op!r}")
            elif isinstance(value, list | tuple | set):
                filter_conditions.append(filter_cls.by_property(key).contains_any(list(value)))
            else:
                # Simple equality filter
                filter_conditions.append(filter_cls.by_property(key).equal(value))

        # Combine all conditions with AND
        if len(filter_conditions) == 1:
            return filter_conditions[0]
        if len(filter_conditions) > 1:
            combined_filter = filter_conditions[0]
            for condition in filter_conditions[1:]:
                combined_filter = combined_filter & condition
            return combined_filter

        return None

    def _format_results(self, results) -> list[dict[str, Any]]:
        """Convert Weaviate results to standardized format."""
        documents = []

        # Handle both GenerativeReturn objects and direct lists
        if hasattr(results, "objects"):
            objects_list = results.objects
        else:
            objects_list = results

        if not objects_list:
            return documents

        content_fields = ("content", "text", "document", "body", "description")
        default_content_fields = frozenset(("content", "text", "document", "body"))

        for obj in objects_list:
            content = ""
            matched_field: str | None = None
            properties = obj.properties

            for field in content_fields:
                if field in properties:
                    content = properties[field]
                    matched_field = field
                    break

            # If no content field found, use all text properties
            if not content:
                text_properties = [
                    f"{key}: {value}" for key, value in properties.items() if isinstance(value, str) and value.strip()
                ]
                content = " | ".join(text_properties)

            # Extract metadata (excluding the field used as document content)
            metadata = {}
            for key, value in properties.items():
                if not content:
                    metadata[key] = value
                elif matched_field is not None:
                    if key != matched_field and (
                        matched_field not in default_content_fields or key not in default_content_fields
                    ):
                        metadata[key] = value
                elif key not in default_content_fields:
                    metadata[key] = value

            # Add UUID as doc_id in metadata
            metadata["doc_id"] = str(obj.uuid)

            # Calculate similarity score from metadata score or distance
            score = 0.0
            obj_metadata = getattr(obj, "metadata", None)
            if obj_metadata is not None:
                meta_score = getattr(obj_metadata, "score", None)
                if meta_score is not None:
                    score = float(meta_score)
                else:
                    meta_distance = getattr(obj_metadata, "distance", None)
                    if meta_distance is not None:
                        # Convert distance to similarity (assuming cosine distance)
                        # Weaviate cosine distance is between 0 and 2, similarity = 1 - (distance/2)
                        distance = float(meta_distance)
                        score = max(0.0, 1.0 - (distance / 2.0))

            documents.append({"content": content, "metadata": metadata, "score": score})

        return documents

    @classmethod
    def create_local(
        cls,
        host: str = "localhost",
        port: int = 8080,
        grpc_port: int = 50051,
        collection_name: str = "Documents",
        headers: dict[str, str] | None = None,
    ) -> "WeaviateVectorStore":
        """
        Create a WeaviateVectorStore connected to local Weaviate instance.

        Args:
            host: Weaviate host
            port: HTTP port
            grpc_port: gRPC port
            collection_name: Name of the collection
            headers: Optional headers for authentication

        Returns:
            WeaviateVectorStore instance
        """
        try:
            import weaviate
        except ImportError as e:
            raise ImportError("Weaviate client is required. Install with: pip install litellm weaviate-client") from e

        client = weaviate.connect_to_local(host=host, port=port, grpc_port=grpc_port, headers=headers)

        return cls(client, collection_name)

    @classmethod
    def create_cloud(
        cls,
        cluster_url: str,
        auth_credentials,
        collection_name: str = "Documents",
        headers: dict[str, str] | None = None,
    ) -> "WeaviateVectorStore":
        """
        Create a WeaviateVectorStore connected to Weaviate Cloud Services.

        Args:
            cluster_url: Weaviate cluster URL
            auth_credentials: Authentication credentials (API key or other auth)
            collection_name: Name of the collection
            headers: Optional headers

        Returns:
            WeaviateVectorStore instance
        """
        try:
            import weaviate
        except ImportError as e:
            raise ImportError("Weaviate client is required. Install with: pip install litellm weaviate-client") from e

        client = weaviate.connect_to_weaviate_cloud(
            cluster_url=cluster_url, auth_credentials=auth_credentials, headers=headers
        )

        return cls(client, collection_name)

    @classmethod
    def create_custom(
        cls,
        url: str,
        auth_credentials=None,
        collection_name: str = "Documents",
        headers: dict[str, str] | None = None,
        grpc_port: int | None = None,
    ) -> "WeaviateVectorStore":
        """
        Create a WeaviateVectorStore with custom connection parameters.

        Args:
            url: Weaviate instance URL
            auth_credentials: Authentication credentials
            collection_name: Name of the collection
            headers: Optional headers
            grpc_port: Optional gRPC port

        Returns:
            WeaviateVectorStore instance
        """
        try:
            import weaviate
        except ImportError as e:
            raise ImportError("Weaviate client is required. Install with: pip install litellm weaviate-client") from e

        client = weaviate.connect_to_custom(
            http_host=url,
            http_port=443 if "https" in url else 80,
            http_secure="https" in url,
            grpc_port=grpc_port,
            grpc_secure="https" in url,
            auth_credentials=auth_credentials,
            headers=headers,
        )

        return cls(client, collection_name)
