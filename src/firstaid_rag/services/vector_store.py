"""
Vector store service for FirstAidQA RAG.
"""

from typing import Dict, List

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, QueryResponse, VectorParams

from ..config import (
    COLLECTION_NAME,
    EMBEDDING_DIM,
    QDRANT_HOST,
    QDRANT_PORT,
    SCORE_THRESHOLD,
    TOP_K,
)
from ..models import RetrievedContext
from ..utils.logger import get_logger


class VectorStoreService:
    """Handles Qdrant operations."""

    def __init__(
        self,
        host: str = QDRANT_HOST,
        port: int = QDRANT_PORT,
        collection_name: str = COLLECTION_NAME,
    ):
        self.logger = get_logger(__name__)
        self.logger.info(
            f"Initializing vector store service - Host: {host}, Port: {port}"
        )
        self.client = QdrantClient(host=host, port=port)
        self.collection_name = collection_name

        # Test connection
        try:
            collections = self.client.get_collections()
            self.logger.info(
                f"Connected to Qdrant successfully. Found {len(collections.collections)} collections"
            )
        except Exception as e:
            self.logger.error(f"Failed to connect to Qdrant: {e}")
            raise

    def create_collection(self, vector_size: int = EMBEDDING_DIM):
        """Create collection if it doesn't exist."""
        self.logger.info(f"Checking if collection '{self.collection_name}' exists")
        collections = self.client.get_collections().collections
        exists = any(c.name == self.collection_name for c in collections)

        if exists:
            self.logger.info(f"Collection '{self.collection_name}' already exists")
            return False

        self.logger.info(
            f"Creating collection '{self.collection_name}' with vector size {vector_size}"
        )
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        self.logger.info(f"Successfully created collection '{self.collection_name}'")
        return True

    def delete_collection(self):
        """Delete collection if exists."""
        self.logger.warning(f"Deleting collection '{self.collection_name}'")
        try:
            self.client.delete_collection(self.collection_name)
            self.logger.info(
                f"Successfully deleted collection '{self.collection_name}'"
            )
        except Exception as e:
            self.logger.error(f"Failed to delete collection: {e}")
            raise

    def upsert_points(self, points: List[PointStruct], batch_size: int = 100):
        """Batch upsert points."""
        self.logger.info(f"Upserting {len(points)} points with batch size {batch_size}")
        total_upserted = 0

        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            self.logger.debug(
                f"Upserting batch {i//batch_size + 1}/{(len(points)-1)//batch_size + 1} ({len(batch)} points)"
            )
            self.client.upsert(collection_name=self.collection_name, points=batch)
            total_upserted += len(batch)

        self.logger.info(
            f"Successfully upserted {total_upserted} points to collection '{self.collection_name}'"
        )

    def search(
        self,
        query_vector: List[float],
        top_k: int = TOP_K,
        score_threshold: float = SCORE_THRESHOLD,
    ) -> List[RetrievedContext]:
        """Search for similar vectors."""
        self.logger.debug(
            f"Searching for top-{top_k} similar vectors with threshold {score_threshold}"
        )

        try:
            results: QueryResponse = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=top_k,
                score_threshold=score_threshold,
            )

            self.logger.debug(f"Found {len(results.points)} results above threshold")

            contexts = [
                RetrievedContext(
                    question=r.payload["question"],
                    answer=r.payload["answer"],
                    score=r.score,
                )
                for r in results.points
            ]

            # Log score distribution
            if contexts:
                scores = [c.score for c in contexts]
                self.logger.debug(
                    f"Score range: {min(scores):.4f} - {max(scores):.4f}, Mean: {sum(scores)/len(scores):.4f}"
                )

            return contexts

        except Exception as e:
            self.logger.error(f"Search failed: {e}")
            raise

    def get_collection_info(self) -> Dict:
        """Get collection statistics."""
        self.logger.debug(f"Getting info for collection '{self.collection_name}'")

        try:
            info = self.client.get_collection(self.collection_name)
            result = {
                "points_count": info.points_count,
                "vectors_count": info.indexed_vectors_count,
                "status": info.status,
            }
            self.logger.info(
                f"Collection info - Points: {result['points_count']}, Status: {result['status']}"
            )
            return result
        except Exception as e:
            self.logger.error(f"Failed to get collection info: {e}")
            raise
