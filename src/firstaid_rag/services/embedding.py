"""
Embedding service for FirstAidQA RAG.
"""

from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from ..config import EMBEDDING_MODEL
from ..utils.logger import get_logger


class EmbeddingService:
    """Handles text embedding with BGE model."""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.logger = get_logger(__name__)
        self.logger.info(f"Initializing embedding service with model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self._query_prefix = "Represent this sentence for searching relevant passages: "
        self.logger.info("Embedding model loaded successfully")

    def embed_query(self, text: str) -> List[float]:
        """Embed user query with instruction prefix (BGE requirement)."""
        self.logger.debug(f"Embedding query: {text[:100]}...")
        prefixed = f"{self._query_prefix}{text}"
        embedding = self.model.encode(prefixed, normalize_embeddings=True).tolist()
        self.logger.debug(f"Generated query embedding with {len(embedding)} dimensions")
        return embedding

    def embed_document(self, text: str) -> List[float]:
        """Embed document chunk (no prefix)."""
        self.logger.debug(f"Embedding document: {text[:100]}...")
        embedding = self.model.encode(text, normalize_embeddings=True).tolist()
        self.logger.debug(
            f"Generated document embedding with {len(embedding)} dimensions"
        )
        return embedding

    def embed_documents_batch(
        self, texts: List[str], batch_size: int = 32
    ) -> List[List[float]]:
        """Batch embed documents for faster indexing."""
        self.logger.info(
            f"Batch embedding {len(texts)} documents with batch size {batch_size}"
        )
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=batch_size,
            show_progress_bar=True,
        ).tolist()
        self.logger.info(f"Successfully generated {len(embeddings)} embeddings")

        # Log embedding statistics
        if embeddings:
            emb_array = np.array(embeddings)
            self.logger.debug(
                f"Embedding stats - Mean: {emb_array.mean():.4f}, Std: {emb_array.std():.4f}"
            )

        return embeddings
