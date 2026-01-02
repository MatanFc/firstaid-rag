"""
FirstAidQA RAG Service
======================

A complete pipeline for indexing and querying first aid knowledge using RAG.
"""

from .config import COLLECTION_NAME, EMBEDDING_MODEL, SCORE_THRESHOLD, TOP_K
from .models import RetrievedContext
from .pipelines.indexing import index_dataset
from .pipelines.rag import FirstAidRAG
from .services.embedding import EmbeddingService
from .services.vector_store import VectorStoreService

__version__ = "0.1.0"
__all__ = [
    "COLLECTION_NAME",
    "EMBEDDING_MODEL",
    "TOP_K",
    "SCORE_THRESHOLD",
    "RetrievedContext",
    "EmbeddingService",
    "VectorStoreService",
    "FirstAidRAG",
    "index_dataset",
]
