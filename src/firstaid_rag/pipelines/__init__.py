"""
Pipelines for FirstAidQA RAG.
"""

from .indexing import index_dataset
from .rag import FirstAidRAG

__all__ = ["index_dataset", "FirstAidRAG"]
