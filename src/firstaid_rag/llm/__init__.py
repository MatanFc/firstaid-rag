"""
LLM integrations for FirstAidQA RAG.
"""

from .claude import query_with_claude
from .groq import query_with_groq

__all__ = ["query_with_claude", "query_with_groq"]
