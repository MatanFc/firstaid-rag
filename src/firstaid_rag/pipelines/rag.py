"""
RAG pipeline for FirstAidQA.
"""

from typing import Dict, List, Optional

from ..config import SYSTEM_PROMPT, TOP_K
from ..models import RetrievedContext
from ..services.embedding import EmbeddingService
from ..services.vector_store import VectorStoreService
from ..utils.logger import get_logger


class FirstAidRAG:
    """Complete RAG pipeline for FirstAidQA."""

    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
        vector_store: Optional[VectorStoreService] = None,
    ):
        self.logger = get_logger(__name__)
        self.logger.info("Initializing RAG pipeline")
        self.embedder = embedding_service or EmbeddingService()
        self.vector_store = vector_store or VectorStoreService()
        self.logger.info("RAG pipeline initialized successfully")

    def retrieve(self, query: str, top_k: int = TOP_K) -> List[RetrievedContext]:
        """Retrieve relevant contexts for a query."""
        self.logger.info(f"Retrieving contexts for query: {query[:100]}...")

        try:
            query_vector = self.embedder.embed_query(query)
            contexts = self.vector_store.search(query_vector, top_k=top_k)

            self.logger.info(f"Retrieved {len(contexts)} contexts")
            if contexts:
                scores = [c.score for c in contexts]
                self.logger.debug(
                    f"Top score: {scores[0]:.4f}, Bottom score: {scores[-1]:.4f}"
                )

            return contexts
        except Exception as e:
            self.logger.error(f"Retrieval failed: {e}")
            raise

    def format_contexts(self, contexts: List[RetrievedContext]) -> str:
        """Format contexts for LLM prompt."""
        self.logger.debug(f"Formatting {len(contexts)} contexts for prompt")

        if not contexts:
            self.logger.warning("No contexts to format")
            return "No relevant first aid information found."

        formatted = "\n\n".join(ctx.format(i) for i, ctx in enumerate(contexts, 1))
        self.logger.debug(f"Formatted contexts length: {len(formatted)} characters")
        return formatted

    def build_prompt(self, query: str, contexts: List[RetrievedContext]) -> str:
        """Build the full prompt for the LLM."""
        self.logger.debug("Building LLM prompt")
        formatted_context = self.format_contexts(contexts)

        prompt = f"""## Retrieved First Aid Knowledge

{formatted_context}

---

## User Question

{query}

---

Based on the retrieved knowledge above, provide accurate first aid guidance. If the context doesn't fully cover this situation, clearly state that and recommend consulting emergency services or a medical professional."""

        self.logger.debug(f"Built prompt with {len(prompt)} characters")
        return prompt

    def query(self, user_question: str, top_k: int = TOP_K) -> Dict:
        """
        Complete RAG query - returns contexts and formatted prompt.
        Call your LLM with SYSTEM_PROMPT and this prompt.
        """
        self.logger.info(f"Processing RAG query: {user_question[:100]}...")

        try:
            contexts = self.retrieve(user_question, top_k)
            prompt = self.build_prompt(user_question, contexts)

            result = {
                "user_question": user_question,
                "contexts": [
                    {"question": c.question, "answer": c.answer, "score": c.score}
                    for c in contexts
                ],
                "prompt": prompt,
                "system_prompt": SYSTEM_PROMPT,
            }

            self.logger.info("RAG query completed successfully")
            return result
        except Exception as e:
            self.logger.error(f"RAG query failed: {e}")
            raise
