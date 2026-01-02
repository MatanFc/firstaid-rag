"""
Groq LLM integration for FirstAidQA.
"""

import os
from typing import Optional

from ..pipelines.rag import FirstAidRAG
from ..utils.logger import get_logger


def query_with_groq(
    rag: FirstAidRAG,
    question: str,
    api_key: Optional[str] = None,
) -> str:
    """Query using Groq API."""
    logger = get_logger(__name__)
    logger.info(f"Querying Groq with question: {question[:100]}...")

    try:
        from groq import Groq
    except ImportError:
        logger.error("Groq package not installed")
        return "Install groq package: pip install groq"

    try:
        # Load API key from parameter or environment
        if api_key:
            logger.debug("Using provided API key")
        elif os.getenv("GROQ_API_KEY"):
            api_key = os.getenv("GROQ_API_KEY")
            logger.debug("Using API key from environment variable")
        else:
            logger.error("GROQ_API_KEY not found in environment")
            return "Please set GROQ_API_KEY in your environment"

        result = rag.query(question)

        if not result["contexts"]:
            logger.warning("No relevant contexts found for the query")
            return (
                "I don't have specific first aid information for this situation. "
                "Please call emergency services or consult a medical professional."
            )

        logger.debug("Sending prompt to Groq")
        client = Groq(api_key=api_key)

        # Prepare messages for Groq
        messages = [
            {"role": "system", "content": result["system_prompt"]},
            {"role": "user", "content": result["prompt"]},
        ]

        completion = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
            messages=messages,
            temperature=0.7,
            max_completion_tokens=int(os.getenv("MAX_TOKENS", "1024")),
            top_p=1,
            stream=False,
            stop=None,
        )

        answer = completion.choices[0].message.content
        print(answer)

        logger.info(f"Groq response generated ({len(answer)} characters)")
        return answer

    except Exception as e:
        logger.error(f"Groq query failed: {e}")
        return f"Error generating response: {str(e)}"
