"""
Claude LLM integration for FirstAidQA.
"""

import os
from typing import Optional

from ..pipelines.rag import FirstAidRAG
from ..utils.logger import get_logger


def query_with_claude(
    rag: FirstAidRAG,
    question: str,
    api_key: Optional[str] = None,
) -> str:
    """Query using Claude API."""
    logger = get_logger(__name__)
    logger.info(f"Querying Claude with question: {question[:100]}...")

    try:
        from anthropic import Anthropic
    except ImportError:
        logger.error("Anthropic package not installed")
        return "Install anthropic package: pip install anthropic"

    try:
        # Load API key from parameter, environment, or .env file
        if api_key:
            logger.debug("Using provided API key")
        elif os.getenv("ANTHROPIC_API_KEY"):
            api_key = os.getenv("ANTHROPIC_API_KEY")
            logger.debug("Using API key from environment variable")
        else:
            logger.error("ANTHROPIC_API_KEY not found in environment")
            return "Please set ANTHROPIC_API_KEY in your environment"

        result = rag.query(question)

        if not result["contexts"]:
            logger.warning("No relevant contexts found for the query")
            return (
                "I don't have specific first aid information for this situation. "
                "Please call emergency services or consult a medical professional."
            )

        logger.debug("Sending prompt to Claude")
        client = Anthropic(api_key=api_key)

        response = client.messages.create(
            model=os.getenv("CLAUDE_MODEL", "claude-sonnet-4-20250514"),
            max_tokens=int(os.getenv("MAX_TOKENS", "1024")),
            system=result["system_prompt"],
            messages=[{"role": "user", "content": result["prompt"]}],
        )

        answer = response.content[0].text
        logger.info(f"Claude response generated ({len(answer)} characters)")
        return answer

    except Exception as e:
        logger.error(f"Claude query failed: {e}")
        return f"Error generating response: {str(e)}"
