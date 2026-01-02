"""
Command-line interface for FirstAidQA RAG Service.
"""

import argparse
import logging

from .config import COLLECTION_NAME
from .llm.claude import query_with_claude
from .llm.groq import query_with_groq
from .pipelines.indexing import index_dataset
from .pipelines.rag import FirstAidRAG
from .services.embedding import EmbeddingService
from .services.vector_store import VectorStoreService
from .utils.logger import get_logger


def main():
    # Set up root logger
    logger = get_logger("firstaid_rag")
    logger.info("Starting FirstAidQA RAG Service CLI")

    parser = argparse.ArgumentParser(description="FirstAidQA RAG Service")
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Set logging level",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Index command
    index_parser = subparsers.add_parser("index", help="Index the dataset")
    index_parser.add_argument(
        "--recreate", action="store_true", help="Recreate collection"
    )

    # Query command
    query_parser = subparsers.add_parser("query", help="Query the RAG system")
    query_parser.add_argument("question", type=str, help="First aid question")
    query_parser.add_argument("--top-k", type=int, default=5, help="Number of contexts")
    query_parser.add_argument(
        "--with-llm", action="store_true", help="Use Claude for response"
    )
    query_parser.add_argument(
        "--with-groq", action="store_true", help="Use Groq for response"
    )
    query_parser.add_argument(
        "--groq-model",
        type=str,
        default="llama-3.1-8b-instant",
        help="Groq model to use (default: llama-3.1-8b-instant)",
    )
    query_parser.add_argument(
        "--stream", action="store_true", help="Use streaming response"
    )

    # Info command
    subparsers.add_parser("info", help="Show collection info")

    args = parser.parse_args()

    # Update log level if specified
    if args.log_level:
        logger.setLevel(getattr(logging, args.log_level))

    logger.info(f"Executing command: {args.command}")

    if args.command == "index":
        logger.info("Starting indexing process")
        try:
            embedder = EmbeddingService()
            vector_store = VectorStoreService()
            index_dataset(embedder, vector_store, recreate=args.recreate)
            logger.info("Indexing completed successfully")
        except Exception as e:
            logger.error(f"Indexing failed: {e}")
            raise

    elif args.command == "query":
        logger.info(
            f"Querying with top_k={args.top_k}, with_llm={args.with_llm}, with_groq={args.with_groq}"
        )
        try:
            rag = FirstAidRAG()

            if args.with_llm and args.with_groq:
                logger.error(
                    "Cannot use both --with-llm and --with-groq at the same time"
                )
                print(
                    "Error: Cannot use both --with-llm and --with-groq at the same time"
                )
                return

            elif args.with_llm:
                logger.info("Using Claude for response generation")
                response = query_with_claude(rag, args.question)
                print("\n" + "=" * 60)
                print("RESPONSE (Claude):")
                print("=" * 60)
                print(response)

            elif args.with_groq:
                logger.info(f"Using Groq ({args.groq_model}) for response generation")
                response = query_with_groq(rag, args.question)
                if not args.stream:  # Only print headers if not streaming
                    print("\n" + "=" * 60)
                    print("RESPONSE (Groq):")
                    print("=" * 60)
                    print(response)

            else:
                result = rag.query(args.question, top_k=args.top_k)
                print("\n" + "=" * 60)
                print("RETRIEVED CONTEXTS:")
                print("=" * 60)
                for ctx in result["contexts"]:
                    print(f"\n[Score: {ctx['score']:.3f}]")
                    print(f"Q: {ctx['question']}")
                    print(f"A: {ctx['answer']}")
                print("\n" + "=" * 60)
                print("PROMPT FOR LLM:")
                print("=" * 60)
                print(result["prompt"])

            logger.info("Query completed successfully")
        except Exception as e:
            logger.error(f"Query failed: {e}")
            raise

    elif args.command == "info":
        logger.info("Getting collection info")
        try:
            vector_store = VectorStoreService()
            info = vector_store.get_collection_info()
            print(f"Collection: {COLLECTION_NAME}")
            print(f"Points: {info['points_count']}")
            print(f"Status: {info['status']}")
            logger.info("Info command completed")
        except Exception as e:
            logger.error(f"Info command failed: {e}")
            raise

    logger.info("CLI execution completed")
