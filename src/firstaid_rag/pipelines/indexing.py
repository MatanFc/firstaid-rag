"""
Indexing pipeline for FirstAidQA dataset.
"""

import uuid
from typing import Dict, Tuple

from datasets import load_dataset
from qdrant_client.models import PointStruct

from ..services.embedding import EmbeddingService
from ..services.vector_store import VectorStoreService
from ..utils.logger import get_logger


def prepare_chunk(item: Dict) -> Tuple[str, Dict]:
    """
    Prepare a Q&A pair for embedding.
    Returns: (text_to_embed, metadata)
    """
    text = f"{item['question']}\n\nAnswer: {item['answer']}"
    metadata = {
        "question": item["question"],
        "answer": item["answer"],
        "char_count": len(item["answer"]),
        "source": "FirstAidQA",
    }
    return text, metadata


def index_dataset(
    embedding_service: EmbeddingService,
    vector_store: VectorStoreService,
    recreate: bool = False,
):
    """Load and index the FirstAidQA dataset."""
    logger = get_logger(__name__)
    logger.info("Starting dataset indexing process")

    # 1. Create/recreate collection
    if recreate:
        logger.warning("Recreate flag set - deleting existing collection")
        try:
            vector_store.delete_collection()
        except Exception as e:
            logger.info(f"No existing collection to delete: {e}")
            pass

    created = vector_store.create_collection()
    if not created:
        logger.info("Using existing collection")

    # 2. Load dataset from HuggingFace
    logger.info("Loading dataset from HuggingFace...")
    try:
        dataset = load_dataset("i-am-mushfiq/FirstAidQA", split="train")
        logger.info(f"Successfully loaded {len(dataset)} Q&A pairs")
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        raise

    # 3. Prepare chunks
    logger.info("Preparing chunks for embedding...")
    texts = []
    metadatas = []

    for idx, item in enumerate(dataset):
        text, metadata = prepare_chunk(item)
        texts.append(text)
        metadatas.append(metadata)

        if (idx + 1) % 100 == 0:
            logger.debug(f"Processed {idx + 1}/{len(dataset)} items")

    logger.info(f"Prepared {len(texts)} chunks for embedding")

    # 4. Generate embeddings (batch for efficiency)
    logger.info("Generating embeddings...")
    try:
        embeddings = embedding_service.embed_documents_batch(texts)
    except Exception as e:
        logger.error(f"Failed to generate embeddings: {e}")
        raise

    # 5. Create points
    logger.info("Creating vector points...")
    points = [
        PointStruct(id=str(uuid.uuid4()), vector=embedding, payload=metadata)
        for embedding, metadata in zip(embeddings, metadatas)
    ]
    logger.info(f"Created {len(points)} vector points")

    # 6. Upsert to Qdrant
    logger.info("Upserting points to vector database...")
    try:
        vector_store.upsert_points(points)
    except Exception as e:
        logger.error(f"Failed to upsert points: {e}")
        raise

    # 7. Verify
    logger.info("Verifying indexing...")
    info = vector_store.get_collection_info()
    logger.info(f"Indexing complete! Collection stats: {info}")

    return info
