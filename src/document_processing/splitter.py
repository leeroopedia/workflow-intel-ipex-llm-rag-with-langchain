"""
Text chunking using LangChain's CharacterTextSplitter.

Splits raw text into smaller chunks suitable for embedding and retrieval.
Chunk size and overlap are configurable to balance retrieval precision
and context coverage.
"""

import logging
from typing import List

from langchain_text_splitters import CharacterTextSplitter

logger = logging.getLogger(__name__)


def split_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 0,
) -> List[str]:
    """Split text into chunks using character-based splitting.

    Args:
        text: Raw text to split.
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters between consecutive chunks.

    Returns:
        List of text chunks.
    """
    splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_text(text)
    logger.info(
        "Split document into %d chunks (chunk_size=%d, overlap=%d)",
        len(chunks),
        chunk_size,
        chunk_overlap,
    )
    return chunks
