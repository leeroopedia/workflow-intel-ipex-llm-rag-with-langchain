"""
Embedding and vector store creation using IPEX-LLM BGE embeddings and Chroma.

Initializes a BGE embedding model accelerated on Intel XPU via IpexLLMBgeEmbeddings,
embeds document chunks, stores them in a Chroma vector database, and returns
a retriever for similarity search.
"""

import logging
from typing import List

from langchain_community.embeddings import IpexLLMBgeEmbeddings
from langchain_chroma import Chroma
from langchain_core.vectorstores import VectorStoreRetriever

logger = logging.getLogger(__name__)


def create_retriever(
    texts: List[str],
    embed_model_path: str,
    device: str = "xpu",
    normalize_embeddings: bool = True,
) -> VectorStoreRetriever:
    """Create a vector store retriever from text chunks.

    Embeds the provided text chunks using a BGE model running on Intel XPU,
    stores them in a Chroma vector database, and returns a retriever.

    Args:
        texts: List of text chunks to embed and index.
        embed_model_path: Path or HuggingFace model ID for the BGE embedding model
            (e.g., "BAAI/bge-large-en-v1.5").
        device: Device to run embeddings on. Defaults to "xpu" for Intel GPU.
        normalize_embeddings: Whether to L2-normalize embeddings for cosine similarity.

    Returns:
        A VectorStoreRetriever that performs similarity search over the indexed chunks.
    """
    logger.info("Initializing BGE embedding model: %s on %s", embed_model_path, device)
    embeddings = IpexLLMBgeEmbeddings(
        model_name=embed_model_path,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": normalize_embeddings},
    )

    logger.info("Embedding %d text chunks and building Chroma vector store", len(texts))
    metadatas = [{"source": str(i)} for i in range(len(texts))]
    vector_store = Chroma.from_texts(texts, embeddings, metadatas=metadatas)
    retriever = vector_store.as_retriever()

    logger.info("Vector store created with %d documents", len(texts))
    return retriever
