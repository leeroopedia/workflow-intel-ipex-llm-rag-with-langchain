#!/usr/bin/env python3
"""
Run the IPEX-LLM RAG pipeline with LangChain.

This script loads a document, splits it into chunks, embeds them into a
Chroma vector store, initializes an LLM with IPEX-LLM acceleration on
Intel XPU, and answers a question using retrieval-augmented generation.

Usage:
    python scripts/run_rag.py -m <model_path> -e <embedding_model_path>
    python scripts/run_rag.py -m <model_path> -e <embedding_model_path> -i doc.txt -q "Your question?"
    python scripts/run_rag.py --help
"""

import argparse
import logging
import sys
import warnings
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.document_processing import load_document, split_text
from src.embeddings import create_retriever
from src.llm import create_llm
from src.chain import build_rag_chain, query_rag

warnings.filterwarnings("ignore", category=UserWarning, message=".*padding_mask.*")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-m", "--model-path",
        type=str,
        required=True,
        help="Path or HuggingFace model ID for the generative LLM",
    )
    parser.add_argument(
        "-e", "--embed-model-path",
        type=str,
        required=True,
        help="Path or HuggingFace model ID for the BGE embedding model "
             "(e.g., BAAI/bge-large-en-v1.5)",
    )
    parser.add_argument(
        "-i", "--input-path",
        type=str,
        default=None,
        help="Path to input text document. If omitted, uses a built-in sample.",
    )
    parser.add_argument(
        "-q", "--question",
        type=str,
        default="What is IPEX-LLM?",
        help="Question to ask the RAG pipeline (default: 'What is IPEX-LLM?')",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
        help="Maximum characters per text chunk (default: 1000)",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=0,
        help="Character overlap between consecutive chunks (default: 0)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="xpu",
        help="Device for model execution: 'xpu' for Intel GPU, 'cpu' for CPU "
             "(default: xpu)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum number of tokens the LLM will generate (default: 512)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0,
        help="Sampling temperature for the LLM. 0 = greedy (default: 0)",
    )
    args = parser.parse_args()

    # Step 1: Load document
    logger.info("Step 1: Loading document")
    text = load_document(args.input_path)

    # Step 2: Split into chunks
    logger.info("Step 2: Splitting document into chunks")
    chunks = split_text(text, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)

    # Step 3: Create embeddings and vector store
    logger.info("Step 3: Creating embeddings and vector store")
    retriever = create_retriever(
        texts=chunks,
        embed_model_path=args.embed_model_path,
        device=args.device,
    )

    # Step 4: Initialize LLM
    logger.info("Step 4: Initializing LLM")
    llm = create_llm(
        model_id=args.model_path,
        device=args.device,
        temperature=args.temperature,
        max_length=args.max_length,
    )

    # Step 5: Build RAG chain and query
    logger.info("Step 5: Assembling RAG chain and running query")
    chain = build_rag_chain(retriever, llm)
    answer = query_rag(chain, args.question)

    print("\n" + "=" * 60)
    print(f"Question: {args.question}")
    print("=" * 60)
    print(f"Answer: {answer}")
    print("=" * 60)


if __name__ == "__main__":
    main()
