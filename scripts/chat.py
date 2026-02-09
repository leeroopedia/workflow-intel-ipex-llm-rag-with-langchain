#!/usr/bin/env python3
"""
Simple chat with an IPEX-LLM accelerated model via LangChain.

This script provides a basic chat interface without RAG retrieval,
useful for testing the LLM independently.

Usage:
    python scripts/chat.py -m <model_path>
    python scripts/chat.py -m <model_path> -q "What is AI?"
    python scripts/chat.py --help
"""

import argparse
import logging
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.llm import create_llm

warnings.filterwarnings("ignore", category=UserWarning, message=".*padding_mask.*")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

LLAMA2_TEMPLATE = """<s>[INST] <<SYS>>\n    \n<</SYS>>\n\n{question} [/INST]"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-m", "--model-path",
        type=str,
        required=True,
        help="Path or HuggingFace model ID for the LLM",
    )
    parser.add_argument(
        "-q", "--question",
        type=str,
        default="What is AI?",
        help="Question to ask (default: 'What is AI?')",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="xpu",
        help="Device for model execution (default: xpu)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=64,
        help="Maximum tokens to generate (default: 64)",
    )
    args = parser.parse_args()

    llm = create_llm(
        model_id=args.model_path,
        device=args.device,
        max_length=args.max_length,
    )

    prompt = PromptTemplate(template=LLAMA2_TEMPLATE, input_variables=["question"])
    chain = prompt | llm | StrOutputParser()

    logger.info("Asking: %s", args.question)
    output = chain.invoke(args.question)

    print("\n" + "=" * 60)
    print(f"Question: {args.question}")
    print("=" * 60)
    print(f"Answer: {output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
