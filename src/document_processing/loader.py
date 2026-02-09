"""
Document loading from files or in-memory text.

Handles reading raw text from file paths or returning provided text strings
for downstream chunking and embedding.
"""

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_TEXT = """
IPEX-LLM is an LLM acceleration library for Intel CPU, GPU (e.g., local PC
with iGPU, discrete GPU such as Arc, Flex and Max) and NPU. It is built on top
of the excellent work of llama.cpp, transformers, bitsandbytes, vLLM, qlora,
AutoGPTQ, AutoAWQ, etc. It provides seamless integration with llama.cpp,
Ollama, HuggingFace transformers, LangChain, LlamaIndex, vLLM,
Text-Generation-WebUI, DeepSpeed-AutoTP, FastChat, Axolotl, HuggingFace PEFT,
HuggingFace TRL, AutoGen, ModeScope, etc. 70+ models have been
optimized/verified on ipex-llm (e.g., Llama, Phi, Mistral, Mixtral, Whisper,
Qwen, MiniCPM, Qwen-VL, MiniCPM-V and more), with state-of-art LLM
optimizations, XPU acceleration and low-bit (FP8/FP6/FP4/INT4) support.
"""


def load_document(input_path: Optional[str] = None) -> str:
    """Load a document from a file path or return built-in sample text.

    Args:
        input_path: Path to a text file. If None, returns the built-in
            sample document about IPEX-LLM.

    Returns:
        The raw text content of the document.

    Raises:
        FileNotFoundError: If the specified file does not exist.
    """
    if input_path is None:
        logger.info("No input file specified, using built-in sample document")
        return DEFAULT_TEXT

    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {input_path}")

    logger.info("Loading document from %s", input_path)
    text = path.read_text(encoding="utf-8")
    logger.info("Loaded %d characters from %s", len(text), input_path)
    return text
