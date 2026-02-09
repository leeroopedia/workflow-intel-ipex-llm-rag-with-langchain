"""
LLM initialization using IPEX-LLM's LangChain integration.

Loads a HuggingFace causal language model with IPEX-LLM optimizations
for Intel XPU acceleration. The model is wrapped as a LangChain-compatible
LLM for use in chains and pipelines.
"""

import logging

from langchain_community.llms import IpexLLM

logger = logging.getLogger(__name__)


def create_llm(
    model_id: str,
    device: str = "xpu",
    temperature: float = 0,
    max_length: int = 512,
    trust_remote_code: bool = True,
) -> IpexLLM:
    """Initialize an IPEX-LLM accelerated language model for LangChain.

    Args:
        model_id: HuggingFace model ID or local path to the model.
        device: Device to load the model on. Defaults to "xpu" for Intel GPU.
        temperature: Sampling temperature. 0 for deterministic (greedy) decoding.
        max_length: Maximum number of tokens to generate.
        trust_remote_code: Whether to trust remote code in model repos.

    Returns:
        A LangChain-compatible IpexLLM instance.
    """
    logger.info("Loading LLM: %s on %s", model_id, device)
    llm = IpexLLM.from_model_id(
        model_id=model_id,
        model_kwargs={
            "temperature": temperature,
            "max_length": max_length,
            "trust_remote_code": trust_remote_code,
            "device": device,
        },
    )
    logger.info("LLM loaded successfully")
    return llm
