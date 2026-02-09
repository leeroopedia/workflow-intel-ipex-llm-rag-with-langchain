# IPEX-LLM RAG with LangChain

> Retrieval-Augmented Generation on Intel GPUs -- answer questions grounded in your own documents using IPEX-LLM and LangChain.

## Overview

### What is this?

This project implements a Retrieval-Augmented Generation (RAG) pipeline that lets you ask questions about your own documents. Instead of relying solely on what a language model already knows, it first searches your documents for relevant information and then generates an answer based on that context. Both the embedding model and the generative LLM run on Intel GPU hardware using IPEX-LLM acceleration.

### Why use this?

Large language models can hallucinate or lack knowledge about your specific domain. RAG solves this by grounding answers in actual source documents. This workflow specifically targets Intel GPU infrastructure (Arc, Flex, Max series), so you can run the full pipeline locally without needing NVIDIA hardware or cloud APIs.

### When to use this?

Use this workflow when you need to:
- Answer questions based on specific documents or knowledge bases
- Build document QA systems for enterprise knowledge management
- Create domain-specific chatbots that reference source material
- Run inference locally on Intel GPU hardware

**Example use cases:**
- Querying internal company documentation or policies
- Building a Q&A system over research papers or technical manuals
- Creating a support chatbot grounded in product documentation

---

## Quick Start

### Prerequisites

- Python 3.11+
- Intel GPU (Arc, Flex, or Max series) with oneAPI toolkit
- A HuggingFace generative model (e.g., `meta-llama/Llama-2-7b-chat-hf`)
- A BGE embedding model (e.g., `BAAI/bge-large-en-v1.5`)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-intel-ipex-llm-rag-with-langchain.git
cd workflow-intel-ipex-llm-rag-with-langchain

# Create a conda environment
conda create -n rag python=3.11
conda activate rag

# Install IPEX-LLM with XPU support
pip install --pre --upgrade ipex-llm[xpu] --extra-index-url https://pytorch-extension.intel.com/release-whl/stable/xpu/us/

# Install remaining dependencies
pip install -r requirements.txt
```

### Environment Setup (Linux)

```bash
# Source oneAPI (required on Linux for APT/offline installs)
source /opt/intel/oneapi/setvars.sh

# Runtime configuration for Intel Arc GPUs
export USE_XETLA=OFF
export SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1
export SYCL_CACHE_PERSISTENT=1
```

### Basic Usage

```bash
# Run RAG with the built-in sample document
python scripts/run_rag.py \
    -m <path_to_llm_model> \
    -e <path_to_embedding_model>

# Run RAG with your own document
python scripts/run_rag.py \
    -m <path_to_llm_model> \
    -e BAAI/bge-large-en-v1.5 \
    -i data/my_document.txt \
    -q "What does the document say about X?"
```

---

## Project Structure

```
workflow-intel-ipex-llm-rag-with-langchain/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default pipeline parameters
├── data/
│   └── .gitkeep                   # Place your input documents here
├── src/
│   ├── __init__.py
│   ├── document_processing/
│   │   ├── __init__.py
│   │   ├── loader.py              # Document loading from files or built-in text
│   │   └── splitter.py            # Text chunking with CharacterTextSplitter
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── vector_store.py        # BGE embeddings + Chroma vector store
│   ├── llm/
│   │   ├── __init__.py
│   │   └── model.py               # IPEX-LLM model initialization
│   └── chain/
│       ├── __init__.py
│       └── rag_chain.py           # LCEL RAG chain assembly and query
└── scripts/
    ├── run_rag.py                 # Main RAG pipeline entry point
    └── chat.py                    # Simple chat without retrieval
```

**Why this structure?**
The code is organized by pipeline responsibility: document ingestion, embedding/retrieval, LLM inference, and chain orchestration. Each module can be used independently or composed together. The `scripts/` directory provides ready-to-run entry points, while `src/` contains the reusable components.

---

## Configuration

### Command-Line Arguments

The main script `scripts/run_rag.py` accepts the following arguments:

| Argument | Description | Default |
|----------|-------------|---------|
| `-m, --model-path` | Path or HuggingFace ID for the generative LLM | *required* |
| `-e, --embed-model-path` | Path or HuggingFace ID for the BGE embedding model | *required* |
| `-i, --input-path` | Path to input text document | Built-in sample |
| `-q, --question` | Question to ask | `What is IPEX-LLM?` |
| `--chunk-size` | Max characters per text chunk | `1000` |
| `--chunk-overlap` | Overlap between consecutive chunks | `0` |
| `--device` | Compute device (`xpu` or `cpu`) | `xpu` |
| `--max-length` | Max tokens for LLM generation | `512` |
| `--temperature` | Sampling temperature (0 = greedy) | `0` |

### YAML Configuration

Default parameters are also documented in `config/default.yaml` for reference.

---

## Detailed Usage

### Step-by-Step Guide

The RAG pipeline executes five steps:

1. **Document Loading** -- Reads text from a file or uses a built-in sample about IPEX-LLM.

2. **Text Chunking** -- Splits the document into chunks using `CharacterTextSplitter`. Chunk size (default 1000 chars) controls the granularity of retrieval.

3. **Embedding & Vector Store** -- Embeds chunks using a BGE model (`IpexLLMBgeEmbeddings`) on Intel XPU and stores vectors in a Chroma database. Creates a retriever for similarity search.

4. **LLM Initialization** -- Loads the generative model via `IpexLLM.from_model_id()` with IPEX-LLM acceleration on Intel XPU.

5. **RAG Chain & Query** -- Assembles an LCEL chain (`retriever | format_docs | prompt | llm | parser`) using the `rlm/rag-prompt` template from LangChain Hub, then invokes it with your question.

### Simple Chat (No Retrieval)

To test the LLM independently without document retrieval:

```bash
python scripts/chat.py -m <path_to_llm_model> -q "What is artificial intelligence?"
```

### Using Your Own Documents

Place your text files in the `data/` directory and point to them with `-i`:

```bash
python scripts/run_rag.py \
    -m meta-llama/Llama-2-7b-chat-hf \
    -e BAAI/bge-large-en-v1.5 \
    -i data/company_handbook.txt \
    -q "What is the vacation policy?"
```

### Runtime Configuration by GPU Type

**Intel Arc A-Series / Flex Series:**
```bash
export USE_XETLA=OFF
export SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1
export SYCL_CACHE_PERSISTENT=1
```

**Intel Data Center GPU Max Series:**
```bash
export LD_PRELOAD=${LD_PRELOAD}:${CONDA_PREFIX}/lib/libtcmalloc.so
export SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1
export SYCL_CACHE_PERSISTENT=1
export ENABLE_SDP_FUSION=1
```

**Intel iGPU:**
```bash
export SYCL_CACHE_PERSISTENT=1
```

---

## References

- [IPEX-LLM GitHub Repository](https://github.com/intel/ipex-llm)
- [LangChain Documentation](https://python.langchain.com/docs/get_started/introduction)
- [LangChain IPEX-LLM LLM Integration](https://python.langchain.com/docs/integrations/llms/ipex_llm)
- [LangChain IPEX-LLM Embedding Integration](https://python.langchain.com/docs/integrations/text_embedding/ipex_llm_gpu/)
- [Chroma Vector Database](https://docs.trychroma.com/)

---

## License

This project is licensed under the Apache License 2.0. See the original [IPEX-LLM repository](https://github.com/intel/ipex-llm) for upstream license details.
