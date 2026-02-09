"""
RAG chain assembly using LangChain Expression Language (LCEL).

Connects the retriever, prompt template, LLM, and output parser into
a composable pipeline: retriever | format_docs | prompt | llm | parser.
The prompt template is pulled from LangChain Hub ("rlm/rag-prompt").
"""

import logging
from typing import List

from langchain import hub
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_community.llms import IpexLLM

logger = logging.getLogger(__name__)


def _format_docs(docs: List[Document]) -> str:
    """Concatenate retrieved document contents into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(
    retriever: VectorStoreRetriever,
    llm: IpexLLM,
) -> Runnable:
    """Build a RAG chain using LCEL.

    The chain:
    1. Takes a user question as input.
    2. Retrieves relevant documents from the vector store.
    3. Formats retrieved documents into a context string.
    4. Fills a RAG prompt template with context and question.
    5. Passes the prompt to the LLM for answer generation.
    6. Parses the output into a plain string.

    Args:
        retriever: Vector store retriever for document lookup.
        llm: LangChain-compatible LLM for answer generation.

    Returns:
        A Runnable chain that accepts a question string and returns an answer string.
    """
    logger.info("Pulling RAG prompt template from LangChain Hub")
    prompt = hub.pull("rlm/rag-prompt")

    rag_chain = (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    logger.info("RAG chain assembled")
    return rag_chain


def query_rag(chain: Runnable, question: str) -> str:
    """Run a question through the RAG chain.

    Args:
        chain: The assembled RAG chain.
        question: The user's question.

    Returns:
        The generated answer grounded in retrieved context.
    """
    logger.info("Querying RAG chain: %s", question)
    answer = chain.invoke(question)
    logger.info("Answer generated (%d characters)", len(answer))
    return answer
