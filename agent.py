"""
RAG agent powered by Claude (Anthropic) + ChromaDB.
"""

import os
from dotenv import load_dotenv

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

from ingest import get_vectorstore

load_dotenv()

MODEL = "claude-sonnet-4-6"
TOP_K = 4

RAG_PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful assistant. Answer the question using ONLY the retrieved context below.
If the context does not contain enough information, say so honestly — do not make up facts.

Context:
{context}

Question: {question}

Answer:"""
)


def _format_docs(docs: list) -> str:
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def build_chain(k: int = TOP_K):
    """Return a RAG chain that yields {answer, context} for a given question."""
    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    llm = ChatAnthropic(
        model=MODEL,
        api_key=os.environ["ANTHROPIC_API_KEY"],
    )

    # Retrieve docs and answer in parallel, then merge
    rag_chain = (
        RunnableParallel(context=retriever, question=RunnablePassthrough())
        .assign(
            answer=(
                lambda x: {
                    "context": _format_docs(x["context"]),
                    "question": x["question"],
                }
            )
            | RAG_PROMPT
            | llm
            | StrOutputParser()
        )
    )
    return rag_chain


def ask(question: str, chain=None) -> dict:
    """
    Ask a question and return a dict with keys:
        answer   — the generated answer string
        sources  — list of source metadata dicts
    """
    if chain is None:
        chain = build_chain()

    result = chain.invoke(question)
    return {
        "answer": result["answer"],
        "sources": [doc.metadata for doc in result["context"]],
    }
