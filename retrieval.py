from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser

from ingestion import get_vector_store
from model import get_llm, SYSTEM_PROMPT
import config


def _format_context(docs: list) -> str:
    """Format retrieved documents into a context string with source citations."""
    if not docs:
        return "NO RESULTS FOUND in the knowledge base."

    parts = []
    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "Unknown")
        content = doc.page_content
        parts.append(f"[Document {i + 1} — Source: {source}]\n{content}")
    return "\n\n---\n\n".join(parts)


def retrieve(query: str) -> list:
    """Search the vector store for relevant documents."""
    store = get_vector_store()
    return store.similarity_search(query, k=config.TOP_K)


def answer_query(query: str, chat_history: list[dict] = None) -> dict:
    """
    Full RAG pipeline: retrieve context + generate answer.
    Returns dict with answer, sources, and retrieved docs.
    """
    docs = retrieve(query)
    sources = list({doc.metadata.get("source", "Unknown") for doc in docs})
    context = _format_context(docs)

    messages = [SystemMessage(content=SYSTEM_PROMPT)]

    # Include chat history (truncated to window size)
    if chat_history:
        recent = chat_history[-config.MEMORY_WINDOW * 2 :]
        for entry in recent:
            messages.append(HumanMessage(content=entry["question"]))
            messages.append(SystemMessage(content=entry["answer"]))

    user_prompt = f"""Use the knowledge base results below to answer the question. Only use information found in these results.

KNOWLEDGE BASE RESULTS:
{context}

QUESTION: {query}"""

    messages.append(HumanMessage(content=user_prompt))

    llm = get_llm()
    response = llm.invoke(messages)
    answer = response.content

    return {
        "answer": answer,
        "sources": sources,
        "docs_retrieved": len(docs),
    }
