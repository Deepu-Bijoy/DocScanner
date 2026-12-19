"""Local RAG pipeline using Ollama and Qwen2.5 1.5B."""

from __future__ import annotations

import json
from dataclasses import dataclass
from urllib.error import URLError
from urllib.request import urlopen

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from src.vector_store import search_similar_chunks

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_LLM_MODEL = "qwen2.5:1.5b"

SYSTEM_PROMPT = (
    "You are DocScanner, a helpful and precise document assistant. "
    "Answer the user's question using ONLY the provided document excerpts. "
    "Do not use outside knowledge, and do not guess or invent facts. "
    "If the provided excerpts do not contain enough information to answer the question, "
    "clearly state: 'I could not find this information in the uploaded documents.'"
)


class OllamaConnectionError(Exception):
    """Raised when Ollama is unreachable or the requested model is missing."""


@dataclass
class SourceCitation:
    """Represents a source PDF filename and page number."""

    filename: str
    page: int


@dataclass
class RAGResponse:
    """Structured response returned by the RAG pipeline."""

    answer: str
    sources: list[SourceCitation]
    context_found: bool


def check_ollama_status(
    base_url: str = DEFAULT_OLLAMA_URL,
    model_name: str = DEFAULT_LLM_MODEL,
) -> tuple[bool, str]:
    """Verify that Ollama is running and the target model is available locally."""
    tags_url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with urlopen(tags_url, timeout=3) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (URLError, TimeoutError, OSError) as exc:
        return (
            False,
            f"Cannot connect to Ollama at {base_url}. "
            "Please make sure Ollama is installed and running (`ollama serve`).",
        )
    except Exception as exc:
        return False, f"Error checking Ollama status: {exc}"

    models = payload.get("models", [])
    available_names = [m.get("name", "") for m in models if isinstance(m, dict)]
    model_base = model_name.split(":")[0]

    is_available = any(
        name == model_name or name.startswith(f"{model_name}") or name.split(":")[0] == model_base
        for name in available_names
    )

    if not is_available:
        return (
            False,
            f"Model '{model_name}' is not installed in Ollama. "
            f"Run `ollama pull {model_name}` in your terminal and try again.",
        )

    return True, "Ollama is ready."


def get_llm(
    model_name: str = DEFAULT_LLM_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
) -> ChatOllama:
    """Create a CPU-friendly ChatOllama instance."""
    return ChatOllama(
        model=model_name,
        base_url=base_url,
        temperature=0.1,
        num_ctx=2048,
    )


def _format_context(chunks: list[Document]) -> str:
    """Format retrieved chunks with source filename and page number."""
    formatted_parts: list[str] = []
    for idx, doc in enumerate(chunks, start=1):
        source = doc.metadata.get("source", "Unknown PDF")
        page = doc.metadata.get("page", "?")
        formatted_parts.append(
            f"[Excerpt {idx} | File: {source} | Page: {page}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted_parts)


def _extract_citations(chunks: list[Document]) -> list[SourceCitation]:
    """Extract deduplicated (filename, page) citations preserving retrieval order."""
    seen: set[tuple[str, int]] = set()
    citations: list[SourceCitation] = []
    for doc in chunks:
        filename = str(doc.metadata.get("source", "Unknown PDF"))
        raw_page = doc.metadata.get("page", 0)
        try:
            page = int(raw_page)
        except (TypeError, ValueError):
            page = 0

        key = (filename, page)
        if key not in seen:
            seen.add(key)
            citations.append(SourceCitation(filename=filename, page=page))
    return citations


def answer_question(
    question: str,
    vector_store: Chroma,
    model_name: str = DEFAULT_LLM_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    top_k: int = 4,
) -> RAGResponse:
    """Retrieve relevant chunks and generate a grounded answer via Ollama."""
    cleaned_question = question.strip()
    if not cleaned_question:
        return RAGResponse(
            answer="Please enter a question.",
            sources=[],
            context_found=False,
        )

    chunks = search_similar_chunks(vector_store, cleaned_question, k=top_k)
    if not chunks:
        return RAGResponse(
            answer="I could not find any relevant information in the uploaded documents.",
            sources=[],
            context_found=False,
        )

    is_ready, status_message = check_ollama_status(base_url=base_url, model_name=model_name)
    if not is_ready:
        raise OllamaConnectionError(status_message)

    context_text = _format_context(chunks)
    citations = _extract_citations(chunks)

    user_prompt = (
        f"Document Excerpts:\n{context_text}\n\n"
        f"Question: {cleaned_question}\n\n"
        "Answer based only on the document excerpts above:"
    )

    try:
        llm = get_llm(model_name=model_name, base_url=base_url)
        response = llm.invoke(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        )
        answer_text = str(response.content).strip()
    except Exception as exc:
        raise OllamaConnectionError(
            f"Failed to generate a response from Ollama ({model_name}): {exc}"
        ) from exc

    if not answer_text:
        answer_text = "I could not find this information in the uploaded documents."

    return RAGResponse(
        answer=answer_text,
        sources=citations,
        context_found=True,
    )
