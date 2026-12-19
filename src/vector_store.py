"""Persistent local ChromaDB vector store for DocScanner."""

from __future__ import annotations

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

DEFAULT_PERSIST_DIR = Path("data/chroma_db")
DEFAULT_COLLECTION_NAME = "docscanner_documents"


def get_vector_store(
    embedding_function: Embeddings,
    persist_directory: Path | str = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Chroma:
    """Initialize or load the persistent local Chroma vector store."""
    persist_path = Path(persist_directory)
    persist_path.mkdir(parents=True, exist_ok=True)

    return Chroma(
        collection_name=collection_name,
        embedding_function=embedding_function,
        persist_directory=str(persist_path),
    )


def get_indexed_documents(vector_store: Chroma) -> dict[str, str]:
    """Return a mapping of {filename: file_hash} for all indexed documents."""
    try:
        collection_data = vector_store._collection.get(include=["metadatas"])
    except Exception:
        return {}

    indexed: dict[str, str] = {}
    metadatas = collection_data.get("metadatas") or []
    for meta in metadatas:
        if not isinstance(meta, dict):
            continue
        source = meta.get("source")
        if source:
            indexed[str(source)] = str(meta.get("file_hash", ""))
    return indexed


def is_document_indexed(
    vector_store: Chroma,
    filename: str,
    file_hash: str | None = None,
) -> bool:
    """Check whether a document with the same filename or hash is already stored."""
    indexed = get_indexed_documents(vector_store)
    if filename in indexed:
        if file_hash is None or indexed[filename] == file_hash:
            return True
    if file_hash and file_hash in indexed.values():
        return True
    return False


def add_documents_to_store(vector_store: Chroma, chunks: list[Document]) -> int:
    """Add document chunks to ChromaDB in small batches to keep RAM usage low."""
    if not chunks:
        return 0

    batch_size = 64
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vector_store.add_documents(batch)

    return len(chunks)


def search_similar_chunks(
    vector_store: Chroma,
    query: str,
    k: int = 4,
) -> list[Document]:
    """Retrieve the top-k most relevant chunks for a user query."""
    if not query.strip():
        return []
    return vector_store.similarity_search(query, k=k)
