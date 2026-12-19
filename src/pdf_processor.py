"""PDF text extraction and chunking utilities for DocScanner."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import BinaryIO

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be processed cleanly."""


def compute_file_hash(file_path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def save_uploaded_file(uploaded_file: BinaryIO, filename: str, upload_dir: Path) -> Path:
    """Save an uploaded file-like object to disk without loading all files at once."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    destination = upload_dir / safe_name

    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    with destination.open("wb") as out_file:
        while True:
            chunk = uploaded_file.read(65536)
            if not chunk:
                break
            out_file.write(chunk)

    return destination


def extract_text_from_pdf(file_path: Path, file_hash: str | None = None) -> list[Document]:
    """Extract text page by page from a PDF file and preserve metadata.

    Args:
        file_path: Path to the PDF file on disk.
        file_hash: Optional SHA-256 hash of the file for deduplication.

    Returns:
        A list of LangChain Document objects, one per non-empty page.

    Raises:
        PDFProcessingError: If the file is empty, encrypted, corrupted, or scanned.
    """
    if not file_path.exists() or file_path.stat().st_size == 0:
        raise PDFProcessingError(f"'{file_path.name}' is empty (0 bytes).")

    try:
        reader = PdfReader(str(file_path))
    except PdfReadError as exc:
        raise PDFProcessingError(
            f"'{file_path.name}' appears to be corrupted or not a valid PDF."
        ) from exc
    except Exception as exc:
        raise PDFProcessingError(
            f"Failed to open '{file_path.name}': {exc}"
        ) from exc

    if reader.is_encrypted:
        try:
            decrypt_result = reader.decrypt("")
            if decrypt_result == 0:
                raise PDFProcessingError(
                    f"'{file_path.name}' is encrypted and requires a password."
                )
        except PDFProcessingError:
            raise
        except Exception as exc:
            raise PDFProcessingError(
                f"'{file_path.name}' is encrypted and cannot be decrypted."
            ) from exc

    num_pages = len(reader.pages)
    if num_pages == 0:
        raise PDFProcessingError(f"'{file_path.name}' contains no pages.")

    doc_hash = file_hash or compute_file_hash(file_path)
    documents: list[Document] = []

    for page_index, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""

        cleaned = text.strip()
        if cleaned:
            documents.append(
                Document(
                    page_content=cleaned,
                    metadata={
                        "source": file_path.name,
                        "page": page_index,
                        "file_hash": doc_hash,
                    },
                )
            )

    if not documents:
        raise PDFProcessingError(
            f"'{file_path.name}' contains no selectable text. "
            "It appears to be a scanned or image-based PDF; "
            "OCR is not supported in this initial version."
        )

    return documents


def split_documents(
    documents: list[Document],
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> list[Document]:
    """Split page-level Documents into smaller overlapping chunks."""
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def process_pdf(
    file_path: Path,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
    file_hash: str | None = None,
) -> list[Document]:
    """Extract text from a PDF and split it into chunks with metadata."""
    page_docs = extract_text_from_pdf(file_path, file_hash=file_hash)
    return split_documents(page_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
