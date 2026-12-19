"""DocScanner - Fully Local AI Document Assistant."""

from __future__ import annotations

import os
import traceback
from pathlib import Path

import streamlit as st

from src.embeddings import get_embedding_model
from src.pdf_processor import (
    PDFProcessingError,
    compute_file_hash,
    process_pdf,
    save_uploaded_file,
)
from src.rag_pipeline import OllamaConnectionError, answer_question
from src.vector_store import (
    add_documents_to_store,
    get_indexed_documents,
    get_vector_store,
    is_document_indexed,
)

DATA_ROOT = Path(os.environ.get("DOCSCANNER_DATA_DIR", "data"))
UPLOAD_DIR = DATA_ROOT / "uploads"
CHROMA_DIR = DATA_ROOT / "chroma_db"

st.set_page_config(
    page_title="DocScanner",
    page_icon="📄",
    layout="centered",
)

# Minimal, clean styling: white background, subtle blue accents, clean typography.
st.markdown(
    """
    <style>
        .stApp {
            background-color: #FFFFFF;
            color: #1E293B;
        }
        .docscanner-title {
            font-size: 2rem;
            font-weight: 700;
            color: #1E3A8A;
            margin-bottom: 0.15rem;
        }
        .docscanner-subtitle {
            font-size: 1rem;
            color: #475569;
            margin-bottom: 1.5rem;
        }
        .source-badge {
            display: inline-block;
            background-color: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
            border-radius: 4px;
            padding: 0.15rem 0.5rem;
            font-size: 0.82rem;
            margin-right: 0.4rem;
            margin-top: 0.25rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_vector_store():
    """Load and cache the local embedding model and persistent ChromaDB store."""
    embeddings = get_embedding_model()
    return get_vector_store(embedding_function=embeddings, persist_directory=CHROMA_DIR)


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


def main() -> None:
    """Render the DocScanner Streamlit application."""
    init_session_state()

    st.markdown('<div class="docscanner-title">DocScanner</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="docscanner-subtitle">AI-Powered Document Assistant</div>',
        unsafe_allow_html=True,
    )

    try:
        vector_store = load_vector_store()
    except Exception as exc:
        log_dir = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "DocScanner" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "docscanner.log"
        with log_file.open("a", encoding="utf-8") as handle:
            handle.write("\n=== Initialization Error ===\n")
            handle.write(traceback.format_exc())
        st.error(
            f"Failed to initialize local embedding model or vector database: {exc}\n\n"
            f"Full traceback saved to: {log_file}"
        )
        st.stop()

    indexed_docs = get_indexed_documents(vector_store)

    # ------------------------------------------------------------------
    # Section 1: PDF Upload
    # ------------------------------------------------------------------
    st.header("PDF Upload")

    uploaded_files = st.file_uploader(
        "Upload one or more PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        st.write("**Selected files:**")
        for uploaded_file in uploaded_files:
            st.write(f"- {uploaded_file.name}")

    process_clicked = st.button("Process Documents", type="primary")

    if process_clicked:
        if not uploaded_files:
            st.warning("Please upload at least one PDF file before processing.")
        else:
            newly_processed = 0
            skipped_duplicates = 0
            errors: list[str] = []

            with st.spinner("Processing PDF documents..."):
                for uploaded_file in uploaded_files:
                    try:
                        saved_path = save_uploaded_file(
                            uploaded_file, uploaded_file.name, UPLOAD_DIR
                        )
                        file_hash = compute_file_hash(saved_path)

                        if is_document_indexed(
                            vector_store, uploaded_file.name, file_hash=file_hash
                        ):
                            skipped_duplicates += 1
                            continue

                        chunks = process_pdf(saved_path, file_hash=file_hash)
                        add_documents_to_store(vector_store, chunks)
                        newly_processed += 1
                    except PDFProcessingError as exc:
                        errors.append(str(exc))
                    except Exception as exc:
                        errors.append(
                            f"Unexpected error processing '{uploaded_file.name}': {exc}"
                        )

            indexed_docs = get_indexed_documents(vector_store)

            if newly_processed > 0:
                st.success(f"Processed {newly_processed} new document(s) successfully.")
            if skipped_duplicates > 0:
                st.info(
                    f"Skipped {skipped_duplicates} already-processed document(s) to avoid duplicates."
                )
            for err in errors:
                st.error(err)

    st.caption(f"Processed documents in knowledge base: **{len(indexed_docs)}**")

    st.divider()

    # ------------------------------------------------------------------
    # Section 2: Chat with Documents
    # ------------------------------------------------------------------
    st.header("Chat with Documents")

    with st.form(key="chat_form", clear_on_submit=True):
        question = st.text_input(
            "Ask a question about your uploaded documents",
            placeholder="e.g., What are the key findings in the report?",
        )
        send_clicked = st.form_submit_button("Send", type="primary")

    if send_clicked:
        if not question.strip():
            st.warning("Please enter a question.")
        elif not indexed_docs:
            st.warning("Please upload and process at least one PDF document first.")
        else:
            with st.spinner("Generating answer..."):
                try:
                    rag_response = answer_question(
                        question=question,
                        vector_store=vector_store,
                    )
                    missing_phrase = "could not find this information"
                    show_sources = (
                        rag_response.context_found
                        and missing_phrase not in rag_response.answer.lower()
                    )
                    sources = (
                        [
                            {"filename": src.filename, "page": src.page}
                            for src in rag_response.sources
                        ]
                        if show_sources
                        else []
                    )
                    st.session_state.chat_history.append(
                        {
                            "question": question.strip(),
                            "answer": rag_response.answer,
                            "sources": sources,
                        }
                    )
                except OllamaConnectionError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"An error occurred while generating the answer: {exc}")

    if st.session_state.chat_history:
        for entry in reversed(st.session_state.chat_history):
            st.markdown(f"**You:** {entry['question']}")
            st.markdown(f"**DocScanner:** {entry['answer']}")
            if entry["sources"]:
                badges = "".join(
                    f'<span class="source-badge">{src["filename"]} — Page {src["page"]}</span>'
                    for src in entry["sources"]
                )
                st.markdown(f"<div><strong>Sources:</strong> {badges}</div>", unsafe_allow_html=True)
            st.markdown("---")


if __name__ == "__main__":
    main()
