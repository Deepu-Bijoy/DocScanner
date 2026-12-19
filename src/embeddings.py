"""Local CPU-optimized embedding model loader for DocScanner."""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_model_cache_dir() -> str | None:
    """Return a persistent user-writable directory for Hugging Face model weights."""
    env_dir = os.environ.get("DOCSCANNER_MODEL_DIR")
    if env_dir:
        path = Path(env_dir)
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    if getattr(sys, "frozen", False):
        local_app_data = Path(os.environ.get("LOCALAPPDATA", Path.home()))
        path = local_app_data / "DocScanner" / "models"
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    return None


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """Load and cache the Hugging Face embedding model on CPU.

    Caching prevents reloading the model into RAM on every Streamlit rerun.
    """
    cache_dir = get_model_cache_dir()
    kwargs = {
        "model_name": model_name,
        "model_kwargs": {"device": "cpu"},
        "encode_kwargs": {
            "normalize_embeddings": True,
            "batch_size": 16,
        },
    }
    if cache_dir:
        kwargs["cache_folder"] = cache_dir

    return HuggingFaceEmbeddings(**kwargs)
