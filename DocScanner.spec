# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec file for building dist/DocScanner.exe."""

from PyInstaller.utils.hooks import (
    collect_all,
    collect_data_files,
    collect_submodules,
    copy_metadata,
)

datas = [
    ("app.py", "."),
    ("src", "src"),
    (".streamlit/config.toml", ".streamlit"),
    ("assets/docscanner.ico", "assets"),
]
binaries = []
hiddenimports = [
    "src",
    "src.pdf_processor",
    "src.embeddings",
    "src.vector_store",
    "src.rag_pipeline",
    "streamlit.web.cli",
    "streamlit.runtime.scriptrunner.magic_funcs",
    "langchain_ollama",
    "langchain_huggingface",
    "langchain_chroma",
    "langchain_community",
    "langchain_text_splitters",
    "pypdf",
    "sentence_transformers",
    "transformers",
    "tokenizers",
    "huggingface_hub",
    "kernels",
    "chromadb",
    "chromadb.telemetry.product.posthog",
    "onnxruntime",
    "webview",
    "pythonnet",
    "clr_loader",
]

for pkg in (
    "streamlit",
    "chromadb",
    "webview",
    "sentence_transformers",
    "kernels",
    "onnxruntime",
    "tokenizers",
    "huggingface_hub",
    "langchain_huggingface",
    "transformers",
):
    pkg_datas, pkg_bins, pkg_hidden = collect_all(pkg)
    datas += pkg_datas
    binaries += pkg_bins
    hiddenimports += pkg_hidden

for meta_pkg in (
    "streamlit",
    "chromadb",
    "sentence-transformers",
    "transformers",
    "tokenizers",
    "huggingface-hub",
    "kernels",
    "onnxruntime",
    "langchain",
    "langchain-core",
    "langchain-ollama",
    "langchain-huggingface",
    "langchain-chroma",
    "pypdf",
    "tqdm",
    "regex",
    "requests",
    "packaging",
    "filelock",
    "numpy",
):
    try:
        datas += copy_metadata(meta_pkg)
    except Exception:
        pass

hiddenimports += collect_submodules("chromadb")

a = Analysis(
    ["launcher.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["matplotlib", "tkinter", "IPython", "jupyter"],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="DocScanner",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon="assets/docscanner.ico",
)
