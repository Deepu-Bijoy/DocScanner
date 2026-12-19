# DocScanner – Fully Local AI Document Assistant

DocScanner is a 100% local, privacy-preserving PDF Question-Answering assistant powered by Retrieval-Augmented Generation (RAG). It runs entirely on your Windows laptop using CPU inference—no OpenAI, OpenRouter, Gemini, or external API keys required.

## Features

- **100% Local & Private**: All PDF parsing, embeddings, vector storage, and LLM inference happen locally on your machine.
- **Multi-PDF Support**: Upload one or multiple PDFs and ask questions across all of them.
- **Source Citations**: Every answer includes the exact source PDF filename and page number(s).
- **Grounded Answers**: Explicitly informs you when information is not found in the uploaded documents instead of guessing.
- **Persistent Knowledge Base**: Processed documents are stored in a local ChromaDB database and persist across app restarts, with automatic duplicate detection.
- **8 GB RAM Optimized**: Uses `qwen2.5:1.5b` via Ollama, `all-MiniLM-L6-v2` on CPU, and cached model loading.

## Technologies

- **Python 3.11**
- **Streamlit** – Clean, minimal web interface
- **Ollama (`qwen2.5:1.5b`)** – Local LLM runtime and language model
- **LangChain** – RAG orchestration (`langchain`, `langchain-ollama`, `langchain-huggingface`, `langchain-chroma`, `langchain-text-splitters`)
- **PyPDF** – Page-by-page PDF text extraction
- **Hugging Face Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`)** – Local CPU embeddings
- **ChromaDB** – Local persistent vector database

## RAG Architecture

1. **Upload**: User uploads one or more PDF files via Streamlit.
2. **Extract**: `pypdf` extracts text page by page while preserving `source` (filename) and `page` metadata.
3. **Chunk**: `RecursiveCharacterTextSplitter` splits pages into overlapping chunks (700 chars, 100 overlap).
4. **Embed**: `sentence-transformers/all-MiniLM-L6-v2` generates local embeddings on CPU.
5. **Store**: Embeddings and metadata are persisted in `data/chroma_db/`.
6. **Retrieve**: User questions are embedded and matched against ChromaDB (top 4 chunks).
7. **Generate**: Retrieved context and the question are sent to `qwen2.5:1.5b` on `localhost:11434` via `ChatOllama`, returning a grounded answer with filename and page citations.

## Project Folder Structure

```text
DocScanner/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── pdf_processor.py
│   ├── embeddings.py
│   ├── vector_store.py
│   └── rag_pipeline.py
│
├── data/
│   ├── uploads/
│   └── chroma_db/
│
└── .streamlit/
    └── config.toml
```

## Setup & Installation (Windows 11)

### 1. Install Ollama

Download and install Ollama for Windows from [https://ollama.com/download](https://ollama.com/download), or install via `winget`:

```powershell
winget install Ollama.Ollama
```

### 2. Download the Local LLM

Pull the `qwen2.5:1.5b` model:

```powershell
ollama pull qwen2.5:1.5b
```

Ensure Ollama is running (it usually runs automatically in the system tray, or start it manually with `ollama serve`).

### 3. Set Up Python 3.11 Virtual Environment

Open PowerShell inside the `DocScanner` folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 4. Install Python Dependencies

```powershell
pip install -r requirements.txt
```

### 5. Run DocScanner

```powershell
streamlit run app.py
```

Then open the local URL shown in the terminal (usually `http://localhost:8501`).

## Troubleshooting

- **Ollama connection error**: Make sure Ollama is running. Run `ollama serve` in a separate terminal or launch the Ollama desktop app.
- **Model not found**: Run `ollama pull qwen2.5:1.5b` and verify with `ollama list`.
- **Scanned PDFs**: DocScanner extracts selectable text from PDFs. Image-only/scanned PDFs without embedded text are detected and reported as unsupported (OCR is not included in this version).
- **Slow first response**: The first run downloads `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) and loads `qwen2.5:1.5b` into RAM. Subsequent queries are faster.
