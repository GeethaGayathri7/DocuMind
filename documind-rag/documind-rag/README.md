# DocuMind RAG — Chat with Your Documents

A portfolio-ready Retrieval-Augmented Generation (RAG) application. Upload PDF, DOCX, and TXT files, index their content, and ask questions grounded in the retrieved passages.

## Features

- PDF, DOCX, and TXT ingestion
- Text cleaning, configurable chunking, and overlapping chunks
- Local semantic embeddings with `sentence-transformers`
- Persistent vector storage with ChromaDB
- Similarity retrieval with source metadata
- Gemini-powered answers with source citations
- Streamlit chat interface and document management
- Retrieval-only mode when no Gemini API key is configured
- Basic automated tests for chunking and prompt construction

## Architecture

```text
              ┌──────────────────────┐
              │    Streamlit UI      │
              │ upload / chat / docs │
              └──────────┬───────────┘
                         │
              ┌──────────▼───────────┐
              │    RAG Pipeline      │
              │ ingest / retrieve /  │
              │ answer / cite        │
              └──────┬─────────┬─────┘
                     │         │
          ┌──────────▼───┐  ┌──▼────────────────┐
          │ Document     │  │ Gemini API        │
          │ loaders      │  │ answer generation │
          └──────┬───────┘  └───────────────────┘
                 │
          ┌──────▼────────┐
          │ Chunking      │
          └──────┬────────┘
                 │
          ┌──────▼─────────────┐
          │ SentenceTransformers│
          │ local embeddings   │
          └──────┬─────────────┘
                 │
          ┌──────▼─────────────┐
          │ ChromaDB           │
          │ persistent vectors │
          └────────────────────┘
```

## Tech stack

- Python 3.10+
- Streamlit
- ChromaDB
- Sentence Transformers (`all-MiniLM-L6-v2`)
- Google Gemini API (optional, for generated answers)
- PyPDF, python-docx, pytest

## 1. Requirements

Install Python 3.10 or later. On Windows, use PowerShell.

## 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first run downloads the embedding model. It may take a little time and requires internet access once. After it is cached, embeddings run locally.

## 4. Configure Gemini (recommended)

Copy `.env.example` to `.env` and add your Gemini API key:

```powershell
Copy-Item .env.example .env
```

Get a key from Google AI Studio: https://aistudio.google.com/app/apikey

Set:

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

Never commit `.env` or publish your API key. Without a key, the app still indexes documents and displays retrieved passages, but it will not generate an LLM answer.

## 5. Run the app

```powershell
streamlit run app.py
```

Open the local URL shown in the terminal (usually http://localhost:8501).

## 6. Run tests

```powershell
pytest -q
```

## How to use

1. Open the app.
2. Upload one or more PDF, DOCX, or TXT files in the sidebar.
3. Click **Index uploaded documents**.
4. Ask a question in the chat.
5. Expand **Retrieved sources** under an answer to inspect the evidence.
6. Use **Clear knowledge base** to remove the current collection and start fresh.

## Project structure

```text
documind-rag/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── src/
│   └── documind/
│       ├── __init__.py
│       ├── config.py
│       ├── loaders.py
│       ├── chunking.py
│       ├── vector_store.py
│       ├── prompts.py
│       └── rag_pipeline.py
└── tests/
    ├── test_chunking.py
    └── test_prompts.py
```

## RAG workflow

1. **Load:** Extract text and page metadata from supported files.
2. **Split:** Divide text into overlapping chunks to preserve context.
3. **Embed:** Convert each chunk into a dense vector using a local embedding model.
4. **Store:** Persist vectors and metadata in ChromaDB.
5. **Retrieve:** Embed the user's question and retrieve the most relevant chunks.
6. **Generate:** Send the question and retrieved context to Gemini.
7. **Cite:** Display source filenames and page numbers for retrieved evidence.

## Resume description (use only after you understand and test the implementation)

**DocuMind — Document Question Answering with RAG**
- Built a document-grounded question-answering application using Python, Streamlit, Sentence Transformers, and ChromaDB.
- Implemented PDF/DOCX/TXT ingestion, overlapping text chunking, semantic vector search, persistent indexing, and source-aware retrieval.
- Integrated Gemini for context-grounded response generation with retrieved-source visibility and a retrieval-only fallback.

Add measurable results only after benchmarking your own documents (for example, indexing time or retrieval quality). Do not invent metrics.

## Notes and limitations

- Scanned/image-only PDFs need OCR; this starter project extracts selectable PDF text.
- The embedding model is downloaded locally the first time and may need internet access.
- Gemini usage is subject to Google's current API availability, quotas, and terms.
- Retrieval quality depends on document quality, chunk size, overlap, and the embedding model.
- This is a learning/portfolio project, not a production system with authentication, tenant isolation, or enterprise-grade access controls.
