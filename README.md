# Agentic Document Intelligence System (ADIS)

ADIS is an enterprise multi-agent AI platform for document ingestion, classification, entity extraction, summarization, gap/inconsistency analysis, grounded hybrid RAG question answering, multi-document comparison, and downloadable PDF/DOCX/TXT reporting.

## Dual Runtime Structure

1. **Interactive Web Preview (Running in AI Studio Build)**
   - React 19 + Tailwind CSS v4 + Recharts + Lucide React + React Router frontend (`src/`).
   - Live Express + Vite server (`server.ts`) backed by **SQLite** (`node:sqlite`, `data/adis.sqlite`), **scrypt + HS256 JWT auth**, **7 specialized Gemini agents** (`server/agents/`), **real PDF/DOCX/XLSX/CSV/TXT/OCR extraction**, **hybrid vector/keyword RAG search**, and **real PDF/DOCX/TXT report exports**.

2. **Exportable Python FastAPI Backend (`backend/`)**
   - Ready-to-run **Python 3.12+ / FastAPI / SQLAlchemy / SQLite / LangGraph / ChromaDB / Google Gen AI SDK / ReportLab / python-docx / PyMuPDF / Tesseract OCR / pytest** backend mirroring every REST endpoint used by the React UI.

## Running the Python FastAPI Backend Locally (VS Code)

```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# Set GEMINI_API_KEY and JWT_SECRET in .env

# 4. Run the FastAPI server
uvicorn backend.main:app --reload --port 8000

# 5. Run Python tests
pytest backend/tests/
```

Interactive OpenAPI docs will be available at `http://localhost:8000/docs`.

## Architecture Overview

- `backend/main.py` — FastAPI entry point, CORS, routers, exception handling
- `backend/config.py` — Pydantic settings loaded from `.env`
- `backend/database.py` — SQLAlchemy ORM models for all 8 core tables + settings/analyses/history
- `backend/security.py` — Argon2 password hashing, JWT creation/verification, user isolation dependencies
- `backend/agents/` — Seven specialized agents coordinated by `orchestrator.py` (LangGraph `StateGraph`):
  1. `document_agent.py` — Extraction, cleaning, chunking, ChromaDB indexing
  2. `summary_agent.py` — Short, detailed, and executive summaries
  3. `classification_agent.py` — 8-category classification with confidence and explanation
  4. `extraction_agent.py` — Names, organizations, dates, amounts, addresses, emails, keywords
  5. `chatbot_agent.py` — ChromaDB RAG retrieval with source & page attribution
  6. `analysis_agent.py` — Findings, inconsistencies, missing info, multi-document comparison
  7. `report_agent.py` — ReportLab PDF, python-docx DOCX, and plain-text export
- `backend/services/` — Gemini client wrapper, PyMuPDF/python-docx/pandas/Tesseract extractors, ChromaDB vector store
- `backend/tests/test_api.py` — Automated pytest suite covering auth, document CRUD, and pure logic

## Security Controls

- Passwords hashed with Argon2 (Python backend) and salted scrypt (live server).
- API keys remain exclusively on the server via environment variables.
- Uploaded files are validated by extension/size, stored with UUID names, and confined to `uploads/`.
- All SQL queries are parameterized via SQLAlchemy ORM / prepared statements.
- Document content is wrapped as untrusted reference data to mitigate prompt injection.
