# PDF RAG Assistant

Ask questions about your documents in plain language and get answers
with page citations. Upload a PDF (or `.txt` / `.md`), ask
*"How many annual leave days do employees get?"*, and the app finds the
relevant passages and answers from them — instead of you scrolling
through forty pages.

This is a small, complete implementation of the RAG
(retrieval-augmented generation) pattern, written to be read: the
chunking and the TF-IDF retrieval are implemented from scratch in
plain Python, with no vector database and no required API key.

## Features

- **Upload PDF / TXT / MD** (up to 10 MB) — text is extracted per page
  with `pypdf`, so every chunk knows its source page.
- **Chunking with overlap** — documents are split into ~800-character
  passages; the tail of each chunk repeats into the next so sentences
  on a boundary are never lost.
- **TF-IDF retrieval from scratch** — tokenisation, stopword removal,
  smoothed IDF, cosine similarity. No scikit-learn, no embeddings API.
- **Cited answers** — every answer lists its sources: document name,
  page number, relevance score and the passage snippet.
- **Works with no API key** — by default the answer is *extractive*:
  the best-matching sentences from the document itself. If
  `OPENAI_API_KEY` is set, an OpenAI-compatible chat model rewrites
  the retrieved passages into a fluent answer with `[page N]`
  citations. If that call fails for any reason, the app silently
  falls back to the extractive answer.
- **Ask across documents** — upload several files and one question
  searches all of them, merging results by score.
- **Honest "not found"** — if nothing in the documents matches, the
  app says so instead of inventing an answer.
- Simple web UI (plain HTML/CSS/JS) plus a JSON API.
- 17 unit/API tests covering chunking, retrieval and the HTTP layer.

Documents are kept **in memory only** — restarting the server clears
them. That keeps the demo private and dependency-free; a production
version would persist chunks in a database (see *Roadmap*).

## Tech stack

- Python 3.11+, FastAPI, Pydantic, pypdf, Uvicorn
- Vanilla HTML/CSS/JavaScript frontend (no build step)
- Optional: any OpenAI-compatible chat API

## Setup

```bash
git clone https://github.com/aqibaslam301-max/pdf-rag-assistant.git
cd pdf-rag-assistant
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000, upload a document and ask a question.
No document handy? Use `sample_data/company-handbook.txt` and try:

- *How many annual leave days do employees get?*
- *Can I work from home, and how often?*
- *What is the notice period after probation?*
- *What is the stock option policy?* (not in the document — watch it
  admit that instead of guessing)

### Optional LLM answers

```bash
cp .env.example .env   # then fill in OPENAI_API_KEY
export OPENAI_API_KEY=your-key-here
uvicorn app.main:app --reload
```

`GET /api/health` reports whether the LLM layer is enabled. The key is
read from the environment only and is never committed to the repo.

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Status, document count, LLM on/off |
| `POST` | `/api/documents` | Upload a PDF/TXT/MD file (multipart) |
| `GET` | `/api/documents` | List indexed documents |
| `DELETE` | `/api/documents/{id}` | Remove a document |
| `POST` | `/api/ask` | `{"question": "...", "document_id": null, "top_k": 4}` |

Interactive API docs are at http://127.0.0.1:8000/docs.

## How it works

```
upload ──► extract text per page (pypdf)
       ──► split into overlapping chunks, tagged with page numbers
       ──► build a TF-IDF index over the chunks

question ──► TF-IDF vector ──► cosine similarity vs every chunk
         ──► top-k passages ──► extractive answer (default)
                             └► or LLM answer grounded in the passages
         ──► answer + cited sources (document, page, score, snippet)
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Project structure

```
app/
  main.py        FastAPI endpoints, upload handling, in-memory store
  chunking.py    page text -> overlapping, page-tagged chunks
  retrieval.py   TF-IDF index, cosine search, extractive answers
  llm.py         optional OpenAI-compatible answer generation
static/          web UI (index.html, styles.css, app.js)
sample_data/     a sample handbook to try immediately
tests/           chunking, retrieval and API tests
```

## Roadmap

- Persist documents/chunks in SQLite instead of memory
- Embedding-based retrieval as an alternative to TF-IDF, with a
  comparison of answer quality
- OCR for scanned PDFs
- Streaming answers in the UI

## License

MIT — see [LICENSE](LICENSE).
