# Doc Assistant

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-336791)](https://github.com/pgvector/pgvector)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)](https://docs.docker.com/compose/)

> 🇧🇷 [Leia em português](README.pt-BR.md)

A document Q&A assistant built step by step, 100% local and free — no paid
APIs, no data leaving the machine. **Phase 1** was semantic search;
**phase 2 (current)** adds a local LLM via Ollama that answers questions
using the retrieved chunks, citing the source documents (classic RAG).
Documents are split into chunks, each chunk is turned into an embedding
vector, and search finds the chunks whose meaning is closest to the query.

It uses the stack I worked with as a research fellow at **LNCC** (Brazil's
National Laboratory for Scientific Computing): **Python, Docker and
PostgreSQL** — now applied to AI.

## How it works

```
POST /documents ──> chunker ──> embedder ──> PostgreSQL + pgvector
                                                  │
GET /search?q=... ──> embedder ──> cosine search in SQL ──> top-k chunks
                                                  │
POST /ask ──> embedder ──> top-k chunks ──> Ollama (local LLM)
                                            ──> answer + citations [1][2]
```

- **Chunking** — overlapping word windows (120 words, 20 of overlap), so
  ideas crossing a boundary are not lost.
- **Embeddings** — `paraphrase-multilingual-MiniLM-L12-v2` via
  sentence-transformers: a small model that runs locally and understands
  Portuguese and English. It sits behind an `Embedder` interface, so tests
  use a deterministic fake and never download a model.
- **Storage & search** — PostgreSQL with the pgvector extension. Search is
  cosine similarity computed in SQL (`1 - (embedding <=> query)`).
- **Generation (phase 2)** — `POST /ask` retrieves the top-k chunks and
  sends them, numbered, to a local [Ollama](https://ollama.com) model
  (`qwen2.5:1.5b` by default, ~1 GB) with instructions to answer only
  from those chunks and cite them as [1], [2]. The response returns the
  answer plus the citations (document, chunk text, score). No documents
  ingested → a plain "not found", without calling the model. Ollama
  down → HTTP 503 with a clear message. The LLM sits behind an `LLM`
  interface, so tests use a fake and never need Ollama running.

## How to run

Requirements: Docker with the Compose plugin.

```bash
docker compose up --build        # or: make up
```

The first start downloads the embedding model (~470 MB) into a Docker
volume; after that it is cached. Then pull the local LLM once (also
cached in a volume afterwards):

```bash
docker compose exec ollama ollama pull qwen2.5:1.5b
```

Then open the API docs at http://localhost:8000/docs

Ingest a document:

```bash
curl -X POST http://localhost:8000/documents \
  -H "Content-Type: application/json" \
  -d '{"title": "Manual", "text": "O cachorro e o gato dormem no sofá..."}'
# 201 Created
# {"document_id": "...", "title": "Manual", "chunks": 1}
```

Search by meaning, not keywords:

```bash
curl "http://localhost:8000/search?q=animais+de+estimação&k=5"
# {"query": "...", "results": [{"title": "Manual", "text": "...", "score": 0.71}]}
```

Ask a question (the answer cites the source chunks):

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Onde dormem o cachorro e o gato?", "k": 5}'
# {"question": "...", "answer": "No sofá [1].",
#  "citations": [{"source": 1, "title": "Manual", "text": "...", "score": 0.71}]}
```

Stop everything with `docker compose down` (or `make down`). Add `-v` to
also delete the stored documents and the model caches.

## Tests

Tests use a fake embedder, a fake LLM and an in-memory repository, so they run anywhere
with no infrastructure and no model download:

```bash
pip install -r requirements-dev.txt
python -m pytest          # or: make test
```

## Project structure

```
doc-assistant/
├── app/
│   ├── main.py          # FastAPI routes (documents, search, ask, health)
│   ├── llm.py           # LLM interface + Ollama client + fake
│   ├── chunking.py      # overlapping word-based chunker
│   ├── embeddings.py    # Embedder interface + real/fake implementations
│   ├── repository.py    # pgvector repository + in-memory fake
│   └── models.py        # request/response schemas
├── tests/               # pytest suite (fakes only, no infra)
├── docker-compose.yml   # api + postgres/pgvector + ollama
├── Dockerfile           # non-root image
└── requirements*.txt    # runtime deps / test-only deps
```

## Roadmap

- **Phase 1** — semantic search over ingested documents. ✅
- **Phase 2 (this)** — a local LLM via [Ollama](https://ollama.com)
  answers questions using the retrieved chunks, citing the source
  document (classic RAG). Still fully local and free. ✅
- **Phase 3** — PDF upload with text extraction, plus a small web UI.

## About the author

**Lucas Fernandes Calheiros** — Computer Engineering graduate from
Universidade Católica de Petrópolis (UCP). As a scientific-initiation
research fellow at **LNCC** (2020–2022), I worked with Python,
microservices, Docker, Kubernetes, Kafka, PostgreSQL containers and
monitoring with Grafana. Fluent English. This is a portfolio/learning
project, built while studying applied AI.

- LinkedIn: https://www.linkedin.com/in/calheiroslf
