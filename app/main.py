"""doc-assistant API — phase 1: semantic search over documents.

POST /documents  ingest a document (chunk + embed + store)
GET  /search     find the chunks most similar to a query
GET  /health     liveness check

Phase 2 will add a local LLM (Ollama) that answers questions using the
chunks found here, with citations. Everything runs locally and free.
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query

from app.chunking import chunk_text
from app.embeddings import Embedder, SentenceTransformerEmbedder
from app.models import DocumentIn, DocumentOut, SearchHit, SearchOut
from app.repository import PostgresRepository, Repository

EMBEDDING_DIMENSION = 384  # paraphrase-multilingual-MiniLM-L12-v2 output size


def create_app(
    embedder: Embedder | None = None,
    repository: Repository | None = None,
) -> FastAPI:
    """Build the app; tests inject a fake embedder and in-memory repo."""
    if embedder is None:
        embedder = SentenceTransformerEmbedder(
            model_name=os.getenv(
                "EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"
            ),
            dimension=EMBEDDING_DIMENSION,
        )
    if repository is None:
        repository = PostgresRepository(
            database_url=os.getenv(
                "DATABASE_URL",
                "postgresql://docassistant:docassistant@localhost:5432/docassistant",
            ),
            dimension=EMBEDDING_DIMENSION,
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ensure_schema = getattr(repository, "ensure_schema", None)
        if ensure_schema is not None:
            ensure_schema()
        yield

    app = FastAPI(
        title="doc-assistant",
        description="Semantic search over documents (RAG phase 1).",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/documents", response_model=DocumentOut, status_code=201)
    def add_document(document: DocumentIn) -> DocumentOut:
        chunks = chunk_text(document.text)
        embeddings = embedder.embed(chunks)
        document_id = repository.add_document(document.title, chunks, embeddings)
        return DocumentOut(
            document_id=document_id, title=document.title, chunks=len(chunks)
        )

    @app.get("/search", response_model=SearchOut)
    def search(
        q: str = Query(min_length=1, description="Search query"),
        k: int = Query(default=5, ge=1, le=20, description="How many chunks"),
    ) -> SearchOut:
        query_embedding = embedder.embed([q])[0]
        results = repository.search(query_embedding, k)
        return SearchOut(
            query=q,
            results=[
                SearchHit(
                    chunk_id=result.chunk_id,
                    document_id=result.document_id,
                    title=result.title,
                    text=result.text,
                    score=result.score,
                )
                for result in results
            ],
        )

    return app


app = create_app()
