"""doc-assistant API — semantic search + local-LLM answers (RAG).

POST /documents  ingest a document (chunk + embed + store)
GET  /search     find the chunks most similar to a query
POST /ask        answer a question from the retrieved chunks, citing
                 the source documents (phase 2, local Ollama)
GET  /health     liveness check

Everything runs locally and free: embeddings via sentence-transformers,
generation via Ollama. No paid APIs, no data leaves the machine.
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query

from app.chunking import chunk_text
from app.embeddings import Embedder, SentenceTransformerEmbedder
from app.llm import LLM, LLMUnavailable, OllamaLLM, build_prompt
from app.models import (
    AskIn,
    AskOut,
    Citation,
    DocumentIn,
    DocumentOut,
    SearchHit,
    SearchOut,
)
from app.repository import PostgresRepository, Repository

EMBEDDING_DIMENSION = 384  # paraphrase-multilingual-MiniLM-L12-v2 output size


def create_app(
    embedder: Embedder | None = None,
    repository: Repository | None = None,
    llm: LLM | None = None,
) -> FastAPI:
    """Build the app; tests inject fakes (embedder, repo and LLM)."""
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

    if llm is None:
        llm = OllamaLLM(
            base_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
            model=os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b"),
        )

    app = FastAPI(
        title="doc-assistant",
        description="Semantic search + local-LLM answers with citations (RAG).",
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

    @app.post("/ask", response_model=AskOut)
    def ask(payload: AskIn) -> AskOut:
        query_embedding = embedder.embed([payload.question])[0]
        results = repository.search(query_embedding, payload.k)
        if not results:
            return AskOut(
                question=payload.question,
                answer="Não encontrei nenhum documento para responder isso.",
                citations=[],
            )
        prompt = build_prompt(
            payload.question, [(result.title, result.text) for result in results]
        )
        try:
            answer = llm.generate(prompt)
        except LLMUnavailable as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        return AskOut(
            question=payload.question,
            answer=answer,
            citations=[
                Citation(
                    source=index,
                    document_id=result.document_id,
                    title=result.title,
                    text=result.text,
                    score=result.score,
                )
                for index, result in enumerate(results, start=1)
            ],
        )

    return app


app = create_app()
