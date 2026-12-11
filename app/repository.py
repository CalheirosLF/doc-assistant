"""Storage layer: documents and their embedded chunks.

Two implementations of the same protocol:
- :class:`PostgresRepository` — PostgreSQL + pgvector, cosine search in SQL.
- :class:`InMemoryRepository` — plain Python, used by the tests.
"""

import math
import uuid
from dataclasses import dataclass
from typing import Protocol


@dataclass
class StoredChunk:
    chunk_id: str
    document_id: str
    title: str
    text: str
    embedding: list[float]


@dataclass
class SearchResult:
    chunk_id: str
    document_id: str
    title: str
    text: str
    score: float  # cosine similarity, higher is more similar


class Repository(Protocol):
    def add_document(
        self, title: str, chunks: list[str], embeddings: list[list[float]]
    ) -> str:
        """Store a document and its chunks; return the document id."""
        ...

    def search(self, query_embedding: list[float], k: int) -> list[SearchResult]:
        """Return the k most similar chunks to the query embedding."""
        ...


class InMemoryRepository:
    """In-memory repository with cosine similarity in pure Python."""

    def __init__(self) -> None:
        self._chunks: list[StoredChunk] = []

    def add_document(
        self, title: str, chunks: list[str], embeddings: list[list[float]]
    ) -> str:
        document_id = str(uuid.uuid4())
        for chunk, embedding in zip(chunks, embeddings):
            self._chunks.append(
                StoredChunk(
                    chunk_id=str(uuid.uuid4()),
                    document_id=document_id,
                    title=title,
                    text=chunk,
                    embedding=embedding,
                )
            )
        return document_id

    def search(self, query_embedding: list[float], k: int) -> list[SearchResult]:
        scored = [
            SearchResult(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                title=chunk.title,
                text=chunk.text,
                score=_cosine_similarity(query_embedding, chunk.embedding),
            )
            for chunk in self._chunks
        ]
        scored.sort(key=lambda result: result.score, reverse=True)
        return scored[:k]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class PostgresRepository:
    """PostgreSQL + pgvector repository.

    Embeddings live in a ``vector(dimension)`` column and search uses
    pgvector's cosine distance operator (``<=>``) directly in SQL:
    similarity = 1 - distance.
    """

    def __init__(self, database_url: str, dimension: int = 384) -> None:
        self.database_url = database_url
        self.dimension = dimension

    def _connect(self):
        import psycopg

        return psycopg.connect(self.database_url)

    def ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id UUID PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS chunks (
                    id UUID PRIMARY KEY,
                    document_id UUID NOT NULL REFERENCES documents(id),
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding vector({self.dimension}) NOT NULL
                )
                """
            )

    def add_document(
        self, title: str, chunks: list[str], embeddings: list[list[float]]
    ) -> str:
        document_id = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO documents (id, title) VALUES (%s, %s)",
                (document_id, title),
            )
            for index, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                conn.execute(
                    """
                    INSERT INTO chunks (id, document_id, chunk_index, text, embedding)
                    VALUES (%s, %s, %s, %s, %s::vector)
                    """,
                    (
                        str(uuid.uuid4()),
                        document_id,
                        index,
                        chunk,
                        _to_vector_literal(embedding),
                    ),
                )
        return document_id

    def search(self, query_embedding: list[float], k: int) -> list[SearchResult]:
        vector = _to_vector_literal(query_embedding)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.document_id, d.title, c.text,
                       1 - (c.embedding <=> %s::vector) AS score
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
                """,
                (vector, vector, k),
            ).fetchall()
        return [
            SearchResult(
                chunk_id=str(row[0]),
                document_id=str(row[1]),
                title=row[2],
                text=row[3],
                score=float(row[4]),
            )
            for row in rows
        ]


def _to_vector_literal(embedding: list[float]) -> str:
    return "[" + ",".join(repr(float(value)) for value in embedding) + "]"
