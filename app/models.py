"""Request/response schemas for the API."""

from pydantic import BaseModel, Field


class DocumentIn(BaseModel):
    title: str = Field(min_length=1, examples=["Manual do produto"])
    text: str = Field(min_length=1, examples=["Texto completo do documento..."])


class DocumentOut(BaseModel):
    document_id: str
    title: str
    chunks: int


class SearchHit(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    text: str
    score: float


class SearchOut(BaseModel):
    query: str
    results: list[SearchHit]
