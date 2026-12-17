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


class AskIn(BaseModel):
    question: str = Field(min_length=1, examples=["O que o manual diz sobre gatos?"])
    k: int = Field(default=5, ge=1, le=20, description="How many chunks to retrieve")


class Citation(BaseModel):
    source: int  # matches the [1], [2] markers in the answer
    document_id: str
    title: str
    text: str
    score: float


class AskOut(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
