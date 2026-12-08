"""Pydantic request/response schemas."""
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

Label = Literal["Reliable", "Needs Review", "Unreliable"]


class DocumentOut(BaseModel):
    id: int
    filename: str
    file_type: str
    size_bytes: int
    status: str
    error: str | None = None
    num_chunks: int
    num_chars: int
    injection_flags: int
    created_at: str
    indexed_at: str | None = None


class ChunkOut(BaseModel):
    id: int
    chunk_index: int
    text: str
    suspicious: bool


class DocumentDetail(DocumentOut):
    chunks: list[ChunkOut]


class UploadResult(BaseModel):
    uploaded: list[DocumentOut]
    errors: list[dict[str, str]]


class ReindexResult(BaseModel):
    documents_indexed: int
    documents_failed: int
    total_chunks: int


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    save: bool = True

    @field_validator("question")
    @classmethod
    def strip(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 3:
            raise ValueError("question is too short")
        return v


class RetrievedChunkOut(BaseModel):
    rank: int
    chunk_id: int
    document_id: int
    filename: str
    text: str
    score: float
    suspicious: bool
    used_in_answer: bool


class AskResponse(BaseModel):
    evaluation_id: int | None
    question: str
    answer: str
    answer_mode: str
    answer_mode_description: str
    fallback: bool
    warnings: list[str]
    redacted_sentences: list[str]
    retrieved: list[RetrievedChunkOut]
    evaluation: dict[str, Any]


class EvaluateRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    answer: str = Field(..., min_length=1, max_length=5000)
    save: bool = True


class PredictRequest(BaseModel):
    retrieval_relevance: float = Field(..., ge=0, le=1)
    evidence_coverage: float = Field(..., ge=0, le=1)
    citation_coverage: float = Field(..., ge=0, le=1)
    factual_consistency: float = Field(..., ge=0, le=1)
    context_sufficiency: float = Field(..., ge=0, le=1)
    answer_relevance: float = Field(1.0, ge=0, le=1)
    contradiction_count: int = Field(0, ge=0)
    unsupported_claim_count: int = Field(0, ge=0)
    unsupported_number_count: int = Field(0, ge=0)


class RegressionCaseIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    question: str = Field(..., min_length=3, max_length=1000)
    expected_answer: str = Field(..., min_length=1, max_length=5000)
    expected_sources: list[str] = []


class RegressionRunRequest(BaseModel):
    case_ids: list[int] | None = None


class SettingsUpdate(BaseModel):
    top_k: int | None = Field(None, ge=1, le=20)
    chunk_size: int | None = Field(None, ge=100, le=4000)
    chunk_overlap: int | None = Field(None, ge=0, le=1000)
    generation_mode: Literal["extractive", "ollama"] | None = None
    ollama_model: str | None = Field(None, min_length=1, max_length=100)
    min_retrieval_score: float | None = Field(None, ge=0, le=1)
    min_keyword_coverage: float | None = Field(None, ge=0, le=1)
    max_answer_sentences: int | None = Field(None, ge=1, le=10)
    injection_filter: bool | None = None
