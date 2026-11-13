from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class EvalRunRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    triggered_by: Literal["定时", "手动"]
    dataset_size: int
    metrics: dict[str, float]
    created_at: datetime


class KnowledgeFile(BaseModel):
    source_file: str
    content_type: str | None
    chars: int
    chunks: int


class KnowledgeFilesResponse(BaseModel):
    files: list[KnowledgeFile]


class KnowledgeChunkRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    source_file: str | None
    category: str
    questions: str
    answer: str
    section_path: str | None
    content_type: str | None
    is_key_clause: bool
    prev_chunk_id: int | None
    next_chunk_id: int | None
    vector_id: str | None
    vectorize_status: str


class FileChunksResponse(BaseModel):
    source_file: str
    total: int
    chunks: list[KnowledgeChunkRead]


class KnowledgeStatus(BaseModel):
    total: int
    pending: int
    done: int


class VectorStoreStatus(BaseModel):
    collection: str
    exists: bool
    vector_count: int
    done: int
    pending: int
    difference: int
    counts_match: bool


class VectorStoreAudit(BaseModel):
    collection: str
    exists: bool
    done: int
    vector_count: int
    missing_count: int
    orphan_count: int
    missing_ids: list[int]
    orphan_ids: list[int]


class VectorizeResult(BaseModel):
    completed: int


class UploadResult(BaseModel):
    source_file: str
    imported: int
    skipped: int
    vectorized: int | None
    warning: str | None = None


class KnowledgeQueryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=10, ge=1, le=10)


class KnowledgeReference(BaseModel):
    id: int
    source_file: str | None
    score: float
    score_type: str = "RERANK"
    category: str
    section_path: str
    questions: str
    answer: str


class KnowledgeSearchResponse(BaseModel):
    references: list[KnowledgeReference]


class SourceMaterial(BaseModel):
    file: str
    content_type: str
    present: bool
    chars: int | None
    lines: int | None
    chunks: int | None
    error: str | None


class SourcesResponse(BaseModel):
    sources: list[SourceMaterial]


class PreviewChunk(BaseModel):
    index: int
    category: str
    source_file: str | None = Field(default=None, max_length=255)
    questions: str
    answer: str
    section_path: str
    content_type: str
    is_key_clause: bool
    is_table: bool
    is_long_text_split: bool
    has_sentence_overlap: bool
    chars: int


class SourcePreviewResponse(BaseModel):
    file: str
    content_type: str
    markdown: str
    chars: int
    lines: int
    total: int
    chunks: list[PreviewChunk]
