from pydantic import BaseModel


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
