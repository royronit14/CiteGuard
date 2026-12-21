"""
CiteGuard Pydantic v2 Schemas

Defines strict, validated data models for documents, citations, responses,
and API requests/responses. All models include docstrings and validators.
"""

from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


class DocumentChunk(BaseModel):
    """A single chunk extracted from a document during ingestion."""

    chunk_id: str = Field(..., description="Unique identifier for this chunk")
    source_file: str = Field(..., description="Original PDF filename")
    page_number: int = Field(..., ge=1, description="1-indexed page number")
    text: str = Field(..., min_length=1, description="Chunk text content")
    doc_hash: str = Field(..., description="Hash of the entire source document")
    score: float | None = Field(None, description="Relevance score from retrieval")


class Citation(BaseModel):
    """A single citation linking a response back to source material."""

    source_file: str = Field(..., description="PDF filename")
    page_number: int = Field(..., ge=1, description="1-indexed page number")
    chunk_id: str = Field(..., description="Unique chunk identifier")
    excerpt: str = Field(..., min_length=1, max_length=500, description="Quoted text from chunk")


class CitedResponse(BaseModel):
    """
    LLM-generated response with citations and grounding status.

    Enforces constraint: if is_supported=False, citations must be empty
    and abstention_reason must be populated.
    """

    answer: str = Field(..., min_length=1, description="Generated answer text")
    citations: list[Citation] = Field(default_factory=list, description="List of citations")
    is_supported: bool = Field(..., description="Whether answer is supported by documents")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Confidence in answer (0–1)")
    abstention_reason: str | None = Field(None, description="Reason for abstention if unsupported")

    @model_validator(mode="after")
    def validate_unsupported_response(self) -> "CitedResponse":
        """
        When is_supported=False:
        - citations must be empty
        - abstention_reason must be populated (default if not provided)
        """
        if not self.is_supported:
            self.citations = []
            if self.abstention_reason is None:
                self.abstention_reason = "Insufficient evidence in provided documents."
        return self


class TokenUsage(BaseModel):
    """Token usage statistics from an LLM call."""

    prompt_tokens: int = Field(0, ge=0, description="Tokens in prompt")
    completion_tokens: int = Field(0, ge=0, description="Tokens in completion")
    total_tokens: int = Field(0, ge=0, description="Total tokens")


class QueryRequest(BaseModel):
    """API request for a citation-verified query."""

    query: str = Field(..., min_length=3, max_length=1000, description="User query (3–1000 chars)")
    mode: Literal["naive", "hybrid_rerank"] = Field("hybrid_rerank", description="Retrieval mode")
    use_cache: bool = Field(True, description="Use semantic cache if available")

    @field_validator("query", mode="before")
    @classmethod
    def strip_query(cls, v: str) -> str:
        """Strip leading/trailing whitespace from query."""
        if isinstance(v, str):
            return v.strip()
        return v


class QueryResponse(BaseModel):
    """API response with cited answer, latencies, and metadata."""

    response: CitedResponse = Field(..., description="Cited LLM response")
    cache_hit: bool = Field(False, description="Whether response came from semantic cache")
    latency_ms: float = Field(..., ge=0.0, description="Total end-to-end latency (ms)")
    retrieval_ms: float = Field(0.0, ge=0.0, description="Retrieval latency (ms)")
    generation_ms: float = Field(0.0, ge=0.0, description="Generation latency (ms)")
    tokens_used: TokenUsage = Field(default_factory=TokenUsage, description="Token usage stats")
    pipeline_mode: Literal["naive", "hybrid_rerank"] = Field(..., description="Retrieval mode used")
    retrieved_chunk_ids: list[str] = Field(default_factory=list, description="Chunks used for generation")


class UploadResponse(BaseModel):
    """API response for document upload."""

    success: bool = Field(..., description="Whether upload and ingestion succeeded")
    filename: Optional[str] = Field(None, description="Sanitized filename")
    message: Optional[str] = Field(None, description="Status message")
    total_chunks: int = Field(0, description="Total chunks created from all documents")
    corpus_updated: bool = Field(False, description="Whether corpus was updated")


class LoginRequest(BaseModel):
    email: str
    password: str


class RegisterRequest(BaseModel):
    token: str
    password: str = Field(..., min_length=15, max_length=128)


class WorkspaceCreateRequest(BaseModel):
    admin_email: str
    workspace_name: str


class InviteRequest(BaseModel):
    email: str


class SignupRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=15, max_length=128)
    workspace_name: Optional[str] = Field(None, max_length=100)


class DocumentInfo(BaseModel):
    filename: str
    size_bytes: int
    indexed: bool = True


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo] = Field(default_factory=list)
    total_documents: int = 0
    total_chunks: int = 0
    corpus_hash: Optional[str] = None


class DeleteDocumentResponse(BaseModel):
    success: bool
    filename: str
    message: str
    remaining_documents: int
    total_chunks: int