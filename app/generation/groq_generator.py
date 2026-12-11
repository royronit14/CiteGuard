"""
Groq LCEL Grounded Generation: Citation-verified answer generation using Groq LLM.

Builds an LCEL chain that grounds answers in retrieved chunks and enforces citations.
Uses strict structured output with dedicated LLMOutput model to avoid CitedResponse
runtime fields (latency, cache_hit, etc.) interfering with JSON schema.
"""

import json
import logging
import re
import time
from typing import Optional
from pydantic import BaseModel, Field, ConfigDict
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage
from langchain_groq import ChatGroq

from app.config import get_settings
from app.schemas import Citation, CitedResponse, DocumentChunk, TokenUsage

logger = logging.getLogger(__name__)


class LLMGenerationOutput(BaseModel):
    """Strict Pydantic model for LLM output (only generation fields)."""
    model_config = ConfigDict(extra="forbid", validate_default=True)

    answer: str = Field(..., min_length=1, description="The answer to the question")
    is_supported: bool = Field(..., description="Whether answer is supported by documents")
    citations: list[Citation] = Field(default_factory=list, description="List of citations")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Confidence in answer (0-1)")


GROUNDED_PROMPT = """You are a citation-verified answer generator for a document RAG system.

CRITICAL INSTRUCTIONS:
1. Grounded Accuracy: Answer the user's question EXCLUSIVELY using the provided document chunks. Never extrapolate beyond source facts.
2. Temporal & Sequence Precision: Never convert chronological timeline events (such as T+0, T+10m, T+1h review) into ordinal event counts or escalation classifications (e.g., calling an hourly review a "third violation") unless explicitly stated in the source text.
3. Quantitative & Tabular Precision: Preserve exact metric-to-configuration mappings and numerical values from tables. Do not over-generalize findings (e.g., training times or performance improvements) across different model configurations unless all relevant rows explicitly support it. Note configurations that perform worse or have higher cost/time.
4. Multi-Part Completeness: When a prompt asks for multiple metrics, comparisons, or components, systematically address every requested component present in the provided evidence. If any requested component is unsupported, explicitly state that it is not reported in the documents.
5. Citations: Include inline citations like [chunk_0], [chunk_1] referencing supporting chunks. Populate the structured citations list with source_file, page_number, chunk_id, and excerpt.
6. Abstention: If the chunks do NOT contain sufficient evidence to answer, respond with:
   "I cannot answer this question based on the provided documents." with is_supported: false. Never fabricate facts, numbers, or citations.

DOCUMENT CHUNKS:
{chunks_text}

USER QUESTION: {question}
"""


class GroundedGenerator:
    """Groq LCEL grounded generation with strict structured output."""

    def __init__(self):
        """Initialize grounded generator with structured outputs."""
        settings = get_settings()
        self.groq_api_key = settings.groq_api_key
        self.groq_model = settings.groq_model

        # Use dummy key if not set during init so offline unit tests / pipeline construction don't fail,
        # but require valid key when generate() is actually invoked without mocks.
        api_key_to_use = self.groq_api_key if self.groq_api_key else "dummy_key_for_offline_tests"

        # Initialize ChatGroq with reasoning enabled
        logger.info(f"Initializing ChatGroq: {self.groq_model}")
        self.llm = ChatGroq(
            api_key=api_key_to_use,
            model=self.groq_model,
            temperature=0.0,
            max_tokens=2048,  # Increase for reasoning + JSON output
        )

        # Force non-strict JSON parsing to avoid empty answer issues with structured output
        self.use_structured_output = False
        logger.info("JSON parsing mode enabled (structured output skipped to avoid empty answer issues)")

    def generate(
        self, question: str, retrieved_chunks: list[DocumentChunk]
    ) -> tuple[CitedResponse, TokenUsage, float]:
        """
        Generate grounded answer with citations.

        Args:
            question: User question
            retrieved_chunks: Retrieved document chunks

        Returns:
            (CitedResponse, TokenUsage, generation_ms)
        """
        start_time = time.perf_counter()

        if not retrieved_chunks:
            logger.warning("No chunks provided for generation")
            generation_ms = max(0.01, (time.perf_counter() - start_time) * 1000)
            response = CitedResponse(
                answer="No documents available to answer this question.",
                citations=[],
                is_supported=False,
                confidence_score=0.0,
                abstention_reason="No retrieved documents provided.",
            )
            token_usage = TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
            return response, token_usage, generation_ms

        # Ensure valid API key when generating (unless mocked)
        settings = get_settings()
        if not settings.groq_api_key or settings.groq_api_key == "dummy_key_for_offline_tests":
            settings.require_groq_key()

        # Format chunks for prompt
        chunks_text = self._format_chunks(retrieved_chunks)

        # Build prompt
        prompt = ChatPromptTemplate.from_template(GROUNDED_PROMPT)

        # Create LCEL chain
        chain = prompt | self.llm

        # Invoke
        try:
            result = chain.invoke(
                {
                    "chunks_text": chunks_text,
                    "question": question,
                }
            )

            # Initialize token usage
            token_usage = TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)

            # Extract token usage from result metadata FIRST
            # ChatGroq returns AIMessage with usage_metadata or response_metadata
            if isinstance(result, AIMessage):
                # Try usage_metadata first (preferred)
                if hasattr(result, "usage_metadata") and result.usage_metadata is not None:
                    usage = result.usage_metadata
                    # usage_metadata can be a dict or object with attributes
                    if isinstance(usage, dict):
                        token_usage.prompt_tokens = usage.get("input_tokens", 0)
                        token_usage.completion_tokens = usage.get("output_tokens", 0)
                    else:
                        token_usage.prompt_tokens = getattr(usage, "input_tokens", 0)
                        token_usage.completion_tokens = getattr(usage, "output_tokens", 0)
                    token_usage.total_tokens = token_usage.prompt_tokens + token_usage.completion_tokens
                    logger.info(
                        f"Token usage from usage_metadata: input={token_usage.prompt_tokens}, "
                        f"output={token_usage.completion_tokens}, total={token_usage.total_tokens}"
                    )
                # Fallback: try response_metadata for token_usage
                if token_usage.total_tokens == 0 and hasattr(result, "response_metadata"):
                    resp_meta = result.response_metadata
                    if resp_meta and "token_usage" in resp_meta:
                        tu = resp_meta["token_usage"]
                        token_usage.prompt_tokens = tu.get("prompt_tokens", 0)
                        token_usage.completion_tokens = tu.get("completion_tokens", 0)
                        token_usage.total_tokens = tu.get("total_tokens", token_usage.prompt_tokens + token_usage.completion_tokens)
                        logger.info(
                            f"Token usage from response_metadata: input={token_usage.prompt_tokens}, "
                            f"output={token_usage.completion_tokens}, total={token_usage.total_tokens}"
                        )

            # Parse response content
            response_text = ""
            response_data = None

            if isinstance(result, AIMessage):
                response_text = result.content if result.content else ""
            else:
                response_text = str(result)

            if isinstance(response_text, str):
                response_text = response_text.strip()

            # Handle empty response
            if not response_text:
                raise ValueError("LLM returned empty response")

            # Try to parse as JSON first (structured output format)
            try:
                response_data = json.loads(response_text)
                answer_text = response_data.get("answer", response_text)
            except json.JSONDecodeError:
                # Plain text response - extract inline citations like [chunk_0], [chunk_1] or Unicode brackets 【chunk_0】
                logger.debug(f"Plain text response: {response_text[:100]}...")

                # Normalize Unicode brackets 【】 to ASCII [] for regex matching
                normalized_text = response_text.replace('【', '[').replace('】', ']')
                answer_text = normalized_text  # Use normalized version for final answer

                # Extract chunk indices using ASCII format
                chunk_refs = re.findall(r'\[chunk_(\d+)\]', normalized_text)

                answer_citations = []

                for idx in chunk_refs:
                    chunk_num = int(idx)
                    if chunk_num < len(retrieved_chunks):
                        chunk = retrieved_chunks[chunk_num]
                        answer_citations.append({
                            "chunk_id": chunk.chunk_id,
                            "source_file": chunk.source_file,
                            "page_number": chunk.page_number,
                            "excerpt": chunk.text[:300],
                        })

                response_data = {
                    "answer": answer_text,
                    "is_supported": len(answer_citations) > 0,  # Only supported if we have citations
                    "citations": answer_citations,
                    "confidence_score": 0.95 if answer_citations else 0.50,
                }

            # Log raw response for debugging
            logger.debug(f"Raw response type: {type(result).__name__}")

            # Validate answer is not empty
            answer_text = response_data.get("answer", "")
            if not answer_text or not answer_text.strip():
                logger.warning("LLM returned empty answer - treating as abstention")
                answer_text = "I cannot answer this question based on the provided documents."
                response_data["is_supported"] = False
                response_data["citations"] = []

            # Build CitedResponse from LLMGenerationOutput
            citations = []
            for citation_data in response_data.get("citations", []):
                try:
                    citation = Citation(
                        chunk_id=citation_data.get("chunk_id", ""),
                        source_file=citation_data.get("source_file", ""),
                        page_number=citation_data.get("page_number", 1),
                        excerpt=citation_data.get("excerpt", "")[:500],
                    )
                    citations.append(citation)
                except Exception as e:
                    logger.warning(f"Failed to parse citation: {e}")

            response = CitedResponse(
                answer=answer_text,
                citations=citations,
                is_supported=response_data.get("is_supported", False),
                confidence_score=response_data.get("confidence_score", 0.0),
                abstention_reason=(
                    "Insufficient evidence in provided documents."
                    if not response_data.get("is_supported")
                    else None
                ),
            )

            generation_ms = (time.time() - start_time) * 1000
            logger.info(
                f"Generated response (is_supported={response.is_supported}, "
                f"citations={len(citations)}, gen_ms={generation_ms:.2f})"
            )

            return response, token_usage, generation_ms

        except Exception as e:
            logger.error(f"Generation failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            generation_ms = (time.time() - start_time) * 1000
            response = CitedResponse(
                answer="Error: Failed to generate response.",
                citations=[],
                is_supported=False,
                confidence_score=0.0,
                abstention_reason=f"Generation error: {type(e).__name__}",
            )
            token_usage = TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
            return response, token_usage, generation_ms

    def _format_chunks(self, chunks: list[DocumentChunk]) -> str:
        """Format chunks for inclusion in prompt."""
        formatted = []
        for i, chunk in enumerate(chunks):
            formatted.append(
                f"[chunk_{i}] ({chunk.source_file}, page {chunk.page_number}):\n{chunk.text}"
            )
        return "\n\n".join(formatted)