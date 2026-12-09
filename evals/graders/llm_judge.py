"""
Stage 4: LLM-as-a-Judge Grader

Uses Groq LLM to produce structured judgeship verdicts with
faithfulness, relevancy, and context precision scores.
"""

import logging
import time
from typing import Optional

from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

from evals.schemas import JudgeVerdict, JudgeMetrics
from app.config import get_settings

logger = logging.getLogger(__name__)


class JudgeVerdictStrict(BaseModel):
    """Strict Pydantic model for judge verdict output."""
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    faithfulness_score: float = Field(..., ge=0.0, le=1.0, description="All claims supported by chunks (0-1)")
    answer_relevancy_score: float = Field(..., ge=0.0, le=1.0, description="Answer addresses query (0-1)")
    context_precision_score: float = Field(..., ge=0.0, le=1.0, description="Retrieved chunks relevant (0-1)")
    verdict: Literal["pass", "fail"] = Field(..., description="Overall pass/fail verdict")
    rationale: str = Field(..., description="Concise 1-2 sentence explanation")


JUDGE_PROMPT = """You are an AI judge evaluating a query response for quality and faithfulness.

Evaluate the following:

1. FAITHFULNESS (0-1): Are ALL claims in the answer strictly supported by the provided context chunks?
   - If answer cites chunks, check that claimed facts exist in those chunks
   - If answer fabricates facts, give low score
   - If answer abstains properly, give high score

2. ANSWER RELEVANCY (0-1): Does the answer directly address the user's question?
   - On-topic facts = high score
   - Off-topic or irrelevant = low score
   - Clear abstention for unanswerable = high score

3. CONTEXT PRECISION (0-1): Were the retrieved chunks relevant to answering?
   - Relevant chunks = high score
   - Many irrelevant chunks = low score
   - If chunks don't contain needed info = low score

Return STRICT JSON only:
{{
    "faithfulness_score": 0.0-1.0,
    "answer_relevancy_score": 0.0-1.0,
    "context_precision_score": 0.0-1.0,
    "verdict": "pass" or "fail",
    "rationale": "1-2 sentence explanation"
}}

USER QUERY: {query}
ANSWER: {answer}
CITATIONS: {citations}
IS_SUPPORTED: {is_supported}
TOTAL_CHUNKS: {total_chunks}
"""


class LLMJudge:
    """LLM-as-a-Judge using Groq to produce structured evaluations."""

    def __init__(self, judge_model: Optional[str] = None):
        """Initialize judge with model."""
        settings = get_settings()
        self.judge_model = judge_model or settings.groq_judge_model
        self.timeout = 60  # seconds

        self._llm = None

    def _get_llm(self) -> ChatGroq:
        """Get or create LLM instance."""
        if self._llm is None:
            settings = get_settings()
            api_key = settings.require_groq_key()
            self._llm = ChatGroq(
                model=self.judge_model,
                api_key=api_key,
                temperature=0.0,
                max_tokens=1024,
                timeout=self.timeout,
            )
        return self._llm

    def judge(
        self,
        query: str,
        answer: str,
        citations: list,
        is_supported: bool,
        total_chunks: int,
        max_retries: int = 3,
    ) -> tuple[JudgeVerdict, int]:
        """
        Produce a structured judge verdict.

        Returns:
            (JudgeVerdict, total_tokens_used)
        """
        prompt = JUDGE_PROMPT.format(
            query=query,
            answer=answer[:2000],  # Truncate for safety
            citations=str(citations)[:500],
            is_supported=is_supported,
            total_chunks=total_chunks,
        )

        llm = self._get_llm()

        for attempt in range(max_retries):
            try:
                start_time = time.time()
                result = llm.invoke([HumanMessage(content=prompt)])

                # Extract token usage from usage_metadata (dict format from ChatGroq)
                usage_metadata = getattr(result, "usage_metadata", None) or {}
                if isinstance(usage_metadata, dict):
                    prompt_tokens = usage_metadata.get("input_tokens", 0)
                    completion_tokens = usage_metadata.get("output_tokens", 0)
                else:
                    # Fallback to response_metadata
                    resp_meta = getattr(result, "response_metadata", {}) or {}
                    token_usage = resp_meta.get("token_usage", {})
                    prompt_tokens = token_usage.get("prompt_tokens", 0) if isinstance(token_usage, dict) else 0
                    completion_tokens = token_usage.get("completion_tokens", 0) if isinstance(token_usage, dict) else 0

                total_tokens = prompt_tokens + completion_tokens

                # Parse JSON response
                import json
                try:
                    # Try to parse as JSON first
                    response_str = result.content if hasattr(result, "content") else str(result)
                    verdict_data = json.loads(response_str)
                    verdict = JudgeVerdictStrict(**verdict_data)
                    return verdict, total_tokens
                except (json.JSONDecodeError, TypeError):
                    # Try structured output method if available
                    pass

                # Fallback: try with_structured_output
                try:
                    structured_llm = llm.with_structured_output(JudgeVerdictStrict, method="json_schema", strict=True)
                    structured_result = structured_llm.invoke([HumanMessage(content=prompt)])
                    if structured_result:
                        return structured_result, total_tokens
                except Exception:
                    pass

                # If we get here, parsing failed
                raise ValueError(f"Failed to parse judge verdict: {response_str[:200]}")

            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = (2**attempt) * 1  # Exponential backoff: 1, 2, 4 seconds
                    logger.warning(f"Judge attempt {attempt + 1} failed: {e}. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                    # Reset LLM on retry (to clear any state)
                    self._llm = None
                else:
                    logger.error(f"All {max_retries} judge attempts failed")
                    # Return default fail verdict
                    return JudgeVerdict(
                        faithfulness_score=0.0,
                        answer_relevancy_score=0.0,
                        context_precision_score=0.0,
                        verdict="fail",
                        rationale=f"Judge failed after {max_retries} attempts: {type(e).__name__}",
                    ), 0

        # Should not reach here
        return JudgeVerdict(
            faithfulness_score=0.0,
            answer_relevancy_score=0.0,
            context_precision_score=0.0,
            verdict="fail",
            rationale="Unexpected error in judge execution",
        ), 0

    def close(self):
        """Release LLM resources."""
        if self._llm is not None:
            del self._llm
            self._llm = None


def compute_judge_metrics(judge_results: list[tuple[JudgeVerdict, int]]) -> JudgeMetrics:
    """Aggregate judge metrics from multiple verdicts."""
    if not judge_results:
        return JudgeMetrics(
            faithfulness_score=0.0,
            answer_relevancy_score=0.0,
            context_precision_score=0.0,
            verdict_accuracy=0.0,
        )

    n = len(judge_results)
    faithfulness = sum(v.faithfulness_score for v, _ in judge_results) / n
    relevancy = sum(v.answer_relevancy_score for v, _ in judge_results) / n
    context = sum(v.context_precision_score for v, _ in judge_results) / n

    # Verdict accuracy (assuming we want "pass" for successful responses)
    pass_count = sum(1 for v, _ in judge_results if v.verdict == "pass")
    verdict_accuracy = pass_count / n

    return JudgeMetrics(
        faithfulness_score=faithfulness,
        answer_relevancy_score=relevancy,
        context_precision_score=context,
        verdict_accuracy=verdict_accuracy,
    )