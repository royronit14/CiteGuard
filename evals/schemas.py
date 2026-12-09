"""
Stage 4: Evaluation Schemas

Pydantic models for golden dataset entries, grader results, and benchmark reports.
"""

from typing import Literal, Optional
from pydantic import BaseModel, Field


class ExpectedSource(BaseModel):
    """Expected source citation for a golden query."""
    source_file: str = Field(..., description="PDF filename")
    page_number: int = Field(..., ge=1, description="1-indexed page number")


class EvalCase(BaseModel):
    """A single benchmark case from the golden dataset."""
    id: str = Field(..., description="Unique case identifier")
    category: str = Field(..., description="Category: factual_exact, lexical_code, multi_hop, unanswerable, adversarial")
    query: str = Field(..., description="User query")
    expected_answer: str = Field(..., description="Expected answer text")
    expected_facts: list[str] = Field(default_factory=list, description="Key facts that must appear in answer")
    expected_sources: list[ExpectedSource] = Field(default_factory=list, description="Expected source citations")
    should_abstain: bool = Field(False, description="Whether query should result in abstention")


class CacheThresholdPair(BaseModel):
    """A cached query pair for threshold sweep testing."""
    seed_query: str = Field(..., description="Original query (will be cached)")
    probe_query: str = Field(..., description="Similar query (should hit or miss cache)")
    expected_hit: bool = Field(..., description="Whether probe should hit at optimal threshold")
    description: str = Field(..., description="Description of the pair")


class DeterministicMetrics(BaseModel):
    """Deterministic evaluation metrics for a single query."""
    citation_precision: float = Field(..., description="Fraction of citations that match valid chunks")
    source_recall: float = Field(..., description="Hit@k (whether expected sources in top-k)")
    precision_at_k: float = Field(0.0, description="Precision@K for retrieved chunks")
    mrr: float = Field(0.0, description="Mean Reciprocal Rank for expected sources")
    ndcg_at_k: float = Field(0.0, description="nDCG@K for retrieved chunks")
    abstention_correct: bool = Field(..., description="True if abstention matches expectation")
    fact_coverage: float = Field(..., description="Fraction of expected facts in answer")
    schema_valid: bool = Field(..., description="Response conforms to schema")
    multi_source_covered: float = Field(1.0, description="Fraction of expected multi-sources covered")


class JudgeVerdict(BaseModel):
    """Structured output from LLM-as-a-Judge."""
    model_config = {"extra": "forbid", "validate_assignment": True}

    faithfulness_score: float = Field(..., ge=0.0, le=1.0, description="All claims supported by chunks (0-1)")
    answer_relevancy_score: float = Field(..., ge=0.0, le=1.0, description="Answer addresses query (0-1)")
    context_precision_score: float = Field(..., ge=0.0, le=1.0, description="Retrieved chunks relevant (0-1)")
    verdict: Literal["pass", "fail"] = Field(..., description="Overall pass/fail verdict")
    rationale: str = Field(..., description="Concise 1-2 sentence explanation")


class JudgeMetrics(BaseModel):
    """LLM-as-a-Judge metrics."""
    faithfulness_score: float = Field(..., description="Average faithfulness_score")
    answer_relevancy_score: float = Field(..., description="Average answer_relevancy_score")
    context_precision_score: float = Field(..., description="Average context_precision_score")
    verdict_accuracy: float = Field(..., description="Agreement with expected verdict")


class CacheSweepResult(BaseModel):
    """Results from threshold sweep at a single threshold value."""
    threshold: float = Field(..., description="Similarity threshold")
    tp: int = Field(0, description="True positives (hit when expected)")
    fp: int = Field(0, description="False positives (hit when expected miss)")
    tn: int = Field(0, description="True negatives (miss when expected)")
    fn: int = Field(0, description="False negatives (miss when expected)")
    hit_rate: float = Field(0.0, description="TP / (TP + FN)")
    fpr: float = Field(0.0, description="FP / (FP + TN)")
    precision: float = Field(0.0, description="TP / (TP + FP)")
    margin_separation: float = Field(0.0, description="min(TP sims) - max(NM sims)")


class GoldenDataset(BaseModel):
    """Collection of golden benchmark cases."""
    cases: list[EvalCase] = Field(default_factory=list)


class CacheThresholdPairs(BaseModel):
    """Collection of cache threshold test pairs."""
    pairs: list[CacheThresholdPair] = Field(default_factory=list)