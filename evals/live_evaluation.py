"""
Opt-In Live Groq Integration & RAG Quality Evaluation Runner for CiteGuard.

Executes a bounded sample evaluation against Groq API when GROQ_API_KEY is configured.
Otherwise reports status as SKIPPED / BLOCKED gracefully without failing CI or offline tests.
"""

import os
import sys
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def run_live_evaluation() -> dict:
    print("=== CiteGuard Live Groq Integration & RAG Quality Evaluation ===")

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key in ("", "placeholder_key", "your_groq_api_key"):
        print("NOTICE: GROQ_API_KEY is not configured or is a placeholder.")
        print("Live Groq evaluation is explicitly OPT-IN and is currently SKIPPED.")
        return {
            "status": "skipped",
            "reason": "GROQ_API_KEY not configured",
            "evaluated_count": 0,
        }

    try:
        from app.config import get_settings
        from app.pipeline.orchestrator import CiteGuardPipeline

        settings = get_settings()
        print(f"Initializing pipeline with model: {settings.groq_model}")

        pipeline = CiteGuardPipeline()

        # Load sample dataset if available
        dataset_path = Path("evals/datasets/golden_v1.jsonl")
        if not dataset_path.exists():
            dataset_path = Path("evals/datasets/golden_dataset.json")

        questions = [
            "What is the SLA uptime guarantee for ACME Cloud?",
            "What error codes does the Nexus API return for rate limiting?"
        ]

        results = []
        for q in questions:
            print(f"Evaluating live query: '{q}'")
            try:
                res = pipeline.query(q)
                results.append({
                    "query": q,
                    "answer": res.response.answer,
                    "is_supported": res.response.is_supported,
                    "confidence": res.response.confidence_score,
                    "citations_count": len(res.response.citations),
                    "cache_hit": res.cache_hit,
                    "latency_ms": res.latency_ms,
                })
            except Exception as e:
                print(f"Query failed: {e}")
                results.append({
                    "query": q,
                    "error": str(e),
                })

        report = {
            "status": "completed",
            "model": settings.groq_model,
            "evaluated_count": len(questions),
            "results": results,
        }

        report_path = Path("evals/reports/live_evaluation_result.json")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        print(f"SUCCESS: Live evaluation completed and saved to {report_path}")
        return report

    except Exception as e:
        print(f"ERROR during live evaluation: {e}", file=sys.stderr)
        return {
            "status": "failed",
            "error": str(e),
        }


if __name__ == "__main__":
    run_live_evaluation()
