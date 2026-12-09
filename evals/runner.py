#!/usr/bin/env python3
"""
Stage 4: Evaluation Runner

CLI-runnable benchmark orchestrator for naive vs hybrid_rerank ablation
and cache threshold sweep.
"""

import argparse
import json
import logging
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from evals.schemas import DeterministicMetrics, EvalCase, GoldenDataset
from evals.graders.deterministic import DeterministicGraders
from evals.graders.llm_judge import LLMJudge, compute_judge_metrics
from evals.cache_sweep import run_cache_sweep
from app.pipeline.orchestrator import CiteGuardPipeline

logger = logging.getLogger(__name__)


class BenchmarkRunner:
    """Orchestrates evaluation runs and produces reports."""

    def __init__(self, output_dir: str = "evals/reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.judge = LLMJudge()

    def run_eval_case(
        self,
        eval_case: EvalCase,
        pipeline,
    ) -> dict:
        """Run a single eval case and return metrics."""
        response = pipeline.query(
            eval_case.query,
            use_cache=False,
        )

        # Get documents map and chunk order
        retriever = pipeline.retrieval_service.retriever
        documents_map = retriever.chunks_map if hasattr(retriever, "chunks_map") else {}
        chunk_order = response.retrieved_chunk_ids

        # Compute deterministic metrics
        metrics = DeterministicGraders.evaluate(
            response.response,
            documents_map,
            chunk_order,
            eval_case,
            response.tokens_used,
        )

        return {
            "query": eval_case.query,
            "category": eval_case.category,
            "answer": response.response.answer,
            "cache_hit": response.cache_hit,
            "latency_ms": response.latency_ms,
            "tokens_used": response.tokens_used.model_dump(),
            "metrics": metrics.model_dump(),
        }

    def run_ablation(
        self,
        cases: list[EvalCase],
        mode: str = "hybrid_rerank",
        use_cache: bool = False,
        limit: Optional[int] = None,
        no_judge: bool = False,
    ) -> dict:
        """Run ablation for a specific mode."""

        if limit:
            cases = cases[:limit]

        pipeline = CiteGuardPipeline()
        pipeline.retrieval_service.load_index()

        results = []
        latencies = []
        token_counts = []
        judge_results = []

        for case in cases:
            start = time.time()
            response = pipeline.query(case.query, mode=mode, use_cache=False)
            elapsed = (time.time() - start) * 1000

            latencies.append(elapsed)
            token_counts.append(response.tokens_used.total_tokens)

            # Get documents map and chunk order
            retriever = pipeline.retrieval_service.retriever
            documents_map = retriever.chunks_map if hasattr(retriever, "chunks_map") else {}
            chunk_order = response.retrieved_chunk_ids

            metrics = DeterministicGraders.evaluate(
                response.response,
                documents_map,
                chunk_order,
                case,
                response.tokens_used,
            )

            result = {
                "id": case.id,
                "query": case.query,
                "category": case.category,
                "answer": response.response.answer,
                "cache_hit": response.cache_hit,
                "metrics": metrics.model_dump(),
            }

            if not no_judge:
                verdict, tokens = self.judge.judge(
                    case.query,
                    response.response.answer,
                    response.response.citations,
                    response.response.is_supported,
                    len(response.retrieved_chunk_ids),
                )
                judge_results.append((verdict, tokens))
                result["judge"] = verdict.model_dump()
                token_counts[-1] += tokens

            results.append(result)

        # Aggregate metrics
        agg_metrics = {
            "citation_precision": statistics.mean([r["metrics"]["citation_precision"] for r in results]),
            "source_recall": statistics.mean([r["metrics"]["source_recall"] for r in results]),
            "precision_at_k": statistics.mean([r["metrics"]["precision_at_k"] for r in results]),
            "mrr": statistics.mean([r["metrics"]["mrr"] for r in results]),
            "ndcg_at_k": statistics.mean([r["metrics"]["ndcg_at_k"] for r in results]),
            "abstention_accuracy": statistics.mean([r["metrics"]["abstention_correct"] for r in results]),
            "fact_coverage": statistics.mean([r["metrics"]["fact_coverage"] for r in results]),
            "schema_valid_ratio": statistics.mean([r["metrics"]["schema_valid"] for r in results]),
            "multi_source_covered": statistics.mean([r["metrics"]["multi_source_covered"] for r in results]),
        }

        # Per-category breakdowns
        categories = set(r["category"] for r in results)
        category_breakdowns = {}
        for cat in categories:
            cat_results = [r for r in results if r["category"] == cat]
            if cat_results:
                category_breakdowns[cat] = {
                    "count": len(cat_results),
                    "citation_precision": statistics.mean([r["metrics"]["citation_precision"] for r in cat_results]),
                    "source_recall": statistics.mean([r["metrics"]["source_recall"] for r in cat_results]),
                    "mrr": statistics.mean([r["metrics"]["mrr"] for r in cat_results]),
                    "abstention_accuracy": statistics.mean([r["metrics"]["abstention_correct"] for r in cat_results]),
                    "fact_coverage": statistics.mean([r["metrics"]["fact_coverage"] for r in cat_results]),
                }
        agg_metrics["category_breakdowns"] = category_breakdowns

        if not no_judge and judge_results:
            judge_metrics = compute_judge_metrics(judge_results)
            agg_metrics["judge"] = judge_metrics.model_dump()

        agg_metrics["latency_p50"] = statistics.median(latencies)
        agg_metrics["latency_p95"] = sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0
        agg_metrics["mean_tokens"] = statistics.mean(token_counts) if token_counts else 0

        return {
            "mode": mode,
            "total_cases": len(results),
            "aggregated_metrics": agg_metrics,
            "per_case_results": results,
        }

    def generate_report(
        self,
        naive_results: dict,
        hybrid_results: dict,
        cache_sweep_results: dict,
        output_dir: Optional[str] = None,
    ) -> tuple[Path, Path]:
        """Generate JSON and Markdown reports."""
        if output_dir:
            self.output_dir = Path(output_dir)

        report = {
            "timestamp": datetime.now().isoformat(),
            "naive": naive_results,
            "hybrid_rerank": hybrid_results,
            "cache_sweep": cache_sweep_results,
        }

        json_path = self.output_dir / "latest_benchmark.json"
        with open(json_path, "w") as f:
            json.dump(report, f, indent=2)

        # Generate Markdown
        md_lines = [
            "# CiteGuard Stage 4 Benchmark Report",
            f"\n**Generated:** {report['timestamp']}\n",
            "## Naive vs. hybrid_rerank Comparison\n",
            "| Metric | naive | hybrid_rerank |",
            "|--------|-------|---------------|",
        ]

        naive_agg = naive_results.get("aggregated_metrics", {})
        hybrid_agg = hybrid_results.get("aggregated_metrics", {})

        metrics_to_compare = [
            "citation_precision", "source_recall", "abstention_accuracy",
            "fact_coverage", "latency_p50", "latency_p95"
        ]

        for metric in metrics_to_compare:
            n_val = naive_agg.get(metric, 0)
            h_val = hybrid_agg.get(metric, 0)
            md_lines.append(f"| {metric} | {n_val:.4f} | {h_val:.4f} |")

        md_lines.append("\n## Cache Threshold Sweep\n")
        md_lines.append("| Threshold | TP | FP | TN | FN | Hit Rate | FPR | Precision | Margin |")
        md_lines.append("|-----------|-----|-----|-----|-----|----------|-----|-----------|--------|")

        for thresh in cache_sweep_results.get("thresholds", []):
            md_lines.append(
                f"| {thresh['threshold']:.2f} | {thresh['tp']} | {thresh['fp']} | "
                f"{thresh['tn']} | {thresh['fn']} | {thresh['hit_rate']:.4f} | "
                f"{thresh['fpr']:.4f} | {thresh['precision']:.4f} | {thresh['margin_separation']:.4f} |"
            )

        optimal = cache_sweep_results.get("optimal", {})
        if optimal:
            md_lines.append(f"\n**Recommended threshold:** {optimal.get('threshold', 'N/A')} "
                           f"(Hit Rate: {optimal.get('hit_rate', 0):.4f}, FPR: {optimal.get('fpr', 0):.4f})")

        md_path = self.output_dir / "latest_benchmark.md"
        with open(md_path, "w") as f:
            f.write("\n".join(md_lines))

        return json_path, md_path


def main():
    """Main entry point for CLI."""
    parser = argparse.ArgumentParser(description="Stage 4 Evaluation Runner")
    parser.add_argument("--modes", nargs="+", choices=["naive", "hybrid_rerank"], default=["naive", "hybrid_rerank"])
    parser.add_argument("--limit", type=int, default=None, help="Limit number of cases to run")
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM judge (zero-cost)")
    parser.add_argument("--run-cache-sweep", action="store_true", help="Run cache threshold sweep")
    parser.add_argument("--output-dir", default="evals/reports", help="Output directory for reports")
    parser.add_argument("--pairs", default="evals/cache_threshold_pairs.json")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # Load golden dataset
    with open("evals/datasets/golden_dataset.json") as f:
        data = json.load(f)
    dataset = GoldenDataset(**data)

    runner = BenchmarkRunner(output_dir=args.output_dir)

    # Run mode comparisons
    results_by_mode = {}
    for mode in args.modes:
        logger.info(f"\n=== Running {mode} mode ===")
        result = runner.run_ablation(
            dataset.cases,
            mode=mode,
            use_cache=False,
            limit=args.limit,
            no_judge=args.no_judge,
        )
        results_by_mode[mode] = result

    # Run cache sweep if requested
    cache_results = {"thresholds": [], "optimal": None}
    if args.run_cache_sweep:
        logger.info("\n=== Running Cache Sweep ===")
        cache_results = run_cache_sweep(args.pairs)

    # Generate reports
    json_path, md_path = runner.generate_report(
        results_by_mode.get("naive", {}),
        results_by_mode.get("hybrid_rerank", {}),
        cache_results,
        args.output_dir,
    )

    logger.info(f"\n=== Reports saved ===")
    logger.info(f"JSON: {json_path}")
    logger.info(f"Markdown: {md_path}")


if __name__ == "__main__":
    main()