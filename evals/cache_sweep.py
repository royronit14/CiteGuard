#!/usr/bin/env python3
"""
Stage 4: Semantic Cache Threshold Sweep

Computes TP, FP, TN, FN, Hit Rate, FPR, Precision, and Margin Separation
for each threshold in [0.80, 0.85, 0.90, 0.92] using real FastEmbed embeddings.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from fastembed import TextEmbedding

from evals.schemas import CacheThresholdPairs, CacheSweepResult

logger = logging.getLogger(__name__)

# Default thresholds to sweep
DEFAULT_THRESHOLDS = [0.80, 0.85, 0.90, 0.92]


class CacheSweepRunner:
    """Runs cache threshold sweep using FastEmbed embeddings."""

    def __init__(self, embedding_model: str = "BAAI/bge-small-en-v1.5"):
        """Initialize with FastEmbed model."""
        logger.info(f"Loading FastEmbed model: {embedding_model}")
        self.embedder = TextEmbedding(model=embedding_model)
        self.embeddings_cache = {}

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        """Get embeddings for texts, caching results."""
        embeddings = []
        for text in texts:
            if text not in self.embeddings_cache:
                emb = list(self.embedder.embed([text]))[0]
                self.embeddings_cache[text] = np.array(emb, dtype=np.float32)
            embeddings.append(self.embeddings_cache[text])
        return embeddings

    def normalize(self, embeddings: list[np.ndarray]) -> np.ndarray:
        """L2 normalize embeddings for cosine similarity via dot product."""
        arr = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(arr)
        return arr

    def compute_cosine_similarity(self, e1: np.ndarray, e2: np.ndarray) -> float:
        """Compute cosine similarity between two normalized embeddings."""
        return float(np.dot(e1, e2))

    def run_sweep(
        self,
        pairs: CacheThresholdPairs,
        thresholds: list[float] = DEFAULT_THRESHOLDS,
    ) -> list[CacheSweepResult]:
        """Run threshold sweep over all query pairs."""
        all_queries = set()
        for pair in pairs.pairs:
            all_queries.add(pair.seed_query)
            all_queries.add(pair.probe_query)

        logger.info(f"Embedding {len(all_queries)} unique queries...")
        query_list = list(all_queries)
        embeddings = self.embed(query_list)

        # Build FAISS index from seed queries
        seed_queries = [p.seed_query for p in pairs.pairs]
        seed_embeddings = [self.embeddings_cache[q] for q in seed_queries]
        seed_embeddings_norm = self.normalize(seed_embeddings)

        dim = seed_embeddings_norm.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(seed_embeddings_norm)

        results = []
        for threshold in thresholds:
            tp, fp, tn, fn = 0, 0, 0, 0
            tp_sims = []
            nm_sims = []

            probe_embeddings = [self.embeddings_cache[p.probe_query] for p in pairs.pairs]
            probe_embeddings_norm = self.normalize(probe_embeddings)

            distances, _ = index.search(probe_embeddings_norm, k=1)
            sims = [float(d) for d in distances.flatten()]

            for pair, sim, expected in zip(pairs.pairs, sims, [p.expected_hit for p in pairs.pairs]):
                if expected and sim >= threshold:
                    tp += 1
                    tp_sims.append(sim)
                elif not expected and sim >= threshold:
                    fp += 1
                elif not expected and sim < threshold:
                    tn += 1
                    nm_sims.append(sim)
                else:  # expected_hit and sim < threshold
                    fn += 1

            hit_rate = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

            # Margin separation: min TP sims - max NM sims
            if tp_sims and nm_sims:
                margin = min(tp_sims) - max(nm_sims)
            elif tp_sims:
                margin = min(tp_sims) - 0.0  # No NM samples
            elif nm_sims:
                margin = 0.0 - max(nm_sims)  # No TP samples
            else:
                margin = 0.0

            result = CacheSweepResult(
                threshold=threshold,
                tp=tp,
                fp=fp,
                tn=tn,
                fn=fn,
                hit_rate=hit_rate,
                fpr=fpr,
                precision=precision,
                margin_separation=margin,
            )
            results.append(result)
            logger.info(
                f"Threshold {threshold:.2f}: TP={tp}, FP={fp}, TN={tn}, FN={fn}, "
                f"HitRate={hit_rate:.3f}, FPR={fpr:.3f}, Precision={precision:.3f}, Margin={margin:.4f}"
            )

        return results

    def find_failing_pairs(
        self,
        pairs: CacheThresholdPairs,
        threshold: float,
        queries: list[str],
    ) -> dict:
        """Find near-miss pairs that fail at given threshold."""
        seed_queries = [p.seed_query for p in pairs.pairs]
        probe_queries = [p.probe_query for p in pairs.pairs]

        seed_embs = [self.embeddings_cache[q] for q in seed_queries]
        probe_embs = [self.embeddings_cache[q] for q in probe_queries]

        seed_norm = self.normalize(seed_embs)
        probe_norm = self.normalize(probe_embs)

        dim = seed_norm.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(seed_norm)

        distances, _ = index.search(probe_norm, k=1)
        sims = [float(d) for d in distances[0]]

        failing = []
        for idx, (pair, sim, expected) in enumerate(zip(pairs.pairs, sims, [p.expected_hit for p in pairs.pairs])):
            if expected and sim < threshold:
                failing.append({
                    "pair_id": idx,
                    "seed": pair.seed_query,
                    "probe": pair.probe_query,
                    "similarity": sim,
                    "expected": expected,
                    "reason": "TP expected but missed",
                })
            elif not expected and sim >= threshold:
                failing.append({
                    "pair_id": idx,
                    "seed": pair.seed_query,
                    "probe": pair.probe_query,
                    "similarity": sim,
                    "expected": expected,
                    "reason": "FP (hit but shouldn't)",
                })

        return {"threshold": threshold, "failing_pairs": failing}

    def recommend_optimal_threshold(
        self,
        results: list[CacheSweepResult],
        max_fpr: float = 0.05,
    ) -> Optional[CacheSweepResult]:
        """Find optimal threshold with FPR <= max_fpr and highest hit rate."""
        candidates = [r for r in results if r.fpr <= max_fpr]
        if not candidates:
            return results[0]  # Return best available
        return max(candidates, key=lambda r: r.hit_rate)


def run_cache_sweep(
    pairs_path: str = "evals/cache_threshold_pairs.json",
    output_path: Optional[str] = None,
    thresholds: list[float] = None,
) -> dict:
    """Run the cache threshold sweep and return results."""
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    # Load pairs
    with open(pairs_path) as f:
        data = json.load(f)
    pairs = CacheThresholdPairs(**data)

    logger.info(f"Loaded {len(pairs.pairs)} cache threshold pairs")

    # Run sweep
    runner = CacheSweepRunner()
    results = runner.run_sweep(pairs, thresholds)

    # Find optimal
    optimal = runner.recommend_optimal_threshold(results)
    logger.info(f"Recommended threshold: {optimal.threshold:.2f} (HitRate={optimal.hit_rate:.3f}, FPR={optimal.fpr:.3f})")

    report = {
        "thresholds": [r.model_dump() for r in results],
        "optimal": optimal.model_dump() if optimal else None,
        "summary": {
            "total_pairs": len(pairs.pairs),
            "recommended_threshold": optimal.threshold if optimal else None,
            "recommended_hit_rate": optimal.hit_rate if optimal else None,
            "recommended_fpr": optimal.fpr if optimal else None,
        },
    }

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)
        logger.info(f"Report saved to {output_path}")

    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Cache threshold sweep benchmark")
    parser.add_argument("--pairs", default="evals/cache_threshold_pairs.json")
    parser.add_argument("--output", default="evals/reports/cache_threshold_sweep.json")
    parser.add_argument("--thresholds", nargs="+", type=float, default=DEFAULT_THRESHOLDS)

    args = parser.parse_args()
    run_cache_sweep(args.pairs, args.output, args.thresholds)