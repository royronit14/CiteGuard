# CiteGuard Stage 4 Benchmark Report

**Generated:** 2026-12-04T01:29:05.218831

## Naive vs. hybrid_rerank Comparison

| Metric | naive | hybrid_rerank |
|--------|-------|---------------|
| citation_precision | 0.6667 | 0.6667 |
| source_recall | 1.0000 | 0.8333 |
| abstention_accuracy | 0.6667 | 0.6667 |
| fact_coverage | 0.5833 | 0.5833 |
| latency_p50 | 654.1473 | 1761.2420 |
| latency_p95 | 1100.1956 | 2020.4506 |

## Cache Threshold Sweep

| Threshold | TP | FP | TN | FN | Hit Rate | FPR | Precision | Margin |
|-----------|-----|-----|-----|-----|----------|-----|-----------|--------|
| 0.80 | 8 | 12 | 9 | 0 | 1.0000 | 0.5714 | 0.4000 | 0.1240 |
| 0.85 | 8 | 9 | 12 | 0 | 1.0000 | 0.4286 | 0.4706 | 0.0640 |
| 0.90 | 8 | 8 | 13 | 0 | 1.0000 | 0.3810 | 0.5000 | 0.0305 |
| 0.92 | 6 | 7 | 14 | 2 | 0.7500 | 0.3333 | 0.4615 | 0.0192 |

**Recommended threshold:** 0.8 (Hit Rate: 1.0000, FPR: 0.5714)