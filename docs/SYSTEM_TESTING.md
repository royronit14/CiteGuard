# CiteGuard System Testing (SAT) Guide

## Overview
The System Acceptance Test (SAT) harness launches and tests the actual running CiteGuard FastAPI application process against an isolated data root (`.system-test-runs/<run-id>/data`), ensuring end-to-end execution of authentication, tenant isolation, ingestion, hybrid retrieval, generation, caching, and recovery.

## Test Profiles
Run system tests via the runner script with selectable profiles:

- **`core`**: Startup, health/readiness, authentication, tenant isolation, PDF ingestion, and cache behavior without requiring external Groq API calls.
- **`live`**: Actual Groq API integration (requires valid `GROQ_API_KEY`).
- **`recovery`**: Backup creation, verification, and restoration validation.
- **`all`**: Runs all executable profiles.

## Execution Command
```bash
python scripts/run_system_tests.py --profile core
```

## Reports & Artifacts
Each run creates a unique timestamped directory under `.system-test-runs/`, producing:
- `report.json` (Structured test results and timing metrics)
- `report.md` (Human-readable markdown summary)
- `app.log` (Captured API subprocess logs)
- Sanitized test artifacts
