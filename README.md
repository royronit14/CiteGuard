<div align="center">

<img src="assets/citeguard-logo.svg" alt="CiteGuard Logo" width="110" height="110">

# CiteGuard
### Citation-Verified Hybrid RAG & Semantic Cache Engine

<p align="center">
  <b>Trust the evidence. Verify every citation.</b>
</p>

<p align="center">
  <a href="https://cite-guard-theta.vercel.app"><b>Live Demo →</b></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-blue?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Next.js-App%20Router-000000?style=flat-square&logo=next.js&logoColor=white" alt="Next.js">
  <img src="https://img.shields.io/badge/Groq-API-orange?style=flat-square&logo=groq&logoColor=white" alt="Groq">
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="MIT License">
</p>

</div>

---

## Overview

**CiteGuard** is a multi-tenant, citation-verified Hybrid RAG (Retrieval-Augmented Generation) engine deployed with a **FastAPI** backend on **Render** and a **Next.js** client on **Vercel**.

Standard RAG prototypes often hallucinate claims, cite the wrong page, or re-run expensive LLM calls for near-identical questions. CiteGuard addresses this with:

- **Hybrid Retrieval:** Dense vector search (FAISS) fused with sparse keyword search (BM25 persisted as JSON) via Reciprocal Rank Fusion (RRF), with optional FlashRank cross-encoder reranking (`ENABLE_RERANKER`).
- **Pluggable Low-Memory Embeddings:** Shared thread-safe embedder loader (`app/embeddings.py`) supporting hosted **Google Gemini Embeddings** (`gemini-embedding-001`, 768-dim, batching + retry/backoff) for lightweight 512 MB production deploys, and local ONNX **FastEmbed** (`BAAI/bge-small-en-v1.5`) for offline testing/CI.
- **Citation Verification & Abstention:** Structured LLM output (`CitedResponse`) checked deterministically against retrieved filenames, pages, and quotes. Unsupported questions abstain instead of guessing.
- **Corpus-Scoped Semantic Caching:** FAISS + SQLite cache keyed by tenant and `corpus_hash`, automatically invalidated whenever a tenant's document corpus changes.
- **Multi-Tenant Security:** Argon2 password hashing (`pwdlib[argon2]`), JWT authentication with server-side session revocation, per-tenant physical storage isolation, atomic index generation commits, rate limiting (`slowapi`), and structured audit logging.

---

## Architecture

```mermaid
flowchart TD
    UI["Next.js Client (Vercel)"] --> API["FastAPI Backend (Render - Docker)"]
    API --> AUTH["Auth & Session Store (SQLite + JWT + Argon2)"]
    API --> CACHE["Tenant Semantic Cache (FAISS + SQLite)"]
    API --> PIPE["CiteGuard Pipeline"]
    PIPE --> ING["PDF Ingestion (PyMuPDF + Chunking)"]
    PIPE --> EMB["Shared Embedder (Gemini API / Local FastEmbed)"]
    PIPE --> RET["Hybrid Retrieval (FAISS + BM25 + RRF + optional FlashRank)"]
    PIPE --> GEN["Groq Generation + Citation Verifier"]
```

---

## Tech Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Backend** | Python 3.11+, FastAPI, Uvicorn, Pydantic v2 | REST API, validation, rate limiting, security headers |
| **Frontend** | Next.js, TypeScript, Tailwind CSS | Auth, PDF upload, grounded Q&A, citation inspection |
| **Auth** | PyJWT, `pwdlib[argon2]`, SQLite | Registration, login, session revocation, tenant scoping |
| **PDF Parsing** | PyMuPDF (`fitz`) | Page-aware text extraction with SHA-256 deduplication |
| **Embeddings** | Gemini API (`gemini-embedding-001`) / FastEmbed ONNX | Hosted 768-dim REST embeddings (prod) & local ONNX (offline CI) |
| **Retrieval** | FAISS CPU, `rank-bm25`, FlashRank (optional) | Dense + sparse search, RRF fusion, optional cross-encoder reranking |
| **Cache** | FAISS + SQLite | Per-tenant, corpus-hash-scoped semantic caching |
| **LLM** | Groq (`langchain-groq`) | `openai/gpt-oss-20b` generation, `openai/gpt-oss-120b` eval judge |
| **Deploy / CI** | Render, Vercel, Docker, GitHub Actions | Dockerized API on Render + Next.js client on Vercel |

---

## Evaluation Snapshot

Results from `evals/reports/latest_benchmark.md` (December 4, 2026) — **37 golden RAG cases** (`evals/datasets/golden_dataset.json`) and **29 cache threshold pairs** (`evals/cache_threshold_pairs.json`):

| Metric | Naive Dense | Hybrid + Rerank |
| :--- | :---: | :---: |
| Citation Precision | 0.6667 | 0.6667 |
| Source Recall | 1.0000 | 0.8333 |
| Abstention Accuracy | 0.6667 | 0.6667 |
| Fact Coverage | 0.5833 | 0.5833 |
| P50 Latency | 654.15 ms | 1761.24 ms |
| P95 Latency | 1100.20 ms | 2020.45 ms |

**Semantic Cache Threshold Sweep** (`0.85` default):

| Threshold | TP | FP | TN | FN | Hit Rate | FPR | Precision |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.80 | 8 | 12 | 9 | 0 | 1.0000 | 0.5714 | 0.4000 |
| 0.85 | 8 | 9 | 12 | 0 | 1.0000 | 0.4286 | 0.4706 |
| 0.90 | 8 | 8 | 13 | 0 | 1.0000 | 0.3810 | 0.5000 |
| 0.92 | 6 | 7 | 14 | 2 | 0.7500 | 0.3333 | 0.4615 |

*Production Note:* Repeated live queries hit the semantic cache in **~43 ms** (~175 ms hybrid retrieval on cache miss with Gemini embeddings).

---

## Quick Start (Local)

### 1. Backend (FastAPI)

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -r requirements.lock
cp .env.example .env  # set GROQ_API_KEY and JWT_SECRET_KEY (min 32 chars)
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

API docs: `http://localhost:8000/docs`

### 2. Frontend (Next.js)

```bash
cd frontend
cp .env.example .env.local  # NEXT_PUBLIC_API_URL=http://localhost:8000
npm ci
npm run dev
```

App UI: `http://localhost:3000`

### 3. Docker Compose (Backend Only)

```bash
docker compose up --build -d
```

---

## API Overview

| Endpoint | Method | Description | Auth |
| :--- | :--- | :--- | :--- |
| `/health`, `/healthz`, `/readyz` | `GET` | Health, liveness, and readiness probes | Public |
| `/auth/signup`, `/auth/login`, `/auth/logout`, `/auth/me` | `POST` / `GET` | Account registration, login, session revocation | Public / JWT |
| `/documents`, `/documents/{doc_id}` | `GET` / `DELETE` | List and delete the authenticated user's documents | JWT |
| `/ingest` | `POST` | Upload and index PDFs (per-tenant atomic publish) | JWT |
| `/query` | `POST` | Hybrid RAG query with citation verification & cache | JWT |
| `/cache/stats`, `/cache/clear` | `GET` / `POST` | Inspect or clear tenant semantic cache | Tenant Admin |
| `/admin/workspaces` | `POST` | Create a new tenant workspace | Platform Admin |

---

## Deployment (Render + Vercel)

- **Live Demo:** [https://cite-guard-theta.vercel.app](https://cite-guard-theta.vercel.app)
- **Backend (Render — Docker):**
  - Health Check Path: `/readyz`
  - Required Environment Variables:
    - `APP_ENV=production`
    - `PORT=8000`
    - `JWT_SECRET_KEY` (generated, min 32 chars)
    - `GROQ_API_KEY`
    - `GROQ_MODEL=openai/gpt-oss-20b`
    - `ALLOWED_ORIGINS=https://cite-guard-theta.vercel.app`
    - `EMBEDDING_PROVIDER=gemini`
    - `GEMINI_API_KEY` (Google AI Studio key for hosted 768-dim embeddings)
    - `ENABLE_RERANKER=false` (recommended on 512 MB instances to avoid local FlashRank RAM spikes)
    - `CITEGUARD_DATA_ROOT=/app/data` (attach a persistent disk at `/app/data` to keep PDFs, indexes, and auth DB across restarts)
- **Frontend (Vercel):**
  - Root Directory: `frontend/`
  - Environment Variable (`Config`): `NEXT_PUBLIC_API_URL=https://citeguard-api.onrender.com`

---

## Project Structure

```text
CiteGuard/
├── app/                   # FastAPI backend
│   ├── api/               # Routes, dependencies, middleware
│   ├── auth/              # Argon2, JWT, SQLite sessions, CLI
│   ├── cache/             # FAISS + SQLite semantic cache
│   ├── embeddings.py      # Shared embedder (Gemini REST API / local FastEmbed)
│   ├── generation/        # Groq generator & citation verifier
│   ├── ingestion/         # PyMuPDF extraction & chunking
│   ├── ops/               # Backup, restore, and audit logging
│   ├── pipeline/          # End-to-end RAG orchestrator
│   └── retrieval/         # FAISS, BM25 (JSON), RRF, optional FlashRank
├── frontend/              # Next.js (App Router) + TypeScript client
├── evals/                 # Datasets, graders, and benchmark reports
├── docs/                  # Deployment, backup, and ops runbooks
├── scripts/               # System test & smoke test runners
├── tests/                 # Unit, integration, and system tests
├── Dockerfile             # Backend container image (Render)
├── docker-compose.yml     # Local API container setup
├── render.yaml            # Render deployment blueprint
└── requirements.lock      # Locked Python 3.11 dependencies
```

---

## Engineering Trade-offs & Known Limits

- **Single-Host Architecture:** SQLite, local FAISS, and JSON BM25 keep deployment zero-infra and cheap for an MVP, but limit horizontal multi-instance scaling.
- **512 MB Production Mode:** Setting `EMBEDDING_PROVIDER=gemini` and `ENABLE_RERANKER=false` keeps RAM well under 512 MB on Render Starter by offloading embeddings and skipping local cross-encoder reranking.
- **Large Synchronous Ingestion:** Uploading very large PDFs (e.g., 1,000+ pages) in a single synchronous `/ingest` request can still hit free-tier embedding rate limits or HTTP request timeouts.
- **Token Storage:** The Next.js client stores JWTs in `localStorage` for cross-origin MVP simplicity; server-side session revocation is enforced on logout.

---

## License

MIT — see [LICENSE](LICENSE).
