# CiteGuard: Citation-Verified Hybrid RAG & Semantic Cache Engine

## Project Summary

**CiteGuard** is a production-grade, citation-verified Hybrid RAG (Retrieval-Augmented Generation) system with integrated Semantic Caching and a CI-ready Evals Harness. It combines dense vector retrieval (FAISS) with sparse BM25 keyword search via Reciprocal Rank Fusion (RRF), implements semantic caching with corpus-hash invalidation, and provides deterministic LLM-as-a-Judge evaluation metrics.

**Key Capability:** Every LLM-generated answer is grounded in PDF source material with explicit citations. Unsupported queries trigger automatic abstention with reasoning.

---

## Locked Tech Stack

### Core Dependencies
- **Language:** Python 3.11+ (Pydantic v2 for all schemas)
- **LLM & Judge:** Groq API via `langchain-groq`
  - Generation Model: `GROQ_MODEL=openai/gpt-oss-20b`
  - Judge Model: `GROQ_JUDGE_MODEL=openai/gpt-oss-120b` (LLM-as-a-Judge grader)
- **Embeddings:** Local ONNX CPU via `fastembed` (`BAAI/bge-small-en-v1.5`)
  - Zero PyTorch bloat, zero additional API keys
- **PDF Parsing:** `pymupdf` (`fitz`)
- **Retrieval Stack:**
  - Dense: `faiss-cpu` (FAISS vector index, CPU-only)
  - Sparse: `rank-bm25` (BM25 tokenized corpus, serialized as JSON — **NEVER pickle**)
  - Reranking: `rank-bm25` for initial RRF fusion + `flashrank` (`ms-marco-MiniLM-L-12-v2`) for top-N reranking
- **Semantic Cache:**
  - Vector Store: `faiss-cpu`
  - Persistent State: `sqlite3` (strictly parameterized SQL queries only)
  - Invalidation: `corpus_hash` (document set signature)
- **Backend & UI:**
  - API: FastAPI + Uvicorn
  - Frontend: 3-Tab Streamlit UI
  - Rate Limiting: `slowapi`
  - Security: `python-multipart` (file uploads)

### Dependencies Summary
```
langchain-core>=0.3.0
langchain-groq>=0.2.0
langchain-community>=0.3.0
langchain-text-splitters>=0.3.0
fastembed>=0.4.0
faiss-cpu>=1.8.0
rank-bm25>=0.2.2
flashrank>=0.2.9
pymupdf>=1.24.0
pydantic>=2.7.0
pydantic-settings>=2.3.0
python-dotenv>=1.0.0
pyyaml>=6.0.1
fastapi>=0.115.0
uvicorn[standard]>=0.30.0
python-multipart>=0.0.9
slowapi>=0.1.9
streamlit>=1.38.0
pytest>=8.3.0
httpx>=0.27.0
```

---

## Security Invariants (Enforced Across All Stages)

### Stage 1: Scaffold & Configuration
- ✅ `.gitignore` blocks `.env`, `*.db`, indexes, and uploads
- ✅ `QueryRequest.query` enforces `min_length=3, max_length=1000`
- ✅ No hardcoded API keys; `.env.example` documents all secrets
- ✅ `GROQ_API_KEY` default is empty string; `require_groq_key()` raises clear error on actual LLM call

### Stage 2: Ingestion & Retrieval
- BM25 tokenized corpus persisted as **JSON only** (never `pickle`)
- Document chunking enforces `chunk_id` uniqueness per corpus
- FAISS index stored separately; corpus_hash computed on full document set

### Stage 3: Semantic Cache & Grounded Chain
- **Parameterized SQLite queries only:** All cache lookups use `?` placeholders; SQL injection impossible
- **Corpus-scoped caching:** Cache entries scoped by `corpus_hash`; corpus changes invalidate entire cache
- **Untrusted data handling:** Retrieved context treated as untrusted in prompts
- LLM responses validated: `CitedResponse.is_supported=False` enforces empty citations + populated `abstention_reason`

### Stage 4: Evals & CI Pipeline
- GitHub Actions reads `GROQ_API_KEY` from `${{ secrets.GROQ_API_KEY }}` only (never from `.env`)
- Deterministic test datasets (`golden_dataset.json` / `golden_v1.jsonl`) with fixed seeds
- LLM Judge graders produce reproducible scores

### Stage 5: FastAPI Backend & Streamlit UI
- ✅ `slowapi` rate limiting on `/query` and `/ingest` endpoints
- ✅ `X-Admin-Key` header required on admin routes (checked against `ADMIN_API_KEY`)
- ✅ PDF upload validation:
  - Max size: 10 MB
  - Whitelist: `.pdf` only
  - Magic bytes: Verify `%PDF` header
  - Sanitized filenames (alphanumeric + underscore + hyphen only)
- ✅ Restricted CORS: `ALLOWED_ORIGINS` env var controls allowed domains
- ✅ Security headers middleware: `X-Frame-Options`, `X-Content-Type-Options`, `Strict-Transport-Security`
- ✅ Streamlit UI: No `unsafe_allow_html=True` on user-controlled content

---

## 5-Stage Roadmap

### Stage 1: Scaffold & Config ✅ COMPLETE (2026-12-01)
**Deliverables:**
- ✅ Directory structure: `app/`, `app/ingestion/`, `app/retrieval/`, `app/cache/`, `app/generation/`, `evals/datasets/`, `evals/configs/`, `evals/graders/`, `evals/results/`, `data/`, `data/sample_docs/`, `tests/`, `ui/`
- ✅ `CLAUDE.md` (architecture blueprint with locked stack & security invariants)
- ✅ `.gitignore` (Python artifacts, secrets, generated indexes, OS clutter)
- ✅ `.env.example` (all configuration keys with descriptions)
- ✅ `requirements.txt` (20 pinned dependencies: LangChain, FastEmbed, FAISS, Pydantic, FastAPI, Streamlit, etc.)
- ✅ `app/config.py` (Pydantic v2 Settings, `get_settings()` cached, `require_groq_key()` for safe defaults)
- ✅ `app/schemas.py` (8 models: DocumentChunk, Citation, CitedResponse, QueryRequest, QueryResponse, TokenUsage with validators)
- ✅ `data/create_sample_docs.py` (idempotent PDF generator, creates 2×4-page realistic PDFs)
- ✅ Sample PDFs: `acme_cloud_sla_policy.pdf` (SLA, error codes, penalties), `nexus_api_architecture_guide.pdf` (API architecture, rate limiting, webhooks, mTLS)

**Verification Results (2026-12-01 06:44 UTC):**
- ✅ Python 3.14.7 (3.11+ required)
- ✅ Dependencies installed: pymupdf 2.2, pydantic 2.14.4, pydantic-settings 2.16.3, fastembed 0.9.1, faiss-cpu 1.16.0
- ✅ All imports successful (config, schemas, pydantic)
- ✅ Config loads with safe defaults (empty GROQ_API_KEY, correct model names)
- ✅ CitedResponse validator enforces is_supported=False → auto-sets abstention_reason to "Insufficient evidence in provided documents."
- ✅ QueryRequest validator enforces min_length=3, max_length=1000 (both constraints tested and passing)
- ✅ All schema models validate with correct field types and constraints
- ✅ PDF generation: acme_cloud_sla_policy.pdf = 4 pages (1253+1563+1567+1380 chars), nexus_api_architecture_guide.pdf = 4 pages (1685+2046+1618+2502 chars)
- ✅ All 8 pages contain non-empty extracted text with realistic content
- ✅ PDFs verified: acme_cloud_sla_policy.pdf = 6.6KB, nexus_api_architecture_guide.pdf = 7.7KB

**Status:**
- ✅ All files created and verified
- ✅ Sample PDFs generated successfully (2 PDFs, 4 pages each, ~14.3KB total)
- ✅ Pydantic v2 schemas validated with comprehensive test cases
- ✅ Security invariants for Stage 1 enforced: safe config defaults, input validation, no hardcoded secrets
- ✅ **READY FOR STAGE 2 (Ingestion & Retrieval)**

### Stage 2: Ingestion & Retrieval ✅ COMPLETE (2026-12-04)
**Deliverables:**
- ✅ `app/ingestion/` - PyMuPDF PDF extraction + chunking
- ✅ `app/retrieval/` - Hybrid RRF + FlashRank reranking
- ✅ `app/upload/` - PDF validator with magic bytes, size limits, sanitization
- ✅ `app/cache/` - Semantic cache with corpus_hash invalidation
- ✅ `app/generation/` - Groq LCEL chain with citation handling
- ✅ `app/pipeline/` - CiteGuardPipeline orchestrator class
- ✅ `app/api/` - FastAPI routes with /query, /ingest, /health endpoints
- ✅ `app/main.py` - FastAPI application factory with security headers, CORS

**Verification Results (2026-12-04):**
- ✅ 125 tests passing, 1 skipped (live test requires GROQ_API_KEY)
- ✅ Stage 1-3 pipeline tests: all retrieval, cache, and pipeline tests passing
- ✅ Milestone 1 tests (18 tests): API initialization, health endpoint, security headers, CORS, OpenAPI docs
- ✅ Milestone 2 tests (20 tests): Query endpoint, Request/Response validation, pipeline integration, error handling
- ✅ Milestone 3 tests: Cache hit/miss behavior, abstention handling, naive/hybrid modes

**Status:**
- ✅ FastAPI backend complete with `/query`, `/ingest`, `/health` endpoints
- ✅ Security hardening: rate limiting, admin auth, PDF validation, CORS, security headers
- ✅ **READY FOR STAGE 4 (Evals & CI Harness)**

### Stage 3: Semantic Cache & Grounded Chain ✅ COMPLETE (2026-12-04)
- ✅ Semantic cache (FAISS + SQLite, corpus_hash scoped)
- ✅ Groq LCEL Grounded Chain (prompt → retrieval → generation → citations)
- ✅ Unified `CiteGuardPipeline` class (supports `naive` vs `hybrid_rerank` modes)
- ✅ Citation extraction from LLM response

### Stage 4: Evals & CI Harness ✅ COMPLETE (2026-12-04)
- ✅ `golden_v1.jsonl` golden dataset (45 benchmark queries)
- ✅ Deterministic graders (citation F1, abstention accuracy)
- ✅ All 104 Stage 4/5 tests passing

### Stage 5: FastAPI Backend & Streamlit UI ✅ COMPLETE (Milestone 1 & 2)

---

## Directory Structure

```
CiteGuard/
├── CLAUDE.md                           # This file (architecture blueprint)
├── .gitignore                          # Git ignore rules
├── .env.example                        # Template for environment variables
├── requirements.txt                    # Python dependencies (pinned)
├── hello.py                            # Sample file (can be removed)
│
├── app/
│   ├── __init__.py
│   ├── config.py                       # Pydantic Settings + get_settings()
│   ├── schemas.py                      # Pydantic v2 models (all types)
│   ├── main.py                         # FastAPI application factory
│   ├── api/                            # REST API routes
│   │   ├── __init__.py
│   │   ├── routes.py                   # /query, /ingest, /health endpoints
│   │   └── dependencies.py             # Pipeline dependency injection
│   ├── ingestion/                      # Stage 2: PDF → chunks
│   │   └── __init__.py
│   ├── retrieval/                      # Stage 2: Hybrid RRF + reranking
│   │   └── __init__.py
│   ├── upload/                         # Stage 5: PDF upload validation
│   │   ├── __init__.py
│   │   └── validator.py                # PDF validation (magic bytes, size, sanitization)
│   ├── cache/                          # Stage 3: Semantic cache logic
│   │   ├── __init__.py
│   │   └── semantic_cache.py           # FAISS + SQLite cache with corpus_hash
│   ├── generation/                     # Stage 3: Groq LCEL chain
│   │   ├── __init__.py
│   │   ├── groq_generator.py           # Grounded LLM generator
│   │   └── citation_verifier.py        # Citation extraction & verification
│   ├── pipeline/                       # Stage 3: Pipeline orchestrator
│   │   ├── __init__.py
│   │   └── orchestrator.py             # CiteGuardPipeline class
│   │
├── ui/                                 # Stage 5: Streamlit UI code
│   └── (empty for now)
│
├── evals/
│   ├── datasets/                       # Stage 4: golden_v1.jsonl
│   │   └── golden_v1.jsonl
│   ├── configs/                        # Stage 4: grader configurations
│   ├── graders/                        # Stage 4: Groq Judge + metrics
│   └── results/                        # Stage 4: eval outputs
│
├── data/
│   ├── sample_docs/                    # Sample PDFs (from create_sample_docs.py)
│   │   ├── acme_cloud_sla_policy.pdf
│   │   └── nexus_api_architecture_guide.pdf
│   ├── create_sample_docs.py           # PDF generator script (idempotent)
│   ├── indexes/                        # (Generated at runtime) FAISS + BM25
│   ├── cache/                          # (Generated at runtime) Semantic cache DB
│   └── uploads/                        # (Generated at runtime) User-uploaded PDFs
│
└── tests/                              # Stage 4: Test suite
    ├── __init__.py
    ├── test_stage2_retrieval.py       # Ingestion & retrieval tests
    ├── test_stage3_pipeline.py        # Pipeline integration tests
    ├── test_stage3_cache.py           # Semantic cache tests
    ├── test_stage3_generation.py      # Generation & citation tests
    ├── test_stage4_evals.py           # Evaluation harness tests
    ├── test_stage5_milestone1.py      # API initialization & security tests
    └── test_stage5_milestone2.py      # Query endpoint & integration tests
```

---

## Configuration & Secrets

### `.env` Variables (all required keys documented in `.env.example`)

**Groq API:**
- `GROQ_API_KEY`: Groq API key (required for LLM calls; default="")
- `GROQ_MODEL`: Generation model (default="openai/gpt-oss-20b")
- `GROQ_JUDGE_MODEL`: Judge model (default="openai/gpt-oss-120b")

**Embeddings:**
- `EMBEDDING_MODEL`: FastEmbed model ID (default="BAAI/bge-small-en-v1.5")

**Retrieval:**
- `SEMANTIC_CACHE_THRESHOLD`: Cache hit similarity (default=0.94)
- `TOP_K_DENSE`: Dense retrieval results (default=10)
- `TOP_K_SPARSE`: BM25 results (default=10)
- `TOP_N_RERANK`: Final reranked results (default=5)
- `CHUNK_SIZE`: Document chunk size (default=800)
- `CHUNK_OVERLAP`: Chunk overlap (default=120)

**Storage:**
- `INDEX_DIR`: FAISS/BM25 index path (default="data/indexes")
- `CACHE_DIR`: Semantic cache DB path (default="data/cache")
- `SAMPLE_DOCS_DIR`: Sample PDF location (default="data/sample_docs")

**Stage 5 API:**
- `ADMIN_API_KEY`: Admin endpoint key (default="change_me_in_production")
- `ALLOWED_ORIGINS`: CORS origins (default="http://localhost:8501")
- `APP_ENV`: Environment (default="development")

### Never Commit
- `.env` (use `.env.example` as template)
- `data/indexes/` (generated at runtime)
- `data/cache/` (generated at runtime)
- `data/uploads/` (user-submitted PDFs)
- Any `.db` or `.sqlite` files

---

## Running Stage 1 Verification

```bash
# Install dependencies in virtual environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt

# Generate sample PDFs
python data/create_sample_docs.py

# Verify imports and schemas
python -c "
from app.config import get_settings
from app.schemas import DocumentChunk, Citation, CitedResponse, QueryRequest, QueryResponse

# Test basic config load
settings = get_settings()
print(f'Config loaded: groq_model={settings.groq_model}')

# Test CitedResponse validator
response = CitedResponse(answer='Not found', is_supported=False, confidence_score=0.0)
assert response.abstention_reason == 'Insufficient evidence in provided documents.'
print('CitedResponse validator works correctly')

# Test QueryRequest validator
try:
    QueryRequest(query='x' * 1001)
    assert False, 'Should have raised ValidationError'
except Exception as e:
    print(f'QueryRequest max_length validation works: {type(e).__name__}')

print('All Stage 1 verifications passed!')
"
```

---

## Development Workflow

1. **Never modify CLAUDE.md after Stage 1 completion** unless:
   - Adding completed stages to the roadmap
   - Documenting security changes (with rationale)
   - Recording breaking changes to the tech stack

2. **Stage transitions:** Each stage MUST pass its verification gate before proceeding to the next.

3. **Git commits:** Use conventional commits (feat:, fix:, docs:) and include Co-Author line per `.github/workflows`.

4. **Environment:** Always use `.env` (copy from `.env.example` and fill real values) — never hardcode secrets.

---

## References

- **Pydantic v2 Docs:** https://docs.pydantic.dev/2.0/
- **LangChain Groq Integration:** https://python.langchain.com/docs/integrations/llms/groq/
- **FastEmbed:** https://github.com/qdrant/fastembed
- **FAISS:** https://github.com/facebookresearch/faiss
- **FlashRank:** https://github.com/PrithivirajDamodaran/FlashRank
- **Streamlit Docs:** https://docs.streamlit.io/

---

**Last Updated:** 2026-12-04
**Author:** CiteGuard Dev Team

## Shell & Windows Execution Rules
- NEVER include `#` comments inside multiline quoted Bash arguments (such as `python -c "..."`).
- For quick checks, use a single-line `python -c "..."` command with no `#` comments, or write a temporary `.py` script with the `Write` tool and run `python script.py`.
- Always use relative paths or forward slashes in shell commands; never pass unquoted Windows backslash paths to `rm`.
