<div align="center">

<img src="assets/citeguard-logo.svg" alt="CiteGuard Logo" width="120" height="120">

# CiteGuard
### Citation-Verified Hybrid RAG & Semantic Cache Engine

<p align="center">
  <b>Trust the evidence. Verify every citation.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-blue?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Streamlit-1.38%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/Groq-API-orange?style=flat-square&logo=groq&logoColor=white" alt="Groq">
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="MIT License">
</p>

</div>

---

## Overview

**CiteGuard** is a production-grade, citation-verified Hybrid RAG (Retrieval-Augmented Generation) system engineered with integrated Semantic Caching and a CI-ready evaluation harness.

Standard RAG architectures often suffer from silent hallucinations, unverified source attributions, and redundant LLM generation overhead for semantically equivalent queries. CiteGuard solves these challenges by combining dense vector retrieval (FAISS) with sparse keyword search (BM25) via Reciprocal Rank Fusion (RRF), cross-encoder reranking, corpus-scoped semantic caching, and deterministic LLM-as-a-Judge evaluation metrics.

---

## Key Capabilities

- **Page-Aware PDF Ingestion:** PyMuPDF (`fitz`) text extraction with chunking, SHA-256 document hashing, and strict upload security validation.
- **Hybrid Retrieval Stack:** Dense vector search (`faiss-cpu` with local ONNX `fastembed`) + sparse keyword search (`rank-bm25` serialized securely as JSON) combined via Reciprocal Rank Fusion and refined with FlashRank cross-encoder reranking (`ms-marco-MiniLM-L-12-v2`).
- **Corpus-Scoped Semantic Caching:** FAISS vector similarity index coupled with SQLite persistence. Entries are scoped by a global `corpus_hash` to ensure absolute cache invalidation whenever underlying documents change.
- **Grounded LLM Generation:** Groq API integration via LangChain LCEL (`openai/gpt-oss-20b` generation model) enforcing structured output schemas (`CitedResponse`).
- **Citation Verification & Abstention:** Automated verification of source filenames, page numbers, and quoted excerpts against retrieved chunk text. Unsupported queries trigger automatic abstention with explicit reasoning.
- **Evaluation & Benchmarks:** Comprehensive evaluation harness (`evals/`) utilizing deterministic graders and LLM-as-a-Judge (`openai/gpt-oss-120b`).
- **Production API & UI:** FastAPI backend with rate limiting (`slowapi`), security headers, CORS protection, admin API key authentication, and a 3-tab interactive Streamlit web application.

---

## Architecture

```
+-----------------------------------------------------------------+
|                       Streamlit 3-Tab UI                        |
|  (1. Document Management | 2. Ask CiteGuard | 3. Evals Dashboard) |
+-----------------------------------------------------------------+
                                 |
                                 v
+-----------------------------------------------------------------+
|                         FastAPI Backend                         |
|  (/query, /ingest, /health, /healthz, /readyz, /cache/stats, /cache/clear) |
+-----------------------------------------------------------------+
                                 |
         +-----------------------+-----------------------+
         |                                               |
         v                                               v
+------------------+                           +-----------------+
|  Semantic Cache  |                           | CiteGuardPipeline|
| (FAISS + SQLite) |                           +-----------------+
+------------------+                                     |
                                     +-------------------+-------------------+
                                     |                                       |
                                     v                                       v
                             [Hybrid Retrieval]                     [Grounded Generation]
                             - FAISS Dense (ONNX)                   - Groq LCEL Grounded Chain
                             - BM25 Sparse (JSON)                   - CitationVerifier
                             - Reciprocal Rank Fusion               - Abstention Handling
                             - FlashRank Cross-Encoder
```

### Query Lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant User
    participant API as FastAPI /query
    participant Cache as Semantic Cache (FAISS + SQLite)
    participant Retrieval as Hybrid Retrieval & Rerank
    participant Gen as Groq LLM & CitationVerifier

    User->>API: Submit Query (Question, Mode, Use Cache)
    API->>Cache: Lookup query embedding (corpus_hash scoped)
    alt Cache Hit (similarity >= threshold)
        Cache-->>API: Return cached CitedResponse
        API-->>User: Return QueryResponse (cache_hit=true)
    else Cache Miss
        Cache-->>API: Miss
        API->>Retrieval: Retrieve chunks (Naive or Hybrid + Rerank)
        Retrieval-->>API: Return top-k chunks with scores
        API->>Gen: Generate answer with grounded context
        Gen->>Gen: Extract and verify citations against chunks
        Gen-->>API: Return CitedResponse (is_supported, citations)
        API->>Cache: Store response in SQLite & FAISS
        API-->>User: Return QueryResponse (cache_hit=false)
    end
```

---

## Locked Tech Stack

| Technology | Purpose | Role in CiteGuard |
| :--- | :--- | :--- |
| **Python 3.11+** | Core Runtime | Base programming language & async execution |
| **Pydantic v2** | Data Validation | Strict schema definition for all inputs, outputs, and configs (`app/schemas.py`) |
| **FastAPI & Uvicorn** | REST API & ASGI | Backend service hosting OpenAPI docs and middleware |
| **Groq API (`langchain-groq`)** | LLM Generation & Judge | Fast cloud inference using `openai/gpt-oss-20b` & `openai/gpt-oss-120b` |
| **FastEmbed** | Local Embeddings | Zero-bloat local ONNX CPU embeddings (`BAAI/bge-small-en-v1.5`) |
| **FAISS (`faiss-cpu`)** | Vector Search | Dense vector indexing for retrieval and semantic cache similarity |
| **rank-bm25** | Sparse Search | Tokenized keyword corpus, persisted strictly as **JSON** |
| **FlashRank** | Reranking | Cross-encoder reranking (`ms-marco-MiniLM-L-12-v2`) for top-N precision |
| **PyMuPDF (`fitz`)** | PDF Parsing | High-speed document text extraction and page parsing |
| **SQLite3** | Persistent Storage | Parameterized SQL storage for semantic cache entries |
| **SlowAPI** | Rate Limiting | IP-based request throttling on `/query` and `/ingest` endpoints |
| **Streamlit** | Interactive UI | 3-tab web dashboard for document management, querying, and evals |

---

## Evaluation & Benchmarks

CiteGuard's evaluation harness (`evals/`) measures citation precision, source recall, abstention accuracy, and latency across test datasets. Below are the historical benchmark results from the snapshot generated on **December 4, 2026** (`evals/reports/latest_benchmark.md`):

### Naive vs. Hybrid Rerank Comparison

| Metric | naive | hybrid_rerank |
| :--- | :--- | :--- |
| **Citation Precision** | 0.6667 | 0.6667 |
| **Source Recall** | 1.0000 | 0.8333 |
| **Abstention Accuracy** | 0.6667 | 0.6667 |
| **Fact Coverage** | 0.5833 | 0.5833 |
| **P50 Latency** | 654.15 ms | 1761.24 ms |
| **P95 Latency** | 1100.20 ms | 2020.45 ms |

*Interpretation Note:* In this benchmark evaluation run, hybrid retrieval with cross-encoder reranking introduced additional compute latency (~1.76s vs ~654ms P50) and exhibited lower source recall on the test dataset compared to naive dense retrieval. This highlights the architectural trade-off between reranking precision and latency overhead.

### Semantic Cache Threshold Sweep

| Threshold | True Positives (TP) | False Positives (FP) | True Negatives (TN) | False Negatives (FN) | Hit Rate | False Positive Rate (FPR) | Precision |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.80** | 8 | 12 | 9 | 0 | 1.0000 | 0.5714 | 0.4000 |
| **0.85** | 8 | 9 | 12 | 0 | 1.0000 | 0.4286 | 0.4706 |
| **0.90** | 8 | 8 | 13 | 0 | 1.0000 | 0.3810 | 0.5000 |
| **0.92** | 6 | 7 | 14 | 2 | 0.7500 | 0.3333 | 0.4615 |

*Cache Sweep Analysis:* The threshold sweep demonstrates the precision vs. hit-rate trade-off in semantic caching. While lower thresholds (e.g., 0.80) maximize cache hit rates, they also increase false-positive rates due to semantic over-generalization. CiteGuard defaults to `0.85` as a balanced threshold, but deployments requiring strict query precision should tune this parameter based on domain characteristics.

---

## Installation & Environment Setup

### 1. Clone Repository & Set Up Virtual Environment

```bash
git clone https://github.com/your-username/CiteGuard.git
cd CiteGuard

python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux / macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables

CiteGuard requires a local `.env` file for configuration. Create a `.env` file in the root directory and populate it using the variable definitions from `app/config.py`:

```env
# Groq API Configuration (Required for live generation and judge evaluations)
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-20b
GROQ_JUDGE_MODEL=openai/gpt-oss-120b

# Embeddings & Retrieval
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
SEMANTIC_CACHE_THRESHOLD=0.85

# Admin Security (Change default in production!)
ADMIN_API_KEY=change_me_in_production
ALLOWED_ORIGINS=http://localhost:8501
```

*Note:* Never commit `.env` or expose API keys.

### 3. Generate Sample PDFs

```bash
python data/create_sample_docs.py
```

---

## Running Locally

### 1. Start FastAPI Backend

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
*Access interactive API documentation at `http://localhost:8000/docs`.*

### 2. Start Streamlit UI (In a Separate Terminal)

**Windows PowerShell:**
```powershell
.\venv\Scripts\Activate.ps1
$env:API_BASE_URL = "http://127.0.0.1:8000"
streamlit run ui/app.py
```

**Linux / macOS:**
```bash
source venv/bin/activate
export API_BASE_URL="http://127.0.0.1:8000"
streamlit run ui/app.py
```
*Access the Streamlit dashboard at `http://localhost:8501`.*

---

## Docker Deployment

CiteGuard provides a containerized setup via Docker Compose.

1. **Build and Start Services:**
   ```bash
   docker compose up --build -d
   ```

2. **Access Services:**
   - **FastAPI Backend & Docs:** `http://localhost:8000/docs`
   - **Streamlit Web UI:** `http://localhost:8501`

3. **Stop Services:**
   ```bash
   docker compose down
   ```

---

## API Reference

| Endpoint | Method | Description | Authentication | Rate Limit |
| :--- | :--- | :--- | :--- | :--- |
| `/health` | `GET` | Health check status | None | None |
| `/healthz` | `GET` | Liveness probe | None | None |
| `/readyz` | `GET` | Readiness probe (verifies index is loaded) | None | None |
| `/query` | `POST` | Query documents with citation verification | None | 10 / min |
| `/ingest` | `POST` | Upload and index PDF documents (Max 20 MiB/file, <100 MiB combined) | Required (`X-Admin-Key`) | 3 / min |
| `/cache/stats` | `GET` | Retrieve semantic cache metrics & hit counts | None | 20 / min |
| `/cache/clear` | `POST` | Clear all entries from the semantic cache | Required (`X-Admin-Key`) | 5 / min |

---

## Project Structure

```
CiteGuard/
├── CLAUDE.md                    # Architecture blueprint & locked instructions
├── README.md                    # Project documentation
├── requirements.txt             # Pinned python dependencies
├── Dockerfile                   # Container definition
├── docker-compose.yml           # Multi-service orchestration
├── app/
│   ├── main.py                  # FastAPI application factory & middleware
│   ├── config.py                # Pydantic Settings configuration
│   ├── schemas.py               # Pydantic v2 schemas and models
│   ├── api/                     # REST API routers & dependencies
│   ├── ingestion/               # PDF loading, chunking, and text extraction
│   ├── retrieval/               # FAISS dense, BM25 sparse, RRF, and FlashRank reranking
│   ├── cache/                   # FAISS + SQLite semantic cache implementation
│   ├── generation/              # Groq LCEL generator and citation verifier
│   └── pipeline/                # CiteGuardPipeline orchestrator
├── ui/
│   └── app.py                   # 3-tab Streamlit dashboard
├── evals/                       # Evaluation datasets, runners, and LLM judge graders
├── data/                        # Sample PDFs, runtime indexes, and cache storage
└── tests/                       # Comprehensive pytest test suite
```

---

## Testing & CI

Run the complete test suite using pytest:

```python
python -m pytest tests/ -v --tb=short
```

*Reported Verification Result:* **234 passed, 1 skipped, 0 failed** (historical test verification run). Offline tests run successfully without requiring active Groq API credentials.

---

## Limitations & Engineering Trade-offs

- **CPU Embedding Overhead:** Local ONNX embedding generation (`fastembed`) scales linearly with chunk count on CPU, making large corpus ingestion slower than GPU-accelerated pipelines.
- **LLM Dependency & Rate Limits:** Live generation and judge evaluations require a valid Groq API key and are subject to provider rate limits.
- **Semantic Cache Precision:** High similarity thresholds reduce false-positive cache hits but may require exact semantic phrasing for optimal hit rates.
- **Citation Boundaries:** Deterministic citation verification checks quote exactness and source file/page metadata against retrieved chunks, but cannot mathematically verify the absolute factual truth of the underlying source document itself.

---

## License

Distributed under the **MIT License**. See repository structure for details.
