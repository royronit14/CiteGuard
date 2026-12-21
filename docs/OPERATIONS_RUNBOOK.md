# CiteGuard Production Operations Runbook

## 1. Prerequisites and Configuration

### Software Requirements
- **Python:** Python 3.11+
- **Containerization:** Docker Engine 24.0+ and Docker Compose v2.20+
- **Hardware:** Minimum 2 CPU cores, 4GB RAM (8GB+ recommended for ONNX embeddings and model inference caching).

### Environment Variables (`.env`)
Create a `.env` file from `.env.example` with secure production values:
```env
# Groq API Configuration
GROQ_API_KEY=your_secure_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-20b
GROQ_JUDGE_MODEL=openai/gpt-oss-120b

# Security & Secrets (Must be overridden in production)
JWT_SECRET_KEY=your_secure_jwt_secret_at_least_32_characters

# CORS & Environment
ALLOWED_ORIGINS=https://your-frontend-domain.com
APP_ENV=production

# Storage & Retrieval
INDEX_DIR=data/indexes
CACHE_DIR=data/cache
SAMPLE_DOCS_DIR=data/sample_docs
SEMANTIC_CACHE_THRESHOLD=0.94
TOP_K_DENSE=10
TOP_K_SPARSE=10
TOP_N_RERANK=5
CHUNK_SIZE=800
CHUNK_OVERLAP=120
```

---

## 2. First-Time Deployment

1. **Clone and Configure:**
   ```bash
   git clone https://github.com/your-org/CiteGuard.git
   cd CiteGuard
   cp .env.example .env
   # Edit .env with secure production secrets and Groq API key
   ```

2. **Build and Start with Docker Compose:**
   ```bash
   docker compose up --build -d
   ```

3. **Verify Container Health:**
   ```bash
   docker compose ps
   ```

4. **Bootstrap Platform Administrator:**
   ```bash
   docker compose exec api python -m app.auth.cli bootstrap-platform-admin
   ```
   Follow interactive prompts to set the platform admin email and secure password (minimum 15 characters).

5. **Access Services:**
   - **FastAPI Backend & OpenAPI Docs:** `http://localhost:8000/docs`
   - **Next.js Frontend UI:** `http://localhost:3000` (run separately from `frontend/`)

---

## 3. Routine Operations

### Container Lifecycle Commands
- **Start Services:** `docker compose up -d`
- **Stop Services:** `docker compose stop`
- **Restart Services:** `docker compose restart`
- **Rebuild Containers:** `docker compose up --build -d`
- **Inspect Logs:** `docker compose logs -f api`
- **Health Check:** `curl http://localhost:8000/health`
- **Readiness Check:** `curl http://localhost:8000/readyz`

### Backup and Disaster Recovery CLI
CiteGuard provides built-in coordinated backup and restore commands via `app.ops.backup`. 
> **Important Operational Note on Backup Destination:** To satisfy restore pre-conditions (where the target data root must be empty or non-existent), backups should be stored in an external backup directory mounted at `/backups` outside the application data root `/app/data`.

- **Create Coordinated Backup:**
  ```bash
  docker compose run --rm api python -m app.ops.backup create /backups
  ```
- **Verify Backup Integrity:**
  ```bash
  docker compose run --rm api python -m app.ops.backup verify /backups/backup_YYYYMMDD_HHMMSS_<id>
  ```
- **Restore Backup (Target data root must be empty or reinitialized):**
  ```bash
  docker compose run --rm api python -m app.ops.backup restore /backups/backup_YYYYMMDD_HHMMSS_<id> /app/data
  ```

---

## 4. Backup and Disaster Recovery Strategy

### Persistent Storage
CiteGuard utilizes a named Docker volume `citeguard_data:/app/data` to ensure durable persistence across container recreation. This volume stores:
- `data/auth/auth.db`: Identity, tenants, users, sessions, and memberships SQLite database.
- `data/uploads/{tenant_id}/`: Tenant-uploaded source PDF documents.
- `data/indexes/{tenant_id}/`: FAISS dense index files and JSON-serialized BM25 sparse corpora across generations (`CURRENT`, `PREVIOUS`).
- `data/cache/tenant_{tenant_id}_semantic_cache.db`: Tenant semantic cache SQLite databases.

### External Backup Export & Storage Isolation
A backup stored solely within the primary Docker volume or host failure domain is vulnerable to volume corruption or host hardware failure. 
- **Recommended Procedure:** Periodically copy generated backup directories (`backup_YYYYMMDD_HHMMSS_<id>`) from the container volume to an external, protected backup target (e.g. cloud object storage bucket, offsite network share, or secondary vaulted host) using `docker cp` or host-level mounting:
  ```bash
  docker cp citeguard-api:/app/backups/backup_20261213_120000_c2bffc2a /mnt/secure_external_backup/
  ```

### Restore Safety Protocol
1. **Pre-Restore Check:** Stop active write workloads or stop application containers to ensure quiescence.
2. **Target Preparation:** The target data root (`/app/data`) must be empty or reinitialized (e.g. renamed or cleared) before running `restore` because `restore_backup()` strictly rejects non-empty target directories to prevent accidental data overwrites.
3. **Verification:** `restore_backup()` automatically runs `verify_backup()` (checking file existence, SHA-256 manifest checksums, and `PRAGMA integrity_check` on all SQLite databases) prior to staging and promoting the restored data.
4. **Post-Restore Check:** Start services and invoke `curl http://localhost:8000/readyz` to confirm DB connectivity and storage writability.

### SQLite Online Backup Limitations
CiteGuard uses SQLite's online backup API (`sqlite3.Connection.backup()`) to snapshot live databases safely without locking out active writers. However, administrators must note that independent per-database snapshots do not represent a single globally atomic point-in-time snapshot across independent SQLite databases, uploaded PDFs, and filesystem index files simultaneously. During active concurrent ingestions, backup restoration should be performed during maintenance windows with services stopped.

---

## 5. Operational Limitations

- **Single-Process / Single-Worker Architecture:** CiteGuard is optimized for single-node / single-worker Uvicorn execution to safely coordinate in-process SQLite write transactions and memory-mapped FAISS vector indexes. Horizontal multi-worker scaling across multiple container instances without a distributed coordination layer is not currently supported.
- **Process-Local Locks:** In-process `asyncio.Lock` mechanisms synchronize ingestion and query workloads.
- **Resource Consumption:** ONNX CPU embedding generation and FlashRank reranking consume CPU and RAM; container resource limits should be configured accordingly in production environments.
