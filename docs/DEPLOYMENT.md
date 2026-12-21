# CiteGuard Deployment Guide (Render + Vercel)

## 1. Backend on Render (FastAPI + Persistent Disk)
CiteGuard uses SQLite (`auth.db`, per-tenant `semantic_cache.db`), FAISS indexes, BM25 JSON, and uploaded PDFs. Because Render's default container filesystem is ephemeral, a **Persistent Disk** is required.

1. Connect this repository in Render and select **Blueprint** (`render.yaml`) or create a **Web Service**:
   - **Runtime**: Python `3.11`
   - **Build Command**: `pip install --upgrade pip && pip install -r requirements.lock`
   - **Start Command**: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path**: `/readyz`
   - **Persistent Disk**: Mount at `/var/data` (10 GB+)
2. Set required Environment Variables in Render:
   - `APP_ENV=production`
   - `CITEGUARD_DATA_ROOT=/var/data`
   - `JWT_SECRET_KEY=<64-char random hex>` (auto-generated in `render.yaml`)
   - `GROQ_API_KEY=<your-groq-api-key>`
   - `ALLOWED_ORIGINS=https://<your-vercel-domain>.vercel.app`

> **Note**: Keep a single Uvicorn worker (`--workers 1`) so per-tenant in-process locks and FAISS/SQLite state remain consistent.

## 2. Frontend on Vercel (Next.js)
1. Import this repository in Vercel and set **Root Directory** to `frontend`.
2. Framework Preset: **Next.js** (`frontend/vercel.json` configures `npm ci` and `npm run build`).
3. Set Environment Variable in Vercel:
   - `NEXT_PUBLIC_API_URL=https://<your-render-service>.onrender.com` (no trailing slash)
4. Deploy, then copy your Vercel production URL into Render's `ALLOWED_ORIGINS`.
