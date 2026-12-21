"""
API Routes for CiteGuard.

Provides endpoint definitions for health checking, authentication, workspace management,
query operations, document ingestion, and semantic cache management.
"""

import asyncio
import hmac
import os
import shutil
import tempfile
import logging
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, Header, UploadFile, status, Request
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.api.dependencies import (
    get_current_user,
    require_platform_admin,
    require_tenant_admin,
    require_tenant_member,
)
from app.config import get_data_root, get_settings
from app.schemas import (
    QueryRequest,
    QueryResponse,
    UploadResponse,
    LoginRequest,
    RegisterRequest,
    SignupRequest,
    WorkspaceCreateRequest,
    InviteRequest,
    DocumentInfo,
    DocumentListResponse,
    DeleteDocumentResponse,
)
from app.upload.validator import PDFUploadValidator
from app.auth.service import (
    AuthService,
    get_tenant_upload_dir,
    get_tenant_index_dir,
    get_tenant_retrieval_service,
    get_tenant_semantic_cache,
)
from app.pipeline.orchestrator import CiteGuardPipeline

logger = logging.getLogger(__name__)

api_router = APIRouter(
    prefix="",
    tags=["General"],
)

def get_rate_limit_key(request: Request) -> str:
    """
    Tenant-aware rate limit key function:
    - If valid Bearer token has tenant_id, key is tenant:<tenant_id>
    - Otherwise fallback to remote IP address.
    """
    auth_header = request.headers.get("Authorization")
    if auth_header and auth_header.startswith("Bearer "):
        token = auth_header.split(" ")[1]
        try:
            from app.auth.security import decode_access_token
            payload = decode_access_token(token)
            tenant_id = payload.get("tenant_id")
            if tenant_id:
                return f"tenant:{tenant_id}"
            sub = payload.get("sub")
            if sub:
                return f"user:{sub}"
        except Exception:
            pass
    return get_remote_address(request)


# Initialize Tenant-Aware Rate Limiter
limiter = Limiter(key_func=get_rate_limit_key)

# Per-tenant lock for query/ingestion synchronization (preserves cross-tenant concurrency)
_ingest_lock = asyncio.Lock()  # Kept for backward compatibility if imported by tests
_tenant_locks: dict[str, asyncio.Lock] = {}
_active_worker_task = None
_active_ingestion_tasks = set()


def _get_tenant_lock(tenant_id: str) -> asyncio.Lock:
    """Return an asyncio.Lock scoped to a single tenant."""
    if tenant_id not in _tenant_locks:
        _tenant_locks[tenant_id] = asyncio.Lock()
    return _tenant_locks[tenant_id]


@api_router.get(
    "/health",
    summary="Health Check",
    description="Returns the health status of the CiteGuard API.",
)
async def health_check() -> dict:
    return {"status": "ok"}


@api_router.get(
    "/healthz",
    summary="Liveness Probe",
    description="Kubernetes/Docker liveness probe.",
)
async def liveness_probe() -> dict:
    return {"status": "alive"}


@api_router.get(
    "/readyz",
    summary="Readiness Probe",
    description="Kubernetes/Docker readiness probe checking DB and storage.",
)
async def readiness_probe() -> dict:
    """
    Readiness probe verifying identity DB connectivity and data root writability.
    """
    import sqlite3
    import uuid
    from app.auth.db import get_auth_db_path

    try:
        auth_db = get_auth_db_path()
        if not auth_db.exists():
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Auth database missing.")

        with sqlite3.connect(auth_db) as conn:
            cursor = conn.execute("SELECT 1;")
            if not cursor.fetchone():
                raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Auth database query failed.")

        data_root = get_data_root()
        data_root.mkdir(parents=True, exist_ok=True)
        probe_file = data_root / f".writability_probe_{uuid.uuid4().hex}"
        try:
            probe_file.write_text("ok", encoding="utf-8")
            if not probe_file.exists():
                raise IOError("Probe file could not be created.")
        finally:
            if probe_file.exists():
                try:
                    probe_file.unlink()
                except Exception:
                    pass

        return {"status": "ready"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Readiness probe failed: {type(e).__name__}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service not ready."
        )


# Authentication & onboarding

@api_router.post(
    "/auth/login",
    summary="User login",
    description="Authenticate user with email and password, returning JWT access token.",
)
@limiter.limit("10/minute")
async def auth_login(request: Request, body: LoginRequest) -> dict:
    auth_service = AuthService()
    try:
        access_token, user_id, tenant_id, role, user_metadata = auth_service.authenticate_user(
            body.email, body.password
        )
        return {
            "access_token": access_token,
            "token_type": "bearer",
            "expires_in": 3600,
            "user": user_metadata,
        }
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(e),
        )
    except Exception as e:
        logger.error(f"Login error: {type(e).__name__}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Authentication failed.",
        )


@api_router.post(
    "/auth/logout",
    summary="User logout",
    description="Revoke the current authentication session.",
)
async def auth_logout(current_user: dict = Depends(get_current_user)) -> dict:
    auth_service = AuthService()
    auth_service.revoke_session(current_user["jti"])
    return {"success": True, "message": "Successfully logged out."}


@api_router.get(
    "/auth/me",
    summary="Get current user profile",
    description="Return identity, role, and workspace metadata for authenticated user.",
)
async def auth_me(current_user: dict = Depends(get_current_user)) -> dict:
    return {
        "user_id": current_user["user_id"],
        "email": current_user["email"],
        "is_platform_admin": current_user["is_platform_admin"],
        "role": current_user["role"],
        "tenant_id": current_user["tenant_id"],
    }


@api_router.post(
    "/auth/register",
    summary="Register new user via invitation",
    description="Create new user account using a valid one-time invitation token.",
)
@limiter.limit("5/minute")
async def auth_register(request: Request, body: RegisterRequest) -> dict:
    auth_service = AuthService()
    try:
        user_id, tenant_id = auth_service.register_user(body.token, body.password)
        return {
            "success": True,
            "message": "Account created successfully. You can now log in.",
            "user_id": user_id,
            "tenant_id": tenant_id,
        }
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except Exception as e:
        logger.error(f"Registration error: {type(e).__name__}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Registration failed.",
        )


@api_router.post(
    "/auth/signup",
    summary="Self-service user signup",
    description="Create a new user account and personal workspace, returning a JWT access token.",
)
@limiter.limit("5/minute")
async def auth_signup(request: Request, body: SignupRequest) -> dict:
    auth_service = AuthService()
    try:
        access_token, user_id, tenant_id, user_metadata = auth_service.signup_user(
            body.email, body.password, body.workspace_name
        )
        return {
            "access_token": access_token,
            "token_type": "bearer",
            "expires_in": 3600,
            "user": user_metadata,
        }
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except Exception as e:
        logger.error(f"Signup error: {type(e).__name__}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Signup failed.",
        )


@api_router.post(
    "/auth/invitations",
    summary="Invite workspace member",
    description="Issue a one-time invitation for a tenant member (tenant_admin only).",
)
@limiter.limit("10/minute")
async def auth_invite_member(
    request: Request,
    body: InviteRequest,
    current_user: dict = Depends(require_tenant_admin),
) -> dict:
    tenant_id = current_user["tenant_id"]
    auth_service = AuthService()
    try:
        raw_token = auth_service.invite_member(tenant_id, body.email, current_user["user_id"])
        return {
            "success": True,
            "message": "Invitation created successfully.",
            "invitation_token": raw_token,
            "email": body.email,
        }
    except Exception as e:
        logger.error(f"Invitation error: {type(e).__name__}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to create invitation.",
        )


@api_router.post(
    "/admin/workspaces",
    summary="Create tenant workspace",
    description="Create a new tenant workspace and issue initial admin invite (platform_admin only).",
)
async def admin_create_workspace(
    body: WorkspaceCreateRequest,
    current_user: dict = Depends(require_platform_admin),
) -> dict:
    auth_service = AuthService()
    try:
        tenant_id, tenant_name, raw_token = auth_service.create_workspace(
            body.admin_email, body.workspace_name, current_user["user_id"]
        )
        return {
            "success": True,
            "tenant_id": tenant_id,
            "workspace_name": tenant_name,
            "admin_email": body.admin_email,
            "invitation_token": raw_token,
        }
    except Exception as e:
        logger.error(f"Workspace creation error: {type(e).__name__}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )


# Core tenant-scoped endpoints

@api_router.post(
    "/query",
    summary="Query documents with citation verification",
    response_model=QueryResponse,
)
@limiter.limit("10/minute")
async def query_endpoint(
    request: Request,
    query_request: QueryRequest,
    current_user: dict = Depends(require_tenant_member),
) -> QueryResponse:
    tenant_id = current_user["tenant_id"]

    async with _get_tenant_lock(tenant_id):
        retrieval_service = get_tenant_retrieval_service(tenant_id)
        semantic_cache = get_tenant_semantic_cache(tenant_id)

        if not retrieval_service.is_ready():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Query service unavailable. The document index may not be loaded for this workspace."
            )

        pipeline = CiteGuardPipeline(
            retrieval_service=retrieval_service,
            semantic_cache=semantic_cache,
        )

        try:
            response = await asyncio.to_thread(
                pipeline.query,
                question=query_request.query,
                mode=query_request.mode,
                use_cache=query_request.use_cache,
            )
            return response

        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Query service unavailable. The document index may not be loaded."
            )
        except Exception as e:
            logger.error(f"Unexpected error during query: {type(e).__name__}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="An internal error occurred processing your query."
            )


MAX_UPLOAD_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_COMBINED_UPLOAD_SIZE_BYTES = 100 * 1024 * 1024  # 100 MB


@api_router.post(
    "/ingest",
    summary="Upload and index PDF documents",
    response_model=UploadResponse,
)
@limiter.limit("3/minute")
async def ingest_endpoint(
    request: Request,
    files: list[UploadFile] = File(..., description="PDF files to upload"),
    current_user: dict = Depends(require_tenant_member),
) -> UploadResponse:
    if getattr(request.app.state, "shutting_down", False):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server is shutting down. New ingestion requests are not accepted."
        )

    tenant_id = current_user["tenant_id"]
    upload_dir = get_tenant_upload_dir(tenant_id)
    index_dir = get_tenant_index_dir(tenant_id)

    existing_files: set[str] = set()
    if index_dir.exists():
        # Check files in tenant upload dir or index dir
        existing_files = {f.name for f in upload_dir.glob("*.pdf")}

    saved_paths = []
    validation_errors = []
    total_combined_size = 0

    import time
    t_upload_start = time.perf_counter()

    current_task = asyncio.current_task()
    if current_task:
        _active_ingestion_tasks.add(current_task)

    try:
        async with _get_tenant_lock(tenant_id):
            for upload_file in files:
                filename = upload_file.filename or "unknown.pdf"
                ext = Path(filename).suffix.lower()
                if ext != ".pdf":
                    validation_errors.append(f"Invalid file type: {ext}. Only .pdf files are allowed")
                    continue

                sanitized = PDFUploadValidator._sanitize_filename(filename)
                if not sanitized:
                    validation_errors.append("Invalid filename")
                    continue

                if sanitized in existing_files:
                    validation_errors.append(f"A file named '{sanitized}' already exists")
                    continue

                save_path = upload_dir / f".staging_{sanitized}"
                final_path = upload_dir / sanitized
                file_size = 0
                header = b""
                chunk_size = 64 * 1024

                try:
                    with open(save_path, "wb") as f:
                        while True:
                            chunk = await upload_file.read(chunk_size)
                            if not chunk:
                                break
                            file_size += len(chunk)
                            total_combined_size += len(chunk)

                            if file_size > MAX_UPLOAD_SIZE_BYTES:
                                validation_errors.append(f"File '{filename}' exceeds maximum size of 20 MB")
                                break

                            if total_combined_size >= MAX_COMBINED_UPLOAD_SIZE_BYTES:
                                validation_errors.append("Combined upload size exceeds 100 MB limit")
                                break

                            if len(header) < 4:
                                header += chunk[:4 - len(header)]

                            f.write(chunk)
                except Exception as e:
                    validation_errors.append(f"Error reading file {filename}: {type(e).__name__}")
                    if save_path.exists():
                        try:
                            save_path.unlink()
                        except Exception:
                            pass
                    continue

                if validation_errors:
                    if save_path.exists():
                        try:
                            save_path.unlink()
                        except Exception:
                            pass
                    break

                if len(header) < 4 or header[:4] != b"%PDF":
                    validation_errors.append(f"Invalid file '{filename}': missing PDF header")
                    if save_path.exists():
                        try:
                            save_path.unlink()
                        except Exception:
                            pass
                    continue

                if file_size == 0:
                    validation_errors.append(f"File '{filename}' is empty")
                    if save_path.exists():
                        try:
                            save_path.unlink()
                        except Exception:
                            pass
                    continue

                saved_paths.append(save_path)
                existing_files.add(sanitized)

            if validation_errors:
                for path in saved_paths:
                    if path.exists():
                        path.unlink()
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=validation_errors[0]
                )

            # Validate newly uploaded PDFs are readable and contain extractable text before promoting to upload_dir
            from app.ingestion.pdf_loader import extract_pdf_text
            promoted_paths = []
            for p in saved_paths:
                try:
                    extracted = await asyncio.to_thread(extract_pdf_text, p)
                    if extracted.get("total_chars", 0) == 0:
                        raise ValueError("PDF contains no extractable text")
                except Exception:
                    import gc
                    gc.collect()
                    for sp in saved_paths:
                        if sp.exists():
                            try:
                                sp.unlink()
                            except Exception:
                                pass
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Invalid PDF '{p.name.removeprefix('.staging_')}': unreadable or empty PDF",
                    )

            for p in saved_paths:
                final_p = upload_dir / p.name.removeprefix(".staging_")
                os.replace(p, final_p)
                promoted_paths.append(final_p)
            saved_paths = promoted_paths

            # Ingest and index entire tenant corpus (preserving previously uploaded PDFs)
            try:
                retrieval_service = get_tenant_retrieval_service(tenant_id)
                old_corpus_hash = retrieval_service.corpus_hash
                pdf_paths_to_ingest = sorted(upload_dir.glob("*.pdf"))
                result = await asyncio.to_thread(
                    retrieval_service.ingest_and_index,
                    pdf_paths_to_ingest,
                    save_index=True
                )

                if old_corpus_hash and old_corpus_hash != result.get("corpus_hash"):
                    semantic_cache = get_tenant_semantic_cache(tenant_id)
                    await asyncio.to_thread(semantic_cache.invalidate_corpus, old_corpus_hash)

                return UploadResponse(
                    success=True,
                    filename=", ".join([p.name for p in saved_paths]),
                    message=f"Successfully ingested {result['total_chunks']} chunks into tenant workspace.",
                    total_chunks=result["total_chunks"],
                    corpus_updated=True,
                )
            except ValueError as e:
                for path in saved_paths:
                    if path.exists():
                        try:
                            path.unlink()
                        except Exception:
                            pass
                logger.warning(f"Invalid PDF content during ingestion for tenant {tenant_id}: {e}")
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid PDF document: {e}"
                )
            except Exception as e:
                for path in saved_paths:
                    if path.exists():
                        try:
                            path.unlink()
                        except Exception:
                            pass
                logger.error(f"Ingestion/Indexing failed for tenant {tenant_id}: {e}")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Ingestion failed: {type(e).__name__}"
                )
    finally:
        if current_task:
            _active_ingestion_tasks.discard(current_task)


@api_router.get(
    "/documents",
    summary="List tenant documents",
    response_model=DocumentListResponse,
)
async def list_documents_endpoint(current_user: dict = Depends(require_tenant_member)) -> DocumentListResponse:
    tenant_id = current_user["tenant_id"]
    upload_dir = get_tenant_upload_dir(tenant_id)
    retrieval_service = get_tenant_retrieval_service(tenant_id)

    indexed_sources: set[str] = set()
    total_chunks = 0
    if retrieval_service.is_ready() and retrieval_service.retriever.chunks_map:
        total_chunks = len(retrieval_service.retriever.chunks_map)
        indexed_sources = {c.source_file for c in retrieval_service.retriever.chunks_map.values()}

    docs = []
    if upload_dir.exists():
        for pdf in sorted(upload_dir.glob("*.pdf"), key=lambda p: p.name.lower()):
            if pdf.is_file():
                docs.append(
                    DocumentInfo(
                        filename=pdf.name,
                        size_bytes=pdf.stat().st_size,
                        indexed=pdf.name in indexed_sources,
                    )
                )

    return DocumentListResponse(
        documents=docs,
        total_documents=len(docs),
        total_chunks=total_chunks,
        corpus_hash=retrieval_service.corpus_hash,
    )


@api_router.delete(
    "/documents/{filename}",
    summary="Delete a tenant document and update index",
    response_model=DeleteDocumentResponse,
)
async def delete_document_endpoint(
    filename: str,
    current_user: dict = Depends(require_tenant_member),
) -> DeleteDocumentResponse:
    tenant_id = current_user["tenant_id"]
    sanitized = PDFUploadValidator._sanitize_filename(filename)
    if not sanitized:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid filename.")

    upload_dir = get_tenant_upload_dir(tenant_id)
    target_path = (upload_dir / sanitized).resolve()
    if target_path.parent != upload_dir.resolve() or not target_path.exists() or not target_path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document '{sanitized}' not found.")

    async with _get_tenant_lock(tenant_id):
        if not target_path.exists():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document '{sanitized}' not found.")

        target_path.unlink()
        retrieval_service = get_tenant_retrieval_service(tenant_id)
        old_corpus_hash = retrieval_service.corpus_hash
        remaining_pdfs = sorted(upload_dir.glob("*.pdf"))

        total_chunks = 0
        if remaining_pdfs:
            result = await asyncio.to_thread(
                retrieval_service.ingest_and_index,
                remaining_pdfs,
                save_index=True,
            )
            total_chunks = result["total_chunks"]
        else:
            retrieval_service.corpus_hash = None
            retrieval_service._is_loaded = False
            retrieval_service.retriever.chunks_map = {}
            index_dir = get_tenant_index_dir(tenant_id)
            if index_dir.exists():
                for ptr in ("CURRENT", "PREVIOUS"):
                    p = index_dir / ptr
                    if p.exists():
                        p.unlink()
                gens = index_dir / "generations"
                if gens.exists():
                    shutil.rmtree(gens, ignore_errors=True)

        if old_corpus_hash:
            semantic_cache = get_tenant_semantic_cache(tenant_id)
            await asyncio.to_thread(semantic_cache.invalidate_corpus, old_corpus_hash)

        return DeleteDocumentResponse(
            success=True,
            filename=sanitized,
            message=f"Deleted '{sanitized}' and updated workspace index.",
            remaining_documents=len(remaining_pdfs),
            total_chunks=total_chunks,
        )


@api_router.get(
    "/cache/stats",
    summary="Get tenant semantic cache statistics",
)
async def cache_stats_endpoint(current_user: dict = Depends(require_tenant_admin)) -> dict:
    tenant_id = current_user["tenant_id"]
    semantic_cache = get_tenant_semantic_cache(tenant_id)
    stats = semantic_cache.stats()
    return {"tenant_id": tenant_id, "cache_dir": str(semantic_cache.cache_dir), **stats}


@api_router.post(
    "/cache/clear",
    summary="Clear tenant semantic cache",
)
async def cache_clear_endpoint(current_user: dict = Depends(require_tenant_admin)) -> dict:
    tenant_id = current_user["tenant_id"]
    semantic_cache = get_tenant_semantic_cache(tenant_id)
    # Clear cache DB table
    import sqlite3
    with sqlite3.connect(semantic_cache.db_path) as conn:
        conn.execute("DELETE FROM cache_entries")
        conn.commit()
    semantic_cache._rebuild_faiss_index()
    return {"success": True, "message": "Tenant semantic cache cleared successfully."}


@api_router.get(
    "/version",
    summary="Get application version",
    description="Return application name, version, and source revision.",
)
async def version_endpoint() -> dict:
    import os
    return {
        "name": "CiteGuard",
        "version": "1.0.0",
        "revision": os.getenv("CITEGUARD_REVISION", "unknown"),
    }
