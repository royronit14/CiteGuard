"""API Routes for CiteGuard.

Provides endpoint definitions for health checking, query operations,
and document ingestion.
"""

import asyncio
import hmac
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, Header, UploadFile, status, Request
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.api.dependencies import get_pipeline, reset_pipeline, set_pipeline_instance
from app.config import get_settings
from app.schemas import QueryRequest, QueryResponse, UploadResponse
from app.upload.validator import PDFUploadValidator

api_router = APIRouter(
    prefix="",
    tags=["General"],
)

# Initialize Rate Limiter using client remote address
limiter = Limiter(key_func=get_remote_address)

# In-process lock for query/ingestion synchronization (single-worker only)
_ingest_lock = asyncio.Lock()

# Active worker task tracking for cancellation safety
_active_worker_task: Optional[asyncio.Task] = None
_worker_cancelled = False  # Track if request was cancelled while worker running


@api_router.get(
    "/health",
    summary="Health Check",
    description="Returns the health status of the CiteGuard API.",
    response_description="JSON object with health status",
)
async def health_check() -> dict:
    """
    Health check endpoint.

    Returns:
        dict: Health status with 'status' key.

    Example:
        GET /health
        Response: {"status": "ok"}
    """
    return {"status": "ok"}


def _get_pipeline_safe() -> Optional:
    """
    Get pipeline safely, returning None if unavailable.
    This function is used inside lock context to ensure
    pipeline state is consistent.
    """
    return get_pipeline()


@api_router.post(
    "/query",
    summary="Query documents with citation verification",
    description=(
        "Submit a question and receive an answer grounded in the provided documents. "
        "The response includes citations, confidence scores, and abstention handling "
        "for unsupported queries."
    ),
    response_description="Answer with citations and metadata",
    responses={
        200: {"description": "Successful query response"},
        503: {"description": "Service unavailable - pipeline not initialized"},
        500: {"description": "Internal server error"},
    },
)
@limiter.limit("10/minute")
async def query_endpoint(
    request: Request,
    query_request: QueryRequest,
) -> QueryResponse:
    """
    Execute a citation-verified query against the document corpus.

    The query acquires the ingestion lock to ensure:
    - Pipeline state is consistent during concurrent access
    - No race conditions with ingestion resetting the global pipeline
    - Cache is properly scoped to the current corpus

    Args:
        request: FastAPI request object (required for rate limiting).
        query_request: Validated query request with question, mode, and cache preference.

    Returns:
        QueryResponse with answer, citations, latencies, and metadata.

    Raises:
        HTTPException: 503 if pipeline unavailable, 500 for internal errors.
    """
    # Acquire lock FIRST to synchronize with ingestion
    # Then get pipeline INSIDE the lock scope
    async with _ingest_lock:
        # Get pipeline INSIDE the lock context
        pipeline = get_pipeline()

        # Check pipeline availability
        if pipeline is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Query service unavailable. Please try again later."
            )

        try:
            # Execute query using the pipeline
            response = pipeline.query(
                question=query_request.query,
                mode=query_request.mode,
                use_cache=query_request.use_cache,
            )
            return response

        except ValueError as e:
            # Validation or initialization error
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Query service unavailable. The document index may not be loaded."
            )

        except Exception as e:
            # Unexpected internal error - sanitize response
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"Unexpected error during query: {type(e).__name__}")

            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="An internal error occurred processing your query."
            )


# Constants
MAX_UPLOAD_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_COMBINED_UPLOAD_SIZE_BYTES = 100 * 1024 * 1024  # 100 MB


def verify_admin_key(
    x_admin_key: Optional[str] = Header(None, alias="X-Admin-Key"),
) -> None:
    """
    Dependency to verify admin key for write operations.

    Raises:
        HTTPException: 401 if missing or invalid admin key.
    """
    settings = get_settings()

    # Get the expected admin key from config
    expected_key = settings.admin_api_key

    # Fail closed if admin key is not configured
    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_501_PRECONDITION_FAILED,
            detail="Admin operations are not configured on this server."
        )

    # Use constant-time comparison to prevent timing attacks
    if not x_admin_key or not hmac.compare_digest(x_admin_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing admin credentials."
        )


@api_router.post(
    "/ingest",
    summary="Upload and index PDF documents",
    description=(
        "Upload one or more PDF files for document processing and indexing. "
        "Requires admin authentication via X-Admin-Key header. "
        "File size limit: 10 MB per file. Only PDF files with valid PDF header accepted."
    ),
    response_model=UploadResponse,
    response_description="Upload and ingestion status",
    responses={
        200: {"description": "Successful upload and indexing"},
        400: {"description": "Invalid file or validation error"},
        401: {"description": "Invalid or missing admin credentials"},
        413: {"description": "File too large"},
        500: {"description": "Internal server error"},
    },
)
@limiter.limit("3/minute")
async def ingest_endpoint(
    request: Request,
    files: list[UploadFile] = File(..., description="PDF files to upload"),
    admin_verified: None = Depends(verify_admin_key),
) -> UploadResponse:
    """
    Upload and index PDF documents.

    This endpoint validates uploaded PDFs and indexes them into the document corpus.
    After successful ingestion, the pipeline cache is invalidated so new queries
    will load the updated index.

    Args:
        request: FastAPI request object (required for rate limiting).
        files: List of PDF files to upload and index
        admin_verified: Dependency that verifies X-Admin-Key header

    Returns:
        UploadResponse with success status and metadata

    Raises:
        HTTPException: For validation, authentication, or server errors
    """
    from app.pipeline.orchestrator import CiteGuardPipeline

    settings = get_settings()
    upload_dir = Path(settings.index_dir).parent / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    index_dir = Path(settings.index_dir)

    # Get existing files to prevent duplicates
    existing_files: set[str] = set()
    if index_dir.exists():
        existing_files = {f.name for f in index_dir.glob("*.pdf")}

    saved_paths = []
    validation_errors = []
    total_combined_size = 0

    import time
    t_upload_start = time.perf_counter()

    # Synchronize with queries during ingestion
    async with _ingest_lock:
        # Validate and save each file with streaming disk writes and combined size enforcement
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

            save_path = upload_dir / sanitized
            file_size = 0
            header = b""
            chunk_size = 64 * 1024  # 64KB chunks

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

            # Verify PDF magic bytes
            if len(header) < 4 or header[:4] != b"%PDF":
                validation_errors.append(f"Invalid PDF file '{filename}': missing PDF header")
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

        upload_elapsed = (time.perf_counter() - t_upload_start) * 1000
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"Upload staging complete: {len(saved_paths)} files, {total_combined_size} bytes in {upload_elapsed:.2f}ms")

        # If any validation failed, clean up saved files and return error
        if validation_errors:
            for path in saved_paths:
                if path.exists():
                    path.unlink()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=validation_errors[0]
            )

        if not saved_paths:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No valid PDF files provided"
            )

        try:
            # Save existing index state for rollback on failure
            index_backup_dir = None
            has_existing_index = False

            dense_meta_path = index_dir / "dense_metadata.json"
            if index_dir.exists() and dense_meta_path.exists():
                # Check if we have an existing index to backup
                has_existing_index = True
                import json as json_module

                with open(dense_meta_path, encoding="utf-8") as f:
                    meta = json_module.load(f)
                    # Check if we have valid chunks (chunk_ids list should have content)
                    if meta.get("chunk_ids"):
                        # Create backup directory
                        import tempfile as tf
                        index_backup_dir = tf.mkdtemp(prefix="index_backup_")
                        index_backup_path = Path(index_backup_dir)

                        # Backup existing index files
                        for item in index_dir.iterdir():
                            if item.is_file():
                                shutil.copy2(item, index_backup_path / item.name)

            # Build list of all PDFs to index (saved + existing sample docs + indexed corpus)
            all_pdfs: list[Path] = []

            # Add indexed documents from existing corpus
            if index_dir.exists() and dense_meta_path.exists():
                import json as json_module

                with open(dense_meta_path, encoding="utf-8") as f:
                    meta = json_module.load(f)
                    for chunk_id in meta.get("chunk_ids", []):
                        # Look up chunk info from sparse corpus if available
                        sparse_path = index_dir / "sparse_corpus.json"
                        if sparse_path.exists():
                            with open(sparse_path, encoding="utf-8") as sf:
                                sparse_meta = json_module.load(sf)
                                if chunk_id in sparse_meta.get("chunks", {}):
                                    chunk_info = sparse_meta["chunks"][chunk_id]
                                    if chunk_info.get("source_file"):
                                        pdf_path = index_dir.parent / "uploads" / chunk_info["source_file"]
                                        if pdf_path.exists() and pdf_path not in all_pdfs:
                                            all_pdfs.append(pdf_path)

            # Add uploaded files
            all_pdfs.extend(saved_paths)

            # Add existing sample documents if they exist
            sample_docs_dir = Path(settings.sample_docs_dir)
            if sample_docs_dir.exists():
                for pdf in sample_docs_dir.glob("*.pdf"):
                    if pdf not in all_pdfs:
                        all_pdfs.append(pdf)

            # Remove duplicates while preserving order
            seen = set()
            unique_pdfs = []
            for p in all_pdfs:
                if p not in seen:
                    seen.add(p)
                    unique_pdfs.append(p)
            all_pdfs = unique_pdfs

            if not all_pdfs:
                return UploadResponse(
                    success=False,
                    message="No PDFs available for indexing",
                    total_chunks=0,
                    corpus_updated=False,
                )

            # Use a temporary directory for staging new index
            with tempfile.TemporaryDirectory() as tmpdir:
                tmpdir_path = Path(tmpdir)

                # Copy all PDFs to temp directory
                pdf_copies = []
                for pdf_path in all_pdfs:
                    if pdf_path.exists() and pdf_path.suffix.lower() == ".pdf":
                        dst = tmpdir_path / pdf_path.name
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(pdf_path, dst)
                        pdf_copies.append(dst)

                if not pdf_copies:
                    if index_backup_dir and has_existing_index:
                        # Restore backup on failure
                        for item in Path(index_backup_dir).iterdir():
                            if item.is_file():
                                shutil.copy2(item, index_dir / item.name)
                        shutil.rmtree(index_backup_dir, ignore_errors=True)
                    return UploadResponse(
                        success=False,
                        message="No valid PDFs to index",
                        total_chunks=0,
                        corpus_updated=False,
                    )

                # Cancellation-safe worker lifecycle
                # We need to protect the worker from cancellation and wait for completion
                # before releasing _ingest_lock
                worker_exception: Optional[BaseException] = None
                worker_result: Optional[dict] = None
                worker_pipeline: Optional["CiteGuardPipeline"] = None
                request_cancelled = False

                def run_ingestion():
                    nonlocal worker_result, worker_exception, worker_pipeline
                    try:
                        pipeline = CiteGuardPipeline()
                        worker_result = pipeline.retrieval_service.ingest_and_index(
                            pdf_copies,
                            save_index=True
                        )
                        worker_pipeline = pipeline  # Store for publishing to global
                        return worker_result
                    except BaseException as e:
                        worker_exception = e
                        raise

                # Create an asyncio task that wraps asyncio.to_thread
                # This task will be shielded from external cancellation
                worker_future: asyncio.Future = asyncio.Future()

                async def worker_wrapper():
                    try:
                        result = await asyncio.to_thread(run_ingestion)
                        if not worker_future.done():
                            worker_future.set_result(result)
                    except BaseException as e:
                        if not worker_future.done():
                            worker_future.set_exception(e)

                # Create the worker task
                worker_task = asyncio.create_task(worker_wrapper())
                _active_worker_task = worker_task

                try:
                    # Wait for worker with cancellation protection
                    # asyncio.shield prevents CancelledError from propagating to the worker
                    result = await asyncio.shield(worker_future)
                except asyncio.CancelledError:
                    # Request was cancelled, but we must wait for worker to complete
                    # Keep _ingest_lock held until worker finishes
                    request_cancelled = True

                    # Wait for the worker to complete WITHOUT being cancelled
                    try:
                        result = await asyncio.shield(worker_future)
                    except asyncio.CancelledError:
                        # This shouldn't happen - worker is in to_thread which is not cancellable
                        # But handle it defensively
                        request_cancelled = True

                    # After worker completes, propagate cancellation
                    raise

                finally:
                    _active_worker_task = None

                if result.get("success", False) if isinstance(result, dict) else False:
                    # Clean up backup on success
                    if index_backup_dir:
                        shutil.rmtree(index_backup_dir, ignore_errors=True)

                    # Publish the successfully ingested pipeline to global instance
                    # so subsequent queries can use the loaded index immediately
                    if worker_pipeline is not None:
                        set_pipeline_instance(worker_pipeline)

                    return UploadResponse(
                        success=True,
                        filename=saved_paths[0].name,
                        message=f"Successfully ingested {len(saved_paths)} PDF(s)",
                        total_chunks=result.get("total_chunks", 0) if isinstance(result, dict) else 0,
                        corpus_updated=True,
                    )
                else:
                    # Ingestion failed - restore backup
                    if index_backup_dir and has_existing_index:
                        for item in Path(index_backup_dir).iterdir():
                            if item.is_file():
                                shutil.copy2(item, index_dir / item.name)
                        shutil.rmtree(index_backup_dir, ignore_errors=True)
                    return UploadResponse(
                        success=False,
                        message="Ingestion failed",
                        total_chunks=0,
                        corpus_updated=False,
                    )

        except ValueError as e:
            # Clean up uploaded files on indexing failure
            for path in saved_paths:
                if path.exists():
                    path.unlink()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
        except Exception as e:
            # Clean up uploaded files on indexing failure
            for path in saved_paths:
                if path.exists():
                    path.unlink()

            # Restore index from backup on unexpected failure
            if index_backup_dir and has_existing_index:
                try:
                    for item in Path(index_backup_dir).iterdir():
                        if item.is_file():
                            shutil.copy2(item, index_dir / item.name)
                except Exception:
                    logger = logging.getLogger(__name__)
                    logger.warning("Failed to restore index from backup")

            if index_backup_dir:
                shutil.rmtree(index_backup_dir, ignore_errors=True)

            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"Ingestion failed: {type(e).__name__}")

            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="An internal error occurred processing your upload."
            )


@api_router.get(
    "/healthz",
    summary="Liveness Probe",
    description="Returns liveness status of the CiteGuard API.",
)
async def healthz() -> dict:
    """Liveness probe endpoint."""
    return {"status": "ok"}


@api_router.get(
    "/readyz",
    summary="Readiness Probe",
    description="Returns readiness status of the CiteGuard API and document index.",
)
async def readyz() -> dict:
    """Readiness probe endpoint."""
    pipeline = get_pipeline()
    ready = pipeline is not None and pipeline.retrieval_service.is_ready()
    if not ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service not ready: index not loaded"
        )
    return {"status": "ready"}


@api_router.get(
    "/cache/stats",
    summary="Semantic Cache Statistics",
    description="Returns statistics about the semantic cache entries and hits.",
)
@limiter.limit("20/minute")
async def cache_stats(request: Request) -> dict:
    """Get semantic cache statistics."""
    pipeline = get_pipeline()
    if pipeline is not None and hasattr(pipeline, "semantic_cache"):
        return pipeline.semantic_cache.stats()
    from app.cache.semantic_cache import SemanticCache
    cache = SemanticCache()
    return cache.stats()


@api_router.post(
    "/cache/clear",
    summary="Clear Semantic Cache",
    description="Clears all entries from the semantic cache. Requires X-Admin-Key header.",
)
@limiter.limit("5/minute")
async def cache_clear(
    request: Request,
    admin_verified: None = Depends(verify_admin_key),
) -> dict:
    """Clear semantic cache entries."""
    pipeline = get_pipeline()
    if pipeline is not None and hasattr(pipeline, "semantic_cache"):
        pipeline.semantic_cache.clear()
    else:
        from app.cache.semantic_cache import SemanticCache
        cache = SemanticCache()
        cache.clear()
    return {"success": True, "message": "Semantic cache cleared successfully"}
