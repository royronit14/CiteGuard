"""
FastAPI Application Factory for CiteGuard.

Provides the main FastAPI application instance with CORS,
security headers, correlation ID middleware, and API router registration.
"""

import logging
import asyncio
from pathlib import Path
from logging.handlers import RotatingFileHandler
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.api.routes import api_router, limiter
from app.config import get_data_root, get_settings
from app.ops.logging import CorrelationIdMiddleware, JSONLogFormatter

logger = logging.getLogger(__name__)


def configure_logging():
    """Configure root logger with structured JSON formatter and persistent audit logging."""
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    # Avoid duplicate handlers if reloaded
    if not root_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JSONLogFormatter())
        root_logger.addHandler(handler)

    # Configure persistent audit file logger
    audit_logger = logging.getLogger("citeguard.audit")
    if not audit_logger.handlers:
        audit_dir = get_data_root() / "audit"
        try:
            audit_dir.mkdir(parents=True, exist_ok=True)
            audit_file = audit_dir / "audit.log"
            file_handler = RotatingFileHandler(
                audit_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
            )
            file_handler.setFormatter(JSONLogFormatter())
            audit_logger.addHandler(file_handler)
            audit_logger.propagate = True
        except Exception as e:
            root_logger.warning(f"Could not initialize persistent audit file handler: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.shutting_down = False
    from app.auth.db import init_auth_db
    init_auth_db()
    yield
    app.state.shutting_down = True
    from app.api.routes import _active_ingestion_tasks
    if _active_ingestion_tasks:
        logger.info(f"Graceful shutdown: waiting for {len(_active_ingestion_tasks)} active ingestion task(s)...")
        try:
            await asyncio.wait_for(
                asyncio.gather(*_active_ingestion_tasks, return_exceptions=True),
                timeout=30.0
            )
            logger.info("All active ingestion tasks completed successfully during shutdown.")
        except asyncio.TimeoutError:
            logger.error("Graceful shutdown timeout exceeded while waiting for ingestion tasks.")


def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.

    Returns:
        Configured FastAPI application instance.
    """
    configure_logging()
    settings = get_settings()

    # Production startup validation: fail fast if JWT_SECRET_KEY is missing or insecure in production mode
    if settings.app_env.lower() == "production":
        from app.auth.security import get_jwt_secret
        get_jwt_secret()

    app = FastAPI(
        title="CiteGuard API",
        version="1.0.0",
        description=(
            "Citation-Verified Hybrid RAG & Semantic Cache Engine. "
            "Query documents and receive answers with explicit citations."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # CORS Configuration - use ALLOWED_ORIGINS from config
    allowed_origins = settings.allowed_origins
    if isinstance(allowed_origins, str):
        origins_list = [origin.strip() for origin in allowed_origins.split(",")]
    else:
        origins_list = allowed_origins

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    # Correlation ID & Structured Logging Middleware
    app.add_middleware(CorrelationIdMiddleware)

    # Security Headers Middleware
    @app.middleware("http")
    async def add_security_headers(request, call_next):
        """Add security headers to all responses."""
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    # Register API router
    app.include_router(api_router)

    # Configure Rate Limiter
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    return app


# Create application instance for Uvicorn
app = create_app()
