"""
FastAPI Application Factory for CiteGuard.

Provides the main FastAPI application instance with CORS,
security headers, and API router registration.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.api.routes import api_router, limiter
from app.config import get_settings


def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.

    Returns:
        Configured FastAPI application instance.
    """
    settings = get_settings()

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
    )

    # CORS Configuration - use ALLOWED_ORIGINS from config
    # Handle both string and list formats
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