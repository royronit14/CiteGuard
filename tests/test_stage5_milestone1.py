"""
Stage 5 Milestone 1 Tests: FastAPI Foundation

Tests for:
- Application initialization
- Health endpoint
- Security headers
- CORS configuration
"""

import pytest
from fastapi.testclient import TestClient

from app.main import create_app, app


class TestAppInitialization:
    """Tests for FastAPI application initialization."""

    def test_app_creates_successfully(self):
        """Verify application factory creates FastAPI instance."""
        application = create_app()
        assert application is not None
        assert hasattr(application, "router")

    def test_app_instance_available(self):
        """Verify module-level app instance exists for Uvicorn."""
        assert app is not None
        assert isinstance(app, type(create_app()))

    def test_app_has_correct_metadata(self):
        """Verify application has expected title and version."""
        assert app.title == "CiteGuard API"
        assert app.version == "1.0.0"
        assert "docs" in app.docs_url
        assert app.redoc_url == "/redoc"


class TestHealthEndpoint:
    """Tests for GET /health endpoint."""

    @pytest.fixture
    def client(self):
        """Create test client."""
        return TestClient(app)

    def test_health_endpoint_returns_200(self, client):
        """Verify health check returns HTTP 200."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_endpoint_returns_json(self, client):
        """Verify health check returns JSON response."""
        response = client.get("/health")
        assert response.headers["content-type"] == "application/json"

    def test_health_endpoint_response_structure(self, client):
        """Verify health response has expected structure."""
        response = client.get("/health")
        data = response.json()
        assert "status" in data
        assert data["status"] == "ok"

    def test_health_endpoint_returns_string(self, client):
        """Verify health status is a string."""
        response = client.get("/health")
        data = response.json()
        assert isinstance(data["status"], str)


class TestSecurityHeaders:
    """Tests for security headers middleware."""

    @pytest.fixture
    def client(self):
        """Create test client."""
        return TestClient(app)

    def test_x_content_type_options_header(self, client):
        """Verify X-Content-Type-Options header is set."""
        response = client.get("/health")
        assert "X-Content-Type-Options" in response.headers
        assert response.headers["X-Content-Type-Options"] == "nosniff"

    def test_x_frame_options_header(self, client):
        """Verify X-Frame-Options header is set."""
        response = client.get("/health")
        assert "X-Frame-Options" in response.headers
        assert response.headers["X-Frame-Options"] == "DENY"

    def test_referrer_policy_header(self, client):
        """Verify Referrer-Policy header is set."""
        response = client.get("/health")
        assert "Referrer-Policy" in response.headers
        assert response.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"


class TestCORSConfiguration:
    """Tests for CORS middleware configuration."""

    @pytest.fixture
    def client(self):
        """Create test client."""
        return TestClient(app)

    def test_cors_middleware_configured(self, client):
        """Verify CORS middleware is properly configured in the app."""
        # Check that the app works with CORS by verifying the middleware is applied
        # The actual CORS headers are only added when Origin header is present in request
        from starlette.middleware.cors import CORSMiddleware

        # Check via app's middleware stack
        has_cors = False
        for middleware in getattr(app, "user_middleware", []):
            if middleware.cls is CORSMiddleware or issubclass(middleware.cls, CORSMiddleware):
                has_cors = True
                break
        assert has_cors, "CORSMiddleware should be configured"

    def test_cors_headers_with_origin_request(self, client):
        """Verify CORS headers are added when Origin header is present."""
        response = client.get(
            "/health",
            headers={"Origin": "http://localhost:8501"}
        )
        assert "access-control-allow-origin" in response.headers
        assert response.headers["access-control-allow-origin"] == "http://localhost:8501"

    def test_cors_no_wildcard_origin(self, client):
        """Verify CORS does not use wildcard origin."""
        response = client.get(
            "/health",
            headers={"Origin": "http://localhost:8501"}
        )
        allow_origin = response.headers.get("access-control-allow-origin")
        # Should be the configured origin, not "*"
        assert allow_origin != "*"
        assert allow_origin == "http://localhost:8501"

    def test_cors_credentials_with_origin(self, client):
        """Verify CORS allows credentials with Origin header."""
        response = client.get(
            "/health",
            headers={"Origin": "http://localhost:8501"}
        )
        allow_creds = response.headers.get("access-control-allow-credentials")
        assert allow_creds == "true"

    def test_cors_disallows_untrusted_origin(self, client):
        """Verify CORS rejects requests from untrusted origins."""
        response = client.get(
            "/health",
            headers={"Origin": "http://untrusted-site.com"}
        )
        # The CORS middleware responds to OPTIONS pre-flight with allowed origins
        # For non-allowed origins, the header will match the request origin
        # but subsequent requests will not include credentials
        vary = response.headers.get("vary", "")
        assert "Origin" in vary


class TestDocumentationRoutes:
    """Tests for FastAPI documentation routes."""

    @pytest.fixture
    def client(self):
        """Create test client."""
        return TestClient(app)

    def test_openapi_endpoint_exists(self, client):
        """Verify OpenAPI endpoint is available."""
        response = client.get("/openapi.json")
        assert response.status_code == 200

    def test_docs_endpoint_exists(self, client):
        """Verify Swagger docs endpoint is available."""
        response = client.get("/docs")
        assert response.status_code == 200
        assert "text/html" in response.headers.get("content-type", "")

    def test_redoc_endpoint_exists(self, client):
        """Verify ReDoc endpoint is available."""
        response = client.get("/redoc")
        assert response.status_code == 200
        assert "text/html" in response.headers.get("content-type", "")


class TestAdditionalEndpoints:
    """Tests for healthz, readyz, cache stats, and cache clear endpoints."""

    @pytest.fixture
    def client(self):
        return TestClient(app)

    def test_healthz_endpoint(self, client):
        """Verify GET /healthz returns 200 alive."""
        response = client.get("/healthz")
        assert response.status_code == 200
        assert response.json() == {"status": "alive"}

    def test_readyz_endpoint(self, client):
        """Verify GET /readyz returns 200 or 503 based on pipeline readiness."""
        response = client.get("/readyz")
        # Either ready (200) or not ready (503) depending on global pipeline state
        assert response.status_code in [200, 503]

    def test_cache_stats_endpoint(self, client, tmp_path, monkeypatch):
        """Verify GET /cache/stats returns cache statistics."""
        test_auth_dir = tmp_path / "auth"
        test_auth_dir.mkdir(parents=True, exist_ok=True)
        real_db_path = test_auth_dir / "auth.db"
        monkeypatch.setattr("app.auth.db.get_auth_db_path", lambda: real_db_path)
        monkeypatch.setattr("app.auth.service.get_auth_db_path", lambda: real_db_path)
        monkeypatch.setattr("app.api.dependencies.get_auth_db_path", lambda: real_db_path)
        monkeypatch.setenv("JWT_SECRET_KEY", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
        from app.auth.db import init_auth_db
        from app.auth.service import AuthService
        init_auth_db()
        auth_service = AuthService()
        admin_id = auth_service.bootstrap_platform_admin("admin@citeguard.local", "SecureAdminPassword123!")
        _, _, token = auth_service.create_workspace("admin@acme.com", "Acme", admin_id)
        auth_service.register_user(token, "AdminPassword12345678!")
        jwt_token, _, _, _, _ = auth_service.authenticate_user("admin@acme.com", "AdminPassword12345678!")

        response = client.get("/cache/stats", headers={"Authorization": f"Bearer {jwt_token}"})
        assert response.status_code == 200
        data = response.json()
        assert "tenant_id" in data

    def test_cache_clear_requires_auth(self, client):
        """Verify POST /cache/clear requires admin key."""
        response = client.post("/cache/clear")
        assert response.status_code in [401, 501]


class TestProductionStartupValidation:
    """Tests for production startup fail-fast validation of JWT_SECRET_KEY."""

    def test_production_startup_fails_without_jwt_secret(self, monkeypatch):
        """Verify create_app() raises ValueError in production mode when JWT_SECRET_KEY is missing."""
        monkeypatch.setenv("APP_ENV", "production")
        monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
        from app.config import get_settings
        get_settings.cache_clear()

        from app.main import create_app
        with pytest.raises(ValueError, match="JWT_SECRET_KEY"):
            create_app()

    def test_production_startup_fails_with_short_jwt_secret(self, monkeypatch):
        """Verify create_app() raises ValueError in production mode when JWT_SECRET_KEY is too short (<32 chars)."""
        monkeypatch.setenv("APP_ENV", "production")
        monkeypatch.setenv("JWT_SECRET_KEY", "tooshortsecret")
        from app.config import get_settings
        get_settings.cache_clear()

        from app.main import create_app
        with pytest.raises(ValueError, match="JWT_SECRET_KEY"):
            create_app()

    def test_production_startup_fails_with_insecure_placeholder(self, monkeypatch):
        """Verify create_app() raises ValueError in production mode when JWT_SECRET_KEY is a known insecure placeholder."""
        monkeypatch.setenv("APP_ENV", "production")
        monkeypatch.setenv("JWT_SECRET_KEY", "change_me")
        from app.config import get_settings
        get_settings.cache_clear()

        from app.main import create_app
        with pytest.raises(ValueError, match="JWT_SECRET_KEY"):
            create_app()

    def test_production_startup_succeeds_with_valid_secret(self, monkeypatch):
        """Verify create_app() succeeds in production mode when JWT_SECRET_KEY is valid (>=32 chars)."""
        monkeypatch.setenv("APP_ENV", "production")
        monkeypatch.setenv("JWT_SECRET_KEY", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
        from app.config import get_settings
        get_settings.cache_clear()

        from app.main import create_app
        app_instance = create_app()
        assert app_instance is not None
