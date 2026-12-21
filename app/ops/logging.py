"""
Structured JSON Logging and Request Correlation Middleware for CiteGuard.

Provides correlation IDs, context tracking via contextvars, JSON log formatting,
and security audit logging.
"""

import logging
import json
import uuid
import time
import re
from datetime import datetime, timezone
from contextvars import ContextVar
from typing import Optional
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

# Context variables for request-scoped logging
request_id_var: ContextVar[str] = ContextVar("request_id", default="none")
tenant_id_var: ContextVar[str] = ContextVar("tenant_id", default="none")
user_id_var: ContextVar[str] = ContextVar("user_id", default="none")


class JSONLogFormatter(logging.Formatter):
    """Format log records as structured JSON including correlation and tenant context."""

    def format(self, record: logging.LogRecord) -> dict | str:
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id_var.get(),
            "tenant_id": tenant_id_var.get(),
            "user_id": user_id_var.get(),
        }
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_entry)


class CorrelationIdMiddleware(BaseHTTPMiddleware):
    """Middleware to inject X-Request-ID and track request correlation context."""

    async def dispatch(self, request: Request, call_next) -> Response:
        req_id = request.headers.get("X-Request-ID")
        if not req_id or len(req_id) > 64 or not re.match(r'^[a-zA-Z0-9_\-]+$', req_id):
            req_id = f"req_{uuid.uuid4().hex[:12]}"

        token = request_id_var.set(req_id)
        tenant_token = tenant_id_var.set("none")
        user_token = user_id_var.set("none")

        start_time = time.perf_counter()

        # Attempt to extract tenant/user if Authorization header present (non-blocking)
        auth_header = request.headers.get("Authorization")
        if auth_header and auth_header.startswith("Bearer "):
            try:
                token_str = auth_header.split(" ")[1]
                from app.auth.security import decode_access_token
                payload = decode_access_token(token_str)
                if payload.get("sub"):
                    user_id_var.set(payload["sub"])
                if payload.get("tenant_id"):
                    tenant_id_var.set(payload["tenant_id"])
            except Exception:
                pass

        try:
            response = await call_next(request)
            duration_ms = (time.perf_counter() - start_time) * 1000
            response.headers["X-Request-ID"] = req_id

            logging.getLogger("citeguard.access").info(
                f"{request.method} {request.url.path} completed with status {response.status_code} in {duration_ms:.2f}ms"
            )
            return response
        except Exception as e:
            duration_ms = (time.perf_counter() - start_time) * 1000
            logging.getLogger("citeguard.error").error(
                f"Unhandled exception during {request.method} {request.url.path}: {type(e).__name__}"
            )
            raise
        finally:
            request_id_var.reset(token)
            tenant_id_var.reset(tenant_token)
            user_id_var.reset(user_token)


def log_security_audit_event(
    event_name: str,
    outcome: str,
    actor_user_id: Optional[str] = None,
    tenant_id: Optional[str] = None,
    target_id: Optional[str] = None,
    reason: Optional[str] = None,
) -> None:
    """Log structured security audit event."""
    audit_logger = logging.getLogger("citeguard.audit")
    event_data = {
        "event_type": "security_audit",
        "event_name": event_name,
        "outcome": outcome,
        "actor_user_id": actor_user_id or user_id_var.get(),
        "tenant_id": tenant_id or tenant_id_var.get(),
        "target_id": target_id,
        "reason": reason,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id_var.get(),
    }
    audit_logger.info(json.dumps(event_data))
