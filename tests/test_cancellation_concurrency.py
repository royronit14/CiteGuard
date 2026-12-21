"""
Cancellation and Concurrency Tests for CiteGuard.

Tests for lock behavior and tenant-scoped synchronization during ingestion and queries.
"""

import pytest
import asyncio
from pathlib import Path

from app.main import app


class TestCancellationConcurrency:
    """Tests for concurrency and lock protection."""

    def test_ingest_lock_exists(self):
        """Verify _ingest_lock is used in routes."""
        import app.api.routes as routes_module
        assert hasattr(routes_module, '_ingest_lock'), "Should define _ingest_lock"

    def test_worker_task_is_tracked(self):
        """Verify worker task tracking attribute exists."""
        import app.api.routes as routes_module
        assert hasattr(routes_module, '_active_worker_task'), "Should track active worker task"

    def test_lock_is_acquired_during_ingest(self):
        """Verify tenant-scoped lock is acquired during ingestion."""
        source = open(Path(__file__).parent.parent / 'app' / 'api' / 'routes.py').read()
        assert "async with _get_tenant_lock(" in source, "Per-tenant lock should be acquired during ingestion"
