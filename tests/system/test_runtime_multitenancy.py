"""
SAT-03: Physical and Logical Tenant Isolation Tests.
"""

import pytest
from app.auth.service import AuthService, get_tenant_retrieval_service, get_tenant_semantic_cache


def test_tenant_physical_storage_isolation():
    """Verify that distinct tenants have physically isolated storage paths."""
    t1 = "tenant_sat_a"
    t2 = "tenant_sat_b"

    svc_1 = get_tenant_retrieval_service(t1)
    svc_2 = get_tenant_retrieval_service(t2)

    cache_1 = get_tenant_semantic_cache(t1)
    cache_2 = get_tenant_semantic_cache(t2)

    assert svc_1.index_dir != svc_2.index_dir
    assert t1 in str(svc_1.index_dir)
    assert t2 in str(svc_2.index_dir)

    assert cache_1.db_path != cache_2.db_path
    assert t1 in str(cache_1.db_path)
    assert t2 in str(cache_2.db_path)
