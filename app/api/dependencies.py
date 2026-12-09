"""
Dependency injection for CiteGuard API endpoints.

Provides application-scoped pipeline instance for reuse across multiple requests.
"""

from functools import lru_cache
from typing import Optional

from app.pipeline.orchestrator import CiteGuardPipeline
from app.retrieval.service import RetrievalService


# Global pipeline instance - lazily initialized
_pipeline: Optional[CiteGuardPipeline] = None


def get_pipeline() -> Optional[CiteGuardPipeline]:
    """
    Get the global CiteGuard pipeline instance.

    Returns:
        CiteGuardPipeline instance or None if not initialized.
        The pipeline is initialized lazily on first access.

    Note:
        Returns None if the pipeline cannot be initialized (e.g., no index loaded).
        This allows endpoints to handle this gracefully.
    """
    global _pipeline

    if _pipeline is None:
        try:
            # Create pipeline with default initialization
            # The pipeline will initialize defaults for retrieval_service, semantic_cache,
            # and grounded_generator if not provided
            _pipeline = CiteGuardPipeline()
        except Exception as e:
            # Log error but don't raise - let endpoint handle gracefully
            import logging
            logging.getLogger(__name__).warning(f"Failed to initialize pipeline: {e}")
            return None

    return _pipeline


def reset_pipeline() -> None:
    """
    Reset the global pipeline instance.

    Useful for testing or when corpus/index is reloaded.
    """
    global _pipeline
    _pipeline = None


# For testing - allows overriding the pipeline
@lru_cache(maxsize=1)
def get_test_pipeline() -> CiteGuardPipeline:
    """
    Get pipeline instance for testing purposes.

    Creates a fresh pipeline without caching across tests.
    """
    return CiteGuardPipeline()


def set_pipeline_instance(pipeline: CiteGuardPipeline) -> None:
    """
    Set a specific pipeline instance (useful for testing).

    Args:
        pipeline: Pipeline instance to use globally.
    """
    global _pipeline
    _pipeline = pipeline