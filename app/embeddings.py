"""Process-wide shared FastEmbed model loader."""

import logging
import threading
from typing import Optional

from fastembed import TextEmbedding

from app.config import get_settings

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_embedders: dict[str, TextEmbedding] = {}


def get_shared_embedder(model_name: Optional[str] = None) -> TextEmbedding:
    """Return a cached TextEmbedding instance for the given model name."""
    name = model_name or get_settings().embedding_model
    embedder = _embedders.get(name)
    if embedder is not None:
        return embedder
    with _lock:
        embedder = _embedders.get(name)
        if embedder is None:
            logger.info(f"Loading shared FastEmbed model: {name}")
            embedder = TextEmbedding(model=name)
            _embedders[name] = embedder
        return embedder
