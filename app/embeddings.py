"""Process-wide embedding loader supporting hosted Gemini API and local FastEmbed."""

import logging
import threading
import time
from typing import Iterable, Iterator, Optional

import httpx
import numpy as np

from app.config import get_settings

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_embedders: dict[tuple[str, str, int], object] = {}

_GEMINI_BATCH_SIZE = 100
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_MAX_RETRIES = 5


class GeminiEmbedder:
    """Lightweight REST client for Google Gemini batchEmbedContents (zero ONNX RAM)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        output_dimensionality: int = 768,
        timeout: float = 60.0,
    ):
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini."
            )
        self.api_key = api_key
        self.model = model.removeprefix("models/")
        self.output_dimensionality = output_dimensionality
        self.url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:batchEmbedContents"
        )
        self._client = httpx.Client(timeout=timeout)

    def embed(self, texts: Iterable[str]) -> Iterator[np.ndarray]:
        items = list(texts)
        if not items:
            return

        model_ref = f"models/{self.model}"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

        for i in range(0, len(items), _GEMINI_BATCH_SIZE):
            batch = items[i : i + _GEMINI_BATCH_SIZE]
            payload = {
                "requests": [
                    {
                        "model": model_ref,
                        "content": {"parts": [{"text": text}]},
                        "outputDimensionality": self.output_dimensionality,
                    }
                    for text in batch
                ]
            }
            response = None
            for attempt in range(_MAX_RETRIES + 1):
                response = self._client.post(self.url, headers=headers, json=payload)
                if response.status_code == 200:
                    break
                if response.status_code not in _RETRYABLE_STATUS_CODES or attempt == _MAX_RETRIES:
                    raise RuntimeError(
                        f"Gemini embedding request failed ({response.status_code}): "
                        f"{response.text[:300]}"
                    )
                retry_after = response.headers.get("retry-after")
                try:
                    delay = float(retry_after) if retry_after else min(2.0 ** attempt, 30.0)
                except ValueError:
                    delay = min(2.0 ** attempt, 30.0)
                logger.warning(
                    f"Gemini embedding returned {response.status_code}; "
                    f"retrying batch in {delay:.1f}s (attempt {attempt + 1}/{_MAX_RETRIES})"
                )
                time.sleep(delay)
            data = response.json()
            embeddings = data.get("embeddings", [])
            if len(embeddings) != len(batch):
                raise RuntimeError(
                    f"Gemini embedding count mismatch: expected {len(batch)}, "
                    f"got {len(embeddings)}"
                )
            for item in embeddings:
                yield np.array(item["values"], dtype=np.float32)


def get_shared_embedder(model_name: Optional[str] = None):
    """Return a cached embedder instance based on EMBEDDING_PROVIDER."""
    settings = get_settings()
    provider = settings.embedding_provider.strip().lower()

    if provider == "gemini":
        name = settings.gemini_embedding_model
        dim = settings.gemini_embedding_dim
        key = ("gemini", name, dim)
    else:
        name = model_name or settings.embedding_model
        dim = 0
        key = ("local", name, dim)

    embedder = _embedders.get(key)
    if embedder is not None:
        return embedder

    with _lock:
        embedder = _embedders.get(key)
        if embedder is None:
            if provider == "gemini":
                logger.info(
                    f"Initializing GeminiEmbedder: {name} (dim={dim})"
                )
                embedder = GeminiEmbedder(
                    api_key=settings.gemini_api_key,
                    model=name,
                    output_dimensionality=dim,
                )
            else:
                from fastembed import TextEmbedding

                logger.info(f"Loading shared FastEmbed model: {name}")
                embedder = TextEmbedding(model=name)
            _embedders[key] = embedder
        return embedder
