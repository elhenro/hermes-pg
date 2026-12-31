"""Embedding generation via Ollama API, with optional PG-backed cache."""

from __future__ import annotations

import hashlib
import logging

import requests

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "nomic-embed-text"
DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_DIMS = 768


def _parse_vec(raw) -> list[float] | None:
    """Parse pgvector return value (str like '[0.1,0.2,...]' or list)."""
    if raw is None:
        return None
    if isinstance(raw, list):
        return [float(x) for x in raw]
    s = str(raw).strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    if not s:
        return None
    return [float(x) for x in s.split(",")]


def _vec_to_str(vec: list[float]) -> str:
    return "[" + ",".join(repr(float(v)) for v in vec) + "]"


class Embedder:
    """Generate embeddings via Ollama's /api/embed endpoint.

    Falls back to /api/embeddings (singular) for Ollama < 0.1.30.

    If `db` is set, embeddings are cached in `embedding_cache` table:
    sha256(text) + model → vector. Cache hits skip the Ollama roundtrip.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        dims: int = DEFAULT_DIMS,
        db=None,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.dims = dims
        self.db = db
        self._embed_url = f"{self.base_url}/api/embed"
        self._embeddings_url = f"{self.base_url}/api/embeddings"
        self.cache_hits = 0
        self.cache_misses = 0

    def attach_cache(self, db) -> None:
        """Wire cache after construction (provider connects db after Embedder init)."""
        self.db = db

    def _cache_get(self, text: str) -> list[float] | None:
        if not self.db:
            return None
        try:
            h = hashlib.sha256(text.encode("utf-8")).hexdigest()
            row = self.db.fetch_one(
                "SELECT embedding FROM embedding_cache WHERE content_hash = %s AND model = %s",
                (h, self.model),
            )
            return _parse_vec(row["embedding"]) if row else None
        except Exception as e:  # noqa: BLE001 - cache must never break embed
            logger.debug("embedding cache read failed: %s", e)
            return None

    def _cache_put(self, text: str, vec: list[float]) -> None:
        if not self.db or not vec:
            return
        try:
            h = hashlib.sha256(text.encode("utf-8")).hexdigest()
            self.db.execute(
                """INSERT INTO embedding_cache (content_hash, model, embedding)
                   VALUES (%s, %s, %s::vector)
                   ON CONFLICT (content_hash, model) DO NOTHING""",
                (h, self.model, _vec_to_str(vec)),
            )
        except Exception as e:  # noqa: BLE001 - cache must never break embed
            logger.debug("embedding cache write failed: %s", e)

    def embed(self, text: str) -> list[float] | None:
        cached = self._cache_get(text)
        if cached is not None:
            self.cache_hits += 1
            return cached
        self.cache_misses += 1
        try:
            resp = requests.post(
                self._embed_url,
                json={"model": self.model, "input": text},
                timeout=30,
            )
            if resp.status_code == 404:
                resp = requests.post(
                    self._embeddings_url,
                    json={"model": self.model, "prompt": text},
                    timeout=30,
                )
                resp.raise_for_status()
                vec = resp.json().get("embedding")
            else:
                resp.raise_for_status()
                embeddings = resp.json().get("embeddings") or []
                vec = embeddings[0] if embeddings else None
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as e:
            logger.warning("Embedding failed: %s", e)
            return None
        if vec:
            self._cache_put(text, vec)
        return vec

    def embed_batch(self, texts: list[str]) -> list[list[float] | None]:
        if not texts:
            return []
        # try cache first
        results: list[list[float] | None] = []
        misses: list[int] = []
        for i, t in enumerate(texts):
            c = self._cache_get(t)
            if c is not None:
                self.cache_hits += 1
                results.append(c)
            else:
                self.cache_misses += 1
                results.append(None)
                misses.append(i)
        if not misses:
            return results
        miss_texts = [texts[i] for i in misses]
        try:
            resp = requests.post(
                self._embed_url,
                json={"model": self.model, "input": miss_texts},
                timeout=60,
            )
            if resp.status_code == 404:
                fresh = [self.embed(t) for t in miss_texts]
            else:
                resp.raise_for_status()
                fresh = resp.json().get("embeddings", [])
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as e:
            logger.warning("Batch embedding failed: %s", e)
            fresh = [None] * len(miss_texts)
        for slot, vec in zip(misses, fresh):
            results[slot] = vec
            if vec:
                self._cache_put(texts[slot], vec)
        return results

    def is_available(self) -> bool:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except requests.RequestException:
            return False
