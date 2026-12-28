from __future__ import annotations

from typing import TYPE_CHECKING, Sequence
from collections import OrderedDict
import hashlib
import threading
import os
import time

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """Thin wrapper around a local HuggingFace embedding model.

    Uses ``BAAI/bge-m3`` by default — multilingual, strong on biomedical text,
    runs entirely offline.  The SentenceTransformer is imported lazily so the
    backend process can start even when the heavy ML stack is not installed.
    """

    def __init__(self, model_name: str = "BAAI/bge-m3") -> None:
        self.model_name = model_name
        self._lock = threading.RLock()
        self._cache = OrderedDict()
        self._model: SentenceTransformer | None = None  # type: ignore[valid-type]

    @property
    def model(self) -> "SentenceTransformer":
        with self._lock:
            if self._model is None:
                import torch
                from sentence_transformers import SentenceTransformer
                torch.set_num_threads(max(1, int(os.getenv("RAG_THREADS", "4"))))
                opts = dict(device="cpu", trust_remote_code=False)
                try:
                    self._model = SentenceTransformer(self.model_name, local_files_only=True, **opts)
                except OSError:
                    if os.getenv("HF_HUB_OFFLINE") == "1":
                        raise
                    self._model = SentenceTransformer(self.model_name, **opts)
            return self._model

    @property
    def dim(self) -> int:
        return self.model.get_embedding_dimension()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of documents. Returns list of embedding vectors."""
        if not texts:
            return []
        embeddings = self.model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=8,
        )
        return [emb.tolist() for emb in embeddings]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        # Process-local, bounded cache of vectors only. Never store raw queries on disk.
        key = hashlib.sha256(query.encode("utf8")).digest()
        with self._lock:
            now = time.monotonic()
            for old in [k for k, (until, _) in self._cache.items() if until <= now]:
                del self._cache[old]
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key][1].tolist()
            emb = self.model.encode(query, normalize_embeddings=True, show_progress_bar=False)
            self._cache[key] = (time.monotonic() + 300, emb)
            if len(self._cache) > 128:
                self._cache.popitem(last=False)
            return emb.tolist()
