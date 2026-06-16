from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

_MODEL_NAME = "BAAI/bge-small-en-v1.5"
_CACHE_PATH = Path(".embeddings_cache.pkl")


class Embedder:
    def __init__(self, cache_path: Path = _CACHE_PATH):
        self._model = SentenceTransformer(_MODEL_NAME)
        self._cache_path = cache_path
        self._cache: dict[str, list[float]] = self._load_cache()

    def encode_batch(self, texts: list[str]) -> list[list[float]]:
        missing = [t for t in texts if t not in self._cache]
        if missing:
            vecs = self._model.encode(missing, batch_size=64, show_progress_bar=False)
            for text, vec in zip(missing, vecs):
                self._cache[text] = vec.tolist()
            self._save_cache()
        return [self._cache[t] for t in texts]

    def encode_single(self, text: str) -> list[float]:
        return self.encode_batch([text])[0]

    def get_model(self) -> SentenceTransformer:
        return self._model

    def _load_cache(self) -> dict[str, list[float]]:
        if self._cache_path.exists():
            try:
                return pickle.loads(self._cache_path.read_bytes())
            except Exception:
                pass
        return {}

    def _save_cache(self):
        self._cache_path.write_bytes(pickle.dumps(self._cache))
