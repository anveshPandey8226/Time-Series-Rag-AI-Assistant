from __future__ import annotations

import json
from pathlib import Path

import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from .signal_detector import ScoredEvent

_COLLECTION_NAME = "events"
_CHROMA_PATH = ".chromadb"


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


class VectorStore:
    def __init__(self, persist_dir: str = _CHROMA_PATH):
        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._bm25: BM25Okapi | None = None
        self._bm25_events: list[ScoredEvent] = []

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def upsert_all(self, scored: list[ScoredEvent], embeddings: list[list[float]]):
        ids, docs, metas, vecs = [], [], [], []
        for se, emb in zip(scored, embeddings):
            ev = se.event
            ids.append(str(ev.event_id))
            docs.append(ev.content)
            metas.append({
                "event_id": ev.event_id,
                "timestamp_iso": ev.timestamp.isoformat(),
                "source": ev.source,
                "signal_score": round(float(se.signal_score), 4),
                "signal_type": se.signal_type.value,
                "days_before_scenario": round(float(ev.days_before_scenario), 2),
                "keyphrases": json.dumps(se.keyphrases),
                "persons": json.dumps(se.persons),
            })
            vecs.append(emb)

        # Upsert in batches of 100 (ChromaDB limit)
        batch = 100
        for i in range(0, len(ids), batch):
            self._collection.upsert(
                ids=ids[i:i+batch],
                documents=docs[i:i+batch],
                metadatas=metas[i:i+batch],
                embeddings=vecs[i:i+batch],
            )

        # Build BM25 index
        self._bm25_events = scored
        corpus = [_tokenize(se.event.content) for se in scored]
        self._bm25 = BM25Okapi(corpus)

    # ------------------------------------------------------------------
    # Semantic search
    # ------------------------------------------------------------------

    def semantic_search(
        self,
        query_embedding: list[float],
        n_results: int = 50,
        where: dict | None = None,
    ) -> list[dict]:
        kwargs: dict = {"query_embeddings": [query_embedding], "n_results": n_results}
        if where:
            kwargs["where"] = where
        result = self._collection.query(
            include=["documents", "metadatas", "distances"],
            **kwargs,
        )
        hits = []
        for doc, meta, dist in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            hits.append({
                "event_id": meta["event_id"],
                "content": doc,
                "metadata": meta,
                "cosine_sim": max(0.0, 1.0 - dist),
            })
        return hits

    # ------------------------------------------------------------------
    # BM25 search
    # ------------------------------------------------------------------

    def bm25_search(self, tokens: list[str], n_results: int = 50) -> list[dict]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:n_results]
        return [
            {
                "event_id": self._bm25_events[idx].event.event_id,
                "bm25_score": float(score),
                "scored_event": self._bm25_events[idx],
            }
            for idx, score in ranked
            if score > 0
        ]

    # ------------------------------------------------------------------
    # Fetch by id
    # ------------------------------------------------------------------

    def get_by_ids(self, event_ids: list[int]) -> list[dict]:
        result = self._collection.get(
            ids=[str(eid) for eid in event_ids],
            include=["documents", "metadatas"],
        )
        return [
            {"event_id": m["event_id"], "content": d, "metadata": m}
            for d, m in zip(result["documents"], result["metadatas"])
        ]
