from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import yake
from keybert import KeyBERT

from ..indexing.signal_detector import ScoredEvent, SignalType
from ..indexing.vector_store import VectorStore
from ..indexing.embedder import Embedder


class QueryIntent(str, Enum):
    URGENCY = "URGENCY"        # "what should I focus on today"
    RISK = "RISK"              # "commitments at risk of missing"
    BEHAVIORAL = "BEHAVIORAL"  # "procrastinating"
    TOPIC = "TOPIC"            # "summarize UIE proposal"


_INTENT_KEYWORDS: dict[QueryIntent, list[str]] = {
    QueryIntent.URGENCY: ["focus", "today", "priority", "now", "this morning"],
    QueryIntent.RISK: ["risk", "missing", "commitment", "at risk", "deadline"],
    QueryIntent.BEHAVIORAL: ["procrastinat", "avoiding", "keep putting off", "delay", "slip"],
    QueryIntent.TOPIC: ["summarize", "summary", "everything about", "related to", "tell me about"],
}


def classify_intent(query: str) -> QueryIntent:
    q = query.lower()
    scores: dict[QueryIntent, int] = {i: 0 for i in QueryIntent}
    for intent, kws in _INTENT_KEYWORDS.items():
        for kw in kws:
            if kw in q:
                scores[intent] += 1
    return max(scores, key=lambda i: scores[i])


@dataclass
class RetrievedEvent:
    scored_event: ScoredEvent
    rrf_score: float
    bm25_rank: int | None = None
    semantic_rank: int | None = None


def _rrf(rank: int | None, k: int = 60) -> float:
    if rank is None:
        return 0.0
    return 1.0 / (k + rank)


class HybridSelector:
    TOP_K = 25
    _ZS_YAKE = yake.KeywordExtractor(n=2, top=8, dedupLim=0.7)

    def __init__(self, vector_store: VectorStore, embedder: Embedder, kb_model: KeyBERT):
        self._vs = vector_store
        self._embedder = embedder
        self._kb = kb_model

    # ------------------------------------------------------------------
    # Main entry
    # ------------------------------------------------------------------

    def select(
        self,
        query: str,
        all_scored: list[ScoredEvent],
        top_k: int = TOP_K,
    ) -> tuple[list[RetrievedEvent], dict]:
        intent = classify_intent(query)

        # Stage 1: dynamic keyword extraction
        query_tokens = self._extract_query_keywords(query)

        # Stage 2: BM25 match
        bm25_hits = self._vs.bm25_search(query_tokens, n_results=50)
        bm25_rank_map: dict[int, int] = {
            h["event_id"]: rank for rank, h in enumerate(bm25_hits)
        }

        # Stage 3: semantic search
        q_emb = self._embedder.encode_single(query)
        semantic_hits = self._vs.semantic_search(q_emb, n_results=50)
        semantic_rank_map: dict[int, int] = {
            h["event_id"]: rank for rank, h in enumerate(semantic_hits)
        }

        # Stage 4: RRF merge over union of candidates
        all_candidate_ids = set(bm25_rank_map) | set(semantic_rank_map)
        scored_map: dict[int, ScoredEvent] = {se.event.event_id: se for se in all_scored}

        candidates: list[RetrievedEvent] = []
        for eid in all_candidate_ids:
            se = scored_map.get(eid)
            if se is None or se.signal_type == SignalType.NOISE:
                continue
            b_rank = bm25_rank_map.get(eid)
            s_rank = semantic_rank_map.get(eid)
            rrf = _rrf(b_rank) + _rrf(s_rank)
            final = 0.6 * rrf + 0.4 * se.signal_score
            final = self._apply_intent_boost(final, se, intent)
            candidates.append(RetrievedEvent(
                scored_event=se,
                rrf_score=final,
                bm25_rank=b_rank,
                semantic_rank=s_rank,
            ))

        candidates.sort(key=lambda r: r.rrf_score, reverse=True)
        selected = candidates[:top_k]

        stats = {
            "total_events": len(all_scored),
            "after_noise_filter": sum(1 for se in all_scored if se.signal_type != SignalType.NOISE),
            "bm25_candidates": len(bm25_hits),
            "semantic_candidates": len(semantic_hits),
            "union_candidates": len(all_candidate_ids),
            "selected_for_context": len(selected),
            "query_intent": intent.value,
            "query_keywords": query_tokens[:10],
        }
        return selected, stats

    # ------------------------------------------------------------------
    # Keyword extraction: KeyBERT + YAKE merged
    # ------------------------------------------------------------------

    def _extract_query_keywords(self, query: str) -> list[str]:
        kb_kws = self._kb.extract_keywords(
            query, keyphrase_ngram_range=(1, 2), stop_words="english", top_n=6
        )
        kb_terms = [kw for kw, _ in kb_kws]

        yake_kws = self._ZS_YAKE.extract_keywords(query)
        yake_terms = [kw for kw, _ in yake_kws]

        # Merge, deduplicate, tokenize
        seen: set[str] = set()
        tokens: list[str] = []
        for term in kb_terms + yake_terms:
            for t in term.lower().split():
                if t not in seen and len(t) > 2:
                    seen.add(t)
                    tokens.append(t)
        # Also add raw query words as fallback
        for w in query.lower().split():
            if w not in seen and len(w) > 3:
                seen.add(w)
                tokens.append(w)
        return tokens

    # ------------------------------------------------------------------
    # Intent-specific boost
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_intent_boost(score: float, se: ScoredEvent, intent: QueryIntent) -> float:
        ev = se.event
        boost = 1.0
        if intent == QueryIntent.URGENCY:
            if ev.source == "calendar":
                boost = 1.4
            if se.signal_type in (SignalType.TASK, SignalType.COMMITMENT):
                boost *= 1.2
            if 0 <= ev.days_before_scenario <= 3:
                boost *= 1.3

        elif intent == QueryIntent.RISK:
            if se.signal_type == SignalType.COMMITMENT:
                boost = 1.5
            if se.deadline_score > 0.5:
                boost *= 1.3

        elif intent == QueryIntent.BEHAVIORAL:
            if se.signal_type == SignalType.TASK:
                boost = 1.3

        elif intent == QueryIntent.TOPIC:
            # No extra boost — keywords handle topic relevance
            pass

        return min(score * boost, 1.0)
