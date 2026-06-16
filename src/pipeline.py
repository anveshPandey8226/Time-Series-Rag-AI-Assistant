from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from keybert import KeyBERT

from .indexing.embedder import Embedder
from .indexing.signal_detector import SignalDetector
from .indexing.vector_store import VectorStore
from .ingestion.loader import load_events
from .ingestion.preprocessor import preprocess
from .retrieval.context_builder import build_context
from .retrieval.deduplicator import deduplicate_and_resolve
from .retrieval.selector import HybridSelector, classify_intent
from .generation.generator import generate_answer


@dataclass
class QueryResult:
    query: str
    intent: str
    answer: str
    selected_context: list[dict]
    reasoning: dict
    step1_stats: dict
    contradictions: list[dict] = field(default_factory=list)


QUERIES: list[str] = [
    "What should I focus on today?",
    "What commitments am I at risk of missing?",
    "What have I been procrastinating on?",
    "Summarize everything related to the UIE proposal.",
]


class MemoryEngine:
    def __init__(self, events_path: str | Path):
        print("[Engine] Loading and preprocessing events...")
        events = load_events(events_path)
        preprocessed = preprocess(events)

        print("[Engine] Loading models (KeyBERT, spaCy, zero-shot)...")
        self._embedder = Embedder()
        kb_model = KeyBERT(model=self._embedder.get_model())

        print("[Engine] Running signal detection (NER + urgency scoring)...")
        detector = SignalDetector(kb_model)
        self._scored, self._stakeholder_idx = detector.build_index_and_score(preprocessed)

        print("[Engine] Building vector store and BM25 index...")
        self._store = VectorStore()
        embeddings = self._embedder.encode_batch([se.event.content for se in self._scored])
        self._store.upsert_all(self._scored, embeddings)

        self._selector = HybridSelector(self._store, self._embedder, kb_model)
        print("[Engine] Ready.\n")

    def run_query(self, query_text: str) -> QueryResult:
        print(f"[Query] {query_text}")

        # Classify intent once — reused by both retrieval and prompt building
        intent = classify_intent(query_text)

        # Step 1: Signal selection and hybrid retrieval
        retrieved, stats = self._selector.select(query_text, self._scored)
        print(f"  Step 1: {stats['selected_for_context']} events selected from {stats['total_events']}"
              f" (intent: {intent.value})")

        # Step 2: Deduplication + contradiction resolution + context assembly
        dedup = deduplicate_and_resolve(retrieved)
        print(f"  Step 2: {len(dedup.dropped_event_ids)} stale events dropped, "
              f"{len(dedup.contradiction_log)} contradictions resolved")
        context_str = build_context(dedup, dedup.contradiction_log)

        # Step 3: Generate answer via Gemini
        print("  Step 3: Generating answer...")
        raw_answer = generate_answer(query_text, context_str, intent)

        # Step 4: Assemble structured output with full reasoning
        answer_text = raw_answer.get("answer", "")
        used_ids: set[int] = set(raw_answer.get("selected_event_ids", []))
        reasoning = raw_answer.get("reasoning", {})

        selected_context = [
            {
                "event_id": r.scored_event.event.event_id,
                "timestamp": r.scored_event.event.timestamp.isoformat(),
                "source": r.scored_event.event.source,
                "content": r.scored_event.event.content,
                "signal_score": round(r.scored_event.signal_score, 4),
                "signal_type": r.scored_event.signal_type.value,
                "rrf_score": round(r.rrf_score, 4),
                "used_in_answer": r.scored_event.event.event_id in used_ids,
            }
            for r in dedup.resolved_events
        ]

        contradictions = [
            {
                "topic": c.topic,
                "stale_event_id": c.stale_event_id,
                "stale_value": c.stale_value,
                "canonical_event_id": c.canonical_event_id,
                "canonical_value": c.canonical_value,
            }
            for c in dedup.contradiction_log
        ]

        return QueryResult(
            query=query_text,
            intent=intent.value,
            answer=answer_text,
            selected_context=selected_context,
            reasoning=reasoning,
            step1_stats=stats,
            contradictions=contradictions,
        )

    def run_all_queries(self) -> list[QueryResult]:
        results = []
        for query_text in QUERIES:
            result = self.run_query(query_text)
            results.append(result)
            print()
        return results
