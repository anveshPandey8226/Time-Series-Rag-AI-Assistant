from __future__ import annotations

from ..ingestion.preprocessor import SignalType
from ..indexing.signal_detector import ScoredEvent
from ..retrieval.deduplicator import ContradictionEntry, DeduplicationResult
from ..retrieval.selector import RetrievedEvent

# Token budget allocation (out of 100k total)
_CONTEXT_BUDGET_TOKENS = 60_000
_CHARS_PER_TOKEN = 4  # conservative estimate


def _est_tokens(text: str) -> int:
    return len(text) // _CHARS_PER_TOKEN


def _format_event(rev: RetrievedEvent) -> str:
    ev = rev.scored_event.event
    ts_local = ev.timestamp.strftime("%b %d %H:%M UTC")
    return f"[{ev.source.upper()} | {ts_local}] {ev.content}"


def build_context(
    dedup_result: DeduplicationResult,
    contradiction_log: list[ContradictionEntry],
) -> str:
    resolved = dedup_result.resolved_events

    # Partition into sections by signal type and source
    calendar_events = [
        r for r in resolved
        if r.scored_event.event.source == "calendar"
    ]
    commitments = [
        r for r in resolved
        if r.scored_event.signal_type == SignalType.COMMITMENT
        and r.scored_event.event.source != "calendar"
    ]
    tasks = [
        r for r in resolved
        if r.scored_event.signal_type == SignalType.TASK
    ]
    stakeholder_signals = [
        r for r in resolved
        if r.scored_event.event.source in ("gmail", "slack")
        and r.scored_event.signal_type not in (SignalType.TASK, SignalType.COMMITMENT)
    ]
    background = [
        r for r in resolved
        if r.scored_event.signal_type in (SignalType.PREFERENCE, SignalType.CONTEXT)
    ]

    sections: list[tuple[str, list[RetrievedEvent]]] = [
        ("CALENDAR — TODAY AND UPCOMING 48H", calendar_events),
        ("OPEN COMMITMENTS WITH DEADLINES", commitments),
        ("TASK ITEMS", tasks),
        ("STAKEHOLDER SIGNALS", stakeholder_signals),
        ("BACKGROUND CONTEXT & PREFERENCES", background),
    ]

    budget = _CONTEXT_BUDGET_TOKENS
    parts: list[str] = []

    for section_name, events in sections:
        if not events or budget <= 0:
            continue
        sorted_events = sorted(events, key=lambda r: r.rrf_score, reverse=True)
        section_lines = [f"\n[{section_name}]"]
        for rev in sorted_events:
            line = _format_event(rev)
            cost = _est_tokens(line)
            if budget - cost < 0:
                break
            section_lines.append(line)
            budget -= cost
        if len(section_lines) > 1:
            parts.append("\n".join(section_lines))

    # Append contradiction log (cheap — usually small)
    if contradiction_log:
        contra_lines = ["\n[RESOLVED CONTRADICTIONS — USE CANONICAL VALUES ONLY]"]
        for entry in contradiction_log:
            contra_lines.append(
                f"  Topic: {entry.topic} | STALE: \"{entry.stale_value}\" "
                f"(event #{entry.stale_event_id}) → "
                f"CANONICAL: \"{entry.canonical_value}\" (event #{entry.canonical_event_id})"
            )
        parts.append("\n".join(contra_lines))

    return "\n".join(parts)
