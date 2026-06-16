from __future__ import annotations

import re
from dataclasses import dataclass

from ..retrieval.selector import RetrievedEvent


@dataclass
class ContradictionEntry:
    topic: str
    stale_event_id: int
    stale_value: str
    canonical_event_id: int
    canonical_value: str


@dataclass
class DeduplicationResult:
    resolved_events: list[RetrievedEvent]
    contradiction_log: list[ContradictionEntry]
    dropped_event_ids: set[int]


# Patterns that identify facts which can be superseded
_FACT_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("deadline", re.compile(
        r"\b(Apr\s+\d+|Monday|Tuesday|Wednesday|Thursday|Friday)\b.{0,30}"
        r"\b(15:00|14:00|16:00|IST|noon|ELT|deadline|due|before)\b",
        re.IGNORECASE,
    )),
    ("monetary_estimate", re.compile(r"\$[\d,\.]+k?\b|\bINR\s+[\d,]+", re.IGNORECASE)),
    ("naming_convention", re.compile(
        r"\b(call it|name it|refer to|externally|internally)\b", re.IGNORECASE
    )),
]

# Topic cluster keywords — groups of events that likely discuss the same subject
_TOPIC_CLUSTERS: dict[str, list[str]] = {
    "uie_proposal": ["UIE", "Unified Intelligence Engine", "proposal", "appendix", "Nina", "rollout"],
    "southridge_sow": ["Southridge", "SOW", "redlines", "clause", "Priya", "legal"],
    "hiring_rubric": ["rubric", "hiring", "calibration", "interview", "scoring", "senior", "junior"],
    "personal_tasks": ["insurance", "dental", "Pari", "school", "maintenance", "pharmacy"],
}


def _assign_topic(content: str) -> str | None:
    content_lower = content.lower()
    for topic, keywords in _TOPIC_CLUSTERS.items():
        if any(kw.lower() in content_lower for kw in keywords):
            return topic
    return None


def deduplicate_and_resolve(
    retrieved: list[RetrievedEvent],
) -> DeduplicationResult:
    contradiction_log: list[ContradictionEntry] = []
    dropped_ids: set[int] = set()

    # Group by topic
    topic_groups: dict[str, list[RetrievedEvent]] = {}
    for rev in retrieved:
        topic = _assign_topic(rev.scored_event.event.content)
        if topic:
            topic_groups.setdefault(topic, []).append(rev)

    # Within each topic, detect and resolve contradictions
    for topic, group in topic_groups.items():
        group_sorted = sorted(group, key=lambda r: r.scored_event.event.timestamp)

        for pattern_name, pattern in _FACT_PATTERNS:
            matching = [r for r in group_sorted if pattern.search(r.scored_event.event.content)]
            if len(matching) < 2:
                continue

            # Later timestamp is canonical; earlier ones that conflict are stale
            canonical = matching[-1]
            for stale in matching[:-1]:
                if stale.scored_event.event.event_id == canonical.scored_event.event.event_id:
                    continue
                stale_val = _extract_fact_value(stale.scored_event.event.content, pattern)
                canon_val = _extract_fact_value(canonical.scored_event.event.content, pattern)
                if stale_val and canon_val and stale_val.lower() != canon_val.lower():
                    contradiction_log.append(ContradictionEntry(
                        topic=f"{topic}:{pattern_name}",
                        stale_event_id=stale.scored_event.event.event_id,
                        stale_value=stale_val,
                        canonical_event_id=canonical.scored_event.event.event_id,
                        canonical_value=canon_val,
                    ))
                    dropped_ids.add(stale.scored_event.event.event_id)

    resolved = [r for r in retrieved if r.scored_event.event.event_id not in dropped_ids]
    return DeduplicationResult(
        resolved_events=resolved,
        contradiction_log=contradiction_log,
        dropped_event_ids=dropped_ids,
    )


def _extract_fact_value(content: str, pattern: re.Pattern) -> str | None:
    m = pattern.search(content)
    return m.group(0).strip() if m else None
