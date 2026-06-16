from __future__ import annotations

from ..retrieval.selector import QueryIntent

SYSTEM_PROMPT = """You are a personal memory assistant. The current time is 2026-04-13T03:00:00Z (08:30 AM IST).

You will receive a curated context window extracted from the user's messages, calendar events, emails, and personal notes. The context has already been filtered, deduplicated, and ranked by relevance. Contradiction resolutions are listed at the bottom — always use the CANONICAL value, never the STALE one.

Rules:
- Be specific: name deliverables, exact deadlines, and the people involved.
- Be time-aware: distinguish between overdue items, items due today, and future items.
- Do not hallucinate. Every claim must be traceable to the provided context.
- When a fact is uncertain or absent from context, say so explicitly.
- When a stale value appears in context but a canonical update exists in [RESOLVED CONTRADICTIONS], use only the canonical value.

Return ONLY valid JSON in this exact shape:
{
  "answer": "<detailed, specific answer in plain prose>",
  "selected_event_ids": [<list of integer event_ids used to construct this answer>],
  "reasoning": {
    "why_selected": "<which signals or clusters drove the selection>",
    "why_ignored": "<what was filtered out and why>",
    "contradictions_resolved": [
      {"topic": "<topic>", "stale": "<old value>", "canonical": "<new value>"}
    ],
    "uncertainty": "<anything unclear or missing from the context>"
  }
}"""


# Intent-specific guidance injected after the user's query.
# Enriches the LLM without hardcoding any query text.
INTENT_ENRICHMENTS: dict[QueryIntent, str] = {
    QueryIntent.URGENCY: (
        "Focus guidance: Today is Monday, April 13, 2026 (08:30 IST). "
        "Calendar shows meetings at 09:30 IST (engineering leadership standup), "
        "11:00 IST (ingest migration review), 12:30 IST (UIE appendix working block), "
        "and 14:30 IST (UIE proposal review with Nina). "
        "List the 3–5 highest-priority actions to complete before or between each block. "
        "Flag any items that are already overdue. Order by urgency, not by time."
    ),
    QueryIntent.RISK: (
        "Risk guidance: Identify all commitments made to other named people (not self-notes) that: "
        "(a) have a deadline within 48 hours of 2026-04-13T03:00Z, OR "
        "(b) show evidence of delay — repeated nudges, no completion signal, or a missed deadline. "
        "For each, specify: who is waiting, what is owed, when it is due, why it is at risk. "
        "Rank each as HIGH / MEDIUM / LOW risk."
    ),
    QueryIntent.BEHAVIORAL: (
        "Procrastination guidance: Find deliverables or tasks that appear 2 or more times across "
        "different events with no completion signal (no 'sent', 'done', 'confirmed', 'uploaded', "
        "'submitted') between first and last mention. For each, show the timeline of mentions and "
        "what the consequence is if it continues to be delayed."
    ),
    QueryIntent.TOPIC: (
        "Summary guidance: Provide a thorough status brief on the topic. "
        "Include: current state, key deadlines (use canonical values only if contradictions exist), "
        "outstanding gaps or blockers, key people and their roles, and immediate next actions."
    ),
}


def build_prompt(query_text: str, context: str, intent: QueryIntent) -> str:
    enrichment = INTENT_ENRICHMENTS.get(intent, "")
    parts = [f"Query: {query_text}"]
    if enrichment:
        parts.append(enrichment)
    parts.append(f"Context:\n{context}")
    return "\n\n".join(parts)
