from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from .loader import Event


class SignalType(str, Enum):
    TASK = "TASK"
    COMMITMENT = "COMMITMENT"
    PREFERENCE = "PREFERENCE"
    CONTEXT = "CONTEXT"
    NOISE = "NOISE"


# Slack business channels that carry work signal
_BIZ_CHANNELS = {
    "#uieng", "#legal", "#ops", "#team", "#growth",
    "#demo", "#infra", "#finance", "#product", "#random-ops",
}
_NOISE_CHANNELS = {"#random", "#music"}

# Pattern that flags an event as noise regardless of source
_NOISE_PATTERNS = re.compile(
    r"(receipt|OTP is|webinar replay|promo:|no action requested|workspace digest"
    r"|saved link|out for delivery|package delivered|ride receipt"
    r"|lunch is late|coffee machine|air conditioning|which room has"
    r"|thanks, resolved|moving this casual chat|found a typo"
    r"|projector remote|blue notebook|cardamom back|chai place"
    r"|elevator skipped|hdmi cable|snack drawer|dosa place)",
    re.IGNORECASE,
)

# Pattern that flags an event as a self-authored note (WhatsApp) — higher trust
_SELF_NOTE_PREFIX = re.compile(r"^(Aarav:\s)", re.IGNORECASE)

# Action verbs suggesting a TASK or COMMITMENT
_ACTION_VERBS = re.compile(
    r"\b(send|draft|finish|confirm|upload|review|close|add|write|fill|submit"
    r"|handle|fix|prepare|complete|share|flag|nudge|update|resolve)\b",
    re.IGNORECASE,
)

# Preference signals
_PREFERENCE_PATTERNS = re.compile(
    r"\b(prefer|prefers|does not want|don't want|avoid|keep .+ clear|default me to)\b",
    re.IGNORECASE,
)

_SOURCE_WEIGHTS: dict[str, float] = {
    "calendar": 1.0,
    "gmail": 0.85,
    "notion": 0.80,
    "whatsapp": 0.70,
    "slack": 0.65,   # business; overridden to 0.05 for noise channels
    "sms": 0.20,
    "reminder": 0.75,
    "chrome_extension": 0.05,
}


@dataclass
class PreprocessedEvent:
    event: Event
    source_weight: float
    signal_type: SignalType
    is_self_note: bool
    slack_channel: str | None = field(default=None)


def _extract_slack_channel(content: str) -> str | None:
    m = re.match(r"^(#\S+)", content.strip())
    return m.group(1).lower() if m else None


def preprocess(events: list[Event]) -> list[PreprocessedEvent]:
    results: list[PreprocessedEvent] = []
    for ev in events:
        channel = None
        weight = _SOURCE_WEIGHTS.get(ev.source, 0.5)
        is_self = bool(_SELF_NOTE_PREFIX.match(ev.content))

        if ev.source == "slack":
            channel = _extract_slack_channel(ev.content)
            if channel in _NOISE_CHANNELS:
                weight = 0.05
            elif channel in _BIZ_CHANNELS:
                weight = 0.65

        # Classify signal type
        if _NOISE_PATTERNS.search(ev.content):
            stype = SignalType.NOISE
        elif _PREFERENCE_PATTERNS.search(ev.content):
            stype = SignalType.PREFERENCE
        elif _ACTION_VERBS.search(ev.content):
            # COMMITMENT if involves another person + delivery; TASK otherwise
            stype = SignalType.TASK  # refined later by signal_detector
        else:
            stype = SignalType.CONTEXT

        results.append(PreprocessedEvent(
            event=ev,
            source_weight=weight,
            signal_type=stype,
            is_self_note=is_self,
            slack_channel=channel,
        ))
    return results
