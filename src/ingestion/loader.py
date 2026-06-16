from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


SCENARIO_TIME = datetime(2026, 4, 13, 3, 0, 0, tzinfo=timezone.utc)


@dataclass
class Event:
    event_id: int
    timestamp: datetime
    source: str
    content: str
    days_before_scenario: float = field(init=False)

    def __post_init__(self):
        delta = (SCENARIO_TIME - self.timestamp).total_seconds() / 86400
        self.days_before_scenario = delta  # positive = event is in the past relative to scenario


def load_events(path: str | Path) -> list[Event]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    events: list[Event] = []
    for idx, item in enumerate(raw):
        ts_str = item["timestamp"]
        if ts_str.endswith("Z"):
            ts_str = ts_str[:-1] + "+00:00"
        ts = datetime.fromisoformat(ts_str)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        events.append(Event(
            event_id=idx,
            timestamp=ts,
            source=item["source"],
            content=item["content"],
        ))
    return events
