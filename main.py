from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from src.pipeline import MemoryEngine

EVENTS_PATH = Path("memorae_mock_events.json")
OUTPUT_PATH = Path("output/results.json")


def main():
    engine = MemoryEngine(EVENTS_PATH)
    results = engine.run_all_queries()

    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    serializable = [dataclasses.asdict(r) for r in results]
    OUTPUT_PATH.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nResults written to {OUTPUT_PATH}")
    print("\n" + "=" * 60)
    for r in results:
        print(f"\nQ: {r.query}")
        print(f"A: {r.answer[:400]}{'...' if len(r.answer) > 400 else ''}")
        print(f"   Events selected: {r.step1_stats['selected_for_context']} | "
              f"Contradictions resolved: {len(r.contradictions)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
