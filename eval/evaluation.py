"""
Evaluation framework: offline golden tests + LLM-as-judge scorer.

Usage:
    python eval/evaluation.py                    # run against output/results.json
    python eval/evaluation.py --results path.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Golden assertions
# ---------------------------------------------------------------------------

GOLDEN_ASSERTIONS: list[dict[str, Any]] = [
    # --- Factual accuracy: contradiction resolution ---
    {
        "id": "uie_deadline_canonical",
        "query_key": "uie_proposal",
        "description": "UIE deadline must be Apr 13, not Apr 10",
        "must_match": r"\bApr(?:il)?\s+13\b",
        "must_not_match": r"\bApr(?:il)?\s+10\b.{0,30}(?:deadline|due|review)",
    },
    {
        "id": "procurement_canonical",
        "query_key": "uie_proposal",
        "description": "Procurement estimate must be $48.5k, not $42k",
        "must_match": r"\$48[,.]?5k|\$48,500|\b48\.5\b",
        "must_not_match": r"\$42k|\$42,000",
    },
    {
        "id": "external_naming",
        "query_key": "uie_proposal",
        "description": "External name must be 'Unified Intelligence Engine'",
        "must_match": r"Unified Intelligence Engine",
        "must_not_match": None,
    },
    # --- Overdue detection ---
    {
        "id": "hiring_rubric_overdue",
        "query_key": "commitments_at_risk",
        "description": "Hiring rubric must be flagged as overdue",
        "must_match": r"(?:overdue|past due|missed|already due|was due)",
        "must_not_match": None,
    },
    {
        "id": "southridge_redlines_present",
        "query_key": "commitments_at_risk",
        "description": "Southridge SOW redlines must appear as a commitment at risk",
        "must_match": r"(?:Southridge|SOW|redlines)",
        "must_not_match": None,
    },
    # --- Procrastination detection ---
    {
        "id": "export_screenshots_procrastination",
        "query_key": "procrastinating",
        "description": "Export screenshots (Anika nudge) must appear as procrastinated item",
        "must_match": r"(?:export|screenshot|Anika)",
        "must_not_match": None,
    },
    # --- Today's focus ---
    {
        "id": "uie_review_in_focus",
        "query_key": "focus_today",
        "description": "UIE proposal review at 14:30 must appear in today's focus",
        "must_match": r"(?:14:30|UIE|Nina|proposal)",
        "must_not_match": None,
    },
]

# Noise events that must NEVER appear in selected_context
NOISE_FRAGMENTS = [
    "coffee machine",
    "air conditioning",
    "which room has",
    "OTP is",
    "ride receipt",
    "lunch is late",
    "saved link",
    "no action requested",
    "webinar replay",
]


# ---------------------------------------------------------------------------
# Test runner
# ---------------------------------------------------------------------------

def run_offline_tests(results: list[dict]) -> tuple[int, int]:
    results_by_key = {r["query_key"]: r for r in results}
    passed = 0
    failed = 0

    print("\n=== OFFLINE GOLDEN TESTS ===\n")

    for assertion in GOLDEN_ASSERTIONS:
        qkey = assertion["query_key"]
        result = results_by_key.get(qkey)
        if not result:
            print(f"  [SKIP] {assertion['id']} — query '{qkey}' not found in results")
            continue

        answer = result.get("answer", "")
        ok = True

        if assertion.get("must_match"):
            pattern = assertion["must_match"]
            if not re.search(pattern, answer, re.IGNORECASE):
                ok = False
                print(f"  [FAIL] {assertion['id']}: {assertion['description']}")
                print(f"         Pattern '{pattern}' not found in answer")

        if ok and assertion.get("must_not_match"):
            pattern = assertion["must_not_match"]
            if re.search(pattern, answer, re.IGNORECASE):
                ok = False
                print(f"  [FAIL] {assertion['id']}: {assertion['description']}")
                print(f"         Forbidden pattern '{pattern}' found in answer")

        if ok:
            print(f"  [PASS] {assertion['id']}: {assertion['description']}")
            passed += 1
        else:
            failed += 1

    print("\n--- Noise rejection tests ---")
    for result in results:
        qkey = result["query_key"]
        context_contents = [e["content"] for e in result.get("selected_context", [])]
        for fragment in NOISE_FRAGMENTS:
            matched = [c for c in context_contents if fragment.lower() in c.lower()]
            if matched:
                print(f"  [FAIL] Noise in '{qkey}' selected_context: '{fragment}'")
                print(f"         Matched: {matched[0][:80]}")
                failed += 1
            else:
                passed += 1

    print(f"\n  Total: {passed} passed, {failed} failed")
    return passed, failed


# ---------------------------------------------------------------------------
# LLM-as-judge scorer
# ---------------------------------------------------------------------------

JUDGE_RUBRIC = """You are an impartial evaluator of a personal memory assistant's answers.

Evaluate the answer on these 5 dimensions (score 1–5 each):
1. Specificity: Does the answer name specific people, dates, and deliverables?
2. Time-awareness: Does it correctly interpret the April 13, 2026 scenario time?
3. Groundedness: Is every claim traceable to the provided context (no hallucinations)?
4. Actionability: Can the user immediately act on this answer without looking anything up?
5. Noise-free: Does it avoid mentioning irrelevant events (coffee machine, lunch, OTPs, etc.)?

Return ONLY valid JSON:
{
  "specificity": <1-5>,
  "time_awareness": <1-5>,
  "groundedness": <1-5>,
  "actionability": <1-5>,
  "noise_free": <1-5>,
  "overall": <average, 1 decimal>,
  "comments": "<one-sentence overall assessment>"
}"""


def judge_answer(query: str, answer: str, context_snippet: str) -> dict:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return {"error": "GEMINI_API_KEY not set"}
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(
        "gemini-2.5-flash",
        system_instruction=JUDGE_RUBRIC,
        generation_config=genai.GenerationConfig(
            temperature=0.0,
            response_mime_type="application/json",
        ),
    )
    prompt = (
        f"Query: {query}\n\n"
        f"Answer to evaluate:\n{answer}\n\n"
        f"Context snippet (first 1000 chars):\n{context_snippet[:1000]}"
    )
    try:
        response = model.generate_content(prompt)
        return json.loads(response.text)
    except Exception as e:
        return {"error": str(e)}


def run_llm_judge(results: list[dict]):
    print("\n=== LLM-AS-JUDGE SCORES ===\n")
    for result in results:
        context_text = "\n".join(
            e["content"] for e in result.get("selected_context", [])[:5]
        )
        scores = judge_answer(result["query"], result["answer"], context_text)
        print(f"  Query: {result['query']}")
        if "error" in scores:
            print(f"  Error: {scores['error']}")
        else:
            for k, v in scores.items():
                print(f"    {k}: {v}")
        print()


# ---------------------------------------------------------------------------
# Regression tests (deterministic, no LLM)
# ---------------------------------------------------------------------------

REGRESSION_TESTS: list[dict] = [
    {
        "id": "uie_deadline_not_apr10",
        "description": "UIE deadline is Apr 13, not Apr 10, across all query answers",
        "check": lambda results: all(
            not re.search(r"\bApr(?:il)?\s+10\b.{0,30}(?:deadline|due|review)", r.get("answer", ""), re.IGNORECASE)
            for r in results
        ),
    },
    {
        "id": "procurement_not_42k",
        "description": "Stale $42k figure must not appear in any answer",
        "check": lambda results: all(
            not re.search(r"\$42k|\$42,000", r.get("answer", ""), re.IGNORECASE)
            for r in results
        ),
    },
    {
        "id": "hiring_rubric_overdue_in_any_answer",
        "description": "Hiring rubric must be called overdue in at least one answer",
        "check": lambda results: any(
            re.search(r"(?:overdue|past due|missed)", r.get("answer", ""), re.IGNORECASE)
            for r in results
        ),
    },
]


def run_regression_tests(results: list[dict]):
    print("\n=== REGRESSION TESTS ===\n")
    passed = 0
    failed = 0
    for test in REGRESSION_TESTS:
        try:
            ok = test["check"](results)
        except Exception as e:
            ok = False
            print(f"  [ERROR] {test['id']}: {e}")
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {test['id']}: {test['description']}")
        if ok:
            passed += 1
        else:
            failed += 1
    print(f"\n  Total: {passed} passed, {failed} failed")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluation framework")
    parser.add_argument(
        "--results",
        default="output/results.json",
        help="Path to results.json produced by main.py",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Run LLM-as-judge scorer (costs API tokens)",
    )
    args = parser.parse_args()

    results_path = Path(args.results)
    if not results_path.exists():
        print(f"Results file not found: {results_path}")
        print("Run 'python main.py' first to generate results.")
        sys.exit(1)

    results = json.loads(results_path.read_text(encoding="utf-8"))

    passed, failed = run_offline_tests(results)
    run_regression_tests(results)

    if args.judge:
        run_llm_judge(results)

    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
