from __future__ import annotations

import json
import os
import re

import google.generativeai as genai
from dotenv import load_dotenv

from .prompts import SYSTEM_PROMPT, build_prompt
from ..retrieval.selector import QueryIntent

load_dotenv()

_MODEL_NAME = "gemini-2.5-flash"


def _configure():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY not set. Copy .env.example to .env and add your key.")
    genai.configure(api_key=api_key)


def _strip_json_fence(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def generate_answer(query_text: str, context: str, intent: QueryIntent) -> dict:
    _configure()

    model = genai.GenerativeModel(
        model_name=_MODEL_NAME,
        system_instruction=SYSTEM_PROMPT,
        generation_config=genai.GenerationConfig(
            temperature=0.2,
            response_mime_type="application/json",
        ),
    )

    prompt = build_prompt(query_text, context, intent)

    try:
        response = model.generate_content(prompt)
        raw = response.text
        return json.loads(_strip_json_fence(raw))
    except json.JSONDecodeError:
        retry_prompt = (
            prompt
            + "\n\nIMPORTANT: Your previous response was not valid JSON. "
            "Return ONLY the JSON object described in the system prompt, with no markdown fences."
        )
        response = model.generate_content(retry_prompt)
        raw = response.text
        try:
            return json.loads(_strip_json_fence(raw))
        except json.JSONDecodeError as e:
            return {
                "answer": f"[Parse error — raw response below]\n{raw}",
                "selected_event_ids": [],
                "reasoning": {
                    "why_selected": "",
                    "why_ignored": "",
                    "contradictions_resolved": [],
                    "uncertainty": f"JSON parse failed: {e}",
                },
            }
