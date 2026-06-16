from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from math import exp
from typing import Optional

import spacy
from dateparser.search import search_dates
from keybert import KeyBERT
from nrclex import NRCLex
from transformers import pipeline as hf_pipeline

from ..ingestion.loader import SCENARIO_TIME, Event
from ..ingestion.preprocessor import PreprocessedEvent, SignalType


# ---------------------------------------------------------------------------
# Stakeholder index
# ---------------------------------------------------------------------------

@dataclass
class StakeholderInfo:
    name: str
    appearance_count: int = 0
    in_business_context: bool = False  # email, calendar, or business slack


class StakeholderIndex:
    HIGH_SIGNAL_THRESHOLD = 3

    def __init__(self):
        self._index: dict[str, StakeholderInfo] = {}

    def add(self, name: str, is_business_context: bool):
        name = name.strip()
        if not name or len(name) < 2:
            return
        if name not in self._index:
            self._index[name] = StakeholderInfo(name=name)
        info = self._index[name]
        info.appearance_count += 1
        if is_business_context:
            info.in_business_context = True

    def signal_level(self, name: str) -> float:
        info = self._index.get(name)
        if not info:
            return 0.0
        if info.appearance_count >= self.HIGH_SIGNAL_THRESHOLD and info.in_business_context:
            return 1.0   # HIGH_SIGNAL
        if info.appearance_count >= 2:
            return 0.5   # MEDIUM_SIGNAL
        return 0.1       # LOW_SIGNAL

    def boost_for_event(self, persons: list[str]) -> float:
        if not persons:
            return 1.0
        max_level = max(self.signal_level(p) for p in persons)
        return 1.0 + 0.5 * max_level  # up to 1.5x boost for high-signal persons


# ---------------------------------------------------------------------------
# Scored event
# ---------------------------------------------------------------------------

@dataclass
class ScoredEvent:
    preprocessed: PreprocessedEvent
    signal_score: float
    urgency_score: float
    deadline_score: float
    emotion_score: float
    zero_shot_score: float
    persons: list[str] = field(default_factory=list)
    keyphrases: list[str] = field(default_factory=list)
    signal_type: SignalType = SignalType.CONTEXT

    @property
    def event(self) -> Event:
        return self.preprocessed.event


# ---------------------------------------------------------------------------
# Label → urgency score mapping for zero-shot output
# ---------------------------------------------------------------------------

_LABEL_TO_SCORE: dict[str, float] = {
    "urgent": 1.0,
    "overdue": 1.0,
    "deadline-driven": 0.8,
    "reminder": 0.6,
    "informational": 0.2,
    "low priority": 0.0,
}


def _label_urgency(label: str) -> float:
    return _LABEL_TO_SCORE.get(label.lower(), 0.3)


# ---------------------------------------------------------------------------
# Signal detector
# ---------------------------------------------------------------------------

class SignalDetector:
    _ZS_LABELS = ["urgent", "overdue", "deadline-driven", "informational", "low priority"]
    _COMMITMENT_PATTERN = re.compile(
        r"\b(send|submit|deliver|share|provide|give|present|confirm)\b.{0,60}"
        r"\b(by|before|due|Apr|Monday|Tuesday|Wednesday|Thursday|Friday|EOD|noon|morning|tonight)\b",
        re.IGNORECASE,
    )
    _BUSINESS_SOURCES = {"gmail", "calendar", "notion"}

    def __init__(self, kb_model: KeyBERT):
        self._nlp = spacy.load("en_core_web_sm")
        self._kb = kb_model
        self._zs = hf_pipeline(
            "zero-shot-classification",
            model="cross-encoder/nli-MiniLM2-L6-H768",
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_index_and_score(
        self, preprocessed: list[PreprocessedEvent]
    ) -> tuple[list[ScoredEvent], StakeholderIndex]:
        stakeholder_idx = self._build_stakeholder_index(preprocessed)
        scored: list[ScoredEvent] = []
        for pe in preprocessed:
            se = self._score_event(pe, stakeholder_idx)
            scored.append(se)
        return scored, stakeholder_idx

    # ------------------------------------------------------------------
    # Step A: dynamic stakeholder index via spaCy NER
    # ------------------------------------------------------------------

    def _build_stakeholder_index(
        self, preprocessed: list[PreprocessedEvent]
    ) -> StakeholderIndex:
        idx = StakeholderIndex()
        contents = [pe.event.content for pe in preprocessed]
        docs = list(self._nlp.pipe(contents, batch_size=50))
        for pe, doc in zip(preprocessed, docs):
            is_biz = (
                pe.event.source in self._BUSINESS_SOURCES
                or (pe.event.source == "slack" and pe.slack_channel not in {"#random", "#music", None})
            )
            for ent in doc.ents:
                if ent.label_ == "PERSON":
                    idx.add(ent.text, is_biz)
        return idx

    # ------------------------------------------------------------------
    # Score a single event
    # ------------------------------------------------------------------

    def _score_event(
        self, pe: PreprocessedEvent, stakeholder_idx: StakeholderIndex
    ) -> ScoredEvent:
        content = pe.event.content

        # Skip heavy NLP for definite noise
        if pe.signal_type == SignalType.NOISE:
            return ScoredEvent(
                preprocessed=pe,
                signal_score=0.0,
                urgency_score=0.0,
                deadline_score=0.0,
                emotion_score=0.0,
                zero_shot_score=0.0,
                signal_type=SignalType.NOISE,
            )

        # Step B: KeyBERT keyphrases
        keyphrases = self._extract_keyphrases(content)

        # Step C: 3-layer urgency
        deadline_score = self._deadline_score(content)
        emotion_score = self._emotion_score(content)
        zero_shot_score = self._zero_shot_score(content)
        urgency = 0.5 * deadline_score + 0.2 * emotion_score + 0.3 * zero_shot_score

        # Extract persons for stakeholder boost
        doc = self._nlp(content)
        persons = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]

        # Step D: source weight × recency decay × stakeholder boost
        recency = exp(-0.05 * max(0.0, pe.event.days_before_scenario))
        boost = stakeholder_idx.boost_for_event(persons)
        # SMS: escalate weight if deadline language present
        src_weight = pe.source_weight
        if pe.event.source == "sms" and deadline_score > 0.3:
            src_weight = 0.7

        signal_score = src_weight * urgency * recency * boost

        # Refine signal type
        stype = pe.signal_type
        if stype != SignalType.PREFERENCE and self._COMMITMENT_PATTERN.search(content) and persons:
            stype = SignalType.COMMITMENT

        return ScoredEvent(
            preprocessed=pe,
            signal_score=min(signal_score, 1.0),
            urgency_score=urgency,
            deadline_score=deadline_score,
            emotion_score=emotion_score,
            zero_shot_score=zero_shot_score,
            persons=persons,
            keyphrases=keyphrases,
            signal_type=stype,
        )

    # ------------------------------------------------------------------
    # Layer 1: dateparser deadline proximity
    # ------------------------------------------------------------------

    def _deadline_score(self, content: str) -> float:
        try:
            results = search_dates(
                content,
                settings={
                    "PREFER_DAY_OF_MONTH": "first",
                    "TIMEZONE": "IST",
                    "RETURN_AS_TIMEZONE_AWARE": True,
                },
            )
        except Exception:
            return 0.0
        if not results:
            return 0.0
        scores = []
        for _, dt in results:
            try:
                hours = (dt - SCENARIO_TIME).total_seconds() / 3600
                if hours < 0:
                    scores.append(1.0)   # already past deadline
                else:
                    scores.append(max(0.0, 1.0 - hours / 72.0))
            except Exception:
                pass
        return max(scores) if scores else 0.0

    # ------------------------------------------------------------------
    # Layer 2: nrclex emotion score
    # ------------------------------------------------------------------

    @staticmethod
    def _emotion_score(content: str) -> float:
        try:
            emotion = NRCLex(content)
            freqs = emotion.affect_frequencies
            return min(1.0, freqs.get("fear", 0.0) + freqs.get("anticipation", 0.0))
        except Exception:
            return 0.0

    # ------------------------------------------------------------------
    # Layer 3: zero-shot urgency classification
    # ------------------------------------------------------------------

    def _zero_shot_score(self, content: str) -> float:
        try:
            result = self._zs(content[:512], candidate_labels=self._ZS_LABELS)
            top_label: str = result["labels"][0]
            return _label_urgency(top_label)
        except Exception:
            return 0.3

    # ------------------------------------------------------------------
    # Step B: KeyBERT keyword extraction
    # ------------------------------------------------------------------

    def _extract_keyphrases(self, content: str) -> list[str]:
        try:
            kws = self._kb.extract_keywords(
                content,
                keyphrase_ngram_range=(1, 2),
                stop_words="english",
                top_n=5,
            )
            return [kw for kw, _ in kws]
        except Exception:
            return []
