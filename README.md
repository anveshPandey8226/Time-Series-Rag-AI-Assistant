# Personal Memory Intelligence Engine

A query engine that reads a raw personal event stream and answers natural-language questions about tasks, commitments, and priorities. Designed around a 4-step pipeline: signal selection → context construction → answer generation → reasoning explanation.

## Requirements

- Python 3.10+
- A Google Gemini API key ([get one here](https://aistudio.google.com/app/apikey))

## Setup

```bash
# 1. Clone / unzip the project and enter the directory
cd memorae

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download spaCy model
python -m spacy download en_core_web_sm

# 5. Set your Gemini API key
copy .env.example .env          # Windows
# cp .env.example .env          # macOS / Linux
# Then edit .env and paste your key:
# GEMINI_API_KEY=your_key_here
```

## Run

```bash
python main.py
```

This will:
1. Load and preprocess all 200 events
2. Run signal detection (spaCy NER + KeyBERT + 3-layer urgency scoring)
3. Build the vector store and BM25 index (cached after first run)
4. Answer all 4 queries using Gemini 2.5 Flash
5. Write results to `output/results.json`

**First run is slower** (~2–3 minutes) due to model loading and initial embedding. Subsequent runs reuse the cached embeddings and ChromaDB index.

## Evaluate

```bash
# Offline golden tests + regression tests
python eval/evaluation.py

# Include LLM-as-judge scoring (costs a few API tokens)
python eval/evaluation.py --judge
```

## Queries answered

| # | Query |
|---|---|
| 1 | What should I focus on today? |
| 2 | What commitments am I at risk of missing? |
| 3 | What have I been procrastinating on? |
| 4 | Summarize everything related to the UIE proposal. |

## Output format

Each query produces:

```json
{
  "query": "What should I focus on today?",
  "query_key": "focus_today",
  "answer": "...",
  "selected_context": [
    {
      "event_id": 142,
      "timestamp": "2026-04-13T03:05:00+00:00",
      "source": "slack",
      "content": "...",
      "signal_score": 0.91,
      "signal_type": "COMMITMENT",
      "rrf_score": 0.82,
      "used_in_answer": true
    }
  ],
  "reasoning": {
    "why_selected": "...",
    "why_ignored": "...",
    "contradictions_resolved": [
      {"topic": "uie_proposal:deadline", "stale": "Apr 10", "canonical": "Apr 13"}
    ],
    "uncertainty": "..."
  },
  "step1_stats": {
    "total_events": 200,
    "after_noise_filter": 118,
    "bm25_candidates": 42,
    "semantic_candidates": 50,
    "union_candidates": 67,
    "selected_for_context": 25,
    "query_intent": "URGENCY",
    "query_keywords": ["focus", "today", "priority"]
  },
  "contradictions": [...]
}
```

## Architecture

```
Event Stream → Signal Detector (spaCy + KeyBERT + dateparser + nrclex + zero-shot)
             → ChromaDB (BAAI/bge-small-en-v1.5) + BM25 index
             → Hybrid Retrieval (BM25 + semantic + RRF)
             → Deduplicator (later-timestamp-wins contradiction resolution)
             → Context Builder (token-budget, structured sections)
             → Gemini 2.5 Flash → JSON answer + reasoning
```

## API cost estimate

- Gemini 2.5 Flash
- Embeddings: open-source (BAAI/bge-small-en-v1.5), no cost, cached locally
- Zero-shot classifier: open-source (cross-encoder/nli-MiniLM2-L6-H768), no cost, runs on CPU

## Project structure

```
memorae/
├── src/
│   ├── ingestion/      # loader.py, preprocessor.py
│   ├── indexing/       # signal_detector.py, embedder.py, vector_store.py
│   ├── retrieval/      # selector.py, deduplicator.py, context_builder.py
│   ├── generation/     # prompts.py, generator.py
│   └── pipeline.py
├── eval/
│   └── evaluation.py
├── design/
│   └── design_doc.md
├── output/             # results.json written here
├── main.py
├── requirements.txt
└── .env.example
```
