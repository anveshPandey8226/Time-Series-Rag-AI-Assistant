# Design Document: Personal Memory Intelligence Engine

## 1. Retrieval Architecture

### Problem
A raw personal event stream is extremely noisy. 200 events contain coffee-machine complaints, OTP codes, ride receipts, and newsletter digests alongside actual commitments and deadlines. Pure semantic search would surface semantically similar noise ("urgent webinar replay") alongside genuinely urgent items. The retrieval system must solve three distinct problems simultaneously: exact-term recall (acronyms, figures, names), semantic similarity (different phrasing for the same concept), and temporal urgency (what matters *now* vs what was important last week).

### Hybrid Retrieval: BM25 + Dense + RRF

The system uses a three-stage hybrid retrieval pipeline:

**Stage 1 — BM25 (exact-term recall):** A `BM25Okapi` index is built over all event contents at index time. BM25 excels at exact matches: the acronym "UIE", the figure "$48.5k", the name "Southridge", or a channel tag "#uieng". These are precisely the tokens that dense embeddings tend to underweight because they appear rarely in pre-training data.

**Stage 2 — Dense semantic search (semantic recall):** `BAAI/bge-small-en-v1.5` (384-dimensional, ~30MB) encodes all events once and stores vectors in ChromaDB. At query time, the query is encoded and cosine similarity retrieves top-50 semantically similar events. This catches meaning-equivalent phrasing: "what are my commitments" retrieves events containing "promised", "owed", "due", even without word overlap.

**Stage 3 — Reciprocal Rank Fusion:** The two ranked lists are merged using RRF: `score = 1/(k + rank_BM25) + 1/(k + rank_dense)` with k=60. RRF is robust: it does not require tuning fusion weights and naturally handles cases where one retriever has no match (contributing 0) while the other ranks the event highly. The signal score from Step 1 is added as a third component: `final = 0.6 * rrf + 0.4 * signal_score`.

### Query Keyword Extraction (KeyBERT + YAKE)

At query time, KeyBERT extracts semantically important keyphrases from the query using the same embedding model. YAKE is run in parallel as a statistical complement (no model cost, handles exact terms well). The merged keyword set drives BM25 retrieval — ensuring the system does not need any hardcoded keyword lists per query type. A query about "Unified Intelligence Engine" naturally surfaces UIE-related events without any configuration.

### Query Intent Routing

Queries are classified into four intents via lightweight keyword matching (no LLM call):
- **URGENCY**: boosts calendar events and near-deadline items (today's focus)
- **RISK**: boosts COMMITMENT-type events and repeated nudge patterns
- **BEHAVIORAL**: boosts TASK-type events appearing multiple times without resolution
- **TOPIC**: no extra boost — keyword retrieval handles topic specificity

---

## 2. Memory Architecture

### Two-Tier Design

**Hot tier (recent 48h):** Full event content is indexed in ChromaDB. At query time, a metadata filter on `days_before_scenario ∈ [0, 2]` gives priority access to events from the last two days before the scenario time. These are surfaced first for URGENCY queries.

**Warm tier (all history):** All events are indexed in the same ChromaDB collection. Older events are naturally downweighted by the recency decay factor in signal scoring: `recency = exp(-0.05 * days_since_event)`. An event from 12 days ago scores ~55% of what the same event would score from yesterday.

### Scalability Path (10k+ messages)
At 10k messages, ChromaDB with cosine similarity scales without configuration changes (HNSW index). For 100k+ messages:
- Replace ChromaDB HNSW with FAISS (IVF-PQ) for sub-millisecond ANN search
- Pre-compute daily topic summaries: after each day, run an LLM pass to compress all events into a 200-token summary per topic cluster. Retrieve summaries instead of raw events for older history.
- Async embedding pipeline: embed events in background as they arrive, not at query time
- Segment the index into active topics (last 7 days, full resolution) and archived topics (older, summarized)

---

## 3. Signal Detection

### Three-Layer Urgency Scoring

Urgency is not a single signal — it manifests in different ways across events:

**Layer 1 — `dateparser` (deadline proximity):** Extracts natural language dates ("by Apr 14", "before Friday", "Apr 13 15:00 IST") and converts them to UTC datetimes. Urgency score = `max(0, 1 - hours_remaining/72)`, peaking at 1.0 for past-due items. This layer dominates the final score (weight 0.5) because explicit deadlines are the most reliable signal.

**Layer 2 — `nrclex` emotion scores (implicit tone):** Scores `fear + anticipation` from the NRC Emotion Lexicon. High fear correlates with urgency phrases like "late fee starts", "will miss", "slips again". High anticipation correlates with upcoming commitments. Weight 0.2 — secondary signal to catch events without explicit dates.

**Layer 3 — Zero-shot classification (language-level urgency):** `cross-encoder/nli-MiniLM2-L6-H768` classifies each event against labels ["urgent", "overdue", "deadline-driven", "informational", "low priority"]. Catches implicit urgency that has neither keywords nor dates: "nudge", "before I forget", "still hasn't sent". Weight 0.3.

### Dynamic Stakeholder Detection (spaCy NER)

All person names are detected dynamically using `en_core_web_sm` NER across the full event corpus. A `StakeholderIndex` tracks each detected person's appearance count and whether they appear in business contexts (email, calendar, business Slack channels). Persons appearing 3+ times in business contexts become HIGH_SIGNAL stakeholders. Events mentioning them receive a signal boost of up to 1.5x.

This design makes the system fully data-driven — no person names are hardcoded. The same engine running on a different user's event stream automatically learns that user's stakeholder network.

---

## 4. Context Construction Strategy

### Token Budget: 100k Total

| Allocation | Tokens |
|---|---|
| System prompt + query instruction | ~10k |
| Generated answer space | ~30k |
| Context window (events) | ~60k |

Context is assembled into structured sections in strict priority order:

1. **Calendar events (today + 48h)** — highest priority; explicitly time-anchored
2. **Open commitments with deadlines** — COMMITMENT-type events involving other persons
3. **Task items** — TASK-type self-notes and action items
4. **Stakeholder signals** — emails and business Slack from high-signal persons
5. **Background context and preferences** — PREFERENCE and CONTEXT types
6. **Resolved contradictions** — always included (small, critical for accuracy)

Sections are filled in order until the 60k token budget is exhausted. This prevents "dumping everything" — if budget runs out after commitments and tasks, background preferences are omitted, which is the right tradeoff for URGENCY queries.

---

## 5. Contradiction and Recency Handling

### Later-Timestamp-Wins Rule

When multiple events in the same topic cluster assert different values for the same fact (deadline date, monetary figure, naming convention), the event with the latest timestamp is treated as canonical. Earlier events asserting conflicting values are dropped from the context and logged in a `contradiction_log`.

### Key Contradictions in This Dataset

| Topic | Stale Value | Canonical Value | Source |
|---|---|---|---|
| UIE proposal deadline | Apr 10 15:00 IST | Apr 13 15:00 IST | Apr 9 Slack (Aarav) |
| Procurement estimate | $42k | $48.5k | Apr 10 Gmail (Cedric) |
| UIE external name | UIE | Unified Intelligence Engine | Apr 10 Gmail (Nina) |

The contradiction log is included at the bottom of the context window with an explicit instruction: "always use CANONICAL values, never STALE ones." This makes the LLM resistant to surfacing the wrong figure even if both events are retrieved.

---

## 6. Failure Modes

| Failure | Likelihood | Mitigation |
|---|---|---|
| stale cache served after new info arrives | Medium | Cache keyed by content hash; invalidated on upsert |
| spaCy NER misclassifies non-person tokens as PERSON | Medium | Validate against minimum frequency threshold (≥2 appearances) before boosting |
| dateparser fails on ambiguous dates (e.g., "Thursday") | Medium | Relative dates resolved against scenario_time; fallback to emotion/zero-shot score |
| Zero-shot classifier wrong on short messages | Medium | Weight 0.3 only; overridden by dateparser score when dates present |
| Gemini hallucination on absent facts | Low-Medium | System prompt explicitly prohibits claims outside context; explicit uncertainty field in output |
| ChromaDB HNSW approximate-NN miss | Low | BM25 stage provides exact-match backup; union of both candidates reduces miss rate |
| Topic cluster mis-assignment in deduplicator | Low | Cluster keywords are broad; false assignment loses dedup benefit but does not corrupt output |

---

## 7. Scaling to Larger Personal-Memory Datasets

| Scale | Change |
|---|---|
| 10k messages | No change needed; HNSW handles it |
| 50k messages | Segment index by time: last-30-days full, older compressed into daily digests |
| 500k messages | FAISS IVF-PQ with int8 quantization; tiered retrieval (summary → expand) |
| Multi-user | Per-user ChromaDB collection; shared model servers |
| Real-time ingestion | Async worker embeds and upserts events as they arrive; signal detector runs on new events only |

---

## 8. Optimization: Sub-2s Latency, -80% Cost

### Baseline bottlenecks (current system)
- Zero-shot classification: ~200ms per event × 200 events = 40s at index time (one-time)
- Embedding 200 events: ~2s (cached after first run)
- Gemini generation: ~1–3s per query

### Changes for sub-2s / -80% cost

**Pre-compute signal scores at ingestion time:** Signal scores are computed once when events are indexed, not per query. Queries only run retrieval + generation. Current design already does this.

**Cache embeddings persistently:** `embedder.py` already implements pickle-based caching. Re-runs skip all embedding computation.

**Two-stage model routing:** For queries that can be answered by simple rule lookup (e.g., "when is my next meeting?"), skip the LLM entirely and return a structured answer from calendar metadata. Only invoke Gemini for complex synthesis queries.

**Precompute daily briefing:** Run the "focus today" query at 06:00 each morning and cache the result. Serve the cached answer for all requests until the next morning or until a new high-urgency event arrives.

**Smaller model for simple queries:** Route TOPIC queries (which require synthesis) to `gemini-2.5-flash`. Route URGENCY queries (which are mostly retrieval + list formatting) to a smaller distilled model or even a deterministic template, cutting cost by 70%+.

**Quantize BM25 + embeddings:** int8 FAISS with product quantization reduces memory 4× and increases throughput, enabling larger candidate sets at the same latency.

**Tradeoff:** Precomputed briefings become stale if a new commitment arrives after 06:00. Solve with incremental invalidation: re-trigger a briefing update any time a new COMMITMENT or TASK event with urgency > 0.8 is indexed.
