# AMA Agent — Agentic AI Flow

> Complete end-to-end documentation for the SNAP by CMRS "Ask Me Anything" feature.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│  Frontend (React / TypeScript)                                         │
│                                                                        │
│  chat-interface.tsx ──► ama.hooks.ts ──► ama.service.ts                │
│       │                     │                  │                       │
│       │   useStreamlitStyleStreaming()          │                       │
│       │          │                             │                       │
│       ▼          ▼                             ▼                       │
│  1. POST /classifier/v1/ama/ask    →  askUsingCelery()                │
│     (returns query_id + stream_url)                                    │
│                                                                        │
│  2. GET /classifier/v1/ama/stream/{query_id}  →  streamCeleryResults() │
│     (SSE stream of events)                                             │
│                                                                        │
│  3. POST /classifier/v1/ama/cancel/{query_id} →  cancelQuery()        │
│     (optional user cancellation)                                       │
└──────────────────────┬──────────────────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  Backend (FastAPI + Celery + Redis)                                     │
│                                                                         │
│  api/v1/ama/ama.py                                                     │
│       │                                                                 │
│       ├── Validate request (AmaRequest schema)                         │
│       ├── Clean filters, extract charts_enabled from toolMode          │
│       ├── Chat history: create/continue chat, save user message        │
│       ├── Dispatch process_ama_agent.delay(...) to Celery              │
│       └── Store "queued" status in Redis, return query_id              │
│                                                                         │
│  worker/tasks/ama_agent.py  (Celery task, 5-min timeout)               │
│       │                                                                 │
│       ├── "Auto Routing"? → Complexity Router (litellm_client.py)      │
│       │       ├── simple→Basic, medium→Fast, complex→Thinking          │
│       │       └── requires_data=False? → chat-only fast path           │
│       │                                                                 │
│       ├── Phase 1: smolagents ToolCallingAgent (agent_service.py)             │
│       │       ├── sql_query        (sql_tool.py)                       │
│       │       ├── search_comments  (search_tool.py)                    │
│       │       └── analyze_comments (analyze_tool.py)                   │
│       │                                                                 │
│       ├── Phase 2: raw_data_complete → UIDs sent to frontend           │
│       │                                                                 │
│       ├── Phase 3: Synthesis LLM streaming (ai_processing_service.py)  │
│       │                                                                 │
│       ├── Phase 4: chart_data (if any)                                 │
│       │                                                                 │
│       ├── Phase 5: complete                                            │
│       │                                                                 │
│       └── Save assistant message to chat history (ChatService)         │
│                                                                         │
│  Redis Streams (redis_stream_manager.py)                               │
│       │                                                                 │
│       └── query_stream:{query_id} ──► SSE endpoint polls via XRANGE   │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 1. Frontend Layer

### Request Schema (`ama.types.ts` → `ChatRequest`)

```typescript
interface ChatRequest {
  question: string
  history?: AmaMessage[]
  model?: AmaModelProvider        // "Auto Routing" | model name
  context?: { filters: {...} }    // datasets, brands, sentiments, etc.
  answerStyle?: string            // Legacy single-select ("CMRS Guidelines")
  answerStyles?: string[]         // Multi-select (["CMRS Guidelines"])
  enableDynamicThinking?: boolean // Controls LLM thinking budget
  maxWorkersKey?: string          // Legacy ("Default 10x")
  chatId?: string                 // Continue existing chat
  userId?: string                 // Required for chat persistence
}
```

### Model Options (`ama.types.ts` → `AmaModelProvider`)

| Enum Value | Display Alias | Backend Alias |
|-----------|--------------|---------------|
| `Auto Routing` | Auto Routing | Complexity router → Basic/Fast/Thinking |
| `gemini-3-flash-preview` | Thinking | Thinking |
| `gemini-2.5-flash` | Fast | Fast |
| `gemini-2.5-flash-lite` | Basic | Basic |
| `gpt-5` | GPT-5 | Direct model |
| `gpt-5-mini` | GPT-5 Mini | Direct model |
| `gpt-5-nano` | GPT-5 Nano | Direct model |

### Two-Step Streaming Flow (`ama.service.ts` + `ama.hooks.ts`)

1. **`askUsingCelery(request)`** — `POST /classifier/v1/ama/ask`
   - Sends the full `ChatRequest` to the classifier API
   - Returns `{ query_id, task_id, status, stream_url, chat_id? }`

2. **`streamCeleryResults(query_id)`** — `GET /classifier/v1/ama/stream/{query_id}`
   - Opens an SSE stream via `fetch()` + `ReadableStream`
   - `useStreamlitStyleStreaming()` hook parses each `data:` line and dispatches callbacks

3. **`cancelQuery(query_id)`** — `POST /classifier/v1/ama/cancel/{query_id}` (optional)
   - Sets `isCancelledRef` flag to stop processing callbacks
   - Closes the stream reader
   - Fires backend cancel API (sets Redis cancellation flag)

### Frontend SSE Event Handling (`ama.hooks.ts`)

| SSE Event Type | Frontend Callback | Effect |
|---------------|------------------|--------|
| `status` | `onThinkingUpdate` | Updates status message |
| `segment_progress` | `onSegmentProgress(progress, total, msg)` | Shows progress bar |
| `analysis_complete` | `onAnalysisComplete(msg)` | Agent done indicator |
| `answer_start` | `onAnswerStart()` | Switches UI to answer mode |
| `answer_chunk` | `onAnswerChunk(content)` | Appends streamed markdown |
| `raw_data_complete` | `onRawDataComplete({data, total_records})` | Enables "Related Data" panel with UIDs |
| `chart_data` | `onChartData(charts[])` | Renders inline charts via `AnalyticsInlineCharts` |
| `complete` / `stream_end` | `onAnswerComplete()` | Finalizes message, closes stream |
| `cancelled` | `onCancelled()` | Cleans up cancelled query |
| `error` | `onError(error)` | Shows error message |

---

## 2. API Endpoint (`api/v1/ama/ama.py`)

### Request Schema (`app/schemas/requests/ama.py`)

```python
class AmaRequest(BaseModel):
    question: str
    model: str = "Auto Routing"
    history: List[Dict[str, str]] = []
    context: Optional[Dict[str, Any]] = None        # { "filters": {...} }
    includeThinking: bool = True
    answerStyle: str = "CMRS Guidelines"             # Legacy single-select
    answerStyles: List[str] = ["CMRS Guidelines"]    # Multi-select
    maxWorkersKey: str = "Default 10x"               # Legacy
    enableDynamicThinking: bool = True               # Thinking budget control
    chatId: Optional[str] = None                     # Continue existing chat
    userId: Optional[str] = None                     # Required for chat persistence
```

### Endpoints

#### `POST /ask` — Submit question

1. **Lazy-load Redis** via `_lazy_load_redis_components()`
2. **Generate `query_id`** (UUID v4)
3. **Extract filters** from `request.context.filters`
4. **Clean filters**:
   - Remove categories: "None", "Unsure", "Irrelevant"
   - Remove products: "HASE Bank", "None"
5. **Extract `charts_enabled`** from `filters.toolMode == 'analytics'` (then remove `toolMode` from filters)
6. **Chat history management** (if `userId` provided):
   - If `chatId` exists → load DB history via `ChatService.get_chat_history()`, get next sequence number
   - If no `chatId` → create new chat via `ChatService.create_chat()` (title = user question)
   - Save user message via `ChatService.add_message(role='user', ...)`
   - Increment `message_sequence` for assistant response
7. **Dispatch to Celery**:
   ```python
   process_ama_agent.delay(
       query_id, question, filters, model,
       history, answer_styles, charts_enabled,
       enable_dynamic_thinking, chat_id, message_sequence, user_id
   )
   ```
8. **Store `queued` status** in Redis hash (`query_status:{query_id}`)
9. **Return** `{ query_id, task_id, status, stream_url, chat_id? }`

#### `GET /stream/{query_id}` — SSE stream

- Returns `StreamingResponse` with `text/event-stream` content type
- Polls Redis stream `query_stream:{query_id}` via `XRANGE` every **0.2 seconds**
- Sends heartbeat every 30 seconds
- **5-minute timeout** (1500 iterations at 0.2s)
- Exits on `complete` or `error` event type
- Each message: `data: {"type": "...", "content": "...", "timestamp": ...}\n\n`

#### `POST /cancel/{query_id}` — Cancel query

- Sets `cancelled:{query_id}` flag in Redis (20-min TTL)
- Publishes `cancelled` event to the stream for immediate frontend response
- Background tasks check `is_cancelled()` and exit early

#### `POST /lookup-uids` — UID lookup

- Takes `{ uids: string[], dataset: string }`
- Returns actual row data from PostgreSQL for the related-data panel

---

## 3. Celery Task (`worker/tasks/ama_agent.py`)

`process_ama_agent` — `bind=True`, 5-minute soft timeout, 330s hard kill.

### Complexity Router ("Auto Routing")

When the user selects "Auto Routing" (the default), the task calls `determine_model_complexity_and_route()` (`ai_processing_service.py` → `llm_route_query()` in `litellm_client.py`). This makes a lightweight LLM call with the "Basic" model to classify the question:

```python
if model == "Auto Routing":
    _model_id, routed_alias, complexity_reason, data_reason, requires_data = (
        determine_model_complexity_and_route(question, history or [])
    )
    model_alias = routed_alias
    # Publish routing_info SSE event to frontend
    stream_manager.publish_message(query_id, "routing_info", json.dumps({
        "model_alias": routed_alias,
        "complexity_reason": complexity_reason,
        "data_reason": data_reason,
        "requires_data": requires_data,
    }))
```

**Complexity → Model mapping:**

| Classification | Model Alias | Use Case |
|---------------|-------------|----------|
| `simple` | Basic | Straightforward lookups, greetings |
| `medium` | Fast | Standard analysis, comparisons |
| `complex` | Thinking | Multi-step reasoning, deep analysis |

**`requires_data` flag:**

The router also determines whether the question needs data tools at all:
- `requires_data=True` → full agent flow (Phase 1–5)
- `requires_data=False` → **chat-only fast path** (skip agent, stream direct LLM response)

### Chat-Only Fast Path

When `requires_data=False` (greetings, follow-ups, general questions that don't need database data):

1. Publish `analysis_complete` + `raw_data_complete([])` (empty UIDs)
2. Build prompt with last 5 history messages + current question
3. Use `CHAT_ONLY_SYSTEM_PROMPT_TEMPLATE` (includes active filter context for awareness)
4. Stream response via `llm_completion_stream()` → `answer_chunk` events
5. Skip chart_data (no charts for chat-only)
6. Continue to Phase 5 (complete + save chat history)

When any other model is selected (not "Auto Routing"), `model_alias` is used directly and the full agent flow always runs.

### Phase-by-Phase Flow

#### Phase 1: Agent Runs Tools

```python
service = AnalyticsAgentService()
result = service.run_agent(
    question, filters, model_alias, history,
    answer_styles, charts_enabled, on_step
)
# Returns: { "narrative": str, "charts": list, "uids": list }
```

SSE events during this phase: `segment_progress` with rotating status messages ("Analyzing data...", "Running queries...", etc.)

#### Phase 2: Raw Data Complete

```python
raw_data_items = [{"answer": narrative[:500], "UIDs": uids}]
stream_manager.publish_message(query_id, "raw_data_complete", json.dumps(raw_data_items))
```

This **unblocks the frontend** — the "Related Data" panel can begin populating while synthesis streams.

#### Phase 3: Synthesis Streaming

```python
final_answer = stream_synthesis_with_gemini(
    question, synthesis_segments, query_id, stream_manager,
    model_alias, answer_styles, enable_dynamic_thinking
)
```

- `synthesis_segments` = agent narrative + chart summary text
- Streams `answer_chunk` events in real-time
- **Fallback**: If synthesis fails, streams the agent's raw narrative directly

#### Phase 4: Chart Data

```python
if charts:
    stream_manager.publish_message(query_id, "chart_data", json.dumps(charts))
```

Only sent when agent produced chart objects.

#### Phase 5: Complete

- Updates Redis status to `completed`
- **3-second buffer delay** to ensure all `answer_chunk` events are delivered
- Publishes `complete` event (terminates frontend SSE stream)
- Saves assistant message to chat history via `ChatService.add_message()`

### Error Handling

| Scenario | Behavior |
|----------|----------|
| Synthesis exception | Fallback to raw agent narrative as `answer_chunk` |
| `SoftTimeLimitExceeded` (5 min) | Sends timeout message + `complete` |
| Any other exception | Sends error message, sets Redis status to `error` |

---

## 4. Agent Service (`core/services/analytics/agent_service.py`)

### `AnalyticsAgentService.run_agent()`

Orchestrates a `smolagents.ToolCallingAgent` with three tools:

1. **Create tools** — each receives the user's filters for CTE scoping
   ```python
   sql_tool = AnalyticsSQLTool(filters=filters)
   search_tool = SearchCommentsTool(filters=filters)
   analyze_tool = AnalyzeCommentsTool(filters=filters, model_alias=model_alias)
   ```

2. **Build system prompt** — assembled per-request from:
   - Database schema (`COMMENTS_SCHEMA_DESCRIPTION`)
   - Active filter description (`_describe_active_filters()`)
   - Answering style instructions (`_build_answering_style()`)
   - Charts instruction (enabled/disabled based on `toolMode` toggle)
   - Multilingual data handling rules (English + Chinese/Cantonese)
   - Tool strategy guide (when to use which tool)

3. **Build user prompt** — includes:
   - Last 5 chat history messages (if available)
   - The current question
   - Reminder to use `final_answer()` with `{narrative, charts}` dict

4. **Run agent** — `agent.run(prompt)`
   - `max_steps=100` (high cap — the 5-min Celery timeout is the real limit; each step is an LLM call so 100 is effectively unlimited)
   - Step callback publishes rotating status phrases via `on_step`
   - Agent autonomously decides tool usage and iteration count

5. **Parse result** — `_parse_result()` tries in order:
   - Direct dict → extract `narrative` + `charts`
   - JSON string → `json.loads()`
   - JSON in markdown code fences → regex extract + parse
   - Brace-matched `{"narrative"...}` extraction
   - Fallback → entire result as plain text narrative

6. **Merge UIDs** — deduped union from all three tools, capped at 100:
   ```python
   sql_tool.fetch_sample_uids(50) + search_tool.collected_uids + analyze_tool.collected_uids
   ```

7. **Cleanup** — `finally` block calls `.cleanup()` on all three tools (disposes DB engines)

### System Prompt: Tool Strategy

The prompt instructs the agent when to use each tool:

- **Quantitative questions** (how many, what percentage, distribution) → `sql_query`
- **Targeted search** (find comments mentioning X, spot-check a topic) → `search_comments`
- **Deep qualitative** (why are customers negative, main themes, root-cause) → `analyze_comments`
- **Comprehensive** (what's happening AND why) → `sql_query` for numbers + `analyze_comments` for depth

### Answering Styles

`_build_answering_style(answer_styles)` translates user selections:

| Style | Instruction |
|-------|-------------|
| `CMRS Guidelines` (default) | Executive summary, data→insight→implication, `~` approximations, suggested next questions |
| `Concise` / `Brief` | Bullet points and short paragraphs only |
| `Detailed` / `Comprehensive` | Thorough with all supporting data |
| `Executive` | C-level stakeholder summary |

---

## 5. Tools

### `sql_query` — Exact Statistics (`sql_tool.py`)

| Aspect | Detail |
|--------|--------|
| **Input** | `query` — SELECT-only SQL against `filtered_comments` |
| **Output** | CSV-formatted result rows (up to 1000 rows) |
| **Security** | `SET TRANSACTION READ ONLY` + 30s `statement_timeout` |
| **Validation** | Regex rejects INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE, GRANT, REVOKE, CREATE, EXECUTE, CALL, COPY, DO, LOCK, VACUUM, REINDEX |
| **Auto-LIMIT** | Appends `LIMIT 1000` if query has no LIMIT clause |
| **UID collection** | `fetch_sample_uids(limit=50)` runs separate query for related-data |
| **Connection** | Synchronous `psycopg2` engine (separate from FastAPI's async engine) |

### `search_comments` — Keyword Search (`search_tool.py`)

| Aspect | Detail |
|--------|--------|
| **Input** | `query` (search terms), `limit` (default 50, max 200) |
| **Output** | Formatted comments: `[UID] (sentiment, date): comment_text` |
| **Search method** | PostgreSQL `to_tsvector('simple', comment_message) @@ plainto_tsquery('simple', :query)` |
| **Fallback** | If full-text returns 0 results, falls back to `ILIKE '%query%'` |
| **Language** | `'simple'` text config for language-agnostic matching (English + Chinese) |
| **UID collection** | `collected_uids` list populated from search results |

### `analyze_comments` — Deep Analysis (`analyze_tool.py`)

| Aspect | Detail |
|--------|--------|
| **Input** | `question` (analysis question) |
| **Output** | Combined LLM summary with themes, patterns, representative quotes |
| **Scale** | Up to **50,000 comments** in chunks of **400** |
| **Parallelism** | `ThreadPoolExecutor` with max **5** concurrent LLM calls |
| **LLM** | `llm_completion()` (non-streaming) per chunk via `resolve_model_alias()` |
| **Chunk prompt** | Instructs LLM to identify themes, quote comments with UIDs, note sentiments, translate Chinese |
| **UID collection** | `collected_uids` from all fetched comments (not just analyzed) |
| **Failure handling** | Individual chunk failures return error string; other chunks continue |

---

## 6. CTE Filter Scoping (`_build_cte_sql`)

All three tools use the same `_build_cte_sql(filters)` function (`sql_tool.py`) to wrap every query in a CTE. This mirrors `CommentRepository.filter_comments()` and ensures tenant/ACL isolation at the SQL level.

```sql
WITH filtered_comments AS (
    SELECT c.*, d.name AS dataset_name
    FROM comments c
    JOIN datasets d ON c.dataset_id = d.id
    WHERE c.has_error = false
      AND d.name = ANY(:datasets)
      AND c.brand_name::jsonb ?| ARRAY[:brands]
      AND COALESCE(
            c.sentiment_classification->0->>'main_sentiment',
            c.sentiment_classification->>'main_sentiment'
          ) = ANY(:sentiments)
      AND c.comment_date >= :start_date
      AND c.comment_date <= :end_date
      ...
)
-- Agent's SQL runs against filtered_comments
```

**Filter handling:**
- **Datasets**: `d.name = ANY(:datasets)`
- **Brands**: `brand_name::jsonb ?| ARRAY[:brands]`
- **Sentiments**: Capitalized ("positive" → "Positive") before matching
- **Categories**: `jsonb_array_elements(category_classification::jsonb)->>'category_name'`
- **Products**: `jsonb_array_elements(product_classification::jsonb)->>'product_name'`
- **Date range**: Start date as-is, end date set to `23:59:59`

---

## 7. Synthesis (`core/services/ai_processing_service.py`)

### `stream_synthesis_with_gemini()`

Takes the agent's raw narrative + chart summaries and produces a polished streaming response.

**Flow:**
1. Combine agent output into `synthesis_segments`
2. Build prompt via `SYNTHESIS_PROMPT_TEMPLATE` using `.replace()` (NOT `.format()` — avoids crashes on `{curly braces}` in agent output)
3. If "CMRS Guidelines" in `answer_styles` → prepend the full `CMRS_GUIDELINES` prompt (~155 lines of structured formatting rules)
4. **Try streaming** via `llm_completion_stream()`:
   - Each chunk published as `answer_chunk` SSE event
   - Accumulated answer returned for chat history
5. **Fallback to non-streaming** if stream fails:
   - `llm_completion()` returns full text
   - Chunked into 100-char pieces and published as `answer_chunk` events
6. **Final fallback**: "Analysis completed based on processed data segments."

### CMRS Guidelines (`CMRS_GUIDELINES` constant)

Detailed formatting rules for the AI response:
- **Default style**: Executive summary → trend → insight → implication → reference snippets → suggested next questions
- **Style preferences**: Concise, structured, client-ready; data→insight→implication story; `~` approximations
- **Specific templates**: Sentiment Trend, Volume/Peaks, Crisis/Negative, Topics/Themes, Competitor Benchmarking
- **Operational notes**: Use `~` before numbers, code blocks before explanation, combine templates for complex questions

### `enableDynamicThinking`

Controls LLM reasoning/thinking budget:
- Passed through entire pipeline: Request → Task → Synthesis
- `enable_thinking = enable_dynamic_thinking and "-no-thinking" not in model_name`
- For Gemini models, translated to `thinking_config` in `build_extra_body()`:
  - **Gemini 3+**: `thinking_level` ("high" if enabled, "minimal" if disabled)
  - **Gemini 2.5**: `thinking_budget` (-1 for dynamic, 0 to disable)
  - **Pro models**: Cannot fully disable thinking (minimum budget 1024)

---

## 8. LLM Model Stack

### Model Alias Resolution (`core/services/llm_utils.py`)

```
User selection (frontend) → model alias → resolve_model_alias() → LiteLLM model ID
```

| Alias | Primary Model | Fallback |
|-------|--------------|----------|
| `"Thinking"` | `gemini/gemini-3-flash-preview` | `openrouter/google/gemini-3-flash-preview` |
| `"Fast"` | `gemini/gemini-2.5-flash` | `openrouter/google/gemini-2.5-flash` |
| `"Basic"` | `gemini/gemini-2.5-flash-lite` | `openrouter/google/gemini-2.5-flash` |
| `"Auto Routing"` | **Complexity router** → Basic / Fast / Thinking (see §3) | N/A |

Resolution priority: Gemini direct → OpenRouter fallback → first available provider.

### Key Rotation (`get_next_api_key`)

- Thread-safe round-robin via `threading.Lock`
- Comma-separated API keys per provider in `.env` (e.g., `GEMINI_API_KEY=key1,key2,key3`)
- `RotatingKeyLiteLLMModel` (for smolagents) refreshes key on each `generate()` call

### LLM Functions (`core/services/litellm_client.py`)

| Function | Used By | Mode |
|----------|---------|------|
| `llm_completion()` | Analyze tool chunks, synthesis fallback | Sync, non-streaming |
| `llm_completion_stream()` | Synthesis primary path, chat-only fast path | Sync, streaming generator |
| `llm_route_query()` | Auto Routing complexity classification | Sync, non-streaming ("Basic" model) |
| `llm_acompletion()` | Old RAG chunk processing | Async, non-streaming |

All functions: auto-resolve model alias, rotate API keys, handle retries with exponential backoff, configure thinking budget.

---

## 9. Redis Streaming (`core/services/redis_stream_manager.py`)

### Architecture

Two Redis clients:
- **Async** (`redis.asyncio`) — for status hash operations (`HSET`/`HGETALL`) in FastAPI context
- **Sync** (`redis`) — for stream operations (`XADD`/`XRANGE`) in Celery context

### Redis Keys

| Key Pattern | Type | TTL | Purpose |
|-------------|------|-----|---------|
| `query_status:{query_id}` | Hash | 20 min | Query metadata (status, task_id, model) |
| `query_stream:{query_id}` | Stream | 20 min | SSE event messages |
| `completed_chunks:{query_id}` | String (counter) | 20 min | Chunk progress tracking |
| `cancelled:{query_id}` | String ("true") | 20 min | Cancellation flag |

### `publish_message(query_id, type, content)`

1. `XADD` to `query_stream:{query_id}` (append to stream)
2. `PUBLISH` to `query_updates:{query_id}` (pub/sub for real-time notifications)
3. Set 20-min expiration on stream key

### `get_stream_messages(query_id, last_id)`

- First read: `XRANGE query_stream:{id} - + COUNT 100`
- Subsequent: `XRANGE query_stream:{id} ({last_id} + COUNT 100` (exclusive of last_id)
- Returns decoded `[(msg_id, {type, content, timestamp, query_id}), ...]`

---

## 10. Chat History (`core/services/chat_service.py`)

### When `userId` is provided:

1. **API endpoint** (`/ask`):
   - Creates new chat or continues existing (`chatId`)
   - Saves user message immediately with current sequence number
   - Loads DB history (overrides request history) for existing chats
   - Passes `chat_id`, `message_sequence`, `user_id` to Celery task

2. **Celery task** (after synthesis completes):
   - Saves assistant message via `ChatService.add_message(role='assistant', ...)`
   - Metadata: `{ model, processing_time, charts, related_data, message_type }`
   - `message_type`: `"final_answer_with_related_data"` if UIDs present, else `"ama_agent"`

### ChatService

- Standalone async SQLAlchemy engine (separate from FastAPI's request-scoped sessions)
- Lazy initialization — works in both FastAPI and Celery contexts
- Models: `Chat` (id, user_id, title, model, filters) + `ChatMessage` (id, chat_id, role, content, sequence, metadata)

---

## 11. SSE Event Types (Complete Reference)

| Event | Content | Producer | When |
|-------|---------|----------|------|
| `status` | `"Starting analysis..."` | SSE endpoint | Immediate connection confirmation |
| `routing_info` | JSON: `{model_alias, complexity_reason, data_reason, requires_data}` | Celery task | After Auto Routing resolves model |
| `segment_progress` | Status text + optional progress/total | Agent step callback | During agent tool execution |
| `analysis_complete` | `"Analysis completed"` | Celery task | After agent finishes |
| `raw_data_complete` | JSON: `[{answer, UIDs}]` | Celery task | After agent — unblocks frontend related-data |
| `answer_start` | `"Generating final synthesis..."` | Celery task | Before synthesis begins |
| `answer_chunk` | Streamed markdown text | Synthesis LLM | During synthesis (real-time) |
| `chart_data` | JSON: `[{title, type, data}]` | Celery task | After synthesis (if charts exist) |
| `complete` | `"Processing completed"` | Celery task | Final event — terminates stream |
| `cancelled` | `"Query cancelled by user"` | Cancel endpoint | When user cancels |
| `error` | Error message | Celery task / stream | On failure |
| `heartbeat` | `"Waiting... (Xs)"` | SSE endpoint | Every 30s during idle |
| `stream_end` | `"Stream completed"` | SSE endpoint | After `complete`/`error` |

---

## 12. Chart Data Format

```json
[
  {
    "title": "Sentiment Distribution",
    "type": "pie",
    "data": {
      "labels": ["Positive (52.3%)", "Negative (30.1%)", "Neutral (17.6%)"],
      "data": [523, 301, 176],
      "colors": ["#28a745", "#dc3545", "#6c757d"],
      "total": 1000
    }
  }
]
```

**Color palette:**
- Positive: `#28a745` (green) | Negative: `#dc3545` (red) | Neutral: `#6c757d` (gray) | Mixed: `#fd7e14` (orange)
- General: `#007bff`, `#6f42c1`, `#17a2b8`, `#ffc107`, `#20c997`, `#e83e8c`

**Rules:** Pie for ≤4 categories, bar for >4. Labels include percentages rounded to 1 decimal.

Charts are rendered inline in assistant messages via the `AnalyticsInlineCharts` frontend component.

---

## 13. Key Files

### Backend (`cmrs-classifier`)

| File | Purpose |
|------|---------|
| `api/v1/ama/ama.py` | FastAPI endpoints: `/ask`, `/stream`, `/cancel`, `/lookup-uids` |
| `app/schemas/requests/ama.py` | `AmaRequest` Pydantic schema |
| `worker/tasks/ama_agent.py` | Celery task — orchestrates full AMA flow |
| `worker/__init__.py` | Celery app config, task routing (`ama-queue`) |
| `core/services/analytics/agent_service.py` | smolagents ToolCallingAgent orchestration + prompts |
| `core/services/analytics/sql_tool.py` | SQL tool + CTE filter builder + schema description |
| `core/services/analytics/search_tool.py` | Full-text comment search tool |
| `core/services/analytics/analyze_tool.py` | Deep chunked LLM analysis tool |
| `core/services/analytics/litellm_model.py` | `RotatingKeyLiteLLMModel` — smolagents adapter |
| `core/services/ai_processing_service.py` | Synthesis streaming + CMRS Guidelines + `determine_model_complexity_and_route()` |
| `core/services/litellm_client.py` | LLM completion functions + complexity router (`llm_route_query`) |
| `core/services/llm_utils.py` | Model alias resolution, key rotation, error sanitization |
| `core/services/redis_stream_manager.py` | Redis Streams pub/sub for SSE |
| `core/services/chat_service.py` | Chat history CRUD (Chat + ChatMessage models) |
| `core/config.py` | Pydantic BaseSettings — model aliases, API keys, DB config |
| `tests/core/services/test_ama_agent_flow.py` | 76 unit tests for the full agent flow |

### Frontend (`cmrs-frontend`)

| File | Purpose |
|------|---------|
| `src/api/agent/ama.service.ts` | API client: `askUsingCelery`, `streamCeleryResults`, `cancelQuery` |
| `src/api/agent/ama.hooks.ts` | React hooks: `useStreamlitStyleStreaming`, `useUIDLookupQuery` |
| `src/api/agent/ama.types.ts` | TypeScript types: `ChatRequest`, `AmaModelProvider`, chart types |
| `src/api/agent/ama.streaming.ts` | Legacy direct-streaming hook (not used in current flow) |
| `src/features/app/agent/components/chat-interface.tsx` | Main chat UI (~3500 lines) |

---

## 14. Legacy Pipelines (Deprecated)

The old two-pipeline routing is still registered in `worker/__init__.py` but **no longer called** from `/ask`:

| Pipeline | Task | File | Status |
|----------|------|------|--------|
| RAG | `process_rag_with_celery` | `worker/tasks/ama.py` | Deprecated — used Celery CHORD with parallel chunk processing |
| Analytics | `process_analytics_with_celery` | `worker/tasks/analytics.py` | Deprecated — used single ToolCallingAgent with SQL tool only |

Note: `llm_route_query()` in `litellm_client.py` is **actively used** by the current AMA agent for "Auto Routing" model selection (see Section 3). It is not legacy.
