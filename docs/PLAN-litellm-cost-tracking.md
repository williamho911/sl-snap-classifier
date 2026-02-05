# LiteLLM Cost Tracking - CMRS Classifier

## Overview

Add per-call LLM cost tracking using the **base `litellm` package** (already installed, no proxy needed).
Each LLM call → extract usage from response → INSERT to PostgreSQL immediately (fire-and-forget).

**No in-memory state.** PostgreSQL is the only source of truth. Safe across pod restarts and multiple instances.

---

## Architecture

```
llm_completion() / llm_acompletion()
    │
    ├── response = litellm.completion(...)
    ├── tokens = response.usage  (prompt_tokens, completion_tokens)
    ├── cost = litellm.completion_cost(response)  (USD)
    │
    └── fire-and-forget background thread → INSERT INTO llm_usage_logs
```

---

## 1. New Table: `llm_usage_logs`

```sql
CREATE TABLE llm_usage_logs (
    id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_slug       VARCHAR(100) NOT NULL DEFAULT 'default',  -- Per-tenant tracking
    model             VARCHAR(200) NOT NULL,
    provider          VARCHAR(50) NOT NULL,
    prompt_tokens     INTEGER,
    completion_tokens INTEGER,
    total_tokens      INTEGER,
    cost_usd          NUMERIC(12, 8),
    task_type         VARCHAR(50) NOT NULL,  -- "ama_chunk", "ama_synthesis", "ama_routing", "classification"
    query_id          VARCHAR(255),
    chat_id           UUID,
    duration_ms       INTEGER,
    is_stream         BOOLEAN DEFAULT FALSE,
    success           BOOLEAN DEFAULT TRUE,
    error_message     TEXT,
    metadata          JSONB,
    created_at        TIMESTAMP NOT NULL DEFAULT NOW()
);

-- Indexes
CREATE INDEX idx_llm_usage_logs_created_at  ON llm_usage_logs (created_at);
CREATE INDEX idx_llm_usage_logs_tenant_slug ON llm_usage_logs (tenant_slug);
CREATE INDEX idx_llm_usage_logs_task_type   ON llm_usage_logs (task_type);
CREATE INDEX idx_llm_usage_logs_model       ON llm_usage_logs (model);
CREATE INDEX idx_llm_usage_logs_query_id    ON llm_usage_logs (query_id);
-- Composite: tenant cost queries (e.g., cost by tenant per day)
CREATE INDEX idx_llm_usage_logs_tenant_date ON llm_usage_logs (tenant_slug, created_at);
```

No foreign keys (log table - should never block other operations).

---

## 2. Files to Create (3)

### `app/models/llm_usage_log.py`
SQLAlchemy model matching the table above. Follow `Comment` model pattern.

### `core/services/usage_log_service.py`
Fire-and-forget DB logging service. Follow `ChatService` pattern:
- Lazy-initialized standalone async engine (works in both FastAPI and Celery contexts)
- `async def log_usage(...)` — single INSERT
- `log_usage_fire_and_forget(...)` — spawns daemon thread, creates its own event loop, calls `log_usage()`, never raises
- Module-level singleton `_usage_log_service`

### `migrations/versions/20260205010000_create_llm_usage_logs_table.py`
Alembic migration. Follow `20260113010000` pattern. `down_revision = '20260113010000'`.

---

## 3. Files to Modify (5)

### `app/models/__init__.py`
Add `from .llm_usage_log import LlmUsageLog`.

### `core/services/litellm_client.py` (main changes)
Add `usage_context: Optional[Dict] = None` param to all 4 wrapper functions.

**`llm_completion()`** and **`llm_acompletion()`** (non-streaming):
```python
start_time = time.time()
# ... existing retry loop ...
response = completion(...)  # or acompletion(...)

# NEW: Log usage before extracting content
if usage_context:
    log_usage_fire_and_forget(
        model=resolved_model,
        provider=provider,
        usage=response.usage,
        response_obj=response,
        duration_ms=int((time.time() - start_time) * 1000),
        is_stream=False,
        usage_context=usage_context,
    )

return response.choices[0].message.content or ""
```

**`llm_completion_stream()`** and **`llm_acompletion_stream()`** (streaming):
```python
response = completion(..., stream=True, stream_options={"include_usage": True})

usage_data = None
for chunk in response:
    if hasattr(chunk, 'usage') and chunk.usage:
        usage_data = chunk.usage  # Capture from final chunk
    # ... existing yield logic ...

# NEW: After stream completes
if usage_context:
    log_usage_fire_and_forget(
        model=resolved_model, provider=provider,
        usage=usage_data, response_obj=None,
        duration_ms=..., is_stream=True,
        usage_context=usage_context,
    )
```

**`llm_route_query()`**: Pass `usage_context={"task_type": "ama_routing"}` to its internal `llm_completion()` call.

### `core/services/ai_processing_service.py`
Pass `usage_context` to the 3 LLM call sites:

| Line | Call | usage_context |
|------|------|---------------|
| ~217 | `llm_acompletion()` in `_process_chunk_with_ai_internal()` | `{"task_type": "ama_chunk", "query_id": query_id}` |
| ~315 | `llm_completion_stream()` in `stream_synthesis_with_gemini()` | `{"task_type": "ama_synthesis", "query_id": query_id}` |
| ~337 | `llm_completion()` in `stream_synthesis_with_gemini()` (fallback) | `{"task_type": "ama_synthesis", "query_id": query_id}` |

Thread `query_id` from caller params (already available in these functions).

### `core/services/gemini_client.py`
In `process_single_task()` (~line 138), pass to `llm_completion()`:
```python
usage_context={"task_type": "classification", "tenant_slug": tenant_slug, "classification_type": classification_name}
```
Need to thread `tenant_slug` param into `run_multi_classification_pipeline()` → `process_single_task()`.

### `worker/tasks/ama.py`
Pass `tenant_slug` and `query_id` through to `process_chunk_with_ai()` and `stream_synthesis_with_gemini()` (both already available in the Celery task params).

### `worker/tasks/classification.py`
Add `tenant_slug: Optional[str] = None` param to `classify_s3_file_task()`. Pass it to `GeminiClient.run_multi_classification_pipeline()`.

### `api/v1/classification/classification.py`
Add `X-Tenant-Slug` header to the S3 classification endpoint (same pattern as AMA). Pass to `classify_s3_file_task.delay(tenant_slug=tenant_slug)`.

---

## 4. Usage Context Dict

Passed by each call site to identify the LLM call:

| Call Site | task_type | tenant_slug | Extra Fields |
|-----------|-----------|-------------|-------------|
| AMA chunk processing | `"ama_chunk"` | from Celery task param | query_id |
| AMA synthesis (stream) | `"ama_synthesis"` | from Celery task param | query_id |
| AMA synthesis (fallback) | `"ama_synthesis"` | from Celery task param | query_id |
| Query routing | `"ama_routing"` | from Celery task param | — |
| Classification pipeline | `"classification"` | from Celery task param | classification_type |

**`tenant_slug` availability:**
- **AMA flow**: Already in `process_rag_with_celery()` param (from `X-Tenant-Slug` header)
- **Classification flow**: Need to add `X-Tenant-Slug` header to classification endpoint + pass to `classify_s3_file_task()`

---

## 5. Fire-and-Forget Pattern

```python
def log_usage_fire_and_forget(model, provider, usage, response_obj, duration_ms, is_stream, usage_context, success=True, error_msg=None):
    """Never raises. Spawns daemon thread to write to DB."""
    try:
        thread = threading.Thread(
            target=_sync_write_usage,
            args=(...),
            daemon=True,
        )
        thread.start()
    except Exception:
        pass  # Never let logging break LLM calls

def _sync_write_usage(...):
    """Runs in background thread with its own event loop."""
    try:
        loop = asyncio.new_event_loop()
        loop.run_until_complete(usage_log_service.log_usage(...))
        loop.close()
    except Exception as e:
        logger.debug(f"Usage logging failed (non-fatal): {e}")
```

**Safety guarantees:**
- Logging failure never affects LLM response
- Each thread does one INSERT then exits
- Daemon threads die with the process (no orphans)
- Works in both sync (Celery) and async (FastAPI) contexts

---

## 6. Cost Calculation

```python
cost = None
try:
    cost = litellm.completion_cost(completion_response=response_obj)
except Exception:
    pass  # Model may not have pricing data in LiteLLM's DB
```

For streaming (no full response object):
```python
try:
    cost = litellm.completion_cost(
        model=model,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
    )
except Exception:
    pass
```

If cost can't be calculated, log entry is still created with `cost_usd=NULL`. Duration and token counts are still valuable.

---

## 7. Implementation Order

1. Create `app/models/llm_usage_log.py` (model with `tenant_slug` field)
2. Register in `app/models/__init__.py`
3. Create Alembic migration
4. Create `core/services/usage_log_service.py` (service + fire-and-forget helpers)
5. Modify `core/services/litellm_client.py` (add `usage_context` param, capture response, log)
6. Modify `core/services/ai_processing_service.py` (pass usage_context with tenant_slug at 3 call sites)
7. Modify `core/services/gemini_client.py` (add tenant_slug param, pass usage_context in classification)
8. Modify `worker/tasks/ama.py` (thread tenant_slug + query_id through to AI service calls)
9. Modify `worker/tasks/classification.py` (add tenant_slug param to classify_s3_file_task)
10. Modify `api/v1/classification/classification.py` (add X-Tenant-Slug header, pass to Celery task)
11. Run migration
12. Test

---

## 8. Verification

- Run `make migrate` to apply the new table
- Trigger an AMA question → check `llm_usage_logs` table has rows for `ama_routing`, `ama_chunk`, `ama_synthesis`
- Trigger a classification job → check rows for `classification` task_type
- Verify `tenant_slug` is populated correctly per tenant
- Verify `cost_usd` is populated (non-NULL) for Gemini models
- Verify pod restart doesn't lose any data (all in PostgreSQL)
- Verify logging failure doesn't break LLM calls (test by temporarily breaking DB connection for the usage service)
- Query example: `SELECT tenant_slug, task_type, SUM(cost_usd) FROM llm_usage_logs GROUP BY tenant_slug, task_type`
