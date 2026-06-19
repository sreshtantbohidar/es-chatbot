# ES Intelligence Chatbot — API Reference

> **Base URL:** `http://localhost:8000`
> **Server:** Flask (`server.py`)
> **Content-Type:** `application/json` for all POST requests
> **All endpoints return JSON.**

---

## Table of Contents

1. [System Endpoints](#1-system-endpoints)
2. [Session Management](#2-session-management)
3. [Data Fetching](#3-data-fetching)
4. [Chat / Ask](#4-chat--ask)
5. [One-Shot Ask](#5-one-shot-ask)
6. [Data Models](#6-data-models)
7. [Error Responses](#7-error-responses)
8. [Complete UI Flow Example](#8-complete-ui-flow-example)

---

## 1. System Endpoints

### GET /api/health

Health check. Returns ES cluster status and LLM config.

**Request:**
```
GET /api/health
```

**Response 200:**
```json
{
  "status": "ok",
  "es_cluster": "elasticsearch",
  "es_version": "8.18.3",
  "llm_model": null
}
```

**Response 200 (degraded — ES unreachable):**
```json
{
  "status": "degraded:ConnectionError(...)",
  "llm_model": null
}
```

---

### GET /api/models

List all available Ollama models.

**Request:**
```
GET /api/models
```

**Response 200:**
```json
{
  "models": [
    {"name": "llama3:8b-instruct-q8_0", "size_gb": 8.5},
    {"name": "gemma3:4b", "size_gb": 3.3},
    {"name": "gemma3:12b-it-q8_0", "size_gb": 13.4},
    {"name": "qwen3:14b", "size_gb": 9.3},
    {"name": "deepseek-r1:7b", "size_gb": 4.7},
    {"name": "deepseek-r1:14b", "size_gb": 9.0},
    {"name": "gpt-oss:20b", "size_gb": 13.8},
    {"name": "gemma4:26b", "size_gb": 18.0},
    {"name": "qwen2.5:14b", "size_gb": 9.0},
    {"name": "qwen3.5:9b", "size_gb": 6.6},
    {"name": "gemma2:9b-instruct-q8_0", "size_gb": 9.8},
    {"name": "phi4-mini-reasoning:3.8b-fp16", "size_gb": 7.7},
    {"name": "qwen2.5-coder:7b", "size_gb": 4.7},
    {"name": "nomic-embed-text:latest", "size_gb": 0.3},
    {"name": "bge-m3:latest", "size_gb": 1.2}
  ],
  "default": null
}
```

**Note:** Embedding models (`embed`, `bge-m3`) should be filtered out in the UI when listing LLM models.

---

### GET /api/categories

List all available data categories.

**Request:**
```
GET /api/categories
```

**Response 200:**
```json
{
  "categories": [
    "Force Disposition",
    "Training Areas",
    "Infra Development",
    "PLA Sitrep",
    "General Area",
    "Movement",
    "AIR Aspects",
    "SAM Deployment",
    "Mobile Interception",
    "Overall Deployment"
  ]
}
```

---

## 2. Session Management

### POST /api/session/create

Create a new chat session. Must be called before fetch and ask.

**Request:**
```
POST /api/session/create
Content-Type: application/json
```

**Body:**
```json
{
  "session_id": "my-session-001",       // REQUIRED — unique string
  "llm_model": "llama3:8b-instruct-q8_0",  // OPTIONAL — defaults to first available model
  "max_turns": 10                          // OPTIONAL — max Q&A exchanges (default: 10)
}
```

**Response 200:**
```json
{
  "session_id": "my-session-001",
  "created_at": "2026-06-19T11:12:46.033453"
}
```

**Response 400** — missing session_id:
```json
{"error": "session_id required"}
```

**Response 409** — session already exists:
```json
{"error": "exists"}
```

---

### GET /api/session/status

Get current session state, loaded data info, and conversation history.

**Request:**
```
GET /api/session/status?session_id=my-session-001
```

**Response 200:**
```json
{
  "session_id": "my-session-001",
  "is_loaded": true,
  "total_hits": 1930,
  "documents_stored": 1556,
  "turns_used": 2,
  "turns_remaining": 8,
  "history": [
    {
      "turn": 1,
      "question": "What are the main infrastructure types?",
      "answer": "**Unique infra types (47 total)**...",
      "used_rag": true,
      "timestamp": "206-06-19T11:15:00.000000"
    }
  ]
}
```

**Response 404:**
```json
{"error": "not found"}
```

---

### DELETE /session

Delete a session and free memory.

**Request:**
```
DELETE /session?session_id=my-session-001
```

**Response 200:**
```json
{"status": "deleted"}
```

---

### POST /session/reset

Reset a session — clears conversation history and loaded data, but keeps the session alive.

**Request:**
```
POST /session/reset?session_id=my-session-001
```

**Response 200:**
```json
{"status": "reset"}
```

**Response 404:**
```json
{"error": "not found"}
```

---

## 3. Data Fetching

### POST /api/session/fetch

Fetch data from Elasticsearch into the session. This is a long-running call (scroll API fetches ALL matching docs).

**Request:**
```
POST /api/session/fetch?session_id=my-session-001
Content-Type: application/json
```

**Body (Category mode):**
```json
{
  "mode": "category",
  "category": "Infra Development",
  "date_from": "2025-01-01",    // OPTIONAL — ISO date string
  "date_to": "2025-12-31",      // OPTIONAL — ISO date string
  "date_field": "@timestamp"     // OPTIONAL — ES date field to filter on (default: "@timestamp")
}
```

**Body (Raw Query mode):**
```json
{
  "mode": "raw_query",
  "raw_query": {
    "query": {
      "bool": {
        "must": [{"exists": {"field": "infra_type"}}],
        "must_not": [{"term": {"form_status": 5}}]
      }
    }
  },
  "date_from": "2025-01-01",
  "date_to": "2025-12-31",
  "date_field": "@timestamp"
}
```

**Response 200:**
```json
{
  "total_hits": 1930,
  "documents_stored": 1556,
  "warnings": ["Deduplicated 374 docs by description_hash (1930 → 1556 unique)."]
}
```

**Response 404:**
```json
{"error": "not found"}
```

**Response 500:**
```json
{"error": "Elasticsearch query failed: ..."}
```

**Important notes:**
- `documents_stored` may be less than `total_hits` due to deduplication
- The `raw_query` field can be either a JSON object or a JSON string (string will be parsed internally)
- Date filters use the `@timestamp` field by default (override with `date_field`)

---

## 4. Chat / Ask

### POST /api/session/ask

Ask a question about the loaded data. This is the main chat endpoint.

**Request:**
```
POST /api/session/ask?session_id=my-session-001
Content-Type: application/json
```

**Body:**
```json
{
  "question": "What are the main infrastructure types?",
  "debug": false,     // OPTIONAL — include debug info in response (default: false)
  "mediate": true     // OPTIONAL — use mediator agent for answer formatting (default: true)
}
```

**Response 200:**
```json
{
  "answer": "**Unique infra types (47 total)** (out of 1930 documents):\n\n  • solar panelss (325 docs)\n  • sam infrastructure (301 docs)\n  ...",
  "sources_used": 47,
  "debug": {
    "mode": "agg-LIST_UNIQUE",
    "field": "infra_type.keyword",
    "total": 1930,
    "buckets": 47,
    "mediator": {
      "mediator": "active",
      "source": "llm_with_docs"
    }
  }
}
```

**Response 400** — no data loaded:
```json
{"error": "no data loaded"}
```

**Response 400** — missing question:
```json
{"error": "question is required"}
```

**Response 404** — session not found:
```json
{"error": "not found"}
```

**Response 500** — processing error:
```json
{"error": "Error generating answer: ..."}
```

**Important notes:**
- This endpoint makes multiple LLM calls internally (mediator decision + retrieval + formatting)
- With large datasets (1000+ docs), response time can be 30-120+ seconds
- The `debug` field is only populated when `debug: true` is passed
- When `mediate: true`, the mediator decides RAG vs DIRECT, then formats the answer
- When `mediate: false`, raw pipeline output is returned

---

## 5. One-Shot Ask

### POST /api/ask

Fetch data and ask a question in a single call. No session management needed.

**Request:**
```
POST /api/ask
Content-Type: application/json
```

**Body:**
```json
{
  "question": "Summarize the latest deployments",
  "llm_model": "llama3:8b-instruct-q8_0",  // OPTIONAL
  "debug": false,                            // OPTIONAL
  "mediate": true,                           // OPTIONAL
  "fetch": {
    "mode": "category",
    "category": "Overall Deployment",
    "date_from": "2025-01-01",
    "date_to": "2025-12-31",
    "date_field": "@timestamp"
  }
}
```

**Response 200:**
```json
{
  "answer": "...",
  "sources_used": 15,
  "total_hits": 3788,
  "debug": {...}
}
```

**Response 400** — missing question:
```json
{"error": "question is required"}
```

**Response 500:**
```json
{"error": "..."}
```

---

## 6. Data Models

### ChatSession

| Field | Type | Description |
|-------|------|-------------|
| session_id | string | Unique identifier |
| max_turns | int | Max Q&A exchanges (default: 10) |
| turns_used | int | Exchanges used so far |
| turns_remaining | int | Exchanges remaining |
| is_loaded | boolean | Whether data is loaded |
| total_hits | int | Total ES hits for the query |
| documents_stored | int | Unique docs after dedup |
| history | array | List of past Q&A exchanges |

### History Entry

| Field | Type | Description |
|-------|------|-------------|
| turn | int | Turn number (1-indexed) |
| question | string | User's question |
| answer | string | Assistant's answer |
| used_rag | boolean | Whether RAG pipeline was used |
| timestamp | string | ISO timestamp |

### Debug Object

| Field | Type | Description |
|-------|------|-------------|
| mode | string | `agg-COUNT`, `agg-TOP_N`, `agg-LIST_UNIQUE`, `agg-GROUP_BY`, `direct`, `rag` |
| field | string | Aggregation field (for agg modes) |
| total | int | Total hits in aggregation |
| buckets | int | Number of unique values |
| mediator | object | Mediator status (`active`/`failed`) |

---

## 7. Error Responses

All errors follow this format:

```json
{"error": "error message string"}
```

**Common HTTP status codes:**

| Status | Meaning |
|--------|---------|
| 200 | Success |
| 400 | Bad request (missing required field, no data loaded) |
| 404 | Session not found |
| 409 | Session already exists |
| 500 | Internal server error (ES or LLM failure) |

---

## 8. Complete UI Flow Example

### Step 1: Initialize — get models and categories

```
GET /api/models       → populate model dropdown
GET /api/categories  → populate category dropdown
```

### Step 2: Create session

```
POST /api/session/create
Body: {"session_id": "chat-20260619-001", "llm_model": "llama3:8b-instruct-q8_0"}
```

### Step 3: Fetch data

```
POST /api/session/fetch?session_id=chat-20260619-001
Body: {"mode": "category", "category": "Infra Development", "date_from": "2025-01-01", "date_to": "2025-12-31"}
→ Returns: {"total_hits": 1930, "documents_stored": 1556}
```

### Step 4: Ask questions (repeat for each user question)

```
POST /api/session/ask?session_id=chat-20260619-001
Body: {"question": "What are the main infrastructure types?"}
→ Returns: {"answer": "...", "sources_used": 47}
```

### Step 5: Check session status (optional — for turn counter, history)

```
GET /api/session/status?session_id=chat-20260619-001
→ Returns: {"turns_used": 1, "turns_remaining": 9, "history": [...]}
```

### Step 6: Reset or delete when done

```
POST /session/reset?session_id=chat-20260619-001    → clear history, keep session
DELETE /session?session_id=chat-20260619-001       → delete session entirely
```

---

## Quick Reference Card

```
POST   /api/session/create              → Create session
GET    /api/session/status?session_id= → Session info
POST   /api/session/fetch?session_id=  → Fetch ES data
POST   /api/session/ask?session_id=    → Ask question
DELETE /session?session_id=            → Delete session
POST   /session/reset?session_id=       → Reset session
POST   /api/ask                         → One-shot (fetch + ask)
GET    /api/health                      → Health check
GET    /api/models                      → List models
GET    /api/categories                  → List categories
```
