# TripMate — Implementation Plan

> **Status:** Draft plan awaiting review and approval — **no code written, no dependencies installed, no existing files modified.**  
> **Single Source of Truth:** [SPEC.md](SPEC.md) (confirmed decisions `Q-1` through `Q-7`).  
> **Target Effort:** Practical for a focused technical assessment completed across **3 development sessions** (~1–2 focused hours per session, excluding final Loom recording).  
> **Confirmed Stack:** Python 3.10+ (local: `3.13.6`), `uv` + `pyproject.toml`, `LangGraph`, provider-generated embeddings + ChromaDB, Option B mock weather lookup (4 cities × 12 months), `pytest`, live-LLM-only agent tests, gitignored `tripmate-destination-data/`.

---

## 1. Project Implementation Overview

### 1.1 Goal
Build the **agentic core of TripMate**: a small, readable, modular natural-language travel assistant powered by **LangGraph** that dynamically selects, orders, and synthesizes tool calls (rather than using hardcoded keyword routing) for the 4 supported destinations (**Bangkok, Barcelona, Reykjavik, Tokyo**).

### 1.2 Confirmed Decisions Carried Forward (Unchanged from `SPEC.md`)
| ID | Decision | Locked Choice |
|---|---|---|
| **Q-1** | Agent framework | **LangGraph** (single-agent graph with bounded tool loop; chat provider/model still TBD) |
| **Q-2** | RAG retrieval | **Provider-generated embeddings + ChromaDB** (embedding provider/model still TBD) |
| **Q-3** | Weather source | **Option B — deterministic 4-city × 12-month mock lookup table** (labelled as typical seasonal averages) |
| **Q-4** | Dataset repo hygiene | **`tripmate-destination-data/` stays gitignored** (setup instructions + approved separate delivery path) |
| **Q-5** | Tooling | **`uv` + `pyproject.toml` + `pytest`** |
| **Q-6** | Grounding policy | **Strict grounding** — decline or state unavailable when unsupported by tool outputs; no parametric travel facts |
| **Q-7** | Agent test policy | **Live LLM tests only** for routing and end-to-end integration tests (pure deterministic unit tests for RAG math/parsing and weather logic) |

### 1.3 Delivery Cadence (Suggested 3-Session Plan)
| Session | Stages Covered | Milestone Reached |
|---|---|---|
| **Session 1 — Foundation & Services** | Stages 0, 1, 2, 3 | Providers confirmed, `uv` project initialized, config/logging/models ready, RAG & weather services unit-tested |
| **Session 2 — Tools, Agent & CLI** | Stages 4, 5, 6 | Thin tool layer wrapped, LangGraph orchestrator working dynamically across all 6 workflows, CLI runnable, sample traces captured |
| **Session 3 — Live Verification & Submission** | Stages 7, 8 | Live routing + integration tests passing, `README.md` complete with diagram & scalability notes, pre-submission check green |

### 1.4 Core Engineering Rules Applied Throughout
- **Moderate, assessment-proportional design:** No web UI, no FastAPI server, no extra vector DB beyond ChromaDB, no multi-agent graphs, no caching layer.
- **Strict layer separation:** `agent/` (orchestration & prompts) → `tools/` (thin wrappers & schemas) → `services/` (pure RAG & weather logic) → `config.py`, `models.py`, `logging_utils.py`.
- **No keyword routing for tool selection:** All routing decisions come from the LangGraph chat model via tool names, descriptions, argument schemas, and concise system instructions.
- **No secrets in repo/logs/traces:** Load credentials from environment variables (with optional gitignored `.env` and tracked `.env.example`).
- **Dataset untouched & gitignored:** Never modify files in `tripmate-destination-data/` or force-add them to Git.

---

## 2. Proposed Architecture and Module Responsibilities

### 2.1 High-Level Runtime Architecture

```mermaid
flowchart LR
    U["User / CLI (cli.py)"] -->|"query: str"| O["LangGraph Orchestrator (agent/orchestrator.py)"]
    O -->|"Validate input"| V{"Valid?"}
    V -- No --> ERR["validation_error + trace + log"]
    V -- Yes --> G["StateGraph: agent node"]
    G -->|"System prompt + messages + tool schemas"| LLM["Configured Chat LLM (TBD)"]
    LLM -->|"tool_calls OR final answer"| C{"Has tool_calls?"}
    C -- No --> FIN["Extract answer + status + trace"]
    C -- Yes --> TN["Safe Tool Execution Node"]
    TN --> T1["search_destination_guide(query)"]
    TN --> T2["get_weather_forecast(city, date_or_month)"]
    T1 --> RAG["RAGService (services/rag_service.py)"]
    RAG --> EMB["Provider Embedding API (TBD) + ChromaDB Vector Store"]
    DP["tripmate-destination-data/*.txt (gitignored)"] -->|"Startup ingest (20 chunks)"| RAG
    T2 --> WS["WeatherService (services/weather_service.py)"]
    WS --> TBL["4-City × 12-Month Mock Table"]
    TN -->|"ToolMessage results / structured errors"| G
    O -->|"JSON events (redacted)"| LOG["Structured Logger (logging_utils.py)"]
    FIN --> OUT["AgentResponse (answer, tools_called, trace, status)"]
    ERR --> OUT
    OUT --> U
```

### 2.2 Target Repository Layout

```text
tripmate/
├── .env.example                    # Safe env template (no real keys)
├── .gitignore                      # Existing ignores + .env, .venv/, caches, logs/
├── pyproject.toml                  # uv metadata, dependencies, pytest config, console script
├── uv.lock                         # Generated by `uv sync`
├── README.md                       # Final deliverables docs, diagram, schemas, traces, scalability
├── SPEC.md                         # Single source of truth specification (unchanged)
├── IMPLEMENTATION_PLAN.md          # This plan document
├── src/
│   └── tripmate/
│       ├── __init__.py
│       ├── config.py               # Env-var Settings dataclass + validation
│       ├── logging_utils.py        # Structured JSON logger + secret redaction filter
│       ├── models.py               # DestinationChunk, WeatherResult, TraceStep, AgentResponse
│       ├── services/
│       │   ├── __init__.py
│       │   ├── rag_service.py      # Guide loader, section chunker, embedding client protocol, ChromaDB vector store
│       │   └── weather_service.py  # Normalization + deterministic 4×12 mock seasonal lookup
│       ├── tools/
│       │   ├── __init__.py
│       │   ├── schemas.py          # Canonical tool descriptions, Pydantic arg schemas, schema export helper
│       │   └── definitions.py      # Thin tool factories wrapping services with validation, errors, logging
│       ├── agent/
│       │   ├── __init__.py
│       │   ├── prompts.py          # Concise system prompt (role, scope, 4 cities, grounding, clarification)
│       │   └── orchestrator.py     # LangGraph StateGraph, bounded loop, trace builder, `run(query)` API
│       └── cli.py                  # Minimal CLI (`--query`, `--verbose`, interactive single-turn loop)
├── tests/
│   ├── conftest.py                 # Shared fixtures, fake embedder for unit tests, `live` marker gate
│   ├── test_config_and_logging.py  # Unit tests for settings, redaction, JSON log schema
│   ├── test_rag_tool.py            # Unit tests for ingestion, chunking, ChromaDB indexing/querying, empty/missing/error handling
│   ├── test_weather_tool.py        # Unit tests for 4×12 schema, normalization, invalid inputs, failure path
│   ├── test_tool_wrappers.py       # Unit tests for thin tool contracts & logging
│   ├── test_tool_selection.py      # Live LLM routing matrix (single, multi, OOS, ambiguous, empty)
│   └── test_integration.py         # Live end-to-end multi-tool packing flow + live RAG retrieval checks
└── examples/
    └── sample_traces.md            # Captured secret-free JSON/text traces (RAG, weather, multi-tool, OOS, error)
```

> **Note on `examples/sample_traces.md`:** `SPEC.md` Section 5.2 marks `examples/` as optional, while Section 1.5 (#6) requires example trace logs as a deliverable. Creating a small `examples/sample_traces.md` (and summarizing 3–4 traces in `README.md`) satisfies both cleanly without clutter.

### 2.3 Module Responsibility Matrix

| Module | Owns | Explicitly Must NOT Do |
|---|---|---|
| `config.py` | Load/validate env vars into immutable `Settings` dataclass; expose safe defaults; fail fast on missing provider/model/key when constructing live clients. | Hardcode credentials; import LLM SDKs at module import time. |
| `logging_utils.py` | Emit single-line structured JSON log records matching `SPEC.md` §6.4 (`timestamp`, `level`, `run_id`, `event`, `tool_name`, `arguments`, `status`, `duration_ms`, `detail`); redact sensitive keys/values (`*_API_KEY`, `api_key`, `token`, `authorization`, `secret`). | Log raw `os.environ`, API keys, or auth headers. |
| `models.py` | Lightweight typed dataclasses (`DestinationChunk`, `TraceStep`, `AgentResponse`) and `TypedDict` / dict schema helpers for weather outputs. | Perform file I/O, network calls, or orchestration. |
| `services/rag_service.py` | Discover `.txt` guides in `TRIPMATE_DATA_DIR` (skipping `README.txt`); parse title, disclaimer, and 5 uppercase sections into 20 `DestinationChunk`s; separate disclaimer from embedded text; call an injectable embedding function (`embed_texts`, `embed_query`); store and query vectors in a ChromaDB collection (cosine space); apply relevance threshold; return top-`k` attributed strings. | Know about LangGraph, prompts, or weather. |
| `services/weather_service.py` | Hold deterministic 4-city × 12-month seasonal lookup table; normalize `city` (case-insensitive, strip country suffix like `", Japan"`) and `date_or_month` (full month, abbrev, month number, ISO date, `"Month DD"`); validate lookup integrity; return consistent `status="ok"` or `status="error"` dict. | Call external APIs or invent weather data for unsupported cities/bad periods. |
| `tools/schemas.py` | Single source of truth for tool names, LLM-facing descriptions, and Pydantic input argument schemas (`SearchDestinationGuideInput`, `GetWeatherForecastInput`); helper to export JSON schemas for `README.md`. | Execute business logic or route queries. |
| `tools/definitions.py` | Factory functions returning LangGraph `@tool`-compatible wrappers matching the exact signatures `search_destination_guide(query: str) -> List[str]` and `get_weather_forecast(city: str, date_or_month: str) -> dict`; validate args, measure `duration_ms`, catch exceptions, emit structured `tool_call`/`tool_result`/`error` logs. | Decide which tool to call or run agent loops. |
| `agent/prompts.py` | Concise `SYSTEM_PROMPT` specifying TripMate's role, the 4 supported cities, strict grounding (`Q-6`), non-authoritative disclaimer (`FR-13`), multi-tool reasoning encouragement for packing advice (`FR-11`), out-of-scope refusal (`FR-12`), and clarification behavior (`E-3`). | Contain regexes, city-to-tool rules, or hardcoded keyword triggers. |
| `agent/orchestrator.py` | Build LangGraph `StateGraph` (`agent` node + safe `tools` execution node + conditional edge); enforce `MAX_TOOL_ITERATIONS` loop guard and `TRIPMATE_TIMEOUT_SECONDS`; pre-validate empty/malformed queries before calling LLM (`E-6`); catch unknown tool names / malformed args (`E-8`) and provider errors (`E-9`); preserve partial results on single-tool failure (`E-4`); assemble ordered `TraceStep` list and `AgentResponse`. | Parse user intent with if/else keyword routing. |
| `cli.py` | Parse `--query`, `--verbose`, `--log-level`; construct settings, services, tools, and orchestrator; run single query or interactive single-turn loop; print answer (and formatted trace when `--verbose` is set). | Contain business, retrieval, or routing logic. |

---

## 3. Stage-Wise Implementation Roadmap

```mermaid
flowchart LR
    S0["Stage 0: Prerequisites & Sign-Off"] --> S1["Stage 1: Scaffold, Config, Models & Logging"]
    S1 --> S2["Stage 2: RAG Ingestion & ChromaDB Retrieval"]
    S1 --> S3["Stage 3: Weather Mock Service"]
    S2 --> S4["Stage 4: Tool Layer & Schemas"]
    S3 --> S4
    S4 --> S5["Stage 5: LangGraph Orchestrator & Prompts"]
    S5 --> S6["Stage 6: CLI & Sample Traces"]
    S5 --> S7["Stage 7: Live Routing & Integration Tests"]
    S6 --> S7
    S7 --> S8["Stage 8: Docs, Pre-Submission & Loom Prep"]
```

| Stage | Name | Primary Outcome | Depends On | Est. Effort |
|---|---|---|---|---|
| **Stage 0** | Prerequisite Resolution & Sign-Off | Unresolved providers, models, keys, env names, and spec clarifications locked | None | 15–20 min |
| **Stage 1** | Project Scaffold, Config, Models & Logging | Runnable `uv` package, updated `.gitignore`, `.env.example`, validated config, redacted JSON logger | Stage 0 | 30–40 min |
| **Stage 2** | Destination Data Ingestion & ChromaDB RAG | 20-chunk parser, disclaimer separation, injectable provider embedding adapter, ChromaDB collection (cosine space) + unit tests | Stage 1 | 45–60 min |
| **Stage 3** | Weather Mock Lookup Service | Deterministic 4×12 seasonal table, city/period normalization, consistent dict schema + unit tests | Stage 1 | 30–40 min |
| **Stage 4** | Tool Layer & LLM-Facing Schemas | Exact required tool signatures wrapped with validation, error handling, structured logging, and canonical schemas | Stages 2, 3 | 30–40 min |
| **Stage 5** | LangGraph Agent Orchestration & Prompts | Dynamic bounded tool-calling graph handling single/multi/OOS/ambiguous/error flows + full trace assembly | Stage 4 | 60–75 min |
| **Stage 6** | CLI Interface & Sample Trace Capture | Minimal usable CLI (`--query`, `--verbose`, interactive) + clean verified trace runs | Stage 5 | 25–35 min |
| **Stage 7** | Live LLM Routing, Embedding & Integration Tests | `pytest -m live` suite passing across routing matrix, live RAG quality, and end-to-end packing flow | Stages 5, 6 | 45–60 min |
| **Stage 8** | Documentation, Pre-Submission Check & Loom Prep | Complete `README.md` with diagram/traces/scalability, clean Git check, Loom 5–8 min outline | Stage 7 | 45–60 min |

---

## 4. Detailed Tasks for Each Stage

### Stage 0 — Prerequisite Resolution & Technical Sign-Off (Pre-Code Gate)

- **Objective & Expected Outcome:** Resolve every TBD prerequisite in `SPEC.md` §10.3 and confirm minor contract ambiguities before installing packages or writing code.
- **Features / Decisions to Confirm:**
  - Chat LLM provider and exact model ID for LangGraph tool calling (e.g., OpenAI, Anthropic, Google Gemini, or Ollama).
  - Embedding provider and exact embedding model ID (+ expected vector dimension and whether it shares an API key with the chat provider).
  - Concrete env-var names for API keys (provider-standard vs. `LLM_API_KEY` / `EMBEDDING_API_KEY`).
  - Confirm minor spec clarifications listed in Section 6.3 of this plan (empty-query return contract inside `search_destination_guide`, unlisted-city handling in RAG, omitting `TRIPMATE_WEATHER_MODE`, `python-dotenv` inclusion, status classification strategy for `out_of_scope` / `clarification`).
  - Confirm how the reviewer will receive `tripmate-destination-data/` outside Git (since `Q-4` keeps it gitignored).
- **Files to Create / Modify:** None (decision gate only).
- **Dependencies & Configuration:** Valid local access to `tripmate-destination-data/` (verified: 4 city `.txt` files + `README.txt` present locally) and API credentials for chosen provider(s).
- **Execution Tasks:**
  1. Choose chat LLM provider + exact model ID (must support reliable tool/function calling).
  2. Choose embedding provider + exact model ID (verify API access, cost, and rate limits).
  3. Select corresponding LangGraph provider package(s) (see Section 6.1).
  4. Verify local `tripmate-destination-data/` integrity and document the intended reviewer delivery path.
  5. Confirm the minor contract decisions highlighted in Section 6.3.
- **Testing & Validation Approach:** Checklist review + manual confirmation by user (optionally verify credentials are exported in local shell without printing key values).
- **Completion Criteria:** All items in `SPEC.md` §10.3 items 1–6 have explicit written answers; no unresolved provider/model choice remains.
- **Depends On:** None.

---

### Stage 1 — Project Scaffold, Configuration, Models & Structured Logging

- **Objective & Expected Outcome:** Establish the clean `uv` + `src/tripmate/` package skeleton, safe repository ignores, typed data models, env-driven settings, and redacted structured JSON logging.
- **Features & Functionality:**
  - `uv`-managed `pyproject.toml` with `src/` layout, Python `>=3.10`, `tripmate` CLI script entry point, and `pytest` config (`markers = ["live: ..."]`).
  - Updated `.gitignore` covering `.env`, `.venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.ruff_cache/` (if used), `logs/`, and any generated index artifacts (preserving all 4 existing ignore entries).
  - `.env.example` with placeholders only (zero real keys).
  - `Settings` dataclass loading all env vars from `SPEC.md` §5.4 with validation of numeric bounds (`top_k >= 1`, `0.0 <= min_score <= 1.0`, `max_tool_iterations >= 1`, `timeout_seconds > 0`).
  - Lightweight models: `DestinationChunk`, `WeatherSuccess`/`WeatherError` dict helpers (or `TypedDict`), `TraceStep`, `AgentResponse`.
  - Structured JSON logger writing one JSON object per event to stderr/configured stream with `run_id` correlation and secret redaction (masks matching key names and raw configured API key substrings).
- **Files to Create / Modify:**
  - Create: `pyproject.toml`, `.env.example`, `src/tripmate/__init__.py`, `src/tripmate/config.py`, `src/tripmate/models.py`, `src/tripmate/logging_utils.py`, `tests/conftest.py`, `tests/test_config_and_logging.py`.
  - Modify: `.gitignore` (append standard Python/env/log ignores without removing existing lines).
  - Generated: `uv.lock` (via `uv sync`).
- **Dependencies & Configuration:**
  - Runtime: `langgraph`, `langchain-core`, selected provider adapter package(s) from Stage 0, `pydantic` (included with LangGraph/LangChain), and optionally `python-dotenv` (to load local `.env` cleanly).
  - Dev: `pytest`.
  - Env vars: all variables finalized in Stage 0 (matching `SPEC.md` §5.4, omitting `TRIPMATE_WEATHER_MODE` since mock-only is confirmed).
- **Execution Tasks:**
  1. Update `.gitignore` with Python/venv/env/cache/log entries.
  2. Write `pyproject.toml` with package metadata, `requires-python = ">=3.10"`, runtime/dev deps, `[project.scripts]`, and `pytest` markers.
  3. Run `uv sync` to create `.venv` and `uv.lock`.
  4. Write `.env.example` documenting every variable with safe placeholders and comments.
  5. Implement `models.py` (strictly typed, no I/O).
  6. Implement `config.py` (`load_settings()` + `validate_live_credentials()` helper so pure unit tests don't fail when API keys are absent).
  7. Implement `logging_utils.py` (`JsonFormatter` / `log_event()` + redaction helper matching `SPEC.md` §6.4).
  8. Add `tests/conftest.py` (register shared fixtures; enforce clean credential gate for `@pytest.mark.live`).
  9. Add `tests/test_config_and_logging.py` testing defaults, overrides, invalid bounds, missing-key validation, JSON schema validity, and secret redaction.
- **Testing & Validation Approach:** Run `uv run pytest tests/test_config_and_logging.py` (no network/API key needed).
- **Completion Criteria:**
  - `uv sync` succeeds cleanly on Python 3.13.
  - `git status` confirms `.env`, `.venv/`, `tripmate-destination-data/`, and caches are ignored.
  - Unit tests pass verifying valid JSON event output and zero secret leakage (including when a fake API key string appears in an error detail).
- **Depends On:** Stage 0.

---

### Stage 2 — Destination Data Ingestion, Embeddings & ChromaDB Retrieval

- **Objective & Expected Outcome:** Implement `RAGService` to parse the 4 city guides into 20 clean, self-contained, disclaimer-separated chunks, embed them via the selected provider (or an injected callable for unit tests), store vectors in ChromaDB (cosine space), and retrieve ranked attributed passages.
- **Features & Functionality:**
  - Directory validation: raise explicit `FileNotFoundError` / `ValueError` if `TRIPMATE_DATA_DIR` is missing or has zero valid city guides (`E-7`).
  - Explicit exclusion of `README.txt` (process only city guide `.txt` files matching the guide header format).
  - Exact section parser for the observed 18-line structure:
    - Title line `DESTINATION GUIDE: <CITY>, <COUNTRY>` → `city`, `country`.
    - Repeated `Note: ...` disclaimer paragraph → stored once in `chunk.disclaimer` metadata, **stripped from embedded text**.
    - 5 uppercase section headers (`VISA & ENTRY`, `BEST TIME TO VISIT`, `LOCAL CUSTOMS`, `PACKING TIPS`, `SAFETY & HEALTH`) → 1 `DestinationChunk` per section (total: **20 chunks**).
  - Self-contained embedding text and formatted output string:
    ```text
    [City: Tokyo, Japan | Section: LOCAL CUSTOMS]
    Bowing is a common greeting. ...
    ```
    Embedding text includes `City`, `Country`, `Section`, and section body so semantic retrieval captures both city and topic cleanly.
  - Injectable `Embedder` protocol (`embed_documents(texts: list[str]) -> list[list[float]]`, `embed_query(text: str) -> list[float]`) + concrete provider adapter built from Stage 0's selected embedding model (with configured timeout and explicit error wrapping for auth/rate-limit/timeout).
  - **One-time startup embedding build:** Generate the 20 document embeddings once when `RAGService.build_index()` runs (not on every query), and upsert them into a ChromaDB collection configured with cosine space (`{"hnsw:space": "cosine"}`).
  - Convert ChromaDB cosine distances to similarity scores (`1.0 - distance`) before applying `min_score`.
  - Query validation & retrieval guardrails:
    - Blank/whitespace-only query raises `ValueError` (handled by tool wrapper in Stage 4).
    - Filter results by `min_score` (`TRIPMATE_RAG_MIN_SCORE`), sort descending, return up to `top_k` (`TRIPMATE_RAG_TOP_K`).
    - **Unlisted-city safeguard (see Section 7 Risk R-1):** Explicitly address the fact that dense similarity on `"Cairo visa rules"` can still score high against `"Tokyo visa rules"`! Either detect an explicit unsupported city mention or calibrate retrieval carefully during Stage 7 live tests (documenting any lightweight data-layer city check clearly as retrieval hygiene, *not* agent keyword routing).
- **Files to Create / Modify:**
  - Create: `src/tripmate/services/__init__.py`, `src/tripmate/services/rag_service.py`, `tests/test_rag_tool.py`.
  - Modify: `tests/conftest.py` (add deterministic fake embedder fixture using fixed token/bag-of-words vectors for offline unit tests).
- **Dependencies & Configuration:**
  - `chromadb` and Stage 0 embedding provider SDK (same adapter or lightweight dependency).
  - Env vars: `TRIPMATE_DATA_DIR`, `TRIPMATE_RAG_TOP_K`, `TRIPMATE_RAG_MIN_SCORE`, `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, embedding API key, `TRIPMATE_TIMEOUT_SECONDS`.
- **Execution Tasks:**
  1. Implement `parse_destination_file(path: Path) -> list[DestinationChunk]` (title, disclaimer separation, 5 sections, `chunk_id` format `<city_slug>::<section_slug>`).
  2. Implement `load_destination_chunks(data_dir: Path) -> list[DestinationChunk]` (exclude `README.txt`, validate directory & non-empty result).
  3. Set up the ChromaDB client/collection helper (`hnsw:space: cosine`, idempotent upsert, injectable ephemeral/temp client for unit tests) and distance-to-similarity conversion.
  4. Define `Embedder` protocol and concrete provider-backed embedding adapter factory (`build_embedder(settings)`).
  5. Implement `RAGService` (`build_index()`, `search(query: str) -> list[str]`, lazy or eager index build option, formatted attributed output, empty/threshold/unlisted-city handling).
  6. Write `tests/test_rag_tool.py` covering:
     - Loads all 4 cities (`bangkok`, `barcelona`, `reykjavik`, `tokyo`) and skips `README.txt`.
     - Exact count = 20 chunks; every chunk contains expected `city`, `country`, `section`, `chunk_id`, and non-empty `disclaimer`.
     - Disclaimer text is **not** embedded in chunk body.
     - Attributed output format `[City: ... | Section: ...]` preserved.
     - ChromaDB collection indexing, idempotent upsert, and cosine distance-to-similarity threshold behavior (using an ephemeral/temp ChromaDB client).
     - All 5 sections retrievable for intended city (using deterministic fake embedder).
     - Below-threshold query returns `[]`.
     - Unlisted city query (e.g., `"Cairo visa rules"`, `"Sydney packing"`) does not return unrelated city text as a match.
     - Blank/whitespace query raises `ValueError`.
     - Missing directory or empty directory raises `FileNotFoundError` / `ValueError`.
- **Testing & Validation Approach:** Run `uv run pytest tests/test_rag_tool.py` (offline deterministic unit tests). Real provider embedding accuracy and `min_score` threshold calibration run in Stage 7 (`pytest -m live`).
- **Completion Criteria:**
  - All unit tests in `tests/test_rag_tool.py` pass.
  - Zero modification to `tripmate-destination-data/`.
  - One-time index build verified (embedder's `embed_documents` called once across multiple queries).
- **Depends On:** Stage 1.

---

### Stage 3 — Weather Mock Lookup Service

- **Objective & Expected Outcome:** Implement deterministic Option B `WeatherService` covering all 4 supported cities × 12 months with strict input normalization and a consistent output/error schema.
- **Features & Functionality:**
  - `WEATHER_DATA`: 4 cities (`Bangkok`, `Barcelona`, `Reykjavik`, `Tokyo`) × 12 months (`January`–`December`), each with realistic typical `conditions: str` and `temp_range_c: [min_c, max_c]` (integers, `min_c <= max_c`, Celsius).
  - Cross-check table consistency with guide `BEST TIME TO VISIT` / `PACKING TIPS` text (e.g., Bangkok rainy season June–Oct with warm monsoon temps, Reykjavik December–Feb cold/snow/wind, Tokyo June–Aug hot/humid, Barcelona July–Aug hot).
  - City normalization: strip whitespace, lowercase lookup, handle country suffixes (`"Tokyo, Japan"`, `"bangkok thailand"`, `"BARCELONA"`) → canonical title-cased city name.
  - Period normalization: accept full month (`"January"`), 3-letter abbreviation (`"jan"`, `"Sept"`), 2-digit/1-digit month number (`"01"`, `"7"`), ISO date (`"2026-07-15"`), and month-day (`"July 15"`, `"15 July"`). Reject unparseable/ambiguous inputs (`""`, `"sometime soon"`, `"Marsday"`, `"2026-13-01"`) with `error_code="INVALID_PERIOD"`.
  - Exact success schema (`SPEC.md` §6.1):
    - `status: "ok"`, `city`, `period`, `conditions`, `temp_range_c`, `source: "mock_seasonal_table"`, `notes: "Typical seasonal average; check live forecasts closer to travel."`
  - Exact error schema (`SPEC.md` §6.1):
    - `status: "error"`, `city`, `period`, `error_code` (`"INVALID_INPUT"`, `"UNSUPPORTED_CITY"`, `"INVALID_PERIOD"`, `"DATA_UNAVAILABLE"`), `message`.
  - Malformed-entry defense: validate `[min_c, max_c]` shape/ordering and presence of `conditions` before returning `status="ok"`; return `DATA_UNAVAILABLE` if an entry is missing/corrupted.
- **Files to Create / Modify:**
  - Create: `src/tripmate/services/weather_service.py`, `tests/test_weather_tool.py`.
- **Dependencies & Configuration:** Stdlib only (`re`, `datetime`, `calendar`). No external API, no new env vars.
- **Execution Tasks:**
  1. Author the 4×12 seasonal lookup table consistent with each city guide's climate notes.
  2. Implement `normalize_city(raw_city: str) -> str | None` and `normalize_period(raw_period: str) -> str | None`.
  3. Implement `WeatherService` (accepting optional injected lookup dict for corruption/failure unit testing) with `get_forecast(city: str, date_or_month: str) -> dict[str, Any]`.
  4. Validate all 48 entries cleanly (can also be verified by a unit test iterating all 4×12 combinations).
  5. Write `tests/test_weather_tool.py` covering:
     - All 48 city×month combinations return `status="ok"`, valid 2-item `temp_range_c` (`min <= max`), `source="mock_seasonal_table"`, non-empty `conditions` and `notes`.
     - City normalization (`"tokyo"`, `"Tokyo, Japan"`, `"  BARCELONA "`).
     - Period normalization (`"January"`, `"jan"`, `"JAN"`, `"07"`, `"2026-07-15"`, `"July 15"`).
     - Unknown city returns `status="error"`, `error_code="UNSUPPORTED_CITY"`, lists supported cities.
     - Empty/missing/unparseable date (`""`, `"   "`, `"Marsday"`, `"sometime soon"`, `"2026-13-40"`) returns `INVALID_INPUT` / `INVALID_PERIOD`.
     - Injected missing/corrupted table entry returns `DATA_UNAVAILABLE` without crashing.
- **Testing & Validation Approach:** Run `uv run pytest tests/test_weather_tool.py`.
- **Completion Criteria:** All unit tests in `tests/test_weather_tool.py` pass; zero hardcoded external calls; schema matches `SPEC.md` §6.1 verbatim.
- **Depends On:** Stage 1.

---

### Stage 4 — Tool Layer & LLM-Facing Schemas

- **Objective & Expected Outcome:** Wrap `RAGService` and `WeatherService` into thin, typed, validated, logged LangGraph-compatible tools with the exact required signatures and clear LLM descriptions.
- **Features & Functionality:**
  - Single source of truth in `tools/schemas.py`:
    - `SearchDestinationGuideInput(BaseModel)` (`query: str`)
    - `GetWeatherForecastInput(BaseModel)` (`city: str`, `date_or_month: str`)
    - Crisp LLM-facing tool descriptions specifying:
      - `search_destination_guide`: covers Bangkok, Barcelona, Reykjavik, Tokyo; 5 topics (visa & entry, best time to visit, local customs, packing tips, safety & health); non-authoritative reference excerpts; do not use for weather forecasts.
      - `get_weather_forecast`: supported input formats (`city`, `date_or_month`); returns seasonal average dict (`conditions`, `temp_range_c`, `source`, `notes`); use for weather/climate/temperature and combine with `search_destination_guide` for packing advice.
    - `export_tool_schemas() -> list[dict]` helper so `README.md` docs always match actual schemas passed to the LLM.
  - Thin factories in `tools/definitions.py`:
    - `build_tools(rag_service, weather_service, logger) -> tuple[list[BaseTool], dict[str, Callable]]` (returning LangChain/LangGraph tools bound to exact functions).
    - Exact underlying signatures preserved:
      - `search_destination_guide(query: str) -> List[str]`
      - `get_weather_forecast(city: str, date_or_month: str) -> dict`
    - Validation + exception wrapping inside wrappers:
      - Catch `ValueError`, provider errors, timeouts, and unexpected exceptions — log `event="error"` with `run_id`, tool name, redacted args, and `duration_ms`; never crash the process.
      - Log `event="tool_call"` before execution and `event="tool_result"` after execution (with `duration_ms`, `status`, and compact result summary).
- **Files to Create / Modify:**
  - Create: `src/tripmate/tools/__init__.py`, `src/tripmate/tools/schemas.py`, `src/tripmate/tools/definitions.py`, `tests/test_tool_wrappers.py`.
- **Dependencies & Configuration:** `langchain-core` (`@tool` / `StructuredTool`), `pydantic`. (Both pulled in by LangGraph ecosystem.)
- **Execution Tasks:**
  1. Define Pydantic input schemas, tool description constants, and `export_tool_schemas()` in `tools/schemas.py`.
  2. Implement tool factory functions in `tools/definitions.py` preserving exact signatures and returning structured log events on call, result, and error.
  3. Wire `run_id` context propagation (e.g., `contextvars.ContextVar` or lightweight holder) so tool log lines share the same `run_id` as the orchestrator run.
  4. Write `tests/test_tool_wrappers.py` verifying exact signatures, schema JSON export, valid invocation, empty/malformed args, simulated service exceptions (no crash, structured error logged), and `run_id` presence in logs.
- **Testing & Validation Approach:** Run `uv run pytest tests/test_tool_wrappers.py`.
- **Completion Criteria:**
  - Exact tool signatures verified (`search_destination_guide(query: str) -> List[str]`, `get_weather_forecast(city: str, date_or_month: str) -> dict`).
  - Both tools emit valid redacted JSON log lines (`tool_call`, `tool_result`, `error`).
  - Simulated exceptions degrade cleanly without leaking raw stack dumps or secrets to tool callers.
- **Depends On:** Stages 2, 3.

---

### Stage 5 — LangGraph Agent Orchestration & Prompts

- **Objective & Expected Outcome:** Build the dynamic, bounded LangGraph single-agent orchestrator that handles single-tool, multi-tool, no-tool/out-of-scope, ambiguous, invalid-input, and error/partial-failure flows and returns a complete `AgentResponse` with structured reasoning trace.
- **Features & Functionality:**
  - `agent/prompts.py`:
    - Concise `SYSTEM_PROMPT` covering: role, the 4 supported cities, strict grounding rule (`Q-6` — never answer unsupported destinations/facts from memory), non-authoritative disclaimer reminder for visa/entry & safety topics (`FR-13`), guidance to combine destination guide + weather for packing questions (`FR-11`), out-of-scope refusal (`FR-12`), asking a concise clarifying question when city or period is missing (`E-3`), transparent handling of tool failures/partial results (`E-4`), and labelling weather as typical seasonal estimates (`Q-3`).
    - Zero hardcoded keyword routing rules.
  - `agent/orchestrator.py`:
    - LangGraph `StateGraph` with explicit state (`messages`, `iterations`, `trace_steps`, `tools_called`):
      - `agent` node: invokes `chat_model.bind_tools(tools)` with `[SystemMessage, *messages]`; records `decision` `TraceStep` (listing selected tool names & args, or no-tool decision rationale derived from `AIMessage.content` without fabricating hidden reasoning); increments iteration count.
      - Conditional router: if `tool_calls` present AND `iterations <= max_tool_iterations` → `tools` node; if `iterations > max_tool_iterations` → `limit_fallback` node (`E-9`); else → `END`.
      - Custom safe `tools` node (instead of opaque default `ToolNode` alone, or wrapping tool execution directly): validates tool name exists (`E-8`), catches malformed args (`E-8`) and runtime exceptions (`E-4`), preserves outputs from sibling successful tools in the same turn, appends `ToolMessage` with result or structured error payload, records `tool_call`/`tool_result`/`error` `TraceStep`s with `duration_ms`.
    - Pre-graph input validation (`E-6`): reject `None`, non-`str`, empty/whitespace, or control-char-only strings *before* calling the LLM → `AgentResponse(status="validation_error", tools_called=[], ...)`.
    - LangGraph `recursion_limit` configured explicitly (`2 * max_tool_iterations + 2`) as defense-in-depth alongside our state iteration counter.
    - Explicit provider error handling (`E-9`): catch auth errors, rate limits, timeouts, and network errors around LLM invocation; log `event="error"` and return `AgentResponse(status="error", ...)` with an honest, safe user-facing message.
    - Honest `status` classification: `"ok"`, `"validation_error"`, `"error"`, `"clarification"`, `"out_of_scope"` (keep logic simple and transparent — e.g., lightweight optional structured tag or concise response metadata contract documented clearly in Stage 0 rather than brittle keyword hacks!).
    - Reusable Python entry point: `TripMateOrchestrator.run(query: str) -> AgentResponse`.
    - Provider factory `build_chat_model(settings)` supporting the Stage 0 selected provider with `TRIPMATE_TIMEOUT_SECONDS`.
- **Files to Create / Modify:**
  - Create: `src/tripmate/agent/__init__.py`, `src/tripmate/agent/prompts.py`, `src/tripmate/agent/orchestrator.py`.
- **Dependencies & Configuration:** `langgraph`, `langchain-core`, Stage 0 chat model package. Env vars: `LLM_PROVIDER`, `LLM_MODEL`, LLM API key, `TRIPMATE_MAX_TOOL_ITERATIONS`, `TRIPMATE_TIMEOUT_SECONDS`.
- **Execution Tasks:**
  1. Write `SYSTEM_PROMPT` in `agent/prompts.py`.
  2. Implement `build_chat_model(settings)` with timeout and explicit missing-credential error.
  3. Define `AgentState` (`TypedDict` with `Annotated[list[BaseMessage], add_messages]`).
  4. Implement graph nodes (`call_model`, `execute_tools`, `handle_loop_limit`) and conditional routing edge.
  5. Implement `TripMateOrchestrator.run(query: str) -> AgentResponse` with `run_id`, input validation (`E-6`), exception wrapping (`E-9`), `TraceStep` assembly, `tools_called` extraction, and final `agent_decision` / `final_response` log events.
  6. Perform quick manual smoke check against the live LLM for 4 scenarios (RAG-only, weather-only, multi-tool packing, out-of-scope) and inspect emitted traces using `.gemini/skills/agent-trace-verification/SKILL.md`.
- **Testing & Validation Approach:**
  - Live smoke run inspecting `AgentResponse.tools_called`, `AgentResponse.trace`, `AgentResponse.status`, and JSON log output across the 4 smoke queries.
  - Full automated live routing + integration tests are implemented in Stage 7 (per `Q-7`: live LLM tests only for agent behavior).
- **Completion Criteria:**
  - Single-tool RAG, single-tool weather, multi-tool packing, and out-of-scope queries all execute through LangGraph dynamically with visible, grounded traces.
  - Loop guard, unknown-tool catch, empty input rejection, and provider error paths are implemented cleanly without crashing.
  - No keyword routing anywhere in `agent/`.
- **Depends On:** Stage 4.

---

### Stage 6 — CLI Interface & Sample Trace Capture

- **Objective & Expected Outcome:** Provide a minimal, clean CLI runner for demos, Loom recording, and trace capture, and save 4–5 clean, verified example traces covering single-tool, multi-tool, out-of-scope, ambiguous, and error flows.
- **Features & Functionality:**
  - `cli.py` supporting:
    - Single-query mode: `uv run tripmate --query "What should I pack for Bangkok in July?"` (also `uv run python -m tripmate.cli ...`).
    - `--verbose` flag: prints the human-readable ordered reasoning trace (step, event type, tool, args, result summary, rationale, duration) alongside the final answer.
    - `--log-level` override (optional; defaults to `TRIPMATE_LOG_LEVEL`).
    - Interactive single-turn loop when `--query` is omitted (`quit`/`exit` to stop; each query is independent per `SPEC.md` §10.1 #5).
  - Clean startup error message if API keys or `TRIPMATE_DATA_DIR` are missing (no raw traceback spam for expected configuration errors).
  - Capture 4–5 real, verified, secret-free trace examples into `examples/sample_traces.md`:
    1. Single-tool RAG (e.g., Tokyo local customs or Barcelona visa).
    2. Single-tool Weather (e.g., Reykjavik in January).
    3. Multi-tool Packing (e.g., Bangkok in July or Reykjavik in December).
    4. Out-of-scope (e.g., booking a flight to Tokyo).
    5. Edge/Error case (e.g., ambiguous `"What should I pack?"` or unsupported `"Cairo visa rules"`).
- **Files to Create / Modify:**
  - Create: `src/tripmate/cli.py`, `examples/sample_traces.md`.
- **Dependencies & Configuration:** Stdlib `argparse`. Uses runtime env configuration from Stage 1.
- **Execution Tasks:**
  1. Implement `parse_args()`, `format_trace(response)`, and `main()` in `cli.py`.
  2. Wire graceful startup checks for missing credentials / missing data directory (`E-7`).
  3. Run the CLI against all 5 representative scenarios with `--verbose`.
  4. Verify each output against `.gemini/skills/agent-trace-verification/SKILL.md` (`scenario → tools called → trace present → grounded → gaps`).
  5. Record clean, secret-free traces in `examples/sample_traces.md`.
- **Testing & Validation Approach:** Manual CLI runs in both `--query` (with and without `--verbose`) and interactive modes; grep `examples/sample_traces.md` to confirm zero secrets/keys.
- **Completion Criteria:**
  - `uv run tripmate --query "..." --verbose` works end-to-end cleanly.
  - Missing key / missing data dir produce actionable error messages.
  - `examples/sample_traces.md` contains verified, secret-free traces covering required categories.
- **Depends On:** Stage 5.

---

### Stage 7 — Live LLM Routing, Embedding Retrieval & Integration Test Suite

- **Objective & Expected Outcome:** Implement and run the full live verification suite (`tests/test_tool_selection.py` and `tests/test_integration.py`) covering the query routing matrix, real embedding retrieval accuracy, unlisted-city rejection, end-to-end multi-tool flow, and log hygiene.
- **Features & Functionality:**
  - `@pytest.mark.live` gate in `tests/conftest.py`: fails with a clear, actionable configuration error message when live tests are explicitly invoked without required API credentials (`SPEC.md` §10.3 #4).
  - **`tests/test_tool_selection.py` (Tier 2 — Live LLM Only per `Q-7`):**
    - Single-tool RAG: Tokyo local customs (`["search_destination_guide"]`).
    - Single-tool RAG: Barcelona visa (`["search_destination_guide"]`, asserts non-authoritative qualifier concept).
    - Single-tool Weather: Reykjavik in January (`["get_weather_forecast"]`).
    - Multi-tool Packing: Bangkok in July (`set(tools_called) == {"search_destination_guide", "get_weather_forecast"}`).
    - Out-of-scope: `"Can you book my flight to Tokyo?"` (`tools_called == []`, clear refusal / `out_of_scope`).
    - Ambiguous: `"What should I pack?"` (`tools_called == []`, asks clarifying question / `clarification`).
    - Empty/whitespace input: `"   "` (`tools_called == []`, `status == "validation_error"` — fast, no LLM call).
    - Unsupported destination: `"What are the visa rules for Cairo?"` (asserts honest limitation, mentions supported cities, no fabricated Cairo visa info).
  - **`tests/test_integration.py` (Tier 3 — Live End-to-End & Live Embeddings per `Q-7`):**
    - Live RAG retrieval calibration across all 4 cities × representative queries for all 5 sections (`visa`, `best time`, `customs`, `packing`, `safety`), plus unlisted cities (`"Cairo visa rules"`, `"Sydney packing"`). Use findings to finalize `TRIPMATE_RAG_MIN_SCORE` default if needed.
    - Full end-to-end multi-tool packing test (e.g., `"I'm visiting Reykjavik in December—what should I pack?"`):
      - Asserts both tools called with sensible arguments (`Reykjavik`, `December`, packing query).
      - Asserts final answer references both destination guide advice (e.g., waterproof/windproof layers, warm gear, sturdy footwear) and weather output (cold/snow/temp range in °C).
      - Asserts `trace` contains `decision`, `tool_call`, `tool_result`, and `final_response` steps.
      - Asserts captured structured logs parse as valid JSON and contain **zero** configured secret/API key values.
    - Multi-tool partial failure test (`E-4`): inject a failing weather service into a live orchestrator run for a packing query → asserts run does not crash, RAG guidance is still surfaced, weather failure is stated honestly, and `event="error"` is logged.
  - Use resilient semantic/structural assertions (not brittle exact-sentence matches) to account for LLM nondeterminism.
- **Files to Create / Modify:**
  - Create: `tests/test_tool_selection.py`, `tests/test_integration.py`.
  - Modify (only if threshold calibration requires): `.env.example`, `src/tripmate/config.py` (default `TRIPMATE_RAG_MIN_SCORE`).
- **Dependencies & Configuration:** Valid live API credentials for chat LLM and embedding provider, plus local `tripmate-destination-data/`.
- **Execution Tasks:**
  1. Write `tests/test_tool_selection.py` with `@pytest.mark.live` (except empty-input test which needs no LLM).
  2. Write `tests/test_integration.py` covering live RAG retrieval, full multi-tool packing flow, log secret hygiene, and partial-failure degradation.
  3. Run offline unit suite: `uv run pytest -m "not live"`.
  4. Run live suite: `uv run pytest -m live`.
  5. Record exact commands, pass/fail counts, and any calibrated threshold adjustment.
- **Testing & Validation Approach:** Both `uv run pytest -m "not live"` and `uv run pytest -m live` executed and passing.
- **Completion Criteria:**
  - All Tier 1 unit tests pass offline.
  - All Tier 2 routing tests and Tier 3 integration tests pass against live providers.
  - Zero secrets appear in test logs or captured traces.
  - Live-test cost/nondeterminism note and exact invocation command documented for `README.md`.
- **Depends On:** Stages 5, 6.

---

### Stage 8 — Documentation, Pre-Submission Check & Assessment Prep

- **Objective & Expected Outcome:** Complete all repository deliverables, run `.gemini/workflows/pre-submission-check.md`, confirm clean Git hygiene, and prepare the mandatory 5–8 minute Loom walkthrough outline.
- **Features & Deliverables:**
  - Complete `README.md` containing:
    1. Project overview, supported destinations, non-authoritative disclaimer.
    2. Setup & run instructions (`uv sync`, `.env` configuration, local placement of gitignored `tripmate-destination-data/`, CLI commands, `pytest -m "not live"` and `pytest -m live` commands with cost/nondeterminism note).
    3. Mermaid architecture diagram (Agent/Orchestrator, LangGraph flow, RAG tool + ChromaDB vector store, Weather mock tool, LLM & embedding providers, logger).
    4. Exact LLM tool schemas & descriptions (generated via `export_tool_schemas()`).
    5. 3–4 full example trace runs (RAG-only, Weather-only, Multi-tool packing, Out-of-scope — referencing `examples/sample_traces.md`).
    6. Design decisions & explicit assumptions (`Q-1`–`Q-7`, disclaimer separation, ChromaDB vector store, Option B seasonal estimate labeling, strict grounding).
    7. Known limitations & future improvements.
    8. **Scalability discussion** (all 4 required topics from `SPEC.md` §4.5: 4→hundreds of cities, avoiding redundant tool/LLM calls, reducing LLM API costs, keeping tool-selection latency low).
  - Execute `.gemini/workflows/pre-submission-check.md` end-to-end.
  - Verify `git status` and scan tracked files/diffs for any accidental secrets or gitignored reference data.
  - Provide a concise 5–8 minute Loom recording checklist/outline covering all 6 required sections (`SPEC.md` §1.5 #7).
- **Files to Create / Modify:**
  - Modify: `README.md`.
- **Dependencies & Configuration:** None beyond finished codebase and verified outputs from Stages 6–7.
- **Execution Tasks:**
  1. Export exact tool JSON schemas using `tools.schemas.export_tool_schemas()` and embed in `README.md`.
  2. Write `README.md` covering all 8 items above, linking `examples/sample_traces.md`.
  3. Run secret/hygiene checks (`git status`, `git diff`, inspect `.gitignore`, ensure `tripmate-destination-data/` and `.env` are untracked).
  4. Walk through every item in `.gemini/workflows/pre-submission-check.md` and Section 8 of this plan.
  5. Prepare the 5–8 minute Loom outline (user records video).
- **Testing & Validation Approach:** Re-verify documented CLI/test commands match actual behavior; confirm Mermaid diagram syntax renders cleanly; verify all checklist items.
- **Completion Criteria:**
  - `README.md` satisfies all required assessment sections.
  - Pre-submission checklist passes with zero secrets/artifacts tracked.
  - Final handoff reminds user to record the mandatory 5–8 minute Loom video and arrange reviewer access to `tripmate-destination-data/`.
- **Depends On:** Stage 7.

---

## 5. Testing and Verification Strategy

### 5.1 Test Tiers (Aligned to `SPEC.md` §8.1 & Confirmed `Q-7`)

| Tier | Files | LLM / API Needed? | Marker | Purpose |
|---|---|---|---|---|
| **Tier 1 — Unit (Deterministic)** | `test_config_and_logging.py`, `test_rag_tool.py`, `test_weather_tool.py`, `test_tool_wrappers.py`, empty-input check | **No** (fake embedder injected for RAG unit tests) | default (`not live`) | Fast, reproducible checks for config, redaction, parsing (20 chunks, no `README.txt`, disclaimer separated), ChromaDB indexing/querying, weather 4×12 schema & normalization, tool wrappers, error paths |
| **Tier 2 — Tool Selection** | `test_tool_selection.py` | **Yes (Live LLM + Embeddings)** | `@pytest.mark.live` | Validates dynamic LangGraph routing across single-tool RAG, single-tool weather, multi-tool packing, out-of-scope, ambiguous, and unsupported city queries |
| **Tier 3 — Integration & Calibration** | `test_integration.py` | **Yes (Live LLM + Embeddings)** | `@pytest.mark.live` | End-to-end multi-tool packing query, live 4-city/5-section embedding retrieval & unlisted-city rejection, partial-failure degradation (`E-4`), trace completeness, and JSON log secret hygiene |

### 5.2 Standard Verification Commands (Once Implemented)
- Offline unit tests: `uv run pytest -m "not live"`
- Live routing, RAG calibration & integration tests: `uv run pytest -m live`
- Single CLI run (verbose trace): `uv run tripmate --query "What should I pack for Bangkok in July?" --verbose`
- Interactive CLI: `uv run tripmate`

### 5.3 Trace Verification Protocol
Following `.gemini/skills/agent-trace-verification/SKILL.md`, every verified scenario will record:
```text
scenario → tools called → trace present (yes/no) → response grounded (yes/no) → gaps/failures
```
Key checks:
- Inspect actual `AgentResponse.trace` and JSON logs, not only prose output.
- Confirm every factual claim in the final response traces back to a tool output (strict grounding `Q-6`).
- Confirm non-authoritative qualifier appears for visa/entry & safety topics (`FR-13`) and seasonal-average qualifier appears for weather (`Q-3`).
- Confirm zero secrets/API keys appear anywhere in stdout, logs, or saved trace files.

---

## 6. Dependencies and Prerequisites

### 6.1 Planned Python Dependencies (`pyproject.toml`)
| Package | Type | Justification |
|---|---|---|
| `langgraph` | Runtime | Confirmed agent framework (`Q-1`) for single-agent `StateGraph` orchestration |
| `langchain-core` | Runtime | Base messages, `@tool` / `StructuredTool`, and provider-neutral abstractions used by LangGraph |
| **1 chat + embedding adapter package** *(e.g. `langchain-openai`, `langchain-anthropic` + embedding adapter, or `langchain-google-genai`)* | Runtime | **TBD in Stage 0** — required to connect LangGraph and `RAGService` to the chosen provider(s) |
| `chromadb` | Runtime | Confirmed vector database (`Q-2`) for storing and querying destination embeddings |
| `pydantic` | Runtime | Explicit tool argument schemas (`tools/schemas.py`) and validation (already a transitive LangGraph dep) |
| `python-dotenv` *(optional, recommended)* | Runtime | Clean loading of local gitignored `.env` files (alternative: `uv run --env-file .env`, zero extra dep) |
| `pytest` | Dev | Confirmed test runner (`Q-5`) |

> **Explicitly NOT added (intentionally avoided):** `faiss-cpu`, `qdrant-client`, `scikit-learn`, `fastapi`, `uvicorn`, `streamlit`, `requests`/`httpx` (unless needed by a custom embedding client).

### 6.2 Unresolved Prerequisites (Must Be Completed Before Stage 1 / Stage 5)
1. **Chat LLM provider & exact model ID** (`Q-1` confirmed LangGraph only; model must support reliable tool calling).
2. **Embedding provider & exact model ID** (`Q-2` confirmed provider embeddings + ChromaDB; verify vector dimensions, API access, and cost).
3. **API credentials & environment variable names** (confirm whether chat and embeddings share one key or need separate keys).
4. **External reviewer access to `tripmate-destination-data/`** (`Q-4` keeps it gitignored; decide the approved separate delivery path).
5. **Assessment constraint check** confirming the reviewer accepts a gitignored dataset delivered via a separate channel.

### 6.3 Gaps, Tensions & Minor Conflicts Identified in `SPEC.md`
To keep implementation faithful to `SPEC.md` without silent changes, these items should be confirmed in Stage 0:

| # | Observation in `SPEC.md` | Why It Matters | Proposed Resolution |
|---|---|---|---|
| **G-1** | **Offline unit test policy vs. provider embeddings** (§8.1 Tier 1 "No LLM Required" & `Q-7` vs. `Q-2` provider embeddings) | Pure `test_rag_tool.py` tests cannot call a paid/network embedding API without violating offline unit test determinism. | Inject a deterministic fake `Embedder` in `test_rag_tool.py` for unit tests; test real embedding accuracy under `@pytest.mark.live` in `test_integration.py`. |
| **G-2** | **Unlisted-city rejection via cosine similarity** (`FR-8`, `E-1`) | On a tiny 20-chunk corpus, `"Cairo visa rules"` can score closely to `"Tokyo visa rules"` because `"visa rules"` matches the section topic strongly. | Evaluate live similarity scores in Stage 7; consider a lightweight *retrieval-layer* city-entity safeguard (documented separately from agent routing) so unlisted cities reliably yield `[]` instead of wrong-city chunks. |
| **G-3** | **Minor stale wording on dataset inclusion** (§1.5 #4 says "open decision", while `Q-4` already confirms "keep gitignored"; same in `.gemini/rules/security-and-repo.md` & `pre-submission-check.md`) | Could confuse submission prep. | Treat **`Q-4` (keep gitignored)** as authoritative. Do not modify `.gemini/` files unless requested. |
| **G-4** | **Stale `WEATHER_MODE` / HTTP timeout wording** (§5.3, §5.4, §7 E-4 mention `TRIPMATE_WEATHER_MODE` / weather HTTP timeouts, while `Q-3` locks mock-only Option B) | Minor unused config clutter. | Omit `TRIPMATE_WEATHER_MODE` (or document as mock-only) and test `E-4` via injected failure in `WeatherService` / tool wrapper. |
| **G-5** | **Empty-query return convention for `search_destination_guide`** (§6.1 line 318 leaves `[]` vs. sentinel string slightly open) | Unit tests and LLM feedback need one consistent contract. | `RAGService.search()` raises `ValueError` on blank query; tool wrapper catches it, logs `error`, and returns `["ERROR: Query must not be empty."]`, while zero-match/unlisted city returns `[]`. |
| **G-6** | **`AgentResponse.status` classification** (`out_of_scope` vs. `clarification` vs. `ok`) | No-tool responses need a reliable status without brittle hardcoded keyword parsing. | Keep simple and transparent: either use a tiny structured prompt/suffix marker or inspect explicit no-tool response metadata; confirm preferred lightweight approach in Stage 0 (avoid heavyweight extra LLM classification call). |
| **G-7** | **`TraceStep.rationale` when LLM emits no text alongside `tool_calls`** | Tool-calling models often return empty `content` with `tool_calls`. | Record actual `AIMessage.content` when present; otherwise emit a concise factual label (e.g., `"Model selected tool(s): get_weather_forecast"`). Never fabricate hidden chain-of-thought. |
| **G-8** | **LangGraph `recursion_limit` vs. `MAX_TOOL_ITERATIONS`** | LangGraph counts graph supersteps, not tool-call rounds. | Enforce explicit `iterations` counter inside `AgentState` and set `recursion_limit = 2 * max_tool_iterations + 2` as defense-in-depth. |
| **G-9** | **`LLM_PROVIDER` example list mismatch** (§5.4 omits Google Gemini while §4.1 lists it) | Cosmetic mismatch only. | Treat provider as fully TBD until Stage 0 sign-off. |
| **G-10** | **`python-dotenv` not explicitly listed** (`NFR-2` mentions optional `.env`) | Needed only if reading `.env` directly in Python. | Either add `python-dotenv` or run via `uv run --env-file .env`; confirm in Stage 0. |

---

## 7. Risks and Mitigation Strategies

| ID | Risk | Likelihood / Impact | Mitigation |
|---|---|---|---|
| **R-1** | **Unlisted-city false positives in dense RAG** (e.g., `"Cairo visa"` matching Tokyo/Bangkok visa chunk) | High / High | Separate repeated disclaimer from embeddings; embed `[City, Country, Section]` header into vector text; calibrate `TRIPMATE_RAG_MIN_SCORE` on live embeddings (Stage 7); add explicit retrieval-layer unsupported-city guard if score gap alone is insufficient. |
| **R-2** | **Nondeterministic live LLM routing tests** (`Q-7` live-only) | Medium / Medium | Keep tool descriptions crisp and non-overlapping; use `temperature=0` (if supported by chosen model); assert tool names/sets and semantic presence rather than brittle exact prose; document rerun/rate-limit behavior. |
| **R-3** | **Secret leakage in logs, traces, or Git** | Low / Critical | Centralize redaction in `logging_utils.py` (mask key-like fields AND raw configured secret strings); keep `.env` in `.gitignore`; test redaction explicitly; inspect `examples/sample_traces.md` and `git status` before finishing. |
| **R-4** | **LLM hallucinating extra facts beyond tool outputs** (violating `Q-6` / `FR-13`) | Medium / High | Enforce strict grounding + non-authoritative disclaimer in `SYSTEM_PROMPT`; test unsupported city (`Cairo`) and visa queries in Stage 7; verify traces manually during Stage 6. |
| **R-5** | **Embedding/chat API failures, timeouts, or rate limits** | Medium / Medium | Configure `TRIPMATE_TIMEOUT_SECONDS` on both clients; build the 20 document embeddings once per startup/service instance; wrap provider errors (`E-9`) and tool errors (`E-4`) cleanly with structured logging and graceful degradation. |
| **R-6** | **Anthropic / provider without native embeddings** | Medium / Medium | Check during Stage 0! (e.g., Anthropic does not offer a first-party embedding API, requiring a separate embedding provider like OpenAI/Voyage/Google/Ollama). Plan separate `EMBEDDING_PROVIDER`/`EMBEDDING_MODEL`/key support in `config.py`. |
| **R-7** | **Infinite tool loop or malformed tool call** | Low / Medium | Enforce `MAX_TOOL_ITERATIONS` state counter + LangGraph `recursion_limit` + safe `execute_tools` wrapper validating tool names and Pydantic args (`E-8`, `E-9`). |
| **R-8** | **Reviewer cannot run app because dataset is gitignored (`Q-4`)** | Medium / High | Document exact local placement (`tripmate-destination-data/*.txt`) in `README.md`, raise actionable `FileNotFoundError` (`E-7`), and confirm an approved separate channel with the user before submission. |

---

## 8. Final Acceptance Checklist (Mapped to `SPEC.md`)

### 8.1 Functional Requirements (`FR-1` – `FR-13`)
- [ ] **FR-1**: Reusable `orchestrator.run(query)` API + minimal CLI (`--query`, `--verbose`, interactive) implemented *(Stages 5, 6)*.
- [ ] **FR-2**: Dynamic LLM-based tool selection via LangGraph — zero hardcoded keyword routing *(Stage 5, verified in Stage 7)*.
- [ ] **FR-3**: Executes selected tool(s) in appropriate order (sequential or parallel) *(Stage 5)*.
- [ ] **FR-4**: Final answer synthesized strictly from tool outputs; no fabricated facts (`Q-6`) *(Stages 5, 7)*.
- [ ] **FR-5**: Visible reasoning trace includes tool(s) called (or none), args, output/error summary, and concise rationale *(Stages 5, 6)*.
- [ ] **FR-6**: Exact signature `search_destination_guide(query: str) -> List[str]` backed by 4-city dataset; `README.txt` excluded *(Stages 2, 4)*.
- [ ] **FR-7**: Retrieved chunks preserve city/country and section attribution (20 total chunks; disclaimer separated) *(Stage 2)*.
- [ ] **FR-8**: Blank queries, zero-match queries, and unlisted cities handled cleanly without wrong-city matches *(Stages 2, 4, 7)*.
- [ ] **FR-9**: Exact signature `get_weather_forecast(city: str, date_or_month: str) -> dict` with consistent schema (`status`, `city`, `period`, `conditions`, `temp_range_c`, `source`, `notes` / error fields) *(Stages 3, 4)*.
- [ ] **FR-10**: Option B deterministic 4×12 mock lookup table handles normalization, unknown city, and bad/missing periods explicitly *(Stage 3)*.
- [ ] **FR-11**: Multi-tool packing query invokes **both** tools and synthesizes combined advice *(Stages 5, 6, 7)*.
- [ ] **FR-12**: Out-of-scope requests (e.g., booking flights) declined clearly with `tools_called=[]` and scope explanation *(Stages 5, 7)*.
- [ ] **FR-13**: Non-authoritative disclaimer preserved for visa/entry & safety topics; weather labelled as typical seasonal average *(Stages 2, 3, 5, 7)*.

### 8.2 Non-Functional Requirements (`NFR-1` – `NFR-10`)
- [ ] **NFR-1**: Layered separation (`agent/`, `tools/`, `services/`, `config.py`, `models.py`, `logging_utils.py`) *(Stages 1–5)*.
- [ ] **NFR-2**: All secrets/models/paths loaded from env vars; `.env` gitignored; `.env.example` tracked *(Stage 1)*.
- [ ] **NFR-3**: Structured JSON logs cover tool calls, agent decisions, errors, and fallbacks with secret redaction *(Stages 1, 4, 5)*.
- [ ] **NFR-4**: Explicit exception/timeout handling; single-tool failure degrades gracefully in multi-tool turns *(Stages 4, 5, 7)*.
- [ ] **NFR-5**: Input validation for user queries and tool arguments *(Stages 2, 3, 4, 5)*.
- [ ] **NFR-6**: Python 3.10+ type annotations, small modular files, concise docstrings *(Stages 1–6)*.
- [ ] **NFR-7**: No hardcoded secrets; updated `.gitignore`; reference files untouched & gitignored *(Stages 1, 8)*.
- [ ] **NFR-8**: Scope-proportional, dependency-light codebase *(All stages)*.
- [ ] **NFR-9**: Injectable/mockable services for deterministic unit tests; live marker cleanly separated *(Stages 1–3, 7)*.
- [ ] **NFR-10**: Traces accessible programmatically (`AgentResponse.trace`) and visibly (`--verbose` + JSON logs) *(Stages 5, 6)*.

### 8.3 Error Handling Scenarios (`E-1` – `E-9`)
- [ ] **E-1**: Unknown/unsupported destination (`Cairo`, `Sydney`) → `[]` / `UNSUPPORTED_CITY` + honest message.
- [ ] **E-2**: Missing/incomplete/invalid weather period → `INVALID_INPUT` / `INVALID_PERIOD` / `DATA_UNAVAILABLE`.
- [ ] **E-3**: Ambiguous query (`"What should I pack?"`) → concise clarifying question, `tools_called=[]`.
- [ ] **E-4**: Tool failure or timeout → caught, logged, partial results preserved in multi-tool turn.
- [ ] **E-5**: Out-of-scope request → declined cleanly, `tools_called=[]`.
- [ ] **E-6**: Malformed/empty input → rejected before LLM call (`validation_error`).
- [ ] **E-7**: Missing/unreadable `TRIPMATE_DATA_DIR` → explicit actionable error (no silent empty index).
- [ ] **E-8**: Invalid/hallucinated tool call or malformed args from LLM → caught, logged, returned safely.
- [ ] **E-9**: Loop guard (`MAX_TOOL_ITERATIONS`) / LLM provider error → stopped cleanly, logged, honest failure message.

### 8.4 Final Assessment Deliverables (`SPEC.md` §1.5)
- [ ] Clean GitHub repository with modular source code & `uv.lock`.
- [ ] `README.md` with setup/run commands, architecture diagram, exported tool schemas, 3–4 trace examples, decisions/assumptions, limitations, future improvements, and 4 scalability discussion points.
- [ ] Mermaid architecture diagram showing Agent/Orchestrator, RAG tool + ChromaDB vector store, Weather tool, LLM & embedding providers, and request flow.
- [ ] `tripmate-destination-data/` wired into RAG tool, kept gitignored (`Q-4`), with setup instructions and approved separate delivery path documented.
- [ ] Automated test suite passing: Tier 1 offline unit tests (`pytest -m "not live"`), Tier 2 live routing tests, and Tier 3 live integration tests (`pytest -m live`).
- [ ] Clean, secret-free example trace logs (`examples/sample_traces.md`).
- [ ] Mandatory **5–8 minute Loom video** outline prepared (recorded by user: Overview, Architecture, Live Demo, Code Overview, Technical Decisions, Limitations & Future Improvements).
