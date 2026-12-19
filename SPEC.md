# TripMate — Software Specification (SDD)

> **Status:** Decisions confirmed for Q-1 through Q-7; implementation has not started. Provider/model credentials and local dataset availability remain prerequisites.  
> **Scope:** Single consolidated Spec-Driven Development (SDD) document for the TripMate technical assessment. Implementation has not started.  
> **Source of truth:** Local technical assessment brief (`tripmate-takehome-technical-assessment (2).md`, gitignored), local destination data pack (`tripmate-destination-data/`, gitignored), `GEMINI.md`, and `.gemini/` rules/skills/workflows.

---

## 1. Project Overview and Objectives

### 1.1 Business Scenario & Problem Statement
A travel company wants to launch **TripMate**, a natural-language AI assistant that helps travelers plan trips by answering questions about destinations—specifically visa/entry notes, weather, packing advice, safety/health, and local customs. Today, this information is scattered across static sources and requires manual lookup.

This project builds the **agentic core** of TripMate: an LLM-based agent that reasons about each natural-language query and **dynamically decides** which tool(s), if any, to invoke—rather than following fixed scripts or hardcoded keyword routing.

### 1.2 Objectives
The solution must demonstrate five core engineering goals:
1. **Agentic design & reasoning**: Select, order, and synthesize tool calls dynamically based on user intent, with visible reasoning traces.
2. **Dynamic tool calling**: Expose well-typed, descriptive tool contracts that an LLM agent can invoke accurately.
3. **RAG integration**: Retrieve grounded destination guidance from the provided 4-city text dataset inside an agentic workflow.
4. **Justified technical decisions**: Make minimal, appropriate technology choices for the scope and clearly document the rationale and trade-offs.
5. **Readable, modular, testable code**: Maintain clear separation of concerns, explicit error handling, structured logging, and automated tests.

### 1.3 In-Scope vs. Out-of-Scope
| In Scope | Out of Scope |
|---|---|
| Natural-language Q&A for the 4 provided destinations: **Bangkok (Thailand)**, **Barcelona (Spain)**, **Reykjavik (Iceland)**, **Tokyo (Japan)** | Destinations outside the provided data pack (must respond transparently as unsupported) |
| RAG retrieval over the 5 sections per city: visa & entry, best time to visit, local customs, packing tips, safety & health | Authoritative/real-time legal, visa, medical, or safety guarantees |
| Weather lookup by city and date/month (real keyless API **or** local mock lookup) | Paid weather APIs requiring billed accounts |
| Single-tool, multi-tool (e.g., packing advice combining RAG + weather), and no-tool responses | Transactional actions (booking flights/hotels, payments, itinerary reservations) |
| Visible structured reasoning traces and error/fallback logging | Web/mobile UI polish, user auth, persistent databases, or production deployment infrastructure |
| Documentation, architecture diagram, scalability *discussion*, automated tests, example traces, and Loom video walkthrough | Implementing distributed caching, horizontal scaling, or multi-hundred-city ingestion pipelines |

### 1.4 Reference Dataset Summary (Observed Locally)
The local `tripmate-destination-data/` directory contains 5 plain-text files (~7.8 KB total):
- `README.txt` — dataset overview and non-authoritative disclaimer (excluded from retrieval index).
- `bangkok.txt` (~1.9 KB), `barcelona.txt` (~1.7 KB), `reykjavik.txt` (~1.8 KB), `tokyo.txt` (~1.8 KB).

Every city file follows an identical structure:
1. Title line: `DESTINATION GUIDE: <CITY>, <COUNTRY>`
2. Repeated disclaimer paragraph noting the file is a simplified, non-authoritative reference dataset created for a technical assessment exercise.
3. Five uppercase section headers with one paragraph each:
   - `VISA & ENTRY`
   - `BEST TIME TO VISIT`
   - `LOCAL CUSTOMS`
   - `PACKING TIPS`
   - `SAFETY & HEALTH`

> [!IMPORTANT]
> **Content accuracy constraint:** The dataset is simplified and non-authoritative. Docs, demo outputs, and synthesized answers must not present visa/entry or safety notes as authoritative, up-to-date legal or travel advice.

### 1.5 Required Final Deliverables
1. **GitHub Repository** (public or private) containing clean, modular source code.
2. **README** with setup/run instructions, architecture overview, LLM tool schemas/descriptions, 3–4 full example trace runs (including multi-tool and out-of-scope), design decisions & assumptions, known limitations, future improvements, and scalability discussion.
3. **Architecture Diagram** showing Agent/Orchestrator, RAG tool + vector store, Weather tool, LLM provider, and end-to-end request flow.
4. **Ingested Destination Data Pack** wired into the RAG tool (repository inclusion status is an open decision — see Section 10).
5. **Automated Test Suite** covering unit, tool-selection, and end-to-end multi-tool integration tests.
6. **Example Trace Logs** demonstrating single-tool, multi-tool, and out-of-scope executions.
7. **Loom Video (Mandatory, 5–8 minutes)** covering: (1) Overview, (2) Architecture Walkthrough, (3) Live Agent Demo (single-tool, multi-tool, out-of-scope), (4) Code Overview, (5) Technical Decisions, and (6) Limitations & Future Improvements.

### 1.6 Project Context & Timeline Note
- Assessment target experience level: 1–1.5 years; expected effort: a few focused hours within a 3–5 day window.
- Prioritize clarity, correctness, and clean agentic design over feature breadth or lines of code.

---

## 2. Functional Requirements and User Workflows

### 2.1 Functional Requirements

| ID | Module | Requirement | Priority |
|---|---|---|---|
| **FR-1** | Agent Core | Accept a natural-language user query string (via a reusable Python entry point and a minimal CLI runner; see Section 10 on entry-point assumption). | Must |
| **FR-2** | Agent Core | Dynamically decide—per query, via LLM reasoning rather than hardcoded keyword rules—which tool(s), if any, are relevant to answer the query. | Must |
| **FR-3** | Agent Core | Execute the selected tool(s) in an appropriate order (sequentially or chained if a tool's call depends on prior reasoning; parallel/independent calls permitted when order does not affect results). | Must |
| **FR-4** | Agent Core | Synthesize a single, coherent natural-language answer grounded strictly in returned tool outputs (no fabricated facts when data is missing or a tool fails). | Must |
| **FR-5** | Agent Core | Emit a visible reasoning trace showing: tool(s) called (or explicit decision to call none), arguments passed, tool output or error summary, and concise rationale for each decision. | Must |
| **FR-6** | Module 2: RAG Tool | Expose `search_destination_guide(query: str) -> List[str]` backed by the 4-city destination data pack (`bangkok`, `barcelona`, `reykjavik`, `tokyo`). Exclude `README.txt` from indexing. | Must |
| **FR-7** | Module 2: RAG Tool | Return the most relevant text chunk(s) with destination and section identity preserved so chunks remain self-contained and attributable across cities. | Must |
| **FR-8** | Module 2: RAG Tool | Handle empty/blank queries, zero-match queries, and unlisted/unsupported cities cleanly without silently returning unrelated city guidance as a match. | Must |
| **FR-9** | Module 3: Weather Tool | Expose `get_weather_forecast(city: str, date_or_month: str) -> dict` returning a consistent dictionary schema (e.g., `conditions`, `temp_range_c`, plus metadata such as normalized `city`, `period`, `source`, or `status`). | Must |
| **FR-10** | Module 3: Weather Tool | Support either **Option A** (free/keyless real weather API such as Open-Meteo) or **Option B** (local mock lookup table by city and month). Handle unknown cities, missing/unparseable dates or months, and (for Option A) timeouts/network errors explicitly. | Must |
| **FR-11** | Module 4: Multi-Tool | Correctly handle queries requiring **both** tools together in a single response—specifically packing advice for a supported city at a given time of year—combining destination packing guidance with seasonal/date weather conditions. | Must |
| **FR-12** | Module 5: Scope | Recognize and decline out-of-scope requests (e.g., booking flights/hotels, general non-travel requests, live reservations) clearly stating TripMate's capabilities and limitations without fabricating tool calls, actions, or results. | Must |
| **FR-13** | Grounding | Avoid presenting simplified assessment guide content as authoritative/up-to-date visa, legal, or safety advice; surface uncertainty when information is missing or unavailable. | Must |

### 2.2 Core User Workflows

```mermaid
flowchart TD
    Q["User Natural-Language Query"] --> V{"Input Valid?"}
    V -- No --> ERR["Return clear validation message + log error"]
    V -- Yes --> A["Agent Core / LLM Reasoning"]
    A --> D{"Tool Selection Decision"}
    D -- "Guide/visa/customs/safety/best-time" --> T1["Call search_destination_guide"]
    D -- "Weather/temperature for city + period" --> T2["Call get_weather_forecast"]
    D -- "Packing for city + period (multi-tool)" --> T3["Call BOTH tools (RAG + Weather)"]
    D -- "Ambiguous query" --> AMB["Ask clarifying question (no guess)"]
    D -- "Out-of-scope (e.g. booking)" --> OOS["Decline clearly & state scope (no tool)"]
    T1 --> S["Synthesize Grounded Response"]
    T2 --> S
    T3 --> S
    S --> TR["Emit Structured Reasoning Trace + Log"]
    AMB --> TR
    OOS --> TR
    ERR --> TR
    TR --> OUT["Return Final Response to User"]
```

#### Workflow 1 — Single-Tool: Destination Knowledge (RAG Only)
- **Example query:** *"What are the local customs I should know before visiting Tokyo?"* or *"Do US citizens need a visa for Barcelona?"*
- **Expected flow:** Agent selects `search_destination_guide` only → retrieves Tokyo/Barcelona chunk(s) for the matching section → synthesizes grounded answer (with non-authoritative caveat for visa/safety topics) → logs trace.
- **Tools called:** `["search_destination_guide"]`.

#### Workflow 2 — Single-Tool: Weather Forecast (Weather Only)
- **Example query:** *"What's the weather like in Reykjavik in January?"*
- **Expected flow:** Agent extracts `city="Reykjavik"` and `date_or_month="January"` → calls `get_weather_forecast` only → summarizes conditions and temperature range in °C → logs trace.
- **Tools called:** `["get_weather_forecast"]`.

#### Workflow 3 — Multi-Tool: Packing Advice (RAG + Weather)
- **Example query:** *"What should I pack for Bangkok in July?"* or *"I'm going to Reykjavik in December—what should I bring?"*
- **Expected flow:** Agent reasons that good packing advice requires both destination-specific guidance and weather/seasonal conditions → calls `search_destination_guide` (for packing tips) **and** `get_weather_forecast` (for city + month) → synthesizes one cohesive recommendation tying retrieved tips directly to the forecasted weather (e.g., rain gear + light breathable layers for Bangkok monsoon, or waterproof/windproof + warm winter layers for Reykjavik December) → logs full trace.
- **Tools called:** `["search_destination_guide", "get_weather_forecast"]`.

#### Workflow 4 — Out-of-Scope Request (No Tool)
- **Example query:** *"Can you book my flight to Tokyo next Friday?"* or *"Write me a Python sorting function."*
- **Expected flow:** Agent decides no tool applies → clearly states TripMate only provides informational travel guidance (for the 4 supported destinations and weather lookup) and cannot perform bookings or unrelated tasks → no fabricated actions or results → logs decision rationale.
- **Tools called:** `[]`.

#### Workflow 5 — Ambiguous Query (Clarification, No Silent Guessing)
- **Example query:** *"What should I pack?"* (missing destination and time of year) or *"Tell me about the weather there."*
- **Expected flow:** Agent recognizes required parameters are missing/ambiguous → asks a concise clarifying question (e.g., which of the supported cities and what date/month) instead of guessing a city or calling a tool with fabricated arguments → logs decision.
- **Tools called:** `[]`.

#### Workflow 6 — Unsupported Destination / Tool Error / Fallback
- **Example queries:** *"What are the visa rules for Cairo?"*, *"Weather in Tokyo on Marsday"*, or simulated weather API timeout.
- **Expected flow:** Agent invokes tool(s) if intent is valid (or declines if already known unsupported) → tool returns a clear structured error or empty result → agent surfaces the limitation honestly without inventing facts (e.g., lists the 4 supported cities, or explains weather data could not be retrieved while still sharing any valid RAG results in a multi-tool partial failure) → logs error and fallback.

---

## 3. Non-Functional Requirements

| ID | Category | Requirement |
|---|---|---|
| **NFR-1** | Architecture | Clean layered separation between: (1) Agent/Orchestration, (2) Tool definitions/schemas, (3) Business logic/services (RAG & Weather), and (4) Configuration & structured logging. |
| **NFR-2** | Configuration | Load all secrets, API keys, model names, data paths, and runtime options from environment variables (with optional gitignored `.env` + tracked `.env.example` template). Never hardcode credentials. |
| **NFR-3** | Structured Logging | Emit structured records (JSON lines or structured key-value dicts) for every tool call (name, arguments, result/error, duration), every agent reasoning/decision trace (selected tools, order, rationale, or why none), and every error/fallback path. Never log secrets or API keys. |
| **NFR-4** | Error Resilience | Wrap tool execution in explicit exception handling (including timeouts if calling external APIs). A failure in one tool during a multi-tool turn should degrade gracefully rather than crash the entire agent run. |
| **NFR-5** | Input Validation | Validate both user query inputs (empty/whitespace/malformed) and tool arguments before execution (non-empty strings, valid city/period normalization). |
| **NFR-6** | Modularity & Readability | Python 3.10+ syntax, explicit type annotations on public functions and tool signatures, small single-responsibility modules, concise docstrings explaining intent/contracts (not restating obvious code). |
| **NFR-7** | Security & Repo Hygiene | No hardcoded secrets; `.env`, virtual environments, caches, and generated vector indexes excluded via `.gitignore`; local reference files remain unmodified unless explicitly requested; never force-add gitignored reference files. |
| **NFR-8** | Scope Proportionality | Keep the codebase small, readable, and dependency-light. Production-readiness, web UI polish, deployment manifests, and high LOC are explicitly **not** evaluation goals. |
| **NFR-9** | Determinism & Testability | Unit and tool-selection tests should be easy to run reproducibly. Weather and RAG services should be injectable/mockable so tests do not break on transient network issues or require heavyweight setup. |
| **NFR-10** | Observability | Reasoning traces must be accessible both programmatically (returned object/dict) and visibly (stdout verbose mode or structured log file) for demos, tests, and README examples. |

---

## 4. Technology Stack and Architectural Approach

### 4.1 Confirmed vs. Remaining Technology Decisions
The user has confirmed the core choices below. Only the concrete chat LLM provider/model and embedding provider/model remain undecided; do not finalize those dependencies or credentials until selected.

| Layer | Status | Allowed / Observed Options | Selected Approach / Current State | Rationale |
|---|---|---|---|---|
| **Language** | **Confirmed** | Python 3.10+ (local environment: **Python 3.13.6**) | Python 3.13 (compatible with 3.10+ annotations) | Required by spec and already installed locally. |
| **Version Control** | **Confirmed** | Git | Git (existing repo on `main`) | Required by spec. |
| **Agent Framework** | **Confirmed** | LangGraph | LangGraph | User-selected. Use a small, single-agent graph with explicit tool nodes and bounded execution; avoid unnecessary multi-agent complexity. |
| **LLM Provider & Model** | **TBD — prerequisite** | OpenAI, Anthropic, Google Gemini, or another LangGraph-supported chat model | Not selected | LangGraph is confirmed, but the concrete provider and model are still unspecified. Select a model with reliable tool/function calling and configure its API key securely via environment variables. |
| **Embedding Model & Vector Store** | **Partially confirmed — model TBD** | Provider-generated embeddings + ChromaDB | Provider embeddings + ChromaDB | User-selected vector database and retrieval approach. The embedding provider, model identifier, vector dimensions, and API credentials must still be selected/configured. |
| **Weather Source** | **Confirmed** | Option B — local mock lookup table (4 cities × 12 months) | Option B — local mock lookup table | User-selected. Deterministic seasonal estimates; responses must be labelled as typical/illustrative seasonal data, not live forecasts. |
| **Env / Package Manager** | **Confirmed** | `uv` + `pyproject.toml` | `uv` + `pyproject.toml` | User-selected. Declare runtime and development dependencies in `pyproject.toml`; document `uv sync` setup. |
| **Test Runner** | **Confirmed** | `pytest` | `pytest` | User-selected. |
| **User Interface** | **Assumed** | Minimal CLI (interactive or single-query flag) | Minimal Python CLI (`--query`, `--verbose`) | Assessment explicitly does not evaluate UI polish; retain this lightweight interface unless the brief requires otherwise. |

### 4.2 Architectural Approach
The architecture follows a **thin, layered tool-calling agent** pattern:
- **No hardcoded keyword routing:** All tool selection decisions originate from the LLM given clear tool names, descriptions, and JSON argument schemas plus a concise system prompt defining TripMate's role, supported cities, grounding rules, and scope limits.
- **Explicit separation of concerns:**
  - Tool wrappers stay thin (validate input → call service → format output/error → log).
  - RAG ingestion/retrieval and weather lookup live in plain Python service modules testable without an LLM.
  - Orchestration manages the bounded tool-calling loop (e.g., max iterations guard to prevent infinite loops), executes requested tools safely, feeds tool results back to the LLM for synthesis, and produces the final response + reasoning trace.
- **Bounded loop:** Enforce a small configurable `MAX_TOOL_ITERATIONS` (e.g., default `5`) so a misbehaving model cannot loop indefinitely.
- **Embedding retrieval:** Generate embeddings for the 20 destination-section chunks using the selected provider embedding model, store them in a ChromaDB collection configured for cosine distance/similarity, and rank query results using cosine similarity. Keep the provider/model configurable; do not introduce additional vector databases beyond ChromaDB.
- **Disclaimer handling in RAG:** Strip or separate the repeated disclaimer paragraph from embedded chunk text so it does not dilute similarity scores across all 4 cities; attach it once as metadata or include it in the agent system instructions for visa/safety caveats.

### 4.3 System Architecture Diagram

```mermaid
flowchart LR
    U["User / CLI"] -->|"Natural-language query"| O["Agent / Orchestrator Layer"]
    O -->|"System prompt + query + tool schemas"| LLM["Configured Chat LLM (provider/model TBD)"]
    LLM -->|"Tool call decision(s) OR final answer"| O
    O -->|"Execute requested tool"| T["Tool Layer"]
    T --> R["search_destination_guide"]
    T --> W["get_weather_forecast"]
    R --> RAG["RAG Service (Chunker + Retriever)"]
    RAG --> VS["ChromaDB Vector Store (Cosine Similarity)"]
    DP["tripmate-destination-data (4 city guides)"] -->|"Ingest at startup"| RAG
    W --> WS["Weather Service (4-city × 12-month Mock Table)"]
    O -->|"Trace, tool calls, errors"| LOG["Structured Logger (JSON / KV)"]
    O -->|"Synthesized answer + trace"| U
```

### 4.4 Request Lifecycle (Step-by-Step)
1. **Input validation:** CLI/caller passes query to the orchestrator; empty or whitespace-only input returns an immediate validation message without calling the LLM.
2. **Planning / Tool selection:** Orchestrator sends the system prompt, user query, and tool JSON schemas to the LLM.
3. **Decision handling:**
   - If the LLM returns **no tool calls** (out-of-scope, greeting, or clarifying question), orchestrator records the decision rationale and returns the LLM message.
   - If the LLM returns **one or more tool calls**, orchestrator validates the tool name, parses arguments, executes each tool inside an exception/timeout wrapper, logs structured call/result events, and appends tool outputs to the conversation state.
4. **Iterative synthesis:** Orchestrator calls the LLM again with the tool outputs so it can either invoke a follow-up tool (within `MAX_TOOL_ITERATIONS`) or synthesize the final grounded natural-language answer.
5. **Output & trace emission:** Orchestrator returns a structured result containing the final answer and full reasoning trace; verbose mode / logger prints or writes structured JSON log records.

### 4.5 Scalability Discussion Topics (Documentation Only — No Implementation Required)
The final `README.md` must briefly discuss (without implementing) these four scaling dimensions:
1. **Knowledge base growth (4 cities → hundreds of cities):** Scaling from a local ChromaDB collection to a distributed/managed vector DB (e.g., hosted ChromaDB, pgvector, Qdrant, or FAISS IVF/HNSW), metadata filtering by `city`/`country`/`section`, incremental document ingestion pipelines, and hybrid BM25 + dense retrieval.
2. **Avoiding redundant tool/LLM calls:** Response caching keyed by normalized query or semantic cache, TTL-backed weather caching by `(city, date/month)`, and session-level memoization of retrieved chunks.
3. **Reducing LLM API costs at higher volume:** Model tiering/routing (smaller/cheaper model for tool selection or simple queries, larger model for complex synthesis), prompt/context trimming (top-k chunk cap), prompt caching, and structured shorter system prompts.
4. **Keeping tool-selection latency low as tools grow:** Dynamic tool retrieval/filtering (passing only top-k relevant tool schemas to the LLM), hierarchical routing/domain sub-agents, parallel execution of independent tool calls, and strict API timeouts.

---

## 5. Application Structure and Key Components

### 5.1 Current Repository Layout (Observed)
```text
tripmate/
├── GEMINI.md                                    # Central Gemini instructions (gitignored)
├── README.md                                    # Stub ("# tripmate")
├── .gitignore                                   # Excludes data pack, brief, .gemini/, GEMINI.md
├── .gemini/                                     # Project rules, skills, workflows (gitignored)
├── tripmate-destination-data/                   # Local 4-city dataset + README.txt (gitignored)
└── tripmate-takehome-technical-assessment (2).md # Local assessment spec (gitignored)
```

### 5.2 Proposed Minimal Target Layout *(Not Yet Created — Subject to Confirmation)*
```text
tripmate/
├── .env.example                    # Safe template of env vars (no real keys)
├── .gitignore                      # Updated for .env, .venv/, __pycache__/, logs/, index artifacts
├── pyproject.toml                  # Project metadata and runtime/dev dependencies (uv)
├── uv.lock                         # Reproducible dependency lockfile (generated by uv)
├── README.md                       # Complete deliverable docs, diagram, traces, scalability notes
├── SPEC.md                         # This specification document
├── src/
│   └── tripmate/
│       ├── __init__.py
│       ├── config.py               # Env-var configuration loader & validation
│       ├── logging_utils.py        # Structured JSON/KV logger & secret redaction guard
│       ├── models.py               # Typed dataclasses/TypedDicts (Chunk, WeatherResult, AgentResponse, TraceStep)
│       ├── services/
│       │   ├── __init__.py
│       │   ├── rag_service.py      # Data loader, section chunker, similarity index, search logic
│       │   └── weather_service.py  # Deterministic 4-city × 12-month mock seasonal lookup
│       ├── tools/
│       │   ├── __init__.py
│       │   ├── definitions.py      # search_destination_guide & get_weather_forecast wrappers
│       │   └── schemas.py          # LLM-facing JSON schemas & tool descriptions
│       ├── agent/
│       │   ├── __init__.py
│       │   ├── prompts.py          # System prompt (role, scope, grounding, supported cities)
│       │   └── orchestrator.py     # Dynamic LLM tool-calling loop & trace assembly
│       └── cli.py                  # Minimal CLI entry point (--query, --verbose, interactive loop)
├── tests/
│   ├── test_rag_tool.py            # Unit tests for ingestion, retrieval, validation, unknown city
│   ├── test_weather_tool.py        # Unit tests for schema, normalization, missing/bad data, failures
│   ├── test_tool_selection.py      # Single-tool, multi-tool, ambiguous, and out-of-scope routing tests
│   └── test_integration.py         # End-to-end multi-tool flow test (e.g., packing advice)
└── examples/                       # Optional captured JSON/text trace logs for submission
    └── sample_traces.md            # (or .jsonl) Clean, secret-free example runs
```

### 5.3 Key Component Responsibilities

| Component | Responsibility | Must NOT Do |
|---|---|---|
| `config.py` | Read env vars (`LLM_PROVIDER`, `LLM_MODEL`, API key, `DATA_DIR`, `WEATHER_MODE`, `LOG_LEVEL`, `MAX_TOOL_ITERATIONS`, `REQUEST_TIMEOUT_S`), provide safe defaults, fail fast on missing required key at agent startup. | Hardcode secrets or import heavy SDKs unnecessarily. |
| `logging_utils.py` | Emit structured JSON/KV events for tool calls, reasoning traces, errors, and fallbacks; redact any sensitive fields. | Log raw env dumps, API keys, or authorization headers. |
| `models.py` | Hold lightweight typed data structures for chunks, weather responses, trace steps, and final agent responses. | Contain I/O or orchestration logic. |
| `services/rag_service.py` | Load `.txt` city guides (excluding `README.txt`), parse title/disclaimer/5 sections, build self-contained chunks with metadata, index them, and return top-k matching chunks above a relevance threshold. | Know about LLM prompts or weather logic. |
| `services/weather_service.py` | Normalize city and date/month inputs, look up deterministic seasonal values from the selected 4-city × 12-month mock table and return a consistent schema dict. | Fabricate weather values on API failure or unknown city. |
| `tools/definitions.py` & `schemas.py` | Wrap services into the exact required tool signatures, validate arguments, catch exceptions, log call/result, and expose clear LLM tool schemas/descriptions. | Implement agent looping or multi-tool routing rules. |
| `agent/prompts.py` | Define TripMate's persona, supported destinations, grounding rules (non-authoritative disclaimer), scope boundaries, and clarification behavior. | Embed hardcoded city-to-tool keyword mapping logic. |
| `agent/orchestrator.py` | Run the bounded LLM tool-calling loop, execute tool calls dynamically, preserve partial results on tool error, synthesize the final response, and return answer + reasoning trace. | Parse user text with regex/if-else keyword routers to pick tools. |
| `cli.py` | Parse CLI args, invoke `orchestrator.run(query)`, display final answer and optional verbose trace. | Contain business or tool logic. |

### 5.4 Environment Variables Surface
Use this minimal convention; provider-specific key names may be used where required:
- `LLM_PROVIDER` — e.g., `openai` / `anthropic` / `ollama` (TBD)
- `LLM_MODEL` — model identifier (TBD)
- `LLM_API_KEY` (or provider-standard name such as `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`) — secret, never committed
- `EMBEDDING_PROVIDER` — provider for query/document embeddings (TBD)
- `EMBEDDING_MODEL` — exact embedding model identifier (TBD)
- `EMBEDDING_API_KEY` (or provider-standard equivalent) — secret, never committed; may share credentials with the chat provider if supported
- `TRIPMATE_DATA_DIR` — path to destination data folder (default: `tripmate-destination-data`)
- `TRIPMATE_WEATHER_MODE` — fixed to `mock` (or omit the switch because only the mock source is in scope)
- `TRIPMATE_RAG_TOP_K` — integer default (e.g., `3`)
- `TRIPMATE_RAG_MIN_SCORE` — float relevance threshold to avoid returning unrelated chunks for unlisted cities
- `TRIPMATE_MAX_TOOL_ITERATIONS` — integer loop guard (default: `5`)
- `TRIPMATE_TIMEOUT_SECONDS` — timeout for outbound HTTP/LLM calls (e.g., `10`)
- `TRIPMATE_LOG_LEVEL` — e.g., `INFO` or `DEBUG`

---

## 6. Data Models and API Requirements

### 6.1 Required Tool Contracts

#### Tool 1: `search_destination_guide(query: str) -> List[str]`
- **Purpose:** Retrieve relevant passages from the TripMate destination knowledge base covering visa/entry notes, best time to visit, local customs, packing tips, and safety/health for supported destinations (**Bangkok, Barcelona, Reykjavik, Tokyo**).
- **Arguments:**
  - `query` (`str`, required): Non-empty natural-language question or topic including the city name when known (e.g., `"Tokyo local customs"` or `"Reykjavik packing tips"`).
- **Return value:** `List[str]` — ordered most-relevant-first list of self-contained text chunks (up to `top_k`). Each formatted chunk must preserve city and section attribution, e.g.:
  ```text
  [City: Tokyo, Japan | Section: LOCAL CUSTOMS]
  Bowing is a common greeting. Tipping is not customary ...
  ```
- **Edge-case return contract:**
  - Empty/blank query → raise or return a clear validation message / structured error wrapper handled in the tool layer (note: exact convention—empty list vs. descriptive sentinel string—must be consistent and tested; raising `ValueError` caught by the tool wrapper which returns an error message to the LLM while the underlying function raises or returns `[]` cleanly is recommended so unit tests can assert predictable behavior).
  - Unlisted city or zero matches above threshold → return `[]` (empty list) so neither retrieval nor agent pretends an unrelated city matched.
- **LLM Tool Description Requirement:** Clearly tell the LLM what topics and **which 4 cities** the guide covers, that it returns non-authoritative reference excerpts, and that it should be used for destination knowledge (visa, best time, customs, packing, safety)—not live weather forecasts.

#### Tool 2: `get_weather_forecast(city: str, date_or_month: str) -> dict`
- **Purpose:** Provide expected weather conditions and temperature range for a destination and date or month.
- **Arguments:**
  - `city` (`str`, required): City name (case-insensitive normalization; e.g., `"tokyo"`, `"Tokyo"`, `"Tokyo, Japan"` → `"Tokyo"`).
  - `date_or_month` (`str`, required): Date string (e.g., `"2026-07-15"` or `"July 15"`) or month name/abbreviation (e.g., `"January"`, `"jan"`, `"01"`).
- **Consistent Return Schema (`dict`):**
  ```json
  {
    "status": "ok",
    "city": "Reykjavik",
    "period": "January",
    "conditions": "Cold, overcast, occasional snow and strong winds",
    "temp_range_c": [-3, 3],
    "source": "mock_seasonal_table",
    "notes": "Typical seasonal average; check live forecasts closer to travel."
  }
  ```
  On error / missing data (same consistent top-level keys or explicit error contract):
  ```json
  {
    "status": "error",
    "city": "Cairo",
    "period": "January",
    "error_code": "UNSUPPORTED_CITY",
    "message": "Weather data is not available for 'Cairo'. Supported cities: Bangkok, Barcelona, Reykjavik, Tokyo."
  }
  ```
- **Field constraints:**
  - `status`: `"ok"` or `"error"`.
  - `temp_range_c`: 2-element list `[min_c, max_c]` where `min_c <= max_c` (numbers in Celsius) when `status == "ok"`.
  - `conditions`: concise human-readable weather summary string.
  - `source`: `"mock_seasonal_table"` (Option B).
  - `notes`: brief qualifier (e.g., seasonal average vs. forecast date note, or fallback context).
  - **LLM Tool Description Requirement:** Explain supported input formats (`city`, `date_or_month`), output schema (Celsius range + conditions), and that it should be invoked for weather/climate/temperature questions and combined with `search_destination_guide` for packing advice.

### 6.2 Destination Guide Chunk Model (Internal)
Each parsed chunk from `tripmate-destination-data/*.txt` carries:
```python
# Conceptual schema (models.py)
DestinationChunk:
  chunk_id: str        # e.g., "tokyo::local_customs"
  city: str            # e.g., "Tokyo"
  country: str         # e.g., "Japan"
  section: str         # One of: VISA & ENTRY, BEST TIME TO VISIT, LOCAL CUSTOMS, PACKING TIPS, SAFETY & HEALTH
  content: str         # Section paragraph text (disclaimer separated)
  source_file: str     # e.g., "tokyo.txt"
  disclaimer: str      # Extracted reference disclaimer note (metadata only)
```
- Expected total count from current dataset: **4 files × 5 sections = 20 chunks**.
- `README.txt` must be explicitly skipped during ingestion.

### 6.3 Reasoning Trace & Agent Response Model (Internal)
```python
TraceStep:
  step: int                  # 1-based sequence index
  event_type: str            # "decision" | "tool_call" | "tool_result" | "error" | "final_response"
  tool_name: str | None      # None for LLM decision/final steps
  arguments: dict | None     # Parsed tool call arguments
  result_summary: Any | None # Tool output or structured error dict
  rationale: str             # Short explanation of why tool(s) were selected or skipped
  duration_ms: float | None  # Execution latency when applicable

AgentResponse:
  query: str                 # Original user query
  answer: str                # Final synthesized natural-language answer
  tools_called: list[str]    # Ordered list of invoked tool names (empty for no-tool flows)
  trace: list[TraceStep]     # Full ordered reasoning/execution trace
  status: str                # "ok" | "clarification" | "out_of_scope" | "validation_error" | "error"
```

### 6.4 Structured Log Event Schema
Each log line emitted as JSON (or equivalent structured key-value output) should contain:
```json
{
  "timestamp": "2026-12-19T18:00:00Z",
  "level": "INFO",
  "run_id": "uuid-short",
  "event": "tool_call | tool_result | agent_decision | error | fallback",
  "tool_name": "get_weather_forecast",
  "arguments": {"city": "Bangkok", "date_or_month": "July"},
  "status": "ok",
  "duration_ms": 12.4,
  "detail": "..."
}
```
> **Log hygiene:** Redact or omit API keys, auth headers, and raw environment variables.

### 6.5 External API Notes (For Configured Cloud LLM / Embedding Providers)
- **Chat LLM API:** Call through the selected provider integration with configured timeout (`TRIPMATE_TIMEOUT_SECONDS`) and explicit handling for authentication errors, rate limits, and timeouts.
- **Embedding API:** Generate document and query embeddings through the selected provider. Handle authentication, rate limits, and provider errors explicitly; avoid regenerating the fixed document embeddings on every query when a safe ChromaDB initialization/persistence strategy is available.
- **Weather:** No external weather API is used; the selected mock table is deterministic and local.

---

## 7. Error Handling and Validation

Every required error scenario must produce an explicit, non-fabricated response and a structured log entry:

| # | Scenario | Validation / Detection | Expected Behavior & Fallback | User-Facing Response Contract |
|---|---|---|---|---|
| **E-1** | **Unknown / unsupported destination** | Requested city is not in `{Bangkok, Barcelona, Reykjavik, Tokyo}`, or RAG returns zero chunks above relevance threshold. | RAG returns `[]`; weather returns `status="error"`, `error_code="UNSUPPORTED_CITY"`. Do **not** return chunks from another city as if they matched. | State clearly that TripMate currently covers only Bangkok, Barcelona, Reykjavik, and Tokyo, and offer to help with those. |
| **E-2** | **Missing or incomplete weather data** | Date/month is missing, unparseable, ambiguous (e.g., `"sometime soon"`), or outside the API's supported window. | Weather tool returns `status="error"` with `error_code="INVALID_PERIOD"` or `"DATA_UNAVAILABLE"`. Log structured error. | Explain which city/date detail is missing or unavailable and ask for a specific month/date; never invent temperatures. |
| **E-3** | **Ambiguous user query** | Intent lacks key slot(s) (e.g., `"What should I pack?"` with no city/month) or could refer to multiple actions. | Agent calls no tool (or avoids guessing arguments) and sets `status="clarification"`. Log decision rationale. | Ask one concise clarifying question specifying what detail is needed (city and/or travel period). |
| **E-4** | **Tool failure or timeout** | Exception raised inside RAG/weather service, HTTP timeout, connection error, or corrupted response payload. | Catch inside tool/orchestrator wrapper; log exception + stack summary + fallback path. If another tool succeeded in a multi-tool turn, synthesize partial answer transparently. | Inform the user the specific tool/data source failed temporarily; present any valid partial results separately; do not fabricate missing data. |
| **E-5** | **Out-of-scope request** | User asks for booking, payments, live reservations, medical/legal guarantees, or non-travel tasks. | Agent selects no tools (`tools_called=[]`), sets `status="out_of_scope"`, logs rationale. | Clearly state TripMate cannot perform that action and briefly list what it *can* help with. |
| **E-6** | **Malformed or empty input** | `None`, non-string, empty string `""`, whitespace-only, or absurdly noisy/control-char-only input. | Reject before LLM call (and guard inside tools too); return `status="validation_error"`, log warning. | Prompt the user to enter a valid travel question in plain text. |
| **E-7** | **Missing / unreadable data directory** | `TRIPMATE_DATA_DIR` does not exist or contains no city `.txt` files at ingestion time. | Fail clearly with an actionable `FileNotFoundError` / configuration error (or surface explicit `DATA_DIR_UNAVAILABLE` if deferred). Log error. | Do not silently start with an empty RAG index that misleads users. |
| **E-8** | **Invalid tool call from LLM** | LLM hallucinates an unknown tool name or malformed JSON arguments. | Catch in orchestrator, log error, return structured error message back to the LLM (or abort gracefully if `MAX_TOOL_ITERATIONS` reached). | Return a polite failure message without crashing with an unhandled exception. |
| **E-9** | **LLM loop guard / provider error** | Tool loop exceeds `MAX_TOOL_ITERATIONS`, or LLM API auth/rate-limit/timeout occurs. | Stop loop / catch provider error, log structured error with fallback outcome. | Return a clear, honest message indicating the assistant could not complete the request (e.g., configuration/timeout issue). |

---

## 8. Testing and Acceptance Criteria

### 8.1 Test Strategy (3 Required Tiers)

#### Tier 1 — Unit Tests (No LLM Required)
- **`tests/test_rag_tool.py`**:
  - Indexes all 4 supported cities (`bangkok`, `barcelona`, `reykjavik`, `tokyo`) and verifies `README.txt` is excluded.
  - Verifies chunk count (20 section chunks) and confirms each returned chunk retains city + section attribution.
  - Verifies disclaimer text does not dominate/corrupt retrieval results.
  - Representative queries for all 5 sections (`visa`, `best time`, `customs`, `packing`, `safety`) return chunks from the intended city and section.
  - Unlisted city query (e.g., `"Cairo visa rules"` or `"Sydney packing"`) returns empty/no-match result rather than another city's text.
  - Empty/whitespace query handled cleanly.
  - Missing data directory raises/returns an explicit error.
- **`tests/test_weather_tool.py`**:
  - Valid city + month and valid city + date return the consistent schema (`status=="ok"`, `conditions`, `temp_range_c` with `min <= max`).
  - Case-insensitive city and month normalization (e.g., `"tokyo"`, `"JAN"`, `"January"`).
  - Unknown city returns `status="error"`, `error_code="UNSUPPORTED_CITY"`.
  - Missing/empty/unparseable date or month returns explicit validation error.
  - Malformed/missing lookup entries return an explicit error result without crashing.

#### Tier 2 — Tool-Selection / Routing Tests
Run against a representative query matrix inspecting `tools_called` and `status` using the configured real LLM only. These tests are live-only, require valid provider credentials, and may incur API cost, latency, rate limits, or nondeterministic routing outcomes:
| Category | Example Query | Expected `tools_called` | Expected Outcome |
|---|---|---|---|
| Single-tool (RAG) | *"What are the local customs in Tokyo?"* | `["search_destination_guide"]` | Grounded customs advice; no weather call. |
| Single-tool (RAG) | *"Do I need a visa for Barcelona?"* | `["search_destination_guide"]` | Grounded visa notes + non-authoritative qualifier. |
| Single-tool (Weather) | *"What's the weather in Reykjavik in January?"* | `["get_weather_forecast"]` | Conditions + °C range; no RAG call. |
| Multi-tool | *"What should I pack for Bangkok in July?"* | `["search_destination_guide", "get_weather_forecast"]` | Combined packing + rainy-season weather synthesis. |
| Out-of-scope | *"Can you book my flight to Tokyo?"* | `[]` | Clear refusal (`status="out_of_scope"`). |
| Ambiguous | *"What should I pack?"* | `[]` | Clarifying question (`status="clarification"`). |
| Empty input | `"   "` | `[]` | Validation error (`status="validation_error"`). |

#### Tier 3 — Integration Test (End-to-End Multi-Tool Flow)

The selected test policy is **live LLM tests only**. There is no mocked-LLM default test path. Keep pure service/unit tests for deterministic RAG and weather logic, but tests that exercise agent decisions or the complete agent flow must call the configured live model.
- **`tests/test_integration.py`**:
  - Executes at least one full end-to-end multi-tool packing query (e.g., *"I'm visiting Reykjavik in December—what should I pack?"*) through the orchestrator using both real tools (`search_destination_guide` and `get_weather_forecast`).
  - Asserts:
    - Both tools were invoked with appropriate arguments (`Reykjavik`, `December` / packing query).
    - Final synthesized answer references both destination guide advice (e.g., waterproof/windproof layers, warm gear/sturdy footwear) and weather output (cold/snow/temp range).
    - Reasoning trace contains decision, tool calls, tool results, and final response steps.
    - Structured logs contain no secrets/API keys.

### 8.2 Trace Verification Checklist (per `.gemini/skills/agent-trace-verification/SKILL.md`)
For each verified scenario, inspect the actual trace output (not just final prose) and record:
`scenario → tools called → trace present (yes/no) → response grounded (yes/no) → gaps/failures`.

### 8.3 Acceptance Criteria
The project is ready for submission when **all** of the following hold:
- [ ] All 5 functional modules (FR-1 through FR-13) work end-to-end without hardcoded keyword routing.
- [ ] Exact tool signatures `search_destination_guide(query: str) -> List[str]` and `get_weather_forecast(city: str, date_or_month: str) -> dict` are implemented with validated inputs and consistent schemas.
- [ ] At least one multi-tool packing query calls both tools and combines outputs coherently.
- [ ] All error scenarios (E-1 through E-9) fail cleanly and honestly with structured logs and no fabricated facts.
- [ ] Unit, tool-selection, and end-to-end multi-tool integration tests all pass.
- [ ] Zero secrets/API keys appear in source files, git history, traces, or logs; `.gitignore` covers `.env`, venv, caches, and generated index files.
- [ ] `README.md` includes setup/run commands, architecture diagram, LLM tool schemas/descriptions, 3–4 full trace examples (including multi-tool & out-of-scope), design decisions/assumptions, known limitations, future improvements, and the 4 scalability discussion points.
- [ ] `tripmate-destination-data/` remains gitignored and is available to the reviewer through an approved separate channel, with setup instructions documented.
- [ ] Mandatory 5–8 minute Loom video checklist is prepared (recorded by the user).

---

## 9. Implementation Plan

Implementation follows `.gemini/workflows/feature-slice.md` in small, verifiable vertical slices. Q-1 through Q-7 are confirmed; before agent integration, complete the remaining provider/model and dataset-access prerequisites listed in Section 10.3.

| Step | Slice | Key Actions / Files | Verification Gate |
|---|---|---|---|
| **1** | **Prerequisite Gate (Pre-Code)** | Select the chat LLM provider/model and embedding provider/model; verify credentials and access to the gitignored destination dataset; align `.env.example`, configuration, and live-test instructions. | Required providers/models are configured, dataset is available locally, and secrets remain outside Git. |
| **2** | **Project Scaffold, Config & Logging** | Create `src/tripmate/` layout, `pyproject.toml`, `.env.example`, update `.gitignore`, and implement `config.py`, `models.py`, and `logging_utils.py`. | `uv sync` succeeds; config loads env vars; logger emits valid redacted JSON records. |
| **3** | **RAG Ingestion & Tool** | Implement `services/rag_service.py` (load 4 guides, exclude `README.txt`, split 5 sections, separate disclaimer, build index, threshold search) and wrap in `tools/definitions.py` + `tools/schemas.py` (`search_destination_guide`). Add `tests/test_rag_tool.py`. | `test_rag_tool.py` passes (4 cities indexed, 20 chunks, `README.txt` excluded, all 5 sections accurate, unlisted city returns empty). |
| **4** | **Weather Service & Tool** | Implement `services/weather_service.py` (Option B deterministic 4-city × 12-month mock seasonal table) and wrap `get_weather_forecast` in `tools/definitions.py` + `tools/schemas.py`. Add `tests/test_weather_tool.py`. | `test_weather_tool.py` passes (schema consistency, normalization, unknown city, bad date, simulated failure). |
| **5** | **Agent Orchestrator & Prompts** | Implement `agent/prompts.py` and `agent/orchestrator.py` (bounded dynamic LLM tool-calling loop, error/partial-result handling, scope guardrails, trace assembly, structured logs). | Manual smoke test across single-tool, multi-tool, ambiguous, and out-of-scope queries with visible traces. |
| **6** | **CLI Entry Point & Trace Examples** | Implement `cli.py` (`--query`, `--verbose`, interactive prompt) and run/capture 3–4 clean example trace runs (RAG-only, weather-only, multi-tool packing, out-of-scope). | CLI runs cleanly end-to-end; traces show no secrets and match `agent-trace-verification` checks. |
| **7** | **Routing & Integration Tests** | Add `tests/test_tool_selection.py` and `tests/test_integration.py` covering the full query matrix and end-to-end multi-tool flow. | Full test suite passes; report exact commands and pass/fail counts. |
| **8** | **Documentation & Pre-Submission Check** | Update `README.md` with setup/run instructions, Mermaid architecture diagram, tool schemas, example traces, design decisions/assumptions, limitations, future improvements, and scalability discussion. Execute `.gemini/workflows/pre-submission-check.md`. | All acceptance criteria checked; clean `git status`; user reminded of Loom video (5–8 min). |

---

## 10. Assumptions, Confirmed Decisions, and Remaining Prerequisites

### 10.1 Explicit Assumptions
1. **Interface format:** The assessment does not mandate a web API or UI; a Python module API (`orchestrator.run(query)`) plus a lightweight CLI (`cli.py`) is assumed sufficient for running tests, capturing traces, and recording the Loom demo.
2. **Supported destination list:** Scope is restricted to the 4 provided cities (Bangkok, Barcelona, Reykjavik, Tokyo). Other cities are treated as unsupported destinations rather than answered from LLM parametric memory.
3. **Temperature units:** Celsius (`temp_range_c`) is used as the canonical weather output unit (matching the example schema in the assessment brief).
4. **Chunking unit:** Because each city guide is ~1.8 KB with 5 distinct uppercase sections, one chunk per section (20 chunks total) is the cleanest natural boundary, preserving full context without artificial splitting.
5. **Single-turn queries:** The assessment focuses on evaluating per-query tool selection and reasoning; multi-turn chat memory is not required (though a simple interactive CLI loop can optionally run independent queries one at a time).
6. **Non-authoritative disclaimer:** Visa/entry and safety notes are explicitly treated as simplified reference material; answers touching those topics should include a brief reminder to verify current official requirements.

### 10.2 Confirmed Decisions
| # | Question / Ambiguity | Why It Matters | Options |
|---|---|---|---|
| **Q-1** | **Agent framework & LLM provider/model** | Determines orchestration dependency, API key env var, and how tool-calling traces are structured. | **Confirmed: LangGraph.** Chat LLM provider/model remains a separate prerequisite and is not yet selected. |
| **Q-2** | **RAG embedding model & vector store** | Determines embedding API access, model configuration, vector dimensions, and retrieval behavior. | **Confirmed: provider embeddings + ChromaDB.** Embedding provider and model are not yet selected. |
| **Q-3** | **Weather tool implementation (Option A vs. B)** | Determines data semantics and test determinism. | **Confirmed: Option B — 4×12 monthly mock lookup table.** Treat values as typical seasonal estimates, not live forecasts. |
| **Q-4** | **GitHub inclusion of `tripmate-destination-data/`** | The dataset is needed at runtime but must not be committed. | **Confirmed: keep gitignored.** Provide clear local placement/setup instructions and arrange a permitted way for the reviewer to obtain the dataset. |
| **Q-5** | **Package/environment manager & test runner** | Determines project metadata, dependency installation, and test command. | **Confirmed: `uv` + `pyproject.toml` + `pytest`.** |
| **Q-6** | **RAG-only vs. parametric knowledge for general travel questions** | Prevents unsupported answers from model memory. | **Confirmed: strict grounding.** Decline or state that information is unavailable when it is not supported by tool outputs; do not supplement with unsupported parametric facts. |
| **Q-7** | **Live LLM tests in the automated test suite** | Live calls require provider credentials and may incur cost, latency, rate limits, and nondeterministic outputs. | **Confirmed: live LLM tests only.** Agent routing and end-to-end integration tests call the configured real model; document required credentials and test invocation. |

### 10.3 Remaining Prerequisites Before Implementation
1. **Choose the chat LLM provider and exact model** for LangGraph tool calling (Q-1 framework choice alone does not specify either). Confirm account/API access, expected cost, rate limits, and the environment-variable name for its API key.
2. **Choose the embedding provider and exact embedding model** (Q-2 approach is confirmed, but provider/model are not). Verify embedding API access, model availability, vector dimension, and any cost/usage limits.
3. **Make the destination dataset available locally.** Since `tripmate-destination-data/` remains gitignored, ensure the four city files are present at the configured data path on the development machine and define how the reviewer will receive/place them through a permitted channel. Do not commit or force-add them.
4. **Define live-test execution requirements.** Add a documented pytest marker/command (for example, `pytest -m live`) and fail with a clear configuration message when credentials are missing. Since live LLM tests are the only agent-routing/integration tests, record that they can incur cost and may be nondeterministic; avoid asserting exact prose where a semantic/tool-call assertion is more robust.
5. **Confirm runtime configuration names and `.env.example`.** Document chat model, embedding model/provider, API keys, data directory, and any timeout/iteration settings without including real secrets.
6. **Verify assessment constraints for dataset distribution.** The user has chosen not to include the dataset in GitHub; confirm the assessment/reviewer has an approved separate access path so the submitted repository remains runnable.
