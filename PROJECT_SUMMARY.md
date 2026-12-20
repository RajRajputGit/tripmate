# TripMate — Project Summary & Technical Walkthrough Guide

> **Purpose:** Concise reference for understanding the implemented **TripMate** codebase and delivering the mandatory **5–8 minute technical Loom presentation** (overview, architecture, live demo, code walkthrough, technical decisions, and limitations).
>
> **Sources of Truth:** Implemented source under `src/tripmate/`, test suite under `tests/`, captured runs in `examples/sample_traces.md`, `README.md`, and the technical assessment brief (`tripmate-takehome-technical-assessment (2).md`).

---

## 1. Project Overview

### Problem Statement
Travelers frequently ask natural-language questions that span static destination guides (visa notes, customs, safety, packing tips) and seasonal weather (e.g., *"What should I pack for Bangkok in July?"*). Traditional chatbots built with hardcoded `if/else` or keyword routing break on phrasing variations, fail to combine multiple knowledge sources cleanly, and risk fabricating answers when information is missing or out of scope.

### Application Objective
Build the **agentic core** of **TripMate**, a natural-language travel planning assistant covering **4 reference destinations** (**Bangkok, Barcelona, Reykjavik, and Tokyo**) across 5 functional requirements from the technical assessment:
1. **Dynamic Agent Orchestration** with a visible step-by-step reasoning trace.
2. **Destination Knowledge Tool (RAG)**: `search_destination_guide(query: str) -> List[str]`.
3. **Weather Forecast Tool**: `get_weather_forecast(city: str, date_or_month: str) -> dict`.
4. **Multi-Tool Reasoning** combining destination guidance and seasonal weather in a single synthesized answer.
5. **Scope Awareness & Guardrails** clearly declining out-of-scope requests (e.g., booking flights) and unsupported cities without fabricating facts.

### Overall Solution Approach
TripMate uses a **bounded, single-agent LangGraph `StateGraph`** backed by **Google Gemini** (`gemini-3.5-flash-lite`), **ChromaDB** (`gemini-embedding-001`), and a **deterministic 4-city × 12-month seasonal weather lookup table**. Rather than routing via keywords, the LLM inspects tool schemas and `SYSTEM_PROMPT` to decide per query whether to call one tool, multiple tools, or no tools at all—emitting structured, secret-redacted JSON logs and an inspectable `AgentResponse` trace on every run.

---

## 2. Key Features (Implemented)

- **Dynamic LLM Tool Routing (`TripMateOrchestrator`):** Automatically chooses between RAG-only, weather-only, multi-tool (parallel or chained), clarification, or out-of-scope refusal per query.
- **Section-Level Destination RAG (`RAGService`):** Ingests the 4 city guides (`bangkok.txt`, `barcelona.txt`, `reykjavik.txt`, `tokyo.txt`; excludes `README.txt`) into **20 self-contained chunks** indexed in ChromaDB (cosine space), with an unlisted-city guard returning `[]` for unsupported destinations like Cairo or Paris.
- **Deterministic Seasonal Weather Lookup (`WeatherService`):** Covers all 4 cities × 12 months (`48` entries) in Celsius (`temp_range_c`), normalizing city aliases (`"Tokyo, Japan"`) and date/month formats (`"jan"`, `"07"`, `"2026-07-15"`, `"July 15"`), with structured error codes (`INVALID_INPUT`, `UNSUPPORTED_CITY`, `INVALID_PERIOD`, `DATA_UNAVAILABLE`).
- **Pre-LLM Input Validation & Graceful Degradation:** Rejects blank/control-character queries before invoking the LLM (`status="validation_error"`), catches tool/provider exceptions, and surfaces partial results if one tool fails during a multi-tool turn.
- **Dual Observability:** Returns an ordered `TraceStep` list inside `AgentResponse` (rendered via CLI `--verbose` or the Streamlit trace expander) and streams `run_id`-correlated, secret-redacted JSON logs via `StructuredLogger`.
- **Two User Interfaces:** Minimal CLI (`src/tripmate/cli.py`, supporting `--query`, `--verbose`, and interactive single-turn mode) and a Streamlit chat UI (`src/tripmate/app.py`, with a verbose trace toggle and clickable example queries).

---

## 3. Application Architecture

TripMate follows a **clean 4-layer architecture** separating UI entry points, agent orchestration, tool contracts, and domain services:

```text
CLI (cli.py) / Streamlit (app.py)
        │
        ▼  query: str
Orchestrator Layer (agent/orchestrator.py + agent/prompts.py)
        │  StateGraph: agent ──► tools ──► agent (or limit_fallback)
        ├──► Chat LLM (Google Gemini: gemini-3.5-flash-lite)
        │
        ▼  validated tool calls
Tool Layer (tools/schemas.py + tools/definitions.py)
        ├──► search_destination_guide(query) ──► RAGService (services/rag_service.py)
        │                                          └──► ChromaDB (cosine) + gemini-embedding-001
        └──► get_weather_forecast(city, period) ──► WeatherService (services/weather_service.py)
                                                   └──► WEATHER_DATA (4×12 mock seasonal table)
Cross-Cutting: config.py (Settings) · models.py (schemas/traces) · logging_utils.py (redacted JSON)
```

### Major Components & Responsibilities

| Layer | File(s) | Key Symbols | Responsibility |
|---|---|---|---|
| **Entry Points** | `src/tripmate/cli.py`, `src/tripmate/app.py` | `main()`, `format_trace()`, `_get_cached_orchestrator()` | Parses CLI flags or renders Streamlit chat UI, invokes `orchestrator.run()`, and displays answers + traces. |
| **Orchestration** | `src/tripmate/agent/orchestrator.py`, `src/tripmate/agent/prompts.py` | `TripMateOrchestrator`, `AgentState`, `create_orchestrator()`, `SYSTEM_PROMPT` | Validates input, compiles and runs the bounded LangGraph `StateGraph`, executes tools safely, classifies status, and builds `AgentResponse`. |
| **Tool Contracts** | `src/tripmate/tools/schemas.py`, `src/tripmate/tools/definitions.py` | `SearchDestinationGuideInput`, `GetWeatherForecastInput`, `export_tool_schemas()`, `build_tools()` | Defines Pydantic LLM schemas and wraps domain services into exact required signatures with timing, validation, and exception handling. |
| **Domain Services** | `src/tripmate/services/rag_service.py`, `src/tripmate/services/weather_service.py` | `RAGService`, `GoogleGenAIEmbedder`, `load_destination_chunks()`, `WeatherService`, `WEATHER_DATA` | Handles guide parsing/chunking/retrieval (RAG) and deterministic seasonal lookup + input normalization (Weather). |
| **Core & Infra** | `src/tripmate/config.py`, `src/tripmate/models.py`, `src/tripmate/logging_utils.py` | `Settings`, `load_settings()`, `DestinationChunk`, `TraceStep`, `AgentResponse`, `StructuredLogger`, `redact_secrets()` | Environment config validation, typed data contracts, and `run_id`-correlated redacted JSON event logging. |

---

## 4. Application Workflow (Query to Final Response)

1. **Startup Initialization (`create_orchestrator`):** `load_settings()` reads `.env`/environment variables; `validate_live_credentials()` fails fast if API keys are missing; `RAGService.build_index()` parses the 4 city files into 20 `DestinationChunk` items, embeds them once via `gemini-embedding-001`, and upserts them into an ephemeral ChromaDB collection (`hnsw:space: cosine`).
2. **Pre-Graph Input Guard (`TripMateOrchestrator.run`):** Assigns a short `run_id` via `contextvars` and strips control characters. Empty/whitespace input returns `AgentResponse(status="validation_error")` immediately without calling the LLM.
3. **Planning (`_agent_node`):** Prepends `SYSTEM_PROMPT` to `state["messages"]` and invokes the bound Gemini chat model (`_model_with_tools`). Records a `decision` `TraceStep` and emits an `agent_decision` JSON log.
4. **Conditional Routing (`_route_after_agent`):**
   - **No tool calls:** Routes to `END` (used for direct synthesis, `[CLARIFICATION]`, or `[OUT_OF_SCOPE]`).
   - **Tool calls within `max_tool_iterations` (default `5`):** Routes to `_tools_node`.
   - **Iteration limit exceeded:** Routes to `_limit_fallback_node` (`status="error"`).
5. **Safe Tool Execution (`_tools_node`):** Validates tool names and argument dicts, executes `tool.invoke(raw_args)` inside `try/except`, records `tool_call` / `tool_result` (or `error`) `TraceStep` entries, and appends `ToolMessage` payloads back into `AgentState` before looping back to `_agent_node`.
6. **Final Synthesis & Status Tagging:** When `_agent_node` produces a final text answer with no tool calls, `_classify_and_clean_answer()` strips `[OUT_OF_SCOPE]` or `[CLARIFICATION]` tags (when `tools_called` is empty) to set `AgentStatus`, appends a `final_response` `TraceStep`, and returns `AgentResponse`.

---

## 5. Agent Implementation

### Orchestration (`src/tripmate/agent/orchestrator.py`)
`TripMateOrchestrator` builds a 3-node LangGraph `StateGraph(AgentState)` (`agent`, `tools`, `limit_fallback`) tracking `messages` (via `add_messages`), `iterations`, `trace_steps`, `tools_called`, and `loop_limit_hit`. Execution is double-bounded by `max_tool_iterations` (default `5`) and LangGraph's `recursion_limit` (`2 * max_tool_iterations + 2`).

### Tool Definitions & Schemas (`src/tripmate/tools/`)
- **`search_destination_guide(query: str) -> List[str]`:** Backed by `SearchDestinationGuideInput`. Description explicitly scopes the tool to the 4 supported cities and 5 guide sections, instructing the LLM *not* to use it for weather forecasts.
- **`get_weather_forecast(city: str, date_or_month: str) -> dict`:** Backed by `GetWeatherForecastInput`. Description explains accepted city and date/month formats, the Celsius `temp_range_c` output, and instructs combining it with `search_destination_guide` for packing advice.
- Both wrappers in `build_tools()` catch validation and runtime errors so tools return structured error strings/dicts (`DATA_UNAVAILABLE`) rather than crashing the graph.

### Dynamic Tool Selection & Chained Execution
- **Single-tool:** Customs/visa/safety/best-time queries trigger only `search_destination_guide`; weather/temperature queries trigger only `get_weather_forecast`.
- **Multi-tool & Chained:** For packing queries (e.g., *"What should I pack for Bangkok in July?"*), the model invokes both tools in one turn and synthesizes a unified answer. For discovery-dependent queries (e.g., *"Where can I go to see cherry blossoms, and what is the weather like there in April?"* from `examples/test_queries.md`), the `agent -> tools -> agent` loop allows the model to call `search_destination_guide` first, identify Tokyo from the retrieved chunk, and then call `get_weather_forecast("Tokyo", "April")` on the next iteration.

### Out-of-Scope, Ambiguous & Error Handling
`SYSTEM_PROMPT` (`src/tripmate/agent/prompts.py`) instructs the model to call **no tools** and prefix replies with:
- `[OUT_OF_SCOPE]` for transactional or unrelated requests (flight/hotel booking, payments, code generation) or unsupported destinations.
- `[CLARIFICATION]` when required slots are missing (e.g., *"What should I pack?"*), prompting for city and travel period instead of guessing.
- For visa/safety and weather responses, the prompt enforces non-authoritative disclaimers matching the dataset's disclaimer.

---

## 6. Technology Stack

| Component | Technology / Version (`pyproject.toml`) | Role in TripMate |
|---|---|---|
| **Language & Packaging** | Python `>=3.10` (verified on `3.13.12`), `uv`, `hatchling` | Runtime, dependency lockfile (`uv.lock`), and CLI entry point (`tripmate`). |
| **Agent Framework** | `langgraph>=0.3.0`, `langchain-core>=0.3.0` | Explicit `StateGraph` orchestration, `StructuredTool` binding, and `ToolMessage` loop. |
| **LLM & Embeddings** | `langchain-google-genai>=2.0.0` (`gemini-3.5-flash-lite` + `gemini-embedding-001`) | Chat reasoning/tool calling (`ChatGoogleGenerativeAI`) and dense text embeddings (`GoogleGenerativeAIEmbeddings`). |
| **Vector Store & RAG** | `chromadb>=1.0.0` (`EphemeralClient`, `hnsw:space: cosine`) | In-memory cosine similarity index over 20 section-level `DestinationChunk` documents. |
| **Weather Integration** | Deterministic local lookup (`WEATHER_DATA` in `weather_service.py`) | Option B 4-city × 12-month seasonal table with regex/calendar date normalization. |
| **Validation & Config** | `pydantic>=2.0.0`, `python-dotenv>=1.0.0` | Tool argument schemas (`BaseModel`) and `.env`/environment-driven `Settings`. |
| **UI & Testing** | `streamlit>=1.65.0`, `pytest>=8.0.0` | Interactive chat UI with trace viewer; offline (`not live`) and live (`live`) test suites. |

---

## 7. Technical Decisions (Why This Approach)

1. **Single-Agent LangGraph Loop over Multi-Agent or Raw Prompts:** Gives explicit state transitions (`agent -> tools -> agent`), a strict `max_tool_iterations` loop guard, and fine-grained `TraceStep` capture without unnecessary multi-agent latency or coordination complexity.
2. **Google Gemini (`gemini-3.5-flash-lite` + `gemini-embedding-001`):** Provides fast, low-latency tool calling and embeddings under a single `GOOGLE_API_KEY` (`gemini-3.5-flash-lite` was adopted after `gemini-2.5-flash` returned `404 NOT_FOUND` for new API keys, per `README.md`).
3. **Section-Level Chunking + Metadata Disclaimer Separation:** Each guide is ~1.8 KB with 5 uniform uppercase sections, so 1 section = 1 chunk (`20` total) keeps topics self-contained. Moving the repeated `Note:` disclaimer into ChromaDB metadata prevents identical disclaimer sentences from diluting cosine similarity across all 4 cities.
4. **Retrieval-Layer Unlisted-City Guard (`_mentions_unsupported_destination`):** In a small 20-chunk dense vector store, *"Cairo visa rules"* can still match *"Tokyo visa rules"* above `min_score`. Checking for unlisted city/place tokens ensures unsupported destinations return `[]` rather than misleading wrong-city chunks.
5. **Deterministic Weather Lookup (Option B):** Avoids third-party API flakiness while keeping focus on agentic routing, date/city normalization, and consistent error contracts (`WeatherSuccess` / `WeatherError`).
6. **Thin Tool Wrappers & Protocol-Based Embedder:** Decoupling `RAGService` (via the `Embedder` protocol) and `WeatherService` from LangChain allows 111 deterministic unit tests to run completely offline with `FakeEmbedder` while reserving live API calls for targeted routing/integration tests.

---

## 8. Testing and Validation

### Three-Tier Testing Strategy
1. **Tier 1 — Unit & UI Guard Tests (Offline, Deterministic):**
   - `tests/test_config_and_logging.py`: Env parsing, invalid bounds validation, credential checks, and JSON secret redaction.
   - `tests/test_rag_tool.py`: Uses `FakeEmbedder` (`tests/conftest.py`) to verify 20-chunk parsing, `README.txt` exclusion, disclaimer separation, one-time idempotent indexing, section retrieval, unlisted-city `[]` guard, blank input rejection, and embedder failure propagation.
   - `tests/test_weather_tool.py`: Verifies all `48` city×month entries, city/date normalization, and all 4 error codes.
   - `tests/test_tool_wrappers.py`: Verifies exact tool signatures (`List[str]`, `dict`), schema export, `run_id` logging, and exception safety.
   - `tests/test_streamlit_app.py` (offline cases): Verifies startup error display, whitespace `validation_error` warning, and conversation clearing via `streamlit.testing.v1.AppTest`.
2. **Tier 2 — Tool-Selection / Routing Tests (`tests/test_tool_selection.py`):**
   - 1 offline pre-LLM whitespace rejection test (`_UnusedModel`) + 7 `@pytest.mark.live` tests verifying single-tool RAG, single-tool weather, multi-tool packing, out-of-scope refusal, clarification, and unsupported city handling.
3. **Tier 3 — End-to-End Integration Tests (`tests/test_integration.py` + `tests/test_streamlit_app.py`):**
   - 4 `@pytest.mark.live` tests covering live `gemini-embedding-001` calibration, full Reykjavik December packing flow + secret-free JSON logs, graceful partial failure when `WeatherService` raises an exception mid-turn, and live Streamlit UI execution.

### Observed Test Results
- **Verified in this session:** Running `uv run pytest -m "not live" -v` passed **111 / 111 offline tests in 8.12s** (`11 deselected`).
- **Live suite (`pytest -m live`):** Contains **11 tests** (not executed in this session to avoid live API usage; sample live outputs and traces are recorded in `examples/sample_traces.md`).

---

## 9. Current Limitations

- **Small Static Knowledge Base:** Covers only 4 cities (`Bangkok`, `Barcelona`, `Reykjavik`, `Tokyo`) with simplified, non-authoritative reference text rather than live visa or government advisories.
- **Mock Seasonal Weather:** `get_weather_forecast` returns monthly seasonal averages from `WEATHER_DATA` rather than real-time daily meteorological forecasts.
- **Single-Turn Agent Execution:** `TripMateOrchestrator.run()` handles each query independently; the Streamlit UI stores display history in `st.session_state.messages`, but prior turns are not passed into `AgentState` for follow-up pronoun resolution.
- **Ephemeral In-Memory Vector Index:** `chromadb.EphemeralClient()` re-embeds all 20 chunks once at process startup, adding brief startup embedding latency on each new CLI invocation.
- **Heuristic Unlisted-City Guard:** `_mentions_unsupported_destination()` uses a curated stopword/city list plus capitalization heuristics, which could treat an unexpected capitalized non-place word (outside `_NON_CITY_CAPITALIZED_WORDS`) as an unsupported destination.

---

## 10. Future Improvements (Production Roadmap)

*(None of the items below are currently implemented; they represent next steps for production scale.)*

1. **Live Weather API with Fallback:** Integrate a free/keyless API like **Open-Meteo** for near-term dates while keeping `WeatherService`'s seasonal table as a fallback for distant dates or API timeouts.
2. **Persistent / Managed Vector Store & Hybrid Search:** Replace `EphemeralClient` with persistent ChromaDB (using content-hash checks to skip unchanged files) or a managed store (`pgvector`, Qdrant), adding metadata filtering (`city`, `section`) and hybrid BM25 + dense retrieval to scale cleanly to hundreds of cities without needing capitalization heuristics.
3. **Multi-Turn Conversation Memory:** Thread `AgentState` messages per session ID using LangGraph checkpointers so users can ask natural follow-ups (e.g., *"What about in December instead?"*).
4. **Caching & Cost/Latency Optimization:** Add TTL caching for weather lookups by `(normalized_city, normalized_period)` and semantic/query caching for frequent RAG queries, alongside prompt caching and model tiering (lightweight models for routing, larger models only for complex multi-day itineraries).
5. **Dynamic Tool Discovery:** If the tool catalog grows beyond a few tools, embed tool descriptions and bind only the top-$k$ relevant schemas per query to keep tool-selection latency and prompt token costs low.

---

## Loom Presentation Live Demo Checklist (5–8 Minutes)

Use this flow (backed by `examples/test_queries.md` and `presentation_outline.md`) during your live walkthrough:
1. **CLI `--verbose` Trace Demo (or Streamlit Verbose Mode):**
   - **Single-Tool (RAG):** `"What are the local customs I should know before visiting Tokyo?"` → point out `tools_called=['search_destination_guide']` and `[City: Tokyo, Japan | Section: LOCAL CUSTOMS]`.
   - **Single-Tool (Weather):** `"What is the weather like in Reykjavik in January?"` → point out `get_weather_forecast`, `-3°C to 3°C`, and seasonal-average note.
   - **Multi-Tool (Packing):** `"What should I pack for Bangkok in July?"` → show both tools invoked and weather (`25°C–33°C`, monsoon) woven into breathable/rain/temple packing advice.
   - **Out-of-Scope & Ambiguous:** `"Can you book my flight to Tokyo next Friday?"` (`tools_called=[]`, `status="out_of_scope"`) and `"What should I pack?"` (`status="clarification"`).
2. **Code Walkthrough Highlights:** Briefly open `tools/schemas.py` (Pydantic contracts), `tools/definitions.py` (thin logged wrappers), `agent/orchestrator.py` (`_build_graph`, `_route_after_agent`, `_tools_node`), and `services/rag_service.py` (disclaimer metadata separation & unlisted-city guard).
3. **Validation Proof:** Mention/run `uv run pytest -m "not live"` (**111 passed**) and explain the 11 `@pytest.mark.live` routing/integration tests.
