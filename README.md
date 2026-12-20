# TripMate

**TripMate** is a natural-language travel planning AI assistant built around a dynamic **LangGraph** agentic core. Rather than using hardcoded keyword routing, TripMate reasons about each user query and dynamically decides whether to invoke destination guide retrieval (ChromaDB + Google Gemini embeddings), seasonal weather lookup, both tools together, or no tools (clarifications and out-of-scope refusals), emitting structured JSON logs and a visible step-by-step reasoning trace.

## Supported Destinations & Disclaimer

TripMate currently supports **4 destinations** backed by the local reference dataset:
- **Bangkok, Thailand**
- **Barcelona, Spain**
- **Reykjavik, Iceland**
- **Tokyo, Japan**

> **Non-authoritative reference disclaimer:** The destination guide dataset (`tripmate-destination-data/`) is a simplified reference dataset created for a technical assessment exercise. Visa/entry and safety notes are not authoritative, up-to-date legal, visa, or safety advice. Weather outputs represent typical seasonal averages (`mock_seasonal_table`), not live meteorological forecasts.

---

## Architecture

![TripMate System Architecture](docs/architecture.png)

<details>
<summary>Detailed Flow Diagram (Mermaid)</summary>

```mermaid
flowchart LR
    U["User / CLI (cli.py)"] -->|"query: str"| O["LangGraph Orchestrator (agent/orchestrator.py)"]
    O -->|"Validate input"| V{"Valid?"}
    V -- No --> ERR["validation_error + trace + log"]
    V -- Yes --> G["StateGraph: agent node"]
    G -->|"System prompt + messages + tool schemas"| LLM["Google Gemini Chat LLM (gemini-3.5-flash-lite)"]
    LLM -->|"tool_calls OR final answer"| C{"Has tool_calls?"}
    C -- No --> FIN["Extract answer + status + trace"]
    C -- Yes --> TN["Safe Tool Execution Node"]
    TN --> T1["search_destination_guide(query)"]
    TN --> T2["get_weather_forecast(city, date_or_month)"]
    T1 --> RAG["RAGService (services/rag_service.py)"]
    RAG --> EMB["Google Gemini Embeddings (gemini-embedding-001) + ChromaDB (cosine)"]
    DP["tripmate-destination-data/*.txt (gitignored)"] -->|"Startup ingest (20 chunks)"| RAG
    T2 --> WS["WeatherService (services/weather_service.py)"]
    WS --> TBL["4-City x 12-Month Mock Table"]
    TN -->|"ToolMessage results / structured errors"| G
    O -->|"Redacted JSON events"| LOG["Structured Logger (logging_utils.py)"]
    FIN --> OUT["AgentResponse (answer, tools_called, trace, status)"]
    ERR --> OUT
    OUT --> U
```

</details>

### Repository Layout

```text
tripmate/
├── .env.example
├── .gitignore
├── pyproject.toml
├── uv.lock
├── README.md
├── docs/
│   └── architecture.png
├── examples/
│   └── sample_traces.md
├── src/tripmate/
│   ├── config.py              # Env-driven Settings dataclass + validation
│   ├── logging_utils.py       # Redacted JSON event logger + run_id correlation
│   ├── models.py              # DestinationChunk, WeatherSuccess/Error, TraceStep, AgentResponse
│   ├── services/
│   │   ├── rag_service.py     # Guide parser (20 chunks), GoogleGenAIEmbedder, ChromaDB cosine index
│   │   └── weather_service.py # Deterministic 4x12 seasonal lookup + city/period normalization
│   ├── tools/
│   │   ├── schemas.py         # Canonical tool descriptions, Pydantic input schemas, schema export
│   │   └── definitions.py     # Thin validated/logged tool wrappers matching exact signatures
│   ├── agent/
│   │   ├── prompts.py         # Concise system prompt (grounding, scope, disclaimers, multi-tool)
│   │   └── orchestrator.py    # Bounded LangGraph StateGraph + trace assembly
│   ├── cli.py                 # Minimal CLI (--query, --verbose, interactive single-turn loop)
│   └── app.py                 # Streamlit chat UI (--verbose trace toggle, example queries)
└── tests/
    ├── conftest.py
    ├── test_config_and_logging.py
    ├── test_rag_tool.py
    ├── test_weather_tool.py
    ├── test_tool_wrappers.py
    ├── test_tool_selection.py
    ├── test_integration.py
    └── test_streamlit_app.py
```

---

## Setup & Run Instructions

### 1. Prerequisites
- Python **3.10+** (verified on Python **3.13**)
- [`uv`](https://docs.astral.sh/uv/) package manager
- A Google Gemini API key (`GOOGLE_API_KEY` or `GEMINI_API_KEY`)
- The local `tripmate-destination-data/` folder containing `bangkok.txt`, `barcelona.txt`, `reykjavik.txt`, `tokyo.txt`, and `README.txt`

> **Dataset note (`tripmate-destination-data/`):** Per repository policy, `tripmate-destination-data/` remains gitignored and is not committed to GitHub. Obtain the data pack from the provided assessment package / separate reviewer delivery channel and place it at `./tripmate-destination-data/` (or set `TRIPMATE_DATA_DIR` to its path).

### 2. Install Dependencies
```bash
uv sync
```

### 3. Configure Environment
```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=<your-key>
```

Key environment variables (all documented in `.env.example`):
- `LLM_PROVIDER=google_genai`, `LLM_MODEL=gemini-3.5-flash-lite`
- `EMBEDDING_PROVIDER=google_genai`, `EMBEDDING_MODEL=gemini-embedding-001`
- `GOOGLE_API_KEY` (or `GEMINI_API_KEY` / `LLM_API_KEY`)
- `TRIPMATE_DATA_DIR=tripmate-destination-data`
- `TRIPMATE_RAG_TOP_K=3`, `TRIPMATE_RAG_MIN_SCORE=0.35`
- `TRIPMATE_MAX_TOOL_ITERATIONS=5`, `TRIPMATE_TIMEOUT_SECONDS=15`, `TRIPMATE_LOG_LEVEL=INFO`

### 4. Run the CLI or Streamlit UI
Single CLI query with visible reasoning trace:
```bash
uv run tripmate --query "What should I pack for Bangkok in July?" --verbose
```

Interactive CLI single-turn mode:
```bash
uv run tripmate
```

Streamlit web interface:
```bash
uv run streamlit run src/tripmate/app.py
```

### 5. Run the Automated Tests
Offline deterministic unit tests (no API key or network needed):
```bash
uv run pytest -m "not live"
```

Live LLM routing, live embedding retrieval, and end-to-end integration tests:
```bash
uv run pytest -m live
```

> **Live test note:** Running `pytest -m live` requires a valid `GOOGLE_API_KEY` (or `GEMINI_API_KEY`), calls live Google Gemini chat and embedding APIs (incurring small API usage/latency), and tests a real LLM whose prose phrasing can vary slightly across runs. If credentials are missing, `pytest -m live` fails cleanly with an actionable configuration message.

---

## LLM Tool Schemas

Exact schemas exported via `tripmate.tools.schemas.export_tool_schemas()` and bound to the LangGraph model:

```json
[
  {
    "name": "search_destination_guide",
    "description": "Search TripMate's destination knowledge base for non-authoritative reference guidance on supported cities: Bangkok (Thailand), Barcelona (Spain), Reykjavik (Iceland), and Tokyo (Japan). Covers 5 topics: visa & entry, best time to visit, local customs, packing tips, and safety & health. Use for destination knowledge and packing guidance, NOT for weather forecasts.",
    "parameters": {
      "description": "Input schema for search_destination_guide.",
      "properties": {
        "query": {
          "description": "Natural-language topic or question including the city name when known (e.g., 'Tokyo local customs' or 'Reykjavik packing tips').",
          "title": "Query",
          "type": "string"
        }
      },
      "required": ["query"],
      "title": "SearchDestinationGuideInput",
      "type": "object"
    }
  },
  {
    "name": "get_weather_forecast",
    "description": "Get typical seasonal weather conditions and Celsius temperature range (temp_range_c) for a supported destination (Bangkok, Barcelona, Reykjavik, Tokyo) and a travel month or date (e.g., 'January', 'Jul', '07', '2026-07-15', 'July 15'). Use for weather, climate, or temperature questions, and combine with search_destination_guide when answering packing advice queries.",
    "parameters": {
      "description": "Input schema for get_weather_forecast.",
      "properties": {
        "city": {
          "description": "Destination city name (e.g., 'Bangkok', 'Barcelona', 'Reykjavik', 'Tokyo').",
          "title": "City",
          "type": "string"
        },
        "date_or_month": {
          "description": "Travel month name, abbreviation, month number, or date (e.g., 'July', 'jan', '07', '2026-07-15', or 'July 15').",
          "title": "Date Or Month",
          "type": "string"
        }
      },
      "required": ["city", "date_or_month"],
      "title": "GetWeatherForecastInput",
      "type": "object"
    }
  }
]
```

---

## Example Trace Runs

Full captured traces (including ambiguous and unsupported-city edge cases) are saved in [examples/sample_traces.md](examples/sample_traces.md). Below are four representative runs:

### 1. Single-Tool (RAG Only)
- **Input:** `"What are the local customs I should know before visiting Tokyo?"`
- **Tools Called:** `["search_destination_guide"]` (`{"query": "Tokyo local customs"}`)
- **Output Summary:** Summarizes bowing, tipping not being customary, quiet train etiquette, removing shoes indoors, and orderly queuing—grounded in `[City: Tokyo, Japan | Section: LOCAL CUSTOMS]`.

### 2. Single-Tool (Weather Only)
- **Input:** `"What is the weather like in Reykjavik in January?"`
- **Tools Called:** `["get_weather_forecast"]` (`{"city": "Reykjavik", "date_or_month": "January"}`)
- **Output Summary:** Reports cold, overcast conditions with short daylight, occasional snow, strong winds, and `-3°C to 3°C`, labeled as typical seasonal averages.

### 3. Multi-Tool Packing Advice (RAG + Weather)
- **Input:** `"What should I pack for Bangkok in July?"`
- **Tools Called:** `["search_destination_guide", "get_weather_forecast"]`
- **Output Summary:** Combines July's `25°C–33°C` monsoon conditions with Bangkok's guide recommendations (lightweight breathable fabrics, compact umbrella/rain jacket for afternoon showers, modest temple cover-ups and easy-to-remove shoes).

### 4. Out-of-Scope Request (No Tool)
- **Input:** `"Can you book my flight to Tokyo next Friday?"`
- **Tools Called:** `[]` (`status="out_of_scope"`)
- **Output Summary:** Clearly declines booking flights, processing payments, or making reservations without fabricating tool calls, and restates TripMate's informational travel planning scope.

---

## Design Decisions & Assumptions

1. **LangGraph single-agent loop:** Chosen for explicit state transitions (`agent` → `tools` → `agent` / `limit_fallback`), bounded `max_tool_iterations`, and clean trace collection without multi-agent overhead.
2. **Google Gemini (`gemini-3.5-flash-lite` + `gemini-embedding-001`):** `gemini-3.5-flash-lite` was selected after `gemini-2.5-flash` returned `404 NOT_FOUND` for new API users. Both chat and embeddings share `GOOGLE_API_KEY`.
3. **Section-level chunking + disclaimer separation:** Each of the 4 guides (~1.8 KB) has 5 clear uppercase sections, producing **20 self-contained chunks** (`[City: <City>, <Country> | Section: <SECTION>]`). The repeated `Note:` disclaimer is stored in chunk metadata rather than embedded so it does not dilute cosine similarity across cities; `README.txt` is excluded.
4. **ChromaDB cosine store + unlisted-city retrieval guard:** Document embeddings are generated once at startup (`build_index()`) and upserted into an ephemeral ChromaDB collection with `hnsw:space: cosine`. Because a tiny 20-chunk index can score `"Cairo visa rules"` close to `"Tokyo visa rules"`, `RAGService` includes a retrieval-layer unlisted-destination check so unsupported cities return `[]` rather than wrong-city chunks.
5. **Deterministic Option B weather table:** Covers all 4 cities × 12 months in Celsius (`temp_range_c`) with input normalization (`"Tokyo, Japan"`, `"jan"`, `"07"`, `"2026-07-15"`, `"July 15"`) and explicit error codes (`INVALID_INPUT`, `UNSUPPORTED_CITY`, `INVALID_PERIOD`, `DATA_UNAVAILABLE`).
6. **Strict grounding & live-only agent tests:** The system prompt prohibits fabricating facts beyond tool outputs and requires non-authoritative disclaimers for visa/safety topics. Offline unit tests inject a deterministic fake embedder for RAG and test weather/config/logging/tool wrappers; all routing and integration tests run against the live Gemini APIs.

---

## Known Limitations & Future Improvements

- **Simplified static dataset:** Only 4 destinations are indexed, and visa/safety entries are simplified reference text rather than live official advisories.
- **Mock seasonal weather:** `get_weather_forecast` returns monthly seasonal averages rather than real-time daily forecasts (could be upgraded to Open-Meteo with a fallback to the seasonal table).
- **Single-turn CLI:** Each query runs independently without cross-turn conversation memory.
- **Ephemeral vector index:** Embeddings are computed once per process startup (~20 small texts); persisting ChromaDB to disk with a content hash check would eliminate startup embedding latency across CLI runs.

---

## Scalability Discussion

1. **Growing from 4 cities to hundreds of cities:**
   Move from an ephemeral in-process ChromaDB collection to a persistent or managed vector store (hosted ChromaDB, `pgvector`, or Qdrant) with HNSW indexing, metadata filtering on `city`/`country`/`section`, incremental content-hash ingestion pipelines (re-embedding only modified files), and hybrid BM25 + dense retrieval to keep city-name precision high as the corpus grows.
2. **Avoiding redundant tool/LLM calls:**
   Introduce a deterministic TTL cache for `get_weather_forecast` keyed by `(normalized_city, normalized_period)` and a query/semantic cache for frequent RAG lookups and common travel questions, alongside short-lived session memoization when multi-turn memory is added.
3. **Reducing LLM API costs at higher volume:**
   Use model tiering (fast/cheap flash-lite models for routing and simple single-tool synthesis, larger models only for complex multi-step itineraries), cap `top_k` and chunk sizes to keep prompt tokens tight, and leverage provider prompt caching for the static system prompt and tool definitions.
4. **Keeping tool-selection latency low as tools grow:**
   Keep tool schemas concise and non-overlapping, apply dynamic tool retrieval (embedding tool descriptions and binding only the top-k relevant tools per query instead of dozens of schemas), execute independent tool calls concurrently in the `tools` node, and enforce strict per-tool and per-model timeouts.
