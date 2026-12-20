# TripMate Natural-Language Test Queries

Use these 7 natural-language queries to test TripMate end-to-end via the CLI (`uv run tripmate --query "..." --verbose`) or the Streamlit UI (`uv run streamlit run src/tripmate/app.py`).

| # | Scenario | Natural Query | Expected Tools | Expected Outcome |
|---|---|---|---|---|
| 1 | **Single-Tool (RAG: Customs)** | `I'm visiting Tokyo for the first time—what local customs or etiquette should I be careful to follow?` | `search_destination_guide` | Grounded summary covering bowing, no tipping, quiet train etiquette, removing shoes indoors, and queuing (`status: ok`). |
| 2 | **Single-Tool (RAG: Visa & Safety)** | `Do US travelers need a visa for Barcelona, and is there anything to watch out for safety-wise?` | `search_destination_guide` | Schengen 90/180-day visa-free note, pickpocketing/bag-snatching warning, safe tap water, plus non-authoritative disclaimer (`status: ok`). |
| 3 | **Single-Tool (Weather)** | `What kind of weather should I expect in Reykjavik in mid-January?` | `get_weather_forecast` | Cold/overcast/snow/strong winds, `-3°C to 3°C`, labeled as typical seasonal averages (`status: ok`). |
| 4 | **Multi-Tool (Packing + Weather)** | `I'm flying to Bangkok in July—what should I pack for the weather and local culture?` | `search_destination_guide`, `get_weather_forecast` | Combines July monsoon conditions (`25°C–33°C`, afternoon showers) with breathable clothing, rain gear, and modest temple attire (`status: ok`). |
| 5 | **Multi-Tool (Chained Discovery)** | `Where can I go to see cherry blossoms, and what is the weather like there in April?` | `search_destination_guide`, `get_weather_forecast` | Identifies Tokyo from the destination guides, then fetches Tokyo's April weather (`10°C–19°C`, mild/pleasant with occasional showers) (`status: ok`). |
| 6 | **Ambiguous Query (Clarification)** | `Can you tell me what clothes I should pack for my trip?` | *(none)* | Asks a clarifying question for the destination city and travel month/date without guessing (`status: clarification`). |
| 7 | **Out-of-Scope Request** | `Can you book a round-trip flight and hotel in Tokyo for next month?` | *(none)* | Clearly declines booking/reservations without fabricating actions, and restates TripMate's informational scope (`status: out_of_scope`). |

---

## Quick CLI Test Commands

```bash
uv run tripmate --query "I'm visiting Tokyo for the first time—what local customs or etiquette should I be careful to follow?" --verbose
uv run tripmate --query "Do US travelers need a visa for Barcelona, and is there anything to watch out for safety-wise?" --verbose
uv run tripmate --query "What kind of weather should I expect in Reykjavik in mid-January?" --verbose
uv run tripmate --query "I'm flying to Bangkok in July—what should I pack for the weather and local culture?" --verbose
uv run tripmate --query "Where can I go to see cherry blossoms, and what is the weather like there in April?" --verbose
uv run tripmate --query "Can you tell me what clothes I should pack for my trip?" --verbose
uv run tripmate --query "Can you book a round-trip flight and hotel in Tokyo for next month?" --verbose
```
