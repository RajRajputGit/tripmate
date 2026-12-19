"""Destination guide ingestion, provider embeddings, and ChromaDB retrieval."""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import chromadb
from chromadb.api import ClientAPI

from tripmate.config import Settings
from tripmate.models import DestinationChunk

EXPECTED_SECTIONS: tuple[str, ...] = (
    "VISA & ENTRY",
    "BEST TIME TO VISIT",
    "LOCAL CUSTOMS",
    "PACKING TIPS",
    "SAFETY & HEALTH",
)

_TITLE_PREFIX = "DESTINATION GUIDE:"
_DISCLAIMER_PREFIX = "Note:"

# Tokens that frequently appear capitalized in travel queries without naming a city.
_NON_CITY_CAPITALIZED_WORDS = {
    "i",
    "we",
    "you",
    "they",
    "what",
    "where",
    "when",
    "why",
    "how",
    "which",
    "who",
    "do",
    "does",
    "did",
    "can",
    "could",
    "should",
    "would",
    "will",
    "is",
    "are",
    "was",
    "were",
    "tell",
    "give",
    "list",
    "show",
    "explain",
    "please",
    "visiting",
    "visit",
    "travel",
    "trip",
    "pack",
    "packing",
    "visa",
    "entry",
    "weather",
    "climate",
    "temperature",
    "safety",
    "health",
    "customs",
    "tips",
    "best",
    "time",
    "eu",
    "uk",
    "us",
    "usa",
    "schengen",
    "american",
    "british",
    "canadian",
    "australian",
    "european",
    "asian",
    "buddhist",
    "northern",
    "lights",
    "sagrada",
    "familia",
    "las",
    "ramblas",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "jan",
    "feb",
    "mar",
    "apr",
    "jun",
    "jul",
    "aug",
    "sep",
    "sept",
    "oct",
    "nov",
    "dec",
    "spring",
    "summer",
    "autumn",
    "fall",
    "winter",
    "monsoon",
}

_COMMON_UNSUPPORTED_LOWER = {
    "cairo",
    "sydney",
    "paris",
    "london",
    "rome",
    "madrid",
    "lisbon",
    "berlin",
    "amsterdam",
    "dubai",
    "singapore",
    "seoul",
    "kyoto",
    "osaka",
    "bali",
    "phuket",
    "istanbul",
    "athens",
    "prague",
    "vienna",
    "zurich",
    "toronto",
    "vancouver",
    "chicago",
    "miami",
    "mexico",
    "brazil",
    "egypt",
    "australia",
    "france",
    "italy",
    "germany",
    "india",
    "china",
    "korea",
    "vietnam",
}


class RAGEmbeddingError(RuntimeError):
    """Raised when generating query or document embeddings fails."""


@runtime_checkable
class Embedder(Protocol):
    """Protocol for embedding providers (real API client or deterministic test fake)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document passages."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""


class GoogleGenAIEmbedder:
    """Google Gemini embedding adapter backed by langchain-google-genai."""

    def __init__(self, *, model: str, api_key: str, timeout_seconds: float = 15.0) -> None:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        self._client = GoogleGenerativeAIEmbeddings(
            model=model,
            api_key=api_key,
            request_options={"timeout": timeout_seconds},
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        try:
            return self._client.embed_documents(texts)
        except Exception as exc:
            raise RAGEmbeddingError(f"Failed to embed destination documents: {exc}") from exc

    def embed_query(self, text: str) -> list[float]:
        try:
            return self._client.embed_query(text)
        except Exception as exc:
            raise RAGEmbeddingError(f"Failed to embed search query: {exc}") from exc


def build_embedder(settings: Settings) -> Embedder:
    """Construct the configured embedding provider client."""
    if settings.embedding_provider != "google_genai":
        raise ValueError(
            f"Unsupported EMBEDDING_PROVIDER {settings.embedding_provider!r}. "
            "Expected 'google_genai'."
        )
    if not settings.embedding_api_key:
        raise ValueError("Missing EMBEDDING_API_KEY / GOOGLE_API_KEY for embeddings.")
    return GoogleGenAIEmbedder(
        model=settings.embedding_model,
        api_key=settings.embedding_api_key,
        timeout_seconds=settings.timeout_seconds,
    )


def _slugify(value: str) -> str:
    cleaned = value.lower().replace("&", "and")
    return re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")


def parse_destination_file(path: Path) -> list[DestinationChunk]:
    """Parse one destination guide .txt file into section-level DestinationChunk objects."""
    raw = path.read_text(encoding="utf-8")
    lines = [line.strip() for line in raw.splitlines()]
    non_empty = [line for line in lines if line]
    if not non_empty:
        raise ValueError(f"Destination guide {path.name!r} is empty.")

    title_line = non_empty[0]
    if not title_line.upper().startswith(_TITLE_PREFIX):
        raise ValueError(
            f"Destination guide {path.name!r} missing '{_TITLE_PREFIX}' header."
        )

    location_part = title_line[len(_TITLE_PREFIX) :].strip()
    if "," not in location_part:
        raise ValueError(
            f"Destination guide {path.name!r} header must include '<CITY>, <COUNTRY>'."
        )
    raw_city, raw_country = [part.strip() for part in location_part.split(",", maxsplit=1)]
    city = raw_city.title()
    country = raw_country.title()

    disclaimer = ""
    section_bodies: dict[str, list[str]] = {}
    current_section: str | None = None

    for line in non_empty[1:]:
        upper = line.upper()
        if upper in EXPECTED_SECTIONS:
            current_section = upper
            section_bodies.setdefault(current_section, [])
            continue
        if current_section is None and line.startswith(_DISCLAIMER_PREFIX):
            disclaimer = line
            continue
        if current_section is not None:
            section_bodies[current_section].append(line)

    missing_sections = [s for s in EXPECTED_SECTIONS if not section_bodies.get(s)]
    if missing_sections:
        raise ValueError(
            f"Destination guide {path.name!r} missing sections: {', '.join(missing_sections)}."
        )

    city_slug = _slugify(city)
    chunks: list[DestinationChunk] = []
    for section in EXPECTED_SECTIONS:
        content = " ".join(section_bodies[section]).strip()
        chunks.append(
            DestinationChunk(
                chunk_id=f"{city_slug}::{_slugify(section)}",
                city=city,
                country=country,
                section=section,
                content=content,
                source_file=path.name,
                disclaimer=disclaimer,
            )
        )
    return chunks


def load_destination_chunks(data_dir: Path) -> list[DestinationChunk]:
    """Discover and parse all city guides in data_dir, excluding README.txt."""
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(
            f"Destination data directory not found: {data_dir}. "
            "Check TRIPMATE_DATA_DIR and ensure the local destination guides are present."
        )

    guide_files = sorted(
        path
        for path in data_dir.glob("*.txt")
        if path.is_file() and path.name.lower() != "readme.txt"
    )
    if not guide_files:
        raise ValueError(
            f"No destination guide .txt files found in {data_dir} (excluding README.txt)."
        )

    chunks: list[DestinationChunk] = []
    for guide_path in guide_files:
        chunks.extend(parse_destination_file(guide_path))
    return chunks


def _mentions_unsupported_destination(
    query: str,
    known_cities: set[str],
    known_countries: set[str],
) -> bool:
    """Detect explicit mentions of unlisted destinations so dense RAG returns [] cleanly."""
    lowered = query.lower()
    words = re.findall(r"[a-zA-Z]+", query)
    lower_words = {w.lower() for w in words}

    # If the query references any supported city or country, allow vector search.
    if lower_words & known_cities or lower_words & known_countries:
        return False

    if lower_words & _COMMON_UNSUPPORTED_LOWER:
        return True

    # Detect capitalized place-like tokens not in known travel/stopword terms.
    for idx, token in enumerate(words):
        low = token.lower()
        if low in _NON_CITY_CAPITALIZED_WORDS:
            continue
        if token[0].isupper() and len(token) >= 3:
            # Ignore sentence-initial capitalized non-place words already listed above;
            # any remaining capitalized word (e.g. "Cairo", "Sydney", "Zanzibar") is treated
            # as a named entity outside the supported 4-city pack.
            if idx >= 0:
                return True

    return False


class RAGService:
    """Manages ingestion, one-time ChromaDB indexing, and similarity retrieval."""

    def __init__(
        self,
        *,
        data_dir: Path,
        embedder: Embedder,
        top_k: int = 3,
        min_score: float = 0.35,
        chroma_client: ClientAPI | None = None,
        collection_name: str | None = None,
    ) -> None:
        self._data_dir = data_dir
        self._embedder = embedder
        self._top_k = top_k
        self._min_score = min_score
        self._client: ClientAPI = chroma_client or chromadb.EphemeralClient()
        self._collection_name = collection_name or f"tripmate_guides_{uuid.uuid4().hex[:8]}"
        self._collection: Any = None
        self._chunks: list[DestinationChunk] = []
        self._known_cities: set[str] = set()
        self._known_countries: set[str] = set()
        self._indexed = False

    @property
    def chunks(self) -> list[DestinationChunk]:
        """Return loaded destination chunks."""
        return list(self._chunks)

    @property
    def is_indexed(self) -> bool:
        """Whether build_index() has populated the ChromaDB collection."""
        return self._indexed

    def build_index(self) -> int:
        """Load guides, compute embeddings once, and upsert into ChromaDB (cosine space)."""
        chunks = load_destination_chunks(self._data_dir)
        texts_to_embed = [chunk.to_embedding_text() for chunk in chunks]
        embeddings = self._embedder.embed_documents(texts_to_embed)
        if len(embeddings) != len(chunks):
            raise RAGEmbeddingError(
                f"Expected {len(chunks)} embeddings, received {len(embeddings)}."
            )

        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.to_attributed_text() for chunk in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    "city": chunk.city,
                    "country": chunk.country,
                    "section": chunk.section,
                    "source_file": chunk.source_file,
                    "disclaimer": chunk.disclaimer,
                }
                for chunk in chunks
            ],
        )

        self._chunks = chunks
        self._known_cities = {chunk.city.lower() for chunk in chunks}
        self._known_countries = {chunk.country.lower() for chunk in chunks}
        self._indexed = True
        return len(chunks)

    def search_with_scores(self, query: str) -> list[tuple[str, float]]:
        """Return (attributed_chunk, similarity_score) pairs above min_score."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if not self._indexed:
            self.build_index()

        cleaned_query = query.strip()
        if _mentions_unsupported_destination(
            cleaned_query,
            self._known_cities,
            self._known_countries,
        ):
            return []

        query_embedding = self._embedder.embed_query(cleaned_query)
        n_results = min(self._top_k, len(self._chunks))
        if n_results <= 0:
            return []

        raw = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "distances"],
        )
        docs = (raw.get("documents") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        scored: list[tuple[str, float]] = []
        for doc, distance in zip(docs, distances):
            similarity = 1.0 - float(distance)
            if similarity >= self._min_score:
                scored.append((doc, similarity))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: self._top_k]

    def search(self, query: str) -> list[str]:
        """Return top-k attributed destination guide chunks matching the query."""
        return [doc for doc, _ in self.search_with_scores(query)]
