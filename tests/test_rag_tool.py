"""Offline unit tests for destination guide ingestion and ChromaDB RAG retrieval."""

from __future__ import annotations

from pathlib import Path

import pytest

from tripmate.services.rag_service import (
    EXPECTED_SECTIONS,
    RAGEmbeddingError,
    RAGService,
    load_destination_chunks,
)

DATA_DIR = Path("tripmate-destination-data")


def test_load_destination_chunks_excludes_readme_and_parses_20_chunks() -> None:
    chunks = load_destination_chunks(DATA_DIR)
    assert len(chunks) == 20

    cities = {chunk.city for chunk in chunks}
    assert cities == {"Bangkok", "Barcelona", "Reykjavik", "Tokyo"}

    source_files = {chunk.source_file.lower() for chunk in chunks}
    assert "readme.txt" not in source_files
    assert source_files == {"bangkok.txt", "barcelona.txt", "reykjavik.txt", "tokyo.txt"}

    for chunk in chunks:
        assert chunk.section in EXPECTED_SECTIONS
        assert chunk.chunk_id.startswith(chunk.city.lower() + "::")
        assert chunk.disclaimer.startswith("Note:")
        # Disclaimer must be stored separately and not embedded in chunk text.
        assert "technical assessment exercise" not in chunk.content
        assert "technical assessment exercise" not in chunk.to_embedding_text()
        assert f"[City: {chunk.city}, {chunk.country} | Section: {chunk.section}]" in (
            chunk.to_attributed_text()
        )


def test_missing_or_empty_data_dir_raises_clear_error(tmp_path: Path, fake_embedder) -> None:
    missing_dir = tmp_path / "does-not-exist"
    service = RAGService(data_dir=missing_dir, embedder=fake_embedder)
    with pytest.raises(FileNotFoundError, match="Destination data directory not found"):
        service.build_index()

    empty_dir = tmp_path / "empty-guides"
    empty_dir.mkdir()
    (empty_dir / "README.txt").write_text("Only readme here", encoding="utf-8")
    empty_service = RAGService(data_dir=empty_dir, embedder=fake_embedder)
    with pytest.raises(ValueError, match="No destination guide"):
        empty_service.build_index()


def test_build_index_is_one_time_and_idempotent(fake_embedder) -> None:
    service = RAGService(
        data_dir=DATA_DIR,
        embedder=fake_embedder,
        top_k=3,
        min_score=0.15,
    )
    count = service.build_index()
    assert count == 20
    assert service.is_indexed is True
    assert fake_embedder.doc_calls == 1

    # Subsequent searches must not re-embed the 20 document chunks.
    service.search("Tokyo local customs")
    service.search("Bangkok packing tips")
    assert fake_embedder.doc_calls == 1
    assert fake_embedder.query_calls == 2

    # Idempotent upsert keeps total chunk count at 20.
    assert service.build_index() == 20
    assert service._collection.count() == 20


@pytest.mark.parametrize(
    ("query", "expected_city", "expected_section"),
    [
        ("Tokyo visa entry requirements", "Tokyo, Japan", "VISA & ENTRY"),
        ("Tokyo local customs bowing tipping", "Tokyo, Japan", "LOCAL CUSTOMS"),
        ("Bangkok best time to visit rainy season", "Bangkok, Thailand", "BEST TIME TO VISIT"),
        ("Barcelona packing tips comfortable walking shoes", "Barcelona, Spain", "PACKING TIPS"),
        ("Reykjavik safety health storms icy roads", "Reykjavik, Iceland", "SAFETY & HEALTH"),
    ],
)
def test_rag_retrieves_intended_city_and_section(
    fake_embedder,
    query: str,
    expected_city: str,
    expected_section: str,
) -> None:
    service = RAGService(
        data_dir=DATA_DIR,
        embedder=fake_embedder,
        top_k=2,
        min_score=0.15,
    )
    results = service.search(query)
    assert results
    assert f"[City: {expected_city} | Section: {expected_section}]" in results[0]


@pytest.mark.parametrize(
    "query",
    [
        "Cairo visa rules",
        "Sydney packing tips",
        "What are the visa rules for Cairo?",
        "visiting paris in spring",
    ],
)
def test_unlisted_city_returns_empty_list(fake_embedder, query: str) -> None:
    service = RAGService(
        data_dir=DATA_DIR,
        embedder=fake_embedder,
        top_k=3,
        min_score=0.15,
    )
    assert service.search(query) == []


def test_below_threshold_query_returns_empty_list(fake_embedder) -> None:
    service = RAGService(
        data_dir=DATA_DIR,
        embedder=fake_embedder,
        top_k=3,
        min_score=0.85,
    )
    assert service.search("quantum astrophysics equations") == []


@pytest.mark.parametrize("bad_query", ["", "   ", "\n\t"])
def test_blank_query_raises_value_error(fake_embedder, bad_query: str) -> None:
    service = RAGService(data_dir=DATA_DIR, embedder=fake_embedder)
    with pytest.raises(ValueError, match="non-empty"):
        service.search(bad_query)


def test_embedder_failure_propagates_cleanly() -> None:
    class FailingEmbedder:
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise RAGEmbeddingError("Simulated embedding outage")

        def embed_query(self, text: str) -> list[float]:
            raise RAGEmbeddingError("Simulated query outage")

    service = RAGService(data_dir=DATA_DIR, embedder=FailingEmbedder())
    with pytest.raises(RAGEmbeddingError, match="Simulated embedding outage"):
        service.build_index()
