"""Shared pytest configuration and fixtures for TripMate."""

from __future__ import annotations

import hashlib
import math
import re

import pytest

from tripmate.config import Settings, load_settings, validate_live_credentials


class FakeEmbedder:
    """Deterministic L2-normalized entity-aware bag-of-words embedder for offline tests."""

    _ENTITY_TOKENS = frozenset(
        {"bangkok", "barcelona", "reykjavik", "tokyo", "thailand", "spain", "iceland", "japan"}
    )

    def __init__(self, dims: int = 512) -> None:
        self.dims = dims
        self.doc_calls = 0
        self.query_calls = 0

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dims
        tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dims
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            weight = 2.0 if token in self._ENTITY_TOKENS else 1.0
            vec[idx] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls += 1
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return self._embed(text)


@pytest.fixture(autouse=True)
def _require_live_credentials_for_live_marker(request: pytest.FixtureRequest) -> None:
    """Fail with a clear message if a @pytest.mark.live test runs without valid credentials."""
    if request.node.get_closest_marker("live") is None:
        return
    try:
        settings = load_settings()
        validate_live_credentials(settings)
    except ValueError as exc:
        pytest.fail(
            f"Live test requires valid LLM/embedding credentials: {exc}",
            pytrace=False,
        )


@pytest.fixture
def live_settings() -> Settings:
    """Load and validate live Settings for @pytest.mark.live tests."""
    settings = load_settings()
    validate_live_credentials(settings)
    return settings


@pytest.fixture(scope="session")
def live_rag_service():
    """Build and cache one live RAGService index per pytest session to respect API rate limits."""
    from tripmate.services.rag_service import RAGService, build_embedder

    settings = load_settings()
    try:
        validate_live_credentials(settings)
    except ValueError as exc:
        pytest.fail(f"Live test requires valid credentials: {exc}", pytrace=False)

    embedder = build_embedder(settings)
    rag = RAGService(
        data_dir=settings.data_dir,
        embedder=embedder,
        top_k=settings.rag_top_k,
        min_score=settings.rag_min_score,
    )
    rag.build_index()
    return rag


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    """Provide a deterministic offline embedder instance."""
    return FakeEmbedder()
