"""Shared fixtures and test doubles."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import math
from types import SimpleNamespace

import pytest

from src.config import load_settings


# --------------------------------------------------------------------------- #
# Test doubles
# --------------------------------------------------------------------------- #
class FakeOpenAI:
    """Mimics `client.chat.completions.create(...)`. Pass a string, a dict, or an exception."""

    def __init__(self, reply):
        self.reply = reply
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.reply, Exception):
            raise self.reply
        content = json.dumps(self.reply) if isinstance(self.reply, dict) else self.reply
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class FakeEmbedder:
    """Deterministic hashing embedder (no model download). Counts how many texts it embedded."""

    model_name = "fake-hash-embedder"

    def __init__(self, dim: int = 64):
        self.dim = dim
        self.embedded = 0

    def encode(self, texts):
        self.embedded += len(texts)
        out = []
        for t in texts:
            vec = [0.0] * self.dim
            for word in t.lower().split():
                h = int(hashlib.md5(word.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class StubSearchTool:
    """Stands in for DuckDuckGo/Tavily so routing tests are deterministic and offline."""

    name = "stub"

    def __init__(self, results):
        self.results = results
        self.queries: list[str] = []

    def search(self, query, max_results):
        self.queries.append(query)
        return self.results[:max_results]


class TopicalStubSearchTool(StubSearchTool):
    """Returns results that actually discuss the query, like a real search engine would."""

    def __init__(self):
        super().__init__([])

    def search(self, query, max_results):
        self.queries.append(query)
        return [
            {
                "title": f"Result {i} for: {query[:40]}",
                "url": f"https://www.example{i}.com/article",
                "snippet": f"Coverage of {query.rstrip('?')} from source number {i}, with background and details.",
            }
            for i in range(1, max_results + 1)
        ]


GOOD_WEB_RESULTS = [
    {
        "title": "Example status update",
        "url": "https://status.example.com/incidents/123",
        "snippet": "The provider reported elevated error rates caused by a DNS resolution failure in one region.",
    },
    {
        "title": "Post-event summary",
        "url": "https://example.org/post-event-summary",
        "snippet": "Engineers traced the root cause to an automated configuration change that removed DNS records.",
    },
    {
        "title": "News coverage",
        "url": "https://news.example.net/cloud-outage",
        "snippet": "Services recovered after several hours once the configuration change was rolled back.",
    },
]


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def _have(*modules: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in modules)


requires_models = pytest.mark.skipif(
    not _have("sentence_transformers", "chromadb"), reason="sentence-transformers / chromadb not installed"
)
requires_chroma = pytest.mark.skipif(not _have("chromadb"), reason="chromadb not installed")


@pytest.fixture(scope="session")
def test_settings(tmp_path_factory):
    return dataclasses.replace(load_settings(), chroma_dir=tmp_path_factory.mktemp("chroma"))


@pytest.fixture(scope="session")
def real_retriever(test_settings):
    from src.retriever import BiEncoderRetriever

    retriever = BiEncoderRetriever(test_settings)
    retriever.index()
    return retriever


@pytest.fixture(scope="session")
def real_reranker(test_settings):
    from src.reranker import CrossEncoderReranker

    return CrossEncoderReranker(test_settings)
