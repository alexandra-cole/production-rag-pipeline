"""Vector-store idempotency (audit item 4) and chunking tests."""

from __future__ import annotations

import dataclasses
import shutil

from src.retriever import BiEncoderRetriever, chunk_markdown, load_corpus
from tests.conftest import FakeEmbedder, requires_chroma, requires_models


def test_chunk_ids_are_deterministic_and_carry_hashes(test_settings):
    a = load_corpus(test_settings.docs_dir)
    b = load_corpus(test_settings.docs_dir)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert len({c.chunk_id for c in a}) == len(a), "chunk IDs must be unique"
    assert all(len(c.metadata["content_hash"]) == 64 for c in a)


def test_chunker_keeps_heading_path_and_ignores_code_comments():
    md = "# Title\n\n## Section A\n\nalpha\n\n```bash\n# not a heading\nmake plan\n```\n\n## Section B\n\nbeta"
    chunks = chunk_markdown("x.md", md, size=900, overlap=100)
    assert [c.metadata["section"] for c in chunks] == ["Title > Section A", "Title > Section B"]
    assert "# not a heading" in chunks[0].text


def test_corpus_is_big_enough():
    from src.config import load_settings

    words = sum(len(p.read_text().split()) for p in load_settings().docs_dir.glob("*.md"))
    assert words >= 3500, f"docs/ should be 5-10 pages, found {words} words"


@requires_chroma
def test_reindex_on_restart_does_not_duplicate(tmp_path, test_settings):
    docs = tmp_path / "docs"
    shutil.copytree(test_settings.docs_dir, docs)
    settings = dataclasses.replace(test_settings, docs_dir=docs, chroma_dir=tmp_path / "chroma")

    emb = FakeEmbedder()
    first = BiEncoderRetriever(settings, embedder=emb).index()
    assert first.added == first.total_chunks > 0
    embedded_after_first = emb.embedded

    # Simulate an application restart: brand-new retriever + client on the same persistent dir
    second = BiEncoderRetriever(settings, embedder=emb).index()
    assert (second.added, second.updated, second.removed) == (0, 0, 0)
    assert second.total_chunks == first.total_chunks
    assert emb.embedded == embedded_after_first, "nothing should be re-embedded on restart"

    # Editing one doc re-embeds only the changed chunk(s)
    target = docs / "billing_policies.md"
    target.write_text(target.read_text().replace("72 hours", "96 hours"))
    third = BiEncoderRetriever(settings, embedder=emb).index()
    assert third.updated >= 1 and third.added == 0
    assert third.total_chunks == first.total_chunks

    # Deleting a doc removes its stale vectors
    (docs / "iam_access_policies.md").unlink()
    fourth = BiEncoderRetriever(settings, embedder=emb).index()
    assert fourth.removed > 0
    assert fourth.total_chunks == first.total_chunks - fourth.removed


@requires_models
def test_stage1_returns_k1_candidates(real_retriever, test_settings):
    cands = real_retriever.search("rollback procedure for a bad production deploy", k=test_settings.k1)
    assert len(cands) == test_settings.k1
    assert [c.rank for c in cands] == list(range(1, test_settings.k1 + 1))
    assert cands[0].distance <= cands[-1].distance
    assert any("deployment_runbook" in c.chunk_id for c in cands[:5])
