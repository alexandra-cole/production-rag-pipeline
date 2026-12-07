"""Stage 1: bi-encoder dense retrieval over the internal docs with ChromaDB.

Post-audit behaviour:
* Chunk IDs are deterministic (``<file>::<nnn>``) and every chunk stores a
  SHA-256 ``content_hash``. ``index()`` compares hashes with what is already in
  the persistent collection and only embeds new/changed chunks, deletes stale
  ones, and does nothing on a plain restart. No duplicate vectors on rerun.
* Collection uses cosine space; embeddings are L2-normalised, so
  ``similarity = 1 - distance``.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from src.config import Settings, load_settings
from src.schemas import Stage1Candidate

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Embedding
# --------------------------------------------------------------------------- #
class Embedder(Protocol):
    model_name: str

    def encode(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(
            texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False
        )
        return vecs.tolist()


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
@dataclass
class DocChunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


_HEADING_RE = re.compile(r"^(#{1,3})\s+(.*)$")


def _split_sections(markdown: str) -> list[tuple[str, str]]:
    """Split markdown into (heading_path, body) sections on #, ##, ### headings."""
    sections: list[tuple[str, str]] = []
    path: list[str] = []
    buf: list[str] = []
    in_code = False

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append((" > ".join(path), body))
        buf.clear()

    for line in markdown.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        m = None if in_code else _HEADING_RE.match(line)
        if m:
            flush()
            level = len(m.group(1))
            path[:] = path[: level - 1] + [m.group(2).strip()]
        else:
            buf.append(line)
    flush()
    return sections


def _window(text: str, size: int, overlap: int) -> list[str]:
    """Split long text on paragraph boundaries into windows of ~size chars with overlap."""
    if len(text) <= size:
        return [text]
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    windows: list[str] = []
    current = ""
    for para in paragraphs:
        if current and len(current) + len(para) + 2 > size:
            windows.append(current.strip())
            current = current[-overlap:] if overlap else ""
        current = f"{current}\n\n{para}" if current else para
    if current.strip():
        windows.append(current.strip())
    return windows


def chunk_markdown(file_name: str, markdown: str, size: int, overlap: int) -> list[DocChunk]:
    title_match = re.search(r"^#\s+(.*)$", markdown, re.MULTILINE)
    doc_title = title_match.group(1).strip() if title_match else file_name
    chunks: list[DocChunk] = []
    for heading, body in _split_sections(markdown):
        for piece in _window(body, size, overlap):
            idx = len(chunks)
            # Prefix the heading path so each chunk is self-describing for both encoders.
            text = f"{heading}\n\n{piece}" if heading else piece
            chunks.append(
                DocChunk(
                    chunk_id=f"{file_name}::{idx:03d}",
                    text=text,
                    metadata={
                        "source_file": file_name,
                        "doc_title": doc_title,
                        "section": heading,
                        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    },
                )
            )
    return chunks


def load_corpus(docs_dir: Path, size: int = 900, overlap: int = 150) -> list[DocChunk]:
    files = sorted(docs_dir.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No markdown files found in {docs_dir}")
    chunks: list[DocChunk] = []
    for path in files:
        chunks.extend(chunk_markdown(path.name, path.read_text(encoding="utf-8"), size, overlap))
    return chunks


# --------------------------------------------------------------------------- #
# Retriever
# --------------------------------------------------------------------------- #
@dataclass
class IndexStats:
    total_chunks: int
    added: int
    updated: int
    removed: int
    unchanged: int


class BiEncoderRetriever:
    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
        client: Any | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self._embedder = embedder
        self._client = client
        self._collection = None

    # Lazy so that importing this module never downloads a model.
    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = SentenceTransformerEmbedder(self.settings.embedding_model)
        return self._embedder

    @property
    def collection(self):
        if self._collection is None:
            if self._client is None:
                import chromadb
                from chromadb.config import Settings as ChromaSettings

                self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)
                self._client = chromadb.PersistentClient(
                    path=str(self.settings.chroma_dir),
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
            # Name the collection after the embedding model so switching models can
            # never mix vectors from two different embedding spaces.
            model_slug = re.sub(r"[^a-zA-Z0-9]+", "-", self.embedder.model_name).strip("-")[-40:]
            self._collection = self._client.get_or_create_collection(
                name=f"{self.settings.collection_name}-{model_slug}"[:63].rstrip("-_."),
                metadata={"hnsw:space": "cosine"},
                embedding_function=None,  # we always pass our own embeddings
            )
        return self._collection

    def count(self) -> int:
        return self.collection.count()

    # ------------------------------------------------------------------ #
    def index(self, force: bool = False) -> IndexStats:
        """Idempotent sync of docs/ -> Chroma, keyed on per-chunk content hashes."""
        chunks = load_corpus(self.settings.docs_dir, self.settings.chunk_size, self.settings.chunk_overlap)
        current = {c.chunk_id: c for c in chunks}

        existing_raw = self.collection.get(include=["metadatas"])
        existing = {
            cid: (meta or {}).get("content_hash")
            for cid, meta in zip(existing_raw["ids"], existing_raw["metadatas"] or [])
        }

        to_add = [c for c in chunks if c.chunk_id not in existing]
        to_update = [
            c
            for c in chunks
            if c.chunk_id in existing and (force or existing[c.chunk_id] != c.metadata["content_hash"])
        ]
        stale_ids = [cid for cid in existing if cid not in current]

        to_embed = to_add + to_update
        if to_embed:
            vectors = self.embedder.encode([c.text for c in to_embed])
            self.collection.upsert(
                ids=[c.chunk_id for c in to_embed],
                documents=[c.text for c in to_embed],
                metadatas=[c.metadata for c in to_embed],
                embeddings=vectors,
            )
        if stale_ids:
            self.collection.delete(ids=stale_ids)

        stats = IndexStats(
            total_chunks=self.collection.count(),
            added=len(to_add),
            updated=len(to_update),
            removed=len(stale_ids),
            unchanged=len(chunks) - len(to_embed),
        )
        log.info("Index sync: %s", stats)
        return stats

    # ------------------------------------------------------------------ #
    def search(self, query: str, k: int | None = None) -> list[Stage1Candidate]:
        k = k or self.settings.k1
        total = self.collection.count()
        if total == 0:
            return []
        q_vec = self.embedder.encode([query])
        res = self.collection.query(
            query_embeddings=q_vec,
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
        )
        candidates: list[Stage1Candidate] = []
        for rank, (cid, doc, meta, dist) in enumerate(
            zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]),
            start=1,
        ):
            candidates.append(
                Stage1Candidate(
                    rank=rank,
                    chunk_id=cid,
                    content=doc,
                    distance=float(dist),
                    similarity=1.0 - float(dist),
                    metadata=dict(meta or {}),
                )
            )
        return candidates
