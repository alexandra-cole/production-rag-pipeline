"""Orchestrator: rewrite -> Stage 1 (bi-encoder, K1) -> Stage 2 (cross-encoder)
-> confidence gate -> INTERNAL_RAG (top K2) or WEB_FALLBACK -> grounded generation."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from contextlib import contextmanager
from typing import Literal

from src.config import Settings, load_settings
from src.generator import GroundedGenerator
from src.reranker import CrossEncoderReranker, evaluate_confidence_gate
from src.retriever import BiEncoderRetriever
from src.rewriter import EmptyQueryError, QueryRewriter
from src.schemas import ChatTurn, PipelineResult, PipelineTrace, RetrievedChunk, WebResultTrace
from src.web_fallback import WebFallback

log = logging.getLogger(__name__)

Mode = Literal["standard", "conversational"]

__all__ = ["RAGPipeline", "EmptyQueryError"]


class RAGPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        rewriter: QueryRewriter | None = None,
        retriever: BiEncoderRetriever | None = None,
        reranker: CrossEncoderReranker | None = None,
        web: WebFallback | None = None,
        generator: GroundedGenerator | None = None,
        auto_index: bool = True,
    ) -> None:
        self.settings = settings or load_settings()
        self.rewriter = rewriter or QueryRewriter(self.settings)
        self.retriever = retriever or BiEncoderRetriever(self.settings)
        self.reranker = reranker or CrossEncoderReranker(self.settings)
        self.web = web or WebFallback(self.settings)
        self.generator = generator or GroundedGenerator(self.settings)
        self.index_stats = self.retriever.index() if auto_index else None

    def run(
        self,
        query: str,
        history: Sequence[ChatTurn] | None = None,
        mode: Mode = "standard",
        threshold: float | None = None,
    ) -> PipelineResult:
        threshold = self.settings.confidence_threshold if threshold is None else threshold
        timings: dict[str, float] = {}
        warnings: list[str] = []

        @contextmanager
        def timed(name: str):
            start = time.perf_counter()
            yield
            timings[name] = round((time.perf_counter() - start) * 1000, 1)

        # 1. Query transformation (raises EmptyQueryError on blank input)
        with timed("rewrite"):
            rewrite = self.rewriter.rewrite(query, history if mode == "conversational" else None)
        if rewrite.error:
            warnings.append(f"Rewriter fell back to heuristic: {rewrite.error}")
        search_query = rewrite.transformed_query

        # 2. Stage 1: broad bi-encoder candidate pool
        with timed("stage1_retrieve"):
            stage1 = self.retriever.search(search_query, k=self.settings.k1)

        # 3. Stage 2: cross-encoder re-rank of ALL candidates
        with timed("stage2_rerank"):
            stage2 = self.reranker.rerank(search_query, stage1)

        # 4. Confidence gate on sigmoid-normalised top score
        gate = evaluate_confidence_gate([c.confidence for c in stage2], threshold)

        web_trace: list[WebResultTrace] = []
        if gate.route == "INTERNAL_RAG":
            evidence = [
                RetrievedChunk(
                    chunk_id=c.chunk_id,
                    content=c.content,
                    score=round(c.confidence, 4),
                    source="internal_doc",
                    title=c.metadata.get("doc_title"),
                    metadata={**c.metadata, "logit": c.logit, "stage1_rank": c.stage1_rank},
                )
                for c in stage2[: self.settings.k2]
            ]
        else:
            # 5. Adaptive web fallback
            with timed("web_fallback"):
                evidence = self.web.search(search_query)
            if self.web.last_error:
                warnings.append(f"Web search problem: {self.web.last_error}")
            if not evidence:
                warnings.append("Web fallback returned no usable results")
            web_trace = [
                WebResultTrace(
                    title=c.title or "",
                    url=c.url or "",
                    snippet=c.content,
                    injection_flagged=bool(c.metadata.get("injection_flagged")),
                )
                for c in evidence
            ]
            if any(w.injection_flagged for w in web_trace):
                warnings.append("Prompt-injection text detected in web results and redacted")

        # 6. Grounded generation
        with timed("generate"):
            response = self.generator.generate(
                query,
                evidence,
                route=gate.route,
                confidence=gate.top_confidence,
                transformed_query=search_query,
            )
        warnings.extend(self.generator.last_warnings)
        timings["total"] = round(sum(timings.values()), 1)

        trace = PipelineTrace(
            rewrite=rewrite,
            stage1=stage1,
            stage2=stage2,
            gate=gate,
            web_results=web_trace,
            timings_ms=timings,
            warnings=warnings,
            llm_enabled=self.generator.use_llm,
        )
        return PipelineResult(response=response, trace=trace)
