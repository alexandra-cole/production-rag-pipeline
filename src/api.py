"""Optional JSON API over the same pipeline.

Run:  uv run uvicorn src.api:app --reload
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.pipeline import EmptyQueryError, RAGPipeline
from src.schemas import ChatTurn, PipelineResult

app = FastAPI(title="Orbit Assist — Two-Stage RAG API", version="1.0.0")


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


class QueryRequest(BaseModel):
    query: str = Field(..., max_length=2000)
    history: list[ChatTurn] = Field(default_factory=list)
    mode: Literal["standard", "conversational"] = "standard"


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/query", response_model=PipelineResult)
def query(req: QueryRequest) -> PipelineResult:
    try:
        return get_pipeline().run(req.query, history=req.history, mode=req.mode)
    except EmptyQueryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
