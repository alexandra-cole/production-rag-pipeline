"""Stage 2: cross-encoder re-ranking and the confidence gate.

Key audit fix: ``cross-encoder/ms-marco-MiniLM-L-6-v2`` outputs **raw logits**
(roughly -11 .. +11), not probabilities. Comparing a raw logit with a 0.55
threshold is meaningless (any logit > 0.55 "passes", any negative logit
"fails"). We therefore:

1. Ask the CrossEncoder explicitly for raw logits (identity activation), so the
   behaviour does not silently change with library defaults or model configs.
2. Normalise each logit with a numerically-stable sigmoid -> [0, 1].
3. Gate on the sigmoid of the TOP candidate: >= threshold -> INTERNAL_RAG,
   otherwise LOW_CONFIDENCE -> WEB_FALLBACK.
"""

from __future__ import annotations

import inspect
import logging
import math
from collections.abc import Sequence
from typing import Any

from src.config import Settings, load_settings
from src.schemas import GateDecision, RerankedCandidate, Stage1Candidate

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Math
# --------------------------------------------------------------------------- #
def sigmoid(x: float) -> float:
    """Numerically stable logistic function: 1 / (1 + e^-x). Never overflows."""
    x = float(x)
    if math.isnan(x):
        return 0.0  # treat a broken score as "no confidence"
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def normalize_logits(logits: Sequence[float]) -> list[float]:
    return [sigmoid(v) for v in logits]


def evaluate_confidence_gate(confidences: Sequence[float], threshold: float) -> GateDecision:
    """Gate on the best sigmoid-normalised score. Inputs MUST already be in [0, 1]."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be within [0, 1], got {threshold}")
    for c in confidences:
        if not 0.0 <= c <= 1.0:
            raise ValueError(
                f"confidence {c} is outside [0, 1] - did you pass a raw logit instead of sigmoid(logit)?"
            )
    top = max(confidences, default=0.0)
    high = top >= threshold
    return GateDecision(
        status="HIGH_CONFIDENCE" if high else "LOW_CONFIDENCE",
        top_confidence=top,
        threshold=threshold,
        route="INTERNAL_RAG" if high else "WEB_FALLBACK",
    )


# --------------------------------------------------------------------------- #
# Cross-encoder
# --------------------------------------------------------------------------- #
def _predict_raw_logits(model: Any, pairs: list[tuple[str, str]]) -> list[float]:
    """Call CrossEncoder.predict with an identity activation across library versions."""
    try:
        import torch

        identity = torch.nn.Identity()
    except ImportError:  # test doubles don't need torch
        identity = None

    params = inspect.signature(model.predict).parameters
    kwargs: dict[str, Any] = {"show_progress_bar": False} if "show_progress_bar" in params else {}
    if identity is not None:
        if "activation_fn" in params:  # sentence-transformers >= 4
            kwargs["activation_fn"] = identity
        elif "activation_fct" in params:  # sentence-transformers 2.x / 3.x
            kwargs["activation_fct"] = identity
    scores = model.predict(pairs, **kwargs)
    return [float(s) for s in scores]


class CrossEncoderReranker:
    def __init__(self, settings: Settings | None = None, model: Any | None = None) -> None:
        self.settings = settings or load_settings()
        self._model = model

    @property
    def model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.settings.cross_encoder_model, max_length=512)
        return self._model

    def score_logits(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        return _predict_raw_logits(self.model, [(query, p) for p in passages])

    def rerank(self, query: str, candidates: Sequence[Stage1Candidate]) -> list[RerankedCandidate]:
        """Re-score ALL stage-1 candidates and return them sorted by cross-encoder logit."""
        if not candidates:
            return []
        logits = self.score_logits(query, [c.content for c in candidates])
        scored = sorted(zip(candidates, logits), key=lambda pair: pair[1], reverse=True)
        return [
            RerankedCandidate(
                chunk_id=cand.chunk_id,
                content=cand.content,
                logit=logit,
                confidence=sigmoid(logit),
                stage1_rank=cand.rank,
                stage2_rank=new_rank,
                metadata=cand.metadata,
            )
            for new_rank, (cand, logit) in enumerate(scored, start=1)
        ]
