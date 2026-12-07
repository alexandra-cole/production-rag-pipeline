"""Cross-encoder score normalisation and confidence-gate tests (Tests 2 & 3)."""

from __future__ import annotations

import math

import pytest

from src.reranker import CrossEncoderReranker, evaluate_confidence_gate, normalize_logits, sigmoid
from src.schemas import Stage1Candidate
from tests.conftest import requires_models


# ---------------------------- Test 2 --------------------------------------- #
def test_sigmoid_logit_normalization_bounds():
    logits = [-1000.0, -11.2, -4.0, -0.3, 0.0, 0.3, 4.0, 11.2, 1000.0]
    scores = normalize_logits(logits)
    assert all(0.0 <= s <= 1.0 for s in scores)
    # Realistic cross-encoder range must be STRICTLY inside (0, 1)
    assert all(0.0 < sigmoid(x) < 1.0 for x in [-11.2, -4.0, -0.3, 0.0, 0.3, 4.0, 11.2])
    assert scores == sorted(scores), "sigmoid must be monotonic"
    assert sigmoid(0.0) == 0.5
    assert math.isclose(sigmoid(2.0) + sigmoid(-2.0), 1.0)


def test_sigmoid_handles_nan():
    assert sigmoid(float("nan")) == 0.0


# ---------------------------- Test 3 --------------------------------------- #
def _mock_candidates(top: float) -> list[float]:
    return [top, top * 0.7, top * 0.2]


def test_threshold_gate_low_confidence_triggers_fallback():
    decision = evaluate_confidence_gate(_mock_candidates(0.42), threshold=0.55)
    assert decision.status == "LOW_CONFIDENCE"
    assert decision.route == "WEB_FALLBACK"


def test_threshold_gate_high_confidence_passes():
    decision = evaluate_confidence_gate(_mock_candidates(0.81), threshold=0.55)
    assert decision.status == "HIGH_CONFIDENCE"
    assert decision.route == "INTERNAL_RAG"


def test_threshold_boundary_is_inclusive():
    assert evaluate_confidence_gate([0.55], 0.55).route == "INTERNAL_RAG"


def test_empty_candidate_pool_is_low_confidence():
    assert evaluate_confidence_gate([], 0.55).status == "LOW_CONFIDENCE"


def test_raw_logits_are_rejected_by_gate():
    """Guards against threshold inversion: a raw logit like 3.7 must never reach the gate."""
    with pytest.raises(ValueError, match="raw logit"):
        evaluate_confidence_gate([3.7, -2.0], 0.55)


def test_naive_raw_logit_comparison_would_route_wrong():
    """Logit 0.3 compared raw (0.3 < 0.55) would wrongly fall back; sigmoid(0.3) = 0.574 correctly passes."""
    raw_logit = 0.3
    assert raw_logit < 0.55  # what the un-normalised baseline would do
    assert evaluate_confidence_gate([sigmoid(raw_logit)], 0.55).route == "INTERNAL_RAG"
    assert evaluate_confidence_gate([sigmoid(-0.1)], 0.55).route == "WEB_FALLBACK"


# ---------------------------- Re-ranking mechanics ------------------------- #
class FakeCrossEncoder:
    def __init__(self, logits):
        self.logits = logits

    def predict(self, pairs, show_progress_bar=False, activation_fn=None):
        self.activation_fn = activation_fn
        return self.logits[: len(pairs)]


def test_rerank_reorders_and_reports_rank_shift(test_settings):
    cands = [
        Stage1Candidate(rank=i, chunk_id=f"doc::{i:03d}", content=f"passage {i}", distance=0.1 * i, similarity=1 - 0.1 * i)
        for i in range(1, 5)
    ]
    reranker = CrossEncoderReranker(test_settings, model=FakeCrossEncoder([-3.0, 1.5, 7.2, -9.0]))
    ranked = reranker.rerank("query", cands)

    assert [c.chunk_id for c in ranked] == ["doc::003", "doc::002", "doc::001", "doc::004"]
    assert ranked[0].stage1_rank == 3 and ranked[0].stage2_rank == 1 and ranked[0].rank_shift == 2
    assert ranked[0].confidence == pytest.approx(sigmoid(7.2))
    assert all(0.0 <= c.confidence <= 1.0 for c in ranked)


# ---------------------------- Real model (slow) ---------------------------- #
@requires_models
def test_real_cross_encoder_ranks_relevant_passage_first(real_reranker):
    query = "minimum memory and vCPU for Kubernetes worker nodes"
    passages = [
        "Chargeback reports are published on the 5th business day of each month.",
        "Every worker node must have at least 4 vCPU and 16 GiB of memory, with a 100 GiB gp3 root volume.",
        "Postmortems are reviewed in the weekly Reliability Review meeting on Wednesdays.",
    ]
    logits = real_reranker.score_logits(query, passages)
    # ms-marco cross-encoders emit raw logits, not probabilities
    assert any(l > 1.0 or l < 0.0 for l in logits), f"expected raw logits, got {logits}"
    assert max(range(3), key=lambda i: logits[i]) == 1
    assert sigmoid(logits[1]) >= 0.55
    assert sigmoid(logits[0]) < 0.55 and sigmoid(logits[2]) < 0.55
