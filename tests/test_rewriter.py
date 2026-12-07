"""Query transformation tests (Test 1 + failure-mode audit items)."""

from __future__ import annotations

import pytest

from src.config import load_settings

from src.rewriter import EmptyQueryError, QueryRewriter, extract_protected_tokens
from src.schemas import ChatTurn
from tests.conftest import FakeOpenAI

K8S_HISTORY = [
    ChatTurn(role="user", content="Tell me about Kubernetes Worker Nodes"),
    ChatTurn(role="assistant", content="Worker nodes are the EC2 instances that run application pods [1]."),
]


# ---------------------------- Test 1 --------------------------------------- #
def test_conversational_pronoun_resolution_heuristic(test_settings):
    """'What are its system requirements?' after a Kubernetes Worker Nodes turn must name the subject."""
    rw = QueryRewriter(test_settings, use_llm=False)
    result = rw.rewrite("What are its system requirements?", K8S_HISTORY)
    assert "Kubernetes Worker Nodes" in result.transformed_query
    assert "system requirements" in result.transformed_query.lower()
    assert " its " not in f" {result.transformed_query.lower()} "


@pytest.mark.skipif(not load_settings().openai_api_key, reason="no OpenAI key configured")
def test_conversational_pronoun_resolution_live_llm(test_settings):
    rw = QueryRewriter(test_settings)
    result = rw.rewrite("What are its system requirements?", K8S_HISTORY)
    assert result.method == "llm"
    assert "kubernetes worker node" in result.transformed_query.lower()


def test_llm_rewrite_used_when_available(test_settings):
    fake = FakeOpenAI({"rewritten_query": "Kubernetes Worker Nodes system requirements"})
    result = QueryRewriter(test_settings, client=fake).rewrite("What are its system requirements?", K8S_HISTORY)
    assert result.method == "llm"
    assert result.transformed_query == "Kubernetes Worker Nodes system requirements"
    # History is passed to the LLM as data
    assert "Kubernetes Worker Nodes" in fake.calls[0]["messages"][1]["content"]


# ---------------------------- Failure modes -------------------------------- #
@pytest.mark.parametrize("bad", ["", "   ", "\n\t"])
def test_empty_query_rejected(test_settings, bad):
    with pytest.raises(EmptyQueryError):
        QueryRewriter(test_settings, use_llm=False).rewrite(bad)


def test_llm_timeout_fails_open(test_settings):
    fake = FakeOpenAI(TimeoutError("Request timed out"))
    result = QueryRewriter(test_settings, client=fake).rewrite("What are its system requirements?", K8S_HISTORY)
    assert result.method == "heuristic"
    assert result.error and "TimeoutError" in result.error
    assert "Kubernetes Worker Nodes" in result.transformed_query


def test_llm_garbage_output_fails_open(test_settings):
    result = QueryRewriter(test_settings, client=FakeOpenAI("not json at all")).rewrite("How do I roll back a deploy?")
    assert result.method in {"heuristic", "passthrough"}
    assert "roll back a deploy" in result.transformed_query


def test_exact_keywords_serials_and_flags_preserved(test_settings):
    query = 'Does network-vpc v3.9 support isolation_mode "full" in us-west-2 with --expect-no-egress?'
    # The LLM "normalises" away every exact token
    fake = FakeOpenAI({"rewritten_query": "network vpc isolation support"})
    result = QueryRewriter(test_settings, client=fake).rewrite(query)
    for token in ["v3.9", "isolation_mode", '"full"', "us-west-2", "--expect-no-egress"]:
        assert token.strip('"') in result.transformed_query, token


def test_protected_token_extraction():
    tokens = extract_protected_tokens("Ticket CC-4120: run orbit-netcheck --vpc on SEV1 for v4.2")
    for expected in ["CC-4120", "--vpc", "SEV1", "v4.2"]:
        assert expected in tokens


def test_standalone_query_not_polluted_by_history(test_settings):
    rw = QueryRewriter(test_settings, use_llm=False)
    result = rw.rewrite("How do I request production write access?", K8S_HISTORY)
    assert "Kubernetes" not in result.transformed_query
