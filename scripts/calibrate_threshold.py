"""Empirically calibrate the confidence-gate threshold.

Runs a labelled set of in-domain and out-of-domain queries through Stage 1 + Stage 2
(no LLM, no web calls), records the sigmoid-normalised top cross-encoder score for
each, then sweeps thresholds and reports:

* False fallback rate  - in-domain queries wrongly sent to the web (lost internal answers)
* False internal rate  - out-of-domain queries wrongly answered from internal docs
                         (the dangerous one: this is where hallucinations come from)

Usage:  uv run python scripts/calibrate_threshold.py
Writes: calibration_results.md
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_settings  # noqa: E402
from src.reranker import CrossEncoderReranker  # noqa: E402
from src.retriever import BiEncoderRetriever  # noqa: E402

IN_DOMAIN = [
    "How do I provision an isolated VPC in our staging environment?",
    "What are the system requirements for Kubernetes worker nodes?",
    "What are the mandatory cost allocation tags?",
    "How do I roll back a bad production deployment?",
    "Can I build an isolated VPC with network-vpc v3.9?",
    "When is the holiday change freeze?",
    "How do I get break-glass access in production?",
    "What is the RTO and RPO for tier-1 services?",
    "How are shared Kubernetes costs charged back to teams?",
    "What severity level is a full outage of a customer-facing service?",
    "How often are secrets rotated?",
    "What are the canary deployment steps and hold times?",
    "Which node pool should GPU inference workloads use?",
    "How do I migrate network-vpc from v3 to v4?",
]

OUT_OF_DOMAIN = [
    "What was the root cause of the major AWS us-east-1 outage announced yesterday?",
    "Who won the most recent FIFA World Cup final?",
    "What is the current share price of Nvidia stock?",
    "What new features were announced at the latest Apple event?",
    "How do I make sourdough bread at home?",
    "What is the weather forecast for Seattle this weekend?",
    "What are the latest changes in the EU AI Act?",
    "Who is the current CEO of OpenAI?",
    "What is the newest version of Kubernetes released this month?",
    "Explain the plot of the latest Marvel movie.",
    "What did the Federal Reserve decide at its last meeting?",
    "Compare GCP and Azure pricing for managed Postgres today.",
]

THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]


def top_confidence(retriever, reranker, query: str, k1: int) -> float:
    ranked = reranker.rerank(query, retriever.search(query, k=k1))
    return ranked[0].confidence if ranked else 0.0


def main() -> None:
    settings = load_settings()
    retriever = BiEncoderRetriever(settings)
    retriever.index()
    reranker = CrossEncoderReranker(settings)

    print("Scoring queries…")
    ind = [(q, top_confidence(retriever, reranker, q, settings.k1)) for q in IN_DOMAIN]
    ood = [(q, top_confidence(retriever, reranker, q, settings.k1)) for q in OUT_OF_DOMAIN]

    rows = []
    for t in THRESHOLDS:
        false_fallback = sum(c < t for _, c in ind) / len(ind)
        false_internal = sum(c >= t for _, c in ood) / len(ood)
        # Weight false-internal 2x: answering from the wrong docs is worse than an extra web call.
        cost = false_fallback + 2 * false_internal
        rows.append((t, false_fallback, false_internal, cost))

    best_cost = min(r[3] for r in rows)
    best = [r[0] for r in rows if r[3] == best_cost]
    recommended = best[len(best) // 2]  # middle of the optimal band = largest safety margin

    lines = ["# Threshold Calibration Results", ""]
    lines += [f"Cross-encoder: `{settings.cross_encoder_model}` · Embeddings: `{settings.embedding_model}` · K1={settings.k1}", ""]
    lines += ["## Per-query top score σ(logit)", "", "| Label | Query | Top σ |", "|---|---|---|"]
    lines += [f"| in-domain | {q} | {c:.4f} |" for q, c in ind]
    lines += [f"| out-of-domain | {q} | {c:.4f} |" for q, c in ood]
    lines += ["", "## Threshold sweep", "", "| Threshold | False fallback (in-domain → web) | False internal (OOD → docs) | Weighted cost |", "|---|---|---|---|"]
    lines += [f"| {t:.2f} | {ff:.0%} | {fi:.0%} | {cost:.2f} |" for t, ff, fi, cost in rows]
    lines += [
        "",
        f"**Lowest in-domain score:** {min(c for _, c in ind):.4f} · **Highest out-of-domain score:** {max(c for _, c in ood):.4f}",
        "",
        f"**Optimal band:** {best[0]:.2f}–{best[-1]:.2f} · **Recommended threshold:** {recommended:.2f} "
        f"(configured: {settings.confidence_threshold:.2f})",
    ]
    out = ROOT / "calibration_results.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
