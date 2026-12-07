"""Streamlit UI: transparent view into the two-stage RAG decision engine.

Run:  uv run streamlit run src/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# `streamlit run src/app.py` puts src/ on sys.path, not the project root.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import load_settings  # noqa: E402
from src.pipeline import EmptyQueryError, RAGPipeline  # noqa: E402
from src.schemas import ChatTurn, PipelineResult  # noqa: E402

st.set_page_config(page_title="Orbit Assist · Two-Stage RAG", page_icon="🛰️", layout="wide")

SETTINGS = load_settings()

EXAMPLES = {
    "🟢 Internal": "How do I provision an isolated VPC in our staging environment?",
    "💬 Follow-up": "Can I do that with the older terraform modules we used last month?",
    "🟠 Out-of-scope": "What was the root cause of the major AWS us-east-1 outage announced yesterday?",
}


@st.cache_resource(show_spinner="Loading embedding + cross-encoder models and syncing the vector index…")
def get_pipeline() -> RAGPipeline:
    return RAGPipeline(SETTINGS)


def init_state() -> None:
    st.session_state.setdefault("history", [])  # list[ChatTurn]
    st.session_state.setdefault("results", [])  # list[(query, PipelineResult)]


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def route_badge(route: str) -> str:
    if route == "INTERNAL_RAG":
        return (
            "<span style='background:#e6f4ea;color:#137333;padding:4px 10px;border-radius:12px;"
            "font-weight:600'>🟢 INTERNAL_RAG (High Confidence)</span>"
        )
    return (
        "<span style='background:#fef3e2;color:#b06000;padding:4px 10px;border-radius:12px;"
        "font-weight:600'>🟠 WEB_FALLBACK (Low Confidence Triggered)</span>"
    )


def render_sidebar(result: PipelineResult | None, threshold: float) -> None:
    sb = st.sidebar
    sb.header("📡 Pipeline telemetry")
    if result is None:
        sb.info("Run a query to see the transformed query, routing decision, and confidence meter.")
        return
    r, t = result.response, result.trace

    sb.subheader("Transformed query")
    sb.info(r.transformed_query)
    sb.caption(f"Method: **{t.rewrite.method}**" + (f" · preserved tokens: {', '.join(t.rewrite.preserved_tokens)}" if t.rewrite.preserved_tokens else ""))

    sb.subheader("Execution path")
    sb.markdown(route_badge(r.route_taken), unsafe_allow_html=True)

    sb.subheader("Confidence meter")
    top = t.gate.top_confidence
    sb.progress(min(max(top, 0.0), 1.0))
    c1, c2 = sb.columns(2)
    c1.metric("Top CE score σ(logit)", f"{top:.3f}")
    c2.metric("Threshold", f"{threshold:.2f}", delta=f"{top - threshold:+.3f}", delta_color="normal")
    if t.stage2:
        sb.caption(f"Raw top logit: `{t.stage2[0].logit:+.3f}` → sigmoid → `{top:.3f}`")

    sb.subheader("Latency (ms)")
    sb.dataframe(pd.DataFrame([t.timings_ms]).T.rename(columns={0: "ms"}))
    sb.caption(f"Generator: {'LLM (' + SETTINGS.llm_model + ')' if t.llm_enabled else 'extractive (no API key)'}")

    for w in t.warnings:
        sb.warning(w)


def render_answer(result: PipelineResult) -> None:
    r = result.response
    st.markdown(route_badge(r.route_taken), unsafe_allow_html=True)
    st.markdown(r.answer)

    if r.sources:
        st.caption("Citations: click to inspect the exact evidence")
        cols = st.columns(min(len(r.sources), 5))
        for i, src in enumerate(r.sources, start=1):
            cited = src.citation_label in r.citations
            label = f"[{i}] {'🌐 ' + (src.title or src.url or '')[:28] if src.source == 'web' else '📄 ' + src.chunk_id}"
            with cols[(i - 1) % len(cols)].popover(label + ("" if cited else " (unused)")):
                if src.source == "web":
                    st.markdown(f"**{src.title}**")
                    st.markdown(f"[{src.url}]({src.url})")
                    if src.metadata.get("injection_flagged"):
                        st.error("Injection-like text was redacted from this snippet.")
                else:
                    st.markdown(f"**{src.chunk_id}** · {src.metadata.get('section', '')}")
                    st.caption(f"Cross-encoder confidence: {src.score:.3f}")
                st.text(src.content[:1500])


def render_visualizer(result: PipelineResult) -> None:
    t = result.trace
    with st.expander(f"🔎 Stage 1 — Bi-Encoder Top {len(t.stage1)} Candidates (cosine distance)", expanded=False):
        if t.stage1:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "rank": c.rank,
                            "chunk_id": c.chunk_id,
                            "distance": round(c.distance, 4),
                            "similarity": round(c.similarity, 4),
                            "preview": c.content.replace("\n", " ")[:110],
                        }
                        for c in t.stage1
                    ]
                ),
                hide_index=True,
                            )

    with st.expander(f"🎯 Stage 2 — Cross-Encoder Re-Ranked Top {SETTINGS.rerank_display}", expanded=True):
        if t.stage2:
            rows = []
            for c in t.stage2[: SETTINGS.rerank_display]:
                shift = c.rank_shift
                rows.append(
                    {
                        "new rank": c.stage2_rank,
                        "chunk_id": c.chunk_id,
                        "raw logit": round(c.logit, 3),
                        "σ(logit)": round(c.confidence, 4),
                        "stage-1 rank": c.stage1_rank,
                        "shift": f"▲ {shift}" if shift > 0 else (f"▼ {-shift}" if shift < 0 else "–"),
                        "passes gate": "✅" if c.confidence >= t.gate.threshold else "❌",
                    }
                )
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                                column_config={
                    "σ(logit)": st.column_config.ProgressColumn("σ(logit)", min_value=0.0, max_value=1.0, format="%.3f")
                },
            )
            st.caption(
                f"Gate: top σ = {t.gate.top_confidence:.3f} vs threshold {t.gate.threshold:.2f} → **{t.gate.status}** → {t.gate.route}"
            )

    if t.web_results:
        with st.expander("🌐 Web fallback results (sanitized, fenced as untrusted)", expanded=False):
            for i, w in enumerate(t.web_results, start=1):
                flag = " ⚠️ injection redacted" if w.injection_flagged else ""
                st.markdown(f"**[{i}] {w.title}**{flag}  \n{w.url}")
                st.text(w.snippet)


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def main() -> None:
    init_state()

    st.sidebar.title("🛰️ Orbit Assist")
    mode_label = st.sidebar.radio(
        "Query mode",
        ["Standard search", "Conversational follow-ups"],
        help="Conversational mode sends prior turns to the rewriter so pronouns like 'that' get resolved.",
    )
    mode = "conversational" if mode_label.startswith("Conversational") else "standard"
    threshold = st.sidebar.slider(
        "Confidence gate threshold (σ-normalized)", 0.05, 0.95, float(SETTINGS.confidence_threshold), 0.05
    )
    if st.sidebar.button("🧹 Clear conversation"):
        st.session_state.history = []
        st.session_state.results = []
    st.sidebar.divider()

    st.title("Production Two-Stage RAG")
    st.caption(
        f"Query rewriting → bi-encoder K1={SETTINGS.k1} (`{SETTINGS.embedding_model.split('/')[-1]}`) → "
        f"cross-encoder (`{SETTINGS.cross_encoder_model.split('/')[-1]}`) → confidence gate → "
        f"internal top K2={SETTINGS.k2} **or** live web fallback"
    )

    pipeline = get_pipeline()
    if pipeline.index_stats:
        s = pipeline.index_stats
        st.caption(f"Vector index: {s.total_chunks} chunks · added {s.added} · updated {s.updated} · removed {s.removed} · unchanged {s.unchanged}")

    ex_cols = st.columns(len(EXAMPLES))
    clicked = None
    for col, (label, q) in zip(ex_cols, EXAMPLES.items()):
        if col.button(label, help=q):
            clicked = q

    typed = st.chat_input("Ask about Orbit Cloud infrastructure, runbooks, billing…")
    query = typed or clicked

    result: PipelineResult | None = None
    if query:
        history = st.session_state.history if mode == "conversational" else []
        try:
            with st.spinner("Rewriting → retrieving → re-ranking → gating → generating…"):
                result = pipeline.run(query, history=history, mode=mode, threshold=threshold)
        except EmptyQueryError:
            st.warning("Please enter a non-empty question.")
        else:
            st.session_state.results.append((query, result))
            st.session_state.history.extend(
                [ChatTurn(role="user", content=query), ChatTurn(role="assistant", content=result.response.answer)]
            )
    elif st.session_state.results:
        query, result = st.session_state.results[-1]

    # Earlier turns (conversational mode) above the current one
    if mode == "conversational" and result is not None:
        for past_q, past_res in st.session_state.results[:-1]:
            with st.chat_message("user"):
                st.markdown(past_q)
            with st.chat_message("assistant"):
                st.markdown(route_badge(past_res.response.route_taken), unsafe_allow_html=True)
                st.markdown(past_res.response.answer)

    if result is not None:
        with st.chat_message("user"):
            st.markdown(query)
        with st.chat_message("assistant"):
            render_answer(result)
        render_visualizer(result)

    render_sidebar(result, threshold)


main()
