"""Lightweight Streamlit demo reading precomputed demo_data.json."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

DEMO_DATA_PATH = Path(__file__).resolve().parent / "demo_data.json"


def _format_delta(val: int | None, tag: str) -> str:
    if val is None:
        return ""
    if val > 0:
        return f" ({tag} +{val})"
    if val < 0:
        return f" ({tag} {val})"
    return f" ({tag} 0)"


def main() -> None:
    st.set_page_config(page_title="LeCaRD RRF Retrieval Demo", layout="wide")
    st.title("Legal Case Retrieval: BM25 vs Neural vs RRF")

    if not DEMO_DATA_PATH.is_file():
        st.error(f"Missing {DEMO_DATA_PATH}. Run scripts/build_demo.py first.")
        return

    payload = json.loads(DEMO_DATA_PATH.read_text(encoding="utf-8"))
    neural_name = payload.get("neural_name", "Neural")
    rrf_label = payload.get("rrf_label", "RRF")

    summary = payload.get("summary_metrics")
    if summary:
        st.subheader("Tổng hợp kết quả đánh giá")
        st.table(
            [
                {"Phương pháp": "BM25", **summary["bm25"]},
                {"Phương pháp": neural_name, **summary["neural"]},
                {"Phương pháp": rrf_label, **summary["rrf"]},
            ]
        )

    filter_mode = st.selectbox(
        "Lọc nhóm truy vấn",
        options=["all", "case", "win", "tie", "loss"],
        format_func={
            "all": "Tất cả truy vấn",
            "case": "Ca phân tích tiêu biểu (Case Study)",
            "win": "RRF cải thiện NDCG@10",
            "tie": "Hòa NDCG@10",
            "loss": "RRF giảm NDCG@10",
        }.get,
    )
    if filter_mode == "all":
        queries = payload["queries"]
    elif filter_mode == "case":
        queries = [q for q in payload["queries"] if q.get("analysis_note")]
    else:
        queries = [q for q in payload["queries"] if q.get("outcome") == filter_mode]

    if not queries:
        st.info("Không có truy vấn nào thuộc nhóm lọc này.")
        return

    selected_idx = st.selectbox(
        "Chọn Query ID",
        options=range(len(queries)),
        format_func=lambda i: f"Query {queries[i]['query_id']}",
    )
    q = queries[selected_idx]

    crimes = ", ".join(q.get("crime") or [])
    st.subheader(f"Nội dung truy vấn {q['query_id']}" + (f" ({crimes})" if crimes else ""))
    st.write(q["text"])
    if q.get("analysis_note"):
        st.info(f"Phân tích NLP/LLM: {q['analysis_note']}")
    if q.get("metrics"):
        m = q["metrics"]
        st.caption(
            f"NDCG@10: BM25={m['bm25_ndcg10']:.4f} | {neural_name}={m['neural_ndcg10']:.4f} | "
            f"RRF={m['rrf_ndcg10']:.4f} (delta={m['delta_vs_neural']:+.4f})"
        )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### BM25")
        for row in q["bm25"]:
            st.write(f"#{row['rank']} · Case `{row['candidate_id']}` — Nhãn: **{row['label']}**")
    with col2:
        st.markdown(f"### {neural_name}")
        for row in q["neural"]:
            st.write(f"#{row['rank']} · Case `{row['candidate_id']}` — Nhãn: **{row['label']}**")
    with col3:
        st.markdown(f"### {rrf_label}")
        for row in q["rrf"]:
            delta_txt = _format_delta(row.get("delta_bm25"), "BM25") + _format_delta(
                row.get("delta_neural"), "NN"
            )
            st.write(
                f"#{row['rank']} · Case `{row['candidate_id']}`{delta_txt} — Nhãn: **{row['label']}**"
            )


if __name__ == "__main__":
    main()
