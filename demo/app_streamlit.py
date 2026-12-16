"""Lightweight Streamlit demo reading precomputed demo_data.json."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

DEMO_DIR = Path(__file__).resolve().parent
ROOT_DIR = DEMO_DIR.parent
DATA_DIR = ROOT_DIR / "data" / "LeCaRD"
TRANSLATIONS_PATH = DATA_DIR / "vi" / "translations.json"
DEMO_FILES = {
    "BM25 + KELLER (Test27)": DEMO_DIR / "demo_data.json",
    "BM25 + LEAD (Test27)": DEMO_DIR / "bm25_lead_data.json",
    "LEAD + KELLER (Test27)": DEMO_DIR / "lead_keller_data.json",
}


def _parse_query_text(raw: str) -> dict[str, dict[str, object]]:
    query_meta: dict[str, dict[str, object]] = {}
    cleaned = raw.strip()
    if not cleaned:
        return query_meta
    rows = json.loads(cleaned) if cleaned.startswith("[") else [json.loads(line) for line in cleaned.splitlines() if line.strip()]
    for row in rows:
        qid = str(row.get("ridx") or row.get("query_id") or row.get("id") or "")
        crimes = row.get("crime") or []
        if isinstance(crimes, str):
            crimes = [crimes]
        query_meta[qid] = {"text": str(row.get("q") or ""), "crime": [str(c) for c in crimes]}
    return query_meta


@st.cache_data(show_spinner=False)
def _load_local_lecard() -> tuple[dict[str, dict[str, object]], dict[str, dict[str, int]], dict[str, dict[str, object]]]:
    query_path = DATA_DIR / "query" / "query.json"
    query_meta = _parse_query_text(query_path.read_text(encoding="utf-8-sig")) if query_path.is_file() else {}
    label_path = DATA_DIR / "label" / "label_top30_dict.json"
    labels = json.loads(label_path.read_text(encoding="utf-8-sig")) if label_path.is_file() else {}
    translations = (
        json.loads(TRANSLATIONS_PATH.read_text(encoding="utf-8-sig")).get("queries", {})
        if TRANSLATIONS_PATH.is_file()
        else {}
    )
    return query_meta, labels, translations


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
    st.title("Legal Case Retrieval: Hybrid Ranking Demo")

    available = {name: p for name, p in DEMO_FILES.items() if p.is_file()}
    if not available:
        st.error("Missing demo JSON files in demo/. Run scripts/build_demo.py first.")
        return

    local_qmeta, local_labels, local_trans = _load_local_lecard()
    with st.sidebar:
        st.header("Dữ liệu cục bộ LeCaRD")
        st.caption(
            "Dữ liệu gốc không lưu trên Git. Đặt tệp vào `data/LeCaRD/` hoặc nạp trực tiếp tại đây:"
        )
        up_query = st.file_uploader("query.json", type=["json", "jsonl"])
        up_labels = st.file_uploader("label_top30_dict.json", type=["json"])
        up_trans = st.file_uploader("translations.json (tiếng Việt, tùy chọn)", type=["json"])
        if up_query is not None:
            local_qmeta = _parse_query_text(up_query.getvalue().decode("utf-8-sig"))
        if up_labels is not None:
            local_labels = json.loads(up_labels.getvalue().decode("utf-8-sig"))
        if up_trans is not None:
            local_trans = json.loads(up_trans.getvalue().decode("utf-8-sig")).get("queries", {})

    if not local_qmeta or not local_labels:
        st.warning(
            "Chưa tìm thấy `data/LeCaRD/query/query.json` hoặc `data/LeCaRD/label/label_top30_dict.json` trên máy "
            "(vì bộ dữ liệu gốc không đẩy lên GitHub). Bảng chỉ số và thứ hạng Top-10 vẫn hiển thị bình thường; "
            "hãy chép bộ dữ liệu vào `data/LeCaRD/` hoặc nạp file ở thanh bên trái để xem toàn văn và nhãn `0–3`."
        )

    chosen_pair = st.selectbox("Chọn cặp phương pháp", options=list(available.keys()))
    payload = json.loads(available[chosen_pair].read_text(encoding="utf-8"))
    a_name = payload.get("a_name", "BM25")
    neural_name = payload.get("neural_name", "Neural")
    rrf_label = payload.get("rrf_label", "RRF")

    summary = payload.get("summary_metrics")
    if summary:
        st.subheader("Tổng hợp kết quả đánh giá")
        st.table(
            [
                {"Phương pháp": a_name, **summary["bm25"]},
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
    qid = str(q["query_id"])
    q_info = local_qmeta.get(qid, {})
    q_labels = local_labels.get(qid, {})
    q_trans = local_trans.get(qid, {})

    crimes = ", ".join(q.get("crime") or q_info.get("crime") or [])
    st.subheader(f"Nội dung truy vấn {qid}" + (f" ({crimes})" if crimes else ""))
    if q_trans.get("query_vi"):
        st.markdown("**Bản dịch tiếng Việt (tham khảo):**")
        st.write(q_trans["query_vi"])
    q_text = q.get("text") or q_info.get("text") or "(Chưa có văn bản gốc — đặt bộ dữ liệu tại data/LeCaRD/ để xem toàn văn)"
    with st.expander("Văn bản gốc tiếng Trung", expanded=not bool(q_trans.get("query_vi"))):
        st.write(q_text)
    if q.get("analysis_note"):
        st.info(f"Phân tích NLP/LLM: {q['analysis_note']}")
    if q.get("metrics"):
        m = q["metrics"]
        st.caption(
            f"NDCG@10: {a_name}={m['bm25_ndcg10']:.4f} | {neural_name}={m['neural_ndcg10']:.4f} | "
            f"RRF={m['rrf_ndcg10']:.4f} (delta={m['delta_vs_neural']:+.4f})"
        )

    cand_trans = q_trans.get("candidates", {})
    col1, col2, col3 = st.columns(3)
    for col, title, key, is_rrf in (
        (col1, a_name, "bm25", False),
        (col2, neural_name, "neural", False),
        (col3, rrf_label, "rrf", True),
    ):
        with col:
            st.markdown(f"### {title}")
            for row in q[key]:
                cid = str(row["candidate_id"])
                rel = row.get("label") if row.get("label") is not None else q_labels.get(cid, "?")
                delta_txt = (
                    _format_delta(row.get("delta_bm25"), a_name)
                    + _format_delta(row.get("delta_neural"), neural_name)
                    if is_rrf
                    else ""
                )
                st.write(
                    f"#{row['rank']} · Case `{cid}`{delta_txt} — Nhãn: **{rel}**"
                )
                vi_excerpt = cand_trans.get(cid, {}).get("excerpt_vi") if isinstance(cand_trans, dict) else None
                if vi_excerpt or row.get("snippet"):
                    with st.expander("Xem trích đoạn tình tiết"):
                        if vi_excerpt:
                            st.write(vi_excerpt)
                        if row.get("snippet"):
                            st.caption(row["snippet"])


if __name__ == "__main__":
    main()
