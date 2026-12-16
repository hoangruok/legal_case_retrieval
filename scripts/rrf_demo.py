import json
from pathlib import Path

from scripts.evaluate import read_csv, read_json
from scripts.lecard import load_lecard


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/LeCaRD"
TRANSLATIONS = DATA / "vi/translations.json"
SPLITS = {"Test27": "test27", "Dev16": "dev16"}
MAIN_METHOD = "RRF LEAD+KELLER (chọn trọng số)"
PAIR_METHOD = "RRF BM25+KELLER"
METHODS = (
    ("BM25", "results/bm25/train64/{split}/easy", "results/evaluation/bm25_train64_{split}_easy",
     "Mô hình từ khóa do nhóm tự cài; k1, b chọn trên Dev16."),
    ("LEAD", "results/LEAD/{split}_easy_epoch3", "results/evaluation/lead_{split}_easy_epoch3",
     "Bi-encoder Lawformer; checkpoint chọn trên Dev16."),
    ("KELLER", "results/KELLER/{split}_easy_step80", "results/evaluation/keller_{split}_easy_step80",
     "SAILER kết hợp sub-fact; checkpoint chọn trên validation LeCaRDv2."),
    (MAIN_METHOD, "results/rrf/lead_keller/{split}",
     "results/evaluation/rrf_lead_keller_{split}_easy",
     "Thử trọng số LEAD 0,25; 0,5; 0,75 trên Dev16, giữ bộ có NDCG@10 cao nhất. "
     "Không dùng BM25 vì lưới ba mô hình trên Dev16 cho BM25 trọng số 0."),
    ("RRF 3 mô hình (trọng số đều)", "results/rrf/bm25_lead_keller_equal/{split}",
     "results/evaluation/rrf_bm25_lead_keller_equal_{split}_easy",
     "Ba mô hình cùng trọng số; không chọn trên dữ liệu."),
    (PAIR_METHOD, "results/rrf/bm25_keller/{split}",
     "results/evaluation/rrf_bm25_keller_{split}_easy",
     "Thử trọng số BM25 0,25; 0,5; 0,75 trên Dev16, giữ bộ có NDCG@10 cao nhất."),
    ("RRF BM25+LEAD", "results/rrf/bm25_lead/{split}",
     "results/evaluation/rrf_bm25_lead_{split}_easy",
     "Thử trọng số BM25 từ 0,05 đến 0,75 trên Dev16, giữ bộ có NDCG@10 cao nhất (alpha = 0,05)."),
)
DEFAULT_METHODS = ("BM25", "LEAD", "KELLER", MAIN_METHOD, PAIR_METHOD, "RRF BM25+LEAD")
BASE_METHODS = ("BM25", "LEAD", "KELLER")
CASE_QUERIES = ("1355", "28", "4852", "25", "3862")
CASE_STUDY_NOTES = {
    "3862": (
        "Ca điển hình RRF thắng ở BM25+KELLER (+0,0361 NDCG@10): Vụ án đa tội danh dài 655 ký tự "
        "(giam giữ trái phép và cướp tài sản). Đồng thuận giữa BM25 và KELLER đẩy các án lệ mang đủ cả hai hành vi lên đầu bảng."
    ),
    "25": (
        "Ca BM25 bổ trợ mạnh ở BM25+KELLER (+0,0271 NDCG@10): Truy vấn ngắn (196 ký tự), nêu rõ "
        "chức danh đặc thù (Bí thư chi bộ thôn) và số tiền nhận hối lộ 339.000 tệ. "
        "BM25 đạt 1,0000 giúp sửa lỗi khái quát hóa giữa hai tội danh hối lộ của KELLER."
    ),
    "1355": (
        "Ca điển hình BM25 nhiễu từ vựng ở BM25+KELLER (-0,1409 NDCG@10): Truy vấn lừa đảo tiền thuê ki-ốt "
        "đường sắt chứa nhiều từ khóa hành chính (phân cục đường sắt, nghỉ hưu), khiến BM25 (0,3482) kéo tụt KELLER (0,6508)."
    ),
    "4852": (
        "Ca BM25 nhiễu bối cảnh ở BM25+KELLER (-0,0668 NDCG@10): Truy vấn hủy hoại tài sản có phần "
        "lịch sử giao khoán đất từ năm 1985. BM25 khớp nhầm sang tranh chấp dân sự, "
        "trong khi tiểu sự kiện của KELLER lọc đúng hành vi phá hoại."
    ),
}
METRICS = ("ndcg@10", "ndcg@20", "ndcg@30", "map", "p@5", "p@10")
OUTCOMES = (("better", "cao hơn"), ("equal", "bằng"), ("worse", "thấp hơn"))
BANNER = (
    "Demo chỉ đọc ranking đã tính sẵn trong thư mục results/ (chế độ easy). "
    "Demo không chạy mô hình và không nhận truy vấn mới. "
    "Văn bản truy vấn và nhãn được đọc từ data/LeCaRD trên máy nếu có."
)
TRANSLATION_NOTE = (
    "Bản dịch tiếng Việt là bản dịch máy làm sẵn, chỉ để tham khảo; văn bản gốc tiếng Trung là căn cứ. "
    "Chỉ có cho 27 truy vấn Test27 (Dev16 chưa dịch), và mỗi candidate chỉ dịch đoạn đầu."
)
GLOSSARY = """
- **Nhãn**: mức liên quan LeCaRD gán cho mỗi candidate, từ 0 (không liên quan) đến 3 (liên quan nhất).
- **NDCG@10**: chất lượng 10 kết quả đầu, từ 0 đến 1. Candidate nhãn cao càng đứng sớm thì càng gần 1.
- **MAP, P@5, P@10**: chỉ coi nhãn 3 là liên quan. P@5 là tỷ lệ candidate nhãn 3 trong 5 kết quả đầu.
- **RRF**: ghép bảng xếp hạng của nhiều mô hình. Mỗi mô hình cộng cho candidate một điểm
  `trọng số / (60 + hạng)`, nên candidate được nhiều mô hình xếp cao sẽ đứng đầu. RRF chỉ dùng hạng,
  không dùng điểm gốc.
- **Chọn trọng số trên Dev16**: thử nhiều bộ trọng số trên 16 truy vấn dev, giữ bộ có NDCG@10 cao nhất,
  rồi dùng nguyên bộ đó cho Test27.
"""


def _resolve_run_dir(run_dir: Path) -> Path:
    if (run_dir / "ranking.csv").is_file():
        return run_dir
    easy_dir = run_dir / "easy"
    if (easy_dir / "ranking.csv").is_file():
        return easy_dir
    return run_dir


def load_method(run_dir: Path, eval_dir: Path):
    actual_dir = _resolve_run_dir(run_dir)
    rows = read_csv(actual_dir / "ranking.csv", ("query_id", "candidate_id", "rank"))
    ranking = {}
    for row in sorted(rows, key=lambda row: (row["query_id"], int(row["rank"]))):
        ranking.setdefault(row["query_id"], []).append(row["candidate_id"])
    per_query = {
        row["query_id"]: {key: float(row["ap" if key == "map" else key]) for key in METRICS}
        for row in read_csv(eval_dir / "per_query.csv", ("query_id", "ap", "ndcg@10"))
    }
    summary = read_json(eval_dir / "summary.json")
    metadata_path = actual_dir / "metadata.json"
    metadata = read_json(metadata_path) if metadata_path.is_file() else {}
    weights = metadata.get("weights")
    if weights is None and "alpha" in metadata:
        alpha = float(metadata["alpha"])
        method_str = str(metadata.get("method", ""))
        if "(" in method_str and "+" in method_str:
            inner = method_str.split("(", 1)[1].rstrip(")")
            sys_a, sys_b = [part.strip() for part in inner.split("+", 1)]
            weights = {sys_a: alpha, sys_b: round(1.0 - alpha, 6)}
    return {
        "ranking": ranking,
        "per_query": per_query,
        "mean": {key: summary["mean_metrics"][key] for key in METRICS},
        "query_ids": list(per_query),
        "weights": weights,
    }


def load_methods(root: Path, split: str):
    methods = {}
    for name, run_template, eval_template, note in METHODS:
        run_dir = _resolve_run_dir(root / run_template.format(split=split))
        eval_dir = root / eval_template.format(split=split)
        if (run_dir / "ranking.csv").is_file() and (eval_dir / "per_query.csv").is_file():
            methods[name] = {**load_method(run_dir, eval_dir), "note": note}
    return methods


def load_local_data(data_dir: Path):
    texts = {}
    query_path = data_dir / "query/query.json"
    if query_path.is_file():
        with query_path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    texts[str(row["ridx"])] = row.get("q", "")
    label_path = data_dir / "label/label_top30_dict.json"
    labels = read_json(label_path) if label_path.is_file() else {}
    return texts, labels


def load_candidate_texts(data_dir: Path):
    required = (data_dir / "query/query.json", data_dir / "label/label_top30_dict.json")
    if not all(path.is_file() for path in required) or not (data_dir / "candidates").is_dir():
        return {}
    data = load_lecard(data_dir)
    return {
        qid: {cid: candidate.text for cid, candidate in candidates.items()}
        for qid, candidates in data.candidates.items()
    }


def load_translations(path: Path):
    if not path.is_file():
        return {}
    return read_json(path).get("queries", {})


def translation_title(entry) -> str:
    source, total = (f"{entry[key]:,}".replace(",", ".") for key in ("source_chars", "total_chars"))
    return f"Bản dịch đoạn đầu ({source}/{total} ký tự gốc)"


def candidate_options(methods, names, qid: str, k: int = 10):
    best = {}
    for name in names:
        for rank, cid in enumerate(methods[name]["ranking"][qid][:k], start=1):
            best[cid] = min(best.get(cid, rank), rank)
    return sorted(best, key=lambda cid: (best[cid], int(cid)))


def candidate_label(methods, names, qid: str, cid: str, labels) -> str:
    ranks = " · ".join(
        f"{name} #{methods[name]['ranking'][qid].index(cid) + 1}" for name in names
    )
    return f"{candidate_text(cid, labels.get(qid, {}))}  |  {ranks}"


def number_text(value: float, digits: int | None = None) -> str:
    text = f"{value:.{digits}f}" if digits is not None else f"{value:g}"
    return text.replace(".", ",")


def weight_text(weights) -> str:
    if not weights:
        return "—"
    return " · ".join(f"{name} {number_text(weight)}" for name, weight in weights.items())


def method_rows(methods):
    return [
        {"Phương pháp": name, "Trọng số": weight_text(method["weights"]), "Cách tạo": method["note"]}
        for name, method in methods.items()
    ]


def outcome(methods, qid: str, method: str, reference: str):
    scores = [methods[name]["per_query"][qid]["ndcg@10"] for name in (method, reference)]
    delta = scores[0] - scores[1]
    if delta > 1e-12:
        return "better"
    if delta < -1e-12:
        return "worse"
    return "equal"


def query_groups(methods, query_ids, first: str, second: str | None):
    groups = {f"Tất cả ({len(query_ids)} truy vấn)": list(query_ids)}
    cases = [qid for qid in query_ids if qid in CASE_QUERIES]
    if cases:
        groups[f"Các truy vấn được phân tích trong tài liệu ({len(cases)} truy vấn)"] = cases
    if second:
        for key, text in OUTCOMES:
            selected = [qid for qid in query_ids if outcome(methods, qid, first, second) == key]
            groups[f"{first} {text} {second} ({len(selected)} truy vấn)"] = selected
    return groups


def query_label(methods, qid: str, first: str, second: str | None) -> str:
    names = [name for name in (first, second) if name]
    scores = " | ".join(
        f"{name}: {number_text(methods[name]['per_query'][qid]['ndcg@10'], 4)}" for name in names
    )
    return f"{qid}  (NDCG@10 {scores})"


def candidate_text(cid: str, query_labels) -> str:
    label = query_labels.get(cid)
    return cid if label is None else f"{cid} (nhãn {label})"


def top_table(methods, names, qid: str, labels, k: int = 10):
    query_labels = labels.get(qid, {})
    rows = []
    for index in range(k):
        row = {"Hạng": index + 1}
        for name in names:
            ranking = methods[name]["ranking"][qid]
            row[name] = candidate_text(ranking[index], query_labels) if index < len(ranking) else ""
        rows.append(row)
    return rows


def top_rows(methods, name: str, qid: str, labels, k: int = 10):
    query_labels = labels.get(qid, {})
    positions = {
        base: {cid: rank for rank, cid in enumerate(methods[base]["ranking"][qid], start=1)}
        for base in BASE_METHODS if base in methods and base != name
    }
    rows = []
    for rank, cid in enumerate(methods[name]["ranking"][qid][:k], start=1):
        row = {"Hạng": rank, "Candidate": cid, "Nhãn": query_labels.get(cid, "")}
        for base, ranks in positions.items():
            row[f"Hạng ở {base}"] = ranks.get(cid, "")
        rows.append(row)
    return rows


def _parse_query_upload(raw: str):
    texts = {}
    cleaned = raw.strip()
    if not cleaned:
        return texts
    rows = json.loads(cleaned) if cleaned.startswith("[") else [json.loads(line) for line in cleaned.splitlines() if line.strip()]
    for row in rows:
        qid = str(row.get("ridx") or row.get("query_id") or row.get("id") or "")
        if qid:
            texts[qid] = str(row.get("q") or "")
    return texts


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="RRF trên LeCaRD", layout="wide")
    st.title("Truy hồi vụ án tương tự: BM25, LEAD, KELLER và RRF")
    st.info(BANNER)
    with st.expander("Giải thích thuật ngữ"):
        st.markdown(GLOSSARY)
    split_label = st.radio("Tập đánh giá", list(SPLITS), horizontal=True)
    methods = load_methods(ROOT, SPLITS[split_label])
    if not methods:
        st.error("Không tìm thấy kết quả trong results/. Chạy các lệnh trong docs/rrf.md trước.")
        return
    texts, labels = load_local_data(DATA)
    translations = load_translations(TRANSLATIONS)
    with st.sidebar:
        st.header("Dữ liệu cục bộ LeCaRD")
        st.caption(
            "Dữ liệu gốc không đẩy lên Git. Đặt tệp vào `data/LeCaRD/` (theo demo/README.md) hoặc nạp trực tiếp tại đây:"
        )
        up_query = st.file_uploader("query.json", type=["json", "jsonl"])
        up_labels = st.file_uploader("label_top30_dict.json", type=["json"])
        up_trans = st.file_uploader("translations.json (tiếng Việt, tùy chọn)", type=["json"])
        if up_query is not None:
            texts = _parse_query_upload(up_query.getvalue().decode("utf-8-sig"))
        if up_labels is not None:
            labels = json.loads(up_labels.getvalue().decode("utf-8-sig"))
        if up_trans is not None:
            translations = json.loads(up_trans.getvalue().decode("utf-8-sig")).get("queries", {})
    if not texts or not labels:
        st.warning(
            "Chưa tìm thấy `data/LeCaRD/query/query.json` hoặc `data/LeCaRD/label/label_top30_dict.json` trên máy. "
            "Bảng điểm và thứ hạng vẫn hiển thị; hãy tải `data/LeCaRD/` theo hướng dẫn trong `demo/README.md` "
            "hoặc nạp file ở thanh bên trái để xem văn bản vụ án và nhãn 0–3."
        )

    st.subheader("Các phương pháp")
    st.dataframe(method_rows(methods), hide_index=True)
    chosen = st.multiselect(
        "Phương pháp hiển thị", list(methods),
        default=[name for name in DEFAULT_METHODS if name in methods],
    )
    if not chosen:
        st.warning("Chọn ít nhất một phương pháp.")
        return

    st.subheader(f"Điểm trung bình trên {split_label}")
    st.dataframe(
        [{"Phương pháp": name, **{key: round(methods[name]["mean"][key], 4) for key in METRICS}}
         for name in chosen],
        hide_index=True,
    )

    st.subheader("Chọn truy vấn")
    st.caption("So sánh hai phương pháp theo NDCG@10 của từng truy vấn, rồi lọc nhóm truy vấn.")
    left, right = st.columns(2)
    first = left.selectbox(
        "Phương pháp A", chosen,
        index=chosen.index(MAIN_METHOD) if MAIN_METHOD in chosen else 0,
    )
    others = [name for name in chosen if name != first]
    second = None
    if others:
        second = right.selectbox(
            "so với phương pháp B", others,
            index=others.index("KELLER") if "KELLER" in others else 0,
        )
    groups = query_groups(methods, methods[first]["query_ids"], first, second)
    group_ids = groups[st.selectbox("Nhóm truy vấn", list(groups))]
    if not group_ids:
        st.info("Không có truy vấn nào thuộc nhóm này.")
        return
    qid = st.selectbox(
        "Truy vấn", group_ids,
        format_func=lambda value: query_label(methods, value, first, second),
    )

    st.subheader(f"Truy vấn {qid}")
    query_translation = translations.get(qid, {})
    if texts.get(qid):
        st.write(texts[qid])
    else:
        st.caption("Không có văn bản truy vấn trên máy này (cần data/LeCaRD/query/query.json).")
    if query_translation:
        st.markdown(f"**Bản dịch tiếng Việt:** {query_translation['query_vi']}")
        st.caption(TRANSLATION_NOTE)
    elif translations:
        st.caption("Chưa có bản dịch tiếng Việt cho truy vấn này. " + TRANSLATION_NOTE)
    if qid in CASE_STUDY_NOTES:
        if PAIR_METHOD in chosen:
            st.info(f"Ghi chú phân tích lỗi cho cặp {PAIR_METHOD} (α = 0,25) so với KELLER: "
                    f"{CASE_STUDY_NOTES[qid]}")
        else:
            st.caption(f"Truy vấn này có ghi chú phân tích lỗi cho cặp {PAIR_METHOD}; "
                       "bật phương pháp đó để xem.")
    if not labels:
        st.caption("Không có file nhãn trên máy này; nhãn để trống.")
    st.dataframe(
        [{"Phương pháp": name,
          **{key: round(methods[name]["per_query"][qid][key], 4) for key in METRICS}}
         for name in chosen],
        hide_index=True,
    )
    st.markdown("**Top 10 của từng phương pháp**")
    st.dataframe(top_table(methods, chosen, qid, labels), hide_index=True)
    st.markdown("**Chi tiết: hạng của mỗi candidate trong top 10 ở BM25, LEAD và KELLER**")
    for tab, name in zip(st.tabs(chosen), chosen):
        with tab:
            st.dataframe(top_rows(methods, name, qid, labels), hide_index=True)

    @st.cache_resource(show_spinner="Đang đọc văn bản candidate từ data/LeCaRD...")
    def cached_candidate_texts():
        return load_candidate_texts(DATA)

    candidate_texts = cached_candidate_texts().get(qid, {})

    st.subheader("Đối chiếu nhanh: Án lệ Nhãn 3 vs. Nhãn 0–1")
    query_labels = labels.get(qid, {})
    if not query_labels:
        st.caption("Chưa có file nhãn `label_top30_dict.json` để lọc án lệ Nhãn 3 và Nhãn 0–1.")
    else:
        pool_cids = candidate_options(methods, chosen, qid, k=10)
        high_cids = [c for c in pool_cids if query_labels.get(c) == 3][:2]
        if not high_cids:
            high_cids = [c for c in pool_cids if query_labels.get(c) == 2][:2]
        low_cids = [c for c in pool_cids if query_labels.get(c) in (0, 1)][:2]
        c_high, c_low = st.columns(2)
        with c_high:
            st.markdown("**Án lệ liên quan cao (Nhãn 2–3)**")
            if not high_cids:
                st.caption("Không có án lệ Nhãn 2–3 trong Top-10 của các phương pháp đang hiển thị.")
            for c_item in high_cids:
                st.markdown(f"- **{candidate_label(methods, chosen, qid, c_item, labels)}**")
                c_trans = query_translation.get("candidates", {}).get(c_item)
                if c_trans and c_trans.get("vi"):
                    st.write(c_trans["vi"])
                elif candidate_texts.get(c_item):
                    raw_t = candidate_texts[c_item]
                    st.caption(raw_t[:360] + ("..." if len(raw_t) > 360 else ""))
                else:
                    st.caption("Chưa có văn bản/bản dịch cho candidate này.")
        with c_low:
            st.markdown("**Án lệ ít/không liên quan (Nhãn 0–1)**")
            if not low_cids:
                st.caption("Không có án lệ Nhãn 0–1 trong Top-10 của các phương pháp đang hiển thị.")
            for c_item in low_cids:
                st.markdown(f"- **{candidate_label(methods, chosen, qid, c_item, labels)}**")
                c_trans = query_translation.get("candidates", {}).get(c_item)
                if c_trans and c_trans.get("vi"):
                    st.write(c_trans["vi"])
                elif candidate_texts.get(c_item):
                    raw_t = candidate_texts[c_item]
                    st.caption(raw_t[:360] + ("..." if len(raw_t) > 360 else ""))
                else:
                    st.caption("Chưa có văn bản/bản dịch cho candidate này.")

    st.subheader("Đọc nội dung candidate để kiểm chứng")

    if not candidate_texts:
        st.caption("Không có văn bản candidate trên máy này (cần data/LeCaRD/candidates).")
        return
    st.caption(
        "Danh sách gồm mọi candidate nằm trong top 10 của ít nhất một phương pháp đang hiển thị, "
        "xếp theo hạng tốt nhất. Số sau dấu # là hạng ở từng phương pháp."
    )
    cid = st.selectbox(
        "Candidate", candidate_options(methods, chosen, qid),
        format_func=lambda value: candidate_label(methods, chosen, qid, value, labels),
    )
    left, right = st.columns([1, 2])
    with left:
        st.markdown(f"**Truy vấn {qid}**")
        st.write(texts.get(qid, "Không có văn bản truy vấn trên máy này."))
        if query_translation:
            st.markdown("**Bản dịch tiếng Việt**")
            st.write(query_translation["query_vi"])
    with right:
        text = candidate_texts.get(cid, "")
        st.markdown(f"**Candidate {candidate_text(cid, labels.get(qid, {}))}**, {len(text):,} ký tự")
        candidate_translation = query_translation.get("candidates", {}).get(cid)
        if candidate_translation:
            st.markdown(f"**{translation_title(candidate_translation)}**")
            st.info(candidate_translation["vi"])
        elif translations:
            st.caption("Chưa có bản dịch cho candidate này.")
        st.text_area("Nội dung vụ án (trường ajjbqk)", text, height=450, disabled=True,
                     key=f"candidate_{qid}_{cid}")


if __name__ == "__main__":
    main()
