"""Generate a self-contained static HTML demo and JSON payload for any two-system RRF comparison."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rrf.metrics import evaluate_per_query, evaluate_rankings
from src.rrf.schema import LabelMap, RankingMap, load_labels, load_rankings, normalize_id

CASE_STUDY_NOTES: dict[tuple[str, str], dict[str, str]] = {
    ("bm25", "keller"): {
        "3862": (
            "Ca điển hình RRF thắng (+0.0361 NDCG@10): Vụ án đa tội danh dài 655 ký tự "
            "(giam giữ trái phép và cướp tài sản). Đồng thuận giữa BM25 và KELLER đẩy các "
            "án lệ mang đủ cả hai hành vi lên đầu bảng."
        ),
        "25": (
            "Ca BM25 bổ trợ mạnh (+0.0271 NDCG@10): Truy vấn ngắn (196 ký tự), nêu rõ "
            "chức danh đặc thù (Bí thư chi bộ thôn) và số tiền nhận hối lộ 339.000 tệ. "
            "BM25 đạt 1.0000 giúp sửa lỗi khái quát hóa giữa hai tội danh hối lộ của KELLER."
        ),
        "1355": (
            "Ca điển hình RRF thua (-0.1409 NDCG@10): Truy vấn lừa đảo tiền thuê ki-ốt "
            "đường sắt chứa nhiều từ khóa hành chính (phân cục đường sắt, nghỉ hưu). "
            "BM25 bị nhiễu từ vựng (0.3482) nên kéo tụt kết quả đúng của KELLER (0.6508)."
        ),
        "4852": (
            "Ca BM25 nhiễu bối cảnh (-0.0668 NDCG@10): Truy vấn hủy hoại tài sản có phần "
            "lịch sử giao khoán đất từ năm 1985. BM25 khớp nhầm sang tranh chấp dân sự, "
            "trong khi sub-facts của KELLER lọc đúng hành vi phá hoại."
        ),
    }
}


def _load_query_meta(query_path: Path | None) -> dict[str, dict[str, object]]:
    if query_path is None or not query_path.exists():
        return {}
    meta: dict[str, dict[str, object]] = {}
    raw_text = query_path.read_text(encoding="utf-8-sig").strip()
    if not raw_text:
        return {}
    if raw_text.startswith("["):
        rows = json.loads(raw_text)
    else:
        rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    for row in rows:
        raw_qid = row.get("ridx")
        if raw_qid is None:
            raw_qid = row.get("query_id")
        if raw_qid is None:
            raw_qid = row.get("id")
        qid = normalize_id(raw_qid)
        crimes = row.get("crime") or []
        if isinstance(crimes, str):
            crimes = [crimes]
        meta[qid] = {
            "text": str(row.get("q") or row.get("q_short") or row.get("text") or ""),
            "crime": [str(c) for c in crimes],
        }
    return meta


def _load_candidate_snippets(
    candidates_dir: Path | None,
    needed_pairs: set[tuple[str, str]],
    max_chars: int = 260,
) -> dict[tuple[str, str], dict[str, str]]:
    """Optionally load candidate title and fact snippet from local LeCaRD files or zips."""
    if candidates_dir is None or not candidates_dir.exists() or not needed_pairs:
        return {}
    snippets: dict[tuple[str, str], dict[str, str]] = {}

    for json_file in candidates_dir.rglob("*.json"):
        qid = json_file.parent.name
        cid = json_file.stem
        key = (qid, cid)
        if key in needed_pairs and key not in snippets:
            try:
                data = json.loads(json_file.read_text(encoding="utf-8-sig"))
                fact = str(data.get("ajjbqk") or "").strip()
                if len(fact) > max_chars:
                    fact = fact[:max_chars].rstrip() + "..."
                snippets[key] = {
                    "title": str(data.get("ajName") or "").strip(),
                    "snippet": fact,
                }
            except (OSError, json.JSONDecodeError):
                continue

    for zip_path in sorted(candidates_dir.glob("*.zip")):
        if len(snippets) == len(needed_pairs):
            break
        try:
            with ZipFile(zip_path) as zf:
                for member in zf.namelist():
                    p = Path(member)
                    if p.suffix != ".json":
                        continue
                    key = (p.parent.name, p.stem)
                    if key in needed_pairs and key not in snippets:
                        data = json.loads(zf.read(member).decode("utf-8-sig", errors="replace"))
                        fact = str(data.get("ajjbqk") or "").strip()
                        if len(fact) > max_chars:
                            fact = fact[:max_chars].rstrip() + "..."
                        snippets[key] = {
                            "title": str(data.get("ajName") or "").strip(),
                            "snippet": fact,
                        }
        except (OSError, KeyError, json.JSONDecodeError):
            continue
    return snippets


def build_demo_payload(
    bm25: RankingMap,
    neural: RankingMap,
    rrf: RankingMap,
    labels: LabelMap | None = None,
    query_meta: dict[str, dict[str, object]] | None = None,
    candidates_dir: Path | None = None,
    a_name: str = "BM25",
    neural_name: str = "Neural",
    rrf_label: str = "RRF",
    top_k: int = 10,
    include_raw: bool = False,
) -> dict[str, object]:
    """Build JSON payload consumed by both the static HTML demo and Streamlit app."""
    common_qids = [qid for qid in rrf.keys() if qid in bm25 and qid in neural]
    label_map = labels or {}
    qmeta_map = query_meta or {}
    pair_notes = CASE_STUDY_NOTES.get((a_name.lower(), neural_name.lower()), {})

    cand_snippets: dict[tuple[str, str], dict[str, str]] = {}
    if include_raw:
        needed_pairs: set[tuple[str, str]] = set()
        for qid in common_qids:
            for rmap in (bm25, neural, rrf):
                for item in rmap[qid][:top_k]:
                    needed_pairs.add((qid, item.candidate_id))
        cand_snippets = _load_candidate_snippets(candidates_dir, needed_pairs)

    summary_metrics: dict[str, dict[str, float]] | None = None
    pq_a_map = {}
    pq_b_map = {}
    pq_rrf_map = {}

    if label_map and all(qid in label_map for qid in common_qids) and common_qids:
        a_sum = evaluate_rankings(bm25, label_map, method=a_name, query_ids=common_qids, mode="easy")
        b_sum = evaluate_rankings(
            neural, label_map, method=neural_name, query_ids=common_qids, mode="easy"
        )
        r_sum = evaluate_rankings(
            rrf, label_map, method=rrf_label, query_ids=common_qids, mode="easy"
        )
        summary_metrics = {
            "bm25": {
                "ndcg@10": round(a_sum.ndcg_10, 4),
                "ndcg@30": round(a_sum.ndcg_30, 4),
                "map": round(a_sum.map_score, 4),
                "p@5": round(a_sum.p_5, 4),
            },
            "neural": {
                "ndcg@10": round(b_sum.ndcg_10, 4),
                "ndcg@30": round(b_sum.ndcg_30, 4),
                "map": round(b_sum.map_score, 4),
                "p@5": round(b_sum.p_5, 4),
            },
            "rrf": {
                "ndcg@10": round(r_sum.ndcg_10, 4),
                "ndcg@30": round(r_sum.ndcg_30, 4),
                "map": round(r_sum.map_score, 4),
                "p@5": round(r_sum.p_5, 4),
            },
        }
        pq_a_map = {
            m.query_id: m for m in evaluate_per_query(bm25, label_map, query_ids=common_qids, mode="easy")
        }
        pq_b_map = {
            m.query_id: m
            for m in evaluate_per_query(neural, label_map, query_ids=common_qids, mode="easy")
        }
        pq_rrf_map = {
            m.query_id: m for m in evaluate_per_query(rrf, label_map, query_ids=common_qids, mode="easy")
        }

    queries_payload: list[dict[str, object]] = []
    for qid in common_qids:
        a_rank_of = {item.candidate_id: item.rank for item in bm25[qid]}
        b_rank_of = {item.candidate_id: item.rank for item in neural[qid]}
        q_labels = label_map.get(qid, {})

        def _serialize(items, source: str):
            rows = []
            for item in items[:top_k]:
                cid = item.candidate_id
                rel = q_labels.get(cid) if include_raw else None
                snip = cand_snippets.get((qid, cid), {}) if include_raw else {}
                row = {
                    "candidate_id": cid,
                    "rank": item.rank,
                    "score": round(item.score, 6) if item.score is not None else None,
                    "label": rel,
                    "title": snip.get("title", ""),
                    "snippet": snip.get("snippet", ""),
                }
                if source == "rrf":
                    ra = a_rank_of.get(cid)
                    rb = b_rank_of.get(cid)
                    row["delta_bm25"] = (ra - item.rank) if ra is not None else None
                    row["delta_neural"] = (rb - item.rank) if rb is not None else None
                rows.append(row)
            return rows

        q_metrics = None
        outcome = "all"
        if qid in pq_rrf_map:
            a_m = pq_a_map[qid]
            b_m = pq_b_map[qid]
            r_m = pq_rrf_map[qid]
            delta = round(r_m.ndcg_10 - b_m.ndcg_10, 6)
            if delta > 1e-6:
                outcome = "win"
            elif delta < -1e-6:
                outcome = "loss"
            else:
                outcome = "tie"
            q_metrics = {
                "bm25_ndcg10": round(a_m.ndcg_10, 4),
                "neural_ndcg10": round(b_m.ndcg_10, 4),
                "rrf_ndcg10": round(r_m.ndcg_10, 4),
                "delta_vs_neural": round(delta, 4),
                "bm25_map": round(a_m.map_score, 4),
                "neural_map": round(b_m.map_score, 4),
                "rrf_map": round(r_m.map_score, 4),
            }

        info = qmeta_map.get(qid, {}) if include_raw else {}
        queries_payload.append(
            {
                "query_id": qid,
                "crime": info.get("crime", []) if include_raw else [],
                "text": info.get("text", "") if include_raw else "",
                "analysis_note": pair_notes.get(qid, ""),
                "outcome": outcome,
                "metrics": q_metrics,
                "bm25": _serialize(bm25[qid], "bm25"),
                "neural": _serialize(neural[qid], "neural"),
                "rrf": _serialize(rrf[qid], "rrf"),
            }
        )

    return {
        "a_name": a_name,
        "neural_name": neural_name,
        "rrf_label": rrf_label,
        "top_k": top_k,
        "query_count": len(queries_payload),
        "summary_metrics": summary_metrics,
        "queries": queries_payload,
    }


def render_demo_html(payload: dict[str, object]) -> str:
    """Render a zero-dependency standalone HTML page."""
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    a_name = str(payload.get("a_name", "BM25"))
    neural_name = str(payload.get("neural_name", "Neural"))
    rrf_label = str(payload.get("rrf_label", "RRF"))
    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>LeCaRD RRF Retrieval Demo ({a_name} + {neural_name})</title>
  <style>
    :root {{
      --bg: #f6f8fa; --card: #ffffff; --border: #d0d7de;
      --text: #1f2328; --muted: #57606a; --accent: #0969da;
      --rel3: #1a7f37; --rel2: #0969da; --rel1: #9a6700; --rel0: #6e7781;
    }}
    body {{ font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 24px; }}
    .container {{ max-width: 1240px; margin: 0 auto; }}
    .header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 16px; }}
    .controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
    select {{ padding: 8px 12px; font-size: 14px; border: 1px solid var(--border); border-radius: 6px; background: var(--card); }}
    .summary-table {{ width: 100%; border-collapse: collapse; background: var(--card); border: 1px solid var(--border); border-radius: 8px; margin-bottom: 16px; overflow: hidden; font-size: 13px; }}
    .summary-table th, .summary-table td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: center; }}
    .summary-table th:first-child, .summary-table td:first-child {{ text-align: left; font-weight: 600; }}
    .query-box {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 16px; margin-bottom: 16px; line-height: 1.55; }}
    .crime-tag {{ display: inline-block; padding: 2px 8px; border-radius: 6px; background: #ddf4ff; color: #0969da; font-size: 12px; font-weight: 600; margin-left: 6px; }}
    .note-box {{ margin-top: 10px; padding: 10px 12px; background: #f6f8fa; border-left: 3px solid var(--accent); font-size: 13px; color: var(--text); }}
    .q-metrics {{ display: flex; flex-wrap: wrap; gap: 14px; margin-top: 10px; padding-top: 10px; border-top: 1px solid #eaeef2; font-size: 13px; color: var(--muted); }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 16px; }}
    .col {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 14px; }}
    .col h3 {{ margin: 0 0 12px; font-size: 16px; border-bottom: 1px solid var(--border); padding-bottom: 8px; }}
    .item {{ padding: 8px 0; border-bottom: 1px dashed #eaeef2; font-size: 13px; }}
    .item:last-child {{ border-bottom: none; }}
    .item-head {{ display: flex; justify-content: space-between; align-items: center; }}
    .snip {{ margin-top: 4px; font-size: 12px; color: var(--muted); line-height: 1.45; }}
    .badge {{ padding: 2px 7px; border-radius: 12px; color: #fff; font-weight: 600; font-size: 11px; }}
    .rel-3 {{ background: var(--rel3); }} .rel-2 {{ background: var(--rel2); }}
    .rel-1 {{ background: var(--rel1); }} .rel-0 {{ background: var(--rel0); }}
    .rel-none {{ background: #afb8c1; }}
    .delta {{ font-size: 11px; color: var(--muted); margin-left: 6px; }}
    .up {{ color: var(--rel3); font-weight: 600; }} .down {{ color: #cf222e; font-weight: 600; }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <h2 style="margin:0;">Legal Case Retrieval — RRF Comparison Demo</h2>
        <div style="color:var(--muted);font-size:13px;">So sánh Top-{payload["top_k"]} giữa {a_name}, {neural_name} và {rrf_label} ({payload["query_count"]} truy vấn)</div>
      </div>
      <div class="controls">
        <label for="fselect"><strong>Lọc kết quả:</strong></label>
        <select id="fselect">
          <option value="all">Tất cả truy vấn</option>
          <option value="case">Ca phân tích tiêu biểu (Case Study)</option>
          <option value="win">RRF cải thiện NDCG@10</option>
          <option value="tie">Hòa NDCG@10</option>
          <option value="loss">RRF giảm NDCG@10</option>
        </select>
        <label for="qselect"><strong>Query ID:</strong></label>
        <select id="qselect"></select>
      </div>
    </div>
    <div id="summary-container"></div>
    <div class="query-box">
      <div><strong>Nội dung truy vấn:</strong><span id="qcrime"></span></div>
      <p id="qtext" style="margin:8px 0 0;white-space:pre-wrap;"></p>
      <div id="qnote"></div>
      <div id="qmetrics" class="q-metrics"></div>
    </div>
    <div class="grid">
      <div class="col"><h3>{a_name}</h3><div id="col-bm25"></div></div>
      <div class="col"><h3>{neural_name}</h3><div id="col-neural"></div></div>
      <div class="col"><h3>{rrf_label}</h3><div id="col-rrf"></div></div>
    </div>
  </div>
  <script>
    const PAYLOAD = {data_json};
    const filterEl = document.getElementById("fselect");
    const selectEl = document.getElementById("qselect");

    function renderSummary() {{
      const sm = PAYLOAD.summary_metrics;
      if (!sm) return;
      document.getElementById("summary-container").innerHTML = `
        <table class="summary-table">
          <thead>
            <tr><th>Phương pháp</th><th>NDCG@10</th><th>NDCG@30</th><th>MAP</th><th>P@5</th></tr>
          </thead>
          <tbody>
            <tr><td>${{PAYLOAD.a_name}}</td><td>${{sm.bm25["ndcg@10"].toFixed(4)}}</td><td>${{sm.bm25["ndcg@30"].toFixed(4)}}</td><td>${{sm.bm25.map.toFixed(4)}}</td><td>${{sm.bm25["p@5"].toFixed(4)}}</td></tr>
            <tr><td>${{PAYLOAD.neural_name}}</td><td>${{sm.neural["ndcg@10"].toFixed(4)}}</td><td>${{sm.neural["ndcg@30"].toFixed(4)}}</td><td>${{sm.neural.map.toFixed(4)}}</td><td>${{sm.neural["p@5"].toFixed(4)}}</td></tr>
            <tr><td>${{PAYLOAD.rrf_label}}</td><td>${{sm.rrf["ndcg@10"].toFixed(4)}}</td><td>${{sm.rrf["ndcg@30"].toFixed(4)}}</td><td>${{sm.rrf.map.toFixed(4)}}</td><td>${{sm.rrf["p@5"].toFixed(4)}}</td></tr>
          </tbody>
        </table>`;
    }}

    function badge(label) {{
      if (label === null || label === undefined) return '<span class="badge rel-none">N/A</span>';
      return `<span class="badge rel-${{label}}">Nhãn ${{label}}</span>`;
    }}

    function fmtDelta(val, tag) {{
      if (val === null || val === undefined) return "";
      if (val > 0) return `<span class="delta up">${{tag}} ▲+${{val}}</span>`;
      if (val < 0) return `<span class="delta down">${{tag}} ▼${{val}}</span>`;
      return `<span class="delta">${{tag}} =0</span>`;
    }}

    function renderList(elId, rows, isRrf) {{
      const el = document.getElementById(elId);
      el.innerHTML = rows.map(r => {{
        const deltas = isRrf ? fmtDelta(r.delta_bm25, PAYLOAD.a_name) + fmtDelta(r.delta_neural, PAYLOAD.neural_name) : "";
        const details = r.snippet ? `<details class="snip"><summary>Xem trích đoạn tình tiết</summary><p style="margin:4px 0 0;">${{r.snippet}}</p></details>` : "";
        return `<div class="item">
          <div class="item-head">
            <div><strong>#${{r.rank}}</strong> · Case <code>${{r.candidate_id}}</code>${{deltas}}</div>
            <div>${{badge(r.label)}}</div>
          </div>
          ${{details}}
        </div>`;
      }}).join("");
    }}

    let visibleQueries = PAYLOAD.queries;

    function populateSelect() {{
      const mode = filterEl.value;
      if (mode === "all") {{
        visibleQueries = PAYLOAD.queries;
      }} else if (mode === "case") {{
        visibleQueries = PAYLOAD.queries.filter(q => Boolean(q.analysis_note));
      }} else {{
        visibleQueries = PAYLOAD.queries.filter(q => q.outcome === mode);
      }}
      selectEl.innerHTML = "";
      visibleQueries.forEach((q, idx) => {{
        const opt = document.createElement("option");
        opt.value = idx;
        const suffix = q.metrics ? ` (Δ=${{q.metrics.delta_vs_neural >= 0 ? "+" : ""}}${{q.metrics.delta_vs_neural.toFixed(4)}})` : "";
        opt.textContent = "Query " + q.query_id + suffix;
        selectEl.appendChild(opt);
      }});
      if (visibleQueries.length > 0) render(0);
    }}

    function render(idx) {{
      const q = visibleQueries[idx];
      if (!q) return;
      document.getElementById("qcrime").innerHTML = (q.crime || []).map(c => `<span class="crime-tag">${{c}}</span>`).join("");
      document.getElementById("qtext").textContent = q.text;
      document.getElementById("qnote").innerHTML = q.analysis_note
        ? `<div class="note-box"><strong>Phân tích NLP/LLM:</strong> ${{q.analysis_note}}</div>`
        : "";
      const qm = document.getElementById("qmetrics");
      if (q.metrics) {{
        const sign = q.metrics.delta_vs_neural >= 0 ? "+" : "";
        qm.innerHTML = `
          <span><strong>NDCG@10:</strong> ${{PAYLOAD.a_name}}=${{q.metrics.bm25_ndcg10.toFixed(4)}} | ${{PAYLOAD.neural_name}}=${{q.metrics.neural_ndcg10.toFixed(4)}} | RRF=${{q.metrics.rrf_ndcg10.toFixed(4)}} (${{sign}}${{q.metrics.delta_vs_neural.toFixed(4)}})</span>
          <span><strong>MAP:</strong> ${{PAYLOAD.a_name}}=${{q.metrics.bm25_map.toFixed(4)}} | ${{PAYLOAD.neural_name}}=${{q.metrics.neural_map.toFixed(4)}} | RRF=${{q.metrics.rrf_map.toFixed(4)}}</span>`;
      }} else {{
        qm.innerHTML = "";
      }}
      renderList("col-bm25", q.bm25, false);
      renderList("col-neural", q.neural, false);
      renderList("col-rrf", q.rrf, true);
    }}

    filterEl.addEventListener("change", populateSelect);
    selectEl.addEventListener("change", e => render(Number(e.target.value)));
    renderSummary();
    populateSelect();
  </script>
</body>
</html>
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build static HTML demo and JSON payload for RRF.")
    parser.add_argument("--bm25", type=Path, required=True, help="First ranking file (e.g., BM25 or LEAD)")
    parser.add_argument("--neural", type=Path, required=True, help="Second ranking file (e.g., KELLER or LEAD)")
    parser.add_argument("--rrf", type=Path, required=True, help="Fused RRF ranking file")
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--queries", type=Path, default=None)
    parser.add_argument("--candidates-dir", type=Path, default=ROOT / "data" / "LeCaRD" / "candidates")
    parser.add_argument("--a-name", type=str, default="BM25")
    parser.add_argument("--neural-name", type=str, default="KELLER")
    parser.add_argument("--rrf-label", type=str, default="RRF (k=60, alpha=0.25)")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--include-raw",
        action="store_true",
        help="Include raw query text, crime tags, candidate labels and snippets in output JSON/HTML (keep off for Git).",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "demo" / "index.html")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional path to save demo_data.json for Streamlit app",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    bm25 = load_rankings(args.bm25)
    neural = load_rankings(args.neural)
    rrf = load_rankings(args.rrf)
    labels = load_labels(args.labels) if args.labels and args.labels.exists() else None
    qmeta = _load_query_meta(args.queries)

    payload = build_demo_payload(
        bm25,
        neural,
        rrf,
        labels=labels,
        query_meta=qmeta,
        candidates_dir=args.candidates_dir,
        a_name=args.a_name,
        neural_name=args.neural_name,
        rrf_label=args.rrf_label,
        top_k=args.top_k,
        include_raw=args.include_raw,
    )
    html = render_demo_html(payload)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")

    json_out = args.out_json or (args.out.parent / "demo_data.json")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated demo at {args.out} and {json_out} ({len(payload['queries'])} queries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
