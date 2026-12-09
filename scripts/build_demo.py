"""Generate a self-contained static HTML demo comparing BM25, Neural, and RRF."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rrf.schema import LabelMap, RankingMap, load_labels, load_rankings, normalize_id


def _load_query_texts(query_path: Path | None) -> dict[str, str]:
    if query_path is None or not query_path.exists():
        return {}
    texts: dict[str, str] = {}
    raw_text = query_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return {}
    if raw_text.startswith("["):
        rows = json.loads(raw_text)
    else:
        rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    for row in rows:
        qid = normalize_id(row.get("ridx") or row.get("query_id") or row.get("id"))
        texts[qid] = str(row.get("q") or row.get("q_short") or row.get("text") or "")
    return texts


def build_demo_payload(
    bm25: RankingMap,
    neural: RankingMap,
    rrf: RankingMap,
    labels: LabelMap | None = None,
    query_texts: dict[str, str] | None = None,
    top_k: int = 10,
) -> dict[str, object]:
    """Build JSON payload consumed by the static HTML demo."""
    common_qids = [qid for qid in rrf.keys() if qid in bm25 and qid in neural]
    queries_payload: list[dict[str, object]] = []
    label_map = labels or {}
    qtext_map = query_texts or {}

    for qid in common_qids:
        bm25_rank_of = {item.candidate_id: item.rank for item in bm25[qid]}
        neural_rank_of = {item.candidate_id: item.rank for item in neural[qid]}
        q_labels = label_map.get(qid, {})

        def _serialize(items, source: str):
            rows = []
            for item in items[:top_k]:
                cid = item.candidate_id
                rel = q_labels.get(cid)
                row = {
                    "candidate_id": cid,
                    "rank": item.rank,
                    "score": round(item.score, 6) if item.score is not None else None,
                    "label": rel,
                }
                if source == "rrf":
                    rb = bm25_rank_of.get(cid)
                    rn = neural_rank_of.get(cid)
                    row["delta_bm25"] = (rb - item.rank) if rb is not None else None
                    row["delta_neural"] = (rn - item.rank) if rn is not None else None
                rows.append(row)
            return rows

        queries_payload.append(
            {
                "query_id": qid,
                "text": qtext_map.get(qid, "(Chưa nạp nội dung văn bản query.json)"),
                "bm25": _serialize(bm25[qid], "bm25"),
                "neural": _serialize(neural[qid], "neural"),
                "rrf": _serialize(rrf[qid], "rrf"),
            }
        )

    return {"top_k": top_k, "queries": queries_payload}


def render_demo_html(payload: dict[str, object], neural_name: str = "Neural") -> str:
    """Render a zero-dependency standalone HTML page."""
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>LeCaRD RRF Retrieval Demo</title>
  <style>
    :root {{
      --bg: #f6f8fa; --card: #ffffff; --border: #d0d7de;
      --text: #1f2328; --muted: #57606a; --accent: #0969da;
      --rel3: #1a7f37; --rel2: #0969da; --rel1: #9a6700; --rel0: #6e7781;
    }}
    body {{ font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 24px; }}
    .container {{ max-width: 1200px; margin: 0 auto; }}
    .header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 16px; }}
    select {{ padding: 8px 12px; font-size: 14px; border: 1px solid var(--border); border-radius: 6px; background: var(--card); }}
    .query-box {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 16px; margin-bottom: 20px; line-height: 1.5; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }}
    .col {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 14px; }}
    .col h3 {{ margin: 0 0 12px; font-size: 16px; border-bottom: 1px solid var(--border); padding-bottom: 8px; }}
    .item {{ display: flex; justify-content: space-between; align-items: center; padding: 8px 0; border-bottom: 1px dashed #eaeef2; font-size: 13px; }}
    .item:last-child {{ border-bottom: none; }}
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
        <div style="color:var(--muted);font-size:13px;">So sánh Top-K giữa BM25, {neural_name} và Reciprocal Rank Fusion (RRF)</div>
      </div>
      <div>
        <label for="qselect"><strong>Chọn Query ID:</strong> </label>
        <select id="qselect"></select>
      </div>
    </div>
    <div class="query-box">
      <strong>Nội dung truy vấn:</strong>
      <p id="qtext" style="margin:8px 0 0;white-space:pre-wrap;"></p>
    </div>
    <div class="grid">
      <div class="col"><h3>BM25</h3><div id="col-bm25"></div></div>
      <div class="col"><h3>{neural_name}</h3><div id="col-neural"></div></div>
      <div class="col"><h3>RRF (Kết hợp)</h3><div id="col-rrf"></div></div>
    </div>
  </div>
  <script>
    const PAYLOAD = {data_json};
    const select = document.getElementById("qselect");
    PAYLOAD.queries.forEach((q, idx) => {{
      const opt = document.createElement("option");
      opt.value = idx;
      opt.textContent = "Query " + q.query_id;
      select.appendChild(opt);
    }});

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
        const deltas = isRrf ? fmtDelta(r.delta_bm25, "BM25") + fmtDelta(r.delta_neural, "NN") : "";
        return `<div class="item">
          <div><strong>#${{r.rank}}</strong> · Case <code>${{r.candidate_id}}</code>${{deltas}}</div>
          <div>${{badge(r.label)}}</div>
        </div>`;
      }}).join("");
    }}

    function render(idx) {{
      const q = PAYLOAD.queries[idx];
      if (!q) return;
      document.getElementById("qtext").textContent = q.text;
      renderList("col-bm25", q.bm25, false);
      renderList("col-neural", q.neural, false);
      renderList("col-rrf", q.rrf, true);
    }}

    select.addEventListener("change", e => render(Number(e.target.value)));
    if (PAYLOAD.queries.length > 0) render(0);
  </script>
</body>
</html>
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build static HTML demo for RRF results.")
    parser.add_argument("--bm25", type=Path, required=True)
    parser.add_argument("--neural", type=Path, required=True)
    parser.add_argument("--rrf", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--queries", type=Path, default=None)
    parser.add_argument("--neural-name", type=str, default="Neural")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--out", type=Path, default=ROOT / "demo" / "index.html")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    bm25 = load_rankings(args.bm25)
    neural = load_rankings(args.neural)
    rrf = load_rankings(args.rrf)
    labels = load_labels(args.labels) if args.labels and args.labels.exists() else None
    qtexts = _load_query_texts(args.queries)

    payload = build_demo_payload(bm25, neural, rrf, labels=labels, query_texts=qtexts, top_k=args.top_k)
    html = render_demo_html(payload, neural_name=args.neural_name)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"Generated demo at {args.out} ({len(payload['queries'])} queries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
