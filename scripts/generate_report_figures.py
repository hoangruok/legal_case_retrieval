"""Generate publication-style PNG figures from real RRF/BM25/LEAD/KELLER results."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
FIG_DIR = ROOT / "docs" / "experiments" / "figures"

FONT_PATHS = [
    r"C:\Windows\Fonts\times.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
]
BOLD_FONT_PATHS = [
    r"C:\Windows\Fonts\timesbd.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = BOLD_FONT_PATHS if bold else FONT_PATHS
    for p in candidates:
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _read_summary_csv(path: Path) -> dict[str, dict[str, float]]:
    rows = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows[row["method"]] = {
                "ndcg@10": float(row["ndcg@10"]),
                "ndcg@20": float(row["ndcg@20"]),
                "ndcg@30": float(row["ndcg@30"]),
                "map": float(row["map"]),
                "p@5": float(row["p@5"]),
                "p@10": float(row["p@10"]),
            }
    return rows


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    fill: str,
    width: int = 2,
    dash: int = 8,
) -> None:
    dx = x1 - x0
    dy = y1 - y0
    dist = (dx * dx + dy * dy) ** 0.5
    if dist == 0:
        return
    steps = int(dist / (dash * 2)) + 1
    for i in range(steps):
        t0 = (i * 2 * dash) / dist
        t1 = min(1.0, ((i * 2 + 1) * dash) / dist)
        if t0 >= 1.0:
            break
        draw.line(
            [(x0 + dx * t0, y0 + dy * t0), (x0 + dx * t1, y0 + dy * t1)],
            fill=fill,
            width=width,
        )


def make_fig1_alpha_sensitivity(out_path: Path) -> None:
    """Line chart: NDCG@10 vs alpha on dev16 easy for RRF and ScoreFusion."""
    keller_rrf = _read_summary_csv(ROOT / "results/rrf/bm25_keller/dev16_sensitivity/summary_dev.csv")
    keller_score = _read_summary_csv(ROOT / "results/rrf/bm25_keller_score/dev16/summary_dev.csv")
    lead_rrf = _read_summary_csv(ROOT / "results/rrf/bm25_lead/dev16/summary_dev.csv")
    lead_score = _read_summary_csv(ROOT / "results/rrf/bm25_lead_score/dev16/summary_dev.csv")

    alphas = [0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75]
    series = [
        ("ScoreFusion (BM25 + KELLER)", [keller_score[f"ScoreFusion(alpha={a:.2f})"]["ndcg@10"] for a in alphas], "#111111", "solid", "o"),
        ("RRF (BM25 + KELLER)", [keller_rrf[f"RRF(k=60,alpha={a:.2f})"]["ndcg@10"] for a in alphas], "#1f77b4", "solid", "s"),
        ("ScoreFusion (BM25 + LEAD)", [lead_score[f"ScoreFusion(alpha={a:.2f})"]["ndcg@10"] for a in alphas], "#555555", "dashed", "^"),
        ("RRF (BM25 + LEAD)", [lead_rrf[f"RRF(k=60,alpha={a:.2f})"]["ndcg@10"] for a in alphas], "#d62728", "dashed", "D"),
    ]

    w, h = 1100, 620
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    f_title = _load_font(22, bold=True)
    f_axis = _load_font(16, bold=True)
    f_tick = _load_font(14)
    f_leg = _load_font(14)

    left, top, right, bottom = 95, 70, 1050, 480
    draw.text((left, 22), "Biến thiên NDCG@10 theo trọng số alpha trên tập Dev16 (chế độ easy)", fill="#111111", font=f_title)

    y_min, y_max = 0.70, 0.94
    def map_x(a: float) -> float:
        return left + ((a - 0.0) / 0.80) * (right - left)

    def map_y(v: float) -> float:
        return bottom - ((v - y_min) / (y_max - y_min)) * (bottom - top)

    # Grid & axes
    for tick in [0.70, 0.74, 0.78, 0.82, 0.86, 0.90, 0.94]:
        yy = map_y(tick)
        draw.line([(left, yy), (right, yy)], fill="#e5e5e5", width=1)
        draw.text((left - 55, yy - 8), f"{tick:.2f}", fill="#333333", font=f_tick)

    for a in alphas:
        xx = map_x(a)
        draw.line([(xx, top), (xx, bottom)], fill="#f0f0f0", width=1)
        draw.text((xx - 14, bottom + 10), f"{a:.2f}", fill="#333333", font=f_tick)

    draw.rectangle([(left, top), (right, bottom)], outline="#333333", width=2)
    draw.text((w // 2 - 90, bottom + 38), "Trọng số alpha cho BM25", fill="#111111", font=f_axis)
    draw.text((20, top - 28), "NDCG@10", fill="#111111", font=f_axis)

    # Reference baselines
    keller_base = keller_rrf["KELLER"]["ndcg@10"]
    lead_base = lead_rrf["LEAD"]["ndcg@10"]
    _draw_dashed_line(draw, left, map_y(keller_base), right, map_y(keller_base), "#888888", width=1, dash=6)
    draw.text((right - 165, map_y(keller_base) - 18), f"KELLER đơn lẻ ({keller_base:.4f})", fill="#555555", font=f_tick)
    _draw_dashed_line(draw, left, map_y(lead_base), right, map_y(lead_base), "#aaaaaa", width=1, dash=6)
    draw.text((right - 155, map_y(lead_base) - 18), f"LEAD đơn lẻ ({lead_base:.4f})", fill="#666666", font=f_tick)

    # Plot series
    for label, vals, color, style, _marker in series:
        pts = [(map_x(a), map_y(v)) for a, v in zip(alphas, vals)]
        for i in range(len(pts) - 1):
            if style == "solid":
                draw.line([pts[i], pts[i + 1]], fill=color, width=3)
            else:
                _draw_dashed_line(draw, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], color, width=3, dash=7)
        for px, py in pts:
            draw.ellipse([(px - 4, py - 4), (px + 4, py + 4)], fill=color, outline="white", width=1)

    # Legend box
    lx, ly = left + 15, bottom + 68
    for idx, (label, _vals, color, style, _m) in enumerate(series):
        cx = lx + (idx % 2) * 420
        cy = ly + (idx // 2) * 28
        if style == "solid":
            draw.line([(cx, cy + 8), (cx + 35, cy + 8)], fill=color, width=3)
        else:
            _draw_dashed_line(draw, cx, cy + 8, cx + 35, cy + 8, color, width=3, dash=6)
        draw.text((cx + 45, cy), label, fill="#111111", font=f_leg)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def make_fig2_test27_comparison(out_path: Path) -> None:
    """Grouped bar chart comparing NDCG@10 and MAP on test27 easy and BM25+LEAD hard."""
    keller_rrf_025 = _read_summary_csv(ROOT / "results/rrf/bm25_keller/test27/summary_test.csv")
    keller_rrf_005 = _read_summary_csv(ROOT / "results/rrf/bm25_keller/test27_alpha005/summary_test.csv")
    keller_score = _read_summary_csv(ROOT / "results/rrf/bm25_keller_score/test27/summary_test.csv")
    lead_rrf = _read_summary_csv(ROOT / "results/rrf/bm25_lead/test27/summary_test.csv")
    lead_keller = _read_summary_csv(ROOT / "results/rrf/lead_keller/test27/summary_test.csv")
    lead_score = _read_summary_csv(ROOT / "results/rrf/bm25_lead_score/test27/summary_test.csv")
    lead_hard = _read_summary_csv(ROOT / "results/rrf/bm25_lead_hard/test27/summary_test.csv")

    rrf3_meta = json.loads((ROOT / "results/rrf/bm25_lead_keller/test27/easy/metadata.json").read_text(encoding="utf-8"))
    # Read RRF3 metrics directly from summary_test.md or compute via evaluate
    from src.rrf.metrics import evaluate_rankings
    from src.rrf.schema import load_labels, load_rankings, load_split_ids

    labels = load_labels(ROOT / "data/LeCaRD/label/label_top30_dict.json")
    test_ids = load_split_ids(ROOT / "splits/lecard_split_seed42.json", "test")
    rrf3_sum = evaluate_rankings(
        load_rankings(ROOT / "results/rrf/bm25_lead_keller/test27/easy/ranking.csv"),
        labels,
        method="RRF3",
        query_ids=test_ids,
        mode="easy",
    )

    bars = [
        ("BM25\n(easy)", keller_rrf_025["BM25"]["ndcg@10"], keller_rrf_025["BM25"]["map"]),
        ("LEAD\n(easy)", lead_rrf["LEAD"]["ndcg@10"], lead_rrf["LEAD"]["map"]),
        ("RRF B+L\n(a=0.05)", lead_rrf["RRF(k=60,alpha=0.05)"]["ndcg@10"], lead_rrf["RRF(k=60,alpha=0.05)"]["map"]),
        ("Score B+L\n(easy)", lead_score["ScoreFusion(alpha=0.05)"]["ndcg@10"], lead_score["ScoreFusion(alpha=0.05)"]["map"]),
        ("KELLER\n(easy)", keller_rrf_025["KELLER"]["ndcg@10"], keller_rrf_025["KELLER"]["map"]),
        ("RRF B+K\n(a=0.05)", keller_rrf_005["RRF(k=60,alpha=0.05)"]["ndcg@10"], keller_rrf_005["RRF(k=60,alpha=0.05)"]["map"]),
        ("RRF L+K\n(a=0.50)", lead_keller["RRF(k=60,alpha=0.50)"]["ndcg@10"], lead_keller["RRF(k=60,alpha=0.50)"]["map"]),
        ("Score B+K\n(a=0.15)", keller_score["ScoreFusion(alpha=0.15)"]["ndcg@10"], keller_score["ScoreFusion(alpha=0.15)"]["map"]),
        ("RRF3\n(easy)", rrf3_sum.ndcg_10, rrf3_sum.map_score),
        ("BM25\n(hard)", lead_hard["BM25"]["ndcg@10"], lead_hard["BM25"]["map"]),
        ("LEAD\n(hard)", lead_hard["LEAD"]["ndcg@10"], lead_hard["LEAD"]["map"]),
        ("RRF B+L\n(hard)", lead_hard["RRF(k=60,alpha=0.05)"]["ndcg@10"], lead_hard["RRF(k=60,alpha=0.05)"]["map"]),
    ]

    w, h = 1280, 620
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    f_title = _load_font(21, bold=True)
    f_tick = _load_font(13)
    f_val = _load_font(12, bold=True)

    left, top, right, bottom = 80, 75, 1240, 495
    draw.text((left, 22), "So sánh NDCG@10 và MAP trên tập Test27 (chế độ easy và hard)", fill="#111111", font=f_title)

    def map_y(v: float) -> float:
        return bottom - (v / 1.0) * (bottom - top)

    for tick in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = map_y(tick)
        draw.line([(left, yy), (right, yy)], fill="#e5e5e5", width=1)
        draw.text((left - 45, yy - 8), f"{tick:.1f}", fill="#333333", font=f_tick)

    draw.rectangle([(left, top), (right, bottom)], outline="#333333", width=2)

    group_w = (right - left) / len(bars)
    bar_w = group_w * 0.34
    for idx, (label, ndcg, mp) in enumerate(bars):
        cx = left + (idx + 0.5) * group_w
        if idx == 9:
            # Separator between easy and hard
            sep_x = left + idx * group_w
            _draw_dashed_line(draw, sep_x, top, sep_x, bottom, "#666666", width=2, dash=6)

        x1_l, x1_r = cx - bar_w - 2, cx - 2
        y1_t = map_y(ndcg)
        draw.rectangle([(x1_l, y1_t), (x1_r, bottom)], fill="#2b5c8f", outline="#111111", width=1)
        draw.text((x1_l - 2, y1_t - 16), f"{ndcg:.3f}", fill="#111111", font=f_val)

        x2_l, x2_r = cx + 2, cx + bar_w + 2
        y2_t = map_y(mp)
        draw.rectangle([(x2_l, y2_t), (x2_r, bottom)], fill="#8fb3d9", outline="#111111", width=1)
        draw.text((x2_l - 2, y2_t - 16), f"{mp:.3f}", fill="#333333", font=f_val)

        for line_i, part in enumerate(label.split("\n")):
            draw.text((cx - 28, bottom + 10 + line_i * 16), part, fill="#111111", font=f_tick)

    # Legend
    draw.rectangle([(left + 20, bottom + 65), (left + 44, bottom + 81)], fill="#2b5c8f", outline="#111111")
    draw.text((left + 52, bottom + 65), "NDCG@10", fill="#111111", font=f_tick)
    draw.rectangle([(left + 155, bottom + 65), (left + 179, bottom + 81)], fill="#8fb3d9", outline="#111111")
    draw.text((left + 187, bottom + 65), "MAP", fill="#111111", font=f_tick)
    draw.text((left + 275, bottom + 65), "|  Nhãn (easy): 812 cặp; Nhãn (hard): 2.702 cặp", fill="#555555", font=f_tick)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def make_fig3_per_query_delta(out_path: Path) -> None:
    """Bar chart of per-query delta NDCG@10 for RRF(BM25+KELLER, alpha=0.25) vs KELLER."""
    pq_path = ROOT / "results/rrf/bm25_keller/test27/per_query_comparison_test_easy.csv"
    rows = []
    with pq_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append((row["query_id"], float(row["delta_ndcg@10_vs_neural"])))
    rows.sort(key=lambda x: x[1], reverse=True)

    w, h = 1150, 560
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    f_title = _load_font(21, bold=True)
    f_tick = _load_font(12)
    f_bold = _load_font(13, bold=True)

    left, top, right, bottom = 85, 70, 1105, 455
    draw.text((left, 20), "Chênh lệch NDCG@10 từng truy vấn: RRF (BM25+KELLER, alpha=0.25) so với KELLER trên Test27", fill="#111111", font=f_title)

    y_min, y_max = -0.16, 0.06
    def map_y(v: float) -> float:
        return bottom - ((v - y_min) / (y_max - y_min)) * (bottom - top)

    for tick in [-0.15, -0.10, -0.05, 0.00, 0.05]:
        yy = map_y(tick)
        draw.line([(left, yy), (right, yy)], fill="#333333" if abs(tick) < 1e-9 else "#e5e5e5", width=2 if abs(tick) < 1e-9 else 1)
        draw.text((left - 55, yy - 8), f"{tick:+.2f}", fill="#333333", font=f_tick)

    draw.rectangle([(left, top), (right, bottom)], outline="#333333", width=2)
    zero_y = map_y(0.0)
    col_w = (right - left) / len(rows)

    highlight = {"3862", "25", "4852", "1355"}
    for idx, (qid, delta) in enumerate(rows):
        cx = left + (idx + 0.5) * col_w
        x0, x1 = cx - col_w * 0.34, cx + col_w * 0.34
        y_val = map_y(delta)
        color = "#2e6f40" if delta > 1e-6 else ("#b22222" if delta < -1e-6 else "#999999")
        if delta >= 0:
            draw.rectangle([(x0, y_val), (x1, zero_y)], fill=color, outline="#111111", width=1)
        else:
            draw.rectangle([(x0, zero_y), (x1, y_val)], fill=color, outline="#111111", width=1)

        if qid in highlight:
            draw.text((cx - 15, bottom + 8), qid, fill="#111111", font=f_bold)
            dy = y_val - 18 if delta >= 0 else y_val + 4
            draw.text((cx - 18, dy), f"{delta:+.3f}", fill="#111111", font=f_tick)
        else:
            draw.text((cx - 14, bottom + 8), qid, fill="#555555", font=f_tick)

    draw.text((left, bottom + 36), "Tổng hợp 27 truy vấn: 14 truy vấn cải thiện (xanh), 5 truy vấn hòa (0), 8 truy vấn giảm (đỏ). Các ca in đậm là ca phân tích lỗi.", fill="#333333", font=f_tick)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main() -> int:
    make_fig1_alpha_sensitivity(FIG_DIR / "fig1_alpha_sensitivity_dev16.png")
    make_fig2_test27_comparison(FIG_DIR / "fig2_test27_comparison.png")
    make_fig3_per_query_delta(FIG_DIR / "fig3_per_query_delta_test27.png")
    print("Generated 3 PNG figures in", FIG_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
