# Mục lục tài liệu

Đồ án truy hồi vụ án tương tự trên LeCaRD (107 query tiếng Trung), so sánh BM25 tự cài, LEAD và KELLER theo một giao thức chung, rồi ghép ranking bằng RRF.

## Đọc theo thứ tự

1. [Giao thức đánh giá](evaluation_protocol.md): split 64/16/27, pool easy và hard, định dạng `ranking.csv`, cách tính metric.
2. [So sánh chung](experiments/so_sanh_chung.md): bảng kết quả chính của BM25, LEAD và KELLER trên Test27.
3. [RRF](rrf.md): cấu hình, kết quả Dev16 và Test27, kiểm định, chi phí.
4. [Chạy demo](demo.md): cài đặt và chạy demo Streamlit.

## Tài liệu theo phương pháp

| Phương pháp | Cách chạy | Kết quả và phân tích |
|---|---|---|
| BM25 | [bm25.md](bm25.md) | [so_sanh_chung.md](experiments/so_sanh_chung.md) |
| LEAD | [LEAD_kaggle_setup.md](LEAD_kaggle_setup.md) | [results/LEAD/README.md](../results/LEAD/README.md), [kiểm tra trùng dữ liệu train](../results/LEAD/train_lecard_overlap.md) |
| KELLER | [KELLER_ke_hoach_train.md](experiments/KELLER_ke_hoach_train.md) | [phân tích lỗi Dev16](experiments/KELLER_phan_tich_loi_dev16.md), [đối chiếu với paper](experiments/KELLER_doi_chieu_paper.md) |
| RRF | [rrf.md](rrf.md) | [phân tích lỗi Test27](experiments/RRF_phan_tich_loi.md), báo cáo của Nam: [BM25+KELLER](experiments/RRF_bm25_keller.md), [tổng hợp](experiments/RRF_final_report.md) |

`experiments/figures/` chứa ba biểu đồ dùng cho báo cáo RRF (độ nhạy α trên Dev16, so sánh Test27, chênh lệch từng query).

## Cấu trúc repo

| Thư mục | Nội dung |
|---|---|
| `scripts/` | `lecard.py` đọc dữ liệu và tạo manifest pool; `evaluate.py` chấm ranking; `convert_ranking.py` chuyển score thành ranking; `bm25.py`; `rrf.py`; `rrf_demo.py`; `lead_overlap_check.py`; các file `keller_*.py` chạy trên GPU Kaggle |
| `tests/` | Unit test (`unittest`) |
| `splits/` | Split cố định và manifest pool easy/hard; không sửa |
| `results/` | Kết quả đã commit: `bm25/train64/`, `LEAD/`, `KELLER/`, `rrf/`, và `evaluation/` (kết quả chấm bằng evaluator chung) |
| `notebooks/` | Notebook Kaggle của LEAD và KELLER; notebook KELLER chép nguyên mã từ `scripts/keller_*.py` |
| `data/`, `artifacts/` | Dữ liệu LeCaRD gốc và output trung gian; chỉ có trên máy, không đưa lên Git |

## Lệnh thường dùng

Chạy từ thư mục gốc repo:

```powershell
python -B -m unittest discover -s tests -v
python -B -m scripts.evaluate --run-dir <thư mục có ranking.csv> --subset dev|test --mode easy|hard --manifest splits/lecard_candidate_pools.json --output-dir <thư mục mới>
```

Lệnh đầy đủ của từng phương pháp nằm trong tài liệu tương ứng ở bảng trên. Môi trường `.venv-bm25` (cài `requirements-bm25.txt`) dùng cho BM25, evaluator và RRF; môi trường `.venv-demo` (cài `requirements-demo.txt`) chỉ dùng cho demo.
