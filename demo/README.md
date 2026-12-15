# Hướng dẫn chạy Demo RRF (BM25 + KELLER và BM25 + LEAD)

Thư mục `demo/` cung cấp giao diện trình chiếu kết quả thực nghiệm trên tập `test27` (`easy`):

## Cách 1: Bản HTML tĩnh (không cần cài thêm thư viện)
Mở trực tiếp bằng trình duyệt (Chrome, Edge, Firefox):
- `demo/index.html`: So sánh **BM25 | KELLER | RRF (k=60, alpha=0.25)** trên 27 truy vấn `test27` (kèm tội danh và bộ lọc 4 ca phân tích tiêu biểu).
- `demo/bm25_lead.html`: So sánh **BM25 | LEAD | RRF (k=60, alpha=0.25)** trên 27 truy vấn `test27`.

## Cách 2: Bản Streamlit
```powershell
pip install streamlit
streamlit run demo/app_streamlit.py
```

## Tạo lại dữ liệu Demo
```powershell
python scripts/build_demo.py `
  --bm25 results/bm25/train64/test27/easy/ranking.csv `
  --neural results/LEAD/test27_easy_epoch3/ranking.csv `
  --rrf results/rrf/bm25_lead/test27/easy/ranking.csv `
  --labels data/LeCaRD/label/label_top30_dict.json `
  --queries data/LeCaRD/query/query.json `
  --neural-name LEAD `
  --rrf-label "RRF (k=60, alpha=0.25)" `
  --out demo/bm25_lead.html `
  --out-json demo/bm25_lead_data.json
```
