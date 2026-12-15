# Hướng dẫn chạy Demo RRF (BM25 + KELLER)

Thư mục `demo/` cung cấp hai cách trình chiếu kết quả thực nghiệm trên tập `test27` (`easy`):

## Cách 1: Bản HTML tĩnh (không cần cài thêm thư viện)
Mở trực tiếp file `demo/index.html` bằng trình duyệt (Chrome, Edge, Firefox). File đã nhúng sẵn dữ liệu `test27` gồm nội dung truy vấn, bảng chỉ số tổng hợp, bộ lọc truy vấn cải thiện/suy giảm và top-10 của `BM25`, `KELLER` và `RRF`.

## Cách 2: Bản Streamlit
```powershell
pip install streamlit
streamlit run demo/app_streamlit.py
```

## Tạo lại dữ liệu Demo từ kết quả mới (ví dụ khi có LEAD)
```powershell
python scripts/build_demo.py `
  --bm25 results/bm25/train64/test27/easy/ranking.csv `
  --neural results/KELLER/test27_scores_step80.csv `
  --rrf results/rrf/bm25_keller/test27/easy/ranking.csv `
  --labels data/LeCaRD/label/label_top30_dict.json `
  --queries data/LeCaRD/query/query.json `
  --neural-name KELLER `
  --rrf-label "RRF (k=60, alpha=0.25)"
```
