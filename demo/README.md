# Hướng dẫn chạy Demo RRF

Thư mục `demo/` cung cấp giao diện trình chiếu kết quả thực nghiệm trên tập `test27` (`easy`).

## 1. Chuẩn bị dữ liệu cục bộ (để hiện văn bản gốc và nhãn 0–3)

Do bộ dữ liệu gốc LeCaRD không được đẩy lên GitHub, khi mới kéo code về máy bạn cần đặt dữ liệu vào `data/LeCaRD/` (hoặc nạp trực tiếp ở thanh bên trái trong `demo/app_streamlit.py`):

- Bắt buộc để xem văn bản truy vấn và nhãn:
  - `data/LeCaRD/query/query.json`
  - `data/LeCaRD/label/label_top30_dict.json`
- Tùy chọn:
  - `data/LeCaRD/vi/translations.json` (bản dịch tiếng Việt tham khảo cho 27 truy vấn Test27 và trích đoạn top 10)
  - `data/LeCaRD/candidates/` (toàn văn án lệ ứng viên cho `scripts/rrf_demo.py`)

Nếu chưa có `data/LeCaRD/` trên máy, bảng chỉ số tổng hợp, thứ hạng Top-10 và 4 ca phân tích tiêu biểu vẫn hiển thị bình thường.

## 2. Chạy bản Streamlit (khuyên dùng khi trình bày)

Cài đặt môi trường một lần từ thư mục gốc dự án:

```powershell
python -m venv .venv-demo
.\.venv-demo\Scripts\python.exe -m pip install -r requirements-demo.txt
```

Chạy một trong hai ứng dụng:

- **Bản chính (`demo/app_streamlit.py`):** Đối chiếu từng cặp (`BM25 + KELLER`, `BM25 + LEAD`, `LEAD + KELLER`), lọc nhóm `win/tie/loss/case`, ghi chú phân tích lỗi và mũi tên dịch chuyển thứ hạng:
  ```powershell
  .\.venv-demo\Scripts\python.exe -m streamlit run demo/app_streamlit.py
  ```
- **Bản đối chiếu đa mô hình (`scripts/rrf_demo.py`):** So sánh đồng thời `BM25`, `LEAD`, `KELLER`, `RRF LEAD+KELLER`, `RRF 3 mô hình` và `RRF BM25+KELLER` trên `Dev16` và `Test27`:
  ```powershell
  .\.venv-demo\Scripts\python.exe -m streamlit run scripts/rrf_demo.py
  ```

## 3. Mở nhanh bản HTML tĩnh (không cần cài đặt)

Mở trực tiếp bằng trình duyệt (Chrome, Edge, Firefox):
- `demo/index.html`: **BM25 | KELLER | RRF (k=60, alpha=0.25)**
- `demo/bm25_lead.html`: **BM25 | LEAD | RRF (k=60, alpha=0.05)**
- `demo/lead_keller.html`: **LEAD | KELLER | RRF (k=60, alpha=0.50)**

## 4. Tạo lại dữ liệu Demo tĩnh (không chứa dữ liệu thô)

```powershell
python scripts/build_demo.py `
  --bm25 results/bm25/train64/test27/easy/ranking.csv `
  --neural results/LEAD/test27_easy_epoch3/ranking.csv `
  --rrf results/rrf/bm25_lead/test27/easy/ranking.csv `
  --labels data/LeCaRD/label/label_top30_dict.json `
  --a-name BM25 `
  --neural-name LEAD `
  --rrf-label "RRF (k=60, alpha=0.05)" `
  --out demo/bm25_lead.html `
  --out-json demo/bm25_lead_data.json
```
