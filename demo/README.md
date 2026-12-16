# Hướng dẫn chạy Demo RRF

Demo chỉ đọc kết quả đã tính sẵn trong `results/`, không chạy mô hình học sâu nên máy không cần GPU hay PyTorch.

## 1. Cần có
- Python 3.10 trở lên (`py --version` hoặc `python --version`).
- Git.

## 2. Tạo môi trường ảo cho demo
Chạy từ thư mục gốc repo:

```powershell
python -m venv .venv-demo
.\.venv-demo\Scripts\python.exe -m pip install -r requirements-demo.txt
```

Thư mục `.venv-demo/` đã được bỏ qua trong `.gitignore`. Lệnh gọi thẳng `python.exe` trong môi trường ảo nên không cần `activate`.

## 3. Dữ liệu LeCaRD (nên có)
Thiếu dữ liệu này demo vẫn chạy, nhưng chỉ hiện ID, hạng và độ đo. Để đọc được văn bản vụ án và nhãn `0–3`, tải dữ liệu gốc từ repo LeCaRD:

```powershell
$base = "https://raw.githubusercontent.com/myx666/LeCaRD/main/data"
foreach ($f in "query/query.json", "label/label_top30_dict.json", "candidates/candidates1.zip", "candidates/candidates2.zip") {
    $out = "data/LeCaRD/$f"
    New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null
    Invoke-WebRequest "$base/$f" -OutFile $out
}
```

Giữ nguyên hai file ZIP, không cần giải nén. Thư mục `data/` đã được bỏ qua trong Git.

- **Bản dịch tiếng Việt (tùy chọn):** Đặt file `translations.json` (Kiên gửi riêng trong nhóm) vào `data/LeCaRD/vi/translations.json` hoặc nạp trực tiếp ở thanh bên trái trên giao diện Streamlit. Bản dịch chỉ có cho `Test27`.

## 4. Chạy Demo Streamlit (bản thống nhất duy nhất)

```powershell
.\.venv-demo\Scripts\python.exe -m streamlit run scripts/rrf_demo.py
```

Trình duyệt sẽ mở `http://localhost:8501`. Nhấn `Ctrl+C` trong terminal để tắt.

## 5. Bản HTML tĩnh dự phòng (không cần Python)
Mở trực tiếp bằng trình duyệt:
- `demo/index.html`: **BM25 | KELLER | RRF (k=60, alpha=0.25)**
- `demo/bm25_lead.html`: **BM25 | LEAD | RRF (k=60, alpha=0.05)**
- `demo/lead_keller.html`: **LEAD | KELLER | RRF (k=60, alpha=0.50)**
