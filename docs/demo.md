# Chạy demo RRF

Demo `scripts/rrf_demo.py` chỉ đọc kết quả đã tính sẵn trong `results/`, không chạy mô hình, nên máy không cần GPU hay PyTorch. Chức năng của demo được mô tả trong [rrf.md](rrf.md#demo).

## 1. Cần có

- Python 3.10 trở lên (`py --version` hoặc `python --version`).
- Git.

## 2. Tạo môi trường ảo cho demo

Chạy từ thư mục gốc repo:

```powershell
python -m venv .venv-demo
.\.venv-demo\Scripts\python.exe -m pip install -r requirements-demo.txt
```

Môi trường này chỉ cài `streamlit==1.68.0`, tách khỏi `.venv-bm25`. Thư mục `.venv-demo/` đã có trong `.gitignore`. Lệnh gọi thẳng `python.exe` trong môi trường ảo nên không cần `activate`.

## 3. Dữ liệu LeCaRD (nên có)

Thiếu dữ liệu này demo vẫn chạy, nhưng chỉ hiện ID, hạng và độ đo. Để đọc được văn bản vụ án và nhãn 0–3, tải dữ liệu gốc từ repo LeCaRD:

```powershell
$base = "https://raw.githubusercontent.com/myx666/LeCaRD/main/data"
foreach ($f in "query/query.json", "label/label_top30_dict.json", "candidates/candidates1.zip", "candidates/candidates2.zip") {
    $out = "data/LeCaRD/$f"
    New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null
    Invoke-WebRequest "$base/$f" -OutFile $out
}
```

Giữ nguyên hai file ZIP, không cần giải nén. Thư mục `data/` không đưa lên Git.

Bản dịch tiếng Việt là tùy chọn: lấy file `translations.json` từ nhóm rồi đặt vào `data/LeCaRD/vi/translations.json`, hoặc nạp ở thanh bên trái của demo. Bản dịch chỉ có cho Test27.

## 4. Chạy

```powershell
.\.venv-demo\Scripts\python.exe -m streamlit run scripts/rrf_demo.py
```

Trình duyệt sẽ mở `http://localhost:8501`. Nhấn `Ctrl+C` trong terminal để tắt.

## Lỗi thường gặp

- `No module named 'scripts'`: lệnh không chạy từ thư mục gốc repo, hoặc gọi thẳng `streamlit run` thay vì `python -m streamlit run`.
- `'py' is not recognized`: dùng `python` thay cho `py -3`.
- "Không tìm thấy kết quả trong results/": máy không ở nhánh `main` hoặc chưa `git pull`.
- Có chữ Trung nhưng không có bản dịch: thiếu `data/LeCaRD/vi/translations.json`, hoặc đang xem Dev16.
- Cổng 8501 đang bận: thêm `--server.port 8502` vào cuối lệnh chạy.
