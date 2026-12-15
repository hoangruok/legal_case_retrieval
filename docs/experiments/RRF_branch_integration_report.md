# Báo cáo tổng hợp thay đổi và kết hợp hai nhánh RRF

Tài liệu này tóm tắt các điểm đã chỉnh sửa và phương án hợp nhất giữa nhánh `feat/rrf` và nhánh `feat/rrf-protocol` tại commit `e065fc3` trên nhánh `feat/rrf`.

## 1. Bối cảnh và mục tiêu hợp nhất

Hai nhánh cùng triển khai phương pháp Reciprocal Rank Fusion (RRF) trên bộ dữ liệu LeCaRD theo giao thức tách riêng tập chọn tham số Dev16 và tập đánh giá Test27. Quá trình đối chiếu giữa hai nhánh phát hiện một số sai lệch về lựa chọn siêu tham số, rò rỉ dữ liệu văn bản gốc trong tệp demo, lưới trọng số ba mô hình chưa đầy đủ và số liệu chưa đồng bộ giữa các tài liệu. Mục tiêu của lần hợp nhất này là chuẩn hóa giao thức đánh giá, loại bỏ dữ liệu thô khỏi Git và giữ lại đầy đủ thế mạnh kỹ thuật của cả hai nhánh mà không gây xung đột mã nguồn.

## 2. Các thay đổi kỹ thuật và chuẩn hóa giao thức

| Hạng mục | Trước khi chỉnh sửa | Sau khi chuẩn hóa và kết hợp |
| :--- | :--- | :--- |
| Cặp BM25 + LEAD | Dùng alpha = 0,25 ở bảng chính Test27 dù Dev16 chọn 0,05 | Khóa alpha = 0,05 làm kết quả chính thức; chuyển alpha = 0,25 sang thư mục hậu kiểm |
| RRF 3 mô hình | Thử 5 bộ trọng số đều có BM25 > 0, đỉnh 0,9156 trên Dev16 | Mở rộng lưới simplex bước 0,25 trên Dev16, tìm ra nghiệm tối ưu LEAD 0,50 + KELLER 0,50 đạt 0,9241 |
| Lõi tính toán RRF | Cộng điểm trực tiếp trên danh sách | Dùng `math.fsum` và bật kiểm tra chặt thứ tự giảm dần theo điểm số |
| Dữ liệu demo trên Git | Chứa văn bản query, tội danh và nhãn trong `demo/*_data.json` | Mặc định không lưu dữ liệu thô; ứng dụng đọc động từ `data/LeCaRD/` và `vi/translations.json` |
| Ghi chú ca nghiên cứu | Trang BM25 + LEAD dùng nhầm ghi chú của BM25 + KELLER | Tách riêng từ điển ghi chú theo từng cặp mô hình trong `scripts/build_demo.py` |
| Tài liệu và số tham số | Lệch số tham số LEAD, KELLER và thiếu trạng thái Test27 | Đồng bộ với `so_sanh_chung.md` (LEAD 252.566.016, KELLER 102.267.648) và cập nhật PDF báo cáo |

### 2.1. Chuẩn hóa thực nghiệm BM25 + LEAD và RRF 3 mô hình

Trên tập Dev16, thuật toán chọn alpha = 0,05 cho cặp BM25 + LEAD ở cả chế độ easy (0,8748 NDCG@10) và chế độ hard (0,8315 NDCG@10). Việc dùng alpha = 0,25 làm kết quả chính thức trên Test27 không đúng giao thức vì tham số này kém hơn LEAD trên Dev16. Kết quả chính thức sau khi khóa tham số từ Dev16 trên Test27 đạt 0,7953 NDCG@10 ở chế độ easy và 0,7642 NDCG@10 ở chế độ hard (tăng 0,0008 so với LEAD đơn lẻ). Các tệp chạy alpha = 0,25 được chuyển sang thư mục đối chứng hậu kiểm và loại bỏ nhận định vượt LEAD trên 5 trên 6 độ đo.

Đối với RRF ba mô hình, kịch bản `scripts/run_multi_rrf.py` được bổ sung đầy đủ lưới simplex bước 0,25 trên Dev16. Kết quả cho thấy nghiệm tối ưu đạt 0,9241 NDCG@10 tại trọng số (0,00; 0,50; 0,50), tức loại bỏ hoàn toàn BM25 và tương đương cặp LEAD + KELLER. Cấu hình (0,10; 0,30; 0,60) đạt 0,8655 NDCG@10 và 0,5185 P@5 trên Test27 được ghi nhận rõ là phương án ép giữ trọng số BM25 dương.

### 2.2. Loại bỏ dữ liệu thô và tích hợp bản dịch tiếng Việt

Kịch bản `scripts/build_demo.py` bổ sung cờ `--include-raw` với giá trị mặc định là tắt. Toàn bộ các tệp JSON phục vụ demo trong nhánh (`demo/demo_data.json`, `demo/bm25_lead_data.json`, `demo/lead_keller_data.json`) đã được xuất lại và kiểm tra tự động với kết quả không còn văn bản truy vấn, nhãn tội danh hay nhãn liên quan thô. Ứng dụng `demo/app_streamlit.py` được cập nhật để đọc động dữ liệu từ `data/LeCaRD/` và hỗ trợ hiển thị bản dịch tiếng Việt từ `data/LeCaRD/vi/translations.json` theo cùng định dạng với `scripts/rrf_demo.py`.

## 3. Cấu trúc kết hợp giữa `feat/rrf` và `feat/rrf-protocol`

Quá trình hợp nhất giữ nguyên bộ thư viện `src/rrf/`, kịch bản đánh giá `scripts/run_rrf_eval.py`, `scripts/run_multi_rrf.py`, `scripts/build_demo.py` và các phân tích mở rộng (`bm25_lead_hard`, `bm25_keller_score`, `bm25_lead_score`) của nhánh `feat/rrf`. Đồng thời, nhánh tiếp nhận toàn bộ thành phần từ `feat/rrf-protocol` gồm `scripts/rrf.py`, `scripts/rrf_demo.py`, `tests/test_rrf.py`, `docs/rrf.md`, `docs/experiments/RRF_phan_tich_loi.md`, cập nhật `docs/experiments/so_sanh_chung.md`, các bản chuyển đổi KELLER, thư mục `results/evaluation/` và các kết quả đối chứng không trùng đường dẫn (`bm25_keller_equal`, `bm25_keller_wide`, `bm25_lead_equal`, `bm25_lead_keller_equal`, `significance`).

Hai bản chạy chính `results/rrf/bm25_keller` và `results/rrf/lead_keller` thống nhất dùng chung một cấu trúc trên nhánh `feat/rrf` với kết quả trùng khớp hoàn toàn giữa hai nhánh (0,8705 tại alpha = 0,25 hoặc 0,8773 tại alpha = 0,05 cho BM25 + KELLER, và 0,8535 NDCG@10 cho LEAD + KELLER trên Test27). Kịch bản `scripts/rrf_demo.py` cũng được bổ sung bộ đọc dự phòng để đọc được cả cấu trúc thư mục `easy/` và trường `alpha` trong `metadata.json`.

## 4. Kết quả kiểm chứng sau khi hợp nhất

Toàn bộ mã nguồn Python trong `src/`, `scripts/`, `tests/` và `demo/` biên dịch sạch qua `compileall` với mã thoát 0. Bộ kiểm thử tự động chạy qua 75 ca kiểm thử trong 1,348 giây (gồm 55 ca của `src/rrf/` và 20 ca trong `tests/test_rrf.py`), đạt trạng thái thành công toàn bộ. Công cụ chấm điểm chung `scripts/evaluate.py` xác nhận các bảng xếp hạng chính thức trên Test27 khớp mã băm split và candidate pool. Thay đổi đã được commit tại `e065fc3` và đẩy lên nhánh `origin/feat/rrf`.
