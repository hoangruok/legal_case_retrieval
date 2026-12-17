# Báo cáo kết quả thực hiện nhánh RRF và đánh giá tổng hợp

## 1. Phạm vi và giao thức thực nghiệm

Báo cáo này tổng hợp toàn bộ phần việc đã hoàn thành trên nhánh `feat/rrf` trong đề tài truy hồi án lệ tương tự trên bộ dữ liệu LeCaRD. Quá trình chạy và chấm điểm tuân thủ giao thức chung tại `docs/evaluation_protocol.md`, sử dụng danh sách truy vấn cố định từ `splits/lecard_split_seed42.json` và tập ứng viên khóa từ `splits/lecard_candidate_pools.json`.

Dữ liệu đánh giá gồm 16 truy vấn tập dev16 (483 cặp ở chế độ easy và 1.603 cặp ở chế độ hard) để chọn tham số, cùng 27 truy vấn tập test27 (812 cặp ở chế độ easy và 2.702 cặp ở chế độ hard) để đánh giá độc lập. Mọi bảng xếp hạng hợp nhất chính thức đều đã xác minh qua công cụ chấm điểm chung `scripts/evaluate.py`.

## 2. Nguồn công khai và phần tự cài đặt

Công thức Reciprocal Rank Fusion gốc xuất phát từ bài báo của Cormack, Clarke và Buettcher tại hội nghị SIGIR 2009 với hằng số `k = 60`.

Phần mã nguồn và công cụ tự thiết kế trên nhánh `feat/rrf` gồm năm thành phần:

1. Bộ đọc và kiểm tra dữ liệu tại `src/rrf/schema.py` hỗ trợ ba định dạng đầu vào của nhóm, gồm CSV 4 cột của BM25 và LEAD, CSV 3 cột chỉ có điểm của KELLER và JSON. Bộ kiểm tra đối chiếu trực tiếp tập truy vấn và tập ứng viên khóa theo `docs/RRF_data_contract.md`.
2. Mô đun hợp nhất tại `src/rrf/fusion.py` cài đặt Weighted RRF hai nguồn, hàm `multi_rrf` cho N mô hình và hàm `score_fusion` chuẩn hóa Min-Max theo từng truy vấn. Quy tắc hòa điểm sắp xếp theo mã số ứng viên tăng dần dạng số nguyên để khớp với `scripts/evaluate.py`.
3. Mô đun đánh giá tại `src/rrf/metrics.py` cùng hai kịch bản `scripts/run_rrf_eval.py` và `scripts/run_multi_rrf.py` tính 6 độ đo (`NDCG@10`, `NDCG@20`, `NDCG@30`, `MAP`, `P@5`, `P@10`), chạy kiểm định Paired Permutation Test (10.000 lần lấy mẫu lại) kèm khoảng tin cậy 95% và xuất tệp so sánh từng truy vấn.
4. Các báo cáo thực nghiệm tại `docs/experiments/RRF_bm25_keller.md` và `docs/experiments/RRF_final_report.md`.
5. Giao diện trình chiếu tĩnh tại `demo/index.html` (BM25 và KELLER), `demo/bm25_lead.html` (BM25 và LEAD) và `demo/lead_keller.html` (LEAD và KELLER), được tạo qua `scripts/build_demo.py` và dùng làm bản dự phòng cho demo Streamlit chính `scripts/rrf_demo.py`.

> Ghi chú (17/12/2026): mã và tài liệu ở mục 1–3 và 5, cùng các test nêu ở mục 6.1, đã được gỡ khỏi `main` khi repo chỉ giữ một bản cài RRF là `scripts/rrf.py` và một demo là `scripts/rrf_demo.py`; xem lại tại commit `2a58cea`. Kết quả trong `results/rrf/` giữ nguyên. Xem [rrf.md](../rrf.md#bố-cục-resultsrrf).

## 3. Kết quả thực nghiệm trên tập test27

Tất cả tham số trọng số dưới đây đều chọn trên tập `dev16` và khóa cứng khi chạy sang tập `test27`.

### 3.1. Bảng tổng hợp chế độ easy (812 cặp, xác minh bởi `scripts/evaluate.py`)

| Phương pháp | NDCG@10 | NDCG@20 | NDCG@30 | MAP | P@5 | P@10 | Thời gian ghép (giây) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 (Train64) | 0.7141 | 0.7721 | 0.8610 | 0.4238 | 0.3852 | 0.3630 | - |
| LEAD (epoch 3) | 0.7953 | 0.8476 | 0.9010 | 0.5319 | 0.4815 | 0.4556 | - |
| KELLER (step80) | 0.8772 | 0.9161 | 0.9495 | 0.6164 | 0.4889 | 0.4667 | - |
| RRF BM25 + LEAD (alpha = 0.05, khóa từ dev) | 0.7953 | 0.8490 | 0.9009 | 0.5312 | 0.4815 | 0.4556 | 0.0021 |
| RRF BM25 + LEAD (alpha = 0.25, hậu kiểm) | 0.7978 | 0.8494 | 0.9044 | 0.5372 | 0.4815 | 0.4444 | 0.0020 |
| ScoreFusion BM25 + LEAD (alpha = 0.05) | 0.7999 | 0.8492 | 0.9020 | 0.5351 | 0.4815 | 0.4519 | 0.0017 |
| RRF BM25 + KELLER (alpha = 0.25, lưới 0.25) | 0.8705 | 0.9066 | 0.9431 | 0.5988 | 0.4741 | 0.4667 | 0.0017 |
| RRF BM25 + KELLER (alpha = 0.05) | 0.8773 | 0.9144 | 0.9496 | 0.6167 | 0.4889 | 0.4667 | 0.0020 |
| ScoreFusion BM25 + KELLER (alpha = 0.15) | 0.8765 | 0.9166 | 0.9500 | 0.6060 | 0.4444 | 0.4593 | 0.0017 |
| RRF LEAD + KELLER (alpha = 0.50, đỉnh Dev16 0.9241) | 0.8535 | 0.8975 | 0.9337 | 0.5994 | 0.5333 | 0.4704 | 0.0018 |
| RRF 3 mô hình (0.10, 0.30, 0.60, ép w_BM25 > 0) | 0.8655 | 0.9074 | 0.9383 | 0.5966 | 0.5185 | 0.4667 | 0.0022 |

### 3.2. Bảng đối chứng chế độ hard cho BM25 và LEAD (2.702 cặp)

| Phương pháp | NDCG@10 | NDCG@20 | NDCG@30 | MAP | P@5 | P@10 | Thời gian ghép (giây) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 (Train64) | 0.6931 | 0.7462 | 0.8172 | 0.4099 | 0.3556 | 0.3593 | - |
| LEAD (epoch 3) | 0.7634 | 0.7969 | 0.8442 | 0.5117 | 0.4667 | 0.4519 | - |
| RRF BM25 + LEAD (alpha = 0.05, khóa từ dev) | 0.7642 | 0.8005 | 0.8443 | 0.5126 | 0.4667 | 0.4519 | 0.0068 |
| RRF BM25 + LEAD (alpha = 0.25, hậu kiểm) | 0.7800 | 0.8252 | 0.8636 | 0.5250 | 0.4815 | 0.4370 | 0.0067 |

### 3.3. Nhận xét chính và kiểm định thống kê trên test27

1. Theo đúng giao thức khóa tham số trên `dev16`, cặp `BM25 + LEAD` chọn `alpha = 0.05` ở cả `easy` (`0.8748` dev) và `hard` (`0.8315` dev). Khi chạy trên `test27`, `RRF(alpha = 0.05)` giữ nguyên `NDCG@10 = 0.7953` ở `easy` và nhích nhẹ `+0.0008` (`0.7642` so với `0.7634`) ở `hard`. Trong phân tích hậu kiểm nhạy cảm tham số, `alpha = 0.25` đạt `0.7800` ở `hard` (vì trên dev `0.25` kém hơn LEAD nên không được phép chọn trước).
2. Trên chế độ `easy`, phép kiểm định Paired Permutation Test xác nhận các phép ghép vượt BM25 có ý nghĩa thống kê rất cao (`p <= 0.0033`), còn chênh lệch so với mô hình neural mạnh hơn chưa có ý nghĩa thống kê.
3. Trên lưới đều bước `0.25` cho ba mô hình trên `dev16`, nghiệm tối ưu là `(0.00, 0.50, 0.50)` (`LEAD + KELLER`, `0.9241` NDCG@10), đạt `P@5 = 0.5333` và `P@10 = 0.4704` cao nhất toàn bảng trên `test27` (`p = 0.0190` so với LEAD, `p = 0.2249` so với KELLER). Khi ép giữ `BM25 > 0`, `RRF3(0.10, 0.30, 0.60)` đạt `0.9156` trên `dev16` và `0.8655` NDCG@10, `0.5185` P@5 trên `test27` (`p = 0.0434` so với LEAD, `p = 0.2864` so với KELLER).

## 4. Chi phí huấn luyện, tham số và phần cứng

Số liệu tham số và thời gian huấn luyện của BM25, LEAD và KELLER đồng bộ trực tiếp với bảng ghi nhận chung tại `docs/experiments/so_sanh_chung.md`.

| Phương pháp | Tổng số tham số | Phần cứng | Thời gian huấn luyện hoặc fit | Thời gian suy luận test27 |
| :--- | :---: | :--- | :--- | :--- |
| BM25 (Train64) | 0 | CPU Ryzen 7 7735HS | 138.372 giây (fit 5.780 tài liệu) | 46.3800 giây |
| LEAD (`dpr_biencoder.2`) | 252.566.016 | 2 GPU Tesla T4 (FP32) | Khoảng 18 giờ (3 epoch, ~6 giờ/epoch) | Chưa ghi tách riêng |
| KELLER (`step80`) | 102.267.648 | 2 GPU Tesla T4 (FP16) | 8.999,64 giây (10 epoch; 14 phút 58 giây đến bước 80) | 211.7300 giây (1 GPU T4) |
| RRF / ScoreFusion / RRF3 | 0 | CPU | 0 giây (không cần huấn luyện) | 0.0017 đến 0.0068 giây |

## 5. Phân tích lỗi NLP và LLM trên bốn truy vấn tiêu biểu

Ở cặp `BM25 + KELLER` (`alpha = 0.25`), RRF thắng KELLER trên 14 truy vấn, hòa trên 5 truy vấn và thua trên 8 truy vấn.

Hai truy vấn tụt điểm mạnh gồm 1355 (tội lừa đảo, giảm `0.1409` NDCG@10) và 4852 (tội cố ý hủy hoại tài sản, giảm `0.0668`). Cả hai văn bản chứa nhiều danh từ bối cảnh hành chính hoặc lịch sử tranh chấp đất đai kéo dài khiến BM25 bị nhiễu tần suất từ vựng (`0.3482` và `0.3398`), làm ứng viên nhiễu ở top đầu BM25 kéo thứ hạng đúng của KELLER xuống.

Hai truy vấn được BM25 hỗ trợ rõ rệt gồm 25 (tội nhận hối lộ của người không phải công chức nhà nước) và 3862 (tội giam giữ trái phép và cướp tài sản). Truy vấn 25 ngắn gọn (196 ký tự), nêu rõ chức danh bí thư chi bộ thôn và số tiền `339.000` tệ nên BM25 đạt `1.0000`, sửa lỗi khái quát hóa giữa hai tội danh hối lộ của KELLER (`0.8950`) và kéo RRF lên `0.9221`. Truy vấn 3862 là vụ án đa tội danh dài 655 ký tự, đồng thuận giữa hai hệ thống đẩy các án lệ mang đủ cả hai hành vi lên đầu bảng và đạt `0.9800` NDCG@10.

## 6. Kiểm chứng kỹ thuật và giới hạn dữ liệu

1. Toàn bộ mã nguồn biên dịch sạch qua `compileall` và vượt qua toàn bộ 75 ca kiểm thử tự động trong `tests/` (55 ca của bộ `src/rrf` và 20 ca của `tests/test_rrf.py`).
2. Công cụ `scripts/evaluate.py` xác nhận toàn bộ kết quả RRF, Score Fusion và RRF3 trên cả `easy` và `hard` khớp mã băm split, nhãn và manifest.
3. Về giới hạn dữ liệu, như đã ghi nhận tại `docs/experiments/so_sanh_chung.md` và `results/LEAD/train_lecard_overlap.md`, ba mô hình thành phần sử dụng nguồn huấn luyện khác nhau, dữ liệu train LEAD có 1 ứng viên `test27 hard` trùng trường `key`, và KELLER chưa có tệp điểm cho chế độ `hard`.
