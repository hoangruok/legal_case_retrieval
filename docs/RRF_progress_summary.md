# Báo cáo công việc và kết quả nhánh RRF

Tài liệu này trình bày phần việc của nhánh `feat/rrf` theo ba nội dung chính: công việc cần thực hiện, cách thức thực hiện và kết quả thu được trên bộ dữ liệu LeCaRD.

## 1. Công việc cần thực hiện

Theo phân công nhóm, nhánh RRF đảm nhận bốn nhiệm vụ:

1. Chuẩn hóa dữ liệu đầu vào từ ba mô hình thành phần gồm BM25 (nhánh A), KELLER (nhánh B) và LEAD (nhánh C) để chấm điểm trên cùng giao thức.
2. Cài đặt thuật toán kết hợp thứ hạng Weighted Reciprocal Rank Fusion (RRF) nhằm kết hợp tín hiệu từ khóa với mô hình neural, chọn tham số trên tập `dev16` và đánh giá độc lập trên tập `test27`.
3. Tổng hợp bảng so sánh chất lượng, chi phí tính toán và phân tích lỗi giữa các phương pháp trước và sau khi kết hợp.
4. Xây dựng ứng dụng demo trực quan hóa danh sách truy hồi phục vụ trình bày kết quả.

## 2. Cách thức thực hiện

Toàn bộ mã nguồn được cài đặt độc lập trong phạm vi nhánh `feat/rrf`, tuân thủ giao thức chung tại `docs/evaluation_protocol.md` và không sửa đổi tệp của các thành viên khác.

### 2.1. Chuẩn hóa dữ liệu và giao thức đánh giá

Mô đun `src/rrf/schema.py` đọc tự động cả ba định dạng kết quả hiện có của nhóm, gồm tệp CSV 4 cột (BM25, LEAD), tệp CSV 3 cột chỉ có điểm (KELLER) và JSON. Bộ kiểm tra đối chiếu trực tiếp danh sách truy vấn từ `splits/lecard_split_seed42.json` và tập ứng viên khóa từ `splits/lecard_candidate_pools.json`. Quy tắc hòa điểm sắp xếp theo mã số ứng viên tăng dần dạng số nguyên để khớp tuyệt đối với `scripts/evaluate.py`.

### 2.2. Cài đặt thuật toán hợp nhất và kiểm định thống kê

Mô đun `src/rrf/fusion.py` cài đặt công thức Weighted RRF gốc của Cormack, Clarke và Buettcher (SIGIR 2009) với `k = 60`, mở rộng thêm hàm `multi_rrf` cho phép ghép từ ba mô hình trở lên. Để đối chứng vai trò của điểm số so với thứ hạng, mô đun bổ sung hàm `score_fusion` chuẩn hóa điểm từng truy vấn theo phương pháp Min-Max về đoạn `[0, 1]` rồi kết hợp tuyến tính.

Hai kịch bản `scripts/run_rrf_eval.py` và `scripts/run_multi_rrf.py` tự động quét trọng số trên `dev16` (483 cặp easy, 1.603 cặp hard), khóa cấu hình tốt nhất theo `NDCG@10` để chạy đúng một lần trên `test27` (812 cặp easy, 2.702 cặp hard). Mô đun `src/rrf/metrics.py` chạy phép kiểm định Paired Permutation Test (10.000 lần lấy mẫu lại) kèm khoảng tin cậy 95% để kiểm tra ý nghĩa thống kê của mức chênh lệch.

### 2.3. Xây dựng giao diện demo và kiểm thử tự động

Kịch bản `scripts/build_demo.py` tạo hai trang web HTML tĩnh (`demo/index.html` cho BM25 và KELLER, `demo/bm25_lead.html` cho BM25 và LEAD) chạy trực tiếp trên trình duyệt mà không cần cài thư viện ngoài, kèm một ứng dụng Streamlit tại `demo/app_streamlit.py`. Giao diện hiển thị nội dung truy vấn, tội danh, bảng chỉ số tổng hợp, top 10 kết quả của từng mô hình và ghi chú phân tích cho các truy vấn tiêu biểu.

Toàn bộ quy trình được kiểm tra bằng 55 ca kiểm thử tự động trong `tests/` và xác minh lại bằng công cụ chấm điểm chung `scripts/evaluate.py`.

## 3. Kết quả thu được

Tất cả bảng xếp hạng dưới đây đều chạy trên tập `test27` sau khi khóa tham số từ `dev16`, và đã xác minh bằng `scripts/evaluate.py` với mã thoát 0.

### 3.1. Kết quả chế độ easy (812 cặp)

| Phương pháp | NDCG@10 | NDCG@20 | NDCG@30 | MAP | P@5 | P@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 (Train64) | 0.7141 | 0.7721 | 0.8610 | 0.4238 | 0.3852 | 0.3630 |
| LEAD (epoch 3, 252.57M tham số) | 0.7953 | 0.8476 | 0.9010 | 0.5319 | 0.4815 | 0.4556 |
| KELLER (step80, 102.27M tham số) | 0.8772 | 0.9161 | 0.9495 | 0.6164 | 0.4889 | 0.4667 |
| RRF BM25 + LEAD (alpha = 0.25) | 0.7978 | 0.8494 | 0.9044 | 0.5372 | 0.4815 | 0.4444 |
| ScoreFusion BM25 + LEAD (alpha = 0.05) | 0.7999 | 0.8492 | 0.9020 | 0.5351 | 0.4815 | 0.4519 |
| RRF BM25 + KELLER (alpha = 0.25) | 0.8705 | 0.9066 | 0.9431 | 0.5988 | 0.4741 | 0.4667 |
| RRF BM25 + KELLER (alpha = 0.05) | 0.8773 | 0.9144 | 0.9496 | 0.6167 | 0.4889 | 0.4667 |
| ScoreFusion BM25 + KELLER (alpha = 0.15) | 0.8765 | 0.9166 | 0.9500 | 0.6060 | 0.4444 | 0.4593 |
| RRF 3 mô hình (0.10, 0.30, 0.60) | 0.8655 | 0.9074 | 0.9383 | 0.5966 | 0.5185 | 0.4667 |

### 3.2. Kết quả chế độ hard cho BM25 và LEAD (2.702 cặp)

| Phương pháp | NDCG@10 | NDCG@20 | NDCG@30 | MAP | P@5 | P@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 (Train64) | 0.6931 | 0.7462 | 0.8172 | 0.4099 | 0.3556 | 0.3593 |
| LEAD (epoch 3) | 0.7634 | 0.7969 | 0.8442 | 0.5117 | 0.4667 | 0.4519 |
| RRF BM25 + LEAD (alpha = 0.25) | 0.7800 | 0.8252 | 0.8636 | 0.5250 | 0.4815 | 0.4370 |

### 3.3. Chi phí tính toán và phân tích hiệu quả

Bước hợp nhất RRF và Score Fusion không có tham số huấn luyện và chạy trên CPU trong `0.0017` đến `0.0068` giây cho toàn bộ 27 truy vấn.

Ở cặp `BM25 + LEAD`, RRF phát huy rõ ưu thế bổ trợ trên tập `hard` nhiều nhiễu (2.702 cặp) khi vượt LEAD trên 5 trên 6 độ đo (`+0.0166` NDCG@10, `+0.0283` NDCG@20, `+0.0133` MAP, `+0.0148` P@5). Do LEAD bị giới hạn 512 token nên dễ mất tình tiết ở cuối bản án, còn BM25 đọc toàn văn `ajjbqk` nên hỗ trợ lọc ứng viên nhiễu hiệu quả.

Ở cặp `BM25 + KELLER`, do hai mô hình chênh lệch chất lượng lớn (`0.7141` so với `0.8772`), việc đặt trọng số `alpha = 0.25` khiến các truy vấn BM25 nhiễu mạnh (như truy vấn 1355 giảm `0.1409`) kéo điểm trung bình xuống nhẹ (`0.8705`), dù RRF vẫn thắng trên 14 trên 27 truy vấn. Hạ `alpha = 0.05` giữ nguyên hiệu năng KELLER (`0.8773`), còn chuẩn hóa điểm Min-Max đạt cao hơn RRF trên tập `dev16` (`0.9203` tại `alpha = 0.15`). Tổ hợp ba mô hình `RRF3` đạt `P@5 = 0.5185` cao nhất toàn bảng trên `test27`, vượt BM25 (`p = 0.0001`) và LEAD (`p = 0.0434`) có ý nghĩa thống kê.

## 4. Những ý nghĩa rút ra được sau quá trình thực hiện

1. **Giá trị của việc chuẩn hóa giao thức ngay từ đầu**: Khi nhóm nhiều người triển khai các mô hình khác nhau (BM25, LEAD, KELLER), mỗi mô hình sinh ra định dạng điểm, thang điểm và quy tắc hòa điểm riêng. Việc thống nhất bộ đọc đa định dạng, khóa tập ứng viên bằng mã băm SHA-256 và đối chiếu qua một bộ chấm điểm duy nhất (`scripts/evaluate.py`) loại bỏ hoàn toàn sai lệch số liệu khi tổng hợp.
2. **Hiểu rõ điều kiện phát huy tác dụng của phương pháp lai**: Thực nghiệm chứng minh RRF không tự động thắng trong mọi tình huống. Khi hai mô hình chênh lệch chất lượng quá lớn (`BM25` và `KELLER`), hợp nhất thứ hạng dễ đưa nhiễu vào top đầu nếu trọng số không phù hợp. Ngược lại, khi hai mô hình có khoảng cách hẹp hơn và bổ trợ được cho nhau về độ dài văn bản (`BM25` đọc toàn văn kết hợp `LEAD` giới hạn 512 token ở chế độ `hard`), RRF cải thiện rõ rệt trên 5 trên 6 độ đo.
3. **Đánh đổi giữa chất lượng và chi phí tính toán**: Các mô hình học sâu và LLM cần hàng chục triệu đến hàng trăm triệu tham số cùng nhiều giờ huấn luyện trên GPU. Trong khi đó, bước hậu xử lý hợp nhất RRF và Score Fusion không cần huấn luyện thêm tham số và chỉ tốn vài mili giây trên CPU, phù hợp làm tầng kết hợp nhẹ cho hệ thống tìm kiếm pháp lý thực tế.
4. **Tính minh bạch và kiểm chứng trong thực nghiệm học máy**: Việc tách riêng tập chọn tham số (`dev16`) với tập đánh giá độc lập (`test27`), chạy kiểm định thống kê Paired Permutation Test ($p$-value) thay vì chỉ nhìn điểm trung bình, và báo cáo trung thực cả các trường hợp suy giảm giúp kết luận nghiên cứu chặt chẽ và đáng tin cậy hơn.

## 5. Trạng thái bàn giao

Báo cáo phân tích lỗi chi tiết theo từng truy vấn nằm tại `docs/experiments/RRF_final_report.md` và `docs/experiments/RRF_bm25_keller.md`. Toàn bộ mã nguồn biên dịch sạch qua `compileall`, vượt qua 55 trên 55 ca kiểm thử và sẵn sàng tạo Pull Request hợp nhất nhánh `feat/rrf` vào `main`.
