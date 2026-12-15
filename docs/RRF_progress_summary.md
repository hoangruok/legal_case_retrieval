# Tổng hợp tiến độ nhánh RRF

Tài liệu này tóm tắt phần việc đã hoàn thành trên nhánh `feat/rrf` theo giao thức đánh giá chung tại `docs/evaluation_protocol.md`.

## 1. Mã nguồn và công cụ đã hoàn thành

Toàn bộ mã nguồn mới nằm gọn trong phạm vi phụ trách của nhánh RRF, không sửa đổi tệp của các thành viên khác.

Bộ đọc và kiểm tra dữ liệu trong `src/rrf/schema.py` hỗ trợ ba định dạng đầu vào của nhóm, gồm tệp CSV 4 cột của BM25, tệp CSV 3 cột chỉ có điểm của KELLER và tệp JSON của LEAD. Bộ kiểm tra này đối chiếu trực tiếp danh sách truy vấn từ `splits/lecard_split_seed42.json` và tập ứng viên khóa từ `splits/lecard_candidate_pools.json`. Quy ước chi tiết nằm trong `docs/RRF_data_contract.md`.

Mô đun `src/rrf/fusion.py` cài đặt thuật toán Weighted RRF hai nguồn, hàm `multi_rrf` cho phép ghép N mô hình (`BM25 + KELLER + LEAD`) và hàm `score_fusion` chuẩn hóa Min-Max theo từng truy vấn để đối chứng phương pháp dựa trên thứ hạng và dựa trên điểm số. Quy tắc hòa điểm tuân thủ mã số ứng viên tăng dần dạng số nguyên của `scripts/evaluate.py`.

Mô đun `src/rrf/metrics.py` và kịch bản `scripts/run_rrf_eval.py` tính 6 độ đo (`NDCG@10`, `NDCG@20`, `NDCG@30`, `MAP`, `P@5`, `P@10`), chạy kiểm định thống kê Paired Permutation Test (10.000 lần lấy mẫu lại) kèm khoảng tin cậy 95%, và xuất tệp so sánh từng truy vấn (`per_query_comparison_*.csv`).

Báo cáo phân tích lỗi tại `docs/experiments/RRF_bm25_keller.md` ghi rõ nguồn công thức gốc (Cormack et al., SIGIR 2009), liệt kê phần tự cài đặt, tổng hợp bảng chi phí (tham số, thời gian train/suy luận, phần cứng) và phân tích cơ chế lỗi NLP/LLM trên bốn truy vấn tiêu biểu (1355, 4852, 25, 3862).

Giao diện trình chiếu tại `demo/index.html` và `demo/app_streamlit.py` được tạo qua `scripts/build_demo.py`, hiển thị nội dung truy vấn, tội danh, bảng tổng hợp và so sánh Top-10 giữa `BM25`, `KELLER` và `RRF`.

## 2. Kết quả thực nghiệm trên BM25 và KELLER (chế độ easy)

Tất cả bảng xếp hạng chính thức dưới đây đã chạy qua `scripts/evaluate.py` với mã thoát 0.

### Tập dev16 (483 cặp)

| Phương pháp | NDCG@10 | NDCG@20 | NDCG@30 | MAP | P@5 | P@10 | Thời gian ghép (giây) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 (Train64) | 0.7114 | 0.7586 | 0.8437 | 0.5031 | 0.4000 | 0.3937 | - |
| KELLER (step80) | 0.9091 | 0.9381 | 0.9629 | 0.7372 | 0.5875 | 0.5188 | - |
| RRF chuẩn (alpha = 0.25) | 0.8771 | 0.8979 | 0.9270 | 0.6281 | 0.5500 | 0.5375 | 0.0008 |
| RRF mở rộng (alpha = 0.05) | 0.9093 | 0.9387 | 0.9631 | 0.7380 | 0.5875 | 0.5188 | 0.0007 |
| ScoreFusion Min-Max (alpha = 0.25) | 0.9172 | 0.9383 | 0.9638 | 0.7421 | 0.6000 | 0.5437 | 0.0011 |
| ScoreFusion Min-Max (alpha = 0.15) | 0.9203 | 0.9371 | 0.9645 | 0.7431 | 0.6000 | 0.5500 | 0.0010 |

### Tập test27 (812 cặp, khóa cấu hình từ dev16)

| Phương pháp | NDCG@10 | NDCG@20 | NDCG@30 | MAP | P@5 | P@10 | Thời gian suy luận (giây) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 (Train64) | 0.7141 | 0.7721 | 0.8610 | 0.4238 | 0.3852 | 0.3630 | 46.3800 (CPU) |
| KELLER (step80, ~110M tham số) | 0.8772 | 0.9161 | 0.9495 | 0.6164 | 0.4889 | 0.4667 | 211.7300 (T4) |
| RRF chuẩn (alpha = 0.25) | 0.8705 | 0.9066 | 0.9431 | 0.5988 | 0.4741 | 0.4667 | 0.0017 (CPU) |
| RRF mở rộng (alpha = 0.05) | 0.8773 | 0.9144 | 0.9496 | 0.6167 | 0.4889 | 0.4667 | 0.0020 (CPU) |
| ScoreFusion Min-Max (alpha = 0.25) | 0.8729 | 0.9110 | 0.9450 | 0.5888 | 0.4370 | 0.4704 | 0.0018 (CPU) |
| ScoreFusion Min-Max (alpha = 0.15) | 0.8765 | 0.9166 | 0.9500 | 0.6060 | 0.4444 | 0.4593 | 0.0017 (CPU) |

Kiểm định Paired Permutation Test trên 27 truy vấn `test27` xác nhận cả RRF và Score Fusion đều vượt BM25 có ý nghĩa thống kê (`p <= 0.0002` cho NDCG@10). Khi so với KELLER, chênh lệch của các cấu hình tối ưu nằm trong dao động ngẫu nhiên (`p = 0.3915` đến `0.9010`).

## 3. Kết quả kiểm thử và việc cần phối hợp tiếp

Toàn bộ mã nguồn biên dịch sạch qua `compileall` với mã thoát 0. Bộ kiểm thử gồm 52 ca trong `tests/` (bao gồm test của BM25, evaluator chung và nhánh RRF) chạy qua hoàn toàn, không có lỗi.

Khi Huy xuất tệp xếp hạng LEAD cho `dev16` và `test27`, nhánh RRF sẽ chạy ghép `BM25 + LEAD` và ghép ba hệ thống `BM25 + LEAD + KELLER` bằng hàm `multi_rrf` có sẵn.
