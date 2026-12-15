# Tổng hợp tiến độ nhánh RRF

Tài liệu này tóm tắt phần việc đã hoàn thành trên nhánh `feat/rrf` sau khi đồng bộ toàn bộ kết quả BM25, LEAD và KELLER từ `origin/main` (`f97fdb6`).

## 1. Mã nguồn và công cụ đã hoàn thành

Toàn bộ mã nguồn mới nằm gọn trong phạm vi phụ trách của nhánh RRF, không sửa đổi tệp của các thành viên khác.

Bộ đọc và kiểm tra dữ liệu trong `src/rrf/schema.py` hỗ trợ đồng thời CSV 4 cột (BM25, LEAD), CSV 3 cột chỉ có điểm (KELLER) và JSON, đối chiếu trực tiếp với `splits/lecard_split_seed42.json` và `splits/lecard_candidate_pools.json`.

Mô đun `src/rrf/fusion.py` cài đặt Weighted RRF hai nguồn, hàm `multi_rrf` ghép N mô hình và hàm `score_fusion` chuẩn hóa Min-Max theo từng truy vấn. Quy tắc hòa điểm sắp xếp theo mã số ứng viên tăng dần dạng số nguyên để khớp với `scripts/evaluate.py`.

Hai kịch bản `scripts/run_rrf_eval.py` và `scripts/run_multi_rrf.py` tự động quét tham số trên `dev16`, khóa cấu hình chạy trên `test27`, chạy kiểm định Paired Permutation Test (10.000 lần lấy mẫu lại) và xuất tệp so sánh từng truy vấn.

Giao diện trình chiếu gồm `demo/index.html` (BM25 và KELLER), `demo/bm25_lead.html` (BM25 và LEAD) và `demo/app_streamlit.py`, hiển thị nội dung truy vấn, tội danh, bảng tổng hợp và top 10 kết quả.

## 2. Kết quả thực nghiệm trên tập test27

Tất cả bảng xếp hạng chính thức dưới đây đã chạy qua `scripts/evaluate.py` với mã thoát 0.

### Chế độ easy (812 cặp)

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

### Chế độ hard cho BM25 và LEAD (2.702 cặp)

| Phương pháp | NDCG@10 | NDCG@20 | NDCG@30 | MAP | P@5 | P@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 (Train64) | 0.6931 | 0.7462 | 0.8172 | 0.4099 | 0.3556 | 0.3593 |
| LEAD (epoch 3) | 0.7634 | 0.7969 | 0.8442 | 0.5117 | 0.4667 | 0.4519 |
| RRF BM25 + LEAD (alpha = 0.25) | 0.7800 | 0.8252 | 0.8636 | 0.5250 | 0.4815 | 0.4370 |

Cặp `BM25 + LEAD` ở chế độ `hard` đạt mức cải thiện rõ nhất (`+0.0166` NDCG@10, `+0.0283` NDCG@20, `+0.0133` MAP so với LEAD). Tổ hợp ba mô hình `RRF3` đạt `P@5 = 0.5185` cao nhất toàn bảng trên `test27 easy`. Thời gian chạy bước hợp nhất trên CPU là `0.0017` đến `0.0068` giây với 0 tham số huấn luyện.

## 3. Trạng thái bàn giao

Báo cáo chi tiết nằm tại `docs/experiments/RRF_final_report.md`. Nhánh `feat/rrf` đã đồng bộ với `origin/main` (`f97fdb6`), không xung đột tệp và sẵn sàng tạo Pull Request hợp nhất vào `main`.
