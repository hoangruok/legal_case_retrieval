# Tổng hợp tiến độ và kết luận nhánh RRF

Tài liệu này tổng hợp phần việc đã hoàn thành trên nhánh `feat/rrf` sau khi đồng bộ toàn bộ kết quả BM25, LEAD và KELLER từ `origin/main` (`f97fdb6`).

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

## 3. Kết luận rút ra sau từng giai đoạn

1. Chuẩn hóa dữ liệu và giao thức: Sự khác biệt về định dạng xuất (CSV 4 cột, CSV 3 cột, JSON), quy tắc hòa điểm và tập ứng viên dễ làm lệch kết quả khi ghép nhóm. Khóa manifest bằng SHA-256 và đối chiếu sai số dưới 1e-12 với `scripts/evaluate.py` bảo đảm tính nhất quán cho toàn bộ bảng so sánh.
2. Hợp nhất `BM25 + KELLER` (`easy`): Khi hai hệ thống chênh nhau lớn (`0.7141` so với `0.8772`), trọng số RRF lớn (`alpha = 0.25`) kéo điểm trung bình xuống nhẹ (`0.8705`) dù thắng trên 14 trên 27 truy vấn, do các ca BM25 nhiễu nặng như truy vấn 1355 kéo tụt trung bình. Giảm trọng số về `alpha = 0.05` giữ nguyên sức mạnh của KELLER (`0.8773`) và không làm giảm truy vấn nào.
3. Đối chứng Score Fusion và kiểm định thống kê: Trên tập dev16, chuẩn hóa Min-Max (`0.9203` tại `alpha = 0.15`) vượt RRF vì giữ lại biên độ tự tin của mô hình neural. Trên test27, phép kiểm định Paired Permutation Test xác nhận mọi phương pháp ghép đều vượt BM25 có ý nghĩa thống kê (`p <= 0.0002`), còn chênh lệch so với KELLER (`p = 0.3915` đến `0.9010`) nằm trong dao động ngẫu nhiên.
4. Hợp nhất `BM25 + LEAD` trên hai chế độ `easy` và `hard`: Khi khoảng cách chất lượng giữa hai mô hình hẹp hơn, RRF cải thiện rõ rệt ở chế độ `hard` (2.702 cặp), vượt LEAD trên 5 trên 6 độ đo (`+0.0166` NDCG@10, `+0.0283` NDCG@20, `+0.0133` MAP, `+0.0148` P@5). Ở chế độ hard có 70 ứng viên nhiễu mỗi truy vấn, LEAD bị giới hạn ở 512 token nên dễ mất chi tiết cuối bản án, còn BM25 đọc toàn văn `ajjbqk` nên lọc nhiễu hiệu quả.
5. Tổ hợp ba mô hình và chi phí thực thi: Đồng thuận `RRF3(0.10, 0.30, 0.60)` đạt `0.9156` NDCG@10 trên dev16 và đạt `P@5 = 0.5185` cao nhất toàn bảng trên test27, vượt BM25 (`p = 0.0001`) và vượt LEAD (`p = 0.0434`). Toàn bộ bước hợp nhất có 0 tham số huấn luyện và chạy trong `0.0017` đến `0.0068` giây trên CPU.

## 4. Trạng thái bàn giao

Báo cáo phân tích chi tiết nằm tại `docs/experiments/RRF_final_report.md`. Toàn bộ 55 ca kiểm thử tự động trong `tests/` chạy qua với mã thoát 0. Nhánh `feat/rrf` đã đồng bộ với `origin/main` (`f97fdb6`), không xung đột tệp và sẵn sàng tạo Pull Request hợp nhất vào `main`.
