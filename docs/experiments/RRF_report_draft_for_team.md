# Bản thảo nội dung từng mục của Thành viên D cho báo cáo chung

Tài liệu này cung cấp nội dung hoàn chỉnh cho các mục liên quan đến nhánh `feat/rrf` (Thành viên D - Hoàng Nam Khánh), viết theo đúng cấu trúc 10 mục của khung báo cáo nhóm để ghép trực tiếp vào bản báo cáo cuối cùng.

---

## Mục 3.4. RRF và Score Fusion

**Ý tưởng và pipeline.** Phương pháp Reciprocal Rank Fusion (RRF) của Cormack, Clarke và Buettcher (SIGIR 2009) kết hợp nhiều danh sách xếp hạng theo công thức có trọng số:

`score(d) = sum_i (w_i / (k + rank_i(d)))`

Trong đó `k = 60` là hằng số làm mượt, `rank_i(d)` là thứ hạng (bắt đầu từ 1) của ứng viên `d` trong hệ thống thứ `i`, và `sum_i w_i = 1`. RRF chỉ sử dụng thứ hạng nên không phụ thuộc vào độ lệch thang điểm giữa BM25 (điểm không bị chặn) và các mô hình neural (điểm trong đoạn 0 đến 1 hoặc logit). Để đối chứng vai trò của độ tự tin theo điểm số, nhánh còn cài đặt phương pháp Score Fusion chuẩn hóa Min-Max từng truy vấn về đoạn `[0, 1]` rồi kết hợp tuyến tính `alpha * s_BM25 + (1 - alpha) * s_neural`, cùng hàm `multi_rrf` cho phép ghép ba hệ thống `BM25 + LEAD + KELLER`.

**Đầu vào và đầu ra.** Bộ đọc dữ liệu hỗ trợ đồng thời tệp CSV 4 cột (`BM25`, `LEAD`), tệp CSV 3 cột chỉ có điểm (`KELLER`) và tệp JSON. Mọi đầu vào đều được kiểm tra khớp danh sách truy vấn từ `splits/lecard_split_seed42.json`, khớp tập ứng viên khóa từ `splits/lecard_candidate_pools.json`, kiểm tra chặt thứ tự giảm dần theo điểm số (`verify_score_order=True`) và áp dụng quy tắc hòa điểm theo `candidate_id` số nguyên tăng dần. Phép cộng điểm trong `multi_rrf` sử dụng `math.fsum` để tránh sai số thứ tự cộng số thực. Trọng số `alpha` được quét trên `Dev16` và khóa cứng trước khi chạy `Test27`.

**Nguồn và đóng góp.** Công thức RRF gốc lấy từ bài báo SIGIR 2009. Phần hợp nhất kết hợp đầy đủ đóng góp từ nhánh `feat/rrf` và nhánh `feat/rrf-protocol` trên nhánh `feat/rrf` (Pull Request #24): mô đun chuẩn hóa (`src/rrf/schema.py`), thuật toán Weighted RRF, `multi_rrf` và Score Fusion (`src/rrf/fusion.py`), kiểm định thống kê Paired Permutation Test (`src/rrf/metrics.py`), các kịch bản đánh giá (`scripts/run_rrf_eval.py`, `scripts/run_multi_rrf.py`, `scripts/rrf.py`), 75 ca kiểm thử tự động (55 ca của `src/rrf` và 20 ca trong `tests/test_rrf.py`) và giao diện demo (`scripts/build_demo.py`, `scripts/rrf_demo.py`, `demo/`).

---

## Mục 4. Thiết lập thực nghiệm và Bảng 1 (bổ sung cho RRF / Score Fusion)

**Chọn cấu hình cho phần hợp nhất.** Cố định hằng số `k = 60`. Trên tập `Dev16`, quét lưới trọng số chuẩn `alpha in {0.25, 0.50, 0.75}` cùng lưới mở rộng `alpha in {0.05, 0.10, 0.15, 0.20}` cho `BM25` theo tiêu chí `NDCG@10` chế độ easy (và hard với cặp `BM25 + LEAD`). Theo đúng giao thức chọn trên `Dev16`, cặp `BM25 + LEAD` khóa `alpha = 0.05` ở cả easy (`0.8748`) và hard (`0.8315`). Đối với tổ hợp ba mô hình `BM25 + LEAD + KELLER`, quét lưới simplex bước `0.25` trên `Dev16 easy` chọn nghiệm tối ưu `(0.00, 0.50, 0.50)` (`LEAD 0.50 + KELLER 0.50`, `NDCG@10 = 0.9241`), còn khi ép giữ `w_BM25 > 0`, cấu hình `(0.10, 0.30, 0.60)` đạt `0.9156`. Tất cả cấu hình được khóa cứng trước khi chạy trên `Test27`.

![Biến thiên NDCG@10 theo trọng số alpha trên Dev16](figures/fig1_alpha_sensitivity_dev16.png)

*Hình 1: Biến thiên NDCG@10 theo trọng số alpha cho BM25 trên tập Dev16 chế độ easy đối với RRF và Score Fusion.*

**Bổ sung dòng chi phí vào Bảng 1.**

| Phương pháp | Phần cứng | Thời gian đã ghi | Tham số huấn luyện |
| :--- | :--- | :--- | :---: |
| RRF / ScoreFusion (2 mô hình, easy) | CPU (Ryzen 7 7735HS) | `0.0017` đến `0.0020` giây cho 27 truy vấn | 0 |
| RRF (BM25 + LEAD, hard) | CPU (Ryzen 7 7735HS) | `0.0067` đến `0.0068` giây cho 27 truy vấn | 0 |
| RRF3 (BM25 + LEAD + KELLER, easy) | CPU (Ryzen 7 7735HS) | `0.0022` giây cho 27 truy vấn | 0 |

---

## Mục 6. So sánh trên giao thức chung (Bảng 4 và Bảng 5 cập nhật)

Tất cả bảng xếp hạng hợp nhất dưới đây đều đã xác minh bằng `scripts/evaluate.py` với mã thoát 0.

### Bảng 4 cập nhật. Kết quả Test27 easy (27 truy vấn, 812 cặp có nhãn)

| Phương pháp | NDCG@10 | NDCG@20 | NDCG@30 | MAP | P@5 | P@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 (Train64) | 0.7141 | 0.7721 | 0.8610 | 0.4238 | 0.3852 | 0.3630 |
| LEAD (epoch 3) | 0.7953 | 0.8476 | 0.9010 | 0.5319 | 0.4815 | 0.4556 |
| KELLER (step80) | 0.8772 | 0.9161 | 0.9495 | 0.6164 | 0.4889 | 0.4667 |
| RRF BM25 + LEAD (alpha = 0.05, khóa từ dev) | 0.7953 | 0.8490 | 0.9009 | 0.5312 | 0.4815 | 0.4556 |
| RRF BM25 + LEAD (alpha = 0.25, hậu kiểm) | 0.7978 | 0.8494 | 0.9044 | 0.5372 | 0.4815 | 0.4444 |
| ScoreFusion BM25 + LEAD (alpha = 0.05) | 0.7999 | 0.8492 | 0.9020 | 0.5351 | 0.4815 | 0.4519 |
| RRF BM25 + KELLER (alpha = 0.25) | 0.8705 | 0.9066 | 0.9431 | 0.5988 | 0.4741 | 0.4667 |
| RRF BM25 + KELLER (alpha = 0.05) | 0.8773 | 0.9144 | 0.9496 | 0.6167 | 0.4889 | 0.4667 |
| RRF LEAD + KELLER (alpha = 0.50) | 0.8535 | 0.8975 | 0.9337 | 0.5994 | 0.5333 | 0.4704 |
| ScoreFusion BM25 + KELLER (alpha = 0.15) | 0.8765 | 0.9166 | 0.9500 | 0.6060 | 0.4444 | 0.4593 |
| RRF3 BM25 + LEAD + KELLER (0.10, 0.30, 0.60) | 0.8655 | 0.9074 | 0.9383 | 0.5966 | 0.5185 | 0.4667 |

### Bảng 5 cập nhật. Phân tích bổ sung trên Test27 hard (2.702 cặp)

| Phương pháp | NDCG@10 | NDCG@20 | NDCG@30 | MAP | P@5 | P@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 (Train64) | 0.6931 | 0.7462 | 0.8172 | 0.4099 | 0.3556 | 0.3593 |
| LEAD (epoch 3) | 0.7634 | 0.7969 | 0.8442 | 0.5117 | 0.4667 | 0.4519 |
| RRF BM25 + LEAD (alpha = 0.05, khóa từ dev) | 0.7642 | 0.8005 | 0.8443 | 0.5126 | 0.4667 | 0.4519 |
| RRF BM25 + LEAD (alpha = 0.25, hậu kiểm) | 0.7800 | 0.8252 | 0.8636 | 0.5250 | 0.4815 | 0.4370 |

![So sánh NDCG@10 và MAP trên tập Test27](figures/fig2_test27_comparison.png)

*Hình 2: So sánh NDCG@10 và MAP của các mô hình đơn lẻ và các cấu hình hợp nhất trên tập Test27 ở cả hai chế độ easy và hard.*

**Diễn giải kết quả và kiểm định thống kê.** Trên tập Test27 easy, phép kiểm định Paired Permutation Test (10.000 lần lấy mẫu lại) xác nhận các cấu hình RRF và Score Fusion đều vượt BM25 có ý nghĩa thống kê (`p <= 0.0033` cho `BM25 + LEAD` và `p <= 0.0002` cho `BM25 + KELLER` ở chỉ số NDCG@10). Theo đúng giao thức khóa tham số từ Dev16 (`alpha = 0.05`), `BM25 + LEAD` giữ nguyên `0.7953` ở easy và tăng nhẹ `+0.0008` NDCG@10 ở hard (`0.7642` so với `0.7634`); mức `0.7800` tại `alpha = 0.25` chỉ mang tính hậu kiểm nhạy cảm tham số do trên Dev16 `0.25` thấp hơn LEAD. Trên lưới đều bước `0.25` cho ba mô hình trên Dev16, nghiệm tối ưu là `LEAD + KELLER (alpha = 0.50)` (`0.9241`), đạt `P@5 = 0.5333` và `P@10 = 0.4704` cao nhất toàn bảng trên Test27 và vượt LEAD có ý nghĩa thống kê (`p = 0.0190`), còn chênh lệch so với KELLER (`-0.0236`, `p = 0.2249`) nằm trong dao động ngẫu nhiên. Khi ép giữ `BM25 > 0`, `RRF3(0.10, 0.30, 0.60)` đạt `P@5 = 0.5185` và vượt LEAD có ý nghĩa thống kê về NDCG@10 (`p = 0.0434`).

---

## Mục 7. Phân tích lỗi bổ sung cho nhánh RRF

Ở cặp `BM25 + KELLER` (`alpha = 0.25`), RRF cải thiện 14 trên 27 truy vấn, hòa 5 truy vấn và giảm điểm 8 truy vấn so với KELLER đơn lẻ.

![Chênh lệch NDCG@10 từng truy vấn trên Test27](figures/fig3_per_query_delta_test27.png)

*Hình 3: Phân bố mức tăng giảm NDCG@10 theo từng truy vấn giữa RRF (BM25 + KELLER, alpha = 0.25) và KELLER trên Test27.*

Hai truy vấn điển hình được BM25 bổ trợ thành công gồm truy vấn `3862` (tội giam giữ người trái pháp luật và cướp tài sản, dài 655 ký tự) và truy vấn `25` (tội nhận hối lộ của người không phải công chức nhà nước, dài 196 ký tự). Ở truy vấn `25`, BM25 đạt tuyệt đối `1.0000` NDCG@10 nhờ khớp chính xác cụm danh từ chức danh bí thư chi bộ thôn và số tiền `339.000` tệ, giúp RRF nâng điểm từ `0.8950` (KELLER) lên `0.9221`. Ở truy vấn `3862`, đồng thuận giữa BM25 (`0.5771`) và KELLER (`0.9438`) đưa các án lệ đa tội danh lên đầu bảng và đạt `0.9800` NDCG@10.

Hai truy vấn tụt điểm mạnh là `1355` (giảm `0.1409` NDCG@10) và `4852` (giảm `0.0668`). Cả hai văn bản đều chứa nhiều từ khóa bối cảnh hành chính hoặc lịch sử tranh chấp đất đai kéo dài khiến BM25 bị nhiễu tần suất từ vựng (`0.3482` và `0.3398`). Do công thức RRF chỉ nhìn thứ hạng mà không biết độ tự tin của từng mô hình, ứng viên nhiễu ở top đầu BM25 đã kéo thứ hạng đúng của KELLER đi xuống khi đặt trọng số `alpha = 0.25`.

---

## Mục 8. Demo trực quan hóa kết quả

Nhánh `feat/rrf` cung cấp hai chế độ trình chiếu phục vụ bảo vệ đồ án mà không cần chạy lại mô hình học sâu:

1. Ba trang web HTML tĩnh độc lập (`demo/index.html` cho `BM25 + KELLER`, `demo/bm25_lead.html` cho `BM25 + LEAD` và `demo/lead_keller.html` cho `LEAD + KELLER`) mở trực tiếp trên trình duyệt, không nhúng dữ liệu raw của LeCaRD vào Git.
2. Ứng dụng Streamlit tại `demo/app_streamlit.py` và `scripts/rrf_demo.py` đọc động văn bản truy vấn, nhãn và bản dịch tiếng Việt từ `data/LeCaRD/` (nếu có trên máy).

![Giao diện Demo so sánh BM25, KELLER và RRF](figures/fig4_demo_ui_real.png)

*Hình 4: Giao diện Demo thực tế hiển thị bảng chỉ số tổng hợp, nội dung truy vấn, nhãn tội danh và bảng đối chiếu Top-10 giữa BM25, KELLER và RRF kèm độ dịch chuyển thứ hạng.*

Giao diện hỗ trợ lọc nhanh nhóm truy vấn (tất cả, ca phân tích tiêu biểu, truy vấn RRF cải thiện, hòa, giảm điểm), hiển thị nhãn liên quan `0–3` và mũi tên thay đổi thứ hạng so với từng mô hình thành phần. Lệnh chạy bản Streamlit từ thư mục gốc:

```powershell
streamlit run demo/app_streamlit.py
```

---

## Mục 9. Kết luận và Mục 10.2–10.3 (Cập nhật phần của Thành viên D)

**Kết luận cho phần hợp nhất.** Kết quả thực nghiệm khẳng định RRF và Score Fusion không tốn chi phí huấn luyện và chạy trong vài mili giây trên CPU. Khi hai mô hình chênh lệch quá lớn ở chế độ easy (`BM25` và `KELLER`), trọng số thứ hạng lớn dễ kéo nhiễu vào top đầu; chuẩn hóa điểm Min-Max khắc phục tốt trên `Dev16` (`0.9203`), còn hạ trọng số về `0.05` giữ ổn định trên `Test27` (`0.8773`). Khi hai mô hình neural có thế mạnh bổ trợ nhau (`LEAD + KELLER`, `alpha = 0.50`), RRF đạt đỉnh `0.9241` trên `Dev16` và đạt `P@5 = 0.5333`, `P@10 = 0.4704` cao nhất toàn bảng trên `Test27`. Tổ hợp ba mô hình `RRF3(0.10, 0.30, 0.60)` đạt `P@5 = 0.5185` và vượt LEAD có ý nghĩa thống kê.

**Truy vết kết quả (bổ sung cho Mục 10.2).** Toàn bộ mã nguồn, kết quả thực nghiệm, bảng kiểm định thống kê và demo của phần hợp nhất được tích hợp trên nhánh `feat/rrf` (Pull Request #24), bao gồm: `src/rrf/`, `scripts/run_rrf_eval.py`, `scripts/run_multi_rrf.py`, `scripts/build_demo.py`, `scripts/generate_report_figures.py`, `scripts/rrf.py`, `scripts/rrf_demo.py`, `results/rrf/`, `demo/` và 5 bộ kiểm thử trong `tests/test_{schema,fusion,metrics,integration,rrf}.py`.

**Phân công (cập nhật Mục 10.3).** Hoàng Nam Khánh (Thành viên D) phụ trách chuẩn hóa dữ liệu đầu vào đa định dạng, cài đặt Weighted RRF, `multi_rrf`, Score Fusion Min-Max, chạy thực nghiệm đánh giá trên `BM25 + KELLER`, `BM25 + LEAD` (easy và hard) và tổ hợp ba mô hình, thực hiện kiểm định thống kê, phân tích lỗi và xây dựng Demo HTML/Streamlit trên nhánh `feat/rrf` (Pull Request #24).
