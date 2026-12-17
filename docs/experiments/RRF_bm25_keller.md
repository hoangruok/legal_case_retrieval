# Báo cáo thực nghiệm, đối chứng và phân tích lỗi hợp nhất xếp hạng (BM25 và KELLER)

## 1. Mục tiêu và phạm vi thực nghiệm

Thí nghiệm này đánh giá hiệu quả của hai chiến lược hợp nhất xếp hạng là Weighted Reciprocal Rank Fusion (RRF, dựa trên thứ hạng) và Score Fusion chuẩn hóa Min-Max (dựa trên điểm số) khi kết hợp mô hình từ khóa BM25 (nhánh A) với mô hình tái biểu diễn bằng LLM dẫn hướng tri thức KELLER (nhánh B) trên bộ dữ liệu LeCaRD. Toàn bộ quá trình chạy và chấm điểm tuân thủ giao thức chung tại `docs/evaluation_protocol.md`, dùng cùng tệp chia `splits/lecard_split_seed42.json` và tập ứng viên khóa `splits/lecard_candidate_pools.json`.

Phạm vi so sánh áp dụng cho chế độ `easy` trên 16 truy vấn tập `dev16` (483 cặp) và 27 truy vấn tập `test27` (812 cặp), do tệp điểm KELLER công bố trên nhánh chính hiện cung cấp điểm cho tập ứng viên có nhãn. Toàn bộ kết quả chính thức đều đã xác minh qua công cụ chấm điểm chung `scripts/evaluate.py`.

## 2. Nguồn công khai và phần tự triển khai

1. Nguồn công khai: Công thức Reciprocal Rank Fusion gốc xuất phát từ bài báo của Cormack, Clarke và Buettcher (SIGIR 2009) với hằng số `k = 60`.
2. Phần tự thiết kế và cài đặt trên nhánh `feat/rrf`:
   - Cài đặt Weighted RRF hai nguồn, mở rộng hàm `multi_rrf` cho N mô hình (sẵn sàng ghép ba hệ thống `BM25 + KELLER + LEAD`) và cài đặt đối chứng Score Fusion chuẩn hóa Min-Max theo từng truy vấn trong `src/rrf/fusion.py`.
   - Chuẩn hóa quy tắc hòa điểm theo mã số ứng viên tăng dần dạng số nguyên để khớp hoàn toàn với `scripts/evaluate.py`.
   - Cài đặt bộ đọc đa định dạng (`src/rrf/schema.py`), kiểm định thống kê Paired Permutation Test và Bootstrap 95% CI trong `src/rrf/metrics.py`, cùng công cụ minh họa tại `scripts/build_demo.py`.

> Ghi chú (17/12/2026): các file mã nêu trên đã được gỡ khỏi `main` khi repo chỉ giữ một bản cài RRF là `scripts/rrf.py`; xem lại tại commit `2a58cea`. Kết quả trong `results/rrf/` giữ nguyên. Xem [rrf.md](../rrf.md#bố-cục-resultsrrf).

## 3. Kết quả đối chứng Rank Fusion và Score Fusion

### 3.1. Chọn trọng số alpha trên tập dev16 (483 cặp, chế độ easy)

| Phương pháp | NDCG@10 | NDCG@20 | NDCG@30 | MAP | P@5 | P@10 | Thời gian ghép (giây) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 (Train64) | 0.7114 | 0.7586 | 0.8437 | 0.5031 | 0.4000 | 0.3937 | - |
| KELLER (step80) | 0.9091 | 0.9381 | 0.9629 | 0.7372 | 0.5875 | 0.5188 | - |
| RRF lưới chuẩn (alpha = 0.25) | 0.8771 | 0.8979 | 0.9270 | 0.6281 | 0.5500 | 0.5375 | 0.0008 |
| RRF lưới chuẩn (alpha = 0.50) | 0.8015 | 0.8447 | 0.8911 | 0.5459 | 0.5000 | 0.5062 | 0.0007 |
| RRF lưới chuẩn (alpha = 0.75) | 0.7489 | 0.7948 | 0.8702 | 0.5182 | 0.5000 | 0.4188 | 0.0008 |
| RRF mở rộng (alpha = 0.05) | 0.9093 | 0.9387 | 0.9631 | 0.7380 | 0.5875 | 0.5188 | 0.0007 |
| ScoreFusion Min-Max (alpha = 0.25) | 0.9172 | 0.9383 | 0.9638 | 0.7421 | 0.6000 | 0.5437 | 0.0011 |
| ScoreFusion Min-Max (alpha = 0.15) | 0.9203 | 0.9371 | 0.9645 | 0.7431 | 0.6000 | 0.5500 | 0.0010 |

Trên tập `dev16`, Score Fusion vượt RRF rõ rệt tại cùng mức trọng số `alpha = 0.25` (0.9172 so với 0.8771 NDCG@10) và đạt đỉnh `0.9203` tại `alpha = 0.15`. Lý do là chuẩn hóa Min-Max giữ lại khoảng cách độ tự tin của KELLER, không để một ứng viên nhiễu đứng đầu BM25 nhận đóng góp cố định như công thức thứ hạng.

### 3.2. Kết quả khóa cứng trên tập test27 (812 cặp) và kiểm định thống kê

| Phương pháp | NDCG@10 | NDCG@20 | NDCG@30 | MAP | P@5 | P@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 (Train64) | 0.7141 | 0.7721 | 0.8610 | 0.4238 | 0.3852 | 0.3630 |
| KELLER (step80) | 0.8772 | 0.9161 | 0.9495 | 0.6164 | 0.4889 | 0.4667 |
| RRF chuẩn (alpha = 0.25) | 0.8705 | 0.9066 | 0.9431 | 0.5988 | 0.4741 | 0.4667 |
| RRF mở rộng (alpha = 0.05) | 0.8773 | 0.9144 | 0.9496 | 0.6167 | 0.4889 | 0.4667 |
| ScoreFusion Min-Max (alpha = 0.25) | 0.8729 | 0.9110 | 0.9450 | 0.5888 | 0.4370 | 0.4704 |
| ScoreFusion Min-Max (alpha = 0.15) | 0.8765 | 0.9166 | 0.9500 | 0.6060 | 0.4444 | 0.4593 |

Kết quả kiểm định Paired Permutation Test (10.000 lần lấy mẫu lại, `seed = 42`) trên 27 truy vấn của tập `test27` cho thấy:

| Cặp so sánh trên test27 | Độ đo | Chênh lệch trung bình | Khoảng tin cậy 95% | p-value | Kết luận thống kê |
| :--- | :--- | :---: | :---: | :---: | :--- |
| RRF (alpha = 0.25) so với BM25 | NDCG@10 | +0.1564 | [+0.0975, +0.2194] | 0.0001 | Vượt có ý nghĩa (p < 0.05) |
| RRF (alpha = 0.05) so với BM25 | NDCG@10 | +0.1631 | [+0.0995, +0.2314] | 0.0002 | Vượt có ý nghĩa (p < 0.05) |
| ScoreFusion (alpha = 0.15) so với BM25 | NDCG@10 | +0.1624 | [+0.1014, +0.2276] | 0.0001 | Vượt có ý nghĩa (p < 0.05) |
| RRF (alpha = 0.25) so với KELLER | NDCG@10 | -0.0067 | [-0.0214, +0.0057] | 0.3915 | Không có ý nghĩa thống kê |
| RRF (alpha = 0.05) so với KELLER | NDCG@10 | +0.0001 | [+0.0000, +0.0003] | 0.5024 | Không có ý nghĩa thống kê |
| ScoreFusion (alpha = 0.15) so với KELLER | NDCG@10 | -0.0007 | [-0.0111, +0.0094] | 0.9010 | Không có ý nghĩa thống kê |

Cả RRF lẫn Score Fusion đều vượt xa BM25 với độ tin cậy thống kê rất cao (p <= 0.0002). Khi so với KELLER đơn lẻ trên 27 truy vấn, mọi chênh lệch trung bình đều nằm trong vùng dao động ngẫu nhiên (p > 0.39). Với hai hệ thống chênh nhau khoảng 0.16 đến 0.20 điểm NDCG@10, phương pháp ghép hạng hoặc ghép điểm tuyến tính với trọng số cố định không tạo ra bứt phá có ý nghĩa thống kê trên toàn tập test.

## 4. Bảng chi phí huấn luyện, tham số và phần cứng

| Phương pháp | Số tham số huấn luyện | Phần cứng sử dụng | Chi phí huấn luyện | Thời gian suy luận test27 |
| :--- | :---: | :--- | :--- | :--- |
| BM25 (Train64) | 0 | CPU | Tính thống kê IDF trên 5.780 tài liệu | 46.3800 giây |
| KELLER (step80) | 102.267.648 (CSHaitao/SAILER_zh) | Kaggle 2 GPU Tesla T4 (FP16) | 8.999,64 giây (10 epoch trên LeCaRDv2, dùng cache sub-facts Qwen) | 211.7300 giây (1 GPU T4) |
| LEAD (epoch 3) | 252.566.016 (thunlp/Lawformer) | Kaggle 2 GPU Tesla T4 (FP32) | Khoảng 18 giờ (3 epoch, ~6 giờ/epoch trên 98.060 cặp) | Đã có số `test27` (`0.7953` easy; `0.7634` hard) |
| RRF / ScoreFusion | 0 | CPU | Không cần huấn luyện | 0.0012 đến 0.0020 giây |

## 5. Phân tích lỗi NLP và LLM trên các truy vấn tiêu biểu

Trên tập `test27`, ở cấu hình RRF chuẩn `alpha = 0.25`, kết quả thắng KELLER trên 14 truy vấn, hòa trên 5 truy vấn và thua trên 8 truy vấn. Dưới đây là phân tích cơ chế lỗi ngôn ngữ và pháp lý của bốn trường hợp đại diện trích từ `query.json`.

### 5.1. Nhóm BM25 thất bại và kéo RRF tụt điểm (truy vấn 1355 và 4852)

1. **Truy vấn 1355 (Tội lừa đảo chiếm đoạt tài sản, 292 ký tự)**: BM25 chỉ đạt `0.3482` NDCG@10 và `0.0474` MAP, trong khi KELLER đạt `0.6508` NDCG@10 và `0.5500` MAP, khiến RRF (`alpha = 0.25`) tụt xuống `0.5099` NDCG@10.
   - **Nguyên nhân ngôn ngữ học**: Nội dung truy vấn mô tả bối cảnh dài về việc nhân viên đã nghỉ hưu của phân cục đường sắt Thành Đô vẫn quay lại thu tiền thuê ki-ốt rồi chiếm đoạt. Văn bản chứa dày đặc từ khóa hành chính ("phân cục đường sắt", "tiền thuê ki-ốt", "nghỉ hưu"). BM25 bị nhiễu tần suất từ vựng từ các danh từ bối cảnh này nên xếp các vụ án tranh chấp lao động hoặc tham ô có cùng bối cảnh lên đầu. Ngược lại, bước rút gọn sub-facts của KELLER tách riêng hành vi "giả danh nhân viên đơn vị để lừa tiền thuê" nên nhận diện đúng bản chất tội lừa đảo.
2. **Truy vấn 4852 (Tội cố ý hủy hoại tài sản, 445 ký tự)**: BM25 đạt `0.3398` NDCG@10, KELLER đạt `0.9126`, RRF tụt xuống `0.8458`.
   - **Nguyên nhân ngôn ngữ học**: Truy vấn kể lại lịch sử giao khoán đất trồng cây ăn quả từ năm 1985, đổi đất năm 1989 và trồng cây tỳ bà qua nhiều năm trước khi xảy ra hành vi phá hoại. BM25 khớp nhầm vào các vụ án dân sự hoặc tranh chấp đất đai nông thôn có các từ khóa "tổ dân phố", "đất canh tác", "hợp đồng giao khoán". KELLER lọc bỏ phần lịch sử dân sự dài dòng để giữ lại hành vi cốt lõi là cố ý phá hoại tài sản của người khác.

### 5.2. Nhóm BM25 bổ trợ thành công cho KELLER (truy vấn 25 và 3862)

1. **Truy vấn 25 (Tội nhận hối lộ của người không phải công chức nhà nước, 196 ký tự)**: BM25 đạt tuyệt đối `1.0000` NDCG@10, vượt KELLER (`0.8950`), giúp RRF (`alpha = 0.25`) kéo điểm lên `0.9221`.
   - **Nguyên nhân NLP/LLM**: Truy vấn ngắn gọn, nêu trực diện chức danh đặc thù ("Bí thư chi bộ thôn/tổ dân cư"), hành vi lợi dụng giải phóng mặt bằng và số tiền nhận hối lộ chính xác (`339.000` tệ). Khi LLM của KELLER khái quát hóa thành sub-facts trừu tượng, ranh giới tinh vi giữa "nhận hối lộ của công chức nhà nước" và "nhận hối lộ của người không phải công chức" dễ bị mờ đi. BM25 giữ nguyên toàn bộ cụm từ định danh chức danh cấp cơ sở nên phân loại chính xác tuyệt đối.
2. **Truy vấn 3862 (Tội giam giữ người trái pháp luật và Tội cướp tài sản, 655 ký tự)**: BM25 đạt `0.5771`, KELLER đạt `0.9438`, nhưng RRF đạt `0.9800` (cao hơn cả hai mô hình thành phần).
   - **Nguyên nhân bổ trợ**: Đây là vụ án đa tội danh dài 655 ký tự (nghi ngờ bị lừa tiền "tiếp rượu", hẹn gặp đòi tiền, đánh đập và giữ người). Mô hình đơn lẻ dễ nghiêng về một trong hai tội danh; khi cả BM25 và KELLER cùng xếp các án lệ có đủ cả hai hành vi ("đòi nợ kiểu ép buộc" và "giam giữ trái phép") ở nhóm trên, cơ chế đồng thuận của RRF đẩy chính xác các án lệ đa tội danh này lên top đầu.

## 6. Kết luận và liên kết sang báo cáo tổng hợp

Thực nghiệm trên cặp `BM25 + KELLER` cho thấy hai kết luận rõ ràng. Thứ nhất, khi ghép một hệ thống từ khóa yếu hơn đáng kể với một hệ thống LLM mạnh, việc gán trọng số thứ hạng lớn (alpha từ 0.25 trở lên) dễ đưa nhiễu từ vựng vào top đầu; chuẩn hóa điểm Min-Max khắc phục tốt hơn trên tập dev nhưng không tạo khác biệt có ý nghĩa thống kê trên test27. Thứ hai, hai hệ thống bổ trợ rõ nhất ở các vụ án đa tội danh hoặc có cụm danh từ định tội đặc thù.

Khi nhánh C hoàn thiện kết quả LEAD cho `dev16` và `test27`, toàn bộ phép ghép `BM25 + LEAD`, `LEAD + KELLER` và tổ hợp 3 hệ thống `BM25 + LEAD + KELLER` đã được chạy và tổng hợp đầy đủ tại `docs/experiments/RRF_final_report.md`.
