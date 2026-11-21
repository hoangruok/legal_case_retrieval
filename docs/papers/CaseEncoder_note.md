# Ghi chú đọc paper CaseEncoder

**Tên bài báo:** CaseEncoder: A Knowledge-enhanced Pre-trained Model for Legal Case Encoding  
**Tác giả:** Yixiao Ma, Yueyue Wu, Weihang Su, Qingyao Ai và Yiqun Liu  
**Công bố:** EMNLP 2023, trang 7134–7143  
**Bài báo:** [ACL Anthology](https://aclanthology.org/2023.emnlp-main.441/)  
**Mã nguồn:** [myx666/CaseEncoder](https://github.com/myx666/CaseEncoder)

## 1. Bài toán và động cơ

Bài báo nghiên cứu **truy hồi vụ án tương tự** (*legal case retrieval*): với một vụ án truy vấn, hệ thống tìm và xếp hạng các vụ án trong tập ứng viên theo mức độ liên quan.

Theo tác giả, một số PLMs cho lĩnh vực pháp lý chủ yếu thích ứng với miền luật bằng cách tiếp tục tiền huấn luyện trên văn bản pháp lý hoặc mở rộng độ dài đầu vào. Những hướng này chưa nhất thiết giúp mô hình nắm đầy đủ các đặc trưng và quan hệ pháp lý ở mức chi tiết. Ngoài ra, việc gán nhãn mức độ liên quan giữa các vụ án cần kiến thức chuyên môn và tốn công sức.

CaseEncoder được đề xuất để đưa tri thức pháp lý chi tiết vào quá trình chuẩn bị dữ liệu và tiền huấn luyện, qua đó cải thiện biểu diễn vụ án.

## 2. Đầu vào

Đầu vào gồm:
- **Vụ án truy vấn `q`:** thường là vụ án đang chờ xét xử và truy vấn chỉ chứa phần tình tiết (*Facts*).
- **Danh sách vụ án ứng viên:** các vụ án trước đó cần được đánh giá mức độ liên quan với `q`. Danh sách này là tập để hệ thống xếp hạng.

Một văn bản vụ án ứng viên có ba phần được bài báo nêu là:

- **Facts:** tình tiết khách quan của vụ án được tòa án xác định dựa trên chứng cứ.
- **Holding:** lập luận, nhận định hoặc lý do pháp lý của thẩm phán đối với vụ án.
- **Decision:** phán quyết cuối cùng, có thể gồm tội danh, mức án và các điều luật liên quan.

Trong thiết lập đánh giá ở mục 5.3, tác giả mã hóa riêng toàn bộ nội dung truy vấn được cung cấp và phần Facts của từng vụ án ứng viên. Không nên hiểu rằng cả Holding và Decision đều được đưa vào mô hình khi truy hồi.

## 3. Đầu ra

CaseEncoder tạo embedding cho truy vấn và cho từng ứng viên. Trong thí nghiệm của bài báo, hệ thống tính độ tương đồng cosine giữa các vector rồi sắp xếp ứng viên theo điểm từ cao xuống thấp. Kết quả của quy trình truy hồi là danh sách vụ án được xếp hạng theo mức độ liên quan ước lượng với truy vấn.

## 4. Ý tưởng chính của CaseEncoder

CaseEncoder sử dụng Chinese-RoBERTa làm mô hình nền và kết hợp hai bước:

1. **Lấy mẫu vụ án dựa trên tri thức pháp lý:** phân tích các điều luật thành những nhánh tình huống chi tiết, tạo đặc trưng pháp lý và tính trọng số liên quan giữa các vụ án. Các trọng số này đóng vai trò hỗ trợ lựa chọn dữ liệu tiền huấn luyện.
2. **Tiền huấn luyện hướng pháp lý:** kết hợp Masked Language Modeling (MLM) với học tương phản chi tiết (*fine-grained contrastive learning*). Mục tiêu là biểu diễn được cả nội dung tình tiết lẫn các yếu tố pháp lý liên quan.

Hai tác vụ tiền huấn luyện cụ thể:

- **MLM:** tác giả chọn phần Facts, che ngẫu nhiên 15% token và yêu cầu mô hình dự đoán các token bị che từ ngữ cảnh. Tác vụ này hỗ trợ học biểu diễn ngữ nghĩa có ngữ cảnh của tình tiết vụ án; nó không trực tiếp gắn nhãn hay trích xuất những tình tiết chính.
- **Fine-grained contrastive learning:** sử dụng các vụ án đã lấy mẫu cùng tín hiệu liên quan pháp lý để điều chỉnh khoảng cách giữa các embedding. Các trường hợp liên quan được kéo gần hơn, các trường hợp khác lớp được đẩy xa hơn, có xét mức độ liên quan thay vì chỉ coi mọi cặp là giống hoặc khác hoàn toàn.

Tác giả đề xuất **Biased Circle Loss** (BCL) cho tác vụ thứ hai: mở rộng Circle Loss sang thiết lập nhiều lớp và đưa trọng số liên quan pháp lý vào hàm mất mát. Mục tiêu tổng hợp kết hợp mất mát MLM và BCL: `L_total = L_MLM + λ * L_BCL`.

## 5. Cách sử dụng tri thức pháp lý

Bước tách điều luật thành *branches* chỉ là khởi đầu của quy trình lấy mẫu:

1. Tách một điều luật thành các cụm và kết hợp chúng theo quan hệ trong điều luật để tạo những **nhánh** mô tả các tình huống cụ thể.
2. Biểu diễn mỗi nhánh thành một chuỗi từ sau tiền xử lý. Một điều luật có thể có nhiều nhánh; hai vụ án cùng liên quan đến một điều luật vẫn có thể ứng với các nhánh khác nhau.
3. Với dữ liệu phục vụ tiền huấn luyện, trích phần **Holding** của vụ án và dùng **BM25** tính điểm giữa Holding và các chuỗi nhánh của điều luật tương ứng. Các điểm này tạo thành đặc trưng pháp lý chi tiết của vụ án.
4. Tính trọng số liên quan giữa hai vụ án dựa trên mức độ trùng lặp điều luật và độ tương đồng giữa các đặc trưng pháp lý chi tiết. Tác giả dùng trọng số như một **nhãn giả** để hỗ trợ lấy mẫu và học tương phản.

Vai trò BM25 trong bước tạo đặc trưng trên khác với việc dùng BM25 làm **baseline truy hồi** để nhóm so sánh sau này.

## 6. Dữ liệu và thiết lập đánh giá

Tác giả đánh giá trên ba bộ dữ liệu: **LeCaRD**, **CAIL2021-LCR** và **CAIL2022-LCR**. Bài báo tập trung vào các vụ án thuộc hệ thống pháp luật Trung Quốc, đặc biệt là lĩnh vực hình sự.

Các độ đo được báo cáo là **NDCG@10, NDCG@20 và NDCG@30**, dùng để đánh giá chất lượng xếp hạng ở các vị trí đầu.

Thiết lập trong bài là zero-shot đối với các bộ đánh giá: mô hình đã được tiền huấn luyện trước, nhưng không được tiếp tục fine-tune trên các bộ dữ liệu đánh giá trong thí nghiệm này. Tác giả cho biết họ dùng cả phần train và test của các benchmark để đánh giá trong thiết lập đó. Khi nhóm mình chia train/dev/test riêng, cần phân biệt kết quả so sánh chung của nhóm với phép tái lập theo thiết lập gốc.

## 7. Kết quả công bố trên LeCaRD

Theo Table 1:

| Phương pháp | NDCG@10 | NDCG@20 | NDCG@30 |
|---|---:|---:|---:|
| RoBERTa | 0,748 | 0,762 | 0,791 |
| RoBERTa-Legal | 0,742 | 0,764 | 0,806 |
| **CaseEncoder** | **0,785** | **0,803** | **0,839** |

CaseEncoder đạt kết quả cao nhất ở cả ba độ đo trên LeCaRD so với các baseline được liệt kê trong bảng. Tác giả báo cáo khác biệt trên LeCaRD có ý nghĩa thống kê theo kiểm định Wilcoxon.

Không nên khái quát rằng mọi kết quả trên cả ba bộ dữ liệu đều có ý nghĩa thống kê: tác giả nói có một ngoại lệ ở **NDCG@30 của RoBERTa-Legal trên CAIL2021-LCR**.

## 8. Mã nguồn và checkpoint

- **Repo:** https://github.com/myx666/CaseEncoder
- README liên kết tới checkpoint mà tác giả cho biết là checkpoint được báo cáo trong paper.
- README cho biết dữ liệu tiền huấn luyện và validation không được đưa vào repository do giới hạn dung lượng. Cần kiểm tra khả năng truy cập tài nguyên và chạy thực tế trước khi cam kết tái lập.

README đưa lệnh đánh giá checkpoint: (các đường dẫn là chỗ cần thay bằng đường dẫn thực tế)

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=1 test.py --checkpoint YOUR_CHECKPOINT_PATH --config config/Caseformer.config --gpu 0 --result YOUR_RESULT_STORAGE_PATH
```

Lệnh `train.py --checkpoint ...` trong README là tiếp tục huấn luyện từ checkpoint; lệnh `test.py --checkpoint ...` dùng để đánh giá. Bài báo cho biết quá trình train và thí nghiệm của tác giả sử dụng 8 GPU NVIDIA V100 32 GB; việc đánh giá checkpoint trên tài nguyên của nhóm cần được chạy thử, không thể bảo đảm chỉ dựa trên README.

## 9. Hạn chế và những việc cần làm rõ

1. **Giả định về điều luật:** tác giả dựa vào giả định các vụ án phạm cùng tội danh có điều luật áp dụng chung. Bài báo lưu ý giả định này không nhất thiết phù hợp với mọi hệ thống pháp luật; vì vậy cần thận trọng khi suy rộng sang dữ liệu hoặc hệ thống pháp luật khác.
2. **Quy tắc bắc cầu trong BCL:** trong một batch, tác giả xem các vụ án có trọng số liên quan vượt ngưỡng là cùng lớp và áp dụng quy tắc bắc cầu. Tuy nhiên, nếu A liên quan với B và B liên quan với C, A và C vẫn có thể không có điều luật chung. Tác giả cho rằng giảm batch size có thể làm giảm khả năng xảy ra trường hợp đó, nhưng không trình bày đây là cách giải quyết triệt để.
3. **Tái lập thực nghiệm:** cần xác định checkpoint và dữ liệu đánh giá có tải/chạy được không, định dạng đầu ra gồm những gì, phần cứng nhóm có đáp ứng không, và thiết lập nào được giảng viên chấp nhận khi so sánh với kết quả gốc.
