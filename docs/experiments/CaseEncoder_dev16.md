# CaseEncoder: đánh giá dev và ghi chú

Ghi chú tổng hợp lần chạy ngày 24/11/2026 và các ví dụ đã phân tích. Đây là kết quả trên dev, phục vụ so sánh theo giao thức của nhóm.

## Dữ liệu và cấu hình

- Split: [lecard_split_seed42.json](../../splits/lecard_split_seed42.json), gồm 64 train, 16 dev, 27 test. Trong lần chạy này chỉ đánh giá 16 query dev.
- SHA-256 của JSON đã chuẩn hóa: `c09e8fdde525267713948eabecbe90e59e3e28f42448846856b6c354bee9d289`. Chuẩn hóa bằng `json.dumps(split, sort_keys=True, separators=(",", ":"))` rồi mã hóa UTF-8; đây không nhất thiết là hash byte của file.
- Query dùng trường `q`; ứng viên dùng `ajjbqk`. Với mỗi query, xếp hạng tất cả ứng viên có mục trong `label_top30_dict.json` và có file dữ liệu. Tổng cộng có 483 cặp; riêng query `5187` có 33 ứng viên, 15 query còn lại có 30.
- Sử dụng checkpoint `2_5000.pkl`, không huấn luyện thêm trong lần chạy; `max_length=512`, `batch_size=2`, thiết bị Tesla T4. Checkpoint được nạp `strict=True` sau khi đối chiếu buffer `position_ids` tương đương và bỏ riêng khóa đó khỏi bản sao trong bộ nhớ. Tên checkpoint chưa xác nhận được hash hay phiên bản source gốc.
- Vector là `[CLS]` của hidden state cuối; điểm là cosine. Khi điểm bằng nhau, candidate ID số nhỏ hơn đứng trước. NDCG dùng nhãn trực tiếp làm gain, chiết khấu `log2(rank + 1)`, IDCG trên cùng tập ứng viên; IDCG bằng 0 thì trả 0. Nếu ít hơn k ứng viên, dùng toàn bộ ứng viên hiện có.
- Metadata của lần chạy ghi Python 3.13.16, PyTorch 2.14.1+cu130, Transformers 5.22.1 và NumPy 2.4.6.

## Kết quả dev16

| Độ đo | Trung bình trên 16 query |
|---|---:|
| NDCG@10 | 0,8913 |
| NDCG@20 | 0,9099 |
| NDCG@30 | 0,9492 |

Tổng thời gian xử lý 16 query là khoảng 174,62 giây, bao gồm đọc ZIP và các bước xử lý trong vòng lặp nhưng không gồm khởi tạo model. Tổng `encoding_seconds` là khoảng 28,68 giây, gồm token hóa và mã hóa; không gồm đọc ZIP hoặc khởi tạo model. Đây là số đo của một lần chạy, không phải thời gian huấn luyện.

Artifacts: [notebook](../../notebooks/CaseEncoder_dev_full.ipynb) · [ranking.csv](../../result/caseencoder/dev16/ranking.csv) · [metrics.csv](../../result/caseencoder/dev16/metrics.csv) · [metadata.json](../../result/caseencoder/dev16/metadata.json).

Đã kiểm tra hash split, 16 ID query, số cặp và thứ hạng, điểm hữu hạn, quy tắc xếp hạng và giá trị trung bình. Năm query đầu có cùng thứ hạng và điểm với kết quả dev5 đã lưu. 

## Độ dài và cắt văn bản

Theo [thống kê độ dài query dev16](../../result/caseencoder/dev16/dev16_query_lengths_20261124_112714_952979.csv), 2/16 query vượt 512 token: `4829` có 878 token và `3817` có 808 token. Số token bao gồm token đặc biệt. 

Query `4829` đạt NDCG@10 = 0,7758; query `3817` đạt NDCG@10 = 1,0000. Hai quan sát này không đủ để xác định việc cắt ảnh hưởng thế nào đến chất lượng. Thống kê trên chỉ bao gồm query; chưa thống kê độ dài toàn bộ 483 ứng viên.

## Ví dụ phân tích lỗi

### Query 4873

- NDCG@10 = 0,7566. Theo [file ranking kèm nhãn](../../result/caseencoder/dev16/query_4873_20261124_100329_670605.csv), ứng viên `27917` nhãn 2 đứng hạng 1; `21140` nhãn 3 đứng hạng 2; `40542` nhãn 0 đứng hạng 7. Nhãn 2 vẫn biểu thị mức liên quan cao hơn nhãn 0, không nên coi là hoàn toàn không liên quan.
- Theo output, query dài 307 token; `27917`, `21140` và `40542` lần lượt dài 21.702, 7.709 và 13.489 token. 
- Phần sau điểm cắt của `21140` có thêm tình tiết nhóm người phá xe và cửa nhà; phần 512 token đầu cũng đã có tình tiết phá cửa. Việc model không thấy các chi tiết bổ sung là quan sát được, còn ảnh hưởng đến thứ hạng là giả thuyết chưa kiểm chứng.

### Query 4829

- NDCG@10 = 0,7758. Theo output, `34163` nhãn 2 đứng hạng 1, `29327` nhãn 3 đứng hạng 4 và `21670` nhãn 3 đứng hạng 12. Thứ hạng và điểm có trong ranking; file ranking kèm nhãn riêng cho query này chưa được lưu trong repo.
- Query dài 878 token. Phần sau điểm cắt có sự việc về đòi nợ, truy đuổi và phá xe; phần đầu ứng viên `21670` cũng có tình tiết đòi nợ và truy đuổi xe. Đây là một điểm tương đồng không được đưa đầy đủ vào phép so sánh, nhưng chưa xác định đó là nguyên nhân của thứ hạng hoặc lý do gán nhãn.
- Theo các đoạn văn đã quan sát, `ajjbqk` không phải lúc nào chỉ chứa tình tiết: một số ứng viên còn có nội dung cáo buộc hoặc tội danh. Cần mô tả rõ trường đầu vào và thống nhất; quan sát này không tự chứng minh có rò rỉ nhãn.

## Đối chiếu và việc còn mở

[Paper](https://aclanthology.org/2023.emnlp-main.441/) báo cáo trên LeCaRD NDCG@10/20/30 là 0,785/0,803/0,839 theo thiết lập của tác giả. Paper mô tả đánh giá zero-shot trên cả train và test của các benchmark; lần chạy trên dùng 16 query dev và tập ứng viên có nhãn theo giao thức nhóm. Không so sánh trực tiếp hai dòng số khi chưa xác nhận cùng tập query, ứng viên, tiền xử lý và cách đánh giá.

- Đối chiếu `ranking.csv` và NDCG theo từng query với chương trình đánh giá chung của Kiên.
- Đối chiếu cách chuẩn bị dữ liệu, cắt văn bản và đánh giá với source tác giả; ghi lại revision source và hash checkpoint nếu có thể.
- Nếu đủ thời gian, thống kê độ dài các ứng viên và thử cách xử lý văn bản dài trên dev như một thí nghiệm bổ sung; giữ nguyên kết quả gốc để đối chiếu. Chỉ đánh giá test theo kế hoạch sau khi nhóm chốt giao thức và cấu hình.
