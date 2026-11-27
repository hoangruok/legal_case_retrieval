# CaseEncoder: đánh giá dev và ghi chú

Ghi chú tổng hợp lần chạy ngày 24/11/2026, lần chạy lại ngày 27/11/2026 và các ví dụ đã phân tích. Đây là kết quả trên dev, phục vụ so sánh theo giao thức của nhóm.

## Dữ liệu và cấu hình

- Split: [lecard_split_seed42.json](../../splits/lecard_split_seed42.json), gồm 64 train, 16 dev, 27 test. Trong lần chạy này chỉ đánh giá 16 query dev.
- SHA-256 của JSON đã chuẩn hóa: `c09e8fdde525267713948eabecbe90e59e3e28f42448846856b6c354bee9d289`. Chuẩn hóa bằng `json.dumps(split, sort_keys=True, separators=(",", ":"))` rồi mã hóa UTF-8; đây không nhất thiết là hash byte của file.
- Query dùng trường `q`; ứng viên dùng `ajjbqk`. Với mỗi query, xếp hạng tất cả ứng viên có mục trong `label_top30_dict.json`; notebook yêu cầu mỗi ứng viên có nhãn phải có file dữ liệu. Tổng cộng có 483 cặp; riêng query `5187` có 33 ứng viên, 15 query còn lại có 30.
- Sử dụng checkpoint `2_5000.pkl`, không huấn luyện thêm trong lần chạy; `max_length=512`, `batch_size=2`, thiết bị Tesla T4. Checkpoint được nạp `strict=True` sau khi đối chiếu buffer `position_ids` tương đương và bỏ riêng khóa đó khỏi bản sao trong bộ nhớ. Chưa ghi hash để đối chiếu checkpoint với một bản tham chiếu.
- Vector là `[CLS]` của hidden state cuối; điểm là cosine. Khi điểm bằng nhau, candidate ID số nhỏ hơn đứng trước. NDCG dùng nhãn trực tiếp làm gain, chiết khấu `log2(rank + 1)`, IDCG trên cùng tập ứng viên; IDCG bằng 0 thì trả 0. Nếu ít hơn k ứng viên, dùng toàn bộ ứng viên hiện có.
- Metadata của lần chạy ghi Python 3.13.16, PyTorch 2.14.1+cu130, Transformers 5.22.1 và NumPy 2.4.6.

## Kết quả dev16

| Độ đo | Trung bình trên 16 query |
|---|---:|
| NDCG@10 | 0,8913 |
| NDCG@20 | 0,9099 |
| NDCG@30 | 0,9492 |

Lần chạy ngày 24/11 xử lý 16 query trong khoảng 174,62 giây, bao gồm đọc ZIP và các bước xử lý trong vòng lặp nhưng không gồm khởi tạo model. Tổng `encoding_seconds` là khoảng 28,68 giây, gồm token hóa và mã hóa; không gồm đọc ZIP hoặc khởi tạo model. Đây là số đo của một lần chạy, không phải thời gian huấn luyện.

Artifacts lần chạy 24/11: [ranking.csv](../../result/caseencoder/dev16/ranking.csv) · [metrics.csv](../../result/caseencoder/dev16/metrics.csv) · [metadata.json](../../result/caseencoder/dev16/metadata.json). [Notebook chính](../../notebooks/CaseEncoder/CaseEncoder_dev_full.ipynb) đã được bổ sung các dòng khởi tạo trước lần chạy lại.

Đã kiểm tra hash split, 16 ID query, số cặp và thứ hạng, điểm hữu hạn, quy tắc xếp hạng và giá trị trung bình. Năm query đầu có cùng thứ hạng và điểm với kết quả dev5 đã lưu. 

## Chạy lại ngày 27/11/2026

- [Notebook chạy lại](../../notebooks/CaseEncoder/CaseEncoder_dev_full_rerun_2711.ipynb) chạy đủ 8 ô code từ đầu, không có output lỗi; output ghi Tesla T4, nạp checkpoint thành công với `strict=True` và kết thúc phần kiểm tra. Nội dung các ô giống notebook chính hiện tại.
- Đối chiếu trực tiếp hai bộ CSV: cùng 16 query và 483 cặp query–candidate; cả 483 thứ hạng và điểm cosine lưu trong file đều trùng nhau. Số lượng candidate và NDCG@10/20/30 của từng query cũng trùng nhau ở toàn bộ 16 query. Thời gian xử lý khác nhau; lần chạy lại ghi khoảng 190,81 giây cho toàn bộ vòng lặp và tổng `encoding_seconds` khoảng 28,93 giây.
- Output notebook cho biết đã tính lại các NDCG từ file nhãn trên Drive và kiểm tra thành công. Hai bộ kết quả trùng nhau là bằng chứng cho tính lặp lại của hai lần chạy này, nhưng không tự chứng minh checkpoint hoặc toàn bộ pipeline trùng thiết lập paper.
- Artifacts chạy lại: [ranking.csv](../../result/caseencoder/dev16/rerun_2711/ranking.csv) · [metrics.csv](../../result/caseencoder/dev16/rerun_2711/metrics.csv) · [metadata.json](../../result/caseencoder/dev16/rerun_2711/metadata.json).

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

## Đối chiếu bản paper với notebook và mã tác giả

Đối chiếu ngày 27/11/2026 dùng bản PDF: [arXiv 2305.05393v1](https://arxiv.org/abs/2305.05393v1).

| Nội dung | Paper tác giả | Lần chạy dev16 của nhóm | Kết luận |
|---|---|---|---|
| Phạm vi query | Mục 4.1 nói đánh giá zero-shot trên cả tập train và test của benchmark. | Split riêng của nhóm; chỉ chạy 16 query dev. | Khác tập query, không so sánh trực tiếp điểm trung bình. |
| Biểu diễn và điểm | Mục 3.2 mô tả `[CLS]` của hidden state cuối; mục 4.1 dùng cùng encoder và cosine. Code test cũng lấy hidden state cuối tại vị trí 0. | Lấy `hidden_states[-1][:, 0, :]` và xếp hạng theo cosine. | Phù hợp về cách lấy vector và tính điểm theo code đã đọc; chưa chứng minh toàn bộ pipeline tương đương. |
| Tokenizer và độ dài | Paper không nêu rõ giới hạn 512 token. [Cấu hình](https://github.com/myx666/CaseEncoder/blob/master/config/Caseformer.config#L18) đặt `max_len=512`; [formatter](https://github.com/myx666/CaseEncoder/blob/master/formatter/CaseformerFormatter.py#L9-L15) dùng `hfl/chinese-roberta-wwm-ext`, [chế độ test](https://github.com/myx666/CaseEncoder/blob/master/formatter/CaseformerFormatter.py#L90-L104) padding đến max length và truncation. | Cùng tên tokenizer, padding đến `max_length=512` và truncation. | Cấu hình và formatter được xuất từ Drive khớp mã công bố về nội dung đã kiểm tra; chưa biết revision tokenizer tại lần chạy hoặc xác nhận chuỗi đầu vào giống nhau. |
| Trường văn bản | Mục 2 mô tả query thường gồm Facts và candidate có Facts, Holding, Decision; mục 4.1 không chỉ rõ trường dữ liệu candidate được mã hóa. Formatter nhận trường `fact`. | Query dùng `q`, candidate dùng `ajjbqk`; một số `ajjbqk` đã xem có cả cáo buộc/tội danh. | Chưa kiểm chứng cách dataset gốc tạo trường `fact`. [Bản EMNLP 2023 mục 5.3](https://aclanthology.org/2023.emnlp-main.441.pdf) nêu rõ query và Facts của candidate, nhưng điều đó không xác minh trực tiếp mapping của source/dữ liệu trên Drive. |
| Tập ứng viên | Paper nói xếp hạng trên một danh sách candidate, chưa đủ chi tiết để xác nhận pool LeCaRD giống nhóm. [CaseEncoder test_tool](https://github.com/myx666/CaseEncoder/blob/master/tools/test_tool.py#L16-L45) chấm trên các ứng viên được đưa vào kết quả. | Tất cả candidate có nhãn và có file; query `5187` có 33. | Khác pool có thể làm NDCG khác; chưa kết luận pool của paper. |
| NDCG | Test tool của CaseEncoder dùng nhãn trực tiếp, chiết khấu logarit, IDCG từ cùng danh sách candidate và trả 0 khi IDCG bằng 0. | Cùng công thức trên candidate được chọn. | Khớp công thức trong điều kiện cùng danh sách và thứ hạng; chưa xác nhận toàn bộ giao thức đánh giá. |
| Batch và phần cứng | [Cấu hình](https://github.com/myx666/CaseEncoder/blob/master/config/Caseformer.config#L32-L37) đặt batch test 32; paper ghi thí nghiệm và huấn luyện trên 8 V100 32 GB. | Batch 2, một T4 cho suy luận; không train trong lần chạy. | Khác cấu hình và tài nguyên; không so sánh trực tiếp thời gian. |

### Kiểm tra source và nhãn dev đã xuất từ Drive

- Bản source được xuất ghi Git HEAD `561de91857c36b41b63241bc131faf66d0d57bdf`. So sánh cấu trúc cú pháp Python với [commit công bố](https://github.com/myx666/CaseEncoder/tree/561de91857c36b41b63241bc131faf66d0d57bdf): `model/Caseformer.py` và `formatter/CaseformerFormatter.py` giống nhau sau khi bỏ qua định dạng và comment; các giá trị trong `config/Caseformer.config` cũng giống nhau. Với `tools/test_tool.py`, bản xuất comment dòng `import imp` ở đầu file; phần cú pháp còn lại giống bản công bố. Chỉ bốn file này được đối chiếu, không kết luận toàn bộ source giống nhau theo từng byte.
- Manifest ghi trạng thái Git và revision tokenizer là `null`: không thể kết luận thư mục source sạch hoặc xác định revision tokenizer khi chạy. Bản source được chụp tại lúc xuất; không có bằng chứng riêng để xác nhận nó không đổi từ lúc rerun. Checkpoint cũng chưa có hash tham chiếu.
- [Nhãn dev16](../../result/caseencoder/dev16/labels_dev16.json) được trích từ ZIP, giữ thứ tự key; gồm đúng 16 query và 483 cặp khớp ranking. Tính lại NDCG cho cả 16 query từ nhãn và ranking cho sai khác lớn nhất so với CSV khoảng `3,4e-16`.
- Chạy riêng hàm `eval_result` trong `test_tool.py` đã xuất, với adapter trả điểm cosine đã lưu thay cho việc tính lại từ embedding: cả 48 giá trị NDCG theo query khớp CSV ở sai khác tối đa khoảng `6,7e-16`. Đây là kiểm tra cách chấm trên ranking có sẵn, không phải chạy lại toàn bộ pipeline tác giả. Test tool gốc không xử lý trường hợp ít hơn `k` ứng viên; cả 16 query này đều có ít nhất 30.
- Query `2387` có hai candidate đồng điểm `38355` và `38356` tại rank 25–26; cả hai đều nhãn 0. Vì gain bằng nhau, đảo riêng hai candidate này không làm thay đổi NDCG. Notebook ưu tiên ID tăng dần; test tool giữ thứ tự đầu vào khi hòa.

### Ảnh hưởng của cách chấm với query 5187

Trong file nhãn, `50001`, `50002`, `50003` là ba key sau 30 key đầu và đều có nhãn 3. Trong ranking, chúng lần lượt ở hạng 2, 6, 1. Giao thức nhóm dùng cả 33 candidate và tính IDCG trên cả 33.

[`metrics.py` độc lập của LeCaRD](https://github.com/myx666/LeCaRD/blob/main/metrics.py#L114-L130) xét 30 **key đầu trong dictionary nhãn**, không phải 30 hạng đầu: ID khác được tính gain 0 trong DCG, nhưng IDCG vẫn dùng tất cả giá trị nhãn. Để kiểm tra độ nhạy, dùng hàm `ndcg` của script này và mô phỏng điều kiện 30 key trên cùng ranking đã lưu:

| Độ đo của query 5187 | Giao thức nhóm: 33 candidate | Mô phỏng cách chấm LeCaRD trên cùng ranking |
|---|---:|---:|
| NDCG@10 | 0,9234 | 0,2464 |
| NDCG@20 | 0,9547 | 0,3510 |
| NDCG@30 | 0,9547 | 0,3510 |

Đây là so sánh cách chấm, không phải chạy lại model, và chưa chứng minh paper CaseEncoder dùng script LeCaRD độc lập. Khi giả lập điều kiện này trên cả 16 query, NDCG trung bình @10/20/30 lần lượt là 0,8490/0,8721/0,9115; chỉ query `5187` thay đổi vì 15 query còn lại có đúng 30 nhãn. Không thay các số này vào kết quả chính trước khi nhóm thống nhất giao thức. Cần xác minh thêm nguồn gốc của ba candidate và danh sách `combined_top100` tương ứng.

**Khả năng chạy lại:** notebook từng thiếu import `torch`, `AutoTokenizer` và khởi tạo `DEVICE` trước ô nạp model. Các dòng này đã được bổ sung trước lần chạy lại với checkpoint và dữ liệu thật trên Colab; kết quả đối chiếu được ghi ở mục chạy lại phía trên.

## Đối chiếu và việc còn mở

[Paper](https://aclanthology.org/2023.emnlp-main.441/) báo cáo trên LeCaRD NDCG@10/20/30 là 0,785/0,803/0,839 theo thiết lập của tác giả. Paper mô tả đánh giá zero-shot trên cả train và test của các benchmark; lần chạy trên dùng 16 query dev và tập ứng viên có nhãn theo giao thức nhóm. Không so sánh trực tiếp hai dòng số khi chưa xác nhận cùng tập query, ứng viên, tiền xử lý và cách đánh giá.

- Đối chiếu `ranking.csv` và NDCG theo từng query với chương trình đánh giá chung của Kiên.
- Dùng nhãn dev16 và ranking đã lưu để đối chiếu thêm với chương trình chung của Kiên; thống nhất cách xử lý 33 candidate của `5187` và xác minh nguồn gốc ba candidate sau 30 key đầu.
- Ghi revision tokenizer và hash checkpoint nếu có thể. Hash giúp nhận diện file checkpoint, nhưng cần hash tham chiếu đáng tin cậy mới kiểm chứng được đó là cùng file tác giả dùng.
- Muốn kiểm tra trường `fact` có giống `q`/`ajjbqk` hay không cần source chuẩn bị dữ liệu và/hoặc mẫu văn bản đã xử lý tương ứng của tác giả; paper và formatter đơn lẻ chưa đủ xác nhận mapping hoặc pool đã dùng cho điểm trong paper.
- Nếu đủ thời gian, thống kê độ dài các ứng viên và thử cách xử lý văn bản dài trên dev như một thí nghiệm bổ sung; giữ nguyên kết quả gốc để đối chiếu. Chỉ đánh giá test theo kế hoạch sau khi nhóm chốt giao thức và cấu hình.
