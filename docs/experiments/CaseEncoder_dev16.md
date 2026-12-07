# CaseEncoder: đánh giá dev và ghi chú

Ghi chú về lần chạy ngày 24/11/2026, lần chạy lại ngày 27/11/2026 và một số ví dụ phân tích lỗi. Các kết quả dưới đây đều trên tập dev của nhóm.

## Dữ liệu và cấu hình

- Dùng split [lecard_split_seed42.json](../../splits/lecard_split_seed42.json), gồm 64 train, 16 dev và 27 test. Lần này chỉ chạy 16 query dev.
- SHA-256 của JSON sau khi chuẩn hóa: `c09e8fdde525267713948eabecbe90e59e3e28f42448846856b6c354bee9d289`. Cách tính: `json.dumps(split, sort_keys=True, separators=(",", ":"))`, sau đó mã hóa UTF-8. Hash này không nhất thiết giống hash trực tiếp của file.
- Query dùng trường `q`, candidate dùng `ajjbqk`. Mỗi query được xếp hạng trên các candidate có trong `label_top30_dict.json`; notebook báo lỗi nếu candidate có nhãn nhưng thiếu file. Tổng cộng có 483 cặp: query `5187` có 33 candidate, 15 query còn lại có 30.
- Dùng checkpoint `2_5000.pkl`, không train thêm; `max_length=512`, `batch_size=2`, chạy trên Tesla T4. Khi nạp `strict=True`, notebook kiểm tra `position_ids` tương đương rồi bỏ riêng khóa này khỏi bản sao checkpoint trong bộ nhớ. Chưa ghi hash để so checkpoint với bản tham chiếu.
- Dùng vector `[CLS]` của hidden state cuối và tính điểm cosine. Nếu hai điểm bằng nhau, candidate có ID số nhỏ hơn đứng trước. NDCG dùng nhãn trực tiếp làm gain, chiết khấu `log2(rank + 1)` và tính IDCG trên cùng tập candidate. Nếu IDCG bằng 0 thì trả 0; nếu có ít hơn k candidate thì dùng tất cả candidate hiện có.
- Metadata của lần chạy ghi Python 3.13.16, PyTorch 2.14.1+cu130, Transformers 5.22.1 và NumPy 2.4.6.

## Kết quả dev16

| Độ đo | Trung bình trên 16 query |
|---|---:|
| NDCG@10 | 0,8913 |
| NDCG@20 | 0,9099 |
| NDCG@30 | 0,9492 |

Lần chạy ngày 24/11 xử lý 16 query trong khoảng 174,62 giây.
File của lần chạy 24/11: [ranking.csv](../../result/caseencoder/dev16/ranking.csv), [metrics.csv](../../result/caseencoder/dev16/metrics.csv), [metadata.json](../../result/caseencoder/dev16/metadata.json) và [notebook chính](../../notebooks/CaseEncoder/CaseEncoder_dev_full.ipynb).

## Chạy lại ngày 27/11/2026

- [Notebook chạy lại](../../notebooks/CaseEncoder/CaseEncoder_dev_full_rerun_2711.ipynb).
- Hai lần chạy có cùng 16 query và 483 cặp query–candidate. Thứ hạng, điểm và NDCG của từng query đều trùng nhau; thời gian chạy có khác.
- File kết quả: [ranking.csv](../../result/caseencoder/dev16/rerun_2711/ranking.csv), [metrics.csv](../../result/caseencoder/dev16/rerun_2711/metrics.csv), [metadata.json](../../result/caseencoder/dev16/rerun_2711/metadata.json).

## Độ dài và cắt văn bản

Theo [thống kê độ dài query dev16](../../result/caseencoder/dev16/dev16_query_lengths_20261124_112714_952979.csv), 2/16 query vượt 512 token: `4829` có 878 token và `3817` có 808 token. Số token bao gồm token đặc biệt. 

Ngày 05/12/2026, mình chạy [notebook thống kê độ dài dev16](../../notebooks/CaseEncoder/CaseEncoder_dev16_length_analysis.ipynb) với dữ liệu trên Drive và ranking đã lưu. Số token được đếm trước khi cắt, có tính cả token đặc biệt:

- **435/483 cặp query–candidate (90,06%)** có candidate dài hơn 512 token; 382/483 cặp dài hơn 1.024 token. Trong top 10 của 16 query, có 141/160 cặp vượt 512 token. Có 461 `candidate_id` khác nhau vì một candidate có thể xuất hiện ở nhiều query.
- Tính theo cặp, độ dài trung vị là **5.616 token**, phân vị 90 là **22.772 token** (nearest-rank), dài nhất là **86.859 token**. Số này chỉ tính trên các candidate có nhãn của dev16.
- File đầu ra: [độ dài candidate](../../result/caseencoder/dev16/lengths_20261205_164747_090551/candidate_lengths.csv) · [độ dài query](../../result/caseencoder/dev16/lengths_20261205_164747_090551/query_lengths.csv) · [tổng hợp theo query](../../result/caseencoder/dev16/lengths_20261205_164747_090551/per_query_summary.csv) · [metadata thống kê](../../result/caseencoder/dev16/lengths_20261205_164747_090551/summary.json).

Số token của 16 query và ba candidate `27917`, `21140`, `40542` ở query `4873` khớp với lần kiểm tra trước. Lần đo mới dùng `transformers` 5.24.0, còn metadata của lần rerun ghi 5.22.1; revision tokenizer lần đo mới không được lưu. Vì vậy, số liệu trên là của lần đo mới. Chưa thể chắc đầu vào và tokenizer của tất cả candidate đều giống hệt lần rerun.

## Ví dụ phân tích lỗi

### Query 4873

- NDCG@10 = 0,7566. Theo [ranking kèm nhãn](../../result/caseencoder/dev16/query_4873_20261124_100329_670605.csv), candidate `27917` nhãn 2 đứng hạng 1, `21140` nhãn 3 đứng hạng 2 và `40542` nhãn 0 đứng hạng 7. Nhãn 2 vẫn có mức liên quan cao hơn nhãn 0.
- Theo output, query dài 307 token; `27917`, `21140` và `40542` lần lượt dài 21.702, 7.709 và 13.489 token.
- Lần đo ngày 05/12 cho thấy cả 30 candidate đều dài hơn 512 token. Chỉ dựa vào độ dài thì chưa giải thích được vì sao thứ hạng khác nhau.
- Sau điểm cắt của `21140` có thêm tình tiết nhóm người phá xe và cửa nhà; phần đầu cũng đã nhắc đến việc phá cửa. Model không nhận được phần bổ sung này, nhưng chưa biết nó có ảnh hưởng đến thứ hạng hay không.

### Query 4829

- NDCG@10 = 0,7758. Theo output, `34163` nhãn 2 đứng hạng 1, `29327` nhãn 3 đứng hạng 4 và `21670` nhãn 3 đứng hạng 12. Thứ hạng và điểm có trong ranking; chưa lưu file ranking kèm nhãn riêng cho query này.
- Query dài 878 token. Phần sau điểm cắt kể thêm việc đòi nợ, truy đuổi và phá xe; phần đầu của `21670` cũng có tình tiết đòi nợ và truy đuổi xe. Model không thấy đầy đủ phần này của query, nhưng chưa biết đây có phải lý do candidate đứng hạng 12 hoặc được gán nhãn 3 không.
- Theo lần đo ngày 05/12, cả 30 candidate đều dài hơn 512 token; riêng `21670` dài 8.826 token. Chưa thể biết việc cắt có ảnh hưởng đến hạng 12 hay không.
- Một số `ajjbqk` đã xem còn có nội dung cáo buộc hoặc tội danh, không chỉ có tình tiết vụ án. Cần thống nhất và ghi rõ trường đầu vào; chỉ từ quan sát này chưa thể kết luận có rò rỉ nhãn.

### Query 5

- Từ ranking rerun và nhãn dev16, NDCG@10 là 0,7881. Query có 17 candidate nhãn 3, trong đó 5 candidate nằm ở top 10. Ví dụ, `41980` nhãn 1 ở hạng 3, còn `41181` nhãn 3 ở hạng 12.
- Lần đo ngày 05/12 cho thấy `41980` dài 14.620 token, `41181` dài 13.893 token; cả 30 candidate đều vượt 512 token.
- Query có 17 candidate nhãn 3 nên dù xếp hạng lý tưởng vẫn có ít nhất 7 candidate nhãn 3 ngoài top 10. Mình chọn hai candidate trên để đọc thêm, chưa thể giải thích ngay nguyên nhân thứ hạng.

**Đọc thêm hai candidate (06/12/2026):** Query kể về một vụ xung đột sau mâu thuẫn tại điểm chơi mạt chược. Có nhiều người tham gia, dùng hung khí và truy đuổi; nạn nhân được giám định thương tích nhẹ cấp 2. Bảng dưới đây tóm tắt phần đầu vào 512 token và 300 token ngay sau điểm cắt, lấy từ `query5_excerpts_20261206_094259_057224.zip`.

| Candidate | Phần đầu được trích | 300 token văn bản ngay sau điểm cắt |
|---|---|---|
| `41980`, nhãn 1, hạng 3 | Cáo buộc mô tả mâu thuẫn tại sòng bạc, các bên hẹn gặp, nhiều người mang hung khí và xảy ra xung đột; có tình tiết một bên dùng xe truy đuổi. Vụ này còn liên quan súng. | Tiếp tục kể diễn biến truy đuổi và việc những người liên quan tìm cách che giấu, bỏ trốn. |
| `41181`, nhãn 3, hạng 12 | Cáo buộc mô tả nhiều tình tiết, trong đó có xung đột theo nhóm, dùng hung khí và nạn nhân bị giám định thương tích nhẹ cấp 2. Phần đầu còn mô tả một sự việc khác có truy đuổi bằng xe. | Chủ yếu tiếp tục hậu quả của sự việc thứ hai, rồi chuyển sang nội dung về vũ khí và chứng cứ. |

Phần đầu của cả hai candidate đều có một số nét giống query như mâu thuẫn, nhiều người tham gia, hung khí và truy đuổi, dù bối cảnh cụ thể khác nhau. Với `41181`, thông tin thương tích nhẹ cấp 2 đã có **trước điểm cắt** trong lần trích này. Chưa thể nói chi tiết đó bị cắt nên model xếp candidate thấp. Đây chỉ là nhận xét khi đọc hai ví dụ, chưa biết model dựa vào đâu để chấm điểm hoặc vì sao chuyên gia gán nhãn như vậy.

Hash của query và hai candidate khớp lần thống kê ngày 05/12; nhãn, hạng và điểm cũng khớp ranking rerun. Hai đoạn trích nối tiếp nhau trong văn bản đầy đủ. Lần trích dùng `transformers` 5.24.0, còn rerun ghi 5.22.1; chưa xác nhận revision tokenizer nên chưa chắc đoạn trích khớp từng token với lần rerun. Phần sau 300 token tiếp theo vẫn còn dài và chưa được đọc hết.

### Query 3817

- Query dài 808 token, vượt giới hạn 512 token, nhưng NDCG@10 bằng 1,0000. Trong 30 candidate có 29 candidate nhãn 3; cả 10 candidate đầu đều nhãn 3, nên đạt thứ hạng lý tưởng theo độ đo này. Lần đo ngày 05/12 cho thấy cả 30 candidate đều vượt 512 token.
- Cần xem cả phân bố nhãn khi giải thích điểm. Điểm cao ở query này chưa chứng minh việc cắt văn bản không ảnh hưởng đến model.

### Query 2387

- Trong 30 candidate có 2 candidate nhãn 3 và 28 candidate nhãn 0. Ranking đặt `2135` nhãn 3 ở hạng 1, `38060` nhãn 0 ở hạng 2 và `3117` nhãn 3 ở hạng 7; NDCG@10 là 0,8175.
- Vì chỉ có hai candidate nhãn 3 nên top 10 lý tưởng vẫn có tám candidate nhãn 0. Điểm chưa đạt 1 vì candidate nhãn 3 thứ hai đứng hạng 7. Nếu thử đổi hạng 2 và 7 trong ranking đã lưu thì NDCG@10 sẽ là 1,0000; đây chỉ là tính thử, không phải lần chạy model mới.
- Trong lần đo ngày 05/12, `2135`, `38060` và `3117` lần lượt dài 6.738, 12.468 và 3.939 token, đều vượt 512 token. Chưa đọc nội dung các cặp này và chưa thể xác định nguyên nhân thứ hạng.

## Đối chiếu paper với notebook và mã tác giả

Phần này đối chiếu ngày 27/11/2026, dùng bản [arXiv 2305.05393v1](https://arxiv.org/abs/2305.05393v1).

| Nội dung | Paper tác giả | Lần chạy dev16 của nhóm | Kết luận |
|---|---|---|---|
| Phạm vi query | Mục 4.1 nói đánh giá zero-shot trên cả train và test của benchmark. | Dùng split riêng của nhóm, chỉ chạy 16 query dev. | Khác tập query nên không so sánh trực tiếp điểm trung bình. |
| Biểu diễn và điểm | Mục 3.2 mô tả `[CLS]` của hidden state cuối; mục 4.1 dùng cùng encoder và cosine. Code test cũng lấy hidden state cuối ở vị trí 0. | Lấy `hidden_states[-1][:, 0, :]` và xếp hạng theo cosine. | Cách lấy vector và tính điểm phù hợp với phần đã kiểm tra. |
| Tokenizer và độ dài | [Cấu hình](https://github.com/myx666/CaseEncoder/blob/master/config/Caseformer.config#L18) đặt `max_len=512`; [formatter](https://github.com/myx666/CaseEncoder/blob/master/formatter/CaseformerFormatter.py#L9-L15) dùng `hfl/chinese-roberta-wwm-ext`. Ở [chế độ test](https://github.com/myx666/CaseEncoder/blob/master/formatter/CaseformerFormatter.py#L90-L104), code padding đến max length và cắt văn bản. | Cùng tên tokenizer, padding và cắt ở `max_length=512`. | Các tham số đã kiểm tra khớp code công bố. |
| Trường văn bản | Mục 2 mô tả query thường gồm Facts, còn candidate có Facts, Holding, Decision; chưa nói rõ trường candidate được mã hóa. Formatter nhận `fact`. | Query dùng `q`, candidate dùng `ajjbqk`; một số `ajjbqk` đã xem có cả cáo buộc hoặc tội danh. | Chưa rõ dataset của tác giả tạo `fact` như thế nào. [Bản EMNLP 2023 mục 5.3](https://aclanthology.org/2023.emnlp-main.441.pdf) nói dùng query và Facts của candidate, nhưng chưa đủ để xác nhận mapping trong dữ liệu trên Drive. |
| Tập ứng viên | Paper nói xếp hạng trên một danh sách candidate nhưng chưa đủ chi tiết để xác nhận có giống tập nhóm dùng không. [CaseEncoder test_tool](https://github.com/myx666/CaseEncoder/blob/master/tools/test_tool.py#L16-L45) chấm trên các candidate được đưa vào kết quả. | Dùng candidate có nhãn và có file; query `5187` có 33. | Khác tập candidate có thể làm NDCG khác; chưa rõ tập của paper. |
| NDCG | Test tool của CaseEncoder dùng nhãn trực tiếp, chiết khấu log, tính IDCG từ cùng danh sách candidate và trả 0 khi IDCG bằng 0. | Dùng cùng công thức trên tập candidate được chọn. | Công thức khớp khi danh sách và thứ hạng giống nhau; chưa xác nhận toàn bộ giao thức. |
| Batch và phần cứng | [Cấu hình](https://github.com/myx666/CaseEncoder/blob/master/config/Caseformer.config#L32-L37) đặt batch test 32; paper ghi thí nghiệm và huấn luyện trên 8 V100 32 GB. | Batch 2, một T4 để suy luận; không train thêm. | Khác cấu hình và tài nguyên nên không so sánh trực tiếp thời gian. |

### Kiểm tra source và nhãn dev đã xuất từ Drive

- Source xuất từ Drive ghi Git HEAD `561de91857c36b41b63241bc131faf66d0d57bdf`. Khi so cấu trúc code với [commit công bố](https://github.com/myx666/CaseEncoder/tree/561de91857c36b41b63241bc131faf66d0d57bdf), `model/Caseformer.py` và `formatter/CaseformerFormatter.py` giống nhau nếu bỏ qua định dạng và comment; các giá trị trong `config/Caseformer.config` cũng giống nhau. Với `tools/test_tool.py`, bản trên Drive đã comment dòng `import imp`, phần code còn lại giống bản công bố.
- [Nhãn dev16](../../result/caseencoder/dev16/labels_dev16.json) được trích từ ZIP và giữ nguyên thứ tự key. File có 16 query, 483 cặp khớp ranking. Tính lại NDCG từ nhãn và ranking thì sai khác lớn nhất so với CSV khoảng `3,4e-16`.
- Mình chạy riêng hàm `eval_result` của `test_tool.py`, dùng adapter trả điểm cosine đã lưu thay vì tính lại từ embedding. Cả 48 giá trị NDCG theo query khớp CSV, sai khác tối đa khoảng `6,7e-16`. Đây chỉ là kiểm tra cách chấm trên ranking đã có, chưa chạy lại toàn bộ pipeline của tác giả. Test tool gốc không xử lý trường hợp ít hơn `k` candidate; 16 query này đều có ít nhất 30.
- Query `2387` có hai candidate đồng điểm `38355` và `38356` ở hạng 25–26; cả hai đều nhãn 0 nên đổi chỗ không làm đổi NDCG. Notebook ưu tiên ID tăng dần, còn test tool giữ thứ tự đầu vào khi hòa.

### Ảnh hưởng của cách chấm với query 5187

Trong file nhãn, `50001`, `50002`, `50003` nằm sau 30 key đầu và đều có nhãn 3. Trong ranking, chúng lần lượt đứng hạng 2, 6, 1. Lần chạy của mình dùng cả 33 candidate và tính IDCG trên cả 33.

[`metrics.py` độc lập của LeCaRD](https://github.com/myx666/LeCaRD/blob/main/metrics.py#L114-L130) xét 30 **key đầu trong dictionary nhãn**, không phải 30 hạng đầu. Các ID khác được tính gain 0 trong DCG, nhưng IDCG vẫn dùng tất cả nhãn. Mình thử áp dụng cách này lên ranking đã lưu:

| Độ đo của query 5187 | Giao thức nhóm: 33 candidate | Mô phỏng cách chấm LeCaRD trên cùng ranking |
|---|---:|---:|
| NDCG@10 | 0,9234 | 0,2464 |
| NDCG@20 | 0,9547 | 0,3510 |
| NDCG@30 | 0,9547 | 0,3510 |

Đây chỉ là thử cách chấm khác trên ranking cũ, chưa phải chạy lại model. Mình cũng chưa xác nhận paper CaseEncoder có dùng script LeCaRD này không. Khi tính thử trên cả 16 query, NDCG trung bình @10/20/30 lần lượt là 0,8490/0,8721/0,9115. Chỉ `5187` thay đổi vì 15 query còn lại có đúng 30 nhãn. Cần hỏi nhóm để chốt cách chấm và kiểm tra thêm nguồn gốc ba candidate cùng danh sách `combined_top100`.

**Chạy lại notebook:** trước đây notebook thiếu import `torch`, `AutoTokenizer` và khởi tạo `DEVICE` trước ô nạp model. Mình đã bổ sung rồi chạy lại với checkpoint và dữ liệu thật trên Colab; kết quả ở mục chạy lại phía trên.

## Đối chiếu và việc còn mở

[Paper](https://aclanthology.org/2023.emnlp-main.441/) báo cáo NDCG@10/20/30 trên LeCaRD là 0,785/0,803/0,839. Paper mô tả đánh giá zero-shot trên cả train và test của benchmark; lần chạy này chỉ dùng 16 query dev và tập candidate có nhãn. Chưa thể so trực tiếp hai kết quả vì chưa xác nhận cùng query, candidate, tiền xử lý và cách chấm.

- Đối chiếu `ranking.csv` và NDCG theo từng query với chương trình đánh giá chung của Kiên.
- Dùng nhãn và ranking dev16 để so với chương trình chung của Kiên. Hỏi nhóm cách xử lý 33 candidate của `5187` và kiểm tra nguồn gốc ba candidate sau 30 key đầu.
- Khi có CSV mẫu của LEAD, dùng [script kiểm tra candidate dev](../../scripts/check_dev_candidate_pool.py) để so ID của 5 query. Script không tính NDCG; thứ hạng của LEAD cũng không cần giống CaseEncoder.
- Ghi revision tokenizer và hash checkpoint nếu có thể. Cần thêm hash tham chiếu đáng tin cậy để kiểm tra checkpoint có giống bản tác giả dùng không.
- Tìm code chuẩn bị dữ liệu hoặc mẫu đã xử lý của tác giả để kiểm tra `fact` có giống `q`/`ajjbqk` không. Paper và formatter chưa đủ để xác nhận mapping hay tập candidate dùng cho điểm trong paper.
- Nếu còn thời gian, đọc phần bị cắt của một số cặp dev và thử cách xử lý văn bản dài. Giữ kết quả gốc để so sánh. Chỉ chạy test sau khi nhóm chốt giao thức và cấu hình.
