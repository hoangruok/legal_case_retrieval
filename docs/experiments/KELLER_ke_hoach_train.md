# Ghi chú KELLER

- [Paper KELLER](https://aclanthology.org/2024.emnlp-main.73.pdf) | [Repo tác giả](https://github.com/ChenlongDeng/KELLER)
- Commit source: `a7cc63c022ba322ef113014e9d54f6f0c60d7654`
- Đã train 10 epoch, chọn checkpoint bước 80 theo MAP validation LeCaRDv2. Kiên đã đối chiếu và chấm Dev16 easy.

## Dữ liệu

- Train KELLER trên LeCaRDv2, dùng sub-fact có sẵn của tác giả. Encoder ban đầu là SAILER đã tiền huấn luyện; nhóm không tự chạy Qwen để tạo sub-fact.
- Split LeCaRD của nhóm gồm 64 train, 16 dev và 27 test. Lượt KELLER này không train trên 64 query LeCaRD; dev16 dùng kiểm tra, test27 để đánh giá cuối sau khi nhóm khóa cấu hình.
- LEAD đã train trên `xs_100060_30` theo thông tin Huy gửi. KELLER và LEAD chưa dùng Train64 LeCaRD để train; BM25 dùng văn bản ứng viên Train64 để tính thống kê.
- BM25 không train có giám sát. Kiên tính thống kê trên kho ứng viên Train64, chọn tham số trên Dev16 và giữ nguyên cho Test27. Lượt trước dùng kho cả 107 query; bảng nhóm dùng lượt Train64.
- Hai model học từ dữ liệu khác nhau; bảng chung dùng cùng query, candidate, nhãn và cách chấm, không phải cùng dữ liệu train. Paper [KELLER](https://aclanthology.org/2024.emnlp-main.73.pdf) mục 4.1 cũng train trên LeCaRDv2 và đánh giá trên LeCaRD; paper [LEAD](https://aclanthology.org/2024.emnlp-main.402.pdf) mục 4.1 train trên LEAD và đánh giá trên LeCaRD.
- File đề xuất và phân công nhóm nêu so sánh chung trên LeCaRD. Đề môn học còn ghi cùng split train/dev/test; cách hiện tại không dùng chung Train64, cần trình bày rõ điểm này khi tổng hợp báo cáo.
- Trong 640 query train LeCaRDv2, có 638 query dùng được và 8.552 cặp positive sau lọc. Một query thiếu sub-fact, một query không có positive được chọn.
- Chia LeCaRDv2 theo query, seed 42: 574 query train với 7.682 cặp; giữ 64 query làm validation. Đây là 64 query LeCaRDv2, khác Train64 LeCaRD của nhóm. Hai tập query không trùng. Có 60 document ID positive chung giữa hai tập, chưa thể xem đó là rò rỉ chỉ dựa vào ID.
- Dev LeCaRD của nhóm có 16 query và 483 cặp có nhãn; đã kiểm tra đủ sub-fact hợp lệ. Query 5187 có 33 candidate có nhãn, các query còn lại có 30.
- Query test `2403` có sub-fact và đủ 30 file candidate có nhãn. Loader gốc loại query này, chưa tìm được lý do; lượt Test27 và lượt 107 query của nhóm đều giữ lại.
- Đã đối chiếu ID với dữ liệu LeCaRD: đủ file gốc cho 483 cặp dev và 812 cặp test có nhãn; cache test27 có sub-fact hợp lệ. Kiên đã đối chiếu score Test27 với pool chung và chấm bằng evaluator chung.
- Loader khi chưa dùng decomposition đọc query từ `q`, candidate từ `ajjbqk`. Khi bật decomposition, code đọc cache sub-fact có sẵn; chưa tìm thấy code công bố trường đã đưa vào LLM khi tạo cache.
- Đối chiếu dev: candidate `29664` của query `-3859` có sub-fact ghi mức án 5 năm. Cụm này có trong `pjjg` và `qw`, không có trong `ajjbqk` của file gốc. Kiểm tra bằng tokenizer SAILER revision `7b6bd0c`: sub-fact có 477 token và cụm mức án còn đủ sau cắt 512 token. Chưa xác định được nguồn tạo cache hay ảnh hưởng của cụm này đến score. Sub-fact còn ghi phạt 50.000 tệ, trong khi `pjjg` ghi 30.000 tệ.
- Paper mục 3.2 và phụ lục B mô tả LLM trích tội danh, điều luật từ cáo buộc hoặc bản án rồi tóm tắt tình tiết, nhưng không chỉ rõ tên trường JSON dùng tạo cache LeCaRD. Cần ghi riêng giới hạn này khi so sánh với BM25/LEAD dùng văn bản gốc.

Kiểm tra trùng nguyên văn sau NFKC và bỏ khoảng trắng: 640 query train LeCaRDv2 không trùng 16 query dev, 27 query test, 1.603 cặp candidate dev và 2.702 cặp candidate test LeCaRD. Đã so thêm `fact` của đủ 7.383 candidate positive dùng train KELLER với cùng tập LeCaRD; không có văn bản trùng nguyên văn. [Kết quả kiểm tra](../../results/KELLER/overlap_v2_raw_exact.json); manifest và split khớp metadata bước 80 sau chuẩn hóa xuống dòng. Không đọc nhãn LeCaRD khi kiểm tra. Chưa so văn bản gần trùng, nhãn cặp hay dữ liệu pretrain SAILER; các trường văn bản cũng có thể được tách khác nhau.

Đã so thêm cache: 7.383 document positive LeCaRDv2 dùng trong train với candidate có nhãn của dev16 và test27. Sau NFKC và bỏ khoảng trắng, không có sub-fact hợp lệ dài từ 60 ký tự trùng nguyên văn; số cặp trùng ở dev/test đều là 0. Đây là so sub-fact, không thay cho so văn bản gốc hay tìm gần trùng.

## Cấu hình train

- [Notebook train 10 epoch](../../notebooks/KELLER/KELLER_trainer_10epoch_2gpu.ipynb): Kaggle T4×2, FP16, batch 48/GPU, batch tổng 96, tối đa 512 token, tối đa 4 tội danh/vụ án.
- AdamW, learning rate `1e-5`, scheduler tuyến tính, weight decay `0`, seed 42; lưu checkpoint mỗi 80 bước.
- Dùng Hugging Face Trainer và adapter của nhóm để gom negative giữa hai GPU. Bật gradient checkpointing với `use_reentrant=False`, không dùng DeepSpeed.
- Khởi tạo từ `CSHaitao/SAILER_zh`, revision `7b6bd0c2f3eca94c7bf89c79469ec523080dc040`; không dùng checkpoint KELLER đã train sẵn.
- Chọn positive theo code tác giả: nếu query có nhãn 3 thì chọn nhãn 3, nếu không thì chọn nhãn 2 và 3. Không dùng hard negative BM25.

Khác với tác giả:

- Paper ghi batch 128 trên 4 GPU A100 40 GB. Đã thử 64/GPU trên hai T4 nhưng hết bộ nhớ; 48/GPU chạy được 40 bước, dùng gần hết VRAM. Batch khác thì số negative trong mỗi bước cũng khác.
- Paper ghi loss `L_R + 0.9 * L_S`; code công khai cộng hai loss với hệ số 1. Lần train này theo code công khai.
- Paper mục 4.1 quy định nhãn từ 2 trở lên là positive khi đánh giá LeCaRDv2. Code công khai lọc positive khi train như trên; chưa xác nhận được paper có dùng cùng quy tắc lọc train hay không.
- Nhóm tách riêng validation từ train LeCaRDv2, dùng seed 42 và thay nhánh negative chéo GPU bằng adapter của nhóm. Batch cuối không đủ số cặp được bỏ qua. Repo tác giả có dùng LeCaRDv2 test để đánh giá trong lúc train và cấu hình seed 0.
- Repo yêu cầu file `bm25_top1k.json` dù `hard_negative_num=0`; lần này không dùng loader đó. Chưa tái hiện bước bổ sung candidate BM25 theo paper.

## Kiểm tra trước train

- So loss một GPU và hai GPU: batch 4 cặp, FP32, tắt dropout. Loss đều là `0,59748137`; 197 tensor gradient đạt ngưỡng so sánh, sai lệch lớn nhất `5,25e-6`. Mới kiểm tra một batch, chưa chứng minh hai cách train giống hệt nhau.
- Thử resume: lưu bước 8, chạy tiếp đến bước 16. Optimizer và scheduler tăng từ 3 lên 11 lần cập nhật; 197 tensor thay đổi. Đã nạp checkpoint để chấm thử một query validation. Chưa kiểm tra resume qua Kaggle Dataset hoặc so với chạy liên tục.
- Batch 32/GPU chạy được 40 bước, peak 9.701,7 MiB/GPU. Batch 64/GPU hết bộ nhớ. Batch 48/GPU chạy được 40 bước, peak 13.750,5 MiB/GPU; sau đó đã dùng cấu hình này cho lượt train 10 epoch.

## Kết quả 10 epoch

Run Kaggle: `20261210_033855_776062`.

- Hoàn thành 800 bước, 10 epoch; thời gian train khoảng 2 giờ 30 phút, peak 13.750,5 MiB/GPU.
- Log tiến trình hiển thị bước 80 tại khoảng 14 phút 58 giây; đây là thời gian đến mốc train, chưa tách riêng thời gian ghi checkpoint hay validation. Tổng `train_runtime` của rank 0 là 8.999,6415 giây.
- Lần chạy một GPU cùng model/revision ghi 102.267.648 tham số, toàn bộ `requires_grad=True`; wrapper hai GPU không thêm tham số. Log train hai GPU chưa ghi riêng số tham số, CPU hoặc RAM của phiên.
- Optimizer bỏ qua 4 bước `1, 2, 3, 9` khi FP16 hạ loss scale. Từ bước 10 đến 800 không có bước bị bỏ qua theo log.
- Đã kiểm tra lại manifest và log bước 800: 10 epoch, 800 bước, batch 48/GPU trên 2 T4, 7.682 cặp train và 4 bước bỏ qua.
- Log liệt kê đủ checkpoint từ bước 80 đến 800, cách nhau 80 bước.
- [Validation 10 checkpoint](../../results/KELLER/validation_lecardv2_10epoch.csv): chấm 64 query LeCaRDv2, MAP coi nhãn >= 2 là liên quan; NDCG@10 dùng nhãn gốc.
- Chọn theo MAP: bước 80 đạt **MAP 0,94848**, NDCG@10 **0,90523**. Model SHA-256: `66a4864cc29e66cd98d02299d3d41488faf80b8bf32ccbf040f300c087e3de94`.
- Bước 800 đạt MAP 0,93944; NDCG@10 cao nhất ở bước 560. Chưa có điểm trước train nên chưa kết luận nguyên nhân chênh lệch.

Các điểm trên là validation LeCaRDv2, không phải điểm dev16 hay test27 LeCaRD của nhóm.

## Dev16 checkpoint bước 80

- [Score](../../results/KELLER/dev16_scores_step80.csv) và [metadata](../../results/KELLER/metadata_step80.json): Kiên xác nhận đủ 16 query, 483 cặp, khớp pool chung; query 5187 có 33 candidate.
- SHA-256 model khớp checkpoint đã chọn. File CSV tải về thiếu ký tự xuống dòng cuối; đã thêm vào bản lưu trong repo và hash khớp metadata.
- Kiên chấm lại easy và xác nhận điểm từng query, điểm trung bình khớp: NDCG@10/20/30 `0,9091 / 0,9381 / 0,9629`, MAP `0,7372`, P@5 `0,5875`, P@10 `0,5188`. [Điểm từng query](../../results/KELLER/dev16_metrics_step80.csv).

## Lượt train trước: một GPU

- FP32, batch 4, cùng 574 query train. Epoch 1 kết thúc ở bước 1.921; validation MAP 0,95446.
- Kiên đã chấm [score dev16 epoch 1](../../results/KELLER/dev16_scores_epoch1.csv): NDCG@10/20/30 `0,8966 / 0,9228 / 0,9535`, MAP `0,7180`, P@5 `0,5875`, P@10 `0,5188`.
- Train tiếp epoch 2: MAP validation cao nhất 0,95529 ở bước 2.421. Đã xuất [score dev16 epoch 2](../../results/KELLER/dev16_scores_epoch2_step2421.csv), chưa thấy kết quả chấm từ Kiên.
- Hai lượt một GPU khác cấu hình lượt hai GPU; không lấy điểm validation thay cho kết quả theo giao thức chung.

## Test27 checkpoint bước 80

- Đã xuất [score](../../results/KELLER/test27_scores_step80.csv) và [metadata](../../results/KELLER/test27_metadata_step80.json) trên Kaggle T4, thời gian tính score 211,73 giây.
- Đủ 27 query, 812 cặp easy; không trùng, thiếu hoặc thừa ID so với pool chung. Query `2403` có 30 candidate.
- Hash checkpoint, dữ liệu và split khớp lượt dev16; SHA-256 file score khớp metadata. Kiên xác nhận pool, hash và tính lại 162 giá trị theo query đều khớp.
- Kiên chấm easy bằng evaluator chung: NDCG@10/20/30 `0,8772 / 0,9161 / 0,9495`, MAP `0,6164`, P@5 `0,4889`, P@10 `0,4667`. Đã tự tính lại bằng evaluator chung, điểm trung bình khớp các số Kiên gửi ở 4 chữ số thập phân: [từng query](../../results/KELLER/test27_metrics_step80.csv), [trung bình](../../results/KELLER/test27_summary_step80.json).
- Hash file nhãn trong metadata KELLER khác hash file nhãn raw của nhóm. Đối chiếu hash nội dung nhãn theo từng query với manifest chung: cả 107 query đều khớp, gồm đủ dev16 và test27. Chưa đối chiếu trực tiếp byte của hai file gốc nên không kết luận nguyên nhân khác hash toàn file.

## Đối chiếu paper

- [Bảng đối chiếu đầy đủ các metric với paper](KELLER_doi_chieu_paper.md), gồm kết quả LeCaRD 107 query và LeCaRDv2.
- [Paper KELLER](https://aclanthology.org/2024.emnlp-main.73.pdf), mục 4.1 và bảng 1, báo đánh giá trên tất cả query LeCaRD với model train trên LeCaRDv2: MAP `0,6684`, NDCG@10 `0,8467`. Code loader công khai lại loại `6816` và `2403`; chưa rõ lý do. Nhóm dùng test27, có `2403`.
- Giữ nguyên 812 score và thứ hạng Test27, chấm lại bằng `tools/Metrics.py` của tác giả: MAP `0,61636`, NDCG@10 `0,82509`; [kết quả](../../results/KELLER/test27_author_metrics_step80.json). Cách chấm của nhóm cho MAP `0,61636`, NDCG@10 `0,87716`.
- Lý do NDCG khác: nhóm dùng gain theo nhãn `[0, 1, 2, 3]`, code tác giả dùng `[0, 1, 2, 4]`. MAP giống nhau trên 27 query này vì mỗi query đều có nhãn 3. Không có score hòa trong từng query.
- Điểm chấm lại theo code tác giả chỉ minh họa ảnh hưởng công thức trên Test27; chưa phải tái hiện điểm trong paper vì tập query và các thiết lập khác nhau. Không chọn lại checkpoint dựa trên kết quả test.
- Đã chấm toàn bộ 107 query, gồm `6816` và `2403`, với checkpoint bước 80. Đủ 3.228 cặp easy theo pool chung; 812 score test27 khớp chính xác lượt trước. Thời gian xuất score 903,25 giây trên T4.
- Code loader công khai loại hai query nhưng không nêu lý do; lượt nhóm giữ đủ 107 query theo paper.
- Notebook: [LeCaRD 107 query](../../notebooks/KELLER/KELLER_score_lecard107_trainer_step80.ipynb). Đánh giá bằng code metric của tác giả; kết quả toàn bộ LeCaRD không dùng để chọn lại checkpoint.
- Sau khi bổ sung 10 candidate BM25 xấp xỉ cho query `3342`, metric code tác giả trên 107 query đạt MAP `0,6576`, NDCG@10 `0,8448`. [Kết quả và score](../../results/KELLER/lecard107_bm25_step80/metrics.json); chi tiết cách chọn candidate nằm trong bảng đối chiếu.
- Hash pool trong metadata ứng với nội dung pool với xuống dòng LF; bản workspace dùng xuống dòng khác. Nội dung và toàn bộ cặp khớp, hash khớp sau chuẩn hóa xuống dòng.

## Việc tiếp theo

1. Tổng hợp kết quả BM25, LEAD và KELLER theo evaluator chung khi đủ dữ liệu.
2. Tổng hợp kết quả 107 query và đối chiếu thiết lập train với paper; phân biệt metric tác giả với metric nhóm trên Test27.
3. Bảng chính dùng candidate có nhãn; NDCG dùng nhãn gốc, MAP và P@5/P@10 coi nhãn 3 là liên quan. Nếu làm bảng hard, ghi rõ candidate chưa có nhãn được quy ước là 0.
4. Giữ split; ghi rõ dữ liệu train riêng và kho ứng viên dùng tính thống kê BM25. Thống nhất lại cách trình bày với nhóm.
5. Hoàn thiện [phân tích lỗi dev16](KELLER_phan_tich_loi_dev16.md). Kiên đã được báo về ví dụ cache có mức án; nguồn cache và ảnh hưởng đến score chưa xác nhận đầy đủ.
6. Huy xác nhận đã chấm thử LEAD trên 20 query, trong đó có 6 query thuộc test27. Huy không dùng điểm để chọn checkpoint cuối hay chỉnh hyperparameter, nhưng điểm đã xem có thể ảnh hưởng quyết định train thêm. Ghi rõ khi tổng hợp kết quả nhóm; xem [note LEAD](../LEAD_kaggle_setup.md).

Các notebook thử cũ được lưu tại `.local_archive` trên máy; kết quả chính đã ghi ở trên.
