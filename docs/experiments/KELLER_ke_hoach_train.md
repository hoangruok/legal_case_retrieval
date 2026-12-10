# Ghi chú KELLER

- [Paper KELLER](https://aclanthology.org/2024.emnlp-main.73.pdf) | [Repo tác giả](https://github.com/ChenlongDeng/KELLER)
- Commit source: `a7cc63c022ba322ef113014e9d54f6f0c60d7654`
- Đã train 10 epoch, chọn checkpoint bước 80 theo MAP validation LeCaRDv2. Đã xuất score dev16, cần gửi Kiên đối chiếu.

## Dữ liệu

- Train KELLER trên LeCaRDv2, dùng sub-fact có sẵn của tác giả. Encoder ban đầu là SAILER đã tiền huấn luyện; nhóm không tự chạy Qwen để tạo sub-fact.
- Trong 640 query train LeCaRDv2, có 638 query dùng được và 8.552 cặp positive sau lọc. Một query thiếu sub-fact, một query không có positive được chọn.
- Chia theo query, seed 42: 574 query train với 7.682 cặp; giữ 64 query làm validation. Hai tập query không trùng. Có 60 document ID positive chung giữa hai tập, chưa thể xem đó là rò rỉ chỉ dựa vào ID.
- Dev LeCaRD của nhóm có 16 query và 483 cặp có nhãn; đã kiểm tra đủ sub-fact hợp lệ. Query 5187 có 33 candidate có nhãn, các query còn lại có 30.
- Query test 2403: có sub-fact và đủ 30 candidate có nhãn trong cache. Đây mới là kiểm tra dữ liệu, chưa chấm test. Loader gốc loại query này, chưa rõ lý do.
- Loader khi chưa dùng decomposition đọc query từ `q`, candidate từ `ajjbqk`; chưa xác nhận được tác giả dùng trường nào để tạo cache sub-fact.

Kiểm tra trùng: 640 query train LeCaRDv2 không trùng văn bản hoàn toàn với 16 query dev, 27 query test, 1.603 cặp candidate dev và 2.702 cặp candidate test LeCaRD sau chuẩn hóa NFKC và bỏ khoảng trắng. Chưa kiểm tra candidate gốc của LeCaRDv2 train, văn bản gần trùng, nhãn cặp và dữ liệu train SAILER. Chưa thể kết luận không có rò rỉ.

## Cấu hình train

- [Notebook train 10 epoch](../../notebooks/KELLER/KELLER_trainer_10epoch_2gpu.ipynb): Kaggle T4×2, FP16, batch 48/GPU, batch tổng 96, tối đa 512 token, tối đa 4 tội danh/vụ án.
- AdamW, learning rate `1e-5`, scheduler tuyến tính, weight decay `0`, seed 42; lưu checkpoint mỗi 80 bước.
- Dùng Hugging Face Trainer và adapter của nhóm để gom negative giữa hai GPU. Bật gradient checkpointing với `use_reentrant=False`, không dùng DeepSpeed.
- Khởi tạo từ `CSHaitao/SAILER_zh`, revision `7b6bd0c2f3eca94c7bf89c79469ec523080dc040`; không dùng checkpoint KELLER đã train sẵn.
- Chọn positive theo code tác giả: nếu query có nhãn 3 thì chọn nhãn 3, nếu không thì chọn nhãn 2 và 3. Không dùng hard negative BM25.

Khác với tác giả:

- Paper ghi batch 128 trên 4 GPU A100 40 GB. Đã thử 64/GPU trên hai T4 nhưng hết bộ nhớ; 48/GPU chạy được 40 bước, dùng gần hết VRAM. Batch khác thì số negative trong mỗi bước cũng khác.
- Paper ghi loss `L_R + 0.9 * L_S`; code công khai cộng hai loss với hệ số 1. Lần train này theo code công khai.
- Paper mô tả positive là nhãn từ 2 trở lên; cách lọc trong code công khai như trên.
- Nhóm tách riêng validation từ train LeCaRDv2, dùng seed 42 và thay nhánh negative chéo GPU bằng adapter của nhóm. Batch cuối không đủ số cặp được bỏ qua. Repo tác giả có dùng LeCaRDv2 test để đánh giá trong lúc train và cấu hình seed 0.
- Repo yêu cầu file `bm25_top1k.json` dù `hard_negative_num=0`; lần này không dùng loader đó. Chưa tái hiện bước bổ sung candidate BM25 theo paper.

## Kiểm tra trước train

- So loss một GPU và hai GPU: batch 4 cặp, FP32, tắt dropout. Loss đều là `0,59748137`; 197 tensor gradient đạt ngưỡng so sánh, sai lệch lớn nhất `5,25e-6`. Mới kiểm tra một batch, chưa chứng minh hai cách train giống hệt nhau.
- Thử resume: lưu bước 8, chạy tiếp đến bước 16. Optimizer và scheduler tăng từ 3 lên 11 lần cập nhật; 197 tensor thay đổi. Đã nạp checkpoint để chấm thử một query validation. Chưa kiểm tra resume qua Kaggle Dataset hoặc so với chạy liên tục.
- Batch 32/GPU chạy được 40 bước, peak 9.701,7 MiB/GPU. Batch 64/GPU hết bộ nhớ. Batch 48/GPU chạy được 40 bước, peak 13.750,5 MiB/GPU; vẫn cần theo dõi khi train dài.

## Kết quả 10 epoch

Run Kaggle: `20261210_033855_776062`.

- Hoàn thành 800 bước, 10 epoch; thời gian train khoảng 2 giờ 30 phút, peak 13.750,5 MiB/GPU.
- Optimizer bỏ qua 4 bước `1, 2, 3, 9` khi FP16 hạ loss scale. Từ bước 10 đến 800 không có bước bị bỏ qua theo log.
- Log liệt kê đủ checkpoint từ bước 80 đến 800, cách nhau 80 bước.
- [Validation 10 checkpoint](../../results/KELLER/validation_lecardv2_10epoch.csv): chấm 64 query LeCaRDv2, MAP coi nhãn >= 2 là liên quan; NDCG@10 dùng nhãn gốc.
- Chọn theo MAP: bước 80 đạt **MAP 0,94848**, NDCG@10 **0,90523**. Model SHA-256: `66a4864cc29e66cd98d02299d3d41488faf80b8bf32ccbf040f300c087e3de94`.
- Bước 800 đạt MAP 0,93944; NDCG@10 cao nhất ở bước 560. Chưa có điểm trước train nên chưa kết luận nguyên nhân chênh lệch.

Các điểm trên là validation LeCaRDv2, không phải điểm dev16 hay test27 LeCaRD của nhóm.

## Dev16 checkpoint bước 80

- [Score](../../results/KELLER/dev16_scores_step80.csv) và [metadata](../../results/KELLER/metadata_step80.json): đủ 16 query, 483 cặp; ID khớp score cũ đã được Kiên đối chiếu, query 5187 có 33 candidate.
- SHA-256 model khớp checkpoint đã chọn. File CSV tải về thiếu ký tự xuống dòng cuối; đã thêm vào bản lưu trong repo và hash khớp metadata.
- Chấm sơ bộ bằng `scripts/evaluate.py`, nhãn LeCaRD của tác giả và easy: NDCG@10/20/30 `0,9091 / 0,9381 / 0,9629`, MAP `0,7372`, P@5 `0,5875`, P@10 `0,5188`. [Điểm từng query](../../results/KELLER/dev16_metrics_step80.csv); cần Kiên đối chiếu lại theo giao thức nhóm.

## Lượt train trước: một GPU

- FP32, batch 4, cùng 574 query train. Epoch 1 kết thúc ở bước 1.921; validation MAP 0,95446.
- Kiên đã chấm [score dev16 epoch 1](../../results/KELLER/dev16_scores_epoch1.csv): NDCG@10/20/30 `0,8966 / 0,9228 / 0,9535`, MAP `0,7180`, P@5 `0,5875`, P@10 `0,5188`.
- Train tiếp epoch 2: MAP validation cao nhất 0,95529 ở bước 2.421. Đã xuất [score dev16 epoch 2](../../results/KELLER/dev16_scores_epoch2_step2421.csv), chưa thấy kết quả chấm từ Kiên.
- Hai lượt một GPU khác cấu hình lượt hai GPU; không lấy điểm validation thay cho kết quả theo giao thức chung.

## Việc tiếp theo

1. Gửi score dev16 bước 80 và metadata cho Kiên đối chiếu, chấm lại bằng evaluator chung.
2. Khóa checkpoint và cấu hình trước khi chấm test27. Dùng evaluator chung để so BM25, LEAD và KELLER.
3. Bảng chính dùng candidate có nhãn; NDCG dùng nhãn gốc, MAP và P@5/P@10 coi nhãn 3 là liên quan. Nếu làm bảng hard, ghi rõ candidate chưa có nhãn được quy ước là 0.
4. Ghi rõ KELLER train trên LeCaRDv2, LEAD train trên `xs_100060_30`. Chưa xác nhận cô chấp nhận việc khác dữ liệu train trong bảng so sánh; cần trao đổi với nhóm/cô.
5. Đối chiếu paper và phân tích lỗi sau khi có ranking. Kiểm tra thêm nguồn cache sub-fact và khả năng trùng dữ liệu nếu còn thời gian.

Các notebook thử cũ được lưu tại `.local_archive` trên máy; kết quả chính đã ghi ở trên.
