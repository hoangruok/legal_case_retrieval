# Điểm LEAD trên LeCaRD

## Đánh giá 107 query theo truy vấn rút gọn

Lượt chạy [lead-paper-lecard107.ipynb](../../notebooks/LEAD/lead-paper-lecard107.ipynb) dùng `q_short` của 107 truy vấn LeCaRD và `ajjbqk` của candidate, checkpoint epoch 3 `dpr_biencoder.2`, giới hạn 512 token. Đây là lượt đối chiếu thiết lập truy vấn rút gọn với **Bảng 2** của paper; khác lượt Dev16/Test27 bên dưới dùng trường `q` và khác cấu hình huấn luyện, suy luận đầy đủ của paper.

| File | Nội dung |
| --- | --- |
| [lecard107_metrics_qshort_epoch3.json](lecard107_metrics_qshort_epoch3.json) | Metric trung bình và theo query cho easy/hard |
| [lecard107_scores_easy_qshort_epoch3.csv](lecard107_scores_easy_qshort_epoch3.csv) | 107 query, 3.228 cặp có nhãn |
| [lecard107_scores_hard_qshort_epoch3.csv](lecard107_scores_hard_qshort_epoch3.csv) | 107 query, 10.718 cặp raw |

Mỗi CSV có cột `query_id,candidate_id,score`. Đã kiểm tra không trùng cặp, mọi score hữu hạn, và score của từng cặp easy khớp với hard. Easy đạt P@5 **55,14%**, P@10 **48,88%**, MAP **61,15%**, NDCG@10 **85,77%**, NDCG@20 **89,16%**, NDCG@30 **93,47%**. [Bảng 2 của paper](https://aclanthology.org/2024.emnlp-main.402.pdf) báo lần lượt 56,3%, 49,6%, 63,5%, 87,3%, 89,9%, 94,5% cho LEAD trên LeCaRD truy vấn rút gọn. Các số đặt cạnh nhau để đối chiếu; lượt nhóm dùng checkpoint train ba epoch, batch tổng 8 và giới hạn 512 token.

## Đánh giá theo split chung của nhóm

Checkpoint được chọn trên Dev16 theo NDCG@10 easy là epoch 3 (`dpr_biencoder.2`). Bốn CSV dưới đây là điểm truy xuất gốc do notebook Kaggle [`mqh1510/notebook6710a0735d`](https://www.kaggle.com/code/mqh1510/notebook6710a0735d/output?scriptVersionId=382344693) xuất ra, cùng một checkpoint. Mỗi dòng có `query_id,candidate_id,score`; **score cao hơn được xếp trước**, đây không phải xác suất. Nếu hòa điểm, notebook xếp `candidate_id` số nhỏ hơn trước.

| File | Query | Cặp | Pool |
| --- | ---: | ---: | --- |
| [dev16_scores_easy_epoch3.csv](dev16_scores_easy_epoch3.csv) | 16 | 483 | Ứng viên có nhãn |
| [dev16_scores_hard_epoch3.csv](dev16_scores_hard_epoch3.csv) | 16 | 1.603 | Toàn bộ ứng viên |
| [test27_scores_easy_epoch3.csv](test27_scores_easy_epoch3.csv) | 27 | 812 | Ứng viên có nhãn |
| [test27_scores_hard_epoch3.csv](test27_scores_hard_epoch3.csv) | 27 | 2.702 | Toàn bộ ứng viên |

Đã kiểm tra mỗi CSV có đúng tập `(query_id,candidate_id)` trong `splits/lecard_candidate_pools.json`, không trùng cặp, không thiếu cặp và mọi score đều hữu hạn. Điểm của cùng cặp trong easy và hard khớp tuyệt đối. Dùng cùng split, pool, quy ước nhãn và cách xử lý ứng viên chưa có nhãn khi chấm lại; hard xem ứng viên chưa có nhãn là không liên quan. Kết quả trước khi chấm lại nằm ở [dev16_selection.json](dev16_selection.json) và [test27_metrics.json](test27_metrics.json).

## Trường dữ liệu

Notebook lấy truy vấn từ `LEAD/LeCaRD/data/query/query_simplify.json`, nhưng ép `datasets.lecard_short.question_attr=q`. Đối chiếu theo `ridx` với `LEAD/LeCaRD/data/query/query.json`: đủ 107/107 ID, **0 chuỗi `q` khác nhau**. Trường `q_short` là bản tóm tắt khác `q` và không dùng trong lần đánh giá này. Phía candidate dùng trường **`ajjbqk`** (tình tiết vụ án), theo `ctx_sources.lecard_short.fact_key` của mã LEAD. Manifest của nhóm cũng khai báo `query_field=q`, `candidate_field=ajjbqk`.

## Metadata checkpoint và suy luận

- Checkpoint: `dpr_biencoder.2` sau epoch 3, nguồn output notebook train `mqh1510/lead-train-kaggle` version 7; đường dẫn Kaggle lúc đánh giá: `/kaggle/working/checkpoints/lead_full_epoch2_1796892082/dpr_biencoder.2`.
- Encoder nền: Lawformer; truy vấn `q`, văn bản candidate `ajjbqk`; `encoder.sequence_length=512` ở cả hai bước.
- Notebook [lead-dev-checkpoint-selection.ipynb](../../notebooks/LEAD/lead-dev-checkpoint-selection.ipynb) tạo embedding candidate bằng `generate_dense_embeddings.py` (`batch_size=4`, một shard), sau đó chạy `dense_retriever.py` với `n_docs=500` cho từng query. Score CSV lấy trực tiếp từ trường `ctxs[].score` của kết quả truy xuất, trước khi lọc theo easy/hard.
- Pool và thứ tự query theo [lecard_candidate_pools.json](../../splits/lecard_candidate_pools.json); checkpoint được chọn theo NDCG@10 easy Dev16. Cấu hình huấn luyện nằm trong [LEAD_kaggle_setup.md](../../docs/LEAD_kaggle_setup.md).

## Lượt chạy thử 20 query trước Test27

Lượt cũ dùng checkpoint epoch 1 và `--q test` của `LeCaRD/metrics.py`: chọn chỉ số 0, 5, ..., 95 trong 100 khóa đầu của `label_top30_dict.json`. Thứ tự 20 ID là `5156, 259, 1978, 3746, 1325, 4719, 3952, 5504, 2203, 6909, 3862, 6700, 6394, 4873, 6046, -743, 3, 8, 13, 18`. Đối chiếu split hiện tại: 11 train, 3 dev (`5156, 4719, 4873`) và 6 Test27 (`3746, 6909, 3862, 6700, 6046, 3`). Lượt này là kiểm tra sơ bộ pipeline; sự trùng Test27 cần được ghi trong báo cáo.

## Đối chiếu với paper

| Nguồn và protocol | P@5 | P@10 | MAP | NDCG@10 | NDCG@20 | NDCG@30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nhóm, Test27 easy, epoch 3 | 48,15 | 45,56 | 53,19 | 79,53 | 84,76 | 90,10 |
| LEAD paper, Bảng 8, Ours (70%) | 54,4 | 47,1 | 60,9 | 84,3 | 87,8 | 93,0 |
| LEAD paper, Bảng 8, Ours (100%) | 52,3 | 47,3 | 61,8 | 84,7 | 88,2 | 93,3 |

Số trong bảng là phần trăm. [Bảng 8 của paper](https://aclanthology.org/2024.emnlp-main.402.pdf) dùng LeCaRD đầy đủ ở thiết lập case-to-case; nhóm chỉ báo cáo Test27 theo split riêng và checkpoint đã chọn trên Dev16. Nhóm huấn luyện ba epoch, global batch 8, chiều dài tối đa 512 token; cấu hình paper khác. Vì vậy độ lệch trong bảng **không phải** phép đo tái lập trực tiếp trên cùng tập, và không dùng Test27 để chọn lại epoch. Lượt chạy thử 20 query trước đây đã chứa 6 query Test27, cần nêu giới hạn này khi báo cáo.

## Phân tích lỗi ban đầu trên Test27 easy

- **Query 28:** NDCG@10 = 0,164. Năm ứng viên đầu đều có nhãn 0; ứng viên nhãn 3 duy nhất là `31409`, ở hạng 6. Ứng viên hạng 1 `9315` nói về hối lộ liên quan đất đai, còn truy vấn nói về hành hung và ép viết giấy nợ sau tranh chấp tiền đầu tư. Có dấu hiệu mô hình ưu tiên bối cảnh bất động sản, tiền bạc hơn hành vi pháp lý quyết định. Đây là nhận định từ một cặp văn bản, cần kiểm tra thêm trước khi khái quát.
- **Query 1355:** NDCG@10 = 0,262; hai ứng viên nhãn 3 (`50005`, `50004`) nằm ở hạng 22 và 31 trong 32 ứng viên. Ứng viên hạng 1 `32096` có nhãn 0 nhưng cùng nhắc đến đơn vị đường sắt và tiền thuê; có thể những chi tiết bề mặt này làm mô hình xếp cao. Các ứng viên nhãn 3 lại khác nhiều về bối cảnh cụ thể dù được đánh giá là liên quan về mặt pháp lý.

Hai ví dụ trên chỉ mô tả thứ hạng và nội dung quan sát được; chưa kết luận nguyên nhân chắc chắn. Có thể kiểm tra tác động của giới hạn 512 token và cách chuẩn hóa văn bản trong một thí nghiệm riêng, chỉ dùng Dev16 để quyết định thay đổi.
