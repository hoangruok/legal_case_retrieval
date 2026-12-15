# Đối chiếu KELLER với paper

Đối chiếu với [bảng 1 của paper KELLER](https://aclanthology.org/2024.emnlp-main.73.pdf), thiết lập có huấn luyện. Điểm dưới đây được nhân 100 và làm tròn hai chữ số như trong paper; chênh lệch tính bằng điểm phần trăm từ số chưa làm tròn.

## LeCaRD

| Thiết lập | MAP | P@3 | NDCG@3 | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|---:|
| Tác giả, bảng 1 | 66,84 | 57,14 | 81,24 | 82,42 | 84,67 |
| Nhóm, 107 query, bổ sung BM25 xấp xỉ | 65,76 | 56,07 | 80,56 | 81,78 | 84,48 |
| Chênh lệch: nhóm − paper | −1,08 | −1,07 | −0,68 | −0,65 | −0,19 |

- Dùng checkpoint bước 80 tự huấn luyện, 107 query và 3.238 cặp; gồm 10 candidate BM25 bổ sung cho query `3342`. Metric tính bằng `tools/Metrics.py` trong code công khai. [Metric](../../results/KELLER/lecard107_bm25_step80/metrics.json), [score](../../results/KELLER/lecard107_bm25_step80/combined_scores.csv), [metadata](../../results/KELLER/lecard107_bm25_step80/metadata.json), [kiểm tra](../../results/KELLER/lecard107_bm25_step80/audit.json).
- Paper mô tả đánh giá toàn bộ query LeCaRD; lượt nhóm giữ đủ 107 query, bao gồm `6816` và `2403`.
- Đã dựng BM25 cho query `3342` trên 9.088 candidate ID khác nhau từ hai archive LeCaRD nhóm có; paper ghi 9.195 documents nên kho dựng lại chưa được xác nhận giống kho paper. Trong hạng 100–150 có 37 candidate chưa gán nhãn và có sub-facts hợp lệ. Mẫu dùng để chấm lấy trong phần có cache, vì vậy là xấp xỉ. [Mẫu và metadata](../../results/KELLER/lecard3342_bm25_pool/metadata.json), [notebook chấm thêm](../../notebooks/KELLER/KELLER_score_lecard3342_bm25_step80.ipynb). Các candidate thêm được quy ước nhãn 0 khi chấm; chưa được chuyên gia xác nhận là negative.
- Code metric công khai dùng gain NDCG `[0, 1, 2, 4]`. Nó cho phép nhãn 2 là positive nếu query không có nhãn 3; 107 query trong file nhãn hiện dùng đều có nhãn 3. Bảng này dùng metric tác giả, không dùng NDCG gain tuyến tính của bảng so sánh nhóm trên Test27.
- Các số gần nhau chỉ cho thấy kết quả trong các thiết lập trên; không đủ để kết luận đã tái hiện chính xác hoặc phương pháp nhóm tốt hơn paper. Chưa thực hiện kiểm định thống kê.

## LeCaRDv2

| Thiết lập | MAP | P@3 | NDCG@3 | NDCG@5 | NDCG@10 |
|---|---:|---:|---:|---:|---:|
| Tác giả, bảng 1 | 68,29 | 63,13 | 84,97 | 85,63 | 87,61 |
| Nhóm: 47 query bổ sung BM25 xấp xỉ, MAP/P@3 positive ≥2 | 91,45 | 93,96 | 83,45 | 84,49 | 86,29 |
| Nhóm: cùng pool 47 query, metric theo code công khai | 66,97 | 60,62 | 83,45 | 84,49 | 86,29 |

Nhóm có kết quả validation trên 64 query tách từ tập train LeCaRDv2, dùng để chọn checkpoint. Đó là tập và giao thức khác 160 query test LeCaRDv2 trong paper, không thay vào dòng test để so sánh.

Kết quả nhóm dùng checkpoint bước 80 và đủ 160 query test. Loader công khai chỉ giữ query `20`; lượt này lấy đủ test. Đã đối chiếu hash checkpoint, dữ liệu, score và tính lại metric độc lập.

Đối chiếu manifest của checkpoint: 640 query train và 160 query test không trùng ID; 574 query được chọn train cũng không trùng văn bản query gốc hoặc toàn bộ sub-facts query test sau NFKC và bỏ khoảng trắng. Có 333 candidate ID nằm trong các cặp positive chuẩn bị cho train và cũng thuộc pool candidate test, tương ứng 372 cặp test. Cùng candidate trong kho dùng chung không chứng minh nhãn của cặp query–candidate test đã được dùng khi train; chưa kiểm tra gần trùng hoặc dữ liệu tiền huấn luyện SAILER. [Kết quả kiểm tra](../../results/KELLER/overlap_v2_train_test.json).

Query `420` không có nhãn ≥2 trong pool hiện tại; AP của query được quy ước là 0.

Đã dựng lại BM25 trên 55.192 candidate gốc, dùng `fact`, jieba 0.42.1, k1=1,2 và b=0,75. Lấy ngẫu nhiên 10 candidate chưa có nhãn trong hạng 100–150 cho mỗi query, seed 42. File ranking BM25 và mẫu ngẫu nhiên chính xác của tác giả không có trong repo nên đây là phép dựng lại. Trong 470 cặp được lấy mẫu, 107 cặp thiếu sub-facts hợp lệ: [danh sách](../../results/KELLER/bm25_extra_v2_complete/candidates.csv), [metadata](../../results/KELLER/bm25_extra_v2_complete/metadata.json).

Để chấm đủ 470 cặp bằng cache hiện có, đã lấy một mẫu riêng trong các candidate hạng 100–150 có sub-facts hợp lệ: [danh sách](../../results/KELLER/bm25_extra_v2_cached/candidates.csv), [metadata](../../results/KELLER/bm25_extra_v2_cached/metadata.json). Đây là kết quả xấp xỉ vì mẫu phụ thuộc vào cache; candidate chưa có nhãn được quy ước relevance 0 khi chấm, không khẳng định đó là nhãn do chuyên gia gán. [Notebook](../../notebooks/KELLER/KELLER_score_lecardv2_bm25_extra_step80.ipynb) đã chấm thêm 470 cặp và ghép với score Test160 đã có. [Kết quả](../../results/KELLER/lecardv2_test160_bm25_step80/metrics.json), [metadata](../../results/KELLER/lecardv2_test160_bm25_step80/metadata.json), [score](../../results/KELLER/lecardv2_test160_bm25_step80/combined_scores.csv) và [kiểm tra độc lập](../../results/KELLER/lecardv2_test160_bm25_step80/audit.json). Đủ 160 query, 5.265 cặp; score và hash khớp, sai lệch metric tính lại dưới `2,4e-15`.

Đoạn bổ sung BM25 trong code công khai đang bị comment. Nếu áp dụng riêng điều kiện positive của đoạn này cho toàn bộ test thì có 21 query thay vì 47. Dùng lại 210 score từ mẫu đã chạy, kết quả phụ theo metric code là MAP 67,52; P@3 60,62; NDCG@3/5/10 83,89/85,21/87,05. Đây là phân tích ảnh hưởng của điều kiện chọn query, không xác nhận là protocol thực tế của tác giả; mẫu BM25 vẫn là mẫu dựng lại.

Paper quy định nhãn ≥2 là positive cho LeCaRDv2. Hàm metric công khai chỉ dùng nhãn 3 khi query có nhãn 3, dù có cả nhãn 2. Trong tập test có 89 query chứa cả hai nhãn. Notebook lưu riêng metric theo code công khai và MAP/P@3 theo ngưỡng ≥2 của paper; NDCG dùng gain trong code công khai cho cả hai. Chưa thể nhận đây là tái hiện đầy đủ giao thức paper vì pool chưa giống nhau.

## Khác biệt chính khi huấn luyện

- Paper ghi 4 GPU A100 40 GB và batch 128; nhóm dùng 2 GPU T4, batch tổng 96.
- Nhóm dùng cache sub-facts tác giả công bố, tách 64 query train LeCaRDv2 làm validation, seed 42 và chọn checkpoint bước 80. Cách lọc positive, hệ số hai thành phần loss và xử lý negative giữa GPU theo code/adapter nhóm có khác biệt so với mô tả hoặc thiết lập paper.
- Pool đánh giá đã bổ sung candidate BM25 theo cách dựng lại xấp xỉ như mô tả ở trên. Chi tiết cấu hình và các điểm chưa xác minh nằm ở [note KELLER](KELLER_ke_hoach_train.md).

Bảng 2 trong paper là zero-shot; nhóm chưa lưu kết quả zero-shot tương ứng. Bảng 3 là ablation trên LeCaRDv2; nhóm chưa chạy các biến thể ablation đó.

## Việc còn lại để đối chiếu paper

| Nội dung | Hiện trạng | Việc tiếp theo |
|---|---|---|
| KELLER, LeCaRD 107 query | Đã chấm 10 candidate BM25 xấp xỉ cho `3342` và tính lại metric trên đủ 107 query. | Đối chiếu thêm kho và mẫu BM25 của tác giả nếu tìm được. |
| KELLER, LeCaRDv2 test 160 query | Đã chấm pool 47 query bổ sung BM25 xấp xỉ và tính hai metric. | Giữ rõ điều kiện chọn candidate có cache và nhãn 0 giả định. Tìm ranking/mẫu gốc để đối chiếu khi có. |
| Metric KELLER LeCaRDv2 | Code công khai dùng nhãn 3 khi có; paper mô tả positive ≥2. | Báo hai cách tính có nhãn rõ, không xem số theo code hoặc pool xấp xỉ là giao thức paper đã xác minh. |
| Cấu hình train KELLER | Có backbone, learning rate, max crime và 10 epoch theo code; batch 96 thay vì 128, dùng 574 query train, hệ số sub-fact loss 1 trong code thay vì 0,9 trong paper. | Giữ checkpoint bước 80 đã chọn; ghi khác biệt khi so sánh. Không quy mọi chênh lệch điểm cho một thông số. |
| BM25 nhóm và paper | Đã có Test27 theo giao thức chung; fit thống kê Train64 và chọn tham số Dev16. | Cần chạy riêng trên 107 query theo điều kiện BM25 của paper và xác nhận cách tính metric/pool; kết quả Test27 không thay dòng BM25 paper. |
| LEAD nhóm và paper | Đã có Dev16/Test27, chưa thấy score 107 query trong repo. Paper Bảng 8 dùng case-to-case trên LeCaRD; lượt nhóm train 3 epoch, batch 8, 512 token. | Huy kiểm tra lại bản dữ liệu, tỉ lệ augmentation, số đoạn và cách chấm; xuất 107 query với checkpoint đã khóa để lập bảng riêng. Paper mô tả batch 128, tối đa 80 epoch và tối đa 2048 token; không kết luận phải chạy đúng 80 epoch. |

Cách chọn 64 query validation LeCaRDv2 làm giảm số query train so với train toàn bộ 640; hai query khác không dùng được theo bộ lọc hiện tại. Paper không công bố rõ quy tắc chọn checkpoint trong phần đã đối chiếu; code công khai dùng test trong đánh giá khi train. Giữ checkpoint bước 80 đã chọn, không dùng kết quả test để chọn lại.
