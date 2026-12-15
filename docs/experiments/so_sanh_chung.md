# So sánh BM25, LEAD và KELLER trên LeCaRD

## Giao thức

Dùng split nhóm 64 train, 16 dev, 27 test theo query ID. Bảng chính là Test27 easy với 812 cặp có nhãn và có dữ liệu. Các phương pháp dùng cùng candidate pool, nhãn và evaluator. NDCG dùng nhãn trực tiếp làm gain; MAP và precision dùng nhãn 3 làm ngưỡng liên quan. Điểm được tính cho từng query rồi lấy trung bình.

BM25 fit thống kê trên ứng viên Train64 và chọn `k1=1.5`, `b=0.25` theo NDCG@10 easy Dev16. LEAD chọn `dpr_biencoder.2` theo cùng metric Dev16. KELLER chọn checkpoint bước 80 theo MAP validation LeCaRDv2. Các cấu hình được giữ cố định khi chấm Test27.

## Kết quả Test27 easy

| Phương pháp | NDCG@10 | NDCG@20 | NDCG@30 | MAP | P@5 | P@10 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0,7141 | 0,7721 | 0,8610 | 0,4238 | 0,3852 | 0,3630 |
| LEAD | 0,7953 | 0,8476 | 0,9010 | 0,5319 | 0,4815 | 0,4556 |
| KELLER | 0,8772 | 0,9161 | 0,9495 | 0,6164 | 0,4889 | 0,4667 |

[BM25](../../results/evaluation/bm25_train64_test27_easy/summary.json), [LEAD](../../results/evaluation/lead_test27_easy_epoch3/summary.json), [KELLER](../../results/KELLER/test27_summary_step80.json).

Easy và hard của LEAD đều khớp đầy đủ pool theo manifest. Score của cùng một cặp trong hai chế độ khớp tuyệt đối. Sau khi chuyển score thành ranking và chấm lại, sáu metric của từng query và sáu giá trị trung bình Test27 đều khớp file Huy gửi ở cả hai chế độ. Sáu metric trung bình Dev16 easy khớp checkpoint epoch 3 được chọn. [Kết quả chấm LEAD](../../results/evaluation/).

## RRF trên Test27 easy

RRF ghép ranking đã lưu của các phương pháp trên, không train thêm; k = 60. Dòng chính là RRF LEAD+KELLER: trên Dev16, lưới trọng số ba mô hình bước 0,25 cho BM25 trọng số 0, nên BM25 được bỏ và trọng số được chọn lại trên lưới LEAD/KELLER theo NDCG@10 easy Dev16. Bộ được chọn là LEAD 0,5 · KELLER 0,5, đạt NDCG@10 Dev16 0,9241 so với 0,9091 của KELLER.

| Phương pháp | NDCG@10 | NDCG@20 | NDCG@30 | MAP | P@5 | P@10 |
|---|---:|---:|---:|---:|---:|---:|
| RRF LEAD+KELLER, chọn trên Dev16 | 0,8535 | 0,8975 | 0,9337 | 0,5994 | 0,5333 | 0,4704 |
| RRF BM25+LEAD+KELLER, trọng số bằng nhau | 0,8380 | 0,8820 | 0,9267 | 0,5750 | 0,5037 | 0,4556 |

Trên Test27, dòng chính thấp hơn KELLER ở NDCG@10 (−0,0236; p = 0,225) và MAP, cao hơn ở P@5 và P@10. Với 27 query và chưa hiệu chỉnh đa so sánh, chưa đủ bằng chứng để nói dòng chính khác KELLER. Các bản RRF có BM25, kiểm định và giới hạn nằm trong [tài liệu RRF](../rrf.md); phân tích từng query nằm trong [phân tích lỗi RRF](RRF_phan_tich_loi.md). [Kết quả chấm dòng chính](../../results/evaluation/rrf_lead_keller_test27_easy/summary.json).

## Ví dụ phân tích lỗi Test27 easy

| Query | BM25 NDCG@10 | LEAD NDCG@10 | KELLER NDCG@10 |
|---|---:|---:|---:|
| 28 | 0,4417 | 0,1641 | 1,0000 |
| 1355 | 0,3482 | 0,2619 | 0,6508 |

- Query `28` có một ứng viên nhãn 3 là `31409`. BM25 đặt ứng viên này ở hạng 3, LEAD ở hạng 6 và KELLER ở hạng 1. BM25 và LEAD cùng đặt ứng viên nhãn 0 `9315` ở hạng 1. Hai văn bản cùng nhắc tới đầu tư bất động sản và tiền bạc; sự trùng từ bề mặt có thể góp phần vào điểm BM25. Với LEAD, đây là giả thuyết cần kiểm tra thêm.
- Query `1355` có hai ứng viên nhãn 3 `50004` và `50005`. BM25 đặt chúng ở hạng 31 và 32; LEAD ở hạng 31 và 22; KELLER ở hạng 1 và 20. Ứng viên `13524` được BM25 xếp hạng 1, có nhãn 1 và có nhiều từ trùng query về thời gian, quản lý và cho thuê. Trùng từ là một khả năng cần phân tích thêm, chưa xác định được nguyên nhân duy nhất của thứ hạng.
- Các ví dụ được chọn để phân tích sau đánh giá. KELLER vẫn xếp một ứng viên nhãn 3 của query `1355` ở hạng 20. Quan sát chưa chứng minh nguyên nhân nội bộ của mô hình.

## Dữ liệu, môi trường và giới hạn

| Phương pháp | Dữ liệu xây dựng | Phần cứng và thời gian đã ghi | Số tham số |
|---|---|---|---|
| BM25 | Thống kê từ 5.780 văn bản ứng viên duy nhất gắn với Train64 | CPU Ryzen 7 7735HS; đo lại toàn bộ lệnh fit mất 138,372 giây | Không có tham số mạng học được; `k1`, `b` được chọn trên dev |
| LEAD | `xs_100060_30`, 98.060 mẫu train, 2.000 mẫu dev; ba epoch | 2 GPU T4; khoảng 6 giờ/epoch, khoảng 18 giờ tổng cộng theo Huy | 252.566.016 tổng tham số và tham số được train theo Huy |
| KELLER | LeCaRDv2; lượt train 10 epoch có 7.682 cặp train | 2 GPU T4; 8.999,64 giây cho 10 epoch | 102.267.648 tổng tham số và có `requires_grad=True`, theo thông tin Hoàng bàn giao |
| RRF | Ranking đã lưu của LEAD và KELLER; trọng số chọn trên Dev16 | CPU Ryzen 7 7735HS; 0,6 – 1,1 ms mỗi lượt ghép, chưa tính chi phí chạy các phương pháp đầu vào | 0 |

Thời gian BM25 được đo lại một lần trên máy có 15,25 GiB RAM, Windows 11, Python 3.14.7 và Jieba 0.42.1. Phép đo tính từ khi khởi chạy Python đến khi lưu xong thống kê, bao gồm đọc dữ liệu và khởi tạo tokenizer. Kết quả thống kê có hash khớp lượt benchmark. Phạm vi đo chi tiết nằm trong [tài liệu BM25](../bm25.md#phần-cứng-và-thời-gian-fit).

Hoàng cho biết số tham số KELLER được lấy từ config của lượt một GPU cùng model và revision. Wrapper hai GPU không thêm tham số; log hai GPU không in lại số đếm. Thanh tiến trình ghi khoảng 14 phút 58 giây đến bước 80, chưa tách thời gian ghi checkpoint và validation. Theo thông tin Hoàng gửi, môi trường hiển thị kiến trúc CPU `x86_64`, 4 CPU logic và 31,35 GiB RAM hệ thống. Chưa có tên model CPU.

Theo Huy, môi trường train LEAD có 4 CPU khả dụng, 31,35 GiB RAM và 2 GPU T4. Thời gian khoảng 18 giờ là ước lượng Huy cung cấp. Checkpoint chọn `dpr_biencoder.2` có SHA-256 `9f25989379941cc1e262ab3f0be062d1bf09faa0980dc2b0822beb3049172181` theo Huy; nhóm chưa tính lại hash từ file checkpoint trong repo.

BM25 và LEAD dùng `q` và `ajjbqk`. KELLER dùng cache sub-facts của tác giả; nguồn trường văn bản tạo cache chưa xác minh và một mẫu dev có thông tin mức án trong đầu vào. Ba pipeline sử dụng dữ liệu huấn luyện khác nhau, nên sự khác biệt điểm không chỉ phản ánh kiến trúc. Có 412 tài liệu nguồn xuất hiện trong cả pool ứng viên train và test. Lượt chạy LEAD sơ bộ 20 query đã bao gồm 6 query Test27; cần ghi nhận việc đã xem kết quả này.

KELLER đã kiểm tra trùng nguyên văn trong phạm vi LeCaRDv2 train positive fact với query và candidate dev/test, ghi nhận 0 cặp trùng; kiểm tra này chưa bao phủ gần trùng hoặc dữ liệu pretrain. Với file train LEAD công bố, kiểm tra đã tìm thấy một candidate Test27 hard trùng nguyên văn trường `key` và nhiều candidate trùng trường `SS`. Phạm vi và các kết quả cụ thể được ghi trong [kiểm tra dữ liệu train LEAD](../../results/LEAD/train_lecard_overlap.md). Không sử dụng kết quả Test27 để chọn lại checkpoint hoặc tham số.

Đối chiếu với thiết lập paper và các điều chỉnh được ghi trong [tài liệu LEAD](../LEAD_kaggle_setup.md) và [kế hoạch KELLER](KELLER_ke_hoach_train.md). Điểm Test27 của nhóm dùng split riêng, cần ghi cùng protocol khi đặt cạnh số paper.
