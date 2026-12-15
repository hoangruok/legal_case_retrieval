# Kiểm tra dữ liệu train LEAD với LeCaRD

File kiểm tra là `xs_100060_30_train.json` công bố tại `JamesChengGao/LEAD`, gồm 98.060 bản ghi và có SHA-256 `5ae8cc41e5c780941e412b4fdb1a262dea43fb389cca66e2e8b0b4bcd799d419`. Notebook train của Huy trỏ tới file này; cần Huy xác nhận hash file thực tế ở Kaggle để xác lập chúng giống hệt nhau.

Chuẩn hóa Unicode NFKC và bỏ khoảng trắng. So nguyên văn 107 query `q` và 10.718 cặp candidate `ajjbqk` với các trường chuỗi cấp cao của bản ghi train có tối thiểu 80 ký tự sau chuẩn hóa. Kiểm tra thêm sáu query `3`, `3746`, `3862`, `6046`, `6700`, `6909` có xuất hiện nguyên đoạn trong những trường đó hay không. Các query này đều dài trên 80 ký tự sau chuẩn hóa.

| Phạm vi | Kết quả |
|---|---|
| 107 query | Không có query trùng toàn bộ với một trường train được kiểm tra |
| Sáu query Test27 đã xem kết quả sơ bộ | Không có query xuất hiện nguyên đoạn trong một trường train được kiểm tra |
| Candidate Test27 hard | 18 cặp query–candidate trùng ít nhất một trường train trong 14 query; một cặp trùng trường `key`, 18 cặp trùng `SS`, trong đó một cặp trùng cả hai |
| Candidate Test27 easy | Hai cặp trong số trên có nhãn: `2331/39460` và `3342/22748`, đều trùng trường `SS` |
| Candidate Dev16 hard | Chín cặp thuộc bảy query trùng trường `SS`; ba cặp trong số đó có nhãn easy |

Candidate `16/6473` thuộc Test27 hard, không có nhãn easy, trùng trường `key` tại bản ghi train thứ 7.463, `uniqid=2635a116-36ce-41e3-9d5c-dd361f8b899d`. Lớp `LCRDataset` của [code LEAD công khai](https://github.com/thunlp/LEAD/blob/master/dpr/data/biencoder_data.py) đọc `query` và `key` làm query và positive context. Vì vậy cần Huy xác nhận revision loader và hash dữ liệu ở lần train. Nội dung có thể bị cắt hoặc xử lý trước khi vào encoder.

Các match `SS` cho thấy nội dung có trong file train. Loader công khai xây dựng đầu vào từ `query`, `key` và `title`; sự xuất hiện trong `SS` riêng chưa xác nhận văn bản đó được đưa vào encoder. Phép kiểm tra này chưa bao phủ các trường lồng nhau, chuỗi ngắn dưới 80 ký tự, trùng một phần ngoài sáu query, gần trùng, ID vụ án hoặc dữ liệu pretrain Lawformer. Không trùng nguyên văn không chứng minh chưa tiếp xúc với cùng vụ án.

Kết quả chi tiết và hash được lưu trong [train_lecard_overlap.json](train_lecard_overlap.json). Chạy lại từ thư mục gốc sau khi đặt file train tại `data/LEAD/`:

```powershell
python -B -m scripts.lead_overlap_check --train data/LEAD/xs_100060_30_train.json --output artifacts/lead_train_overlap.json
```
