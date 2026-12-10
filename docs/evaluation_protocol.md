# Giao thức đánh giá

Áp dụng cho BM25 tự triển khai, KELLER và LEAD trên LeCaRD. Báo cáo CaseEncoder trong `result/evaluation/` ghi lại các lần chấm theo dữ liệu tại commit `1e66e24`.

## Split

[lecard_split_seed42.json](../splits/lecard_split_seed42.json) chia 107 query thành 64 train, 16 dev, 27 test. Đơn vị chia là query ID. Query `5156` thuộc dev do đã được sử dụng trong pilot. Giữ ID dạng chuỗi, bao gồm dấu âm của `-3859`.

Split được tạo bằng cách loại `5156`, sắp các ID còn lại theo giá trị số rồi gọi `random.Random(42).shuffle(...)`. Dev gồm `5156` và 15 ID đầu; test gồm 27 ID tiếp theo; train gồm 64 ID còn lại. Dùng file đã lưu cho mọi phương pháp.

Đây là split đánh giá chung, không bắt buộc KELLER và LEAD huấn luyện trên cùng 64 query. KELLER tự chạy huấn luyện theo LeCaRDv2; LEAD tự chạy trên dữ liệu tổng hợp công bố. So sánh này đánh giá các pipeline với dữ liệu huấn luyện riêng, không tách riêng ảnh hưởng của kiến trúc. Thí nghiệm cùng dữ liệu train, nếu thực hiện, phải có bảng riêng.

SHA-256 của `json.dumps(split, sort_keys=True, separators=(",", ":"))` mã hóa UTF-8:

```text
c09e8fdde525267713948eabecbe90e59e3e28f42448846856b6c354bee9d289
```

## Đầu vào và tập ứng viên

| Thành phần | Quy tắc |
|---|---|
| Query | Trường `q` |
| Candidate | Trường `ajjbqk` |
| Easy, kết quả chính | Mọi ID có nhãn trong `label_top30_dict.json` và có file dữ liệu |
| Hard, phân tích bổ sung | Mọi file candidate raw của query; nhãn thiếu được quy ước gain 0 |
| Candidate ngoài `combined_top100` | Giữ nếu có nhãn và file dữ liệu |
| Nội dung trùng | Giữ các ID riêng biệt; bao gồm `50009` và `50011` |
| Nhãn | Giữ nguyên giá trị; chỉ gán 0 cho nhãn thiếu khi chạy hard |

Danh sách ID và hash nhãn theo query được khóa trong [lecard_candidate_pools.json](../splits/lecard_candidate_pools.json). Bản raw công bố đã kiểm tra có 107 query, 10.718 cặp và 9.088 tài liệu nguồn phân biệt theo `writId`, sau đó `ajId`, hoặc candidate ID nếu thiếu hai trường này.

Dev16 có 483 cặp easy và 1.603 cặp hard. Query `5187` có 33/103 candidate tương ứng. Không cắt easy về 30 hoặc hard về 100. Hard bao gồm cả candidate có nhãn ngoài `combined_top100`; quy ước nhãn 0 cho phần chưa đánh giá không chứng minh chúng thật sự không liên quan.

Bước chuẩn bị dữ liệu phải kiểm tra file tồn tại và báo các ID thiếu. Evaluator kiểm tra ranking bằng toàn bộ ID trong file nhãn được truyền vào; không kiểm tra raw text. Nếu cần loại candidate thiếu file, cập nhật pool dùng chung trước khi chạy các phương pháp.

Metadata của mỗi phương pháp phải ghi tokenizer, tiền xử lý, giới hạn token, cách chia đoạn, checkpoint và môi trường chạy. `q`/`ajjbqk` là lựa chọn đầu vào của nhóm; mapping sang trường dữ liệu đã xử lý của tác giả chưa được xác nhận.

KELLER được phép phân rã thành sub-facts, LEAD được phép tokenize/chia đoạn riêng, nhưng đầu vào gốc của bảng chung vẫn là `q`/`ajjbqk`. Cần xác nhận nguồn của các file cache đã xử lý; cache từ `qw`, `q_short` hoặc trường bổ sung phải được chuẩn hóa hoặc báo thành thí nghiệm khác. Không dùng nhãn liên quan test để sinh đầu vào.

## Ranking

```csv
query_id,candidate_id,rank,score
```

- Một dòng cho mỗi cặp query–candidate, không trùng ID.
- Rank liên tiếp từ 1 trong từng query.
- Score hữu hạn, sắp giảm dần; hòa điểm theo candidate ID số tăng dần.
- Ranking phải chứa đủ query của split được chọn và đúng candidate pool.

## Độ đo

```text
DCG@k  = sum(rel_i / log2(i + 1)), i = 1..min(k, số candidate)
IDCG@k = DCG@k của thứ tự nhãn giảm dần trên cùng candidate pool
NDCG@k = DCG@k / IDCG@k; trả 0 khi IDCG = 0
```

Báo cáo NDCG@10, @20, @30 với gain bằng nhãn trực tiếp. Tính từng query rồi lấy macro mean.

P@5, P@10 và AP dùng nhãn 3 là liên quan. Precision có mẫu số cố định 5 hoặc 10. AP dùng toàn bộ ranking, chia tổng precision tại các hạng liên quan cho số candidate nhãn 3. MAP là trung bình AP; query không có nhãn 3 nhận AP = 0 và vẫn thuộc mẫu số. Báo danh sách query không có nhãn 3. Chọn NDCG@10 trên easy dev làm chỉ số chính khi chọn cấu hình chung.

Nhánh NDCG của [LeCaRD `metrics.py`](https://github.com/myx666/LeCaRD/blob/main/metrics.py#L114-L130) chỉ gán gain cho 30 khóa nhãn đầu, trong khi IDCG dùng toàn bộ nhãn. Với ranking CaseEncoder của `5187`, cách đó cho @10 `0,2464`, còn giao thức nhóm cho `0,9234`.

[KELLER `Metrics.py`](https://github.com/ChenlongDeng/KELLER/blob/main/tools/Metrics.py) dùng gain `2**(label-1)` khi label >= 1, tức `[0,1,2,4]`, và cho phép nhãn 2 là liên quan nếu query không có nhãn 3. Bảng chung dùng gain `[0,1,2,3]`, không đổi ngưỡng MAP/precision theo query. Vì vậy, luôn chấm lại ranking bằng evaluator chung thay vì ghép các metric từ repo tác giả.

## Chọn cấu hình

Dùng dev để chọn siêu tham số; cố định checkpoint, tokenizer, candidate pool và cách xử lý văn bản trước khi chạy test. Không dùng lựa chọn `--q test` của script tác giả thay cho 27 query test của nhóm.

Yêu cầu đã được Kiên xác nhận: tự chạy huấn luyện theo paper, được dùng backbone pretrained. Không coi việc tải checkpoint retrieval hoàn chỉnh là đã tự train; không yêu cầu tự huấn luyện lại LLM dùng để sinh dữ liệu nếu đó không phải giai đoạn huấn luyện retriever trong paper. Ghi nguồn cache, backbone, dữ liệu và mọi điều chỉnh về epoch, batch size, độ dài, precision.

Tách hai bảng: tái hiện từng paper có ghi điều chỉnh, và so sánh theo giao thức chung. Chỉ chạy/chấm toàn bộ LeCaRD cho bảng paper sau khi đã khóa cấu hình của bảng chung; không dùng kết quả có chứa test để chọn lại model.

## Kho thống kê BM25 và rò rỉ dữ liệu

Benchmark dùng `--corpus train`. Fit `N`, document frequency và độ dài trung bình trên trường `ajjbqk` của các ứng viên raw gắn với 64 query train, mỗi tài liệu nguồn một lần. Chọn `k1`, `b` trên easy Dev16 và dùng nguyên thống kê cùng tham số đã chọn để xếp hạng Test27. Cả easy và hard dùng cùng thống kê. Bước fit chỉ dùng văn bản ứng viên.

Split được khóa theo query ID. Một tài liệu nguồn có thể được tham chiếu từ cả train và test. Kiểm tra dữ liệu raw ghi nhận 412 tài liệu nguồn xuất hiện ở cả hai tập ứng viên. Các tài liệu này được giữ khi chúng thuộc kho ứng viên Train64. Lượt chạy cũ với `--corpus known` dùng kho ứng viên của cả 107 query và được lưu riêng.

Kiểm tra trùng giữa dữ liệu train KELLER/LEAD và query LeCaRD; ghi riêng việc candidate xuất hiện trong corpus huấn luyện. Nếu nhóm chọn giao thức tài liệu chưa từng được tiếp cận, phải đối chiếu ID nguồn, nội dung và bản biến đổi rồi lọc trước khi train cho cả ba phương pháp. Không tự thay split hiện tại để né các query đã xem.

## Chạy evaluator

Yêu cầu Python 3.10+, chỉ dùng thư viện chuẩn. Chạy từ thư mục gốc:

```powershell
python scripts/evaluate.py --run-dir result/bm25/train64/dev16/easy --manifest splits/lecard_candidate_pools.json
python scripts/evaluate.py --run-dir result/bm25/train64/test27/easy --subset test --manifest splits/lecard_candidate_pools.json
python -B -m unittest discover -s tests -v
```

`--run-dir` chứa `ranking.csv`. Luôn chỉ rõ thư mục để chấm đúng lượt Train64. Mặc định evaluator đọc nhãn tại `data/LeCaRD/label/label_top30_dict.json` và đối chiếu các trường tham chiếu từ `metrics.csv` hoặc `metadata.json` khi có. Dùng `--manifest splits/lecard_candidate_pools.json` để kiểm tra pool và hash nhãn. Hard yêu cầu manifest để xác định tập ứng viên.

Dùng `--labels`, `--split`, `--subset` cho bộ dữ liệu khác. Nhãn dev16 chỉ đủ để chấm dev16. `--output-dir <thư_mục_mới>` xuất `per_query.csv` và `summary.json`; thư mục đã tồn tại sẽ bị từ chối. Hướng dẫn BM25 và chuyển score model nằm trong [bm25.md](bm25.md).
