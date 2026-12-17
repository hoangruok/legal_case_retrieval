# RRF cho BM25, LEAD và KELLER

Phần này ghép ranking đã lưu của ba phương pháp gốc bằng Reciprocal Rank Fusion (RRF). Không train thêm mô hình và không tính lại score của LEAD hay KELLER. Ranking ghép được chấm bằng `scripts/evaluate.py` theo [giao thức chung](evaluation_protocol.md), với cùng split, pool và nhãn.

## Nguồn gốc

Nam làm bản đầu trên nhánh `feat/rrf`:

- `a5ce7b0` (9/12/2026): RRF hai nguồn BM25+KELLER, lưới α ∈ {0,25; 0,5; 0,75}.
- `3c2c12d` (15/12/2026): thêm lưới α mở rộng, Score Fusion, kiểm định hoán vị và demo.

`scripts/rrf.py` được viết lại từ đầu trên nền `main` ngày 15/12/2026, rồi gộp với bản của Nam vào `main` qua PR #24 và #26. Ngày 17/12/2026, repo chỉ giữ một bản cài RRF là `scripts/rrf.py`. Mã cũ của Nam được gỡ khỏi `main`: `src/rrf/`, `scripts/run_rrf_eval.py`, `scripts/run_multi_rrf.py`, `scripts/build_demo.py`, `scripts/generate_report_figures.py`, bốn file test đi kèm, demo HTML trong `demo/` và `docs/RRF_data_contract.md`. Xem lại mã này tại commit `2a58cea`.

Đặc điểm của `scripts/rrf.py`:

- Chỉ dùng thư viện chuẩn và evaluator chung; test trong `tests/test_rrf.py`; chạy bằng `python -m scripts.rrf`.
- Pool của từng run phải khớp đúng manifest; không tự lấy giao khi pool lệch.
- `selection.json` lưu hash của split, manifest, nhãn và ranking đầu vào. Test27 chỉ đọc file selection đã khóa từ Dev16.
- Mọi output ghi ở mode `"x"`, nên không ghi đè kết quả cũ.

Mã này tái tạo đúng thứ tự các ranking RRF do mã cũ tạo cho BM25+KELLER (ba giá trị α × Dev16/Test27; chênh lệch score không quá 3,47e-18), LEAD+KELLER, và BM25+LEAD α = 0,05 ở cả easy và hard. P-value của RRF α=0,25 so với KELLER cũng khớp (0,3915).

### Bố cục `results/rrf/`

- Tạo bằng `scripts/rrf.py`: `bm25_keller_equal`, `bm25_keller_wide`, `bm25_lead_equal`, `bm25_lead_keller_equal`, `significance`. Mỗi thí nghiệm có `dev16/`, `test27/`, và `selection/` nếu có chọn trọng số.
- Tạo bằng mã cũ của Nam: `lead_keller`, `bm25_keller`, `bm25_lead`, `bm25_lead_hard`, `bm25_lead_keller`, `bm25_keller_score`, `bm25_lead_score`. Ranking nằm ở `<split>/easy/` (hoặc `<split>/hard/`), trọng số chọn ở `dev16/selection.json`, các lượt thử ở `<split>/runs/alpha_*/`.
- Score Fusion (`*_score`) và bản RRF ba mô hình ép BM25 > 0 (`bm25_lead_keller`, 0,1/0,3/0,6) không còn mã trong `main`; số liệu của chúng chỉ để tham chiếu trong báo cáo của Nam.

## Công thức

Với query `q`, candidate `d`, run `m` có trọng số `w_m` và hạng `rank_m(q, d)`:

```text
score(q, d) = Σ_m w_m / (60 + rank_m(q, d))
```

- `k = 60` cố định, không chọn trên dev.
- Hạng lấy từ `ranking.csv` đã lưu; RRF không dùng score gốc của từng phương pháp.
- Run có trọng số 0 không được cộng. Tổng dùng `math.fsum`, nên các cặp (trọng số, hạng) giống nhau cho điểm bằng nhau tuyệt đối dù thứ tự cộng khác nhau.
- Khi hòa điểm, candidate ID số nhỏ hơn đứng trước, như mọi ranking khác trong repo.

## Kiểm tra đầu vào

Mỗi run truyền vào bằng `--run TÊN=THƯ_MỤC`. Thư mục phải có `ranking.csv` và `metadata.json`. Lệnh dừng với lỗi nếu:

- `split_sha256`, `subset`, `evaluation_mode` hoặc danh sách query trong metadata khác split đang dùng;
- tập candidate của một query thiếu hoặc thừa so với pool trong manifest;
- cột `rank` khác thứ hạng tính lại từ cột `score`;
- khi dùng `--selection`: tên và thứ tự run, chế độ, split hoặc manifest khác lúc chọn; selection không đến từ dev; trên Dev16, hash ranking đầu vào khác hash đã lưu.

## Cấu hình

| Thí nghiệm | Run | Trọng số | Vai trò |
|---|---|---|---|
| `lead_keller` | LEAD, KELLER | LEAD ∈ {0,25; 0,5; 0,75}, KELLER = 1 − LEAD, chọn trên Dev16 | Dòng chính |
| `bm25_lead_keller_equal` | BM25, LEAD, KELLER | Bằng nhau | Tham chiếu |
| `bm25_lead_equal`, `bm25_keller_equal` | BM25 với từng mô hình neural | Bằng nhau | Tham chiếu |
| `bm25_keller` | BM25, KELLER | α ∈ {0,25; 0,5; 0,75}, chọn trên Dev16 | Lưới Nam khai báo trước |
| `bm25_keller_wide` | BM25, KELLER | α ∈ {0,05; 0,1; 0,15; 0,2; 0,25; 0,5; 0,75}, chọn trên Dev16 | Phân tích phụ |

Với BM25+KELLER, α là trọng số của BM25 và 1 − α là trọng số của KELLER.

Quy tắc chọn: NDCG@10 easy Dev16 cao nhất; hòa thì MAP cao hơn; vẫn hòa thì so bộ trọng số tăng dần theo thứ tự run. `grid.csv` lưu metric Dev16 của mọi cấu hình.

### Vì sao dòng chính không có BM25

Lúc đầu dòng chính dùng cả ba mô hình, với lưới gồm mọi bộ trọng số bội của 0,25 có tổng bằng 1, trừ ba bộ chỉ dùng một mô hình: 12 cấu hình. Kết quả trên Dev16:

| BM25 | LEAD | KELLER | NDCG@10 | MAP |
|---:|---:|---:|---:|---:|
| 0 | 0,25 | 0,75 | 0,9164 | 0,7468 |
| **0** | **0,5** | **0,5** | **0,9241** | 0,7408 |
| 0 | 0,75 | 0,25 | 0,9179 | 0,7200 |
| 0,25 | 0 | 0,75 | 0,8771 | 0,6281 |
| 0,25 | 0,25 | 0,5 | 0,8974 | 0,6615 |
| 0,25 | 0,5 | 0,25 | 0,8892 | 0,6477 |
| 0,25 | 0,75 | 0 | 0,8413 | 0,5896 |
| 0,5 | 0 | 0,5 | 0,8015 | 0,5459 |
| 0,5 | 0,25 | 0,25 | 0,8083 | 0,5649 |
| 0,5 | 0,5 | 0 | 0,7888 | 0,5520 |
| 0,75 | 0 | 0,25 | 0,7489 | 0,5182 |
| 0,75 | 0,25 | 0 | 0,7293 | 0,5292 |

- Bộ tốt nhất cho BM25 trọng số 0, và mọi bộ có BM25 đều thấp hơn mọi bộ không có BM25 trên Dev16.
- Vì vậy dòng chính bỏ BM25 và chọn lại trên lưới LEAD/KELLER, tức ba dòng đầu của bảng. Bộ được chọn vẫn là LEAD 0,5 · KELLER 0,5 (`results/rrf/lead_keller/dev16/selection.json`).
- Bộ này trùng trọng số bằng nhau, nên không giữ thêm bản LEAD+KELLER trọng số bằng nhau.
- Chênh lệch giữa ba cấu hình LEAD/KELLER (0,9164 – 0,9241) tương ứng vài query trong 16 query, nên lựa chọn giữa chúng không ổn định.

Repo không lưu lưới ba mô hình; chạy `tune` với ba run và `--grid-step 0.25` sẽ cho lại bảng trên.

### Thứ tự chọn cấu hình

| Ngày | Sự kiện |
|---|---|
| 9/12 | Nam khai báo lưới α {0,25; 0,5; 0,75} cho BM25+KELLER |
| 10/12 – 11/12 | Có mã KELLER, kết quả KELLER Test27 và BM25 Train64 Test27 |
| 13/12 | Có kết quả LEAD Test27 |
| 15/12 | Nam thêm lưới α mở rộng và Score Fusion trên `feat/rrf` |
| 15/12 | Chốt lưới ba mô hình bước 0,25, chọn trên Dev16 (BM25 nhận trọng số 0), rồi chạy ghép Test27 |
| 15/12 | Bỏ BM25 khỏi dòng chính, chọn lại trên lưới LEAD/KELLER; bỏ Score Fusion khỏi nhánh này |

- Lưới α mở rộng và lưới ba mô hình đều được đặt ra sau khi đã có Test27 của các phương pháp gốc. Quy tắc chọn chỉ dùng Dev16 và được khóa trước khi chạy ghép trên Test27, nhưng việc thiết kế lưới không hoàn toàn độc lập với những gì đã thấy.
- Quyết định bỏ BM25 được đưa ra sau khi bản ba mô hình đã chạy trên Test27, nhưng dựa vào trọng số chọn trên Dev16. Ranking LEAD+KELLER giống từng byte ranking ba mô hình trước đó, nên số Test27 không đổi.
- Chỉ cấu hình được chọn trên Dev16 mới được chạy trên Test27.

## Lệnh

Chạy từ thư mục gốc trong PowerShell. KELLER cần ranking chuẩn trước:

```powershell
$py = '.\.venv-bm25\Scripts\python.exe'
$manifest = 'splits/lecard_candidate_pools.json'
& $py -B -m scripts.convert_ranking --input results/KELLER/dev16_scores_step80.csv --method KELLER --checkpoint step80 --manifest $manifest --subset dev --mode easy --output-dir results/KELLER/dev16_easy_step80
& $py -B -m scripts.convert_ranking --input results/KELLER/test27_scores_step80.csv --method KELLER --checkpoint step80 --manifest $manifest --subset test --mode easy --output-dir results/KELLER/test27_easy_step80
```

Dòng chính: chọn trên Dev16, ghép Dev16 và Test27 bằng cùng selection, rồi chấm. `results/rrf/lead_keller/` hiện lưu bản do mã cũ tạo (cùng ranking, khác bố cục), nên khi chạy lại hãy đặt `$exp` và các `--output-dir` sang thư mục mới.

```powershell
$dev = @('--run', 'LEAD=results/LEAD/dev16_easy_epoch3', '--run', 'KELLER=results/KELLER/dev16_easy_step80')
$test = @('--run', 'LEAD=results/LEAD/test27_easy_epoch3', '--run', 'KELLER=results/KELLER/test27_easy_step80')
$exp = 'results/rrf/lead_keller'
& $py -B -m scripts.rrf tune @dev --grid-step 0.25 --output-dir "$exp/selection"
& $py -B -m scripts.rrf fuse @dev --subset dev --selection "$exp/selection/selection.json" --output-dir "$exp/dev16"
& $py -B -m scripts.rrf fuse @test --subset test --selection "$exp/selection/selection.json" --output-dir "$exp/test27"
& $py -B -m scripts.evaluate --run-dir "$exp/dev16" --subset dev --mode easy --manifest $manifest --output-dir results/evaluation/rrf_lead_keller_dev16_easy
& $py -B -m scripts.evaluate --run-dir "$exp/test27" --subset test --mode easy --manifest $manifest --output-dir results/evaluation/rrf_lead_keller_test27_easy
```

Các thí nghiệm khác dùng cùng mẫu, với các run tương ứng:

- Trọng số bằng nhau: bỏ `tune`, thay `--selection ...` bằng `--equal`.
- BM25+KELLER: `tune` với `--alphas 0.25 0.5 0.75`, hoặc lưới mở rộng `--alphas 0.05 0.1 0.15 0.2 0.25 0.5 0.75`.

Kiểm định cặp trên Test27 đọc `per_query.csv` của hai thư mục chấm:

```powershell
& $py -B -m scripts.rrf compare --a results/evaluation/rrf_lead_keller_test27_easy --b results/evaluation/keller_test27_easy_step80 --output results/rrf/significance/test27_lead_keller_vs_keller.json
```

Mặc định kiểm định NDCG@10 và AP với 10.000 lần lấy mẫu, seed 42.

## Kết quả Dev16 easy

| Thí nghiệm | Trọng số BM25 / LEAD / KELLER | NDCG@10 | NDCG@20 | NDCG@30 | MAP | P@5 | P@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| BM25 | — | 0,7114 | 0,7586 | 0,8437 | 0,5031 | 0,4000 | 0,3937 |
| LEAD | — | 0,8744 | 0,8819 | 0,9253 | 0,6331 | 0,5875 | 0,5312 |
| KELLER | — | 0,9091 | 0,9381 | 0,9629 | 0,7372 | 0,5875 | 0,5188 |
| **RRF LEAD+KELLER, chọn trên Dev16** | — / 0,5 / 0,5 | **0,9241** | 0,9420 | 0,9655 | 0,7408 | 0,6125 | 0,5500 |
| RRF ba mô hình, bằng nhau | 1 / 1 / 1 | 0,8639 | 0,8807 | 0,9206 | 0,6148 | 0,6000 | 0,5188 |
| RRF BM25+LEAD, bằng nhau | 1 / 1 / — | 0,7888 | 0,8324 | 0,8880 | 0,5520 | 0,5125 | 0,4750 |
| RRF BM25+KELLER, bằng nhau | 1 / — / 1 | 0,8015 | 0,8447 | 0,8911 | 0,5459 | 0,5000 | 0,5062 |
| RRF BM25+KELLER, α=0,25 | 0,25 / — / 0,75 | 0,8771 | 0,8979 | 0,9270 | 0,6281 | 0,5500 | 0,5375 |
| RRF BM25+KELLER, α=0,05 | 0,05 / — / 0,95 | 0,9093 | 0,9387 | 0,9631 | 0,7380 | 0,5875 | 0,5188 |

## Kết quả Test27 easy

| Thí nghiệm | NDCG@10 | NDCG@20 | NDCG@30 | MAP | P@5 | P@10 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0,7141 | 0,7721 | 0,8610 | 0,4238 | 0,3852 | 0,3630 |
| LEAD | 0,7953 | 0,8476 | 0,9010 | 0,5319 | 0,4815 | 0,4556 |
| KELLER | 0,8772 | 0,9161 | 0,9495 | 0,6164 | 0,4889 | 0,4667 |
| **RRF LEAD+KELLER, chọn trên Dev16** | 0,8535 | 0,8975 | 0,9337 | 0,5994 | **0,5333** | **0,4704** |
| RRF ba mô hình, bằng nhau | 0,8380 | 0,8820 | 0,9267 | 0,5750 | 0,5037 | 0,4556 |
| RRF BM25+LEAD, bằng nhau | 0,7812 | 0,8298 | 0,8972 | 0,5086 | 0,4667 | 0,4222 |
| RRF BM25+KELLER, bằng nhau | 0,8348 | 0,8805 | 0,9285 | 0,5593 | 0,4519 | 0,4333 |
| RRF BM25+KELLER, α=0,25 | 0,8705 | 0,9066 | 0,9431 | 0,5988 | 0,4741 | 0,4667 |
| RRF BM25+KELLER, α=0,05 | 0,8773 | 0,9144 | 0,9496 | 0,6167 | 0,4889 | 0,4667 |

- Dòng chính thấp hơn KELLER ở NDCG@10/20/30 và MAP, cao hơn ở P@5 và P@10. Dòng chính vượt KELLER trên Dev16 (0,9241 so với 0,9091) nhưng không giữ được thứ tự đó trên Test27.
- Không có bản RRF nào vượt KELLER rõ rệt trên Test27. Bản α=0,05 gần như trùng KELLER vì trọng số BM25 rất nhỏ.
- Trên Test27, dòng chính hơn KELLER ở 15 query, hòa 4 và kém 8 theo NDCG@10. Tổng phần kém (−1,094) lớn hơn tổng phần hơn (+0,457); ba query `1355`, `28` và `4852` chiếm −0,764.
- Ở cả ba query này LEAD có NDCG@10 thấp (0,2619; 0,1641; 0,4381), nên ghép LEAD và KELLER cùng trọng số kéo các candidate nhãn 3 mà KELLER xếp đầu xuống thấp hơn. [Phân tích lỗi](experiments/RRF_phan_tich_loi.md) xem xét các trường hợp này.

Nguồn: `results/evaluation/rrf_<thí nghiệm>_{dev16,test27}_easy/summary.json`. Mọi số trong mục này do evaluator chung tính lại; số BM25, LEAD và KELLER khớp các file chấm đã có.

## Kiểm định trên Test27

Kiểm định hoán vị dấu ghép cặp theo query, hai phía, có hiệu chỉnh +1; khoảng tin cậy 95% bootstrap percentile; 10.000 lần lấy mẫu, seed 42. Hiệu = A − B. Hơn/hòa/kém đếm theo từng query với ngưỡng 1e-12.

| A so với B | NDCG@10: hiệu [KTC 95%], p | Hơn/hòa/kém | AP: hiệu, p |
|---|---|---|---|
| Dòng chính – KELLER | −0,0236 [−0,0627; 0,0092], p = 0,225 | 15/4/8 | −0,0170, p = 0,605 |
| Dòng chính – LEAD | +0,0582 [0,0138; 0,1146], p = 0,019 | 16/4/7 | +0,0675, p = 0,046 |
| Dòng chính – BM25 | +0,1394 [0,0898; 0,1884], p = 0,0001 | 21/1/5 | +0,1756, p = 0,0003 |
| RRF BM25+KELLER α=0,25 – KELLER | −0,0067 [−0,0214; 0,0057], p = 0,392 | 14/5/8 | −0,0175, p = 0,373 |
| RRF BM25+KELLER α=0,25 – BM25 | +0,1564 [0,0975; 0,2194], p = 0,0001 | 21/1/5 | +0,1750, p = 0,0007 |

Cách đọc:

- Có 5 phép so sánh × 2 metric và chưa hiệu chỉnh đa so sánh. Các p-value là số liệu tham khảo.
- Với KELLER, p > 0,05 nghĩa là 27 query chưa đủ bằng chứng để nói hai phương pháp khác nhau; không có nghĩa là hai phương pháp ngang nhau.
- Hơn LEAD có p = 0,019 (NDCG@10) và 0,046 (AP). Với hiệu chỉnh Bonferroni cho 10 kiểm định, ngưỡng là 0,005, nên kết luận này không giữ được.
- Hơn BM25 có p ≤ 0,0007 và vẫn dưới ngưỡng Bonferroni.

Kết quả lưu trong `results/rrf/significance/`.

## Chi phí

| Phương pháp | Tham số học được | Phần cứng | Thời gian đã ghi |
|---|---|---|---|
| BM25 | 0 (`k1`, `b` chọn trên Dev16) | CPU Ryzen 7 7735HS | Fit Train64 138,372 giây; xếp hạng Test27 46,38 giây |
| LEAD | 252.566.016, theo Huy | 2 GPU T4 | Epoch 1: 6 giờ 04 phút 14 giây; khoảng 18 giờ cho 3 epoch, theo Huy |
| KELLER | 102.267.648, theo Hoàng | 2 GPU T4, FP16 | Train 10 epoch 8.999,64 giây; tính score Test27 211,73 giây trên T4 |
| RRF | 0 | CPU Ryzen 7 7735HS | 0,6 – 1,1 ms mỗi lượt ghép |

- Số tham số LEAD và KELLER do Huy và Hoàng gửi; nhóm chưa đếm lại từ checkpoint.
- Thời gian ghép chỉ tính bước cộng điểm và sắp xếp (`fusion_seconds` trong `metadata.json`), không tính đọc file. RRF cần ranking đã có của mọi phương pháp đầu vào, nên chi phí thực tế bao gồm chi phí chạy từng phương pháp.

## Demo

`scripts/rrf_demo.py` đọc ranking và kết quả chấm đã lưu, không chạy mô hình. Lý do: LEAD và KELLER cần checkpoint, GPU và cache sub-fact chỉ có trên Kaggle. Demo cho phép:

- chọn Test27 hoặc Dev16 và các phương pháp cần so; bảng đầu trang ghi trọng số và cách tạo của từng phương pháp;
- chọn hai phương pháp A và B, rồi lọc query theo nhóm: tất cả, năm ví dụ trong [phân tích lỗi](experiments/RRF_phan_tich_loi.md), hoặc A cao hơn / bằng / thấp hơn B theo NDCG@10 của từng query;
- xem metric từng query, bảng top 10 đặt cạnh nhau của các phương pháp kèm nhãn, và hạng của từng candidate ở BM25, LEAD và KELLER;
- xem khối "Đối chiếu nhanh": tối đa hai candidate nhãn cao và hai candidate nhãn 0–1 trong top 10, đặt cạnh nhau kèm hạng ở từng phương pháp;
- đọc toàn văn trường `ajjbqk` của mọi candidate nằm trong top 10 của ít nhất một phương pháp đang hiện, đặt cạnh văn bản query để tự kiểm chứng nhãn và thứ hạng.

Với cả 27 query Test27, demo hiện thêm bản dịch tiếng Việt của toàn văn query và của đoạn đầu mỗi candidate trong danh sách trên: tối đa 400 ký tự đầu, cắt ở dấu "。" (538 cặp query–candidate, đủ cho top 10 của cả bảy phương pháp). Dev16 chưa có bản dịch. Bản dịch là bản dịch máy làm sẵn, chỉ để tham khảo; văn bản gốc tiếng Trung vẫn là căn cứ. File bản dịch nằm ở `data/LeCaRD/vi/translations.json`, chứa nội dung dữ liệu nên không đưa lên Git. Thiếu file thì demo vẫn chạy, chỉ không có phần dịch.

Trong demo, dòng chính có tên "RRF LEAD+KELLER (chọn trọng số)"; bản RRF BM25+KELLER là bản α = 0,25 và bản RRF BM25+LEAD là bản α = 0,05. Mặc định demo hiện BM25, LEAD, KELLER và ba bản này (bản RRF ba mô hình trọng số đều tắt sẵn), rồi so dòng chính với KELLER. Bốn query 25, 3862, 1355 và 4852 có ghi chú phân tích lỗi của cặp BM25+KELLER; ghi chú chỉ hiện khi bật cặp này.

Văn bản query và cột nhãn chỉ hiện khi máy có `data/LeCaRD/query/query.json` và `data/LeCaRD/label/label_top30_dict.json`; thiếu dữ liệu raw thì demo vẫn chạy với ID, hạng và metric, và có thể nạp `query.json`, file nhãn và `translations.json` ở thanh bên trái. Cách cài và chạy nằm trong [demo.md](demo.md).

## Giới hạn

- Dev16 chỉ có 16 query; trọng số chọn trên đó có phương sai lớn, như dòng chính hơn KELLER trên Dev16 nhưng kém trên Test27.
- Test27 của từng phương pháp gốc đã được xem trước khi thiết kế lưới ghép (xem [thứ tự chọn cấu hình](#thứ-tự-chọn-cấu-hình)).
- KELLER chọn checkpoint trên validation LeCaRDv2, không trên Dev16; ba phương pháp dùng dữ liệu train khác nhau.
- Chưa làm chế độ hard, vì KELLER chưa có score cho pool hard. `scripts/rrf.py` đã nhận `--mode hard`.
- Các bản trọng số bằng nhau không chọn tham số, chỉ dùng để tham chiếu.
- `k = 60` lấy theo giá trị thường dùng cho RRF, không chọn trên dữ liệu.
