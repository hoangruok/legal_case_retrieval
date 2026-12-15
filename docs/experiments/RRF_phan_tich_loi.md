# Phân tích lỗi RRF trên Test27 easy

Tài liệu này xem xét vì sao ranking ghép thắng hoặc thua KELLER ở từng query. Cấu hình và kết quả tổng nằm trong [tài liệu RRF](../rrf.md).

## Phạm vi

- Năm query được chọn sau khi đã xem kết quả Test27, nên không đại diện cho toàn tập và không được dùng để chỉnh cấu hình.
  - `1355`, `28`, `4852`: ba query dòng chính kém KELLER nhiều nhất.
  - `25`: BM25 và LEAD tốt hơn KELLER.
  - `3862`: BM25 xếp sai ở hạng 1, nhưng ranking ghép vẫn tốt.
  - Bốn query `1355`, `4852`, `25` và `3862` cũng là bốn ví dụ trong bản phân tích đầu của Nam.
- Viết tắt:
  - **RRF-LK**: dòng chính, RRF LEAD+KELLER với trọng số LEAD 0,5 · KELLER 0,5 chọn trên Dev16.
  - **RRF-BK**: RRF BM25+KELLER, α = 0,25.
- Số lần xuất hiện của từ là số lần chuỗi xuất hiện trong trường `q` hoặc `ajjbqk`, không phải số token Jieba.
- Cache sub-fact của KELLER không có trên máy. Vì vậy không kiểm tra được KELLER đã tách những sub-fact nào; mọi nhận xét về KELLER chỉ dựa trên thứ hạng.
- Phần **Quan sát** là số liệu đọc trực tiếp từ ranking và văn bản. Phần **Giả thuyết** là cách giải thích chưa được kiểm chứng.

## Cơ chế chung: RRF phạt bất đồng giữa các run

Đây là tính chất của công thức, không phải giả thuyết. Với hai run cùng trọng số 0,5 và k = 60:

| Hạng ở hai run | Điểm RRF |
|---|---:|
| 1 và 7 | 0,5/61 + 0,5/67 = 0,01566 |
| 2 và 8 | 0,5/62 + 0,5/68 = 0,01542 |
| 1 và 31 | 0,5/61 + 0,5/91 = 0,01369 |

Candidate được một run xếp hạng 1 nhưng run kia xếp gần cuối sẽ đứng sau những candidate mà cả hai run cùng xếp trong top 10. RRF có lợi khi hai run sai ở những candidate khác nhau, và có hại khi một run đẩy candidate đúng xuống cuối danh sách.

Trên 27 query Test27, hiệu NDCG@10 (LEAD − KELLER) và hiệu (RRF-LK − KELLER) có hệ số tương quan Pearson 0,885. Cả 8 query RRF-LK kém KELLER đều là query LEAD kém KELLER. Đây là quan sát sau khi xem test, trên 27 query.

## Query `1355`: lừa đảo (诈骗罪)

Query dài 292 ký tự: một nhân viên đã nghỉ hưu của phân cục đường sắt Thành Đô cũ dùng con dấu đã hết hiệu lực để thu tiền thuê bốn cửa hàng (商铺), tổng 132.300 nhân dân tệ. Pool có 32 candidate, trong đó 2 candidate nhãn 3.

| | BM25 | LEAD | KELLER | RRF-LK | RRF-BK |
|---|---:|---:|---:|---:|---:|
| NDCG@10 | 0,3482 | 0,2619 | 0,6508 | 0,3295 | 0,5099 |
| Hạng `50004` (nhãn 3) | 31 | 31 | 1 | 15 | 4 |
| Hạng `50005` (nhãn 3) | 32 | 22 | 20 | 24 | 26 |

**Quan sát**

- `50004` là vụ cán bộ quản lý đất đai cấp xã lừa lấy giấy phép. Văn bản không có các chuỗi `商铺`, `租金`, `成都`, `铁路`. BM25 cho candidate này 124,84 điểm, hạng 31.
- BM25 xếp hạng 1 `13524` (nhãn 1, 248,22 điểm): vụ lạm quyền khi xây lại nhà ở, có `商铺` 16 lần và `租金` 70 lần.
- LEAD và RRF-LK cùng xếp hạng 1 `32096` (nhãn 0): một cán bộ phân cục đường sắt Thượng Hải liên quan việc cho thuê, có `铁路` 37 lần và `租金` 44 lần.
- Trong RRF-LK, `32096` có hạng LEAD 1 và KELLER 7, điểm 0,01566; `50004` có hạng LEAD 31 và KELLER 1, điểm 0,01369, nên rơi xuống hạng 15.
- RRF-BK xếp `50004` ở hạng 4: BM25 cũng xếp candidate này hạng 31 nhưng chỉ có trọng số 0,25 (điểm 0,25/91 + 0,75/61 = 0,01504), và LEAD không tham gia bản ghép này.

**Giả thuyết**

- BM25 và LEAD cùng bị kéo về bối cảnh "đường sắt, cho thuê, tiền thuê" thay vì hành vi lừa đảo bằng giấy tờ không còn hiệu lực. Với BM25, số lần trùng từ ở trên phù hợp với giả thuyết này; với LEAD, đây mới là suy đoán từ top 1.

## Query `28`: gây rối trật tự (寻衅滋事罪)

Query dài 660 ký tự: tranh chấp tiền giới thiệu trong một dự án bất động sản dẫn đến việc bị cáo đánh nạn nhân, rồi ép nạn nhân viết giấy nhận nợ ba mươi triệu nhân dân tệ. Pool có 30 candidate, 1 candidate nhãn 3 và 3 candidate nhãn 2.

| | BM25 | LEAD | KELLER | RRF-LK | RRF-BK |
|---|---:|---:|---:|---:|---:|
| NDCG@10 | 0,4417 | 0,1641 | 1,0000 | 0,7612 | 0,9689 |
| Hạng `31409` (nhãn 3) | 3 | 6 | 1 | 1 | 1 |

**Quan sát**

- Mọi phương pháp ghép đều giữ `31409` ở hạng 1. RRF-LK mất điểm ở các hạng sau: KELLER xếp hai candidate nhãn 2 `25670` và `31302` ở hạng 2 và 3; RRF-LK đặt `39988` (nhãn 0) ở hạng 2 và `11129` (nhãn 0) ở hạng 4.
- Top 3 của LEAD là `9315`, `11129`, `39988`, đều nhãn 0. Đó là các vụ nhận hối lộ khi thu hồi đất hoặc lừa đảo liên quan quyền sử dụng đất và dự án. Văn bản của cả ba không có chuỗi `殴打` (đánh người).
- `31409` (nhãn 3) là vụ tụ tập đánh nhau và cưỡng đoạt tài sản, có `殴打` 22 lần và `敲诈` 46 lần. `25670` (nhãn 2) có `殴打` 36 lần.

**Giả thuyết**

LEAD dựa nhiều vào bối cảnh kinh tế của query (dự án, bất động sản, khoản nợ) hơn là hành vi bạo lực quyết định tội danh. Cần thêm ví dụ để kiểm tra; một query chỉ là một quan sát.

## Query `4852`: cố ý hủy hoại tài sản (故意毁坏财物罪)

Query dài 445 ký tự: đất nhận khoán từ năm 1985, đổi đất năm 1989, trên đất trồng cây sơn trà (枇杷); năm 2015 tổ trưởng cưa 27 cây, trị giá 17.442 nhân dân tệ. Pool có 30 candidate, 2 candidate nhãn 3.

| | BM25 | LEAD | KELLER | RRF-LK | RRF-BK |
|---|---:|---:|---:|---:|---:|
| NDCG@10 | 0,3398 | 0,4381 | 0,9126 | 0,7084 | 0,8458 |
| Hạng `36079` (nhãn 3) | 4 | 1 | 2 | 1 | 1 |
| Hạng `42598` (nhãn 3) | 16 | 15 | 1 | 5 | 2 |

**Quan sát**

- BM25 xếp hạng 1 `22249` (nhãn 0, 389,54 điểm): vụ xưởng gạch trái phép trên đất thuê, có `小组` 51 lần, `村民` 130 lần và `砖厂` 25 lần, nhưng không có `果树` hay `锯`.
- `42598` (nhãn 3): dân làng chặt cây ăn quả trên đất tranh chấp, có `果树` 121 lần và `锯断` 5 lần, nhưng chỉ được 297,96 điểm BM25 (hạng 16). Query chỉ có `果树` một lần.
- Trong RRF-LK, `42598` có hạng LEAD 15 và KELLER 1, nên đứng thứ 5, sau hai candidate nhãn 0 `3830` và `22249` mà LEAD xếp hạng 3 và 2.

**Giả thuyết**

- Với BM25, các từ về tổ chức thôn xóm (`小组`, `村民`) khớp nhiều với query và lấn át từ chỉ hành vi (`锯`, `果树`). Số lần trùng từ ở trên phù hợp với giả thuyết này, nhưng chưa tính đóng góp từng từ vào điểm BM25.
- Lý do LEAD xếp `42598` ở hạng 15 chưa xác định được từ dữ liệu hiện có.

## Query `25`: nhận hối lộ của người không phải công chức (非国家工作人员受贿罪)

Query dài 196 ký tự: bí thư chi bộ một tổ dân phố nhận 339.000 nhân dân tệ trong quá trình giải tỏa và tái định cư (拆迁还建). Pool có 30 candidate, trong đó 25 candidate nhãn 3, 4 nhãn 2 và 1 nhãn 1.

| | BM25 | LEAD | KELLER | RRF-LK | RRF-BK |
|---|---:|---:|---:|---:|---:|
| NDCG@10 | 1,0000 | 1,0000 | 0,8950 | 0,9567 | 0,9221 |

**Quan sát**

- 25 trên 30 candidate có nhãn 3, nên chỉ cần tránh 5 candidate còn lại trong top 10 là đạt NDCG@10 bằng 1.
- KELLER xếp hạng 1 `18580` (nhãn 2) và có `13034` (nhãn 2) trong top 5.
- BM25 xếp hạng 1 `36294` (nhãn 3), vụ tham ô trong giải tỏa.
- RRF-LK xếp hạng 1 `21836` (nhãn 3): LEAD xếp candidate này hạng 1, BM25 xếp hạng 29.

**Giả thuyết**

Bản phân tích đầu giải thích điểm cao của BM25 bằng việc khớp chức danh. Dữ liệu hiện có không đủ ủng hộ cách giải thích đó: query chỉ có `书记` một lần, và tỷ lệ candidate liên quan cao đã đủ để top 10 của BM25 toàn nhãn 3. Query này cho thấy giới hạn của NDCG@10 khi gần như cả pool đều liên quan, hơn là một ưu thế của BM25.

## Query `3862`: giam giữ trái phép và cướp tài sản (非法拘禁罪, 抢劫罪)

Query dài 655 ký tự: nghi bị lừa qua quán bar (酒托), nạn nhân bị đánh, bị ép giao thẻ ngân hàng và bị rút 2.400 nhân dân tệ; địa danh Duy Phường và Thanh Đảo. Pool có 30 candidate, 5 candidate nhãn 3.

| | BM25 | LEAD | KELLER | RRF-LK | RRF-BK |
|---|---:|---:|---:|---:|---:|
| NDCG@10 | 0,5771 | 0,7836 | 0,9438 | 0,9084 | 0,9800 |
| Hạng `6310` (nhãn 3) | 4 | 1 | 1 | 1 | 1 |

**Quan sát**

- BM25 xếp hạng 1 `21690` (nhãn 0, 519,64 điểm): vụ trộm xe. Văn bản có họ `姜` 46 lần, `周` 34 lần, `青岛` 41 lần và `盗窃` 95 lần, nhưng không có `非法拘禁` hay `抢劫`. Query có `姜` 16 lần và `周` 18 lần.
- `6310` (nhãn 3, BM25 410,47 điểm, hạng 4) có `非法拘禁` 33 lần, `抢劫` 25 lần, `银行卡` 147 lần.
- LEAD và KELLER cùng xếp `6310` hạng 1. Mọi bản ghép đều giữ `6310` ở hạng 1, và RRF-BK đạt NDCG@10 cao hơn KELLER.

**Giả thuyết**

BM25 bị kéo bởi họ người và địa danh trùng với query, vì repo không dùng stopword và không chuẩn hóa tên riêng. Khi hai run neural cùng xếp đúng candidate nhãn 3, lỗi của BM25 không đủ để kéo candidate đó xuống.

## Tổng hợp

- Ba query `1355`, `28`, `4852` chiếm −0,764 trong tổng −1,094 phần NDCG@10 mà RRF-LK kém KELLER trên Test27.
- Ở cả ba query, LEAD có NDCG@10 thấp và RRF-LK kéo candidate đúng của KELLER xuống theo đúng cơ chế đã nêu ở trên. Bản ghép không có LEAD (RRF-BK) mất ít hơn RRF-LK so với KELLER ở cả ba query. Trên Dev16, LEAD đạt 0,8744 so với 0,7953 trên Test27, nên trọng số 0,5 chọn trên Dev16 có thể đã đánh giá LEAD quá cao. Đây là giả thuyết; 16 query không đủ để chọn trọng số ổn định hơn.
- Ở `3862`, các run neural cùng đúng nên lỗi của BM25 bị lấn át. Ở `25`, điểm cao của BM25 chủ yếu phản ánh tỷ lệ candidate liên quan.

## Có thể kiểm tra thêm

- Xem sub-fact KELLER của `1355` và `4852` nếu Hoàng gửi được cache; khi đó mới nói được vì sao KELLER xếp đúng.
- Tính đóng góp từng từ vào điểm BM25 cho `4852` và `3862`, thay cho số lần xuất hiện chuỗi.
- Chạy cùng phân tích trên Dev16 để xem quan hệ giữa lỗi của LEAD và lỗi của RRF-LK có lặp lại không; Dev16 đã dùng để chọn trọng số nên chỉ có giá trị mô tả.
