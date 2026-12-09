# Hợp đồng dữ liệu kết quả xếp hạng (Data Contract) cho nhóm

Tài liệu này thống nhất định dạng đầu ra của các nhánh **A (BM25)**, **B (CaseEncoder)** và **C (LEAD)** để nhánh **D (RRF và đánh giá)** ghép hạng và chấm điểm chính xác trên cùng giao thức.

## 1. Tập truy vấn chuẩn

Tất cả thí nghiệm so sánh chung phải xuất kết quả theo danh sách ID trong [`splits/lecard_split_seed42.json`](../splits/lecard_split_seed42.json):
- `dev`: **16** query (dùng chọn trọng số RRF $\alpha \in \{0.25, 0.50, 0.75\}$).
- `test`: **27** query (dùng báo cáo kết quả cuối cùng, tuyệt đối không chọn lại tham số trên tập này).

## 2. Định dạng file được hỗ trợ

Adapter tại `src/rrf/schema.py` hỗ trợ tự động cả hai định dạng:

### Cách 1: CSV chuẩn (khuyến nghị)
```csv
query_id,candidate_id,rank,score
5156,4348,1,0.94720584
5156,31607,2,0.93979990
```
- `rank` đánh số từ `1` tăng dần liên tục cho từng `query_id`.
- `score` là tùy chọn (có thể để trống nếu chỉ xuất thứ hạng).

### Cách 2: JSON (tương thích `lecard-evaluation.ipynb` của nhánh LEAD)
```json
{
  "5156": ["4348", "31607", "18097"],
  "3805": ["1201", "9921", "4450"]
}
```
- Danh sách `candidate_id` phải được sắp xếp theo thứ tự giảm dần mức độ liên quan (vị trí đầu tiên là hạng `1`).

## 3. Ràng buộc bắt buộc trước khi gửi cho D
1. **Kiểu ID**: `query_id` và `candidate_id` không rỗng; không trùng `candidate_id` trong cùng một `query_id`.
2. **Tập ứng viên**: Nêu rõ file xuất theo **30 ứng viên có nhãn** (`easy`) hay **100 ứng viên toàn pool** (`hard`). Khi chạy RRF, hai mô hình thành phần nên xuất trên cùng tập ứng viên (nếu lệch 30 vs 100, `fusion.py` sẽ tự động lấy phần giao trước khi tính hạng).
3. **Kiểm tra nhanh trước khi tạo PR**:
```bash
python -c "from pathlib import Path; from src.rrf.schema import load_rankings, load_split_ids, validate_rankings; r = load_rankings(Path('PATH_TO_FILE')); q = load_split_ids(Path('splits/lecard_split_seed42.json'), 'dev'); validate_rankings(r, q); print('OK:', len(r))"
```
