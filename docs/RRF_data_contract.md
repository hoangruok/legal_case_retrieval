# Hợp đồng dữ liệu kết quả xếp hạng (Data Contract) cho nhánh RRF

Tài liệu này đồng bộ hoàn toàn với [`docs/evaluation_protocol.md`](evaluation_protocol.md) của nhóm để nhánh **D (RRF và Demo)** đọc trực tiếp kết quả từ **A (BM25)**, **B (KELLER)** và **C (LEAD)** mà không cần sửa đổi mã nguồn của các thành viên khác.

## 1. Split và Candidate Pool chuẩn

* Split khóa cố định: [`splits/lecard_split_seed42.json`](../splits/lecard_split_seed42.json) (`dev`: **16** query; `test`: **27** query).
* Candidate pool khóa cố định: [`splits/lecard_candidate_pools.json`](../splits/lecard_candidate_pools.json) (`dev16`: **483** cặp easy / **1.603** cặp hard; `test27`: **812** cặp easy). Không cắt cứng về 30 hay 100 candidate.
* Quy tắc hòa điểm (*tie-break*): `candidate_id` **số nguyên tăng dần** (`2 < 10`), khớp 100% với `scripts/evaluate.py`.

## 2. Các định dạng đầu vào được `src/rrf/schema.py` hỗ trợ tự động

### Định dạng 1: CSV 4 cột (chuẩn BM25 và `scripts/convert_ranking.py`)
```csv
query_id,candidate_id,rank,score
5156,38633,1,264.06824017031965
```

### Định dạng 2: CSV 3 cột (chuẩn `results/KELLER/*_scores_step80.csv`)
```csv
query_id,candidate_id,score
5156,38633,0.980007529258728
```
Adapter tự kiểm tra tính hữu hạn của `score`, kiểm tra trùng cặp `(query_id, candidate_id)` và sắp xếp theo `(-score, int(candidate_id))` để sinh `rank`.

### Định dạng 3: JSON (chuẩn LEAD)
Hỗ trợ cả `{ "qid": ["cid1", "cid2", ...] }` và `{ "qid": {"cid1": 0.91, "cid2": 0.85} }`.

## 3. Đầu ra của RRF & Chấm điểm chính thức

`scripts/run_rrf_eval.py` xuất `ranking.csv` (4 cột full precision) + `metadata.json` vào `results/rrf/<exp>/<split>/<mode>/`, cho phép chấm kiểm chứng trực tiếp bằng evaluator chính thức của Thành viên A:

```powershell
python scripts/evaluate.py `
  --run-dir results/rrf/bm25_keller/dev16/easy `
  --subset dev `
  --manifest splits/lecard_candidate_pools.json
```
