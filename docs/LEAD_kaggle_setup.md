# Huấn luyện và đánh giá LEAD trên Kaggle

Tài liệu này ghi lại quá trình chạy code LEAD gốc trên Kaggle với GPU Tesla T4 và Python 3.13: từ lần chạy thử, huấn luyện đầy đủ ba epoch, đến chọn checkpoint trên Dev16 và đánh giá trên Test27. Phần chạy thử bên dưới chỉ xác nhận pipeline hoạt động; kết quả đánh giá cuối được ghi ở phần "Kết quả sau ba epoch".

## Code và dữ liệu

- Clone `https://github.com/thunlp/LEAD.git` vào `/kaggle/working/LEAD`.
- Tải Lawformer đã tiền huấn luyện từ `thunlp/Lawformer` vào `/kaggle/working/Lawformer`.
- Tải hai file LEAD `_30` train và dev từ `JamesChengGao/LEAD` bằng `huggingface_hub` vào `/kaggle/working/LEAD_data`. File công bố có 98.060 mẫu train và 2.000 mẫu dev.
- Lấy 16 mẫu đầu của từng file để tạo `train_smoke_16.json` và `dev_smoke_16.json`. Hai file nhỏ này chỉ dùng để kiểm tra code.

## Điều chỉnh để chạy trên Kaggle

Cài `jsonlines`, `omegaconf` và `hydra-core`. Kaggle dùng Python 3.13 nên không cài được bản `tokenizers` cũ mà Transformers 4.40.2 yêu cầu. Transformers 4.57.3 cùng `huggingface-hub<1.0` đã cài thành công và import được `LongformerModel`. Sau khi cài, chạy script huấn luyện bằng một tiến trình `python` mới; khởi động lại toàn bộ phiên Kaggle có thể đưa các gói về bản mặc định.

Cần sửa hai chỗ trong bản LEAD đã clone trên Kaggle:

1. Trong `dpr/models/hf_models.py`, ở nhánh Transformers 4, đổi `from transformers import AdamW` thành `from torch.optim import AdamW`.
2. Trong `train_dense_encoder.py`, tại nhánh `else` dành cho một GPU của hàm `_calc_loss`, thêm `AJAY_per_question = local_AJAY` ngay sau `hard_negatives_per_question = local_hard_negatives_idxs`. Nếu thiếu dòng này, trainer báo `UnboundLocalError` trước lần cập nhật trọng số đầu tiên.

Các sửa đổi trên nằm trong bản LEAD clone ở Kaggle. Khi chuẩn bị lần huấn luyện đầy đủ, cần áp dụng lại chúng nếu dùng một phiên Kaggle mới.

## Lệnh đã chạy thành công

```bash
cd /kaggle/working/LEAD
CUDA_VISIBLE_DEVICES=0 python train_dense_encoder.py \
  fp16=False seed=42 train=biencoder_LCR \
  train.num_train_epochs=1 train.batch_size=2 train.dev_batch_size=2 \
  train.warmup_steps=0 train.gradient_accumulation_steps=1 \
  val_av_rank_start_epoch=2 encoder.sequence_length=64 \
  encoder.pretrained_model_cfg=/kaggle/working/Lawformer \
  train_datasets=[Law_data_train] \
  datasets.Law_data_train.file=/kaggle/working/LEAD_data/train_smoke_16.json \
  dev_datasets=[Law_data_dev] \
  datasets.Law_data_dev.file=/kaggle/working/LEAD_data/dev_smoke_16.json \
  output_dir=/kaggle/working/lead_smoke
```

Trainer hoàn thành 1 epoch gồm 8 lần cập nhật và lưu checkpoint tại `/kaggle/working/lead_smoke/dpr_biencoder.0`. Loss train trung bình là 0,756677; loss dev là 0,877054; số dự đoán đúng trong phép kiểm tra NLL trên dev là 14/16. Tập 16 mẫu và giới hạn 64 token quá nhỏ để dùng các số này so sánh chất lượng truy hồi.

Script gốc yêu cầu 8 GPU và dùng Apex khi bật FP16. Cấu hình huấn luyện toàn bộ dữ liệu đã kiểm tra thành công trên 2 GPU T4 bằng FP32; chi tiết được ghi ở phần dưới.

## Huấn luyện toàn bộ dữ liệu và đánh giá sơ bộ (2026-12-09)

### Huấn luyện

- Huấn luyện một epoch trên toàn bộ tập LEAD `_30`: 98.060 mẫu train và 2.000 mẫu dev.
- Cấu hình chạy được trên Kaggle: 2 GPU Tesla T4, batch size 4 mỗi GPU (global batch 8), sequence length 512, FP32.
- Thời gian epoch: 6 giờ 4 phút 14 giây.
- Checkpoint sau epoch đầu: `dpr_biencoder.0`, được lưu làm output notebook Kaggle.
- Validation log: NLL loss `0.006570`; correct prediction ratio `1997/2000` (`99.85%`). Đây là NLL validation với ứng viên trong batch, không phải retrieval accuracy trên LeCaRD.

### Đánh giá sơ bộ trên LeCaRD

- Đã tải candidate pools gốc của LeCaRD: 107 query folders, mỗi folder có 100 candidate JSON.
- Dùng checkpoint `dpr_biencoder.0` để xếp hạng candidate; đã chạy metric trên 20 query theo lựa chọn `--q test` của `LeCaRD/metrics.py` (mỗi query thứ 5 trong 100 query đầu).
- Kết quả easy: P@5 `0.530`, P@10 `0.490`, MAP `0.623794`, NDCG@10 `0.874484`, NDCG@20 `0.909254`, NDCG@30 `0.946909`.
- Kết quả hard: P@5 `0.490`, P@10 `0.460`, MAP `0.585112`, NDCG@10 `0.816862`, NDCG@20 `0.841184`, NDCG@30 `0.873037`.
- Đây là kết quả sơ bộ trên 20 query, không đại diện cho điểm benchmark đầy đủ. Easy bỏ qua 70 candidate chưa gán nhãn; hard tính chúng là không liên quan.
- Huy xác nhận 20 query gồm 11 train, 3 dev và 6 test theo split nhóm. Sáu query test là `3746`, `6909`, `3862`, `6700`, `6046`, `3`; kết quả tổng hợp của lượt này đã được xem.
- Theo Huy, lượt chạy dùng để kiểm tra pipeline và lấy điểm sơ bộ, không dùng để chọn checkpoint cuối hoặc chỉnh hyperparameter; không thể khẳng định điểm này hoàn toàn không ảnh hưởng quyết định train thêm. Cần ghi rõ khi báo cáo kết quả test.

### Trạng thái và giới hạn của lượt ngày 09/12

- Đây là trạng thái **tại ngày 09/12**: lúc đó mới huấn luyện một epoch và chưa đánh giá đủ 107 query. Các lượt huấn luyện, đánh giá tiếp theo được ghi ở phần cuối tài liệu.
- Các thay đổi tương thích dùng trong notebook đánh giá (PyTorch checkpoint loading và import AdamW) chỉ áp dụng trên bản code trong `/kaggle/working`; chưa thay đổi mã nguồn LEAD trong repository.
- Kết quả được tạo trong phiên Kaggle; checkpoint và ranking cần được giữ lại từ output notebook nếu muốn dùng lại.

### Thiết lập notebook đánh giá mới

Notebook đánh giá chạy trong môi trường mới, độc lập với notebook train. Cần bật GPU và thêm output notebook train làm Input để truy cập checkpoint `dpr_biencoder.0`, thư mục model Lawformer và mã nguồn/dữ liệu query, nhãn LEAD/LeCaRD. Candidate pools gốc không nằm trong các thư mục `encoded/.../candidates1` và `candidates2`: các file dạng `<ridx>_0` ở đó là embeddings đã tạo sẵn. Tải `candidates1.zip` và `candidates2.zip` từ [kho LeCaRD](https://github.com/myx666/LeCaRD/tree/main/data/candidates), rồi giải nén để có thư mục query chứa 100 file JSON mỗi thư mục.

Kaggle cung cấp PyTorch/CUDA; cài các phụ thuộc còn thiếu bằng:

```python
%pip install -q "transformers<5" hydra-core jsonlines faiss-cpu
```

Trong lần chạy đã kiểm tra, môi trường có Transformers 4.57.6, Hydra 1.3.8, jsonlines 4.0.0, faiss-cpu 1.16.1 và Tesla T4. Xác nhận `torch.cuda.is_available()` là `True`. FAISS CPU chỉ dựng/tìm kiếm chỉ mục; encoder vẫn chạy trên GPU. Không cài lại PyTorch bằng pip trong Kaggle vì có thể làm lệch bản CUDA.

Input được mount ở chế độ chỉ đọc. Copy các thư mục `dpr` và `conf`, scripts `generate_dense_embeddings.py`, `dense_retriever.py`, cùng `LeCaRD/metrics.py` và file query/label cần dùng sang `/kaggle/working/LEAD` trước khi áp dụng các vá tương thích dưới đây. Không cần copy các thư mục `encoded` lớn.

### Lỗi tương thích và cách xử lý

- **`No module named hydra` / `jsonlines` / `faiss`:** thiếu phụ thuộc trong notebook mới; cài `hydra-core`, `jsonlines` và `faiss-cpu` như lệnh ở trên.
- **PyTorch 2.6 `Weights only load failed` với `DictConfig`:** với checkpoint do chính mình tạo và tin cậy, trong `dpr/utils/model_utils.py`, truyền `weights_only=False` vào `torch.load` khi nạp checkpoint. Không dùng tùy chọn này với checkpoint không rõ nguồn gốc.
- **`No module named transformers.modeling_bert` hoặc thiếu `AdamW`:** dùng Transformers 4.x (không dùng 5.x); trong `dpr/models/hf_models.py`, đổi `from transformers import AdamW` thành `from torch.optim import AdamW`.
- **`CalledProcessError`:** đây là lỗi bao ngoài báo tiến trình con thất bại; đọc traceback phía trên để tìm lỗi gốc. Có thể ghi stdout/stderr của từng query vào file log và chỉ in phần cuối log khi subprocess lỗi để tránh notebook bị ngập log.
- **Cảnh báo Hydra về `version_base`, `_self_` hoặc working directory:** các cảnh báo migration này không làm job thất bại; phân biệt chúng với traceback thực sự.
- **Kiểm tra GPU:** log của script phải báo `device=cuda` và `n_gpu` lớn hơn 0. Một số thư viện khác có thể in cảnh báo CUDA riêng; kiểm tra trực tiếp bằng `torch.cuda.is_available()`.

Đánh giá theo cách repo hiện tại khởi chạy riêng hai subprocess cho từng query: tạo candidate embeddings rồi chạy dense retrieval. Vì thế thời gian khởi động model lặp lại và một query có thể mất vài phút. Lượt cũ dùng `--q test` đã chạy trên 20 query có lẫn test27; không dùng tùy chọn này để chọn cấu hình.

### So sánh chung của nhóm

- Đọc ID dev từ `splits/lecard_split_seed42.json`: 16 query, 483 cặp candidate có nhãn; query `5187` có 33 candidate. Dùng cùng pool với Kiên, không tự giới hạn còn 30.
- Xuất CSV `query_id,candidate_id,score` cho Kiên; ghi thêm checkpoint, dữ liệu train và cấu hình suy luận. Điểm do model tính, không dùng nhãn làm score.
- Dùng dev16 kiểm tra và chọn cấu hình. Sau khi nhóm khóa checkpoint và cách chấm mới xuất score test27; ghi rõ lượt thử 20 query trước đó đã gồm 6 query test.
- Bảng chính dùng easy, NDCG@10/20/30 với nhãn gốc; MAP và P@5/P@10 coi nhãn 3 là liên quan. Kiên chấm bằng `scripts/evaluate.py`.

## Kết quả sau ba epoch (cập nhật 2026-12-15)

### Huấn luyện và nguồn checkpoint

- Đã huấn luyện tổng cộng **ba epoch** trên 98.060 mẫu train LEAD `_30`; tập dev của LEAD có 2.000 mẫu. Cấu hình đã dùng: 2 GPU Tesla T4, batch size 4 trên mỗi GPU (global batch 8), gradient accumulation 1, sequence length 512, FP32, seed 42 và warm-up 306 bước. Đây là cấu hình thực tế trên Kaggle, không phải cấu hình đầy đủ của paper (batch 128, tối đa 2048 token).
- Ba checkpoint lần lượt là `dpr_biencoder.0`, `.1`, `.2` (tương ứng epoch 1, 2, 3). Chúng nằm trong output của notebook Kaggle `mqh1510/lead-train-kaggle`, các version **1, 4, 7**. File checkpoint lớn nên không đưa vào GitHub.
- Notebook [lead-train-kaggle.ipynb](../notebooks/LEAD/lead-train-kaggle.ipynb) ghi lại cách tải code/dữ liệu, vá tương thích và chạy train. Notebook [lead-dev-checkpoint-selection.ipynb](../notebooks/LEAD/lead-dev-checkpoint-selection.ipynb) tải lại ba checkpoint trong Kaggle, chạy Dev16 và Test27.

### Chọn checkpoint trên Dev16

Nhóm dùng 16 query trong `splits/lecard_split_seed42.json`, với **483 cặp query–candidate có nhãn** ở chế độ easy. Truy vấn lấy trường `q`, candidate lấy `ajjbqk`; NDCG dùng nhãn 0–3 làm gain trực tiếp. Chọn checkpoint theo **NDCG@10 easy trên Dev16**, trước khi xem điểm Test27.

| Epoch | Checkpoint | NDCG@10 | NDCG@20 | NDCG@30 | MAP |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | `dpr_biencoder.0` | 0.8511 | 0.8747 | 0.9129 | 0.6539 |
| 2 | `dpr_biencoder.1` | 0.8569 | 0.8811 | 0.9197 | 0.6694 |
| **3** | **`dpr_biencoder.2`** | **0.8744** | **0.8819** | **0.9253** | 0.6331 |

Theo tiêu chí đã chọn, **epoch 3 thắng** dù MAP của epoch 2 cao hơn. Số đầy đủ và đường dẫn checkpoint được lưu tại [dev16_selection.json](../results/LEAD/dev16_selection.json).

### Đánh giá checkpoint đã chọn trên Test27

Chỉ checkpoint `dpr_biencoder.2` được chạy trên 27 query Test27. Easy chỉ xếp hạng **812 cặp có nhãn**; hard xếp hạng toàn bộ candidate, coi candidate chưa gán nhãn là không liên quan. Hai chế độ không nên so trực tiếp với kết quả từ tập hoặc quy trình chấm khác.

| Chế độ | NDCG@10 | NDCG@20 | NDCG@30 | P@5 | P@10 | MAP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Easy | 0.7953 | 0.8476 | 0.9010 | 0.4815 | 0.4556 | 0.5319 |
| Hard | 0.7634 | 0.7969 | 0.8442 | 0.4667 | 0.4519 | 0.5117 |

Kết quả trung bình và từng query được lưu tại [test27_metrics.json](../results/LEAD/test27_metrics.json). Điểm từng cặp từ checkpoint epoch 3 nằm trong bốn CSV tại [results/LEAD](../results/LEAD/README.md), gồm easy và hard cho Dev16, Test27; Kiên có thể dùng các file này để đối chiếu pool và chạy evaluator chung. Không dùng điểm Test27 để chọn lại checkpoint hay chỉnh siêu tham số. Lượt đánh giá sơ bộ 20 query ngày 09/12 đã vô tình gồm 6 query thuộc Test27, nên cần ghi rõ khi báo cáo giới hạn của phép đánh giá cuối.

Đã đối chiếu 107 bản ghi theo `ridx`: trường `q` trong `query_simplify.json` **khớp nguyên văn** với `q` trong `query.json` (0 khác biệt). Notebook đặt `datasets.lecard_short.question_attr=q`, nên không dùng `q_short`. Candidate lấy `ajjbqk` theo `ctx_sources.lecard_short.fact_key`. Phần [đối chiếu paper và phân tích lỗi](../results/LEAD/README.md) ghi rõ khác biệt về protocol và các ví dụ Test27 cần xem lại.
