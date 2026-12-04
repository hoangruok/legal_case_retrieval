# LEAD training on Kaggle: verified smoke run

The official LEAD code was tested on a Kaggle Tesla T4 with Python 3.13. This is a reproducibility record for the small training run, not a quality evaluation.

## Inputs

- Code: `https://github.com/thunlp/LEAD.git`, cloned to `/kaggle/working/LEAD`.
- Pretrained encoder: `thunlp/Lawformer`, downloaded to `/kaggle/working/Lawformer`.
- LEAD `_30` train and dev: `JamesChengGao/LEAD`, downloaded into `/kaggle/working/LEAD_data` using `huggingface_hub`. The published files contain 98,060 train and 2,000 dev records.
- Create `train_smoke_16.json` and `dev_smoke_16.json` by writing the first 16 records of the corresponding JSON files. These are diagnostic subsets only.

## Kaggle compatibility changes

Install `jsonlines`, `omegaconf`, and `hydra-core`. Kaggle's Python 3.13 could not build the older `tokenizers` required by Transformers 4.40.2. Transformers 4.57.3 and `huggingface-hub<1.0` installed and imported `LongformerModel` successfully. Run training as a fresh `python` process after installation; restarting the entire Kaggle session can restore its default packages.

Two edits to the cloned official code were needed:

1. In `dpr/models/hf_models.py`, replace `from transformers import AdamW` with `from torch.optim import AdamW` in the Transformers 4 branch.
2. In `train_dense_encoder.py`, the single-GPU `else` branch of `_calc_loss` must set `AJAY_per_question = local_AJAY` after `hard_negatives_per_question = local_hard_negatives_idxs`. Without this, training raises `UnboundLocalError` before the first update.

These edits are applied to the Kaggle clone, not to this repository's data. Keep the source changes when preparing a repeatable full-training job.

## Verified command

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

Observed: 1 epoch, 8 updates, checkpoint `/kaggle/working/lead_smoke/dpr_biencoder.0`, average train loss 0.756677, dev NLL loss 0.877054, and 14/16 correct in the diagnostic dev batch evaluation. The 16-record sets and 64-token truncation make these numbers unsuitable for comparing retrieval quality. The original script requests 8 GPUs and Apex FP16; full training on Kaggle T4 needs a separate resource benchmark and configuration.
