"""Thử Hugging Face Trainer trên hai GPU; không đánh giá hoặc train dài."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
import types
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import transformers
from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed

from keller_train_smoke import AUTHOR_COMMIT, load_module, prepare_training_data, sha256_file
from keller_global_trainer_components import GlobalCollator, GlobalTrainerModel


class CheckedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        loss = outputs.loss
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite loss')
        return (loss, outputs) if return_outputs else loss


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


class StepAudit(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer
        self.steps = []

    def on_step_end(self, args, state, control, **kwargs):
        accelerator = self.trainer.accelerator
        scaler = accelerator.scaler
        self.steps.append({'step': state.global_step,
                           'optimizer_step_skipped': bool(accelerator.optimizer_step_was_skipped),
                           'loss_scale_after_step': float(scaler.get_scale()) if scaler else None})


def load_model_compat(path):
    """Bỏ import BertLayer không được dùng, giữ nguyên code model còn lại."""
    source = path.read_text(encoding='utf-8')
    original = 'from transformers import AutoModel, MT5EncoderModel, MT5ForConditionalGeneration, BertModel, BertLayer'
    replacement = 'from transformers import AutoModel, MT5EncoderModel, MT5ForConditionalGeneration, BertModel'
    if source.count('BertLayer') != 1 or original not in source.splitlines():
        raise ValueError('Unexpected author model source')
    module = types.ModuleType('keller_author_model')
    module.__file__ = str(path)
    exec(compile(source.replace(original, replacement, 1), str(path), 'exec'), module.__dict__)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--precision', choices=['fp16', 'fp32'], default='fp16')
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--gradient-checkpointing', action='store_true')
    args = parser.parse_args()
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    if int(os.environ['WORLD_SIZE']) != 2 or torch.cuda.device_count() < 2:
        raise RuntimeError('Two CUDA workers required')
    commit = subprocess.check_output(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != AUTHOR_COMMIT:
        raise ValueError('Unexpected author commit')
    training_args = TrainingArguments(
        output_dir=str(args.output / 'trainer'),
        per_device_train_batch_size=args.batch_size,
        max_steps=args.steps,
        learning_rate=1e-5,
        weight_decay=0.0,
        lr_scheduler_type='linear',
        warmup_steps=0,
        fp16=args.precision == 'fp16',
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs=(
            {'use_reentrant': False} if args.gradient_checkpointing else None
        ),
        ddp_find_unused_parameters=True,
        dataloader_num_workers=0,
        dataloader_drop_last=True,
        remove_unused_columns=False,
        logging_strategy='steps',
        logging_steps=1,
        logging_nan_inf_filter=False,
        save_strategy='no',
        eval_strategy='no',
        report_to='none',
        seed=42,
        data_seed=42,
    )
    set_seed(42)
    dataset_module = load_module('keller_author_dataset', args.repo / 'dataset/KELLER.py')
    model_module = load_model_compat(args.repo / 'model/KELLER.py')
    queries, documents, groups, train_qids, _, paths = prepare_training_data(args.repo, 42)
    pairs = [pair for qid in sorted(train_qids) for pair in groups[qid]]
    tokenizer = AutoTokenizer.from_pretrained('CSHaitao/SAILER_zh')
    model_args = SimpleNamespace(max_crime_num=4, max_fact_len=512, Model_name='KELLER',
                                 PLM_path='CSHaitao/SAILER_zh', negative_cross_device=False)
    model = GlobalTrainerModel(model_module.KELLER(model_args), args.batch_size)
    tracked_name, tracked = next((name, param) for name, param in model.named_parameters()
                                 if param.requires_grad and param.ndim == 2 and 1000 < param.numel() < 1000000)
    before = tracked.detach().cpu().clone()
    dataset = dataset_module.CustomDataset(model_args, queries, documents, pairs, tokenizer, data_mode='Train')
    collator = GlobalCollator(dataset_module.CustomDataCollator(model_args, tokenizer), args.batch_size)
    trainer = CheckedTrainer(model=model, args=training_args, train_dataset=dataset, data_collator=collator)
    if not dist.is_initialized() or dist.get_world_size() != 2:
        raise RuntimeError('Distributed setup is not initialized')
    audit = StepAudit(trainer)
    trainer.add_callback(audit)
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(local_rank)
    train_result = trainer.train()
    torch.cuda.synchronize(local_rank)
    delta = float((tracked.detach().cpu() - before).abs().max())
    histories = trainer.state.log_history
    report = {
        'rank': rank, 'local_rank': local_rank, 'world_size': dist.get_world_size(),
        'gpu': torch.cuda.get_device_name(local_rank), 'gpu_device': str(trainer.args.device),
        'global_step': trainer.state.global_step, 'train_loss': train_result.training_loss,
        'tracked_parameter': tracked_name, 'tracked_parameter_max_change': delta,
        'gpu_peak_allocated_mib': round(torch.cuda.max_memory_allocated(local_rank) / 1024**2, 1),
        'gpu_peak_reserved_mib': round(torch.cuda.max_memory_reserved(local_rank) / 1024**2, 1),
        'seconds': round(time.perf_counter() - start, 2), 'batch_per_gpu': args.batch_size,
        'fp16': args.precision == 'fp16', 'gradient_checkpointing': args.gradient_checkpointing,
        'gradient_checkpointing_kwargs': (
            {'use_reentrant': False} if args.gradient_checkpointing else None
        ),
        'ddp_find_unused_parameters': True,
        'negative_cross_device': True,
        'learning_rate': 1e-5, 'lr_scheduler_type': 'linear', 'weight_decay': 0.0,
        'torch': str(torch.__version__), 'transformers': transformers.__version__,
        'author_commit': commit, 'files_sha256': {k: sha256_file(p) for k, p in paths.items()},
        'model_source_sha256': sha256_file(args.repo / 'model/KELLER.py'),
        'log_history': histories, 'step_audit': audit.steps,
        'nonfinite_grad_norm_steps': sum(
            not math.isfinite(float(item['grad_norm'])) for item in histories if 'grad_norm' in item),
        'notes': ['Removed unused BertLayer import in memory for compatibility.',
                  'Technical test only; masks and document representations are gathered across GPUs.',
                  'No evaluation, no checkpoint, and no test set metrics.'],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f'rank{rank}.json').open('x', encoding='utf-8') as f:
        json.dump(json_safe(report), f, ensure_ascii=False, indent=2, allow_nan=False)
    print(f'Rank {rank}: step={trainer.state.global_step}, delta={delta:.8g}', flush=True)
    dist.barrier()


if __name__ == '__main__':
    main()
