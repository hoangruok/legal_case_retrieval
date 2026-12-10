"""Train KELLER với Trainer trên hai GPU và lưu checkpoint."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import transformers
from transformers import AutoTokenizer, TrainerCallback, TrainingArguments, set_seed

from keller_train_smoke import AUTHOR_COMMIT, load_module, prepare_training_data, sha256_file
from keller_global_trainer_components import GlobalCollator, GlobalTrainerModel
from keller_global_trainer_smoke import CheckedTrainer, StepAudit, json_safe, load_model_compat


class StopAtStep(TrainerCallback):
    def __init__(self, step):
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):
        if self.step and state.global_step >= self.step:
            control.should_training_stop = True
        return control


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--batch-size', type=int, default=48)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--max-steps', type=int, default=-1)
    parser.add_argument('--save-steps', type=int, default=80)
    parser.add_argument('--stop-after', type=int, default=0)
    args = parser.parse_args()
    if args.batch_size < 2 or args.epochs < 1 or args.save_steps < 1:
        parser.error('Invalid training parameters')
    if args.stop_after and (args.stop_after % args.save_steps or args.max_steps < args.stop_after):
        parser.error('Stop step must be a save step within max steps')
    if args.resume and args.resume.resolve().parent != args.output.resolve():
        parser.error('Resume checkpoint must belong to output directory')
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    if int(os.environ['WORLD_SIZE']) != 2 or torch.cuda.device_count() < 2:
        raise RuntimeError('Two CUDA workers required')
    commit = subprocess.check_output(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != AUTHOR_COMMIT:
        raise ValueError('Unexpected author commit')
    training_args = TrainingArguments(
        output_dir=str(args.output), per_device_train_batch_size=args.batch_size,
        num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=1e-5, weight_decay=0.0, lr_scheduler_type='linear', warmup_steps=0,
        fp16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        ddp_find_unused_parameters=True, dataloader_num_workers=0, dataloader_drop_last=True,
        remove_unused_columns=False, logging_strategy='steps', logging_steps=1,
        logging_nan_inf_filter=False, save_strategy='steps', save_steps=args.save_steps,
        save_safetensors=False, save_only_model=False, eval_strategy='no', report_to='none',
        seed=42, data_seed=42,
    )
    set_seed(42)
    dataset_module = load_module('keller_author_dataset', args.repo / 'dataset/KELLER.py')
    model_module = load_model_compat(args.repo / 'model/KELLER.py')
    queries, documents, groups, train_qids, val_qids, paths = prepare_training_data(args.repo, 42)
    pairs = [pair for qid in sorted(train_qids) for pair in groups[qid]]
    if len(pairs) < args.batch_size * 2:
        raise ValueError('Not enough training pairs for one global batch')
    model_name = 'CSHaitao/SAILER_zh'
    revision = '7b6bd0c2f3eca94c7bf89c79469ec523080dc040'
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    # Sử dụng cùng revision cho encoder và tokenizer.
    from huggingface_hub import snapshot_download
    snapshot = snapshot_download(repo_id=model_name, revision=revision)
    model_args = SimpleNamespace(max_crime_num=4, max_fact_len=512, Model_name='KELLER',
                                 PLM_path=snapshot, negative_cross_device=False)
    model = GlobalTrainerModel(model_module.KELLER(model_args), args.batch_size)
    dataset = dataset_module.CustomDataset(model_args, queries, documents, pairs, tokenizer, data_mode='Train')
    collator = GlobalCollator(dataset_module.CustomDataCollator(model_args, tokenizer), args.batch_size)
    trainer = CheckedTrainer(model=model, args=training_args, train_dataset=dataset, data_collator=collator)
    if not dist.is_initialized() or dist.get_world_size() != 2:
        raise RuntimeError('Distributed setup is not initialized')
    audit = StepAudit(trainer)
    trainer.add_callback(audit)
    if args.stop_after:
        trainer.add_callback(StopAtStep(args.stop_after))
    manifest = {
        'author_commit': commit, 'backbone': model_name, 'model_revision': revision,
        'batch_per_gpu': args.batch_size, 'world_size': 2, 'epochs': args.epochs,
        'max_steps': args.max_steps, 'save_steps': args.save_steps,
        'seed': 42, 'max_length': 512, 'max_crime_num': 4, 'fp16': True,
        'gradient_checkpointing_kwargs': {'use_reentrant': False},
        'learning_rate': 1e-5, 'weight_decay': 0.0, 'scheduler': 'linear',
        'train_pairs': len(pairs), 'train_queries': sorted(train_qids),
        'validation_queries': sorted(val_qids),
        'data_sha256': {name: sha256_file(path) for name, path in paths.items()},
        'author_code_sha256': {name: sha256_file(args.repo / name)
                               for name in ('model/KELLER.py', 'dataset/KELLER.py')},
        'adapter_sha256': {name: sha256_file(Path(__file__).parent / name) for name in
                           ('keller_global_train.py', 'keller_global_trainer_components.py',
                            'keller_cross_device_loss.py', 'keller_global_trainer_smoke.py',
                            'keller_train_smoke.py')},
        'torch': str(torch.__version__), 'transformers': transformers.__version__,
        'notes': ['Group adapter for global negatives.', 'Query-level holdout from LeCaRDv2 train.',
                  'Full local batches only; final incomplete batch is dropped.',
                  'No evaluation or model selection inside training.'],
    }
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        manifest_path = args.output / 'run_manifest.json'
        if args.resume:
            if not manifest_path.is_file() or json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
                raise ValueError('Resume manifest does not match')
            if not args.resume.is_dir():
                raise FileNotFoundError(args.resume)
        else:
            if manifest_path.exists():
                raise FileExistsError(manifest_path)
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    dist.barrier()
    torch.cuda.reset_peak_memory_stats(local_rank)
    result = trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    report = {
        'rank': rank, 'step': trainer.state.global_step, 'epoch': trainer.state.epoch,
        'train_runtime': result.metrics.get('train_runtime'),
        'gpu_peak_allocated_mib': round(torch.cuda.max_memory_allocated(local_rank) / 1024**2, 1),
        'step_audit': audit.steps, 'log_history': trainer.state.log_history,
    }
    report_path = args.output / f'run_step{trainer.state.global_step}_rank{rank}.json'
    report_path.write_text(json.dumps(json_safe(report), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Rank {rank}: step={trainer.state.global_step}, output={args.output}', flush=True)
    dist.barrier()


if __name__ == '__main__':
    main()
