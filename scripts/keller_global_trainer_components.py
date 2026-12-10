"""Các thành phần thử nghiệm negative chéo GPU cho Hugging Face Trainer."""
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers.modeling_outputs import SequenceClassifierOutput

from keller_cross_device_loss import GatherDocuments, local_query_loss


class GlobalCollator:
    """Gom mẫu thô ở các rank rồi dùng nguyên collator tác giả tạo mask."""
    def __init__(self, author_collator, batch_size):
        self.author_collator = author_collator
        self.batch_size = batch_size

    def __call__(self, local_items):
        if not dist.is_initialized() or len(local_items) != self.batch_size:
            raise RuntimeError('Expected equal complete batches on initialized ranks')
        groups = [None] * dist.get_world_size()
        dist.all_gather_object(groups, local_items)
        if any(not isinstance(group, list) or len(group) != self.batch_size for group in groups):
            raise RuntimeError('Different batch sizes across ranks')
        return self.author_collator([item for group in groups for item in group])


class GlobalTrainerModel(torch.nn.Module):
    def __init__(self, original, batch_size):
        super().__init__()
        self.original = original
        self.batch_size = batch_size

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        # Gọi encoder trực tiếp: wrapper của tác giả không truyền tiếp kwargs.
        kwargs = dict(gradient_checkpointing_kwargs or {})
        self.original.Encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)

    def forward(self, **batch):
        if not dist.is_initialized():
            raise RuntimeError('Distributed process group is not initialized')
        world, rank = dist.get_world_size(), dist.get_rank()
        facts, local = self.original.max_crime_num, self.batch_size
        total = local * world
        start = rank * local
        part = slice(start * facts, (start + local) * facts)
        if batch['query_input_ids'].shape[0] != total * facts:
            raise ValueError('Global query batch size mismatch')
        if batch['doc_input_ids'].shape[0] != total * facts:
            raise ValueError('Only one document per query is supported')
        query_input = {k: batch['query_' + k][part] for k in ('input_ids', 'attention_mask')}
        doc_input = {k: batch['doc_' + k][part] for k in ('input_ids', 'attention_mask')}
        q = self.original.Encoder(**query_input)['last_hidden_state'][:, 0, :].reshape(local, facts, -1)
        d = self.original.Encoder(**doc_input)['last_hidden_state'][:, 0, :].reshape(local, 1, facts, -1)
        q, d = F.normalize(q, p=2, dim=-1), F.normalize(d, p=2, dim=-1)
        global_docs = GatherDocuments.apply(d)
        qm = batch['query_seq_mask'].reshape(total, facts)
        dm = batch['doc_seq_mask'].reshape(total, 1, facts)
        loss = local_query_loss(q, global_docs, qm[start:start + local], dm,
                                batch['fine_grained_mask'][part],
                                batch['contrastive_mask'][start:start + local],
                                batch['fine_grained_label'][part], query_offset=start,
                                world_size=world, global_valid_count=int(qm.sum().item()))
        return SequenceClassifierOutput(loss=loss)
