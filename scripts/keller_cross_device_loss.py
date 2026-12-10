"""Tính loss KELLER cho query cục bộ và document toàn cục; bản kiểm tra."""
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F


class GatherDocuments(torch.autograd.Function):
    """Gom document giữa các rank và cộng gradient về rank sở hữu."""

    @staticmethod
    def forward(ctx, local_docs):
        ctx.rank = dist.get_rank()
        ctx.world_size = dist.get_world_size()
        gathered = [torch.empty_like(local_docs) for _ in range(ctx.world_size)]
        dist.all_gather(gathered, local_docs.contiguous())
        return torch.cat(gathered, dim=0)

    @staticmethod
    def backward(ctx, grad_output):
        grad = grad_output.contiguous().clone()
        dist.all_reduce(grad, op=dist.ReduceOp.SUM)
        return grad.chunk(ctx.world_size, dim=0)[ctx.rank].contiguous()


def local_query_loss(query_reps, global_doc_reps, query_mask, global_doc_mask,
                     fine_mask, contrastive_mask, fine_label, *, query_offset,
                     world_size, global_valid_count):
    """Nhãn fine là index trong document dương tính, -1 chọn điểm lớn nhất."""
    batch, facts, _ = query_reps.shape
    global_batch, docs_per_query, doc_facts, _ = global_doc_reps.shape
    if docs_per_query != 1 or doc_facts != facts:
        raise ValueError('Only one positive document per query is supported')
    if not 0 <= query_offset <= global_batch - batch or global_valid_count <= 0:
        raise ValueError('Invalid batch offset or valid count')
    scores = torch.einsum('bse,Bnqe->bBnsq', query_reps, global_doc_reps) / 0.01
    interaction = torch.einsum('bs,Bnq->bBnsq', query_mask, global_doc_mask).bool()
    masked = scores.masked_fill(~interaction, -float('inf'))
    fine_scores = masked.permute(0, 3, 1, 2, 4).reshape(batch * facts, -1)
    fine_scores = fine_scores.masked_fill(~fine_mask.bool(), -float('inf'))
    labels = fine_label.reshape(-1).clone().long()
    for i in range(batch * facts):
        start = (query_offset + i // facts) * facts
        if labels[i] == -1:
            labels[i] = start + fine_scores[i, start:start + facts].argmax()
        else:
            labels[i] += start
    active = query_mask.reshape(-1).bool()
    fine_sum = F.cross_entropy(fine_scores[active], labels[active], reduction='sum')
    # DDP averages gradients across ranks; scale the local sum to match global mean.
    fine_loss = fine_sum * world_size / global_valid_count
    max_scores = masked.max(dim=-1).values
    case_scores = torch.where(torch.isneginf(max_scores), torch.zeros_like(max_scores), max_scores)
    case_scores = case_scores.sum(dim=-1).reshape(batch, -1)
    case_scores = case_scores.masked_fill(~contrastive_mask.bool(), -float('inf'))
    case_label = torch.arange(query_offset, query_offset + batch, device=query_reps.device)
    case_loss = F.cross_entropy(case_scores, case_label)
    return case_loss + fine_loss
