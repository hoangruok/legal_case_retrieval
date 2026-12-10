"""Đối chiếu loss và gradient DDP hai process với tính toàn batch trên CPU."""
import sys
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from keller_cross_device_loss import GatherDocuments, local_query_loss


def reference(q, d, qm, dm, fm, cm, labels):
    batch, facts, _ = q.shape
    scores = torch.einsum('bse,Bnqe->bBnsq', q, d) / 0.01
    mask = torch.einsum('bs,Bnq->bBnsq', qm, dm).bool()
    scores = scores.masked_fill(~mask, -float('inf'))
    fine = scores.permute(0, 3, 1, 2, 4).reshape(batch * facts, -1)
    fine = fine.masked_fill(~fm.bool(), -float('inf'))
    labels = labels.reshape(-1).clone().long()
    for i in range(batch * facts):
        start = (i // facts) * facts
        if labels[i] == -1:
            labels[i] = start + fine[i, start:start + facts].argmax()
        else:
            labels[i] += start
    active = qm.reshape(-1).bool()
    fine_loss = F.cross_entropy(fine[active], labels[active])
    values = scores.max(dim=-1).values
    case = torch.where(torch.isneginf(values), torch.zeros_like(values), values).sum(dim=-1)
    case = case.reshape(batch, -1).masked_fill(~cm.bool(), -float('inf'))
    return fine_loss + F.cross_entropy(case, torch.arange(batch))


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(8, 8, bias=False)

    def forward(self, q, d):
        return F.normalize(self.linear(q), dim=-1), F.normalize(self.linear(d), dim=-1)


def main():
    torch.set_num_threads(1)
    if 'KELLER_FILE_STORE' in os.environ:
        dist.init_process_group('gloo', init_method=Path(os.environ['KELLER_FILE_STORE']).as_uri(),
                                rank=int(os.environ['RANK']), world_size=2)
    else:
        dist.init_process_group('gloo')
    rank, world, local, facts = dist.get_rank(), dist.get_world_size(), 2, 3
    if world != 2:
        raise ValueError('Expected two processes')
    torch.manual_seed(271)
    q_in, d_in = torch.randn(4, facts, 8), torch.randn(4, 1, facts, 8)
    qm = torch.tensor([[1., 1., 0.], [1., 0., 0.], [1., 1., 1.], [1., 0., 0.]])
    dm = torch.tensor([[[1., 1., 0.]], [[1., 0., 0.]], [[1., 1., 1.]], [[1., 1., 0.]]])
    fm = torch.ones(4 * facts, 4 * facts)
    fm[0, facts + 1] = 0
    fm[6, 1] = 0
    cm = torch.ones(4, 4)
    cm[0, 1] = 0
    cm[1, 0] = 0
    labels = torch.tensor([[0, -1, -1], [0, -1, -1], [-1, 1, 2], [1, -1, -1]])
    torch.manual_seed(6)
    ref_model = Encoder()
    model = Encoder()
    model.load_state_dict(ref_model.state_dict())
    ref_q, ref_d = ref_model(q_in, d_in)
    ref_q.retain_grad()
    ref_d.retain_grad()
    expected_loss = reference(ref_q, ref_d, qm, dm, fm, cm, labels)
    expected_loss.backward()
    ddp = DistributedDataParallel(model)
    start = rank * local
    q, d = ddp(q_in[start:start + local], d_in[start:start + local])
    q.retain_grad()
    d.retain_grad()
    global_d = GatherDocuments.apply(d)
    loss = local_query_loss(q, global_d, qm[start:start + local], dm,
                            fm[start * facts:(start + local) * facts], cm[start:start + local],
                            labels[start:start + local], query_offset=start,
                            world_size=world, global_valid_count=int(qm.sum()))
    loss.backward()
    actual_loss = loss.detach().clone()
    dist.all_reduce(actual_loss)
    actual_loss /= world
    torch.testing.assert_close(actual_loss, expected_loss.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(model.linear.weight.grad, ref_model.linear.weight.grad,
                               rtol=1e-4, atol=2e-5)
    if rank == 0:
        print('Global loss and DDP gradients match')
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
