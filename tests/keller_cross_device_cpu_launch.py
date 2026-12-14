import os
import tempfile
from pathlib import Path

import torch.multiprocessing as mp

import keller_cross_device_cpu_worker


def worker(rank, store):
    os.environ['RANK'] = str(rank)
    os.environ['KELLER_FILE_STORE'] = store
    keller_cross_device_cpu_worker.main()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(worker, args=(str(Path(tmp) / 'store'),), nprocs=2, join=True)
