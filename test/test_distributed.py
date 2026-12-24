import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tabgym.post_training.distributed import (
    barrier,
    broadcast_object,
    is_main_process,
    rank,
    world_size,
)



def test_rank_from_environment(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "2")
    assert (world_size(), rank(), is_main_process()) == (4, 2, False)


def _model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh(), torch.nn.Linear(4, 2))


def _loss(model, x, y):
    # Per-example loss, then the mean over a local batch of one.
    per_example = torch.nn.functional.cross_entropy(model(x), y, reduction="none")
    return per_example.mean()


def _data():
    g = torch.Generator().manual_seed(1)
    return torch.randn(2, 1, 3, generator=g), torch.tensor([[0], [1]])


def _worker(r, port, queue):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(r), WORLD_SIZE="2")
    dist.init_process_group("gloo", rank=r, world_size=2)
    try:
        xs, ys = _data()
        ddp = torch.nn.parallel.DistributedDataParallel(_model())
        _loss(ddp, xs[r], ys[r]).backward()
        got = broadcast_object({"from": r})
        barrier()
        if r == 0:
            grads = []
            for i in range(2):
                m = _model()
                _loss(m, xs[i], ys[i]).backward()
                grads.append([p.grad for p in m.parameters()])
            diffs = [
                (p.grad - (a + b) / 2).abs().max().item()
                for p, a, b in zip(ddp.module.parameters(), *grads)
            ]
            queue.put((got, max(diffs)))
    finally:
        dist.destroy_process_group()


def test_two_rank_broadcast_and_gradient_average():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    mp.spawn(_worker, args=(port, queue), nprocs=2, join=True)
    got, diff = queue.get(timeout=5)
    assert got == {"from": 0}
    assert diff < 1e-6
