import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dad import ROOT
from dad.dataset import load_data
from dad.denoiser import Denoiser
import torch
from torch_geometric.loader import DataLoader


def bench(rows, size, workers):
    torch.cuda.empty_cache()
    torch.manual_seed(2023)
    model = Denoiser().cuda()
    opt = torch.optim.AdamW(
        model.parameters(), lr=5e-5, betas=(0.99, 0.999), weight_decay=1e-8
    )
    batches = DataLoader(
        rows, batch_size=size, num_workers=workers, pin_memory=True, persistent_workers=True
    )
    for repeat in range(3):
        torch.cuda.synchronize()
        if repeat == 1:
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            wait = 0.
        iterator = iter(batches)
        for _ in range(len(batches)):
            before = time.perf_counter()
            g = next(iterator)
            if repeat:
                wait += time.perf_counter() - before
            opt.zero_grad(set_to_none=True)
            loss = model.loss(g.to("cuda", non_blocking=True)).sum()
            if not loss.isfinite():
                raise FloatingPointError
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 50.0, error_if_nonfinite=True
            )
            opt.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    steps = 2 * len(batches)
    rate = 2 * len(rows) / elapsed
    print(f"batch={size} workers={workers} allocated={torch.cuda.max_memory_allocated()/2**30:.2f} GiB "
          f"reserved={torch.cuda.max_memory_reserved()/2**30:.2f} GiB "
          f"samples/s={rate:.1f} iter/s={steps/elapsed:.2f} wait_ms={1000*wait/steps:.2f}",flush=True)
    return rate


if __name__ == "__main__":
    torch.set_num_threads(2)
    train = load_data(ROOT / "data/processed/index_full.pkl", splits=("train",))["train"]
    ids = torch.randperm(len(train),generator=torch.Generator().manual_seed(2023))[:4096]
    rows = torch.utils.data.Subset(train,ids.tolist())
    results = {}
    for size in (128,256,512):
        try:
            results[size] = bench(rows,size,4)
        except torch.cuda.OutOfMemoryError:
            print(size,"out of memory")
    best = max(results,key=results.get)
    for workers in (2,8):
        bench(rows,best,workers)
