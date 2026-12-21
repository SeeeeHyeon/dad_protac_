"""Paired ZINC validation experiment. Run from the project root."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dad import ROOT
import torch
from dad.dataset import zinc_cache
from dad.denoiser import Denoiser
from dad.sampling import coefficients, sample_batch

OUT = ROOT / "runs/xyz_ablation_001"
CKPT = ROOT / "runs/zinc_pretrain_001/checkpoints/best.pt"
CASES = random.Random(2023).sample(range(400), 40)
N = 50
TIMES = (
    499,
    498,
    497,
    495,
    490,
    480,
    450,
    400,
    350,
    300,
    250,
    200,
    150,
    100,
    50,
    10,
    1,
)
MODES = ("Original", "Hard450", "Hard480", "Linear")


def worker(rank, world):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    ds = zinc_cache("val")
    assert len(ds) == 400
    state = torch.load(CKPT, map_location="cpu")
    model = Denoiser()
    model.load_state_dict(state["model"])
    model.to(device).eval()
    steps = coefficients(model.keep, 499)
    for i in CASES[rank::world]:
        path = OUT / f"case_{i}.pt"
        if path.exists():
            continue
        results = {}
        for mode in MODES:
            snapshots = {}

            def hook(t, x, s):
                if t in TIMES:
                    snapshots[t] = x.reshape(N, -1, 3)
                if mode == "Original" or t < 450:
                    return s
                w = (t - 450) / 49 if mode == "Linear" else float(t >= int(mode[4:]))
                return (1 - w) * s - w * x / (1 - model.keep[t]).sqrt()

            rng = torch.Generator(device=device).manual_seed(2023 + i)
            data = sample_batch(model, ds[i], N, steps, rng, device, xyz_hook=hook)
            results[mode] = dict(
                **data, trace={t: v.cpu() for t, v in snapshots.items()}
            )
            print(rank, i, mode, flush=True)
        tmp = path.with_suffix(".tmp")
        torch.save(results, tmp)
        tmp.replace(path)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    world = min(2, torch.cuda.device_count())
    assert world
    torch.multiprocessing.spawn(worker, args=(world,), nprocs=world)
