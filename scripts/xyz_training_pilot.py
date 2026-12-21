"""Train matched XYZ variants from scratch on a fixed ZINC subset."""
import sys, csv, random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dad import ROOT
import torch
from torch_geometric.loader import DataLoader
from dad.denoiser import Denoiser
from dad.dataset import zinc_cache
from dad.diffusion import diffusion_loss

OUT = ROOT / "runs/xyz_training_pilot_001"
SEED = 2023
STEPS = 1000
BATCH = 256


class Pilot(Denoiser):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, g, x, a, b, t):
        if self.mode == "A":
            return super().forward(g, x, a, b, t)
        score, ca, cb = super().forward(g, x, a, b, t, raw_xyz=True)
        sigma = (1 - self.keep[t[g.batch[g.fragment_mask == 0]]]).sqrt()[:, None]
        return -sigma * score, ca, cb


def train(mode):
    torch.manual_seed(SEED)
    random.seed(SEED)
    ds = zinc_cache("train")
    order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(SEED))[
        : BATCH * STEPS
    ]
    assert len(order) == BATCH * STEPS
    loader = DataLoader(
        ds,
        batch_size=BATCH,
        sampler=order.tolist(),
        num_workers=4,
        generator=torch.Generator().manual_seed(SEED),
    )
    model = Pilot(mode).cuda()
    opt = torch.optim.AdamW(
        model.parameters(), lr=5e-5, betas=(0.99, 0.999), weight_decay=1e-8
    )
    torch.cuda.manual_seed(SEED)
    with open(OUT / f"{mode}.csv", "x") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["step", "noise_mse", "atom", "bond", "xyz_objective", "grad", "t_sum"]
        )
        for step, g in enumerate(loader, 1):
            opt.zero_grad(set_to_none=True)
            err, t, _ = diffusion_loss(model, g.cuda(), details=True)
            # Score MSE = per-graph noise MSE divided by variance, before reduction.
            xyz = err[:, 0]
            if mode == "C":
                xyz = xyz / (1 - model.keep[t])
            loss = xyz.mean() + err[:, 1:].mean(0).sum()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 50, error_if_nonfinite=True
            )
            opt.step()
            writer.writerow(
                [
                    step,
                    *err.detach().mean(0).tolist(),
                    xyz.mean().item(),
                    norm.item(),
                    t.sum().item(),
                ]
            )
            if step in (100, 500, 1000):
                torch.save(
                    dict(model=model.state_dict(), mode=mode, step=step),
                    OUT / f"{mode}_{step}.pt",
                )
            if step % 50 == 0:
                f.flush()
                print(mode, step, loss.item(), flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for mode in sys.argv[1:]:
        train(mode)
